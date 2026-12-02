"""Full-cohort replacement and fail-closed checks use small, synthetic fixtures."""
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from model import cohorts as co, explain as ex, full_test as full
from experiments import export_full_test as export


class FullTestCohort(unittest.TestCase):
    def setUp(self):
        self.raw = pd.DataFrame({"row_id": ["a", "b", "c", "d"],
            "Road_Type": pd.Categorical(["A", "B", "B", "A"]),
            "Start_Hour": np.array([0, 6, 12, 20], dtype=np.int8),
            "y_true": [0, 1, 1, 0], "y_pred": [0, 1, 0, 1],
            "p_more_severe": [.1, .9, .2, .8]})
        frame = co.validate_frame(self.raw)
        self.sample = SimpleNamespace(ready=True, root=ROOT / "data/ml_binary",
            features=frame.loc[["c", "a"], ["Road_Type", "Start_Hour"]],
            values=frame.loc[["c", "a"], co.TARGETS])
        self.expected = {"rows": 4, "features": ["Road_Type", "Start_Hour"],
            "model_sha256": "original-model", "source_commit": "original-source",
            "counts": {"tn": 1, "fp": 1, "fn": 1, "tp": 1}}
        self.entry = {"name": ex.SHAP_MODEL, "file": "full.parquet", "split": "future_period_test",
            "coverage": "full_test", "rows": 4, "features": self.expected["features"],
            "model_sha256": "original-model", "source_commit": "original-source",
            "counts": co.counts(frame)}

    def validate(self, frame=None, entry=None):
        return full.validate(self.raw if frame is None else frame,
            self.entry if entry is None else entry, self.expected, self.sample.features, self.sample.values)

    def test_complete_rows_replace_the_sample_and_preserve_all_existing_groups(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            folder = root / "data/model_cohorts"
            folder.mkdir(parents=True)
            path = folder / "full.parquet"
            self.raw.to_parquet(path, index=False)
            entry = {**self.entry, "sha256": full.sha256(path)}
            (folder / "registry.json").write_text(json.dumps({"schema_version": 1, "models": [entry]}))
            with patch.object(full, "reference", return_value=self.expected):
                models, errors = co.load(root, self.sample)
            self.assertFalse(errors)
            self.assertEqual(list(models), [ex.SHAP_MODEL])
            cohort = models[ex.SHAP_MODEL]
            self.assertEqual(len(cohort.frame), 4)
            self.assertEqual(cohort.features, self.expected["features"])
            self.assertIn("Full future-period test", cohort.source)
            self.assertEqual(co.counts(cohort.frame), self.entry["counts"])
            self.assertEqual(int(co.grouped(cohort.frame.assign(_group=co.groups(cohort.frame, "Road_Type"))).n.sum()), 4)

    def test_truncated_wrong_model_misaligned_or_relabelled_data_is_rejected(self):
        cases = [
            (self.raw.iloc[:2], self.entry),
            (self.raw, {**self.entry, "model_sha256": "different-model"}),
            (self.raw, {**self.entry, "source_commit": "different-source"}),
            (self.raw, {**self.entry, "coverage": "sample"}),
            (self.raw, {**self.entry, "rows": 3000}),
            (self.raw, {**self.entry, "counts": {**self.entry["counts"], "n": 5}}),
            (self.raw.assign(row_id=["a", "b", "x", "d"]), self.entry),
            (self.raw.assign(row_id=["a", "a", "c", "d"]), self.entry),
            (self.raw.assign(Start_Hour=[1, 6, 12, 20]), self.entry),
            (self.raw.assign(p_more_severe=[.12, .9, .2, .8]), self.entry),
            (self.raw.assign(y_pred=[1, 1, 0, 1]), self.entry),
        ]
        for number, (frame, entry) in enumerate(cases):
            with self.subTest(case=number), self.assertRaises(ValueError):
                self.validate(frame, entry)

    def test_arrow_string_ids_match_archived_object_ids_by_value(self):
        raw = self.raw.assign(row_id=self.raw.row_id.astype("string[pyarrow]"))
        frame = self.validate(raw)
        self.assertEqual(frame.loc["a", "Road_Type"], "A")
        self.assertEqual(frame.loc["c", "p_more_severe"], .2)

    def test_missing_or_corrupt_registered_data_never_falls_back_to_shap_sample(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            folder = root / "data/model_cohorts"
            folder.mkdir(parents=True)
            path = folder / "full.parquet"
            self.raw.to_parquet(path, index=False)
            for checksum in ("incorrect-sha256", full.sha256(path)):
                entry = {**self.entry, "sha256": checksum}
                (folder / "registry.json").write_text(json.dumps({"schema_version": 1, "models": [entry]}))
                if checksum != "incorrect-sha256":
                    path.unlink()
                with patch.object(full, "reference", return_value=self.expected):
                    models, errors = co.load(root, self.sample)
                self.assertNotIn(ex.SHAP_MODEL, models)
                self.assertTrue(errors)

    def test_production_row_requirement_rejects_the_3000_row_sample(self):
        expected = full.reference(ROOT / "data/ml_binary")
        self.assertEqual(expected["rows"], 1_361_783)
        self.assertEqual(expected["counts"], {"tn": 899895, "fp": 386084, "fn": 31176, "tp": 44628})
        self.assertEqual(len(expected["features"]), 33)
        sample = pd.read_parquet(ROOT / "data/ml_binary/shap/selected_refit/shap_cohort_features.parquet")
        values = pd.read_parquet(ROOT / "data/ml_binary/shap/selected_refit/shap_cohort_values.parquet")
        frame = sample.merge(values[["row_id", *co.TARGETS]], on="row_id", validate="one_to_one")
        entry = {**expected, "coverage": "full_test", "rows": expected["rows"]}
        with self.assertRaisesRegex(ValueError, "expected 1,361,783 test rows, received 3,000"):
            full.validate(frame, entry, expected, self.sample.features, self.sample.values)

    def test_registration_updates_integrity_manifest_only_after_validation(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "data").mkdir()
            (root / "data/ARTIFACTS.json").write_text(json.dumps({"files": {}}))
            pending = root / "pending.parquet"
            self.raw.to_parquet(pending, index=False)
            with patch.object(full, "reference", return_value=self.expected):
                with self.assertRaises(ValueError):
                    export.publish(pending, root, self.sample, {"model_sha256": "wrong-model"})
                self.assertFalse((root / "data/model_cohorts/registry.json").exists())
                export.publish(pending, root, self.sample, {"model_sha256": "original-model"})
            import analysis_data
            self.assertEqual(analysis_data.verify_manifest(root), 2)
            self.assertFalse(pending.exists())

    def test_inference_reuses_original_argmax_including_probability_ties(self):
        class ExistingForest:
            classes_ = np.array([0, 1])
            def predict_proba(self, features):
                return np.array([[.8, .2], [.5, .5], [.1, .9]])
        labels, scores = export.predictions(ExistingForest(), self.raw.iloc[:3])
        np.testing.assert_array_equal(labels, [0, 0, 1])
        np.testing.assert_allclose(scores, [.2, .5, .9])

    def test_partitioned_publication_keeps_all_rows_and_rejects_missing_or_escaping_parts(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "data").mkdir()
            (root / "data/ARTIFACTS.json").write_text(json.dumps({"files": {}}))
            pending = root / "pending.parquet"
            self.raw.to_parquet(pending, index=False)
            with patch.object(full, "reference", return_value=self.expected):
                export.publish(pending, root, self.sample, {"model_sha256": "original-model"}, part_rows=2)
                models, errors = co.load(root, self.sample)
            self.assertFalse(errors)
            self.assertEqual(co.counts(models[ex.SHAP_MODEL].frame), self.entry["counts"])
            import analysis_data
            self.assertEqual(analysis_data.verify_manifest(root), 3)
            registry_path = root / "data/model_cohorts/registry.json"
            registry = json.loads(registry_path.read_text())
            parts = registry["models"][0]["parts"]
            self.assertEqual(len(parts), 2)
            (registry_path.parent / parts[1]["file"]).unlink()
            with patch.object(full, "reference", return_value=self.expected):
                models, errors = co.load(root, self.sample)
            self.assertNotIn(ex.SHAP_MODEL, models)
            self.assertTrue(errors)
            parts[1]["file"] = "../outside.parquet"
            registry_path.write_text(json.dumps(registry))
            with patch.object(full, "reference", return_value=self.expected):
                models, errors = co.load(root, self.sample)
            self.assertNotIn(ex.SHAP_MODEL, models)
            self.assertTrue(errors)


if __name__ == "__main__":
    unittest.main()
