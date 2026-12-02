"""Subgroup denominators, undefined rates, honest model scope and interactive filtering."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from model import cohorts as co, explain as ex, full_test as full
from model.data import load_run


class CohortDiagnostics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        run = load_run(ROOT/"data/ml_binary", ROOT/"data/processed/cleaning_log.json")
        cls.explanation = ex.load_explain(ROOT/"data/ml_binary", run)
        cls.models, _ = co.load(ROOT, cls.explanation)

    def test_verified_row_alignment_and_group_denominators(self):
        cohort = self.models[ex.SHAP_MODEL]
        complete = (ROOT/"data/model_cohorts/registry.json").exists()
        self.assertEqual(len(cohort.frame), 1_361_783 if complete else 3000)
        self.assertTrue(self.explanation.values.index.isin(cohort.frame.index).all())
        data = co.grouped(cohort.frame.assign(_group=co.groups(cohort.frame, "Road_Type")))
        self.assertEqual(int(data.n.sum()), len(cohort.frame))
        self.assertEqual(int(data.severe.sum()), 75_804 if complete else 175)
        if complete:
            self.assertEqual({key: int(data[key].sum()) for key in ("tn", "fp", "fn", "tp")},
                             full.reference(self.explanation.root)["counts"])
        # Keep the original, independently recorded sample check as well.
        sample = cohort.frame.loc[self.explanation.values.index]
        local = co.grouped(sample.assign(_group=co.groups(sample, "Road_Type"))).set_index("group").loc["Local road"]
        self.assertEqual((local.tp, local.severe), (19, 63))
        self.assertAlmostEqual(local.recall, 19/63)
        for row in data.itertuples():
            self.assertEqual(row.n, row.tp+row.fn+row.fp+row.tn)
            self.assertAlmostEqual(row.alarms_per_10000, row.fp/row.n*10000)
            for metric in ("recall", "precision"):
                value = getattr(row, metric)
                if np.isfinite(value):
                    self.assertLessEqual(getattr(row, metric+"_low"), value+1e-12)
                    self.assertGreaterEqual(getattr(row, metric+"_high"), value-1e-12)

    def test_zero_support_is_undefined_and_wilson_handles_extremes(self):
        frame = pd.DataFrame({"y_true": [0, 0], "y_pred": [0, 0], "p_more_severe": [.1, .2]})
        result = co.summary(frame)
        self.assertTrue(np.isnan(result["recall"]))
        self.assertTrue(np.isnan(result["precision"]))
        self.assertEqual(result["alarms_per_10000"], 0)
        self.assertAlmostEqual(co.wilson(0, 10)[1], .2775327998628892)
        self.assertAlmostEqual(co.wilson(10, 10)[0], .7224672001371107)
        self.assertTrue(np.isnan(co.wilson(0, 0)[0]))

    def test_hour_and_weekday_groups_preserve_their_meaning(self):
        frame = pd.DataFrame({"Start_Hour": [0, 3, 4, 7, 8, 23], "Start_DayOfWeek": [0, 1, 2, 3, 4, 6]})
        self.assertEqual(co.groups(frame, "Start_Hour").tolist(), ["00–03", "00–03", "04–07", "04–07", "08–11", "20–23"])
        self.assertEqual(co.groups(frame, "Start_DayOfWeek").tolist(), ["Mon", "Tue", "Wed", "Thu", "Fri", "Sun"])

    def test_every_available_feature_keeps_rows_aligned(self):
        cohort = self.models[ex.SHAP_MODEL]
        for feature in cohort.features:
            with self.subTest(feature=feature):
                groups = co.groups(cohort.frame, feature)
                self.assertEqual(list(groups.index), list(cohort.frame.index))
                self.assertEqual(len(groups), len(cohort.frame))
                self.assertFalse(groups.isna().any())

    def test_another_model_uses_its_own_predictions(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root/"data/model_cohorts"
            folder.mkdir(parents=True)
            frame = pd.DataFrame({"row_id": ["a", "b"], "y_true": [1, 0], "y_pred": [0, 1],
                                  "p_more_severe": [.2, .8], "Road_Type": ["A", "B"]})
            frame.to_parquet(folder/"other.parquet", index=False)
            registry = {"schema_version": 1, "models": [{"name": "Other model", "file": "other.parquet",
                        "split": "future_period_test", "source_commit": "example-version"}]}
            (folder/"registry.json").write_text(json.dumps(registry))
            models, errors = co.load(root, self.explanation)
            self.assertFalse(errors)
            other = models["Other model"]
            pd.testing.assert_frame_equal(other.frame, co.validate_frame(frame))
            self.assertEqual(co.counts(other.frame), {"n": 2, "tp": 0, "fn": 1, "fp": 1, "tn": 0})
            registry["models"][0]["file"] = "../outside.parquet"
            (folder/"registry.json").write_text(json.dumps(registry))
            models, errors = co.load(root, self.explanation)
            self.assertNotIn("Other model", models)
            self.assertTrue(errors)

    def test_reliability_bins_and_added_performance_metrics_reconcile(self):
        frame = self.models[ex.SHAP_MODEL].frame
        bins = co.reliability(frame)
        self.assertEqual(int(bins.n.sum()), len(frame))
        self.assertEqual(int(bins.severe.sum()), int(frame.y_true.sum()))
        self.assertAlmostEqual(float((bins.score*bins.n).sum()/bins.n.sum()), frame.p_more_severe.mean())
        self.assertAlmostEqual(float((bins.observed*bins.n).sum()/bins.n.sum()), frame.y_true.mean())
        values = co.summary(frame)
        self.assertAlmostEqual(values["balanced_accuracy"], (values["recall"]+values["tn"]/(values["tn"]+values["fp"]))/2)
        self.assertAlmostEqual(values["severe_f1"], 2*values["tp"]/(2*values["tp"]+values["fp"]+values["fn"]))
        self.assertEqual(len(co.reliability(frame.assign(p_more_severe=.4))), 1)

    def test_bad_or_misaligned_model_rows_are_rejected(self):
        frame = pd.DataFrame({"row_id": ["a", "b"], "y_true": [0, 1], "y_pred": [1, 0],
                              "p_more_severe": [.8, .2], "Weather": ["Rain", "Clear"]})
        for field, values in (("row_id", ["a", "a"]), ("y_pred", [2, 0]), ("p_more_severe", [.8, np.nan])):
            with self.subTest(field=field), self.assertRaises(ValueError):
                co.validate_frame(frame.assign(**{field: values}))


class FeatureImpactNavigation(unittest.TestCase):
    def test_questions_and_filters_change_the_underlying_cohort(self):
        from streamlit.testing.v1 import AppTest
        at = AppTest.from_file(str(ROOT/"app.py"), default_timeout=30).run(timeout=30)
        at.button_group(key="workspace").set_value("Model diagnostics").run()
        self.assertFalse(at.exception)
        self.assertEqual(at.session_state["impact_model"], ex.SHAP_MODEL)
        self.assertEqual(len(at.get("plotly_chart")), 2)
        key = f"impact_groups_{ex.SHAP_MODEL}_Road_Type"
        at.multiselect(key=key).set_value(["Local road"]).run()
        spec = json.loads(at.get("plotly_chart")[0].proto.spec)
        self.assertEqual(spec["layout"]["yaxis"]["categoryarray"], ["Local road"])
        run = load_run(ROOT/"data/ml_binary", ROOT/"data/processed/cleaning_log.json")
        explanation = ex.load_explain(ROOT/"data/ml_binary", run)
        frame = co.load(ROOT, explanation)[0][ex.SHAP_MODEL].frame
        local_rows = int((frame.Road_Type == "Local road").sum())
        self.assertTrue(any(f"{local_rows:,}" in element.value for element in at.markdown))
        for question in ("Alert workload", "Score reliability"):
            at.button_group(key="diagnostic_view").set_value(question).run()
            self.assertFalse(at.exception)
            self.assertEqual(len(at.get("plotly_chart")), 2)
        minimum_key = f"impact_minimum_{ex.SHAP_MODEL}_Road_Type"
        self.assertEqual(at.selectbox(key=minimum_key).options, ["All · 1 group"])
        self.assertTrue(at.selectbox(key=minimum_key).disabled)
        at.button_group(key="diagnostic_view").set_value("Individual record").run()
        self.assertFalse(at.exception)
        self.assertEqual(len(at.get("plotly_chart")), 1)
        at.button_group(key="diagnostic_view").set_value("Detection gaps").run()
        self.assertEqual(at.multiselect(key=key).value, ["Local road"])
        self.assertEqual(at.selectbox(key=minimum_key).value, 1)
        at.multiselect(key=key).set_value([]).run()
        self.assertFalse(at.exception)
        self.assertEqual(len(at.get("plotly_chart")), 0)
        self.assertTrue(at.info)


if __name__ == "__main__":
    unittest.main()
