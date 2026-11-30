"""Offline scientific integrity, scope and navigation checks. No training or CUDA."""
import copy
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import analysis_data as ad
from model.data import load_run
from model.explain import load_explain
from model.finetune import load_tuning


class Results(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rapids = ad.load(ROOT / "data/rapids")
        cls.baseline = load_run(ROOT / "data/ml_binary", ROOT / "data/processed/cleaning_log.json")

    def test_result_checksums(self):
        self.assertGreater(ad.verify_manifest(ROOT), 20)

    def test_all_models_and_explanations_reconcile(self):
        b = self.baseline
        self.assertTrue(b.ready, b.errors)
        e = load_explain(ROOT / "data/ml_binary", b)
        t = load_tuning(ROOT / "data/rf_tuning/d2b676d", b)
        self.assertTrue(e.ready, e.errors)
        self.assertTrue(t.ready, t.errors)
        self.assertEqual(e.cohort_rows, 3000)
        self.assertEqual(t.test_rows, 1_361_783)

    def test_incomplete_or_changed_timings_are_rejected(self):
        for kind in ("missing", "duplicate", "changed", "missing_evidence"):
            d = copy.deepcopy(self.rapids)
            raw = d["benchmark_timings"]
            if kind == "missing":
                d["benchmark_timings"] = raw.iloc[1:]
            elif kind == "duplicate":
                raw.iloc[1] = raw.iloc[0]
            elif kind == "changed":
                raw.loc[raw.backend == "cpu_pandas", "seconds"] *= 2
            else:
                d["correctness"]["checks"][0]["task"] = "unmeasured_task"
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                ad.validate(d)

    def test_selected_cohort_and_group_denominators(self):
        cube = self.rapids["eda_dashboard_cube"]
        d = ad.cohort(cube, ["CA"], ["Rain"], (6, 9))
        expected = cube[(cube.State == "CA") & (cube.Weather_Group == "Rain") & cube.Start_Hour.isin([6, 7, 8, 9])]
        self.assertGreater(int(d.n.sum()), 0)
        self.assertEqual(int(d.n.sum()), int(expected.n.sum()))
        grouped = ad.rates(d, ["Start_Hour"])
        self.assertEqual(int(grouped.n.sum()), int(d.n.sum()))
        self.assertEqual(int(grouped.severe_n.sum()), int(d.loc[d.Severity >= 3, "n"].sum()))
        np.testing.assert_allclose(grouped.share, grouped.severe_n/grouped.n)

    def test_break_even_requires_strictly_lower_total(self):
        for cpu, gpu, transfer in [(2., 1., 1.), (1.2, .46, 1.2), (.2, .1, .7)]:
            q = ad.strict_break_even(cpu, gpu, transfer)
            self.assertLess(transfer + q*gpu, q*cpu)
            self.assertGreaterEqual(transfer + (q-1)*gpu, (q-1)*cpu)
        self.assertIsNone(ad.strict_break_even(.1, .2, .3))
        self.assertIsNone(ad.strict_break_even(.1, .1, .3))

    def test_fold_corruption_invalidates_tuning(self):
        import pandas as pd
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"run"
            shutil.copytree(ROOT/"data/rf_tuning/d2b676d", path)
            f = path/"hyperparameter_fold_results.csv"
            d = pd.read_csv(f)
            d.loc[0, "macro_f1"] += .05
            d.to_csv(f, index=False)
            result = load_tuning(path, self.baseline)
            self.assertFalse(result.ready)
            self.assertTrue(any("fold" in e.lower() for e in result.errors))

    def test_curve_compression_preserves_recorded_auc(self):
        import pandas as pd
        path = ROOT/"data/rf_tuning/d2b676d"
        meta = json.loads((path/"roc_display_provenance.json").read_text())
        d = pd.read_csv(path/"roc_curve_points.csv")
        area = float(np.trapezoid(d.tpr, d.fpr))
        self.assertLess(abs(area-meta["metrics_auc"]), 1e-6)
        self.assertLess(meta["retained_points"], meta["source_points"]/100)
        self.assertEqual(tuple(d.iloc[0][["fpr", "tpr"]]), (0., 0.))
        self.assertEqual(tuple(d.iloc[-1][["fpr", "tpr"]]), (1., 1.))

    def test_protocol_operations_and_comparison(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location("benchmark", ROOT/"experiments/rapids.py")
        runner = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(runner)
        import pandas as pd
        frame = pd.DataFrame({"Severity": [2, 3, 4], "State": ["CA"]*3, "Weather_Group": ["Rain"]*3,
            "Start_Hour": [0, 1, 2], "Start_DayOfWeek": [0, 0, 1],
            "Start_Time": pd.to_datetime(["2020-01-01", "2020-01-02", "2020-02-01"]),
            "Event_Key": [1, 1, 3], "Temperature(F)": [10., 20., np.nan], "Visibility(mi)": [1., 2., 10.]})
        for name, task in runner.TASKS.items():
            with self.subTest(task=name):
                result = task(frame)
                evidence, _ = runner.compare_results(result, result.copy(), name)
                self.assertTrue(evidence["correct"])
                changed = result.copy()
                numeric = changed.select_dtypes(include="number").columns[0]
                changed.loc[0, numeric] += 1
                with self.assertRaises(AssertionError):
                    runner.compare_results(result, changed, name)


class Navigation(unittest.TestCase):
    def test_pages_filters_and_empty_support(self):
        from streamlit.testing.v1 import AppTest
        at = AppTest.from_file(str(ROOT/"app.py")).run(timeout=30)
        self.assertFalse(at.exception)
        self.assertEqual(len(at.get("plotly_chart")), 4)
        at.button_group(key="r_view").set_value("Linked EDA").run()
        at.multiselect(key="r_states").set_value(["CA"]).run()
        at.multiselect(key="r_weather").set_value(["Rain"]).run()
        self.assertFalse(at.exception)
        cube = ad.load(ROOT/"data/rapids")["eda_dashboard_cube"]
        selected = ad.cohort(cube, ["CA"], ["Rain"], (0, 23))
        self.assertEqual(at.metric[0].value, f"{int(selected.n.sum()):,}")
        self.assertEqual(len(at.get("plotly_chart")), 6)
        at.button_group(key="workspace").set_value("Model evaluation").run()
        self.assertFalse(at.exception)
        self.assertEqual(len(at.get("plotly_chart")), 4)
        at.selectbox(key="metric").set_value("balanced_accuracy").run()
        at.button_group(key="workspace").set_value("RF explanations").run()
        self.assertFalse(at.exception)
        self.assertEqual(len(at.get("plotly_chart")), 3)
        at.button_group(key="workspace").set_value("RF fine-tuning").run()
        self.assertFalse(at.exception)
        self.assertEqual(len(at.get("plotly_chart")), 2)
        at.button_group(key="workspace").set_value("Model evaluation").run()
        self.assertEqual(at.selectbox(key="metric").value, "balanced_accuracy")
        at.button_group(key="workspace").set_value("RAPIDS & EDA").run()
        self.assertEqual(at.multiselect(key="r_states").value, ["CA"])
        self.assertEqual(at.multiselect(key="r_weather").value, ["Rain"])
        at.slider(key="r_hours").set_range(0, 0).run()
        at.select_slider(key="r_support").set_value(10000).run()
        self.assertFalse(at.exception)
        for name in ("Time context", "Method & evidence"):
            at.button_group(key="r_view").set_value(name).run()
            self.assertFalse(at.exception)


if __name__ == "__main__":
    unittest.main()
