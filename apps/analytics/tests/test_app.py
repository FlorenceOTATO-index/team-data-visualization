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


class ModelComparisons(unittest.TestCase):
    def test_error_rates_use_the_whole_evaluation_cohort(self):
        from model import chart_data as cd
        from model.data import VALIDATION
        run = load_run(ROOT/"data/ml_binary", ROOT/"data/processed/cleaning_log.json")
        row = cd.comparison(run, VALIDATION, ["Random Forest"]).iloc[0]
        self.assertEqual((row.tn, row.fp, row.fn, row.tp), (574989, 149209, 47306, 165834))
        self.assertEqual(row.n, 937338)
        self.assertAlmostEqual(row.missed_per_10000, 47306/937338*10000)
        self.assertAlmostEqual(row.alarms_per_10000, 149209/937338*10000)

    def test_grouped_metrics_and_counts_are_consistent(self):
        from model import chart_data as cd, comparison as plots
        from model.data import VALIDATION, FROM_FIT
        run = load_run(ROOT/"data/ml_binary", ROOT/"data/processed/cleaning_log.json")
        for split in (VALIDATION, FROM_FIT):
            models = cd.entries(run, split)
            data = cd.comparison(run, split, models)
            np.testing.assert_allclose((data.tp+data.tn)/data.n, data.accuracy)
            np.testing.assert_allclose(data.fn/data.n*10000, data.missed_per_10000)
            np.testing.assert_allclose(data.fp/data.n*10000, data.alarms_per_10000)
            self.assertEqual(set(data.model), set(models))
            figure = plots.performance(data)
            for trace, (column, _, _) in zip(figure.data, plots.METRICS):
                self.assertEqual(list(trace.y), list(data.model))
                np.testing.assert_allclose(trace.x, data[column])


class Navigation(unittest.TestCase):
    @staticmethod
    def choose(app, models):
        app.checkbox(key="_models_all").check().run()
        app.checkbox(key="_models_all").uncheck().run()
        for model in models:
            next(widget for widget in app.checkbox if widget.label == model).check().run()

    @staticmethod
    def charts(app):
        return [json.loads(element.proto.spec) for element in app.get("plotly_chart")]

    def test_one_model_selector_really_filters_every_chart(self):
        from streamlit.testing.v1 import AppTest
        at = AppTest.from_file(str(ROOT/"app.py")).run(timeout=30)
        self.assertFalse(at.exception)
        self.assertEqual(len(at.multiselect), 0)
        self.assertEqual({widget.label for widget in at.checkbox}, {"Select all models", "Random Forest", "XGBoost", "HistGradientBoosting", "Logistic Regression", "Support Vector Machine", "SGDClassifier"})
        self.assertEqual(len(at.selectbox), 0)
        self.assertEqual(len(at.get("plotly_chart")), 10)
        chosen = ["Random Forest", "XGBoost"]
        self.choose(at, chosen)
        self.assertFalse(at.exception)
        self.assertEqual(len(at.get("plotly_chart")), 6)
        specs = self.charts(at)
        by_name = {s["layout"]["meta"]["chart"]: s for s in specs}
        for name in ("performance", "errors"):
            for trace in by_name[name]["data"]:
                self.assertEqual(set(trace["y"]), set(chosen))
        self.assertEqual(len(by_name["roc"]["data"]), 3)
        self.assertEqual({trace["name"] for trace in by_name["cost"]["data"]}, set(chosen))
        visible = " ".join(element.value for element in at.markdown)
        for removed in ("Pipeline rule pick", "Team benchmark pick", "EVIDENCE TO DECISIONS", "RAPIDS & EDA"):
            self.assertNotIn(removed, visible)

    def test_navigation_cohorts_and_empty_selection(self):
        from streamlit.testing.v1 import AppTest
        from model.data import FROM_FIT, VALIDATION
        at = AppTest.from_file(str(ROOT/"app.py")).run(timeout=30)
        self.choose(at, ["Random Forest", "XGBoost"])
        at.button_group(key="workspace").set_value("RF explanations").run()
        self.assertFalse(at.exception)
        self.assertEqual(len(at.get("plotly_chart")), 3)
        at.button_group(key="workspace").set_value("RF fine-tuning").run()
        self.assertFalse(at.exception)
        self.assertEqual(len(at.get("plotly_chart")), 3)
        at.button_group(key="workspace").set_value("Model evaluation").run()
        self.assertEqual([widget.label for widget in at.checkbox if widget.value], ["Random Forest", "XGBoost"])
        at.button_group(key="split").set_value(FROM_FIT).run()
        self.assertFalse(at.exception)
        self.assertIn("Random Forest (refit)", [widget.label for widget in at.checkbox])
        self.choose(at, ["Random Forest (refit)"])
        self.assertFalse(at.exception)
        self.assertEqual(len(at.get("plotly_chart")), 4)
        self.assertNotIn("cost", [s["layout"]["meta"]["chart"] for s in self.charts(at)])
        at.button_group(key="split").set_value(VALIDATION).run()
        self.assertFalse(at.exception)
        self.assertEqual([widget.label for widget in at.checkbox if widget.value], [])
        self.assertEqual(len(at.get("plotly_chart")), 0)
        self.assertTrue(at.info)


if __name__ == "__main__":
    unittest.main()
