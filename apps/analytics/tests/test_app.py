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


class ChartInteractions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.baseline = load_run(ROOT/"data/ml_binary", ROOT/"data/processed/cleaning_log.json")

    def test_zero_based_cost_and_visible_refit_scores(self):
        from model import chart_data as cd, comparison as plots
        from model.data import FROM_FIT
        data = cd.comparison(self.baseline, FROM_FIT, cd.entries(self.baseline, FROM_FIT))
        figure = plots.cost(data[~data.refit])
        self.assertEqual(figure.layout.xaxis.type, "linear")
        self.assertEqual(figure.layout.xaxis.range[0], 0)
        self.assertEqual(figure.layout.yaxis.type, "category")
        np.testing.assert_allclose(figure.data[0].x, data.loc[~data.refit, "fit_seconds"]/60)
        self.assertIn("minutes", figure.layout.xaxis.title.text)
        refit = data[data.refit]
        self.assertEqual(len(refit), 1)
        for trace, (column, _, color) in zip(plots.performance(refit).data, plots.METRICS):
            self.assertTrue(np.isfinite(trace.x).all())
            self.assertGreater(trace.x[0], 0)
            self.assertAlmostEqual(trace.x[0], refit[column].iloc[0])
            self.assertEqual(trace.marker.color, color)
            self.assertEqual(trace.type, "bar")
            self.assertIsNone(trace.marker.pattern.shape)

    def test_sorting_every_comparison_series_preserves_values(self):
        from model import chart_data as cd, comparison as plots
        from model.controls import ordered
        from model.data import FROM_FIT
        original = cd.comparison(self.baseline, FROM_FIT, cd.entries(self.baseline, FROM_FIT))
        for column in [c for c, *_ in (*plots.METRICS, *plots.ERRORS)]:
            for asc in (True, False):
                data = ordered(original, column, asc, "model")
                self.assertEqual(data[column].tolist(), sorted(original[column], reverse=not asc))
                self.assertEqual(data.set_index("model").to_dict(), original.set_index("model").to_dict())

    def test_individual_record_uses_real_scores_and_class_normalization(self):
        from model import cohorts as co, explain as ex, diagnostics as dg
        e = ex.load_explain(ROOT/"data/ml_binary", self.baseline)
        frame = co.load(ROOT, e)[0][ex.SHAP_MODEL].frame
        rec = ex.records(e).set_index("row_id").loc[ex.default_record(e)]
        fig = dg.score_distribution(frame, float(rec.p))
        self.assertEqual(tuple(fig.layout.xaxis.range), (0, 100))
        self.assertIn("model score (%)", fig.layout.xaxis2.title.text)
        for trace, cls in zip(fig.data[:2], (0, 1)):
            self.assertAlmostEqual(sum(trace.y), 100)
            self.assertEqual(sum(np.asarray(trace.customdata)[:, 0]), int((frame.y_true == cls).sum()))
        self.assertNotEqual(fig.data[0].yaxis, fig.data[1].yaxis)
        self.assertEqual(tuple(fig.layout.yaxis.range), tuple(fig.layout.yaxis2.range))
        self.assertEqual(tuple(fig.layout.xaxis2.range), (0, 100))
        self.assertTrue(any(abs(shape.x0-rec.p*100) < 1e-9 for shape in fig.layout.shapes))

    def test_outcome_bars_preserve_rates_denominators_and_workload_units(self):
        from model import chart_data as cd, comparison as plots
        from model.data import VALIDATION
        data = cd.comparison(self.baseline, VALIDATION, ["Random Forest"])
        fig = plots.detection(data)
        self.assertEqual(fig.layout.barmode, "group")
        self.assertEqual(tuple(fig.layout.xaxis.range), (0, 1))
        for trace, column, denominator in zip(fig.data, ("recall", "precision"), (213140, 315043)):
            self.assertEqual(trace.type, "bar")
            np.testing.assert_allclose(trace.x, data[column])
            self.assertEqual(tuple(trace.customdata[0]), (165834, denominator, 937338))
        workload = plots.false_alarms(data)
        self.assertEqual(workload.layout.xaxis.range[0], 0)
        self.assertIn("per 10,000", workload.layout.xaxis.title.text)
        self.assertAlmostEqual(workload.data[0].x[0], 149209/937338*10000)
        self.assertEqual(tuple(workload.data[0].customdata[0]), (149209, 937338))
        undefined = plots.detection(data.assign(tp=0, fp=0)).data[1]
        self.assertTrue(np.isnan(undefined.x[0]))
        self.assertEqual(undefined.text[0], "—")

    def test_alert_counts_have_separate_zero_based_bars(self):
        from model import cohorts as co, explain as ex, impact
        e = ex.load_explain(ROOT/"data/ml_binary", self.baseline)
        frame = co.load(ROOT, e)[0][ex.SHAP_MODEL].frame
        data = co.grouped(frame.assign(_group=co.groups(frame, "Road_Type")))
        fig = impact.count_plot(data, [("tp", "True severe flags", "#63d8cb"), ("fp", "False alarms", "#f3bf6a")])
        self.assertEqual(fig.layout.barmode, "group")
        self.assertEqual(fig.layout.xaxis.range[0], 0)
        for trace, column in zip(fig.data, ("tp", "fp")):
            np.testing.assert_array_equal(trace.x, data[column])
            self.assertEqual(trace.textposition, "outside")

    def test_roc_click_inspects_only_the_roc_chart(self):
        from unittest.mock import patch
        from model import dashboard as view, chart_data as cd, comparison as plots
        from model.data import VALIDATION
        models = ["Random Forest", "XGBoost"]
        state = {"models": models.copy(), "roc": {"selection": {"points": [
            {"customdata": "XGBoost", "x": .1, "y": .6}]}}}
        with patch.object(view.st, "session_state", state):
            view._on_roc_select("roc", VALIDATION)
        self.assertEqual(state["models"], models)
        self.assertEqual(state["_roc_inspection"], (VALIDATION, "XGBoost", .1, .6))
        fig = plots.roc(cd.roc_curves(self.baseline, VALIDATION, models), cd.roc_auc_table(self.baseline, VALIDATION, models), "XGBoost")
        self.assertEqual(fig.layout.clickmode, "event+select")
        curves = {t.name: t for t in fig.data[1:]}
        self.assertGreater(curves["XGBoost"].line.width, curves["Random Forest"].line.width)
        self.assertEqual(curves["XGBoost"].customdata[0], "XGBoost")

    def test_small_denominators_and_intervals_remain_visible(self):
        from model import cohorts as co, explain as ex, impact, figures as fg
        e = ex.load_explain(ROOT/"data/ml_binary", self.baseline)
        # The archived sample supplies known rare groups; the full test set
        # correctly has no road-type group with fewer than ten severe cases.
        frame = e.features.join(e.values[list(ex.SCORE_COLS)], validate="one_to_one")
        data = co.grouped(frame.assign(_group=co.groups(frame, "Road_Type")))
        fig = impact.rate_plot(data, "recall", co.summary(frame)["recall"])
        small = next(t for t in fig.data if t.marker.symbol == "circle-open")
        self.assertIn("Freeway/Expressway", small.y)
        counts = impact.count_plot(data, [("fn", "Missed severe", fg.UP)])
        self.assertEqual(tuple(fig.layout.yaxis.range), tuple(counts.layout.yaxis.range))
        self.assertTrue(any("5 / 8 severe cases" in label for label in fig.layout.yaxis.ticktext))
        for metric in ("recall", "precision"):
            chart = impact.rate_plot(data, metric, co.summary(frame)[metric])
            self.assertEqual(chart.layout.xaxis.range[0], 0)
            self.assertLessEqual(chart.layout.xaxis.range[1], 1)
            for trace in chart.data:
                self.assertTrue(np.all(np.asarray(trace.x)+trace.error_x.array <= chart.layout.xaxis.range[1]+1e-12))
                self.assertTrue(np.all(np.asarray(trace.x)-trace.error_x.arrayminus >= -1e-12))
        precision = impact.rate_plot(data[data.n >= 30], "precision", co.summary(frame)["precision"])
        self.assertLessEqual(precision.layout.xaxis.range[1], .5)
        for high in (0, 1, 4, 11, 44, 547):
            limits, ticks = fg.count_axis(high)
            self.assertEqual(limits[0], 0)
            self.assertGreaterEqual(limits[1], high)
            self.assertTrue(all(float(t).is_integer() for t in ticks))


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

    def test_old_explanation_link_opens_the_replacement_workspace(self):
        from streamlit.testing.v1 import AppTest
        at = AppTest.from_file(str(ROOT/"app.py"), default_timeout=30)
        at.query_params["workspace"] = "RF explanations"
        at.run(timeout=30)
        self.assertFalse(at.exception)
        self.assertEqual(at.button_group(key="workspace").value, "Model diagnostics")
        self.assertEqual(len(at.get("plotly_chart")), 2)

    def test_one_model_selector_really_filters_every_chart(self):
        from streamlit.testing.v1 import AppTest
        at = AppTest.from_file(str(ROOT/"app.py"), default_timeout=30).run(timeout=30)
        self.assertFalse(at.exception)
        self.assertEqual(len(at.multiselect), 0)
        self.assertEqual(len(at.checkbox), 7)
        self.assertEqual(len(at.selectbox), 0)
        self.assertEqual(len(at.get("plotly_chart")), 3)
        chosen = ["Random Forest", "XGBoost"]
        self.choose(at, chosen)
        self.assertFalse(at.exception)
        for spec in self.charts(at):
            for trace in spec["data"]:
                self.assertEqual(set(trace["y"]), set(chosen))
        self.assertFalse(any("<table" in element.value for element in at.markdown))
        at.button_group(key="evaluation_view").set_value("ROC & training").run()
        by_name = {s["layout"]["meta"]["chart"]: s for s in self.charts(at)}
        self.assertEqual(len(by_name["roc"]["data"]), 3)
        self.assertEqual(set(by_name["cost"]["data"][0]["y"]), set(chosen))
        visible = " ".join(element.value for element in at.markdown)
        for removed in ("Pipeline rule pick", "Team benchmark pick", "EVIDENCE TO DECISIONS", "RAPIDS & EDA"):
            self.assertNotIn(removed, visible)

    def test_sort_buttons_change_the_shared_category_order(self):
        from streamlit.testing.v1 import AppTest
        from model import chart_data as cd, explain as ex, finetune as ft
        from model.data import VALIDATION
        at = AppTest.from_file(str(ROOT/"app.py"), default_timeout=30).run(timeout=30)
        run = load_run(ROOT/"data/ml_binary", ROOT/"data/processed/cleaning_log.json")
        at.button(key="sort_comparison_precision_True").click().run()
        data = cd.comparison(run, VALIDATION, run.models)
        spec = next(s for s in self.charts(at) if s["layout"]["meta"]["chart"] == "performance")
        self.assertEqual(spec["layout"]["yaxis"]["categoryarray"], data.sort_values(["precision", "model"]).model.tolist())
        at.button_group(key="workspace").set_value("Model diagnostics").run()
        at.button_group(key="diagnostic_view").set_value("Alert workload").run()
        at.button(key="sort_diagnostic_Alert workload_fp_False").click().run()
        e = ex.load_explain(ROOT/"data/ml_binary", run)
        from model import cohorts as co
        frame = co.load(ROOT, e)[0][ex.SHAP_MODEL].frame
        frame = frame.assign(_group=co.groups(frame, "Road_Type"))
        sizes = frame._group.value_counts()
        data = co.grouped(frame[frame._group.isin(sizes[sizes >= 30].index)]).sort_values("fp", ascending=False)
        self.assertEqual(self.charts(at)[0]["layout"]["yaxis"]["categoryarray"], data.group.tolist())
        self.assertNotIn("SHAP", " ".join(element.value for element in at.markdown))
        at.button_group(key="diagnostic_view").set_value("Individual record").run()
        self.assertFalse(at.exception)
        at.button_group(key="workspace").set_value("RF fine-tuning").run()
        at.button(key="sort_tuning_before_True").click().run()
        t = ft.load_tuning(ROOT/"data/rf_tuning/d2b676d", run)
        data = ft.tuning_bars(t)
        expected = data[data.variant == "before"].sort_values("value").metric.tolist()
        self.assertEqual(self.charts(at)[0]["layout"]["yaxis"]["categoryarray"], expected)
        self.assertFalse(at.exception)

    def test_navigation_cohorts_and_empty_selection(self):
        from streamlit.testing.v1 import AppTest
        from model.data import FROM_FIT, VALIDATION
        at = AppTest.from_file(str(ROOT/"app.py"), default_timeout=30).run(timeout=30)
        self.choose(at, ["Random Forest", "XGBoost"])
        at.button_group(key="workspace").set_value("Model diagnostics").run()
        self.assertFalse(at.exception)
        self.assertEqual(len(at.get("plotly_chart")), 2)
        at.button_group(key="diagnostic_view").set_value("Individual record").run()
        self.assertFalse(at.exception)
        self.assertEqual(len(at.get("plotly_chart")), 1)
        self.assertEqual(self.charts(at)[0]["layout"]["xaxis"]["range"], [0, 100])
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
        self.assertEqual(len(at.get("plotly_chart")), 3)
        self.assertNotIn("cost", [s["layout"]["meta"]["chart"] for s in self.charts(at)])
        at.button_group(key="evaluation_view").set_value("Confusion matrices").run()
        self.assertFalse(at.exception)
        self.assertEqual(len(at.get("plotly_chart")), 1)
        matrix = self.charts(at)[0]
        self.assertEqual(matrix["layout"]["height"], 260)
        self.assertEqual(matrix["data"][0]["zmin"], 0)
        self.assertEqual(matrix["data"][0]["zmax"], 1)
        at.button_group(key="split").set_value(VALIDATION).run()
        self.assertFalse(at.exception)
        self.assertEqual([widget.label for widget in at.checkbox if widget.value], [])
        self.assertEqual(len(at.get("plotly_chart")), 0)
        self.assertTrue(at.info)


if __name__ == "__main__":
    unittest.main()
