"""Regressions for shared links, ordered features and saved tuning counts."""
import json
from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from model import cohorts as co, finetune as ft, explain as ex
from model.data import FROM_FIT, VALIDATION, load_run


class VisualRevision(unittest.TestCase):
    @staticmethod
    def diagnostic_frame():
        run = load_run(ROOT/"data/ml_binary", ROOT/"data/processed/cleaning_log.json")
        explanation = ex.load_explain(ROOT/"data/ml_binary", run)
        return co.load(ROOT, explanation)[0][ex.SHAP_MODEL].frame

    @staticmethod
    def chart_order(app):
        spec = json.loads(app.get("plotly_chart")[0].proto.spec)
        return spec["layout"]["yaxis"]["categoryarray"]

    def test_legacy_test_link_preserves_the_intended_cohort(self):
        at = AppTest.from_file(str(ROOT/"app.py"), default_timeout=30)
        at.query_params["split"] = "Chronological test"
        at.run(timeout=30)
        self.assertFalse(at.exception)
        self.assertEqual(at.button_group(key="split").value, FROM_FIT)

    def test_shared_link_restores_all_models_after_split_switch(self):
        at = AppTest.from_file(str(ROOT/"app.py"), default_timeout=30).run(timeout=30)
        at.button_group(key="split").set_value(FROM_FIT).run()
        chosen = [w.label for w in at.checkbox if w.key != "_models_all" and w.value]
        self.assertEqual(len(chosen), 7)
        self.assertIn("Random Forest (refit)", chosen)
        replay = AppTest.from_file(str(ROOT/"app.py"), default_timeout=30)
        replay.query_params.update(dict(at.query_params))
        replay.run(timeout=30)
        self.assertFalse(replay.exception)
        self.assertEqual(replay.button_group(key="split").value, FROM_FIT)
        self.assertEqual([w.label for w in replay.checkbox if w.key != "_models_all" and w.value], chosen)
        replay.button_group(key="split").set_value(VALIDATION).run()
        self.assertNotIn("Random Forest (refit)", replay.query_params["models"])

    def test_natural_numeric_order_is_not_lexicographic(self):
        frame = pd.DataFrame({"Temperature(F)": [-18, 2, 10, 21, 47, 61, 72, 81, 128, np.nan]})
        labels = co.groups(frame, "Temperature(F)")
        ordered = co.group_order(frame, "Temperature(F)", labels)
        bounds = [frame.loc[labels == label, "Temperature(F)"].min() for label in ordered if label != "Missing"]
        self.assertEqual(bounds, sorted(bounds))
        self.assertEqual(ordered[-1], "Missing")
        self.assertIsNone(co.group_order(pd.DataFrame({"Crossing": [0, 1]}), "Crossing"))

    def test_calendar_order_and_manual_sort_survive_navigation(self):
        at = AppTest.from_file(str(ROOT/"app.py"), default_timeout=30).run(timeout=30)
        at.button_group(key="workspace").set_value("Model diagnostics").run()
        at.selectbox(key="impact_feature").set_value("Start_Hour").run()
        self.assertEqual(self.chart_order(at), ["00–03", "04–07", "08–11", "12–15", "16–19", "20–23"])
        at.button(key="sort_diagnostic_Detection gaps_recall_False").click().run()
        manually_sorted = self.chart_order(at)
        self.assertNotEqual(manually_sorted, ["00–03", "04–07", "08–11", "12–15", "16–19", "20–23"])
        at.selectbox(key="impact_feature").set_value("Start_DayOfWeek").run()
        self.assertEqual(self.chart_order(at), ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
        at.selectbox(key="impact_feature").set_value("Start_Hour").run()
        self.assertEqual(self.chart_order(at), manually_sorted)
        at.button_group(key="workspace").set_value("RF fine-tuning").run()
        at.button_group(key="workspace").set_value("Model diagnostics").run()
        self.assertFalse(at.exception)
        self.assertEqual(self.chart_order(at), manually_sorted)

    def test_tuning_chart_and_cards_use_verified_counts(self):
        run = load_run(ROOT/"data/ml_binary", ROOT/"data/processed/cleaning_log.json")
        tuning = ft.load_tuning(ROOT/"data/rf_tuning/d2b676d", run)
        self.assertTrue(tuning.ready, tuning.errors)
        data = ft.tuning_bars(tuning)
        for variant, tp, fp in (("before", 8145, 46078), ("after", 12381, 63993)):
            precision = data[(data.variant == variant) & (data.column == "precision")].value.item()
            self.assertAlmostEqual(precision, tp/(tp+fp))
            self.assertAlmostEqual(ft.alert_metrics(tuning, variant)["alarms_per_10000"], fp/1_361_783*10000)
        at = AppTest.from_file(str(ROOT/"app.py"), default_timeout=30).run(timeout=30)
        at.button_group(key="workspace").set_value("RF fine-tuning").run()
        self.assertFalse(at.exception)
        cards = next(x.value for x in at.markdown if "<div class='kpi-grid" in x.value)
        for value in ("Alert precision", "False alarms / 10k", "16.2%", "469.9", "Defaults 15.0%", "Defaults 338.4"):
            self.assertIn(value, cards)

    def test_size_options_have_distinct_effects_and_handle_ties_and_group_cap(self):
        self.assertEqual(co.group_size_options(pd.Series(dtype="int64")), {})
        self.assertEqual(co.group_size_options(pd.Series([6, 6, 6])), {1: 3})
        sizes = pd.Series([6, 306, 515, 837, 1336], index=list("abcde"))
        self.assertEqual(co.group_size_options(sizes), {1: 5, 306: 4, 515: 3, 837: 2, 1336: 1})
        many = pd.Series(range(1, 21))
        self.assertEqual(co.group_size_options(many), {1: 12, **{n: 21-n for n in range(10, 21)}})

    def test_every_road_threshold_changes_groups_and_analyzed_rows(self):
        at = AppTest.from_file(str(ROOT/"app.py"), default_timeout=30).run(timeout=30)
        at.button_group(key="workspace").set_value("Model diagnostics").run()
        key = "impact_minimum_Random Forest (refit)_Road_Type"
        frame = self.diagnostic_frame()
        sizes = frame.Road_Type.value_counts()
        options = co.group_size_options(sizes)
        for minimum in options:
            retained = sizes[sizes >= minimum].head(12)
            groups, rows = len(retained), int(retained.sum())
            at.selectbox(key=key).set_value(minimum).run()
            self.assertFalse(at.exception)
            self.assertEqual(len(self.chart_order(at)), groups)
            scope = next(x.value for x in at.markdown if "<div class='scope-line'>" in x.value)
            self.assertIn(f"{rows:,} / {len(frame):,} saved reports", scope)
            self.assertIn(f"{groups} / {len(sizes[sizes > 0])} groups", scope)

    def test_thresholds_follow_filtered_counts_and_remember_each_feature(self):
        at = AppTest.from_file(str(ROOT/"app.py"), default_timeout=30).run(timeout=30)
        at.button_group(key="workspace").set_value("Model diagnostics").run()
        road = "impact_minimum_Random Forest (refit)_Road_Type"
        hour = "impact_minimum_Random Forest (refit)_Start_Hour"
        frame = self.diagnostic_frame()
        road_options = co.group_size_options(frame.Road_Type.value_counts())
        hour_options = co.group_size_options(co.groups(frame, "Start_Hour").value_counts())
        road_choice = list(road_options)[2]
        hour_choice = list(hour_options)[2]
        at.selectbox(key=road).set_value(road_choice).run()
        at.selectbox(key="impact_feature").set_value("Start_Hour").run()
        self.assertEqual(at.selectbox(key=hour).value, 1)
        self.assertEqual(len(self.chart_order(at)), 6)
        at.selectbox(key=hour).set_value(hour_choice).run()
        self.assertEqual(len(self.chart_order(at)), hour_options[hour_choice])
        at.selectbox(key="impact_feature").set_value("Road_Type").run()
        self.assertEqual(at.selectbox(key=road).value, road_choice)
        at.multiselect(key="impact_groups_Random Forest (refit)_Road_Type").set_value(["Freeway/Expressway", "Unknown"]).run()
        self.assertFalse(at.exception)
        filtered_sizes = frame.loc[frame.Road_Type.isin(["Freeway/Expressway", "Unknown"]), "Road_Type"].value_counts()
        filtered_options = co.group_size_options(filtered_sizes)
        retained = len(filtered_sizes[filtered_sizes >= road_choice].head(12))
        expected = next((n for n, count in filtered_options.items() if count == retained), next(reversed(filtered_options)))
        expected_labels = [f"{'All' if n == 1 else f'{n:,}+'} · {count} {'group' if count == 1 else 'groups'}"
                           for n, count in filtered_options.items()]
        self.assertEqual(at.selectbox(key=road).options, expected_labels)
        self.assertEqual(at.selectbox(key=road).value, expected)
        at.button_group(key="workspace").set_value("RF fine-tuning").run()
        at.button_group(key="workspace").set_value("Model diagnostics").run()
        self.assertEqual(at.selectbox(key=road).value, expected)
        at.selectbox(key="impact_feature").set_value("Start_Hour").run()
        self.assertEqual(at.selectbox(key=hour).value, hour_choice)


if __name__ == "__main__":
    unittest.main()
