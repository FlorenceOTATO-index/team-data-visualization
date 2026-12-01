"""Evaluation and explanation views for the packaged analytics app."""
from __future__ import annotations

import html
import os
from functools import partial
from pathlib import Path

import streamlit as st

from . import chart_data as cd
from . import explain as ex
from . import figures as fg
from . import finetune as ft
from . import comparison as compare
from .controls import kpis, ordered, sort_buttons, scope
from .data import FROM_FIT, VALIDATION, BaselineRun, fingerprint, load_run

SPLIT, MODELS = "split", "models"
RECORD = "record"
EVALUATION_VIEW = "evaluation_view"
TUNING_HEIGHT = 470

STYLE = """<style>
.block-container{padding-top:2.4rem;padding-bottom:2.5rem;max-width:1700px}
[data-testid="stHorizontalBlock"]{flex-wrap:wrap;row-gap:1rem}
[data-testid="stColumn"]{min-width:0}
@media(max-width:850px){[data-testid="stColumn"]{flex:1 1 100%;width:100%}}
[class*="st-key-tile-"],[data-testid="stExpander"] details{background:#ffffff}
.dash-context{font-size:1rem;color:#4b5967;margin:.2rem 0 .6rem;line-height:1.5}
.dash-tile-title{font-size:19px;font-weight:650;color:#25313b;line-height:1.4;margin:0}
.dash-tile-sub{font-size:16px;color:#4b5967;margin:.4rem 0 .7rem;line-height:1.5}
.dash-tile-head{min-height:2.5em;margin-bottom:.35rem}
[class*="st-key-tile-confusion-"] .dash-tile-head{min-height:0}
.sort-label{font-size:14px;white-space:nowrap;color:#4b5967}
[class*="st-key-sort-"]{row-gap:.3rem!important;margin:.2rem 0 .5rem}
[class*="st-key-sort-"] [data-testid="stMarkdownContainer"] p{margin:0}
[class*="st-key-sort-"] button{min-height:30px;height:30px;padding:0 6px;font-size:17px;border-radius:5px}
[class*="st-key-sort-"] [data-testid="stBaseButton-primary"]{background:#1f4e79;border-color:#1f4e79;color:#ffffff}
[class*="st-key-sort-"] [data-testid="stBaseButton-primary"]:hover{background:#2f6d9d;border-color:#2f6d9d;color:#ffffff}
.kpi-grid{display:grid;grid-template-columns:repeat(var(--kpi-count),minmax(0,1fr));gap:12px;margin:.7rem 0 1rem}
.kpi-card{background:#f6f8fa;border:1px solid #d9e0e6;border-radius:9px;padding:14px 16px;min-width:0}
.kpi-label{font-size:15px;color:#4b5967;font-weight:600;line-height:1.4}
.kpi-value{font-size:32px;line-height:1.25;font-weight:650;color:#25313b;margin:5px 0}
.kpi-note{font-size:14px;color:#4b5967;line-height:1.4;overflow-wrap:anywhere}
.kpi-compact{gap:8px;margin:.4rem 0 .7rem}.kpi-compact .kpi-card{padding:9px 11px}
.kpi-compact .kpi-value{font-size:28px;margin:3px 0}.kpi-compact .kpi-label,.kpi-compact .kpi-note{font-size:14px}
.scope-line{display:flex;flex-wrap:wrap;gap:6px 18px;color:#4b5967;font-size:14px;line-height:1.5;margin:.6rem 0 .7rem}
.scope-line span+span{border-left:1px solid #d8dfe5;padding-left:18px}
.block-container h3{font-size:23px;line-height:1.3;padding:.25rem 0 .35rem}
[class*="st-key-tile-"] h4{font-size:19px;line-height:1.4;padding:0 0 .5rem}
@media(max-width:850px){.kpi-grid{grid-template-columns:repeat(2,minmax(0,1fr))}.kpi-value{font-size:28px}
.kpi-card:last-child:nth-child(odd){grid-column:1/-1}}
.dash-empty{color:#4b5967;font-size:1rem;margin:.3rem 0 .6rem}
.eval-cohort{font-size:18px;color:#25313b;margin:.8rem 0 .35rem;line-height:1.5}
.eval-cohort span{color:#4b5967;margin-left:.6rem}
@media(max-width:700px){
.st-key-evaluation_view [role="radio"]{flex:1 1 100%!important}
.st-key-tile-rf-map [data-testid="stElementContainer"]:has(.stPlotlyChart){overflow-x:auto}
.st-key-tile-rf-map [data-testid="stFullScreenFrame"]:has(.stPlotlyChart){min-width:560px}
}
</style>"""

GLOSSARY = """
- **Macro-F1**: mean of the two per-class F1 scores; each class counts equally. The pipeline selects on it.
- **Balanced accuracy**: mean of the two per-class recalls.
- **Accuracy**: share of records labelled correctly; dominated by the larger less-severe class.
- **Weighted F1**: per-class F1 weighted by class size.
- **ROC-AUC (more severe class)**: how well the scores rank more-severe records above less-severe ones, over every
  threshold.
- **Recall · more severe**: share of the more-severe records the model labels more severe.
- **Precision · more severe**: share of the records labelled more severe that are more severe.
- **Log loss**: penalty on the predicted class scores; lower is better.
- **Hard-label RMSE**: root-mean-square error of the 0/1 predicted label; lower is better.
- **Expected-label RMSE**: root-mean-square error of the predicted probability of "more severe"; lower is better (the
  column keeps its name, `expected_severity_rmse`, from the earlier 4-class run).
- **Fit time**: wall-clock seconds of `model.fit`, recorded once on the remote server (candidates on the fit split, the
  refit on the development split). It is not a controlled speed benchmark.

Support Vector Machine is scikit-learn `LinearSVC`. It has no probabilities, so the pipeline turns its decision margins
into scores with a softmax; its log loss and expected-label RMSE come from those scores.
"""


# ----------------------------------------------------------------------------
# Paths and cached loading
# ----------------------------------------------------------------------------
def bundle_dir(root: Path) -> Path:
    return Path(os.environ.get("DATA230_BINARY_DIR", root / "data" / "ml_binary"))


def cleaning_log(root: Path) -> Path:
    return Path(os.environ.get("DATA230_CLEANING_LOG", root / "data" / "processed" / "cleaning_log.json"))


def tuning_dir(root: Path) -> Path:
    return Path(os.environ.get("DATA230_RF_TUNING_DIR", root / ft.DEFAULT_DIR))


@st.cache_data(show_spinner=False, max_entries=4)
def _cached_run(bundle: str, log: str, sig: tuple) -> BaselineRun:
    return load_run(Path(bundle), Path(log))


def get_run(root: Path) -> BaselineRun:
    b, log = bundle_dir(root), cleaning_log(root)
    return _cached_run(str(b), str(log), fingerprint(b, log))


@st.cache_data(show_spinner=False, max_entries=4)
def _cached_tuning(path: str, sig: tuple, base_sig: tuple, _baseline: BaselineRun) -> ft.TuningRun:
    return ft.load_tuning(Path(path), _baseline)


def get_tuning(root: Path, baseline: BaselineRun) -> ft.TuningRun:
    p = tuning_dir(root)
    return _cached_tuning(str(p), fingerprint(p), fingerprint(bundle_dir(root), cleaning_log(root)), baseline)


@st.cache_data(show_spinner=False, max_entries=4)
def _cached_explain(path: str, sig: tuple, _baseline: BaselineRun) -> ex.Explain:
    return ex.load_explain(Path(path), _baseline)


def get_explain(root: Path, baseline: BaselineRun) -> ex.Explain:
    b = bundle_dir(root)
    return _cached_explain(str(b), fingerprint(b, cleaning_log(root)), baseline)


# ----------------------------------------------------------------------------
# Small pieces
# ----------------------------------------------------------------------------
def _rel(p: Path, root: Path) -> str:
    try:
        return str(Path(p).resolve().relative_to(root.resolve()))
    except ValueError:
        return str(p)


def chart(fig, key: str, name: str = "") -> None:
    """Render a saved-result chart with a stable name for interaction checks."""
    fig.update_layout(meta={"chart": name or key})
    st.plotly_chart(fig, width="stretch", config=fg.CONFIG, theme=None, key=key)


def tile(name: str, width="stretch"):
    """A bordered dashboard tile (styled through its ``st-key-tile-*`` class)."""
    return st.container(border=True, key=f"tile-{name}", width=width)


def tile_head(takeaway: str) -> None:
    """A chart's one-line heading: its takeaway, computed from the plotted values."""
    st.markdown(f"<div class='dash-tile-head'><div class='dash-tile-title'>{html.escape(takeaway)}</div></div>",
                unsafe_allow_html=True)


# ----------------------------------------------------------------------------
# Sections
# ----------------------------------------------------------------------------
def _sync_models(run: BaselineRun, split: str, options: list[str]) -> None:
    """Keep the model filter valid across a split switch: "all" stays all (the refit joins or leaves), and a pick that
    does not exist on the new split (the refit on the validation split) is dropped."""
    prev, cur = st.session_state.get("_models_split"), st.session_state.get(MODELS)
    if cur is not None:
        if prev is not None and prev != split and set(cur) == set(cd.entries(run, prev)):
            st.session_state[MODELS] = list(options)
        elif any(e not in options for e in cur):
            st.session_state[MODELS] = [e for e in cur if e in options]
    st.session_state["_models_split"] = split



def tuning_view(run: BaselineRun, root: Path) -> None:
    """Random Forest before vs after fine-tuning on the chronological test (the d2b676d tuning run), or "Pending"."""
    t = get_tuning(root, run)
    folder = _rel(tuning_dir(root), root)
    with tile("finetune"):
        if not t.ready:
            tile_head("Random Forest fine-tuning: before vs after")
            if t.status == "invalid":
                st.error(f"**The files in `{folder}/` failed a check**, so nothing is shown. Reload results after a complete file update.\n\n" + "\n".join(f"- {e}" for e in t.errors))
            elif t.status == "incomplete":
                st.markdown(f"**Pending** · `{folder}/` is not complete yet; missing "
                            + ", ".join(f"`{f}`" for f in t.missing_files) + ".")
            else:
                st.markdown(f"**Pending** · waiting for `{folder}/`.")
            st.markdown("<div class='dash-empty'>Scores and confusion matrices of the GPU Random Forest before and "
                        "after tuning, on the chronological test, appear here once the tuning run's output is in that "
                        "folder. Use Reload results after updating the complete bundle.</div>", unsafe_allow_html=True)
            return
        a, b = t.metrics["after"], t.metrics["before"]
        scope(["GPU Random Forest (cuML)", f"{a['train_rows']:,} training reports",
               f"{t.test_rows:,} future-period test reports", f"{len(a['selected_features'])} features"])
        st.markdown("### Does tuning improve severe-case detection?")
        kpis([("Tuned Macro-F1", f"{a['macro_f1']:.3f}", f"Defaults {b['macro_f1']:.3f}"),
              ("Tuned severe-case recall", f"{a['more_severe_recall']:.1%}", f"Defaults {b['more_severe_recall']:.1%}"),
              ("Tuned accuracy", f"{a['accuracy']:.1%}", f"Defaults {b['accuracy']:.1%}")], compact=True)
        for w in t.warnings:
            st.warning(w)
        big, share, severe = ft.always_one_class(t)
        ref = ("Accuracy", share, f"All {big.lower()}<br>{share:.3f}")
        field, asc = sort_buttons("sort_tuning", ft.VARIANT_NAMES, None)
        bars = ft.tuning_bars(t)
        metric_order = (ordered(bars[bars.variant == field], "value", asc, "metric").metric.tolist() if field else
                        ["Macro-F1", "Recall · more severe", "Balanced accuracy", "ROC-AUC", "Accuracy"])
        bars = bars.assign(_order=bars.metric.map({m: i for i, m in enumerate(metric_order)})).sort_values("_order")
        chart(fg.fig_tuning(bars, "Scores", "", ft.VARIANT_NAMES, height=TUNING_HEIGHT, reference=ref),
              "tuning_bars", name="tuning_scores")
        st.caption("Confusion matrices: top number = share of the actual class; bottom number = accident count. The same 0–100% scale is used in both.")
        columns = st.columns(2, gap="large")
        for column, variant in zip(columns, ft.VARIANTS):
            with column:
                st.markdown(f"**{ft.VARIANT_NAMES[variant]}**")
                matrix = ft.labelled_matrix(t, variant)
                chart(fg.fig_confusion(matrix, cd.confusion_shares(matrix), "", "", height=280, compact=True),
                      f"tuning_matrix_{variant}", name=f"tuning_confusion_{variant}")
        above = all(share > float(t.metrics[v]["accuracy"]) for v in ft.VARIANTS)
        st.caption(f"Every prediction uses threshold 0.5 and only {severe:.1%} of the test accidents are more severe, so "
                   f"calling them all {big.lower()} already scores accuracy {share:.3f} (dotted line)"
                   + (", above both variants" if above else "") + ". Read macro-F1, balanced accuracy and recall, "
                   "not accuracy.")
        changed = ft.changed_params(t)
        what = ("Tuning changed " + ", ".join(f"{p} {x} → {y}" for p, x, y in changed)) if changed else "Tuning kept the defaults"
        st.caption(f"{what}. Chosen by mean macro-F1 over {a['cv_folds']} chronological folds of the training rows "
                   f"({t.configurations} settings scored); the test split was scored once, after the choice.")
        if t.failed:
            each, shared = ft.skipped_settings(t)
            n = len(each)
            st.caption(f"Excluded from selection: {n} setting{'s' if n > 1 else ''} without a complete CV score "
                       f"({ft.FAILED_REASON}): " + " · ".join(each)
                       + (f" (all with {shared})" if shared else "") + ".")
    with st.expander(f"Fine-tuning checks ({len(t.checks)} passed)"):
        st.markdown(f"`{_rel(t.root, root)}/`, written by `scripts/ml_random_forest.py` @ `{ft.SOURCE_COMMIT}`\n"
                    + "\n".join(f"- {x}" for x in t.checks))


def unavailable(run: BaselineRun, root: Path) -> None:
    st.error(f"The model bundle in `{_rel(run.root, root)}` is unavailable or failed validation.")
    for message in run.errors:
        st.write(message)
    st.caption("Restore the complete bundle, then use Reload results.")


def _model_key(model: str) -> str:
    return f"_checked_{model}"


def _save_models(models: list[str]) -> None:
    st.session_state[MODELS] = models
    st.query_params[MODELS] = models or [""]


def _models_changed(options: list[str]) -> None:
    chosen = [model for model in options if st.session_state[_model_key(model)]]
    _save_models(chosen)


def _all_models_changed(options: list[str]) -> None:
    _save_models(list(options) if st.session_state["_models_all"] else [])


def filters(run: BaselineRun) -> tuple[str, list[str], str]:
    with st.container():
        cohort, choices, result = st.columns([1.1, .8, 1.6], gap="medium", vertical_alignment="bottom")
        with cohort:
            split = st.segmented_control("Evaluation data", [VALIDATION, FROM_FIT],
                format_func=cd.SPLIT_NAMES.get, key=SPLIT,
                default=None if SPLIT in st.session_state else VALIDATION, required=True, bind="query-params") or VALIDATION
        options = cd.entries(run, split)
        if MODELS not in st.session_state:
            values = st.query_params.get_all(MODELS) if MODELS in st.query_params else options
            st.session_state[MODELS] = [model for model in options if model in values]
        _sync_models(run, split, options)
        chosen = [model for model in options if model in st.session_state[MODELS]]
        st.session_state["_models_all"] = len(chosen) == len(options)
        for model in options:
            st.session_state[_model_key(model)] = model in chosen
        with choices:
            with st.popover(f"Models · {len(chosen)} selected", key="models-menu", width="stretch"):
                st.checkbox("Select all models", key="_models_all", on_change=_all_models_changed, args=(options,))
                st.markdown("<hr style='margin:0;border-color:#d9e0e6'>", unsafe_allow_html=True)
                for model in options:
                    st.checkbox(model, key=_model_key(model), on_change=_models_changed, args=(options,))
        with result:
            view = st.segmented_control("Result view", ("Comparisons", "ROC & training", "Confusion matrices"),
                key=EVALUATION_VIEW, default=None if EVALUATION_VIEW in st.session_state else "Comparisons", required=True)
    return split, chosen, view


def _on_roc_select(key: str, split: str) -> None:
    points = st.session_state[key]["selection"]["points"]
    if not points:
        return
    point = points[-1]
    model = point.get("customdata")
    if isinstance(model, str) and model in compare.COLORS:
        st.session_state["_roc_inspection"] = (split, model, point["x"], point["y"])


def _clear_roc() -> None:
    st.session_state.pop("_roc_inspection", None)
    st.session_state["_roc_revision"] = st.session_state.get("_roc_revision", 0) + 1


def roc_chart(run, split, models) -> None:
    aucs = cd.roc_auc_table(run, split, models)
    inspection = st.session_state.get("_roc_inspection")
    if inspection and (inspection[0] != split or inspection[1] not in models):
        _clear_roc()
        inspection = None
    focus = inspection[1] if inspection else None
    if inspection:
        _, model, fpr, tpr = inspection
        auc = float(aucs.set_index("model").loc[model, "roc_auc"])
        st.markdown(f"**{model} · ROC-AUC {auc:.4f}**")
        st.caption(f"Clicked curve point: false-positive rate {fpr:.1%}; more-severe recall {tpr:.1%}. "
                   "Other curves are dimmed only in this chart.")
    else:
        st.caption("Click a curve point to identify its model and rates. Double-click a legend name to isolate its curve.")
    st.button("Show all ROC curves", key="clear_roc", on_click=_clear_roc, disabled=inspection is None)
    fig = compare.roc(cd.roc_curves(run, split, models), aucs, focus)
    fig.update_layout(meta={"chart": "roc"})
    key = f"roc_{split}_{st.session_state.get('_roc_revision', 0)}"
    st.plotly_chart(fig, width="stretch", config=fg.CONFIG, theme=None, key=key, selection_mode="points",
                    on_select=partial(_on_roc_select, key, split))


def matrices(run, split, data) -> None:
    st.caption("Rows = recorded class; columns = predicted class. Large number = percentage of that recorded class; "
               "small number = accident count. All matrices use the same 0–100% color scale.")
    with st.container(horizontal=True, gap="small"):
        for model in data.model:
            with tile(f"confusion-{model}", width=350):
                tile_head(model)
                matrix = cd.confusion_matrix(run, split, model)
                if matrix is None:
                    st.info("No verified confusion matrix is available for this model.")
                else:
                    chart(fg.fig_confusion(matrix, cd.confusion_shares(matrix), "", "", height=260, compact=True),
                          f"cm_{split}_{model}", name="confusion")


def baseline_view(run: BaselineRun, root: Path) -> None:
    split, models, view = filters(run)
    less, more = run.class_sizes[split]
    total = less + more
    label = "Validation" if split == VALIDATION else "Future-period test"
    if not models:
        st.info("Open Models and check at least one model.")
        return
    data = cd.comparison(run, split, models)
    best = data.loc[data.macro_f1.idxmax()]
    precise = data.loc[data.precision.idxmax()]
    detection = data.loc[data.recall.idxmax()]
    scope([f"{label} · {total:,} reports", f"{more:,} recorded severe ({more/total:.1%})", f"{len(models)} checked models"])
    headings = {"Comparisons": "Which models balance detection and reliable alerts?",
                "ROC & training": "How well do scores rank cases, and what did fitting cost?",
                "Confusion matrices": "Which errors does each model make?"}
    st.markdown("### "+headings[view])
    kpis([("Highest Macro-F1", f"{best.macro_f1:.3f}", best.model),
          ("Highest severe-case recall", f"{detection.recall:.1%}", detection.model),
          ("Highest alert precision", f"{precise.precision:.1%}", precise.model)], compact=True)
    if view == "Confusion matrices":
        matrices(run, split, data)
    elif view == "ROC & training":
        left, right = st.columns(2, gap="medium")
        with left, tile("roc"):
            tile_head("How well do models rank severe reports?")
            roc_chart(run, split, models)
        with right, tile("cost"):
            tile_head("Observed model fitting time")
            candidates = data[~data.refit]
            if candidates.empty:
                st.info("The refit uses more training rows, so its fitting time is excluded from this comparison.")
            else:
                field, asc = sort_buttons("sort_cost", {"fit_seconds": "Fit time", "macro_f1": "Macro-F1"}, ("fit_seconds", False))
                chart(compare.cost(ordered(candidates, field, asc, "model")), f"cost_{split}", name="cost")
            st.caption("Linear, zero-based time axis. These are individual fits on the same fit cohort, not controlled speed benchmarks. The refit uses more training rows and is excluded.")
    else:
        choices = {"macro_f1": "Macro-F1", "balanced_accuracy": "Balanced acc.",
                   "roc_auc_more_severe_3_4": "ROC-AUC", "recall": "Recall",
                   "precision": "Precision", "alarms_per_10000": "False alarms"}
        field, asc = sort_buttons("sort_comparison", choices, ("macro_f1", False))
        data = ordered(data, field, asc, "model")
        left, right = st.columns([1.05, 1], gap="medium")
        with left, tile("performance"):
            tile_head("Primary comparison · model scores")
            chart(compare.performance(data), f"performance_{split}", name="performance")
            st.caption("Three separate bars compare class-balanced F1, class-balanced recall and score ranking. All use the full 0–1 scale; higher is better.")
        with right, tile("errors"):
            tile_head("Severe detection and alert reliability")
            chart(compare.detection(data), f"detection_{split}", name="detection")
            st.caption("Recall = found / actual severe; precision = true severe / all model alerts. Each percentage is a separate bar; hover shows its exact numerator and denominator.")
        with tile("false-alarms"):
            tile_head("False-alarm review workload")
            chart(compare.false_alarms(data), f"false_alarms_{split}", name="false_alarms")
            st.caption("False alarms per 10,000 evaluated accident reports. This count-based scale is separate from the percentages above. All three comparisons share the same selected models and row order.")
    with st.expander("Metrics and counts for the checked models"):
        columns = ["model", "macro_f1", "balanced_accuracy", "roc_auc_more_severe_3_4", "accuracy", "recall", "precision", "tp", "fn", "fp", "tn"]
        st.dataframe(data[[c for c in columns if c in data]], hide_index=True, width="stretch")
        st.download_button("Download selected results", data.to_csv(index=False), "selected_model_results.csv", "text/csv")
    about(run, root)


def about(run: BaselineRun, root: Path) -> None:
    counts = run.counts
    with st.expander("Data sources, evaluation design and metric definitions"):
        st.markdown(
            f"**Evaluation design.** Six candidates were fitted on {counts['fit_sample']:,} earlier records. "
            f"Validation contains {counts['validation_sample']:,} separate records from a stratified random split "
            f"of the pre-boundary data. Validation macro-F1 selected {run.pipeline_pick}, which was refitted on "
            f"{counts['development_sample']:,} development records. The future-period test contains "
            f"{counts['chronological_test_sample']:,} records and was not used for selection. Candidate test results "
            "come from the fit-only models; the refit is labeled separately.\n\n"
            "**Error counts.** A missed severe accident is an actual more-severe record labeled less severe. "
            "A false alarm is an actual less-severe record labeled more severe. The outcome bars show recall over actual severe cases, "
            "precision over model alerts, and false-alarm workload per 10,000 evaluated reports. This is a report-based workload comparison, "
            "not population accident risk. Confusion-matrix percentages use each actual class as their denominator.\n\n"
            "**Verified matrices.** The refit's confusion matrix is stored. Candidate matrices are reconstructed "
            "from the stored accuracy, balanced accuracy and class supports, then verified against the remaining "
            "metrics and ROC counts. An inconsistent matrix is not plotted.\n\n"
            "**Saved results.** ROC curves use the stored display points; AUCs shown on hover come from the metrics files. "
            "Individual prediction scores are not included for every model, so this page does not simulate new "
            "thresholds, calibration or precision–recall curves. Training times are individual observed fits. "
            "A refit trained on more rows is excluded from the cost comparison.\n\n"
            f"Source: `{_rel(run.root, root)}` · team commit `{run.run.get('source', {}).get('commit', '')[:7]}`.")
        st.markdown(GLOSSARY)
        st.markdown(f"**Result checks: {len(run.checks)} passed**\n" + "\n".join(f"- {x}" for x in run.checks))
        for warning in run.warnings:
            st.warning(warning)
