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
from .data import FROM_FIT, VALIDATION, BaselineRun, fingerprint, load_run

SPLIT, MODELS = "split", "models"
FEATURE, RECORD = "feature", "record"
TUNING_HEIGHT = 470
EXPLAIN_HEIGHT = 480

STYLE = """<style>
.block-container{padding-top:2rem;padding-bottom:2.5rem;max-width:1700px}
[data-testid="stHorizontalBlock"]{flex-wrap:wrap;row-gap:1rem}
[data-testid="stColumn"]{min-width:0}
@media(max-width:850px){[data-testid="stColumn"]{flex:1 1 100%;width:100%}}
[class*="st-key-tile-"],[data-testid="stExpander"] details{background:#111f35}
.dash-context{font-size:1rem;color:#adc0d7;margin:.2rem 0 .6rem;line-height:1.5}
.dash-tile-title{font-size:19px;font-weight:650;color:#edf3fb;line-height:1.4;margin:0}
.dash-tile-sub{font-size:16px;color:#adc0d7;margin:.4rem 0 .7rem;line-height:1.5}
.dash-tile-head{min-height:2.5em;margin-bottom:.35rem}
.dash-empty{color:#adc0d7;font-size:1rem;margin:.3rem 0 .6rem}
.eval-cohort{font-size:18px;color:#edf3fb;margin:.8rem 0 .35rem;line-height:1.5}
.eval-cohort span{color:#adc0d7;margin-left:.6rem}
@media(max-width:700px){
:is(.st-key-tile-importance,.st-key-tile-dependence) [data-testid="stElementContainer"]:has(.stPlotlyChart){overflow-x:auto}
:is(.st-key-tile-importance,.st-key-tile-dependence) [data-testid="stFullScreenFrame"]:has(.stPlotlyChart){min-width:620px}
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


def _on_select(key: str, models: list, by: str, target: str = FEATURE, curves: tuple | None = None) -> None:
    """Chart click -> ``st.session_state[target]`` (the chosen model, or the chosen feature). ``by`` = 'point' (a point
    per option, in ``models`` order) or 'curve' (a trace per option); ``None`` marks a mark that is no option, such as
    the chance line. With ``curves``, clicks on other traces are ignored."""
    try:
        points = st.session_state[key]["selection"]["points"]
    except (KeyError, TypeError):
        return
    if not points:
        return
    p = points[0]
    if curves is not None and p.get("curve_number") not in curves:
        return
    i = p.get("point_index", p.get("point_number")) if by == "point" else p.get("curve_number")
    if not isinstance(i, int) or not 0 <= i < len(models) or models[i] is None:
        return
    st.session_state[target] = models[i]


def chart(fig, key: str, models: list | None = None, by: str = "point", name: str = "", target: str = FEATURE,
          curves: tuple | None = None) -> None:
    """A Plotly chart; with ``models`` a click on a mark chooses that option (a model, or with ``target=FEATURE`` a
    feature) across the page. ``name`` is stored in the figure's ``layout.meta`` (it identifies the chart in tests;
    nothing is drawn)."""
    fig.update_layout(meta={"chart": name or key})
    if models is None:
        st.plotly_chart(fig, width="stretch", config=fg.CONFIG, theme=None, key=key)
    else:
        st.plotly_chart(fig, width="stretch", config=fg.CONFIG, theme=None, key=key, selection_mode="points",
                        on_select=partial(_on_select, key, models, by, target, curves))


def tile(name: str):
    """A bordered dashboard tile (styled through its ``st-key-tile-*`` class)."""
    return st.container(border=True, key=f"tile-{name}")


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


def _choice(key: str, options: list[str], default: str, fmt=str) -> str:
    """The current value of a select box bound to the URL; ``default`` when unset or not an option. The URL holds the
    label the box shows (``fmt`` of the option), so a shared link is read back through that label."""
    current = st.session_state.get(key)
    if current is None and key in st.query_params:
        shown = {fmt(o): o for o in options}
        current = shown.get(st.query_params[key], st.query_params[key])
    if current not in options:
        current = default
    st.session_state[key] = current
    return current


def explain_view(run: BaselineRun, root: Path) -> None:
    """Global importance (two measures), the chosen feature's SHAP dependence and one accident's SHAP waterfall."""
    e = get_explain(root, run)
    if not e.ready:
        with tile("explain"):
            tile_head("Feature importance and SHAP")
            if e.status == "invalid":
                st.error("**The importance or SHAP files failed a check**, so nothing is shown.\n\n"
                         + "\n".join(f"- {x}" for x in e.errors))
            else:
                st.markdown("<div class='dash-empty'>Not in this bundle: "
                            + ", ".join(f"<code>{html.escape(f)}</code>" for f in e.missing_files) + ".</div>",
                            unsafe_allow_html=True)
        return
    names = e.feature_names
    feature = _choice(FEATURE, names, names[0], ex.label)
    st.markdown(f"<div class='dash-context'>SHAP: {ex.SHAP_MODEL}, {e.cohort_rows:,} random chronological-test "
                f"accidents · Impurity importance: {html.escape(e.importance_label)}</div>", unsafe_allow_html=True)
    with tile("importance"):
        d = ex.importance_rows(e, feature)
        tile_head(ex.importance_takeaway(e))
        fig = fg.fig_importance(d, feature, f"Mean |SHAP| · {ex.SHAP_MODEL}", f"Impurity importance · {e.importance_short}",
                                height=EXPLAIN_HEIGHT)
        chart(fig, f"imp_{feature}", list(d["feature"]), by="point", name="importance", target=FEATURE)
    c1, c2 = st.columns(2, gap="medium")
    with c1, tile("dependence"):
        dep = ex.dependence(e, feature)
        tile_head(ex.dependence_takeaway(dep))
        st.selectbox("Feature", names, key=FEATURE, format_func=ex.label, bind="query-params",
                     label_visibility="collapsed", width=260)
        if dep.kind == "numeric":
            fig = fg.fig_shap_numeric(dep.points, dep.bins, dep.label, height=EXPLAIN_HEIGHT)
        else:
            fig = fg.fig_shap_groups(dep.groups, height=EXPLAIN_HEIGHT)
        chart(fig, f"dep_{feature}", name="dependence")
        if dep.shown < dep.total:
            st.caption(f"The {dep.shown} most common of {dep.total} groups.")
    with c2, tile("record"):
        recs = ex.records(e).set_index("row_id", drop=False)
        name = lambda r: ex.record_name(recs.loc[r])  # noqa: E731
        rid = _choice(RECORD, list(recs.index), ex.default_record(e), name)
        rec = recs.loc[rid]
        steps = ex.waterfall(e, rid)
        tile_head(ex.record_takeaway(rec, steps))
        st.selectbox("Accident", list(recs.index), key=RECORD, format_func=name, bind="query-params",
                     label_visibility="collapsed", width=340)
        fig = fg.fig_waterfall(steps, e.base_value, float(rec["p"]), ex.THRESHOLD, height=EXPLAIN_HEIGHT)
        chart(fig, f"wf_{rid}_{feature}", list(steps["feature"]), by="point", name="waterfall", target=FEATURE, curves=(0,))
    with st.expander(f"Explainability checks ({len(e.checks)} passed)"):
        st.markdown(f"`{_rel(e.root, root)}/{ex.IMPORTANCE_DIR}/` and `{_rel(e.root, root)}/{ex.SHAP_DIR}/`\n"
                    + "\n".join(f"- {x}" for x in e.checks))
        for w in e.warnings:
            st.warning(w)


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
        move = "raises" if a["macro_f1"] > b["macro_f1"] else ("lowers" if a["macro_f1"] < b["macro_f1"] else "keeps")
        tile_head(f"Fine-tuning {move} Random Forest macro-F1 from {b['macro_f1']:.3f} to {a['macro_f1']:.3f}")
        st.markdown(f"<div class='dash-tile-sub'>GPU Random Forest (cuML), {len(a['selected_features'])} selected "
                    f"features, trained on {a['train_rows']:,} rows · chronological test split, {t.test_rows:,} rows · "
                    "not the baseline Random Forest</div>", unsafe_allow_html=True)
        for w in t.warnings:
            st.warning(w)
        big, share, severe = ft.always_one_class(t)
        ref = ("Accuracy", share, f"All {big.lower()}<br>{share:.3f}")
        chart(fg.fig_tuning(ft.tuning_bars(t), "Scores", "", ft.VARIANT_NAMES, height=TUNING_HEIGHT, reference=ref),
              "tuning_bars", name="tuning_scores")
        st.caption("Confusion matrices: top number = share of the actual class; bottom number = accident count. The same 0–100% scale is used in both.")
        columns = st.columns(2, gap="large")
        for column, variant in zip(columns, ft.VARIANTS):
            with column:
                st.markdown(f"**{ft.VARIANT_NAMES[variant]}**")
                matrix = ft.labelled_matrix(t, variant)
                chart(fg.fig_confusion(matrix, cd.confusion_shares(matrix), "", "", height=440),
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


def filters(run: BaselineRun) -> tuple[str, list[str]]:
    with st.container(border=True):
        cohort, choices = st.columns([1, 2], gap="large", vertical_alignment="bottom")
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
            st.markdown("**Models to compare**")
            with st.popover(f"{len(chosen)} model{'s' if len(chosen) != 1 else ''} selected", key="models-menu", width="stretch"):
                st.checkbox("Select all models", key="_models_all", on_change=_all_models_changed, args=(options,))
                st.markdown("<hr style='margin:0;border-color:#2a3c55'>", unsafe_allow_html=True)
                for model in options:
                    st.checkbox(model, key=_model_key(model), on_change=_models_changed, args=(options,))
    return split, chosen


def baseline_view(run: BaselineRun, root: Path) -> None:
    split, models = filters(run)
    less, more = run.class_sizes[split]
    total = less + more
    label = "Validation data" if split == VALIDATION else "Future-period test data"
    st.markdown(f"<div class='eval-cohort'><b>{label}</b><span>{total:,} accidents · {more:,} more severe ({more/total:.1%})</span></div>",
                unsafe_allow_html=True)
    if split == VALIDATION:
        st.caption("Used to compare candidate models before selecting a final model. The future-period test is shown separately.")
    else:
        boundary = run.cleaning.get("holdout_start", "the chronological boundary")
        st.caption(f"Unseen accidents from {boundary}. These results were not used to choose the model. A refit uses fit + validation rows; candidates use the fit rows only.")
    st.caption(f"Predicting every accident as less severe would already give {less/total:.1%} accuracy. Compare class-balanced scores and the missed-severe/false-alarm trade-off instead of accuracy alone.")
    if not models:
        st.info("Check at least one model in Models to compare.")
        return
    data = cd.comparison(run, split, models)
    left, right = st.columns(2, gap="medium")
    with left, tile("performance"):
        tile_head("Compare model performance")
        st.caption("Class-balanced scores and ranking quality · higher is better")
        chart(compare.performance(data), f"performance_{split}", name="performance")
    with right, tile("errors"):
        tile_head("Compare missed severe accidents and false alarms")
        st.caption("Both use the same denominator: 10,000 evaluated accidents · lower is better")
        if {"missed_per_10000", "alarms_per_10000"}.issubset(data.columns):
            chart(compare.errors(data.dropna(subset=["missed_per_10000", "alarms_per_10000"])), f"errors_{split}", name="errors")
        else:
            st.info("Verified confusion counts are not available.")
    left, right = st.columns(2, gap="medium")
    with left, tile("roc"):
        tile_head("ROC curves across score thresholds")
        st.caption("Compare ranking quality independently of the displayed hard-label predictions. The diagonal represents chance.")
        chart(compare.roc(cd.roc_curves(run, split, models), cd.roc_auc_table(run, split, models)),
              f"roc_{split}", name="roc")
    with right, tile("cost"):
        tile_head("Training time and macro-F1")
        st.caption("One observed fit per candidate · fitting time is not a controlled speed benchmark")
        candidates = data[~data.refit]
        if candidates.empty:
            st.info("The refit uses more training rows, so its fitting time is excluded from this comparison.")
        else:
            chart(compare.cost(candidates), f"cost_{split}", name="cost")
        if data.refit.any():
            st.caption("The refit is excluded here because it was trained on the larger development set.")
    st.markdown("### Confusion matrices")
    st.caption("Rows = actual class; columns = predicted class. Top number = share of the actual class; bottom number = accident count. Every matrix uses the same 0–100% color scale.")
    ordered = list(data.model)
    for start in range(0, len(ordered), 2):
        row = ordered[start:start+2]
        columns = st.columns(len(row), gap="medium")
        for column, model in zip(columns, row):
            with column, tile(f"confusion-{model}"):
                tile_head(model)
                matrix = cd.confusion_matrix(run, split, model)
                if matrix is None:
                    st.info("No verified confusion matrix is available for this model.")
                else:
                    chart(fg.fig_confusion(matrix, cd.confusion_shares(matrix), "", "", height=440),
                          f"cm_{split}_{model}", name="confusion")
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
            "A false alarm is an actual less-severe record labeled more severe. The grouped error chart divides each "
            "count by the entire evaluation cohort and scales to 10,000 reports. This is a report-based workload comparison, "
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
