"""Evaluation and explanation views for the packaged analytics app."""
from __future__ import annotations

import hashlib
import html
import os
from functools import partial
from pathlib import Path

import streamlit as st

from . import chart_data as cd
from . import explain as ex
from . import figures as fg
from . import finetune as ft
from .data import FILES, FROM_FIT, METRICS, VALIDATION, BaselineRun, fingerprint, import_in_progress, load_run

SPLIT, METRIC, MODELS, MODEL, VIEW = "split", "metric", "models", "model", "view"
FEATURE, RECORD = "feature", "record"
CHART_HEIGHT = 430
TUNING_HEIGHT = 400
EXPLAIN_HEIGHT = 400

STYLE = """<style>
.block-container{padding-top:2rem;padding-bottom:2.5rem;max-width:1600px}
[data-testid="stHorizontalBlock"]{flex-wrap:wrap;row-gap:1rem}
[data-testid="stColumn"]{min-width:0}
@media(max-width:800px){[data-testid="stColumn"]{flex:1 1 100%;width:100%}}
.dash-head{display:flex;justify-content:space-between;align-items:flex-end;gap:.5rem 2rem;flex-wrap:wrap}
.dash-title{font-size:1.65rem;font-weight:650;color:#edf3fb;line-height:1.3;margin:0}
.dash-sub{font-size:.95rem;color:#adc0d7;margin:.15rem 0 0}
.dash-status{font-size:.86rem;color:#adc0d7;white-space:nowrap;padding-bottom:.15rem}
.dash-status b{color:#edf3fb;font-weight:600}
.dash-dot{display:inline-block;width:.55rem;height:.55rem;border-radius:50%;margin-right:.4rem}
.dash-focus{display:flex;align-items:center;gap:.35rem .7rem;flex-wrap:wrap;min-height:2.5rem}
.dash-focus .where{font-size:.92rem;color:#adc0d7}
.dash-context{font-size:.92rem;color:#adc0d7;margin:.1rem 0 .1rem}
.st-key-model [data-baseweb="select"]>div{font-size:1.1rem;font-weight:650}
.dash-chip{font-size:.76rem;font-weight:600;color:#edf3fb;border:1px solid #2a3c55;border-radius:999px;
  padding:.05rem .55rem;background:#111f35}
[class*="st-key-tile-"],[data-testid="stMetric"],[data-testid="stExpander"] details{background:#111f35}
[data-testid="stMetric"]{padding:.55rem .9rem}
[data-testid="stMetricLabel"] p{font-size:.86rem;color:#adc0d7}
[data-testid="stMetricValue"]{font-size:1.6rem;font-weight:600;color:#edf3fb}
.dash-tile-title{font-size:15px;font-weight:650;color:#edf3fb;line-height:1.35;margin:0}
.dash-tile-sub{font-size:12.5px;color:#adc0d7;margin:.15rem 0 .4rem}
.dash-tile-head{min-height:2.7em;margin-bottom:.2rem}
.dash-empty{color:#adc0d7;font-size:.92rem;margin:.2rem 0 .4rem}
.dash-findings{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:.5rem 1.75rem;
  margin:.1rem 0 .35rem;padding:.2rem 0 .75rem;border-bottom:1px solid #2a3c55}
@media (max-width:1100px){.dash-findings{grid-template-columns:repeat(2,minmax(0,1fr))}}
@media (max-width:560px){.dash-findings{grid-template-columns:minmax(0,1fr)}}
.dash-find .lead{font-size:1.3rem;font-weight:650;color:#edf3fb;font-variant-numeric:tabular-nums;line-height:1.25}
.dash-find .txt{font-size:.86rem;color:#adc0d7;line-height:1.35;margin-top:.1rem}
.dash-key{display:flex;flex-wrap:wrap;gap:.25rem 1.25rem;font-size:.8rem;color:#adc0d7;margin:-.35rem 0 .2rem}
.dash-key span{display:inline-flex;align-items:center;gap:.4rem;white-space:nowrap}

.st-key-models div:has(> [data-testid="stMultiSelectTagsContainer"]){max-height:none}
@media(max-width:700px){
:is(.st-key-tile-ranking,.st-key-tile-importance,.st-key-tile-dependence) [data-testid="stElementContainer"]:has(.stPlotlyChart){overflow-x:auto}
:is(.st-key-tile-ranking,.st-key-tile-importance,.st-key-tile-dependence) [data-testid="stFullScreenFrame"]:has(.stPlotlyChart){min-width:600px}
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
# Paths, cached loading and the change watcher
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


def _on_select(key: str, models: list, by: str, target: str = MODEL, curves: tuple | None = None) -> None:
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


def chart(fig, key: str, models: list | None = None, by: str = "point", name: str = "", target: str = MODEL,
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


def _swatch(kind: str) -> str:
    c, o = fg.ACCENT, fg.OTHER_LINE
    body = {
        "chosen": f"<rect x='1' y='2' width='20' height='8' rx='2' fill='{c}'/>",
        "other": f"<rect x='1' y='2' width='20' height='8' rx='2' fill='{fg.OTHER}'/>",
        "tree": f"<line x1='1' y1='6' x2='25' y2='6' stroke='{o}' stroke-width='2'/><circle cx='13' cy='6' r='3.5' fill='{o}'/>",
        "linear": f"<line x1='1' y1='6' x2='25' y2='6' stroke='{o}' stroke-width='2' stroke-dasharray='5 3'/>"
                  f"<path d='M13 1.5 17.5 6 13 10.5 8.5 6Z' fill='{o}'/>",
        "refit": f"<line x1='1' y1='6' x2='25' y2='6' stroke='{o}' stroke-width='2' stroke-dasharray='1.5 2.5'/>"
                 f"<circle cx='13' cy='6' r='3.5' fill='#111f35' stroke='{o}' stroke-width='1.6'/>",
    }[kind]
    return f"<svg width='26' height='12' viewBox='0 0 26 12' aria-hidden='true'>{body}</svg>"


def colour_key(split: str) -> str:
    """One key for every chart on the page."""
    items = [("chosen", "Focus model"), ("other", "Other models"), ("tree", "Tree ensemble"), ("linear", "Linear model")]
    if split == FROM_FIT:
        items.append(("refit", "Refit on fit + validation (hatched bar)"))
    return "<div class='dash-key'>" + "".join(f"<span>{_swatch(k)}{t}</span>" for k, t in items) + "</div>"


def key_findings(run: BaselineRun) -> None:
    st.markdown("<div class='dash-findings'>" + "".join(
        f"<div class='dash-find'><div class='lead'>{html.escape(f['lead'])}</div><div class='txt'>{html.escape(f['text'])}</div>"
        "</div>" for f in cd.findings(run)) + "</div>", unsafe_allow_html=True)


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


def filters(run: BaselineRun) -> tuple[str, str, list[str]]:
    with st.container(horizontal=True, gap="medium", vertical_alignment="bottom"):
        split = st.segmented_control("Evaluated on", [VALIDATION, FROM_FIT], format_func=cd.SPLIT_NAMES.get, key=SPLIT,
                                     default=None if SPLIT in st.session_state else VALIDATION, required=True, bind="query-params") or VALIDATION
        metric = st.selectbox("Ranked by", list(METRICS), format_func=lambda m: METRICS[m]["label"], key=METRIC,
                              bind="query-params", width=220)
    options = cd.entries(run, split)
    _sync_models(run, split, options)
    default = {} if MODELS in st.session_state else {"default": options}
    chosen = st.multiselect("Models", options, key=MODELS, select_all=True, bind="query-params", wrap=True,
                            placeholder="Choose models to compare", **default)
    st.markdown(colour_key(split), unsafe_allow_html=True)
    return split, metric, [e for e in options if e in (chosen or [])]


def default_focus(run: BaselineRun, split: str, metric: str, models: list[str]) -> str:
    """The pipeline's pick when it is among ``models``, else the best of them on the ranking metric."""
    if run.pipeline_pick in models:
        return run.pipeline_pick
    return cd.only(cd.ranking(run, split, metric), models)["model"].iloc[0]


def focus_bar(run: BaselineRun, split: str, metric: str, models: list[str]) -> str:
    """The focus model (a select box; a click on a chart sets it too), its split and the selection-rule chips."""
    current = st.session_state.get(MODEL, st.query_params.get(MODEL))
    if current not in models:
        st.session_state[MODEL] = default_focus(run, split, metric, models)
    with st.container(horizontal=True, gap="small", vertical_alignment="center"):
        entry = st.selectbox("Focus model", models, key=MODEL, bind="query-params", label_visibility="collapsed",
                             width=280)
        model, _ = cd.source(run, split, entry)
        chips = []
        if model == run.pipeline_pick:
            chips.append("<span class='dash-chip' title='Highest validation macro-F1; refit and tested by the pipeline'>"
                         "Pipeline rule pick</span>")
        if model == run.benchmark_pick:
            chips.append("<span class='dash-chip' title='Highest weighted validation score in the team benchmark'>"
                         "Team benchmark pick</span>")
        where = cd.split_title(split, run) + (" · refit on fit + validation" if cd.is_refit(run, entry) else "")
        st.markdown(f"<div class='dash-focus'><span class='where'>{where}</span>{''.join(chips)}</div>",
                    unsafe_allow_html=True)
    return entry


def score_tiles(run: BaselineRun, split: str, entry: str) -> None:
    file = FILES["selected"] if cd.is_refit(run, entry) else FILES["validation" if split == VALIDATION else "chronological"]
    cm = cd.confusion_matrix(run, split, entry)
    with st.container(horizontal=True, gap="small"):
        for k in cd.kpis(run, split, entry):
            if k["source"] == "file":
                tip = f"{k['label']} = {k['value']:.6f} ({file})."
            else:
                m = cm.to_numpy()
                num, den = (m[1, 1], m[1].sum()) if k["column"] == "recall" else (m[1, 1], m[:, 1].sum())
                stored = cd.is_refit(run, entry)
                tip = (f"{num:,} / {den:,} = {k['value']:.6f}, from the "
                       + ("stored confusion matrix." if stored else "confusion matrix rebuilt from accuracy and "
                          "balanced accuracy (see About the data)."))
            st.metric(k["label"], f"{k['value']:.3f}", border=True, width="stretch", help=tip)


def charts(run: BaselineRun, split: str, metric: str, models: list[str], entry: str) -> None:
    info = METRICS[metric]
    label = info["label"]
    axis = f"{label} ({'higher' if info['higher'] else 'lower'} is better)"
    shown = hashlib.md5("|".join(models).encode()).hexdigest()[:8]  # a new model set starts a fresh chart selection
    c1, c2 = st.columns([1, 2], gap="medium")
    with c1, tile("confusion"):
        cm = cd.confusion_matrix(run, split, entry)
        if cm is None:
            tile_head(f"No verified confusion matrix for {entry}")
            st.info("See the warning under About the data.")
        else:
            tile_head(cd.confusion_takeaway(entry, cm))
            chart(fg.fig_confusion(cm, cd.confusion_shares(cm), "", "", height=CHART_HEIGHT), f"cm_{split}_{entry}",
                  name="confusion")
    with c2, tile("ranking"):
        d = cd.scorecard(run, split, metric, models)
        tile_head(cd.ranking_takeaway(d, metric))
        fig = fg.fig_scorecard(d, label if info["higher"] else f"{label} (lower is better)", cd.metric_axis_max(run, metric),
                               entry, height=CHART_HEIGHT)
        chart(fig, f"rank_{split}_{metric}_{entry}_{shown}", list(d["model"]), by="point", name="ranking")
    c3, c4 = st.columns(2, gap="medium")
    with c3, tile("roc"):
        aucs = cd.only(cd.roc_auc_table(run, split), models)
        tile_head(cd.roc_takeaway(aucs))
        chart(fg.fig_roc(cd.only(cd.roc_curves(run, split), models), aucs, "", "", entry, height=CHART_HEIGHT),
              f"roc_{split}_{entry}_{shown}", name="roc")
    with c4, tile("cost"):
        d = cd.only(cd.cost_points(run, split, metric), models)  # the candidates; the refit was fitted on more rows
        if d.empty:
            tile_head("Fit time")
            st.markdown("<div class='dash-empty'>The refit has no point here: it was fitted on more rows (fit + "
                        "validation), so its fit time is not comparable.</div>", unsafe_allow_html=True)
        else:
            tile_head(cd.cost_takeaway(d, metric))
            # With the refit as focus no point matches it, so all stay grey (blue would read as "focus").
            fig = fg.fig_cost(d, "", "", axis, info["bounded"], entry, height=CHART_HEIGHT)
            chart(fig, f"cost_{split}_{metric}_{entry}_{shown}", list(d["model"]), by="curve", name="cost")
            if cd.is_refit(run, entry):
                st.caption("The refit is not on this chart: it was fitted on more rows.")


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
        b1, b2 = st.columns(2, gap="medium")
        big, share, severe = ft.always_one_class(t)
        with b1:
            ref = ("Accuracy", share, f"All {big.lower()}<br>{share:.3f}")
            chart(fg.fig_tuning(ft.tuning_bars(t), "Scores", "", ft.VARIANT_NAMES, height=TUNING_HEIGHT, reference=ref),
                  "tuning_bars", name="tuning_scores")
        with b2:
            pairs = [(ft.VARIANT_NAMES[v], cm, cd.confusion_shares(cm)) for v in ft.VARIANTS
                     for cm in [ft.labelled_matrix(t, v)]]
            chart(fg.fig_confusion_pair(pairs, "Confusion matrices", "", height=TUNING_HEIGHT), "tuning_matrices",
                  name="tuning_matrices")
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


def about(run: BaselineRun, root: Path) -> None:
    src, s = run.run.get("source") or {}, run.summary
    weights = ", ".join(f"{r.metric} {r.weight:g}" for r in cd.benchmark_weights(run).itertuples())
    bench = cd.benchmark_scores(run)
    scores = ", ".join(f"{r.model} {r.value:.3f}" for r in bench.itertuples())
    c = run.counts
    sizes = run.class_sizes
    rebuilt = (f"validation {sizes[VALIDATION][1]:,} more / {sizes[VALIDATION][0]:,} less severe; chronological test "
               f"{sizes[FROM_FIT][1]:,} / {sizes[FROM_FIT][0]:,}") if sizes else ""
    with st.expander("About the data, the selection rules and the metrics"):
        st.markdown(
            f"**Data.** Bundle `{_rel(run.root, root)}`, imported {run.run.get('created_utc', 'at an unrecorded time')} from "
            f"`{src.get('repository', '')}` branch `{src.get('branch', '')}` @ `{str(src.get('commit', ''))[:7]}`. "
            f"Seed {s.get('seed')}, {s.get('feature_count')} onset-only features ({s.get('leakage_control', '')}). "
            f"The six candidates are trained on the fit split ({c['fit_sample']:,} rows) and compared on the validation "
            f"split ({c['validation_sample']:,}); both are a random split, stratified by Severity, of the rows before the "
            f"chronological boundary. The selected model is then refit on fit + validation ({c['development_sample']:,}) "
            f"and scored once on the chronological test ({c['chronological_test_sample']:,} rows); that refit is the "
            f"*(refit)* entry. The chronological test numbers of the six candidates come from the fit-split models.\n\n"
            f"**Selection rules.** Two rules exist, and the dashboard keeps them apart. The pipeline rule refits the model "
            f"with the highest validation macro-F1 (`{FILES['summary']}`, `selected_model` = {run.pipeline_pick}). "
            f"The team benchmark ranks the models by a weighted validation score (`{FILES['decision']}`, pick = "
            f"{run.benchmark_pick}): each weighted metric is scaled across the six models (best = 1, worst = 0) and "
            f"summed with the weights {weights}. Scores: {scores}. The score is relative to these six models.\n\n"
            f"**Confusion matrices.** The pipeline stores one matrix, for the refit model (`{FILES['confusion']}`). For "
            f"the other entries the loader rebuilds the four counts from the metrics file: with two classes, accuracy, "
            f"balanced accuracy and the two class sizes fix them exactly. The class sizes ({rebuilt}) are the only ones "
            f"at which every model's scores are whole record counts and every stored ROC point is a whole count; the test "
            f"sizes equal the classification report's support. Each rebuilt matrix reproduces its file's macro-F1 and "
            f"weighted F1, and the method reproduces the stored refit matrix exactly. If a check fails, no rebuilt "
            f"matrix is shown.\n\n"
            f"**Charts.** Values come straight from `data/ml_binary/ml_baseline/`; hover a bar or a point for its value "
            f"to six decimals. ROC curves are drawn from the stored points in `{FILES['roc']}` (thinned by the importer "
            f"to at most {(run.run.get('roc_thinning') or {}).get('max_points_per_curve', 400)} points per curve); the "
            f"legend shows the ROC-AUC from the metrics files. The fit-time chart shows the six candidates only: the "
            f"refit was fitted on the larger development split. Feature importance and SHAP are on the Random "
            f"Forest tab.")
        st.markdown("**Metrics**" + GLOSSARY)
        st.markdown(f"**Data checks ({len(run.checks)} passed)**\n" + "\n".join(f"- {x}" for x in run.checks))
        for w in run.warnings:
            st.warning(w)


def unavailable(run: BaselineRun, root: Path) -> None:
    st.error(f"The model bundle in `{_rel(run.root, root)}` is unavailable or failed validation.")
    for message in run.errors:
        st.write(message)
    st.caption("Restore the complete bundle, then use Reload results.")


def baseline_view(run: BaselineRun, root: Path) -> None:
    key_findings(run)
    split, metric, models = filters(run)
    if not models:
        st.info("Choose at least one model to compare.")
    else:
        entry = focus_bar(run, split, metric, models)
        score_tiles(run, split, entry)
        charts(run, split, metric, models, entry)
    about(run, root)
