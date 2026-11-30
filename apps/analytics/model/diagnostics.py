"""RF prediction diagnostics from observed labels and saved scores, with explicit units."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from . import cohorts as co, explain as ex, figures as fg
from .controls import kpis, ordered, sort_buttons
from .impact import count_plot

METRICS = (("recall", "Severe<br>recall"), ("precision", "Alert<br>precision"),
           ("balanced_accuracy", "Balanced<br>accuracy"), ("severe_f1", "Severe<br>F1"))


def performance_map(data):
    columns = [key for key, _ in METRICS]
    labels = [name for _, name in METRICS]
    values = data[columns].to_numpy(float)
    fig = go.Figure(go.Heatmap(z=values, x=labels, y=data.group, zmin=0, zmax=1,
        colorscale=fg.SEQUENTIAL, showscale=True, xgap=4, ygap=4,
        colorbar=dict(orientation="h", y=1.03, yanchor="bottom", x=.5, xanchor="center", len=.65,
                      thickness=8, tickvals=[0, .5, 1], ticktext=["0%", "50%", "100%"], tickfont_size=12),
        hovertemplate="<b>%{y}</b><br>%{x}: %{z:.1%}<extra></extra>"))
    for i, row in enumerate(data.itertuples()):
        for j, label in enumerate(labels):
            value = values[i, j]
            fig.add_annotation(x=label, y=row.group, text=f"{value:.1%}" if np.isfinite(value) else "—",
                showarrow=False, font=dict(size=17, color="#091321" if value > .55 else fg.INK))
    fg._style(fig, "", "", max(360, 120+55*len(data)))
    fig.update_layout(margin=dict(l=8, r=8, t=55, b=85))
    fig.update_yaxes(type="category", categoryorder="array", categoryarray=list(data.group), autorange="reversed",
        tickvals=list(data.group), ticktext=[f"{r.group}<br><span style='font-size:12px'>n={r.n:,}; severe={r.severe:,}</span>" for r in data.itertuples()])
    fig.update_xaxes(title="Prediction metric (%) · higher is better", tickangle=0, tickfont_size=14)
    return fig


def score_distribution(frame, score, threshold=.5):
    """Separate actual-class panels share score bins, percentage scales and reference lines."""
    edges = np.linspace(0, 1, 21)
    centres = (edges[:-1]+edges[1:])*50
    classes = ((0, "Recorded less severe", "#85b9f4"), (1, "Recorded more severe", "#f3bf6a"))
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, shared_yaxes=True, vertical_spacing=.17,
        subplot_titles=[f"{name} · n={int((frame.y_true == actual).sum()):,}" for actual, name, _ in classes])
    high = 0
    for row, (actual, name, color) in enumerate(classes, 1):
        sample = frame.loc[frame.y_true == actual, "p_more_severe"]
        if sample.empty:
            continue
        counts, _ = np.histogram(sample, edges)
        shares = counts/len(sample)*100
        high = max(high, float(shares.max()))
        fig.add_trace(go.Bar(x=centres, y=shares, width=4.8,
            marker_color=color, name=name,
            customdata=np.c_[counts, edges[:-1]*100, edges[1:]*100],
            hovertemplate="Score %{customdata[1]:.0f}–%{customdata[2]:.0f}%<br>%{customdata[0]:,.0f} reports"
                          "<br>%{y:.1f}% of this recorded class<extra></extra>"), row=row, col=1)
    fg._style(fig, "", "", 440)
    fig.update_layout(barmode="group", margin=dict(l=8, r=18, t=30, b=60))
    fig.update_annotations(x=0, xanchor="left", font=dict(size=15, color=fg.INK))
    for row in (1, 2):
        fig.add_vline(x=threshold*100, line=dict(color=fg.REF, dash="dot", width=1.5), row=row, col=1)
        fig.add_vline(x=score*100, line=dict(color=fg.INK, width=2.5), row=row, col=1)
    fig.update_xaxes(range=[0, 100], tickvals=[0, 25, 50, 75, 100], ticksuffix="%", tickangle=0)
    fig.update_xaxes(title="More-severe model score (%)", row=2, col=1)
    fig.update_yaxes(title="Within class (%)", range=[0, max(5, np.ceil(high*1.1/5)*5)],
                     ticksuffix="%", showgrid=True, gridcolor=fg.GRID, nticks=4)
    return fig


def _chart(fig, name):
    fig.update_layout(meta={"chart": name})
    st.plotly_chart(fig, width="stretch", config=fg.CONFIG, theme=None, key=name)


def render(root, explanation):
    if not explanation.ready:
        st.error("The RF prediction cohort is unavailable or failed its saved-result checks.")
        return
    cohort = co.load(root, explanation)[0][ex.SHAP_MODEL]
    frame = cohort.frame
    if st.session_state.get("explanation_view") == "Feature patterns":
        st.session_state["explanation_view"] = "Error patterns"
    view = st.segmented_control("RF diagnosis", ("Error patterns", "Individual record"), key="explanation_view",
                                default=None if "explanation_view" in st.session_state else "Error patterns", required=True)
    if view == "Individual record":
        individual(frame, explanation)
        return
    controls, support = st.columns([3, 1])
    with controls:
        features = cohort.features
        if st.session_state.get("feature") not in features:
            st.session_state["feature"] = "Road_Type"
        feature = st.selectbox("Feature context", features, key="feature", format_func=ex.label)
    with support:
        minimum = st.number_input("Minimum group size", min_value=1, max_value=1000, value=30, step=10, key="rf_group_min")
    frame = frame.assign(_group=co.groups(frame, feature))
    sizes = frame._group.value_counts()
    groups = sizes[sizes >= minimum].head(12).index
    frame = frame[frame._group.isin(groups)]
    if frame.empty:
        st.info("No groups meet this minimum. Lower the minimum group size to see saved results.")
        return
    total, data = co.summary(frame), co.grouped(frame)
    pct = lambda v: f"{v:.1%}" if np.isfinite(v) else "—"
    kpis([("Analyzed RF test reports", f"{total['n']:,}", f"Of {len(cohort.frame):,} saved sample rows"),
          ("Severe-case recall", pct(total["recall"]), f"{total['tp']:,} found / {total['severe']:,} severe"),
          ("Alert precision", pct(total["precision"]), f"{total['tp']:,} true severe / {total['alerts']:,} alerts"),
          ("Missed severe reports", f"{total['fn']:,}", f"Also {total['fp']:,} false alarms")])
    field, asc = sort_buttons("sort_rf_context", {"recall": "Recall", "precision": "Precision", "fn": "Missed severe", "fp": "False alarms"}, ("recall", True))
    data = ordered(data, field, asc, "group")
    left, right = st.columns(2)
    supported = data[data.severe >= 10]
    weakest = supported.loc[supported.recall.idxmin()] if not supported.empty else None
    largest = data.loc[data.fp.idxmax()]
    with left, st.container(border=True, key="tile-rf-map"):
        title = f"{weakest['group']}: {weakest.recall:.1%} severe recall" if weakest is not None else "RF performance by context"
        st.markdown("### " + title)
        _chart(performance_map(data), "rf_context_performance")
        st.caption("All cells are percentages. Recall = found / actual severe; precision = true severe / alerts; balanced accuracy averages both class recalls; severe F1 balances precision and recall. Group counts are shown beside each row.")
    with right, st.container(border=True, key="tile-rf-errors"):
        st.markdown(f"### {largest['group']}: {int(largest.fp):,} false alarms")
        fig = count_plot(data, [("fn", "Missed severe", fg.UP), ("fp", "False alarms", "#f3bf6a")])
        fig.update_xaxes(title="Misclassified accident<br>reports (count)")
        fig.update_layout(showlegend=True, margin=dict(t=55, b=85),
                          legend=dict(traceorder="normal", orientation="h", x=0, xref="container", y=1, yref="container", yanchor="top"))
        _chart(fig, "rf_context_errors")
        st.caption("Counts show review volume, while the adjacent percentages show performance within each context. These are associations in saved predictions, not effects of changing an input.")


def individual(frame, explanation):
    records = ex.records(explanation).set_index("row_id", drop=False)
    if st.session_state.get("record") not in records.index:
        st.session_state["record"] = ex.default_record(explanation)
    rid = st.selectbox("Saved accident", list(records.index), key="record", format_func=lambda r: ex.record_name(records.loc[r]))
    rec = records.loc[rid]
    actual = "More severe" if rec.y_true else "Less severe"
    predicted = "More severe" if rec.y_pred else "Less severe"
    outcome = ex.OUTCOME_NAMES[rec.outcome]
    st.markdown(f"**{outcome} · Recorded: {actual} · Predicted: {predicted}**")
    band = frame[(frame.p_more_severe-float(rec.p)).abs() <= .05]
    low, high = max(0, float(rec.p)-.05), min(1, float(rec.p)+.05)
    observed = float(band.y_true.mean())
    kpis([("Model score", f"{rec.p:.1%}", "Saved score for more severe"),
          ("Classification cutoff", "50%", "Score at or above cutoff is flagged"),
          ("Reports with nearby scores", f"{len(band):,}", f"Scores {low:.1%}–{high:.1%}"),
          ("Recorded severe nearby", f"{observed:.1%}", f"{int(band.y_true.sum()):,} / {len(band):,} nearby sample reports")])
    left, right = st.columns([1.55, 1])
    with left, st.container(border=True, key="tile-record-scores"):
        st.markdown(f"### Nearby-score reports: {observed:.1%} were severe")
        _chart(score_distribution(frame, float(rec.p)), "record_score_distribution")
        st.caption("Each class has its own panel and is normalized to 100%; both panels use identical axes and 5-point score bins. The white line marks this record; the dotted line is the 50% classification cutoff.")
    with right, st.container(border=True, key="tile-record-inputs"):
        st.markdown("### Inputs recorded for this accident")
        fields = [f for f in ("Road_Type", "Weather_Group", "State", "Sunrise_Sunset", "Start_Hour", "Visibility(mi)", "Temperature(F)", "Crossing", "Traffic_Signal") if f in frame]
        inputs = pd.DataFrame({"Observed input": [ex.label(f) for f in fields],
                               "Recorded value": [ex.show_value(explanation, f, frame.loc[rid, f]) for f in fields]})
        st.dataframe(inputs, hide_index=True, width="stretch")
        st.caption("Observed inputs describe this case. Nearby-score outcomes diagnose score reliability; they do not establish which input caused the prediction.")
