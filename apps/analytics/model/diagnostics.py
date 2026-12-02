"""RF prediction diagnostics from observed labels and saved scores, with explicit units."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from . import explain as ex, figures as fg
from .controls import kpis


def score_distribution(frame, score, threshold=.5):
    """Separate actual-class panels share score bins, percentage scales and reference lines."""
    edges = np.linspace(0, 1, 21)
    centres = (edges[:-1]+edges[1:])*50
    classes = ((0, "Recorded less severe", fg.SECONDARY), (1, "Recorded more severe", fg.ACCENT))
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
    fig.update_yaxes(title="Within class (%)", range=[0, min(100, max(5, np.ceil(high/5)*5))],
                     ticksuffix="%", showgrid=True, gridcolor=fg.GRID, nticks=4)
    return fig


def _chart(fig, name):
    fig.update_layout(meta={"chart": name})
    st.plotly_chart(fig, width="stretch", config=fg.CONFIG, theme=None, key=name)


def individual(frame, explanation):
    st.markdown("### How reliable is this saved prediction?")
    records = ex.records(explanation).set_index("row_id", drop=False)
    if st.session_state.get("record") not in records.index:
        st.session_state["record"] = ex.default_record(explanation)
    rid = st.selectbox("Saved accident", list(records.index), key="record", format_func=lambda r: ex.record_name(records.loc[r]))
    rec = records.loc[rid]
    actual = "More severe" if rec.y_true else "Less severe"
    predicted = "More severe" if rec.y_pred else "Less severe"
    outcome = ex.OUTCOME_NAMES[rec.outcome]
    band = frame[(frame.p_more_severe-float(rec.p)).abs() <= .05]
    low, high = max(0, float(rec.p)-.05), min(1, float(rec.p)+.05)
    observed = float(band.y_true.mean())
    kpis([("Model score", f"{rec.p:.1%}", "Saved score, not calibrated accident risk"),
          ("Recorded severe nearby", f"{observed:.1%}", f"{int(band.y_true.sum()):,} / {len(band):,} reports scored {low:.1%}–{high:.1%}"),
          ("Prediction outcome", outcome, f"Recorded {actual.lower()}; predicted {predicted.lower()}")], compact=True)
    left, right = st.columns([1.55, 1])
    with left, st.container(border=True, key="tile-record-scores"):
        st.markdown("#### Score distributions by recorded class")
        _chart(score_distribution(frame, float(rec.p)), "record_score_distribution")
        st.caption("Each class has its own panel and is normalized to 100%; both panels use identical axes and 5-point score bins. The solid line marks this record; the dotted line is the 50% classification cutoff.")
    with right, st.container(border=True, key="tile-record-inputs"):
        st.markdown("#### Inputs recorded for this accident")
        fields = [f for f in ("Road_Type", "Weather_Group", "State", "Sunrise_Sunset", "Start_Hour", "Visibility(mi)", "Temperature(F)", "Crossing", "Traffic_Signal") if f in frame]
        inputs = pd.DataFrame({"Observed input": [ex.label(f) for f in fields],
                               "Recorded value": [ex.show_value(explanation, f, frame.loc[rid, f]) for f in fields]})
        st.dataframe(inputs, hide_index=True, width="stretch")
        st.caption("Observed inputs describe this case. Nearby-score outcomes diagnose score reliability; they do not establish which input caused the prediction.")
