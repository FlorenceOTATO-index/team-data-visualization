"""Feature-conditioned model diagnostics, built around detection, workload and score questions."""
import numpy as np
import plotly.graph_objects as go
import streamlit as st

from . import cohorts as co, explain as ex, figures as fg
from .controls import kpis, ordered, sort_buttons

QUESTIONS = ("Detection gaps", "Alert workload", "Score reliability")


def _base(fig, groups, height=440):
    fg._style(fig, "", "", height)
    fig.update_layout(margin=dict(l=8, r=45, t=25, b=60))
    fig.update_yaxes(type="category", categoryorder="array", categoryarray=list(groups), autorange="reversed",
                     tickfont=dict(size=16, color=fg.INK))
    fig.update_xaxes(showgrid=True, gridcolor=fg.GRID)
    return fig


def rate_plot(data, metric, reference):
    d = data.dropna(subset=[metric])
    fig = go.Figure(go.Scatter(x=d[metric], y=d.group, mode="markers", marker=dict(size=12, color=fg.ACCENT),
        error_x=dict(type="data", symmetric=False, array=d[metric+"_high"]-d[metric],
                     arrayminus=d[metric]-d[metric+"_low"], color=fg.INK2, thickness=1.5, width=4),
        customdata=d[["n", "severe", "tp", "fn", "alerts", "fp"]].to_numpy(),
        hovertemplate="<b>%{y}</b><br>"+metric.title()+" %{x:.1%}<br>%{customdata[0]:,} records"
                      "<br>%{customdata[2]:,} true severe flags / %{customdata[1]:,} recorded severe"
                      "<br>%{customdata[4]:,} flags, %{customdata[5]:,} false alarms<extra></extra>"))
    _base(fig, data.group, max(320, 100+40*len(data)))
    fig.update_xaxes(range=[0, 1], tickvals=[0, .5, 1], tickformat=".0%", tickangle=0,
                     title="Severe cases found<br>/ recorded severe" if metric == "recall" else "True severe flags<br>/ all flags")
    if np.isfinite(reference):
        fig.add_vline(x=reference, line=dict(color=fg.REF, dash="dot", width=1.5))
    return fig


def count_plot(data, fields, stacked=False):
    fig = go.Figure()
    for column, label, color in fields:
        fig.add_trace(go.Bar(x=data[column], y=data.group, orientation="h", name=label,
            marker=dict(color=color, cornerradius=2),
            text=[f"{int(v):,}" if v or not stacked else "" for v in data[column]], textposition="inside" if stacked else "outside",
            textfont=dict(size=16, color="#091321" if stacked else fg.INK), cliponaxis=False,
            customdata=data[["n", "severe", "alerts"]].to_numpy(),
            hovertemplate="<b>%{y}</b><br>"+label+": %{x:,}<br>%{customdata[0]:,} records"
                          "<br>%{customdata[1]:,} recorded severe; %{customdata[2]:,} flags<extra></extra>"))
    height = max(360, 120+55*len(data)) if len(fields) > 1 else max(320, 100+40*len(data))
    _base(fig, data.group, height)
    high = float(data[[f[0] for f in fields]].sum(axis=1).max())
    fig.update_xaxes(range=[0, max(1, high*1.2)], title="Flagged accident<br>reports" if stacked else "Missed severe<br>accidents (count)", tickformat=",.0f", nticks=4)
    fig.update_layout(barmode="stack" if stacked else "group", bargap=.35, showlegend=stacked,
                      margin=dict(t=55 if stacked else 25),
                      uniformtext=dict(minsize=15, mode="hide" if stacked else "show"),
                      legend=dict(orientation="h", traceorder="normal", x=0, xref="container", y=1, yref="container", yanchor="top", font_size=14))
    return fig


def scores_plot(data):
    fields = (("mean_score", "Mean score (%)", "#85b9f4"),
              ("flagged_share", "Flagged (%)", "#f3bf6a"),
              ("recorded_share", "Actual severe (%)", fg.ACCENT))
    fig = go.Figure()
    for column, name, color in fields:
        fig.add_trace(go.Bar(x=data[column], y=data.group, orientation="h", name=name, marker_color=color,
            text=[f"{v:.1%}" for v in data[column]], textposition="outside", cliponaxis=False, textfont_size=15,
            hovertemplate="<b>%{y}</b><br>"+name+": %{x:.2%}<extra></extra>"))
    _base(fig, data.group, max(420, 125+70*len(data)))
    fig.update_layout(barmode="group", bargap=.25, showlegend=True, margin=dict(t=65),
                      legend=dict(orientation="h", x=0, xref="container", y=1, yref="container", yanchor="top", font_size=14))
    fig.update_xaxes(range=[0, 1.16], tickvals=[0, .5, 1], tickformat=".0%", tickangle=0, title="Group mean / share (%)")
    return fig


def reliability_plot(frame):
    data = co.reliability(frame)
    fig = go.Figure(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Score = observed share",
                              line=dict(color=fg.REF, dash="dot", width=1.5), hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=data.score, y=data.observed, mode="lines+markers", name="Saved model scores",
        line=dict(color=fg.ACCENT, width=2), marker=dict(size=9),
        error_y=dict(type="data", symmetric=False, array=data.high-data.observed,
                     arrayminus=data.observed-data.low, color=fg.INK2, thickness=1.5),
        customdata=data[["n", "severe"]].to_numpy(),
        hovertemplate="Mean score %{x:.1%}<br>Recorded severe %{y:.1%}<br>%{customdata[1]:,} severe / %{customdata[0]:,} reports<extra></extra>"))
    fg._style(fig, "", "", 420)
    fig.update_layout(margin=dict(l=8, r=15, t=55, b=65), showlegend=True,
                      legend=dict(orientation="h", x=0, xref="container", y=1, yref="container", yanchor="top", font_size=14))
    for axis in (fig.update_xaxes, fig.update_yaxes):
        axis(range=[0, 1], tickvals=[0, .5, 1], tickformat=".0%", showgrid=True, gridcolor=fg.GRID)
    fig.update_xaxes(title="Mean model score<br>in each bin (%)")
    fig.update_yaxes(title="Recorded severe share<br>in each bin (%)")
    return fig


def _plot(fig, name):
    fig.update_layout(meta={"chart": name})
    st.plotly_chart(fig, key=name, width="stretch", config=fg.CONFIG, theme=None)


def render(root, explanation):
    models, errors = co.load(root, explanation)
    if not models:
        st.info("No verified row-level model cohort is available for feature analysis.")
        return
    a, b, c = st.columns([1.25, 1.3, 1])
    with a:
        model = st.selectbox("Model to investigate", list(models), key="impact_model", disabled=len(models) == 1,
                             help="Only models with saved predictions and observed features can be investigated.")
    cohort = models[model]
    with b:
        features = cohort.features
        if st.session_state.get("impact_feature") not in features:
            st.session_state["impact_feature"] = "Road_Type" if "Road_Type" in features else features[0]
        feature = st.selectbox("Feature to investigate", features, key="impact_feature", format_func=ex.label)
    with c:
        minimum = st.number_input("Minimum records per group", min_value=1, max_value=1000, value=30, step=10,
                                  help="Groups below this size are excluded from both charts and KPI cards.")
    frame = cohort.frame.assign(_group=co.groups(cohort.frame, feature))
    with st.expander("Filter saved accidents"):
        groups = sorted(frame._group.unique())
        keep = st.multiselect(f"{ex.label(feature)} groups", groups, default=groups, key=f"impact_groups_{model}_{feature}")
        frame = frame[frame._group.isin(keep)]
        columns = st.columns(3)
        for area, column in zip(columns, [f for f in ("Road_Type", "Weather_Group", "Sunrise_Sunset") if f in frame and f != feature]):
            with area:
                values = cohort.frame[column].astype(object).fillna("Missing").astype(str)
                options = sorted(values.unique())
                chosen = st.multiselect(ex.label(column), options, default=options, key=f"impact_filter_{model}_{column}")
                frame = frame.loc[frame.index.intersection(values.index[values.isin(chosen)], sort=False)]
    matched = len(frame)
    sizes = frame._group.value_counts()
    eligible = sizes[sizes >= minimum].head(12).index
    frame = frame[frame._group.isin(eligible)]
    st.caption(cohort.source + f". {matched-len(frame):,} matching rows excluded by the minimum group size or 12-group display limit. "
               "KPI cards and charts use exactly the same remaining rows.")
    if frame.empty:
        st.info("No groups meet these filters and minimum size. Broaden the filters or lower the minimum.")
        return
    totals, data = co.summary(frame), co.grouped(frame)
    percent = lambda v: f"{v:.1%}" if np.isfinite(v) else "—"
    if st.session_state.get("impact_question") == "Score drivers":
        st.session_state["impact_question"] = "Score reliability"
    question = st.segmented_control("Decision question", QUESTIONS, default=QUESTIONS[0], required=True, key="impact_question")
    if question == QUESTIONS[0]:
        supported = data[data.severe >= 10]
        if not supported.empty:
            worst = supported.loc[supported.recall.idxmin()]
            insight = ("Lowest recall (≥10 severe)", f"{worst.recall:.1%}",
                       f"{worst['group']} · {int(worst.tp)} found / {int(worst.severe)} severe")
        else:
            insight = ("Lowest supported recall", "—", "Every group has fewer than 10 severe examples")
    elif question == QUESTIONS[1]:
        largest = data.loc[data.fp.idxmax()]
        insight = ("Most false alarms", f"{int(largest.fp):,}", f"{largest['group']} · of {totals['fp']:,} total false alarms")
    else:
        insight = ("Reports flagged more severe", f"{totals['flagged_share']:.1%}",
                   f"Recorded severe share {totals['recorded_share']:.1%}")
    kpis([("Analyzed sample", f"{totals['n']:,}", f"From {len(cohort.frame):,} saved future-period test rows"),
          ("Severe-case recall", percent(totals["recall"]), f"{totals['tp']:,} found / {totals['severe']:,} recorded severe"),
          ("Precision of flags", percent(totals["precision"]), f"{totals['tp']:,} true severe / {totals['alerts']:,} flags"),
          ("False alarms / 10k", f"{totals['alarms_per_10000']:,.0f}", f"{totals['fp']:,} false alarms / {totals['n']:,} records"),
          insight])
    if question == QUESTIONS[0]:
        field, asc = sort_buttons("sort_impact_detection", {"recall": "Recall", "fn": "Missed severe", "n": "Sample size"}, ("recall", True))
        data = ordered(data, field, asc, "group")
        left, right = st.columns(2)
        with left, st.container(border=True, key="tile-impact-recall"):
            st.markdown("### Where is severe-case detection weakest?")
            if data.recall.notna().any():
                _plot(rate_plot(data, "recall", totals["recall"]), "impact_recall")
            else:
                st.info("No recorded severe accidents remain in these groups; recall cannot be estimated.")
            st.caption("Dots = recall; intervals = 95% Wilson sampling intervals; dotted line = filtered-cohort recall. The lowest-recall KPI considers groups with ≥10 severe examples. Compare intervals before concluding groups differ. Groups with no severe case have no recall estimate.")
        with right, st.container(border=True, key="tile-impact-misses"):
            st.markdown("### Where are the missed severe cases concentrated?")
            _plot(count_plot(data, [("fn", "Missed severe", fg.UP)]), "impact_misses")
            st.caption("Absolute missed-case counts show volume. A small group can have poor recall but contribute few misses.")
    elif question == QUESTIONS[1]:
        field, asc = sort_buttons("sort_impact_workload", {"tp": "True severe flags", "fp": "False alarms", "precision": "Flag precision"}, ("fp", False))
        data = ordered(data, field, asc, "group")
        left, right = st.columns(2)
        with left, st.container(border=True, key="tile-impact-flags"):
            st.markdown("### What does each group add to the review queue?")
            _plot(count_plot(data, [("tp", "True severe flags", fg.ACCENT), ("fp", "False alarms", "#f3bf6a")], True), "impact_flags")
            st.caption("Each stacked bar contains all reports flagged more severe: confirmed severe cases plus false alarms.")
        with right, st.container(border=True, key="tile-impact-precision"):
            st.markdown("### When this model flags a report, how often is it right?")
            if data.precision.notna().any():
                _plot(rate_plot(data, "precision", totals["precision"]), "impact_precision")
            else:
                st.info("This model flags none of these records; precision cannot be estimated.")
            st.caption("Dots = precision; intervals = 95% Wilson sampling intervals; dotted line = filtered-cohort precision. Groups with no flags have no precision estimate.")
    else:
        field, asc = sort_buttons("sort_impact_scores", {"mean_score": "Mean score", "flagged_share": "Flagged share", "recorded_share": "Recorded severe"}, ("mean_score", False))
        data = ordered(data, field, asc, "group")
        left, right = st.columns(2)
        with left, st.container(border=True, key="tile-impact-scores"):
            st.markdown("### Scores, alerts and actual severe reports")
            _plot(scores_plot(data), "impact_scores")
            st.caption("Each share uses all records in that group. Mean score differs from the fraction flagged; neither is a calibrated population-risk estimate. Subgroup differences can reflect correlated inputs and do not simulate changing a feature.")
        with right, st.container(border=True, key="tile-impact-reliability"):
            st.markdown("### Do scores match observed outcomes?")
            _plot(reliability_plot(frame), "impact_reliability")
            st.caption("Each point groups similar scores. Its height is the observed severe share; bars are 95% Wilson intervals. Points below the diagonal indicate scores above the observed share. This diagnoses saved results; it fits no new calibration model.")
    with st.expander("Group counts, scope and model-data connection"):
        st.dataframe(data.drop(columns=[c for c in data if c.endswith(("_low", "_high"))]), hide_index=True, width="stretch")
        st.download_button("Download analyzed groups", data.to_csv(index=False), "feature_impact_groups.csv", "text/csv")
        st.markdown("These are descriptive diagnostics of saved future-period test rows. Wilson intervals describe sampling uncertainty in group proportions, "
                    "not uncertainty from retraining; overlapping intervals do not establish equal performance. Multiple exploratory comparisons are not formal hypothesis tests. "
                    "Severity describes traffic impact: 1–2 = less severe, 3–4 = more severe. "
                    "[Metric definitions](https://scikit-learn.org/stable/modules/model_evaluation.html) · "
                    "[Wilson intervals](https://www.itl.nist.gov/div898/handbook/prc/section2/prc241.htm). "
                    "Other models can be connected through the row-level cohort contract in the app README.")
        for error in errors:
            st.warning(error)
