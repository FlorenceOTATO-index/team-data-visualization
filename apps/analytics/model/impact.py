"""Feature-conditioned model diagnostics, built around detection, workload and score questions."""
import numpy as np
import plotly.graph_objects as go
import streamlit as st

from . import cohorts as co, explain as ex, figures as fg
from .controls import kpis, ordered, sort_buttons, scope

QUESTIONS = ("Detection gaps", "Alert workload", "Score reliability", "Individual record")


def _base(fig, groups, height=440):
    fg._style(fig, "", "", height)
    fig.update_layout(margin=dict(l=8, r=45, t=25, b=60))
    fig.update_yaxes(type="category", categoryorder="array", categoryarray=list(groups),
                     range=[len(groups)-.5, -.5], autorange=False,
                     tickfont=dict(size=16, color=fg.INK))
    fig.update_xaxes(showgrid=True, gridcolor=fg.GRID)
    return fig


def rate_plot(data, metric, reference):
    denominator = "severe" if metric == "recall" else "alerts"
    support_name = "severe cases" if metric == "recall" else "alerts"
    d = data.dropna(subset=[metric]).copy()
    fig = go.Figure()
    for low, symbol, color in ((False, "circle", fg.RECALL if metric == "recall" else fg.PRECISION),
                               (True, "circle-open", fg.INK2)):
        g = d[(d[denominator] < 10) == low]
        if g.empty:
            continue
        fig.add_trace(go.Scatter(x=g[metric], y=g.group, mode="markers+text",
            name=("<10 " if low else "10+ ")+support_name,
            marker=dict(size=7 if low else 5, symbol=symbol, color=color,
                        line=dict(color=fg.INK2, width=1)),
            text=[f"{r[metric]:.2%}<br><span style='font-size:12px'>"
                  f"[{100*r[metric+'_low']:.2f}, {100*r[metric+'_high']:.2f}]</span>"
                  for _, r in g.iterrows()],
            textposition="top center", textfont_size=14, cliponaxis=False,
            error_x=dict(type="data", symmetric=False, array=g[metric+"_high"]-g[metric],
                         arrayminus=g[metric]-g[metric+"_low"], color=fg.INK2, thickness=2, width=6),
            customdata=g[["tp", denominator, metric+"_low", metric+"_high", "n"]].to_numpy(),
            hovertemplate="<b>%{y}</b><br>"+metric.title()+" %{x:.3%}"
                "<br>%{customdata[0]:,.0f} / %{customdata[1]:,.0f} "+support_name+
                "<br>95% Wilson interval: %{customdata[2]:.3%}–%{customdata[3]:.3%}"
                "<br>%{customdata[4]:,.0f} total reports<extra></extra>"))
    _base(fig, data.group, max(340, 140+55*len(data)))
    upper = max(float(d[metric+"_high"].max()), reference if np.isfinite(reference) else 0)
    fig.update_layout(margin=dict(t=45))
    fig.update_xaxes(**fg.rate_axis(upper), tickangle=0,
                     title="Severe recall (%)" if metric == "recall" else "Alert precision (%)")
    fig.update_yaxes(tickvals=list(data.group), ticktext=[
        f"{r['group']}<br><span style='font-size:12px'>{int(r.tp):,} / {int(r[denominator]):,} {support_name}</span>"
        for _, r in data.iterrows()], showgrid=True, gridcolor="#f1f3f5")
    if (d[denominator] < 10).any():
        fig.update_layout(showlegend=True, legend=dict(orientation="h", x=0, xref="container",
            y=1, yref="container", yanchor="top", font_size=13))
    if np.isfinite(reference):
        fig.add_vline(x=reference, line=dict(color=fg.REF, dash="dot", width=1.5))
    return fig


def count_plot(data, fields):
    fig = go.Figure()
    for column, label, color in fields:
        fig.add_trace(go.Bar(x=data[column], y=data.group, orientation="h", name=label,
            marker=dict(color=color, cornerradius=2),
            text=[f"{int(v):,}" for v in data[column]], textposition="outside",
            textfont=dict(size=16, color=fg.INK), cliponaxis=False,
            customdata=data[["n", "severe", "alerts"]].to_numpy(),
            hovertemplate="<b>%{y}</b><br>"+label+": %{x:,}<br>%{customdata[0]:,} records"
                          "<br>%{customdata[1]:,} recorded severe; %{customdata[2]:,} flags<extra></extra>"))
    height = max(340, 140+55*len(data))
    _base(fig, data.group, height)
    high = float(data[[f[0] for f in fields]].max().max())
    multiple = len(fields) > 1
    limits, ticks = fg.count_axis(high)
    fig.update_xaxes(range=limits, tickvals=ticks, title="Accident reports (count)" if multiple else "Missed severe reports (count)", tickformat=",.0f")
    fig.update_layout(barmode="group", bargap=.35, showlegend=multiple,
                      margin=dict(t=45),
                      uniformtext=dict(minsize=15, mode="show"),
                      legend=dict(orientation="h", traceorder="normal", x=0, xref="container", y=1, yref="container", yanchor="top", font_size=14))
    return fig


def scores_plot(data):
    fields = (("mean_score", "Mean model score", fg.SECONDARY, "circle"),
              ("recorded_share", "Recorded severe share", fg.INK, "circle-open"))
    fig = go.Figure()
    x, y = [], []
    for r in data.itertuples():
        x.extend([r.recorded_share, r.mean_score, None])
        y.extend([r.group, r.group, None])
    fig.add_trace(go.Scatter(x=x, y=y, mode="lines", line=dict(color=fg.REF, width=2), showlegend=False, hoverinfo="skip"))
    for column, name, color, symbol in fields:
        fig.add_trace(go.Scatter(x=data[column], y=data.group, mode="markers+text", name=name,
            marker=dict(color=color, size=11, symbol=symbol, line_width=2),
            text=[f"{v:.1%}" for v in data[column]], textposition="top center" if column == "mean_score" else "bottom center", cliponaxis=False, textfont_size=14,
            hovertemplate="<b>%{y}</b><br>"+name+": %{x:.2%}<extra></extra>"))
    _base(fig, data.group, max(360, 140+55*len(data)))
    fig.update_layout(showlegend=True, margin=dict(t=55),
                      legend=dict(orientation="h", x=0, xref="container", y=1, yref="container", yanchor="top", font_size=14))
    fig.update_xaxes(**fg.rate_axis(), tickangle=0, title="Model score / recorded share (%)")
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
    fig.update_layout(margin=dict(l=8, r=30, t=55, b=65), showlegend=True,
                      legend=dict(orientation="h", x=0, xref="container", y=1, yref="container", yanchor="top", font_size=14))
    # Keep every Wilson endpoint visible, including in small filtered cohorts.
    # The equality reference remains y=x in data units when the axes differ.
    high = float(data.high.max()) if not data.empty else 0
    high = min(1., max(.05, high*1.04))
    step = next(value for value in (.01, .025, .05, .1, .2) if value >= high/6)
    top = min(1., np.ceil(high/step)*step)
    ticks = np.arange(0, top+step*.1, step).tolist()
    if not np.isclose(ticks[-1], top):
        ticks.append(top)
    fig.update_xaxes(range=[0, 1], tickvals=[0, .25, .5, .75, 1], tickformat=".0%", ticklabeloverflow="allow",
                     showgrid=True, gridcolor=fg.GRID, minor=dict(dtick=.05, showgrid=True, gridcolor="#f1f3f5"),
                     title="Mean model score<br>in each bin (%)")
    fig.update_yaxes(range=[0, float(top)], tickvals=ticks, tickformat=".1%",
                     showgrid=True, gridcolor=fg.GRID, minor=dict(dtick=step/5, showgrid=True, gridcolor="#f1f3f5"),
                     title="Recorded severe share<br>in each bin (%)")
    return fig


def _plot(fig, name):
    fig.update_layout(meta={"chart": name})
    st.plotly_chart(fig, key=name, width="stretch", config=fg.CONFIG, theme=None)



def render(root, explanation):
    models, errors = co.load(root, explanation)
    if not models:
        st.info("No verified row-level model cohort is available for diagnostics.")
        return
    if st.session_state.get("impact_model") not in models:
        st.session_state["impact_model"] = next(iter(models))
    if len(models) > 1:
        st.selectbox("Model to investigate", list(models), key="impact_model")
    model = st.session_state["impact_model"]
    cohort = models[model]
    question = st.segmented_control("Analysis", QUESTIONS, required=True, key="diagnostic_view",
        default=None if "diagnostic_view" in st.session_state else QUESTIONS[0], label_visibility="collapsed")
    if question == "Individual record":
        scope([model, "Saved future-period test predictions", f"{len(cohort.frame):,} reports",
               f"{int(cohort.frame.y_true.sum()):,} recorded severe"])
        if model == ex.SHAP_MODEL:
            from . import diagnostics
            diagnostics.individual(cohort.frame, explanation)
        else:
            st.info("Curated individual examples are currently available for Random Forest (refit). Group diagnostics use this model's own saved predictions.")
        return
    a, b, c = st.columns([2, 1, 1], vertical_alignment="bottom")
    with a:
        features = cohort.features
        if st.session_state.get("impact_feature") not in features:
            st.session_state["impact_feature"] = "Road_Type" if "Road_Type" in features else features[0]
        feature = st.selectbox("Feature context", features, key="impact_feature", format_func=ex.label)
    group_labels = co.groups(cohort.frame, feature)
    natural_order = co.group_order(cohort.frame, feature, group_labels)
    frame = cohort.frame.assign(_group=group_labels)
    with c:
        st.markdown("**Refine sample**")
        with st.popover("Filter saved accidents", width="stretch"):
            groups = natural_order or sorted(frame._group.unique())
            group_key = f"impact_groups_{model}_{feature}"
            keep = st.multiselect(f"{ex.label(feature)} groups", groups,
                default=None if group_key in st.session_state else groups, key=group_key)
            frame = frame[frame._group.isin(keep)]
            for column in [f for f in ("Road_Type", "Weather_Group", "Sunrise_Sunset") if f in frame and f != feature]:
                values = cohort.frame[column].astype(object).fillna("Missing").astype(str)
                options = sorted(values.unique())
                filter_key = f"impact_filter_{model}_{column}"
                chosen = st.multiselect(ex.label(column), options,
                    default=None if filter_key in st.session_state else options, key=filter_key)
                frame = frame.loc[frame.index.intersection(values.index[values.isin(chosen)], sort=False)]
    matched = len(frame)
    sizes = frame._group.value_counts()
    options = co.group_size_options(sizes)
    minimum_key = f"impact_minimum_{model}_{feature}"
    with b:
        if options:
            previous = st.session_state.get(minimum_key, st.session_state.get("impact_minimum", 30))
            previous = previous if previous is not None else 30
            retained = len(sizes[sizes >= previous].head(12))
            current = next((n for n, count in options.items() if count == retained), next(reversed(options)))
            st.session_state[minimum_key] = current

            def minimum_label(value):
                count = options[value]
                return f"{'All' if value == 1 else f'{value:,}+'} · {count} {'group' if count == 1 else 'groups'}"

            minimum = st.selectbox("Minimum reports per group", list(options), index=None,
                key=minimum_key, format_func=minimum_label, disabled=len(options) == 1,
                help="Thresholds use the current filtered report counts. Each option retains a different set "
                     "of up to 12 groups. Counts include both accident classes.")
        else:
            st.selectbox("Minimum reports per group", [], disabled=True,
                placeholder="No groups available", key=minimum_key+"_empty")
            minimum = None
    eligible = sizes[sizes >= minimum].head(12).index if minimum is not None else sizes.index[:0]
    frame = frame[frame._group.isin(eligible)]
    excluded = matched-len(frame)
    scope([model, "Future-period test cohort", f"{len(frame):,} / {len(cohort.frame):,} saved reports",
           f"{len(eligible)} / {len(sizes)} groups", f"{int(frame.y_true.sum()):,} recorded severe",
           f"{excluded:,} excluded by group limits"])
    if frame.empty:
        st.info("No groups meet these filters and minimum size. Broaden the filters or lower the minimum.")
        return
    totals, data = co.summary(frame), co.grouped(frame)
    percent = lambda v: f"{v:.1%}" if np.isfinite(v) else "—"
    if question == "Detection gaps":
        largest = data.loc[data.fn.idxmax()]
        insight = ("Largest share of misses", percent(largest.fn/totals['fn']) if totals['fn'] else "—",
            f"{largest['group']} · {int(largest.fn):,} / {totals['fn']:,} missed" if totals['fn'] else "No severe case was missed")
        cards = [("Severe recall", percent(totals['recall']), f"{totals['tp']:,} found / {totals['severe']:,} severe"),
                 ("Missed severe reports", f"{totals['fn']:,}", "Actual severe, predicted less severe"), insight]
        title = "Where are severe accidents being missed?"
        choices, default = {"recall": "Recall", "fn": "Missed severe", "n": "Reports"}, ("recall", True)
    elif question == "Alert workload":
        largest = data.loc[data.fp.idxmax()]
        insight = ("Largest share of false alarms", percent(largest.fp/totals['fp']) if totals['fp'] else "—",
            f"{largest['group']} · {int(largest.fp):,} / {totals['fp']:,} false alarms" if totals['fp'] else "No false alarm in these groups")
        cards = [("Alert precision", percent(totals['precision']), f"{totals['tp']:,} true severe / {totals['alerts']:,} alerts"),
                 ("False alarms", f"{totals['fp']:,}", f"Of {totals['alerts']:,} reports flagged for review"), insight]
        title = "Where does the model create unnecessary review?"
        choices, default = {"fp": "False alarms", "tp": "True severe", "precision": "Precision"}, ("fp", False)
    else:
        cards = [("Recorded severe share", percent(totals['recorded_share']), f"{totals['severe']:,} / {totals['n']:,} reports"),
                 ("Mean model score", percent(totals['mean_score']), "Score is not calibrated accident risk"),
                 ("Flagged for review", percent(totals['flagged_share']), f"{totals['alerts']:,} saved positive predictions")]
        title = "Do higher scores match observed severity?"
        choices, default = {"mean_score": "Mean score", "recorded_share": "Actual severe", "n": "Reports"}, ("mean_score", False)
    st.markdown("### "+title)
    kpis(cards, compact=True)
    if natural_order:
        data = data.assign(_natural_order=data.group.map({name: i for i, name in enumerate(natural_order)}))
        choices = {"_natural_order": "Time order" if feature in ("Start_Hour", "Start_DayOfWeek") else "Value order", **choices}
        default = ("_natural_order", True)
    field, asc = sort_buttons("sort_diagnostic_"+question, choices, default, context=(model, feature))
    data = ordered(data, field, asc, "group").drop(columns="_natural_order", errors="ignore")
    left, right = st.columns(2, gap="medium")
    if question == "Detection gaps":
        with left, st.container(border=True, key="tile-impact-recall"):
            st.markdown("#### Detection rate with uncertainty")
            if data.recall.notna().any():
                _plot(rate_plot(data, "recall", totals['recall']), "impact_recall")
            else:
                st.info("No recorded severe cases; recall cannot be estimated.")
            st.caption("Labels: recall [95% Wilson interval], in %. Hollow dots = fewer than 10 severe cases. Row labels show found / actual severe. The dotted line is this cohort's recall.")
        with right, st.container(border=True, key="tile-impact-misses"):
            st.markdown("#### Missed severe reports")
            _plot(count_plot(data, [("fn", "Missed severe", fg.UP)]), "impact_misses")
            st.caption("Counts show where missed cases concentrate. A weak rate in a small group may account for few misses.")
    elif question == "Alert workload":
        with left, st.container(border=True, key="tile-impact-flags"):
            st.markdown("#### Correct alerts and false alarms")
            _plot(count_plot(data, [("tp", "True severe", fg.ACCENT), ("fp", "False alarms", fg.CAUTION)]), "impact_flags")
            st.caption("Separate bars share one count axis. Their sum is the group's review queue.")
        with right, st.container(border=True, key="tile-impact-precision"):
            st.markdown("#### Alert precision with uncertainty")
            if data.precision.notna().any():
                _plot(rate_plot(data, "precision", totals['precision']), "impact_precision")
            else:
                st.info("No reports were flagged; precision cannot be estimated.")
            st.caption("Labels: precision [95% Wilson interval], in %. Hollow dots = fewer than 10 alerts. Row labels show true severe / all alerts. The dotted line is cohort precision.")
    else:
        with left, st.container(border=True, key="tile-impact-scores"):
            st.markdown("#### Model scores versus observed outcomes")
            _plot(scores_plot(data), "impact_scores")
            st.caption("Each connector joins two measures for the same group. The difference diagnoses score reliability, not the effect of changing a feature.")
        with right, st.container(border=True, key="tile-impact-reliability"):
            st.markdown("#### Reliability across score ranges")
            _plot(reliability_plot(frame), "impact_reliability")
            st.caption("Similar scores form each bin. Bars show 95% Wilson intervals. The Y-axis is scaled independently; the dotted line marks score = observed share. Points below it indicate overstated scores.")
    with st.expander("Group counts, uncertainty and data source"):
        st.dataframe(data, hide_index=True, width="stretch")
        st.download_button("Download analyzed groups", data.to_csv(index=False), "model_diagnostic_groups.csv", "text/csv")
        st.markdown(cohort.source + f". Filters matched {matched:,} reports; {excluded:,} were excluded by minimum group size or the 12-group limit. "
            "All cards and charts use the remaining rows. The individual-record view uses the full saved cohort. "
            "Undefined rates have no estimate. Hollow dots mark denominators below 10; this is a display cue, not a significance test. "
            "Wilson intervals express sampling uncertainty in observed proportions, not retraining uncertainty. "
            "Overlapping intervals do not establish equal performance; multiple exploratory comparisons are not formal hypothesis tests. "
            "Severity describes traffic impact: 1–2 = less severe, 3–4 = more severe. Group associations do not establish causation. "
            "[Metric definitions](https://scikit-learn.org/stable/modules/model_evaluation.html) · "
            "[Wilson intervals](https://www.itl.nist.gov/div898/handbook/prc/section2/prc241.htm).")
        for error in errors:
            st.warning(error)
