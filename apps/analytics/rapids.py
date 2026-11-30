"""Coordinated EDA and an auditable CPU/GPU comparison of the saved, completed run."""
from pathlib import Path
import os

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import analysis_data as ad
from model import figures as fg
from model.dashboard import tile, tile_head, chart

CPU, GPU, WARM = "#85b9f4", fg.ACCENT, "#f3bf6a"


@st.cache_data(show_spinner=False, max_entries=2)
def _load(path: str, sig: tuple) -> dict:
    return ad.load(Path(path))


def style(fig, height=280, x=None, y=None, xgrid=False, ygrid=False):
    fg._style(fig, "", "", height)
    fig.update_layout(margin=dict(l=6, r=24, t=12, b=12))
    fig.update_xaxes(title=x, showgrid=xgrid, gridcolor=fg.GRID, gridwidth=1)
    fig.update_yaxes(title=y, showgrid=ygrid, gridcolor=fg.GRID, gridwidth=1)
    return fig


def log_ticks(fig, values, axis="x"):
    positive = np.asarray(values, dtype=float)
    positive = positive[np.isfinite(positive) & (positive > 0)]
    lo, hi = positive.min() * .8, positive.max() * 1.25
    ticks = [m * 10.0**e for e in range(int(np.floor(np.log10(lo))), int(np.ceil(np.log10(hi)))+1)
             for m in (1, 2, 5) if lo <= m*10.0**e <= hi]
    if len(ticks) > 9:
        ticks = [10.0**e for e in range(int(np.floor(np.log10(lo))), int(np.ceil(np.log10(hi)))+1)]
    update = fig.update_xaxes if axis == "x" else fig.update_yaxes
    update(type="log", tickvals=ticks, ticktext=[f"{t:g}" for t in ticks])


def scope(text):
    st.markdown(f'<div class="scope">{text}</div>', unsafe_allow_html=True)


def metrics(items):
    for col, (label, value, help_text) in zip(st.columns(len(items)), items):
        col.metric(label, value, help=help_text)


def compute(data):
    summary, raw = data["benchmark_summary"], data["benchmark_timings"]
    protocol = data["environment"]["protocol"]
    repeats, warmups = protocol["repetitions"], protocol["warmups_per_backend_task_size"]
    a, b = st.columns([1, 2])
    with a:
        n = st.selectbox("Input size", ad.SIZES, index=None if "r_size" in st.session_state else 2, format_func=lambda n: f"{n:,} records", key="r_size")
    with b:
        task = st.selectbox("Operation to inspect", list(ad.TASKS), format_func=ad.TASKS.get, key="r_task")
    row = summary[(summary.task == task) & (summary.n_rows == n)].iloc[0]
    h2d = float(data["setup_timings"].query("stage == 'host_to_device_native_dataframe' and n_rows == @n").seconds.iloc[0])
    break_even = ad.strict_break_even(row.cpu_median_seconds, row.gpu_median_seconds, h2d)
    metrics([
        ("CPU median", f"{row.cpu_median_seconds:.4f} s", f"Completed resident pandas operation, median of {repeats} measured repeats."),
        ("GPU median", f"{row.gpu_median_seconds:.4f} s", f"Completed cuDF operation with synchronization, median of {repeats} repeats."),
        ("Compute speedup", f"{row.speedup:.2f}×", "CPU median / GPU median. Transfer and I/O excluded."),
        ("Transfer amortized after", f"{break_even} queries" if break_even else "Not observed", "Derived strict break-even: H2D + q × GPU median < q × CPU median. Same operation, input reused; excludes copyback, I/O and context setup."),
    ])
    scope(f"Same host · native pandas / cuDF · {n:,} identical records · {warmups} warmup{'s' if warmups != 1 else ''} + {repeats} repeats per backend. "
          f"Compute-only timings; observed ranges show variability, not confidence intervals.")
    left, right = st.columns(2)
    with left, tile("r-ranking"):
        d = summary[summary.n_rows == n].sort_values("speedup")
        tile_head("GPU benefit varies by operation; 1× marks CPU/GPU parity")
        fig = go.Figure(go.Scatter(x=d.speedup, y=d.task.map(ad.TASKS), mode="markers+text",
            marker=dict(size=12, color=[GPU if t == task else fg.OTHER_LINE for t in d.task]),
            text=[f"{v:.2f}×" for v in d.speedup], textposition="middle right", cliponaxis=False,
            customdata=np.c_[d.cpu_median_seconds, d.gpu_median_seconds],
            hovertemplate="%{y}<br>CPU %{customdata[0]:.6f} s<br>GPU %{customdata[1]:.6f} s<br>%{x:.2f}×<extra></extra>"))
        style(fig, x="CPU median / GPU median · log scale", xgrid=True)
        fig.update_xaxes(type="log", range=[np.log10(min(0.7, d.speedup.min()*.6)), np.log10(max(2, d.speedup.max()*2.1))],
                         tickvals=[.1, 1, 10, 100, 1000], ticktext=["0.1×", "1×", "10×", "100×", "1,000×"])
        fig.add_vline(x=1, line_dash="dash", line_color=fg.REF)
        chart(fig, "rapids_ranking")
    with right, tile("r-repeats"):
        d = raw[(raw.task == task) & (raw.n_rows == n)]
        tile_head("Every measured repeat is shown; diamonds mark the medians")
        fig = go.Figure()
        for y, (backend, label) in enumerate(ad.BACKENDS.items()):
            v = d[d.backend == backend].sort_values("repeat")
            color = CPU if y == 0 else GPU
            fig.add_trace(go.Scatter(x=[v.seconds.min(), v.seconds.max()], y=[y, y], mode="lines",
                line=dict(color=color, width=3), hoverinfo="skip", showlegend=False))
            fig.add_trace(go.Scatter(x=v.seconds, y=y + np.linspace(-.09, .09, len(v)), mode="markers",
                marker=dict(color=color, size=9, line=dict(color=fg.SURFACE, width=1)), name=label,
                customdata=v["repeat"], hovertemplate=label+"<br>Repeat %{customdata}<br>%{x:.6f} s<extra></extra>"))
            fig.add_trace(go.Scatter(x=[v.seconds.median()], y=[y], mode="markers", marker=dict(symbol="diamond-open", size=17, color=fg.INK),
                hovertemplate=label+" median<br>%{x:.6f} s<extra></extra>", showlegend=False))
        style(fig, x="Elapsed seconds · log scale", xgrid=True)
        log_ticks(fig, d.seconds)
        fig.update_yaxes(tickvals=[0, 1], ticktext=list(ad.BACKENDS.values()), range=[1.65, -.65])
        chart(fig, "rapids_repeats")
    left, right = st.columns(2)
    with left, tile("r-scaling"):
        tile_head("Scaling depends on the operation and the observed run conditions")
        fig = go.Figure()
        for backend, color in zip(ad.BACKENDS, (CPU, GPU)):
            g = raw[(raw.task == task) & (raw.backend == backend)].groupby("n_rows").seconds.agg(["median", "min", "max"]).reset_index()
            fig.add_trace(go.Scatter(x=g.n_rows, y=g["median"], name=ad.BACKENDS[backend], mode="lines+markers",
                line=dict(color=color, width=2), marker=dict(size=8),
                error_y=dict(type="data", symmetric=False, array=g["max"]-g["median"], arrayminus=g["median"]-g["min"], thickness=1, width=4),
                customdata=np.c_[g["min"], g["max"]],
                hovertemplate="%{x:,} rows<br>Median %{y:.6f} s<br>Observed range %{customdata[0]:.6f}–%{customdata[1]:.6f} s<extra>%{fullData.name}</extra>"))
        style(fig, x="Input records · log scale", y="Seconds · log scale", ygrid=True)
        fig.update_layout(showlegend=True, legend=dict(orientation="h", y=1.13, x=0), margin_t=32)
        fig.update_xaxes(type="log", tickvals=list(ad.SIZES), ticktext=["100k", "1m", "7.61m"])
        log_ticks(fig, raw.loc[raw.task == task, "seconds"], axis="y")
        chart(fig, "rapids_scaling")
    with right, tile("r-transfer"):
        tile_head("Reuse the resident input to amortize the measured transfer cost")
        q = np.arange(1, max(10, min(100, (break_even or 5)*2)) + 1)
        fig = go.Figure()
        for label, values, color in (
            ("CPU · compute", q*row.cpu_median_seconds, CPU),
            ("GPU · H2D once + compute", h2d+q*row.gpu_median_seconds, GPU)):
            fig.add_trace(go.Scatter(x=q, y=values, name=label, mode="lines", line=dict(color=color, width=2.5),
                hovertemplate="%{x:.0f} identical queries<br>%{y:.4f} s<extra>%{fullData.name}</extra>"))
        style(fig, x="Repeated queries on the same input", y="Derived seconds", ygrid=True)
        fig.update_layout(showlegend=True, legend=dict(orientation="h", y=1.13, x=0), margin_t=32)
        fig.update_xaxes(dtick=max(1, int(q[-1]//5)))
        fig.update_yaxes(rangemode="tozero")
        chart(fig, "rapids_transfer")
        st.caption(f"Illustration from medians and one observed {h2d:.3f} s H2D transfer; excludes I/O, context setup and result copyback. This is not a measured end-to-end run.")
    if break_even and break_even > 1:
        st.info(f"For {ad.TASKS[task].lower()}, at least {break_even} identical queries are needed to recover the observed input-transfer cost in this simplified comparison. Reuse matters more than the compute-only ratio suggests.")
    elif break_even:
        st.info("The selected task's median compute savings exceed the observed input-transfer cost for a single query. This does not establish an end-to-end speedup; output size and copyback still matter.")
    else:
        st.info("The selected GPU median is no faster than the CPU median. Repeating the same task cannot recover transfer cost under this scenario.")
    with st.expander("Inspect and download the actual measurements"):
        st.dataframe(raw[(raw.task == task) & (raw.n_rows == n)], hide_index=True, width="stretch")
        st.download_button("Download all raw timings", raw.to_csv(index=False), "benchmark_timings.csv", "text/csv")


def category_label(value):
    return str(value) if str(value).strip() else "Not recorded"


def _rates_plot(d, key, color=GPU, height=285, reference=None):
    d = d.sort_values("share")
    fig = go.Figure(go.Bar(x=d.share, y=d[key].map(category_label), orientation="h", marker_color=color, width=.6,
        text=[f"{v:.1%}" for v in d.share], textposition="outside", cliponaxis=False,
        customdata=np.c_[d.n, d.severe_n], hovertemplate="%{y}<br>%{customdata[1]:,.0f} severe / %{customdata[0]:,.0f} records<br>Share %{x:.2%}<extra></extra>"))
    style(fig, height=height, x="Share with Severity 3–4", xgrid=True)
    fig.update_xaxes(tickformat=".0%", range=[0, min(1, max(.1, float(d.share.max())*1.28, (reference or 0)*1.28))])
    if reference is not None:
        fig.add_vline(x=reference, line_dash="dash", line_color=fg.INK2, line_width=1.5)
    return fig


def eda(data):
    cube = data["eda_dashboard_cube"]
    states, weather = sorted(cube.State.unique()), sorted(cube.Weather_Group.unique())
    with st.container(border=True):
        a, b, c = st.columns([2, 2, 1])
        with a:
            chosen_states = st.multiselect("States", states, default=None if "r_states" in st.session_state else [], key="r_states", select_all=True,
                                           placeholder="All states (no filter)", help="An empty selection includes all states.", max_selections=None)
        with b:
            chosen_weather = st.multiselect("Weather groups", weather, default=None if "r_weather" in st.session_state else [], key="r_weather", select_all=True, format_func=category_label, placeholder="All weather (no filter)", help="An empty selection includes all weather groups. Blank source values are labeled Not recorded.")
        with c:
            hours = st.slider("Recorded local hour", 0, 23, value=None if "r_hours" in st.session_state else (0, 23), key="r_hours")
        a, b = st.columns([2, 3])
        with a:
            support = st.select_slider("Minimum records per rate group", options=[1, 100, 1000, 10000], value=None if "r_support" in st.session_state else 1000, key="r_support")
        with b:
            st.caption("All six charts use the same cohort. Low-support rate groups are omitted or masked, never set to zero. Filters describe recorded accidents, not population crash risk.")
    chosen_states = chosen_states or states
    chosen_weather = chosen_weather or weather
    subset = ad.cohort(cube, chosen_states, chosen_weather, hours)
    total = int(subset.n.sum())
    if total == 0:
        st.info("No records in this selection. Add a state or weather group, or widen the hour interval.")
        return
    severe = int(subset.loc[subset.Severity >= 3, "n"].sum())
    metrics([("Selected records", f"{total:,}", "Count of cleaned accident reports in this cohort."),
             ("Share of full dataset", f"{total/ad.ROWS:.1%}", "Selected report count / 7,610,699 cleaned records."),
             ("More severe records", f"{severe:,}", "Recorded Severity 3 or 4: traffic impact, not injury severity."),
             ("More severe share", f"{severe/total:.1%}", "Severity 3–4 records / all selected records; no traffic-exposure denominator.")])
    scope(f"Linked cohort: {len(chosen_states)} states · {len(chosen_weather)} weather groups · hours {hours[0]:02d}:00–{hours[1]:02d}:59 · {total:,} records. Rate-group support ≥ {support:,}.")
    left, right = st.columns(2)
    with left, tile("r-severity"):
        d = subset.groupby("Severity").n.sum().reindex([1, 2, 3, 4], fill_value=0)
        tile_head("Uneven severity support motivates class-balanced model evaluation")
        fig = go.Figure(go.Bar(x=[f"Severity {v}" for v in d.index], y=d/total,
            marker_color=[fg.OTHER, CPU, WARM, "#fb929e"], text=[f"{v/total:.1%}<br>{v:,}" for v in d],
            textposition="outside", cliponaxis=False, customdata=d.to_numpy(),
            hovertemplate="%{x}<br>%{customdata:,} records<br>%{y:.2%}<extra></extra>"))
        style(fig, y="Share of selected records", ygrid=True)
        fig.update_yaxes(tickformat=".0%", range=[0, min(1.15, float(d.max()/total)*1.25)])
        chart(fig, "eda_severity")
    with right, tile("r-volume"):
        hour = ad.rates(subset, ["Start_Hour"]).set_index("Start_Hour").reindex(range(hours[0], hours[1]+1)).reset_index()
        tile_head("Hourly report counts locate workload, without an exposure denominator")
        fig = go.Figure(go.Bar(x=hour.Start_Hour, y=hour.n.fillna(0), marker_color=CPU,
            hovertemplate="%{x:02.0f}:00 local<br>%{y:,} records<extra></extra>"))
        style(fig, x="Start hour · recorded local time", y="Accident reports", ygrid=True)
        fig.update_xaxes(dtick=3, range=[hours[0]-.5, hours[1]+.5])
        fig.update_yaxes(rangemode="tozero", tickformat="~s")
        chart(fig, "eda_hour_volume")
    left, right = st.columns(2)
    with left, tile("r-hour-share"):
        tile_head("Hourly severe share separates case mix from reporting volume")
        d = hour.copy()
        d.loc[d.n < support, "share"] = np.nan
        fig = go.Figure(go.Scatter(x=d.Start_Hour, y=d.share, mode="lines+markers", line=dict(color=GPU, width=2.5),
            connectgaps=False, customdata=np.c_[d.n, d.severe_n],
            hovertemplate="%{x:02.0f}:00 local<br>%{y:.2%} severe<br>%{customdata[1]:,.0f} / %{customdata[0]:,.0f} records<extra></extra>"))
        style(fig, x="Start hour · recorded local time", y="Share with Severity 3–4", ygrid=True)
        fig.update_xaxes(dtick=3, range=[hours[0]-.5, hours[1]+.5])
        fig.update_yaxes(tickformat=".0%", range=[0, min(1, max(.1, float(d.share.max())*1.25))] if d.share.notna().any() else [0, .1])
        chart(fig, "eda_hour_share")
    with right, tile("r-weather"):
        d = ad.rates(subset, ["Weather_Group"])
        eligible = d[d.n >= support]
        tile_head("Weather-group case mix suggests features to test, not causal effects")
        if eligible.empty:
            st.info("No weather group meets the support threshold.")
        else:
            chart(_rates_plot(eligible, "Weather_Group", height=max(285, len(eligible)*28+60)), "eda_weather")
        st.caption(f"{len(eligible)} of {len(d)} weather groups meet the support threshold.")
    left, right = st.columns(2)
    with left, tile("r-state"):
        d = ad.rates(subset, ["State"])
        eligible = d[d.n >= support]
        shown = eligible.nlargest(12, "n")
        tile_head("Compare state case mix against the same-weather, same-hour reference")
        if shown.empty:
            st.info("No state meets the support threshold.")
        else:
            national = ad.cohort(cube, states, chosen_weather, hours)
            national_n = int(national.n.sum())
            national_share = float(national.loc[national.Severity >= 3, "n"].sum()/national_n)
            chart(_rates_plot(shown, "State", CPU, height=max(230, min(380, len(shown)*24+80)), reference=national_share), "eda_state")
            st.caption(f"Dashed line: all states with the same weather/hour selection, {national_share:.1%} severe ({national_n:,} records).")
        st.caption(f"Showing {len(shown)} of {len(eligible)} eligible states, chosen by report count; no state risk ranking is implied.")
    with right, tile("r-heatmap"):
        tile_head("Hour × weather reveals interactions worth evaluating in the model")
        d = ad.rates(subset, ["Weather_Group", "Start_Hour"])
        d.loc[d.n < support, "share"] = np.nan
        w = sorted(d.Weather_Group.unique())
        h = list(range(hours[0], hours[1]+1))
        values = d.pivot(index="Weather_Group", columns="Start_Hour", values="share").reindex(index=w, columns=h)
        counts = d.pivot(index="Weather_Group", columns="Start_Hour", values="n").reindex(index=w, columns=h)
        finite = values.to_numpy()[np.isfinite(values.to_numpy())]
        maximum = min(1, max(.1, float(np.ceil(finite.max()*10)/10))) if finite.size else .1
        fig = go.Figure(go.Heatmap(x=h, y=[category_label(v) for v in w], z=values.to_numpy(), zmin=0, zmax=maximum, colorscale=fg.SEQUENTIAL,
            customdata=counts.to_numpy(), xgap=1, ygap=1,
            colorbar=dict(title="Severe<br>share", tickformat=".0%", thickness=10, len=.75),
            hoverongaps=False, hovertemplate="%{y} · %{x:02.0f}:00<br>%{z:.2%} severe<br>%{customdata:,.0f} records<extra></extra>"))
        style(fig, height=360, x="Start hour · recorded local time")
        fig.update_xaxes(dtick=3, range=[hours[0]-.5, hours[1]+.5])
        chart(fig, "eda_hour_weather")
        st.caption(f"Scale: 0–{maximum:.0%}, adapts to this cohort; compare values, not colors across filter changes. Blank cells have no records or insufficient support.")
    with st.expander("Interpretation and filtered-data download"):
        st.markdown("**Model direction.** Severity imbalance supports macro-F1, balanced accuracy and severe-class recall. "
                    "Time, weather and geography suggest candidate predictors and slice checks. These aggregates show associations; "
                    "they do not establish causality, injury risk or model performance. The chronological holdout in Model evaluation tests future-period generalization.")
        st.download_button("Download selected aggregate cells", subset.to_csv(index=False), "selected_eda_cube.csv", "text/csv")


def time_context(data):
    scope("Full dataset only · 7,610,699 cleaned records. State/weather/hour filters in Linked EDA do not apply to these independently saved aggregates.")
    left, right = st.columns(2)
    with left, tile("r-month"):
        d = ad.rates(data["eda_monthly_counts"], ["year", "month"])
        d["date"] = pd.to_datetime(dict(year=d.year, month=d.month, day=1))
        tile_head("Monthly reporting volume changes; use a chronological model holdout")
        fig = go.Figure(go.Scatter(x=d.date, y=d.n, mode="lines", line=dict(color=CPU, width=2.5),
            hovertemplate="%{x|%b %Y}<br>%{y:,} records<extra></extra>"))
        style(fig, height=350, x="Recorded month", y="Accident reports", ygrid=True)
        fig.update_yaxes(rangemode="tozero", tickformat="~s")
        chart(fig, "eda_month_counts")
    with right, tile("r-month-share"):
        tile_head("Monthly severe share provides context for future-period evaluation")
        fig = go.Figure(go.Scatter(x=d.date, y=d.share, mode="lines", line=dict(color=GPU, width=2.5),
            customdata=np.c_[d.severe_n, d.n], hovertemplate="%{x|%b %Y}<br>%{y:.2%} severe<br>%{customdata[0]:,.0f} / %{customdata[1]:,.0f}<extra></extra>"))
        style(fig, height=350, x="Recorded month", y="Share with Severity 3–4", ygrid=True)
        fig.update_yaxes(tickformat=".0%", rangemode="tozero")
        chart(fig, "eda_month_share")
    st.caption("Changing coverage, reporting practices and case mix may contribute. These counts cannot isolate their causes or measure changes in population accident risk.")


def method(data):
    e = data["environment"]
    protocol = e["protocol"]
    st.markdown(f"""
**Question.** Which EDA operations benefit from keeping the cleaned accident records on a GPU, and what trade-offs matter for an interactive dashboard?

1. Verify SHA-256 and row counts for **31 committed Parquet parts**, totaling **7,610,699 records and 79 source columns**.
2. Project nine columns: severity, timestamp, hour, weekday, state, weather, temperature, visibility and event key. Match numeric values/dtypes; pandas uses object strings and cuDF uses native GPU strings.
3. Select **100,000**, **1,000,000** evenly spaced physical rows and the **full dataset**. These are size-scaling samples, not independently sampled populations.
4. Run the same six public DataFrame operations in native pandas and cuDF. Each task/size/backend gets **{protocol["warmups_per_backend_task_size"]} untimed warmups and {protocol["repetitions"]} measured repeats**; backend order alternates by repeat. GPU work is synchronized before and after the timer.
5. Canonicalize outputs outside timing. Check keys/counts exactly and floats with rtol 1e-6, atol 1e-5. All **18 task/size comparisons passed**; **{len(data["benchmark_timings"])} measured timings** are preserved.
6. Export the validated full-data aggregates for this app. Interactions run locally over those small aggregates; **the web app does not rerun RAPIDS or require a GPU**.

**Timing scope.** Resident-input wall time includes dispatch, allocation and completed operations. It excludes import/context setup, Parquet I/O, preparation, H2D, copyback, validation and chart rendering. Setup stages are recorded separately. Memory savings and end-to-end latency were not measured.

**Interpretation limits.** This was one shared host, with {protocol["repetitions"]} repeats and no resource isolation. Hardware, data layout and workload matter. Min–max ranges are descriptive; they are not confidence intervals. Native string storage differs across libraries. The transfer illustration is an arithmetic scenario, not another measured experiment.

**Improved rerun protocol.** `experiments/rapids.py` supports CUDA 12/13 package discovery, three warmups, ten repeats by default, alternating order, per-task checkpoints, source validation and synchronization. Use a new output directory and an idle NVIDIA GPU. The published bundle preserves the original protocol-1 measurements. A protocol-2 rerun is not included; the new GPU path has only been checked offline.
""")
    st.markdown(f"**Measured environment.** {e['gpu_name']}; Python {e['python'].split()[0]}. "
                f"Source commit `{data['source_manifest']['source_commit'][:10]}`.")
    st.dataframe(pd.DataFrame(e["packages"].items(), columns=["Package", "Version"]), hide_index=True, width="stretch")
    st.markdown("Timing guidance: [CuPy performance practices](https://docs.cupy.dev/en/stable/user_guide/performance.html). "
                "Dataset: [US-Accidents](https://www.kaggle.com/sobhanmoosavi/us-accidents/metadata). "
                "Use the supplied manifest and protocol for reproduction.")


def render(root: Path):
    folder = Path(os.environ.get("DATA230_RAPIDS_DIR", root / "data" / "rapids"))
    data = _load(str(folder), ad.signature(folder))
    view = st.segmented_control("RAPIDS view", ["Compute comparison", "Linked EDA", "Time context", "Method & evidence"],
                                default=None if "r_view" in st.session_state else "Compute comparison", required=True, key="r_view", label_visibility="collapsed")
    {"Compute comparison": compute, "Linked EDA": eda, "Time context": time_context,
     "Method & evidence": method}[view](data)
