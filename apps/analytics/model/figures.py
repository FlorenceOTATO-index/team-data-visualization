"""Shared Plotly styling, readable confusion matrices, tuning and SHAP figures."""
from __future__ import annotations


import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from .chart_data import LINEAR

SURFACE = "#111f35"
INK = "#edf3fb"  # primary text
INK2 = "#adc0d7"  # subtitles, axis titles
MUTED = "#9aadc5"  # tick labels
GRID = "#2a3c55"  # hairline grid
AXIS = "#6d829c"  # zero baseline
REF = "#7d91ac"  # chance diagonal
ACCENT = "#63d8cb"  # chosen model
OTHER = "#60718a"  # other models
OTHER_LINE = "#7c91ac"  # other models' ROC curves (thin lines need a little more ink)
FONT = '"Source Sans", "Source Sans Pro", -apple-system, "Segoe UI", Helvetica, Arial, sans-serif'
# Sequential luminance: dark (low) to light (high).
SEQUENTIAL = [[0.0, "#172940"], [0.25, "#254d68"], [0.5, "#2d7e93"], [0.75, "#52b9bb"], [1.0, "#88e5d4"]]
VARIANT_COLORS = {"before": "#7c91ac", "after": ACCENT}  # reference grey, tuned in the highlight blue
CONFIG = {"displayModeBar": False, "responsive": True}


def mark_style(family: str, refit: bool) -> dict:
    """Line dash, marker symbol and bar hatching for an entry (see the module docstring)."""
    if refit:
        return {"dash": "dot", "symbol": "circle-open", "pattern": "/"}
    if family == LINEAR:
        return {"dash": "dash", "symbol": "diamond", "pattern": ""}
    return {"dash": "solid", "symbol": "circle", "pattern": ""}


def fmt(value: float, digits: int = 3) -> str:
    return f"{value:.{digits}f}"


def _title(title: str, subtitle: str) -> str:
    if not title:
        return ""
    return f"<b>{title}</b>" + (f"<br><span style='font-size:16px;color:{INK2}'>{subtitle}</span>" if subtitle else "")


def _style(fig: go.Figure, title: str, subtitle: str, height: int) -> go.Figure:
    """Shared chrome: left-aligned title block above the plot area (auto-sized margin), hairline grid, no mode bar."""
    fig.update_layout(
        title=dict(text=_title(title, subtitle), x=0, xanchor="left", xref="container", y=1, yref="paper",
                   yanchor="bottom", automargin=True, pad=dict(b=14, l=2), font=dict(size=18, color=INK)),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor=SURFACE, height=height, showlegend=False,
        font=dict(family=FONT, color=INK, size=16), margin=dict(l=4, r=20, t=8, b=8),
        hoverlabel=dict(bgcolor="#111f35", bordercolor="#2a3c55", font=dict(color=INK, family=FONT, size=16)),
        legend=dict(font=dict(color=INK2, size=16), bgcolor="rgba(17,31,53,0.96)", itemclick=False, itemdoubleclick=False),
        dragmode=False,
    )
    axis = dict(showgrid=False, zeroline=False, showline=False, ticks="", tickfont=dict(color=MUTED, size=16),
                title_font=dict(color=INK2, size=17), fixedrange=True, automargin=True)
    fig.update_xaxes(**axis)
    fig.update_yaxes(**axis)
    return fig


def _zero_line(fig: go.Figure) -> None:
    fig.add_shape(type="line", x0=0, x1=0, y0=0, y1=1, yref="paper", line=dict(color=AXIS, width=1))


def fig_confusion(cm: pd.DataFrame, shares: pd.DataFrame, title: str, subtitle: str, height: int = 440,
                  compact: bool = False) -> go.Figure:
    """Two actual rows and predicted columns; row shares in large text, counts on a separate line."""
    z, counts = shares.to_numpy(float), cm.to_numpy(float)
    labels = ["Less<br>severe", "More<br>severe"]
    fig = go.Figure(go.Heatmap(
        z=z, x=labels, y=labels, zmin=0, zmax=1, colorscale=SEQUENTIAL, xgap=5, ygap=5,
        customdata=counts, showscale=False,
        hovertemplate="Actual %{y}<br>Predicted %{x}<br>%{z:.1%} of this actual class<br>%{customdata:,.0f} accidents<extra></extra>"))
    for i, actual in enumerate(labels):
        for j, predicted in enumerate(labels):
            fig.add_annotation(x=predicted, y=actual, text=_cell(z[i, j], counts[i, j], 24 if compact else 28, 16 if compact else 18),
                showarrow=False, align="center", font=dict(color="#091321" if z[i, j] > .55 else INK))
    _style(fig, title, subtitle, height)
    fig.update_layout(margin=dict(l=4 if compact else 12, r=4 if compact else 12, t=6 if compact else 14, b=6 if compact else 78))
    fig.update_xaxes(type="category", title=None if compact else "Predicted class", tickangle=0,
                     tickfont=dict(color=INK, size=15 if compact else 17), title_standoff=16)
    fig.update_yaxes(type="category", autorange="reversed", title=None if compact else "Actual class",
                     tickfont=dict(color=INK, size=15 if compact else 17), title_standoff=14)
    return fig


def _cell(share: float, count: float, big: float, small: float) -> str:
    """Confusion-matrix cell text: the share of the actual class large, the record count small under it."""
    return (f"<span style='font-size:{big}px'><b>{share:.1%}</b></span><br>"
            f"<span style='font-size:{small}px'>{int(count):,}</span>")


def _grouped(fig: go.Figure, categories: list[str]) -> None:
    fig.update_layout(barmode="group", bargap=0.32, bargroupgap=0.08, margin=dict(r=48))
    fig.update_xaxes(range=[0, 1], showgrid=True, gridcolor=GRID, tickvals=[0, 0.2, 0.4, 0.6, 0.8, 1.0], tickformat=".1f")
    fig.update_yaxes(type="category", categoryorder="array", categoryarray=categories, autorange="reversed",
                     tickfont=dict(color=INK, size=16), ticksuffix="  ")
    _zero_line(fig)


def fig_tuning(d: pd.DataFrame, title: str, subtitle: str, names: dict, height: int = 400,
               reference: tuple[str, float, str] | None = None) -> go.Figure:
    """Before vs after fine-tuning: grouped bars from zero per metric (rows metric, variant, value), value at the bar end.

    ``reference`` = (metric, value, label) draws a dotted line across that metric's row, e.g. the accuracy of calling
    every accident less severe. That row's values move inside the bar ends so the line never crosses them."""
    cats = list(dict.fromkeys(d["metric"]))
    ref_row = cats.index(reference[0]) if reference and reference[0] in cats else None
    fig = go.Figure()
    for v in ("before", "after"):
        g = d[d["variant"] == v]
        inside = [ref_row is not None and m == cats[ref_row] for m in g["metric"]]
        fig.add_trace(go.Bar(
            x=g["value"], y=g["metric"], orientation="h", name=names[v],
            marker=dict(color=VARIANT_COLORS[v], line=dict(width=0), cornerradius=3),
            text=[fmt(x) for x in g["value"]], textposition=["inside" if i else "outside" for i in inside],
            insidetextanchor="end", cliponaxis=False, textfont=dict(color=INK, size=16),
            insidetextfont=dict(color="#091321" if v == "after" else INK, size=16),
            customdata=np.c_[[names[v]] * len(g), [fmt(x, 6) for x in g["value"]]],
            hovertemplate="<b>%{y}</b> · %{customdata[0]}: %{customdata[1]}<extra></extra>"))
    _style(fig, title, subtitle, height)
    _grouped(fig, cats)
    if ref_row is not None:
        _, x, label = reference
        fig.add_shape(type="line", x0=x, x1=x, y0=ref_row - 0.46, y1=ref_row + 0.46, xref="x", yref="y",
                      line=dict(color=INK, width=1.5, dash="dot"))
        fig.add_annotation(x=x, y=ref_row - 0.46, xref="x", yref="y", text=label, showarrow=False, xanchor="right",
                           yanchor="bottom", xshift=-4, align="right", font=dict(color=INK, size=15))
        fig.update_layout(uniformtext=dict(minsize=16, mode="show"))  # Plotly would shrink the inside values to fit
    fig.update_layout(showlegend=True, legend=dict(orientation="h", x=0, xanchor="left", y=-0.1, yanchor="top",
                                                   font=dict(color=INK, size=16), bgcolor="rgba(0,0,0,0)"))
    return fig


# ----------------------------------------------------------------------------
# Explainability (Random Forest tab): feature importance and SHAP
# ----------------------------------------------------------------------------
# SHAP sign, a diverging pair at different lightness so it survives grayscale: red pushes P(more severe) up, blue
# down. The bar direction from zero says the same thing, so colour is never the only cue.
UP = "#fb929e"  # positive contribution
DOWN = "#79b7ff"  # negative contribution


def sign_colours(values) -> list[str]:
    return [UP if v > 0 else (DOWN if v < 0 else OTHER) for v in values]


def _signed(x: float, digits: int = 3) -> str:
    return f"{x:+.{digits}f}".replace("-", "−")


def fig_importance(d: pd.DataFrame, chosen: str | None, shap_title: str, impurity_title: str,
                   height: int = 400) -> go.Figure:
    """Mean |SHAP| next to impurity importance: two bar panels on one feature axis (rows of
    ``explain.importance_rows``, largest mean |SHAP| first), bars from zero, values at the bar ends. The chosen feature
    is blue and bold, the others grey. Each panel is one trace in row order, so a click reads the feature from the
    point index."""
    labels = list(d["label"])
    panels = [("shap", shap_title, 1.0, "{:.3f}", "Mean |SHAP|"), ("impurity", impurity_title, 100.0, "{:.1f}%", "Impurity importance")]
    fig = make_subplots(rows=1, cols=2, shared_yaxes=True, horizontal_spacing=0.07,
                        subplot_titles=[f"<b>{t}</b>" for _, t, *_ in panels])
    colours = [ACCENT if f == chosen else OTHER for f in d["feature"]]
    for k, (col, _, scale, form, name) in enumerate(panels, start=1):
        vals = [float(v) * scale for v in d[col]]
        shown = [form.format(v) for v in vals]
        fig.add_trace(go.Bar(
            x=vals, y=labels, orientation="h", width=0.6, name=name,
            marker=dict(color=colours, line=dict(width=0), cornerradius=3),
            text=[f"<b>{t}</b>" if f == chosen else f"<span style='color:{INK2}'>{t}</span>"
                  for f, t in zip(d["feature"], shown)],
            textposition="outside", cliponaxis=False, textfont=dict(color=INK, size=16),
            selected=dict(marker=dict(opacity=1)), unselected=dict(marker=dict(opacity=1)),
            customdata=np.c_[d["feature"], [f"{float(v):.6f}" for v in d[col]], d[f"{col}_rank"]],
            hovertemplate=f"<b>%{{y}}</b> (%{{customdata[0]}})<br>{name}: %{{customdata[1]}} · rank %{{customdata[2]}}"
                          "<extra></extra>"), row=1, col=k)
        hi = max(vals) * 1.22 if vals and max(vals) > 0 else 1.0
        fig.update_xaxes(range=[0, hi], showgrid=True, gridcolor=GRID, nticks=4, ticksuffix="%" if scale == 100 else "",
                         fixedrange=False, minallowed=0, maxallowed=hi, row=1, col=k)
        fig.add_shape(type="line", x0=0, x1=0, y0=0, y1=1, xref=f"x{k if k > 1 else ''}", yref="paper",
                      line=dict(color=AXIS, width=1))
    _style(fig, "", "", height)
    fig.update_layout(margin=dict(l=4, r=40, t=30, b=8), bargap=0.3)
    names = [f"<b>{lab}</b>" if f == chosen else f"<span style='color:{INK2}'>{lab}</span>"
             for f, lab in zip(d["feature"], labels)]
    fig.update_yaxes(type="category", categoryorder="array", categoryarray=labels, autorange="reversed",
                     tickvals=labels, ticktext=names, tickfont=dict(color=INK, size=16), ticksuffix="  ", row=1, col=1)
    for k, a in enumerate(fig.layout.annotations[:2], start=1):
        a.update(x=fig.layout[f"xaxis{k if k > 1 else ''}"].domain[0], xanchor="left", font=dict(color=INK, size=16))
    return fig


SHAP_AXIS = "SHAP value (change in P(more severe))"


def fig_shap_groups(g: pd.DataFrame, height: int = 400) -> go.Figure:
    """Average SHAP value per group of a feature (rows group, mean, count, in display order), bars from zero, red when
    the group pushes P(more severe) up and blue when down; the group size follows its name."""
    groups, means, counts = list(g["group"]), [float(v) for v in g["mean"]], [int(n) for n in g["count"]]
    fig = go.Figure(go.Bar(
        x=means, y=groups, orientation="h", width=0.6, marker=dict(color=sign_colours(means), line=dict(width=0), cornerradius=3),
        text=[_signed(m) for m in means], textposition="outside", cliponaxis=False, textfont=dict(color=INK, size=16),
        customdata=np.c_[[f"{m:+.6f}" for m in means], counts],
        hovertemplate="<b>%{y}</b><br>Average SHAP: %{customdata[0]}<br>%{customdata[1]:,} cohort accidents<extra></extra>"))
    _style(fig, "", "", height)
    lo, hi = min(0.0, *means), max(0.0, *means)
    pad = 0.45 * ((hi - lo) or 0.01)  # room for the value beside each bar end, also on a phone
    fig.update_xaxes(range=[lo - (pad if lo < 0 else 0.02 * pad), hi + (pad if hi > 0 else 0.02 * pad)], showgrid=True,
                     gridcolor=GRID, nticks=5, tickformat="+.2f", title="Average SHAP value<br>(change in P(more severe))")
    fig.update_yaxes(type="category", categoryorder="array", categoryarray=groups, autorange="reversed", tickvals=groups,
                     ticktext=[f"{x}  <span style='color:{MUTED}'>{n:,}</span>" for x, n in zip(groups, counts)],
                     tickfont=dict(color=INK, size=16), ticksuffix="  ")
    fig.update_layout(bargap=0.3, margin=dict(l=4, r=24, t=8, b=8))
    _zero_line(fig)
    return fig


def fig_shap_numeric(points: pd.DataFrame, bins: pd.DataFrame, x_title: str, height: int = 400) -> go.Figure:
    """SHAP value against the feature value, one dot per cohort accident (red above zero, blue below), with the
    average of equal-count bins as a dark line."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=points["x"], y=points["shap"], mode="markers", name="Accident",
        marker=dict(size=5, color=sign_colours(points["shap"]), opacity=0.55, line=dict(width=0)),
        customdata=points["row_id"],
        hovertemplate=f"%{{customdata}}<br>{x_title}: %{{x:.4g}}<br>SHAP: %{{y:+.4f}}<extra></extra>"))
    fig.add_trace(go.Scatter(
        x=bins["x"], y=bins["shap"], mode="lines+markers", name="Average", line=dict(color=INK, width=2),
        marker=dict(size=6, color=INK), customdata=bins["count"],
        hovertemplate=f"Average of %{{customdata:,}} accidents<br>{x_title}: %{{x:.4g}}<br>SHAP: %{{y:+.4f}}<extra></extra>"))
    _style(fig, "", "", height)
    first = bins.iloc[0]  # labelled at its start, below the line: the dense end of the cloud stays clear
    fig.add_annotation(x=float(first["x"]), y=float(first["shap"]), text="Average", showarrow=False, xanchor="left",
                       yanchor="top", xshift=2, yshift=-8, font=dict(color=INK, size=16),
                       bgcolor="rgba(17,31,53,0.92)")
    fig.add_hline(y=0, line=dict(color=AXIS, width=1))
    fig.update_xaxes(title=x_title)
    fig.update_yaxes(title=SHAP_AXIS, showgrid=True, gridcolor=GRID, nticks=6, tickformat="+.2f")
    fig.update_layout(margin=dict(l=4, r=16, t=8, b=8))
    return fig


def fig_contributions(steps: pd.DataFrame, height: int = 500) -> go.Figure:
    """Independent signed SHAP effects on a full, zero-centred percentage-point scale.

    Unlike cumulative waterfall steps, these bars can be sorted without changing their meaning.
    The caller separately shows baseline + sum of effects = model score.
    """
    values = steps["contribution"].astype(float)*100
    labels = [str(label).replace(" = ", "<br>") for label in steps["label"]]
    fig = go.Figure(go.Bar(
        x=values, y=labels, orientation="h", width=.65,
        marker=dict(color=sign_colours(values), cornerradius=2),
        text=[f"{_signed(v, 1)} pp" for v in values], textposition="outside", cliponaxis=False,
        textfont=dict(size=17, color=INK), customdata=list(steps["label"]),
        hovertemplate="<b>%{customdata}</b><br>Contribution: %{x:+.2f} percentage points<extra></extra>"))
    _style(fig, "", "", height)
    fig.update_xaxes(range=[-100, 100], tickvals=[-100, 0, 100], ticktext=["−100", "0", "+100"],
                     title="Score change<br>(percentage points)<br>zero = no effect",
                     showgrid=True, gridcolor=GRID)
    fig.update_yaxes(type="category", categoryorder="array", categoryarray=labels,
                     autorange="reversed", tickfont=dict(size=16, color=INK))
    fig.update_layout(margin=dict(l=4, r=18, t=8, b=8))
    _zero_line(fig)
    return fig
