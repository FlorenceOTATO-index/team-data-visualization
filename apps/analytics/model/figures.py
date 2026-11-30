"""Shared Plotly styling, confusion matrices and tuning figures."""
from __future__ import annotations


import numpy as np
import pandas as pd
import plotly.graph_objects as go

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
FONT = '"Source Sans", "Source Sans Pro", -apple-system, "Segoe UI", Helvetica, Arial, sans-serif'
# Sequential luminance: dark (low) to light (high).
SEQUENTIAL = [[0.0, "#172940"], [0.25, "#254d68"], [0.5, "#2d7e93"], [0.75, "#52b9bb"], [1.0, "#88e5d4"]]
VARIANT_COLORS = {"before": "#7c91ac", "after": ACCENT}  # reference grey, tuned in the highlight blue
CONFIG = {"displayModeBar": False, "responsive": True}


def mark_style(family: str, refit: bool) -> dict:
    """Stable line and marker styles for candidate families and the refit."""
    if refit:
        return {"dash": "dot", "symbol": "circle-open"}
    if family == LINEAR:
        return {"dash": "dash", "symbol": "diamond"}
    return {"dash": "solid", "symbol": "circle"}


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


# Stable semantic colours shared by error and score diagnostics.
UP = "#fb929e"
DOWN = "#79b7ff"
