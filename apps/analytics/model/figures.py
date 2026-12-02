"""Shared Plotly styling, confusion matrices and tuning figures."""
from __future__ import annotations


import numpy as np
import pandas as pd
import plotly.graph_objects as go

from .chart_data import LINEAR

SURFACE = "#ffffff"
INK = "#25313b"  # primary text
INK2 = "#4b5967"  # subtitles, axis titles
MUTED = "#566473"  # tick labels
GRID = "#e1e6eb"  # hairline grid
AXIS = "#83909d"  # zero baseline
REF = "#6e7d8b"  # reference lines
ACCENT = "#1f4e79"  # blue: primary measure / confirmed outcome
SECONDARY = "#2d7973"  # teal: secondary measure, medium lightness
TERTIARY = "#d47b22"  # orange: third measure, lighter than blue and teal
SCORE_COLORS = (ACCENT, "#4a83b4", "#86afce")
RECALL = SECONDARY
PRECISION = "#7fbab2"
CAUTION = "#c5741e"  # orange: false alarms
OTHER = "#8f9499"  # neutral reference / untuned configuration
DARK_INK = "#111827"  # readable labels inside light bars
FONT = '"Source Sans", "Source Sans Pro", -apple-system, "Segoe UI", Helvetica, Arial, sans-serif'
# Sequential luminance: pale (low) to dark (high), including in grayscale.
SEQUENTIAL = [[0.0, "#f2f6fa"], [0.25, "#c5d9ea"], [0.5, "#86afce"], [0.75, "#4a83b4"], [1.0, ACCENT]]
VARIANT_COLORS = {"before": OTHER, "after": ACCENT}
CONFIG = {"displayModeBar": False, "responsive": True}


def cell_ink(value):
    """Choose black or white against the actual interpolated heatmap colour."""
    stops = np.array([stop for stop, _ in SEQUENTIAL])
    colours = np.array([[int(colour[i:i+2], 16)/255 for i in (1, 3, 5)] for _, colour in SEQUENTIAL])
    rgb = np.array([np.interp(value, stops, colours[:, channel]) for channel in range(3)])
    linear = np.where(rgb <= .04045, rgb/12.92, ((rgb+.055)/1.055)**2.4)
    luminance = float(linear @ np.array([.2126, .7152, .0722]))
    return "#000000" if (luminance+.05)/.05 >= 1.05/(luminance+.05) else "#ffffff"


def count_axis(maximum, integer=True, coarse=False):
    """Zero-based, rounded limits with readable ticks; no arbitrary 20% padding."""
    high = max(float(maximum), 1 if integer else .01)
    target = high / 4
    magnitude = 10 ** np.floor(np.log10(target))
    candidates = [v*magnitude for v in (1, 2, 2.5, 5, 10)]
    step = min(v for v in candidates if v >= target) if coarse else max(v for v in candidates if v <= target)
    if integer:
        step = max(1, float(np.ceil(step)))
    top = np.ceil(high/step)*step
    return [0, float(top)], np.arange(0, top+step*.1, step).tolist()


def rate_axis(high=1):
    """Include zero and the entire interval; use at least a 20-point span."""
    top = min(1., max(.2, np.ceil(float(high)*10)/10))
    step = .05 if top <= .2 else .1 if top <= .5 else .25 if top == 1 else .2
    ticks = np.arange(0, top+1e-9, step).tolist()
    if not np.isclose(ticks[-1], top):
        ticks.append(top)
    return dict(range=[0, top], tickvals=ticks, tickformat=".0%")


def mark_style(family: str, refit: bool) -> dict:
    """Stable line and marker styles for candidate families and the refit."""
    if refit:
        return {"dash": "dot", "symbol": "circle-open"}
    if family == LINEAR:
        return {"dash": "dash", "symbol": "diamond"}
    return {"dash": "solid", "symbol": "circle"}


def fmt(value: float, digits: int = 3) -> str:
    return f"{value:.{digits}f}" if np.isfinite(value) else "—"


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
        hoverlabel=dict(bgcolor=SURFACE, bordercolor=GRID, font=dict(color=INK, family=FONT, size=16)),
        legend=dict(font=dict(color=INK2, size=16), bgcolor="rgba(255,255,255,0.96)", itemclick=False, itemdoubleclick=False),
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
                showarrow=False, align="center", font=dict(color=cell_ink(z[i, j])))
    _style(fig, title, subtitle, height)
    fig.update_layout(margin=dict(l=4 if compact else 12, r=4 if compact else 12, t=6 if compact else 14, b=6 if compact else 78))
    fig.update_xaxes(type="category", title="Predicted →" if compact else "Predicted class", tickangle=0,
                     tickfont=dict(color=INK, size=15 if compact else 17), title_standoff=16)
    fig.update_yaxes(type="category", autorange="reversed", title="Actual ↓" if compact else "Actual class",
                     tickfont=dict(color=INK, size=15 if compact else 17), title_standoff=14)
    return fig


def _cell(share: float, count: float, big: float, small: float) -> str:
    """Confusion-matrix cell text: the share of the actual class large, the record count small under it."""
    return (f"<span style='font-size:{big}px'><b>{share:.1%}</b></span><br>"
            f"<span style='font-size:{small}px'>{int(count):,}</span>")


def _grouped(fig: go.Figure, categories: list[str]) -> None:
    fig.update_layout(barmode="group", bargap=0.32, bargroupgap=0.08, margin=dict(r=48))
    fig.update_xaxes(range=[0, 1], showgrid=True, gridcolor=GRID, tickvals=[0, 0.2, 0.4, 0.6, 0.8, 1.0], tickformat=".1f",
                     title="Metric score (0–1) · higher is better")
    fig.update_yaxes(type="category", categoryorder="array", categoryarray=categories, autorange="reversed",
                     tickfont=dict(color=INK, size=16), ticksuffix="  ")
    _zero_line(fig)


def fig_tuning(d: pd.DataFrame, title: str, subtitle: str, names: dict, height: int = 400,
               reference: tuple[str, float, str] | None = None) -> go.Figure:
    """Before vs after fine-tuning: grouped bars from zero per metric (rows metric, variant, value), value at the bar end.

    ``reference`` = (metric, value, label) draws a dotted line across that metric's row, e.g. the accuracy of calling
    every accident less severe. Its baseline value appears in the row label, and bar values move inside the ends."""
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
            insidetextfont=dict(color=DARK_INK if v == "before" else "#ffffff", size=16),
            customdata=np.c_[[names[v]] * len(g), [fmt(x, 6) for x in g["value"]]],
            hovertemplate="<b>%{y}</b> · %{customdata[0]}: %{customdata[1]}<extra></extra>"))
    _style(fig, title, subtitle, height)
    _grouped(fig, cats)
    labels = [name.replace("Balanced accuracy", "Balanced<br>accuracy") for name in cats]
    if ref_row is not None:
        _, x, _ = reference
        fig.add_shape(type="line", x0=x, x1=x, y0=ref_row - 0.46, y1=ref_row + 0.46, xref="x", yref="y",
                      line=dict(color=INK, width=1.5, dash="dot"))
        labels[ref_row] += f"<br><span style='font-size:12px'>Baseline {x:.3f}</span>"
        fig.update_layout(uniformtext=dict(minsize=16, mode="show"))  # Plotly would shrink the inside values to fit
    fig.update_xaxes(title="Metric score (0–1)", title_font_size=14, tickvals=[0, .5, 1],
                     tickformat=".1f", tickfont_size=13, tickangle=0, automargin=False)
    fig.update_yaxes(tickvals=cats, ticktext=labels, tickfont_size=14, automargin=False)
    fig.update_layout(showlegend=True, margin=dict(l=108, r=44, t=58 if title else 16, b=118, autoexpand=False),
                      legend=dict(orientation="h", x=0, xref="container", xanchor="left", y=0,
                                  yref="container", yanchor="bottom", font=dict(color=INK, size=15),
                                  bgcolor="rgba(0,0,0,0)"))
    return fig


# Stable semantic colours shared by error and score diagnostics.
UP = "#a84132"  # brick red: missed severe cases
DOWN = SECONDARY
