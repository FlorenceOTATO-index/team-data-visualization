"""Plotly figures for the baseline dashboard. Each one draws the rows ``chart_data`` returns, nothing else.

Rules kept by every figure:
- The page prints each chart's heading (its takeaway, the chart name and the split with its row count) right above it,
  so the figures carry no title of their own; the two small figures inside the fine-tuning tile keep a short one.
- Bars start at zero; dot and line charts carry direct labels or a legend.
- Colour encodes one thing: the chosen model is teal (``ACCENT``), every other model grey. That survives grayscale
  printing and colour-vision deficiency, and the same teal marks the chosen model on every chart. Model names come from
  axis labels, point labels and the legend; the family from a second cue (``mark_style``): tree ensembles are solid
  lines and circles, linear models dashed lines and diamonds, and the refit of the selected model is hatched, dotted
  and an open circle.
- Text uses ink colours, never the series colour. Grids are hairlines on the value axis only.
"""
from __future__ import annotations

import math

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
    return f"<b>{title}</b>" + (f"<br><span style='font-size:12.5px;color:{INK2}'>{subtitle}</span>" if subtitle else "")


def _style(fig: go.Figure, title: str, subtitle: str, height: int) -> go.Figure:
    """Shared chrome: left-aligned title block above the plot area (auto-sized margin), hairline grid, no mode bar."""
    fig.update_layout(
        title=dict(text=_title(title, subtitle), x=0, xanchor="left", xref="container", y=1, yref="paper",
                   yanchor="bottom", automargin=True, pad=dict(b=14, l=2), font=dict(size=15, color=INK)),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor=SURFACE, height=height, showlegend=False,
        font=dict(family=FONT, color=INK, size=13), margin=dict(l=4, r=20, t=8, b=8),
        hoverlabel=dict(bgcolor="#111f35", bordercolor="#2a3c55", font=dict(color=INK, family=FONT, size=13)),
        legend=dict(font=dict(color=INK2, size=12.5), bgcolor="rgba(17,31,53,0.96)", itemclick="toggle"),
        dragmode=False,
    )
    axis = dict(showgrid=False, zeroline=False, showline=False, ticks="", tickfont=dict(color=MUTED, size=12),
                title_font=dict(color=INK2, size=12.5), fixedrange=True, automargin=True)
    fig.update_xaxes(**axis)
    fig.update_yaxes(**axis)
    return fig


def highlight(models, focus: str | None, other: str = OTHER) -> list[str]:
    """ACCENT for the chosen model, ``other`` for the rest (every mark teal when nothing is chosen)."""
    return [ACCENT if focus in (None, m) else other for m in models]


def _clickable_x(fig: go.Figure, lo: float, hi: float) -> None:
    """Make a click select the mark under the cursor (Streamlit reads the selection to focus a model).

    Plotly selects on click only when an axis can move, so the x-axis is freed but pinned to its range with
    minallowed/maxallowed (axis units: log10 on a log axis); a drag then cannot pan the chart."""
    fig.update_xaxes(fixedrange=False, minallowed=lo, maxallowed=hi)


def _zero_line(fig: go.Figure) -> None:
    fig.add_shape(type="line", x0=0, x1=0, y0=0, y1=1, yref="paper", line=dict(color=AXIS, width=1))


def fig_scorecard(d: pd.DataFrame, metric_title: str, x_max: float, focus: str | None = None, digits: int = 3,
                  height: int = 420) -> go.Figure:
    """The ranking metric next to the more-severe recall and precision: three bar panels on one model axis, one row
    per entry of ``chart_data.scorecard`` (best first on the metric), bars from zero, values at the bar ends. The chosen
    entry is blue and bold, the others grey; the refit is hatched. Each panel is one trace in row order, so a click
    reads the model from the point index."""
    models = list(d["model"])
    panels = [("value", metric_title, x_max), ("recall", "Recall · more severe", 1.0),
              ("precision", "Precision · more severe", 1.0)]
    fig = make_subplots(rows=1, cols=len(panels), shared_yaxes=True, horizontal_spacing=0.06,
                        subplot_titles=[f"<b>{t}</b>" for _, t, _ in panels])
    hatch = [mark_style(f, bool(r))["pattern"] for f, r in zip(d["family"], d["refit"])]
    colours = highlight(models, focus)
    for k, (col, label, hi) in enumerate(panels, start=1):
        vals = [float(v) for v in d[col]]
        shown = ["n/a" if not math.isfinite(v) else fmt(v, digits) for v in vals]
        fig.add_trace(go.Bar(
            x=vals, y=models, orientation="h", width=0.58, name=label,
            marker=dict(color=colours, line=dict(width=0), cornerradius=3,
                        pattern=dict(shape=hatch, fgcolor=SURFACE, fgopacity=0.8, size=6, solidity=0.3)),
            text=[f"<b>{t}</b>" if m == focus else f"<span style='color:{INK2}'>{t}</span>" for m, t in zip(models, shown)],
            textposition="outside", cliponaxis=False, textfont=dict(color=INK, size=12),
            selected=dict(marker=dict(opacity=1)), unselected=dict(marker=dict(opacity=1)),
            customdata=np.c_[models, ["n/a" if not math.isfinite(v) else fmt(v, 6) for v in vals]],
            hovertemplate="<b>%{customdata[0]}</b><br>" + label + ": %{customdata[1]}<extra></extra>"), row=1, col=k)
    _style(fig, "", "", height)
    fig.update_layout(margin=dict(l=4, r=40, t=30, b=8), bargap=0.3)
    for k, (_, _, hi) in enumerate(panels, start=1):
        ticks = [0, 0.5, 1.0] if hi == 1.0 else None
        fig.update_xaxes(range=[0, hi], showgrid=True, gridcolor=GRID, gridwidth=1, tickvals=ticks, nticks=None if ticks else 4,
                         tickformat=".1f" if ticks else None, fixedrange=False, minallowed=0, maxallowed=hi, row=1, col=k)
        fig.add_shape(type="line", x0=0, x1=0, y0=0, y1=1, xref=f"x{k if k > 1 else ''}", yref="paper",
                      line=dict(color=AXIS, width=1))
    names = [f"<b>{m}</b>" if m == focus else f"<span style='color:{INK2}'>{m}</span>" for m in models]
    fig.update_yaxes(type="category", categoryorder="array", categoryarray=models, autorange="reversed",
                     tickvals=models, ticktext=names, tickfont=dict(color=INK, size=12.5), ticksuffix="  ", row=1, col=1)
    for k, a in enumerate(fig.layout.annotations[:len(panels)], start=1):  # panel names, left-aligned over each panel
        a.update(x=fig.layout[f"xaxis{k if k > 1 else ''}"].domain[0], xanchor="left", font=dict(color=INK, size=12.5))
    return fig


def fig_roc(curves: pd.DataFrame, aucs: pd.DataFrame, title: str, subtitle: str, focus: str | None = None,
            height: int = 500) -> go.Figure:
    """Every entry's stored ROC points on one chart; the legend (best first) carries the metrics-file ROC-AUC.

    ``aucs`` is ``chart_data.roc_auc_table`` (model, roc_auc_more_severe_3_4, family, refit). Trace 0 is the chance
    diagonal; the chosen entry is drawn last, in blue and thicker, the others thin and grey.
    """
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(color=REF, dash="dot", width=1.2),
                             hoverinfo="skip", showlegend=False))
    order = list(aucs["model"])
    draw = [m for m in order[::-1] if m != focus] + ([focus] if focus in order else [])  # the chosen curve on top
    for m in draw:
        g = curves[curves["model"] == m]
        a = aucs[aucs["model"] == m].iloc[0]
        auc, ms = float(a["roc_auc_more_severe_3_4"]), mark_style(a["family"], bool(a["refit"]))
        has_t = "threshold" in g.columns
        fig.add_trace(go.Scatter(
            x=g["fpr"], y=g["tpr"], mode="lines", name=f"{fmt(auc)}  {m}", legendrank=order.index(m),
            line=dict(color=highlight([m], focus, OTHER_LINE)[0], width=3 if m == focus else 1.6, dash=ms["dash"]),
            customdata=g[["threshold"]].to_numpy() if has_t else None,
            hovertemplate=f"<b>{m}</b> · ROC-AUC {fmt(auc, 4)}<br>False-positive rate %{{x:.3f}}<br>"
                          "True-positive rate %{y:.3f}" + ("<br>Score threshold %{customdata[0]:.3f}" if has_t else "")
                          + "<extra></extra>"))
    _style(fig, title, subtitle, height)
    fig.update_layout(showlegend=True, legend=dict(x=0.99, y=0.02, xanchor="right", yanchor="bottom", itemwidth=30,
                                                   title=dict(text="<b>ROC-AUC</b>", font=dict(color=INK, size=11.5)),
                                                   font=dict(color=INK, size=11.5), bordercolor=GRID, borderwidth=1))
    # Horizontal, just under the diagonal: the plot is not square, so a rotated label would not follow the line.
    fig.add_annotation(x=0.64, y=0.6, xanchor="left", yanchor="top", text="Chance", showarrow=False,
                       font=dict(color=MUTED, size=11.5))
    grid = dict(showgrid=True, gridcolor=GRID, gridwidth=1, tickvals=[0, 0.25, 0.5, 0.75, 1],
                ticktext=["0", "0.25", "0.5", "0.75", "1"])
    # No forced square: in a narrow tile a square plot floats above the paper bottom and the legend (placed on the
    # paper) would sit on the x-axis labels. Filling the tile keeps the legend inside the empty lower-right corner.
    fig.update_xaxes(range=[0, 1], title="False-positive rate", **grid)
    fig.update_yaxes(range=[0, 1.005], title="True-positive rate (more severe)", **grid)
    return fig


def _place_labels(xs, ys, labels, x_range, y_range, width=260, height=250, char=6.6, line=16, marker=9):
    """Greedy direct-label placement: right, left, above, below, above-left, below-left; the first spot that hits no
    other label or marker and stays inside the plot. ``width`` is the narrowest plot the tile allows (a phone), so
    the labels also fit there."""
    def px(x, y):
        return ((x - x_range[0]) / (x_range[1] - x_range[0]) * width, (y - y_range[0]) / (y_range[1] - y_range[0]) * height)

    pts = [px(x, y) for x, y in zip(xs, ys)]
    boxes: list[tuple[float, float, float, float]] = []
    out = []
    for i, ((cx, cy), text) in enumerate(zip(pts, labels)):
        w, h = len(text) * char, line
        cand = {"middle right": (cx + marker, cy - h / 2, cx + marker + w, cy + h / 2),
                "middle left": (cx - marker - w, cy - h / 2, cx - marker, cy + h / 2),
                "top center": (cx - w / 2, cy + marker, cx + w / 2, cy + marker + h),
                "bottom center": (cx - w / 2, cy - marker - h, cx + w / 2, cy - marker),
                "top left": (cx - marker / 2 - w, cy + marker, cx - marker / 2, cy + marker + h),
                "bottom left": (cx - marker / 2 - w, cy - marker - h, cx - marker / 2, cy - marker)}

        def cost(b, i=i):
            hit = sum(max(0, min(b[2], o[2]) - max(b[0], o[0])) * max(0, min(b[3], o[3]) - max(b[1], o[1])) for o in boxes)
            hit += sum(400 for j, (qx, qy) in enumerate(pts)
                       if j != i and b[0] - marker < qx < b[2] + marker and b[1] - marker < qy < b[3] + marker)
            outside = max(0, -b[0]) + max(0, b[2] - width - 10) + max(0, -b[1]) + max(0, b[3] - height)
            return hit + outside * 20

        best = min(cand, key=lambda k: (cost(cand[k]), list(cand).index(k)))
        boxes.append(cand[best])
        out.append(best)
    return out


def fig_cost(d: pd.DataFrame, title: str, subtitle: str, y_title: str, bounded: bool, focus: str | None = None,
             height: int = 400) -> go.Figure:
    """Scatter of fit time (log x) against a metric, one labelled point per entry (one trace each, in row order);
    marker shape from ``mark_style``, the chosen model blue and the others grey."""
    lx = np.log10(d["seconds"].astype(float))
    x_range = [float(lx.min()) - 0.18, float(lx.max()) + 0.18]
    lo, hi = float(d["value"].min()), float(d["value"].max())
    pad = max((hi - lo) * 0.18, 0.01)
    y_range = [lo - pad, hi + pad]
    if bounded:
        y_range = [max(0.0, y_range[0]), min(1.0, y_range[1])]
    pos = _place_labels(list(lx), list(d["value"]), list(d["model"]), x_range, y_range)
    fig = go.Figure()
    for (_, r), p in zip(d.iterrows(), pos):
        chosen = r["model"] == focus
        color = highlight([r["model"]], focus)[0]
        ms = mark_style(r["family"], bool(r["refit"]))
        trained = "development split (fit + validation)" if r["refit"] else "fit split"
        fig.add_trace(go.Scatter(
            x=[r["seconds"]], y=[r["value"]], mode="markers+text", textposition=p, cliponaxis=False,
            text=[f"<b>{r['model']}</b>" if chosen else r["model"]], textfont=dict(color=INK if chosen else INK2, size=12.5),
            marker=dict(color=color, size=16 if chosen else 13, symbol=ms["symbol"],
                        line=dict(color=color if r["refit"] else SURFACE, width=2.2 if r["refit"] else 1.5)),
            customdata=[[r["model"], fmt(r["value"], 6), r["family"], trained]], name=r["model"], showlegend=False,
            hovertemplate=f"<b>%{{customdata[0]}}</b> · %{{customdata[2]}}<br>Fit time %{{x:,.1f}} s on the "
                          f"%{{customdata[3]}}<br>{y_title}: %{{customdata[1]}}<extra></extra>"))
    _style(fig, title, subtitle, height)
    ticks = [t for t in (10, 20, 30, 50, 100, 200, 300, 500, 1000, 2000, 3000) if x_range[0] <= math.log10(t) <= x_range[1]]
    fig.update_xaxes(type="log", range=x_range, title="Fit time on the fit split, seconds<br>(log scale; one run)", showgrid=True,
                     gridcolor=GRID, tickvals=ticks, ticktext=[f"{t:,}" for t in ticks])
    fig.update_yaxes(range=y_range, title=y_title, showgrid=True, gridcolor=GRID, tickformat=".2f", nticks=6)
    _clickable_x(fig, x_range[0], x_range[1])
    return fig


def fig_confusion(cm: pd.DataFrame, shares: pd.DataFrame, title: str, subtitle: str, height: int = 450) -> go.Figure:
    """2x2 counts (actual on rows, predicted on columns); shade = share of the actual class, keyed by the colour bar."""
    z = shares.to_numpy(float)
    counts = cm.to_numpy(float)
    xs = [str(c).replace(" (", "<br>(") for c in cm.columns]
    ys = [str(c).replace(" (", "<br>(") for c in cm.index]
    fig = go.Figure(go.Heatmap(
        z=z, x=xs, y=ys, zmin=0, zmax=1, colorscale=SEQUENTIAL, xgap=3, ygap=3, customdata=counts, showscale=False,
        hovertemplate="Actual %{y}<br>Predicted %{x}<br>%{z:.1%} of the actual class · %{customdata:,.0f} records"
                      "<extra></extra>"))
    for i, yv in enumerate(ys):
        for j, xv in enumerate(xs):
            fig.add_annotation(x=xv, y=yv, showarrow=False, font=dict(color="#091321" if z[i, j] > 0.55 else INK),
                               text=_cell(z[i, j], counts[i, j], 22, 12.5))
    _style(fig, title, subtitle, height)
    fig.update_xaxes(type="category", side="bottom", title="Predicted class", tickangle=0,
                     tickfont=dict(color=INK, size=12.5))
    fig.update_yaxes(type="category", autorange="reversed", title="Actual class (each row = 100%)",
                     tickfont=dict(color=INK, size=12.5), ticksuffix="  ")
    return fig


def _cell(share: float, count: float, big: float, small: float) -> str:
    """Confusion-matrix cell text: the share of the actual class large, the record count small under it."""
    return (f"<span style='font-size:{big}px'><b>{share:.1%}</b></span><br>"
            f"<span style='font-size:{small}px'>{int(count):,}</span>")


def fig_confusion_pair(pairs: list[tuple[str, pd.DataFrame, pd.DataFrame]], title: str, subtitle: str,
                       height: int = 400) -> go.Figure:
    """Two 2x2 count matrices side by side on one shared "Actual class" axis: (name, counts, shares) each. Same shading
    as ``fig_confusion`` (share of the actual class, 0-100%); the share is printed in every cell, so no colour bar."""
    fig = make_subplots(rows=1, cols=len(pairs), shared_yaxes=True, horizontal_spacing=0.04,
                        subplot_titles=[f"<b>{name}</b>" for name, _, _ in pairs])
    for k, (name, cm, shares) in enumerate(pairs, start=1):
        z, counts = shares.to_numpy(float), cm.to_numpy(float)
        xs = [str(c).replace(" ", "<br>", 1) for c in cm.columns]  # two short lines: the cells stay wide on a phone
        ys = [str(c).replace(" ", "<br>", 1) for c in cm.index]
        fig.add_trace(go.Heatmap(
            z=z, x=xs, y=ys, zmin=0, zmax=1, colorscale=SEQUENTIAL, xgap=3, ygap=3, customdata=counts, showscale=False,
            name=name, hovertemplate=f"<b>{name}</b><br>Actual %{{y}}<br>Predicted %{{x}}<br>%{{z:.1%}} of the actual "
                                     "class · %{customdata:,.0f} records<extra></extra>"), row=1, col=k)
        for i, yv in enumerate(ys):
            for j, xv in enumerate(xs):
                fig.add_annotation(x=xv, y=yv, xref=f"x{k if k > 1 else ''}", yref=f"y{k if k > 1 else ''}", showarrow=False,
                                   font=dict(color="#091321" if z[i, j] > 0.55 else INK), text=_cell(z[i, j], counts[i, j], 17, 11))
        fig.update_xaxes(type="category", side="bottom", title="Predicted class", tickfont=dict(color=INK, size=12),
                         tickangle=0, row=1, col=k)
    _style(fig, title, subtitle, height)
    fig.update_layout(title_pad_b=44 if subtitle else 26)  # room for the matrix names under the title block
    for a in fig.layout.annotations[:len(pairs)]:  # the matrix names
        a.update(font=dict(color=INK, size=12.5), yshift=4)
    fig.update_yaxes(type="category", autorange="reversed", tickfont=dict(color=INK, size=12), ticksuffix=" ")
    fig.update_yaxes(title="Actual class (each row = 100%)", row=1, col=1)
    return fig


def _grouped(fig: go.Figure, categories: list[str]) -> None:
    fig.update_layout(barmode="group", bargap=0.32, bargroupgap=0.08, margin=dict(r=48))
    fig.update_xaxes(range=[0, 1], showgrid=True, gridcolor=GRID, tickvals=[0, 0.2, 0.4, 0.6, 0.8, 1.0], tickformat=".1f")
    fig.update_yaxes(type="category", categoryorder="array", categoryarray=categories, autorange="reversed",
                     tickfont=dict(color=INK, size=13), ticksuffix="  ")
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
            insidetextanchor="end", cliponaxis=False, textfont=dict(color=INK, size=12.5),
            insidetextfont=dict(color="#091321" if v == "after" else INK, size=12.5),
            customdata=np.c_[[names[v]] * len(g), [fmt(x, 6) for x in g["value"]]],
            hovertemplate="<b>%{y}</b> · %{customdata[0]}: %{customdata[1]}<extra></extra>"))
    _style(fig, title, subtitle, height)
    _grouped(fig, cats)
    if ref_row is not None:
        _, x, label = reference
        fig.add_shape(type="line", x0=x, x1=x, y0=ref_row - 0.46, y1=ref_row + 0.46, xref="x", yref="y",
                      line=dict(color=INK, width=1.5, dash="dot"))
        fig.add_annotation(x=x, y=ref_row - 0.46, xref="x", yref="y", text=label, showarrow=False, xanchor="right",
                           yanchor="bottom", xshift=-4, align="right", font=dict(color=INK, size=11.5))
        fig.update_layout(uniformtext=dict(minsize=12, mode="show"))  # Plotly would shrink the inside values to fit
    fig.update_layout(showlegend=True, legend=dict(orientation="h", x=0, xanchor="left", y=-0.1, yanchor="top",
                                                   font=dict(color=INK, size=12.5), bgcolor="rgba(0,0,0,0)"))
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
            textposition="outside", cliponaxis=False, textfont=dict(color=INK, size=12),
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
                     tickvals=labels, ticktext=names, tickfont=dict(color=INK, size=12.5), ticksuffix="  ", row=1, col=1)
    for k, a in enumerate(fig.layout.annotations[:2], start=1):
        a.update(x=fig.layout[f"xaxis{k if k > 1 else ''}"].domain[0], xanchor="left", font=dict(color=INK, size=12.5))
    return fig


SHAP_AXIS = "SHAP value (change in P(more severe))"


def fig_shap_groups(g: pd.DataFrame, height: int = 400) -> go.Figure:
    """Average SHAP value per group of a feature (rows group, mean, count, in display order), bars from zero, red when
    the group pushes P(more severe) up and blue when down; the group size follows its name."""
    groups, means, counts = list(g["group"]), [float(v) for v in g["mean"]], [int(n) for n in g["count"]]
    fig = go.Figure(go.Bar(
        x=means, y=groups, orientation="h", width=0.6, marker=dict(color=sign_colours(means), line=dict(width=0), cornerradius=3),
        text=[_signed(m) for m in means], textposition="outside", cliponaxis=False, textfont=dict(color=INK, size=12),
        customdata=np.c_[[f"{m:+.6f}" for m in means], counts],
        hovertemplate="<b>%{y}</b><br>Average SHAP: %{customdata[0]}<br>%{customdata[1]:,} cohort accidents<extra></extra>"))
    _style(fig, "", "", height)
    lo, hi = min(0.0, *means), max(0.0, *means)
    pad = 0.45 * ((hi - lo) or 0.01)  # room for the value beside each bar end, also on a phone
    fig.update_xaxes(range=[lo - (pad if lo < 0 else 0.02 * pad), hi + (pad if hi > 0 else 0.02 * pad)], showgrid=True,
                     gridcolor=GRID, nticks=5, tickformat="+.2f", title="Average SHAP value<br>(change in P(more severe))")
    fig.update_yaxes(type="category", categoryorder="array", categoryarray=groups, autorange="reversed", tickvals=groups,
                     ticktext=[f"{x}  <span style='color:{MUTED}'>{n:,}</span>" for x, n in zip(groups, counts)],
                     tickfont=dict(color=INK, size=12.5), ticksuffix="  ")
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
                       yanchor="top", xshift=2, yshift=-8, font=dict(color=INK, size=12),
                       bgcolor="rgba(17,31,53,0.92)")
    fig.add_hline(y=0, line=dict(color=AXIS, width=1))
    fig.update_xaxes(title=x_title)
    fig.update_yaxes(title=SHAP_AXIS, showgrid=True, gridcolor=GRID, nticks=6, tickformat="+.2f")
    fig.update_layout(margin=dict(l=4, r=16, t=8, b=8))
    return fig


def fig_waterfall(steps: pd.DataFrame, base: float, p: float, threshold: float, height: int = 400) -> go.Figure:
    """One accident's SHAP waterfall: from the base value, each bar adds one feature's SHAP value (largest first; the
    last bar sums the rest), ending at the model's P(more severe), drawn as a dark diamond. Red bars push up, blue
    down; dotted connectors carry the running total. Trace 0 holds the bars in row order, so a click reads the
    feature from the point index."""
    n = len(steps)
    c, start, end = steps["contribution"].astype(float), steps["start"].astype(float), steps["end"].astype(float)
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=c, base=start, y=list(range(n)), orientation="h", width=0.62, name="SHAP value",
        marker=dict(color=sign_colours(c), line=dict(width=0), cornerradius=2),
        text=[_signed(v) for v in c], textposition="outside", cliponaxis=False, textfont=dict(color=INK, size=12),
        selected=dict(marker=dict(opacity=1)), unselected=dict(marker=dict(opacity=1)),
        customdata=np.c_[steps["label"], [f"{v:+.6f}" for v in c], [f"{v:.4f}" for v in start], [f"{v:.4f}" for v in end]],
        hovertemplate="<b>%{customdata[0]}</b><br>SHAP %{customdata[1]}: %{customdata[2]} → %{customdata[3]}<extra></extra>"))
    xs, ys = [], []
    for i in range(n):
        nxt = float(start.iloc[i + 1]) if i + 1 < n else p
        xs += [float(end.iloc[i]), nxt, None]
        ys += [i + 0.31, i + 1 - (0.31 if i + 1 < n else 0.2), None]
    fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color=MUTED, width=1, dash="dot"), hoverinfo="skip",
                             name="Running total"))
    fig.add_trace(go.Scatter(
        x=[p], y=[n], mode="markers+text", marker=dict(symbol="diamond", size=13, color=INK), name="Prediction",
        text=[f"<b>{p:.3f}</b>"], textposition="middle right", textfont=dict(color=INK, size=12.5), cliponaxis=False,
        hovertemplate=f"P(more severe) = {p:.6f}<extra></extra>"))
    _style(fig, "", "", height)
    lo = min(float(start.min()), float(end.min()), base, p, threshold)
    hi = max(float(start.max()), float(end.max()), base, p, threshold)
    pad = 0.22 * ((hi - lo) or 0.05)
    same = abs(base - threshold) < 5e-4
    lines = [(threshold, f"Start = threshold {threshold:.2f}" if same else f"Threshold {threshold:.2f}", "dash")]
    if not same:
        lines.append((base, f"Start {base:.2f}", "dot"))
    for x, text, dash in lines:
        fig.add_shape(type="line", x0=x, x1=x, y0=-0.55, y1=n + 0.5, line=dict(color=REF, width=1, dash=dash))
        fig.add_annotation(x=x, y=-0.55, text=text, showarrow=False, yanchor="bottom", font=dict(color=INK2, size=11.5))
    fig.update_xaxes(range=[lo - pad, hi + pad], showgrid=True, gridcolor=GRID, nticks=6, tickformat=".2f",
                     title="P(more severe)", fixedrange=False, minallowed=lo - pad, maxallowed=hi + pad)
    fig.update_yaxes(tickvals=list(range(n + 1)), ticktext=[*steps["label"], "<b>Prediction</b>"],
                     range=[n + 0.6, -1.1], tickfont=dict(color=INK, size=12.5), ticksuffix="  ")
    fig.update_layout(margin=dict(l=4, r=48, t=8, b=8))
    return fig
