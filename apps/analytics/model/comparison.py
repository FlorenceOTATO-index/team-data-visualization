"""Model comparisons that change their plotted data when models are checked or unchecked."""
import numpy as np
import plotly.graph_objects as go

from . import figures as fg

COLORS = {"Random Forest": "#63d8cb", "XGBoost": "#85b9f4", "HistGradientBoosting": "#f3bf6a",
          "Logistic Regression": "#c6a7f3", "Support Vector Machine": "#fb929e", "SGDClassifier": "#a6d4a1",
          "Random Forest (refit)": "#f0df90"}
METRICS = (("macro_f1", "Macro-F1", "#63d8cb"),
           ("balanced_accuracy", "Balanced accuracy", "#85b9f4"),
           ("roc_auc_more_severe_3_4", "ROC-AUC", "#f3bf6a"))
ERRORS = (("missed_per_10000", "Missed severe", "fn", "#fb929e"),
          ("alarms_per_10000", "False alarms", "fp", "#f3bf6a"))


def _groups(fig, models, height):
    fg._style(fig, "", "", height)
    fig.update_layout(barmode="group", bargap=.2, bargroupgap=.08,
                      margin=dict(l=8, r=58, t=64, b=48), showlegend=True,
                      legend=dict(orientation="h", x=0, xref="container", xanchor="left", y=1, yref="container", yanchor="top", font_size=15,
                                  bgcolor="rgba(0,0,0,0)", itemclick=False, itemdoubleclick=False))
    fig.update_yaxes(type="category", categoryorder="array", categoryarray=list(models), autorange="reversed",
                     tickfont=dict(size=16, color=fg.INK))
    fig.update_xaxes(showgrid=True, gridcolor=fg.GRID, rangemode="tozero")
    return fig


def performance(data):
    fig = go.Figure()
    for column, label, color in METRICS:
        fig.add_trace(go.Bar(x=data[column], y=data.model, orientation="h", name=label,
            marker=dict(color=color, cornerradius=2, pattern=dict(shape=["/" if r else "" for r in data.refit],
                        fgcolor=fg.SURFACE, solidity=.18)),
            text=[f"{v:.3f}" for v in data[column]], textposition="outside", textfont=dict(size=16, color=fg.INK),
            cliponaxis=False, hovertemplate="<b>%{y}</b><br>"+label+": %{x:.6f}<extra></extra>"))
    _groups(fig, data.model, max(350, 145 + 72*len(data)))
    fig.update_xaxes(title="Score · higher is better", range=[0, 1.14], tickvals=[0, .25, .5, .75, 1])
    return fig


def errors(data):
    fig = go.Figure()
    for column, label, count, color in ERRORS:
        fig.add_trace(go.Bar(x=data[column], y=data.model, orientation="h", name=label,
            marker=dict(color=color, cornerradius=2), text=[f"{v:,.0f}" for v in data[column]],
            textposition="outside", textfont=dict(size=16, color=fg.INK), cliponaxis=False,
            customdata=data[[count, "n"]].to_numpy(),
            hovertemplate="<b>%{y}</b><br>"+label+": %{customdata[0]:,.0f} of %{customdata[1]:,.0f} evaluated accidents"
                          "<br>%{x:,.1f} per 10,000<extra></extra>"))
    _groups(fig, data.model, max(350, 145 + 72*len(data)))
    high = float(data[[c for c, *_ in ERRORS]].max().max())
    fig.update_xaxes(title="Errors per 10,000 evaluated accidents<br>lower is better", range=[0, max(1, high*1.25)],
                     tickformat=",.0f")
    return fig


def _curve_style(row):
    return fg.mark_style(row.family, bool(row.refit))


def _legend_below(fig, count):
    fig.update_layout(showlegend=True, margin=dict(l=8, r=22, t=18, b=100 + 25*count),
                      legend=dict(orientation="h", x=0, y=-.23, xanchor="left", yanchor="top",
                                  entrywidth=1, entrywidthmode="fraction", font=dict(size=15, color=fg.INK),
                                  bgcolor="rgba(0,0,0,0)", itemclick=False, itemdoubleclick=False))


def roc(points, aucs):
    fig = go.Figure(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", showlegend=False,
                              line=dict(color=fg.REF, width=1.4, dash="dot"), hoverinfo="skip"))
    for row in aucs.itertuples():
        group = points[points.model == row.model]
        fig.add_trace(go.Scatter(x=group.fpr, y=group.tpr, mode="lines",
            name=row.model,
            line=dict(color=COLORS[row.model], width=2.5, dash=_curve_style(row)["dash"]),
            hovertemplate=f"<b>{row.model}</b> · AUC {row.roc_auc:.4f}<br>False-positive rate %{{x:.3f}}"
                          "<br>True-positive rate %{y:.3f}<extra></extra>"))
    fg._style(fig, "", "", 580)
    _legend_below(fig, len(aucs))
    grid = dict(showgrid=True, gridcolor=fg.GRID, tickvals=[0, .25, .5, .75, 1], range=[0, 1])
    fig.update_xaxes(title="False-positive rate", **grid)
    fig.update_yaxes(title="True-positive rate<br>more severe", **grid)
    return fig


def cost(data):
    fig = go.Figure()
    for row in data.itertuples():
        marker = _curve_style(row)
        fig.add_trace(go.Scatter(x=[row.fit_seconds], y=[row.macro_f1], mode="markers", name=row.model,
            marker=dict(size=14, color=COLORS[row.model], symbol=marker["symbol"], line=dict(width=1, color=fg.INK)),
            hovertemplate=f"<b>{row.model}</b><br>Fit {row.fit_seconds:,.2f} s<br>Macro-F1 {row.macro_f1:.6f}<extra></extra>"))
    fg._style(fig, "", "", 580)
    _legend_below(fig, len(data))
    low, high = data.fit_seconds.min(), data.fit_seconds.max()
    ticks = [m*10.0**e for e in range(int(np.floor(np.log10(low))), int(np.ceil(np.log10(high)))+1)
             for m in (1, 2, 5) if low*.65 <= m*10.0**e <= high*1.4]
    if len(ticks) > 8:
        ticks = [v for i, v in enumerate(ticks) if i % 2 == 0]
    fig.update_xaxes(type="log", range=[np.log10(low)-.18, np.log10(high)+.18], tickvals=ticks,
                     ticktext=[f"{v:,.0f}" if v >= 1 else f"{v:g}" for v in ticks], title="Model fitting time (seconds)<br>log scale",
                     showgrid=True, gridcolor=fg.GRID)
    spread = max(.04, float(data.macro_f1.max()-data.macro_f1.min()))
    fig.update_yaxes(title="Macro-F1 · higher is better", range=[max(0, data.macro_f1.min()-spread*.25),
                     min(1, data.macro_f1.max()+spread*.25)], showgrid=True, gridcolor=fg.GRID)
    return fig
