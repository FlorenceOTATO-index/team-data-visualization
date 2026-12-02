"""Model comparisons that change their plotted data when models are checked or unchecked."""
import plotly.graph_objects as go
from math import isfinite

from . import figures as fg

COLORS = {"Random Forest": fg.ACCENT, "XGBoost": fg.SECONDARY, "HistGradientBoosting": "#6c8fbf",
          "Logistic Regression": "#a583b6", "Support Vector Machine": "#8a7f2e", "SGDClassifier": "#3d8559",
          "Random Forest (refit)": "#214252"}
METRICS = (("macro_f1", "Macro-F1", fg.SCORE_COLORS[0]),
           ("balanced_accuracy", "Balanced accuracy", fg.SCORE_COLORS[1]),
           ("roc_auc_more_severe_3_4", "ROC-AUC", fg.SCORE_COLORS[2]))
ERRORS = (("recall", "Severe recall"), ("precision", "Alert precision"),
          ("alarms_per_10000", "False alarms / 10k"))



def _model_labels(models):
    return [name.replace("Support Vector Machine", "Linear SVM")
            .replace("HistGradientBoosting", "HistGradient<br>Boosting")
            .replace("Logistic Regression", "Logistic<br>Regression")
            .replace("Random Forest (refit)", "Random Forest<br>(refit)") for name in models]


def _comparison_bars(fig, models, height, legend=True):
    fg._style(fig, "", "", height)
    fig.update_layout(barmode="group", bargap=.25, bargroupgap=.12, showlegend=legend,
        margin=dict(l=108, r=48, t=94 if legend else 20, b=72, autoexpand=False),
        legend=dict(orientation="h", x=0, xref="container", y=1.02, yref="paper", yanchor="bottom",
                    font_size=15, bgcolor="rgba(0,0,0,0)"), uniformtext=dict(minsize=15, mode="show"))
    labels = _model_labels(models)
    fig.update_yaxes(type="category", categoryorder="array", categoryarray=list(models),
        range=[len(models)-.5, -.5], autorange=False, automargin=False,
        tickvals=list(models), ticktext=labels, tickfont=dict(size=14, color=fg.INK))
    fig.update_xaxes(showgrid=True, gridcolor=fg.GRID, tickangle=0, automargin=False,
                     tickfont_size=13, title_font_size=14, title_standoff=12)
    return fig


def performance(data):
    """All three primary metrics remain directly visible as separate grouped bars."""
    fig = go.Figure()
    for column, name, color in METRICS:
        fig.add_trace(go.Bar(x=data[column], y=data.model, name=name, orientation="h",
            marker=dict(color=color, cornerradius=2), text=[f"{v:.3f}" for v in data[column]],
            textposition="outside", textfont=dict(size=16, color=fg.INK), cliponaxis=False,
            hovertemplate="<b>%{y}</b><br>"+name+": %{x:.5f}<extra></extra>"))
    _comparison_bars(fig, data.model, max(360, 130+72*len(data)))
    fig.update_xaxes(range=[0, 1], tickvals=[0, .5, 1], tickformat=".2~f",
                     title="Metric score (0–1)")
    return fig


def detection(data):
    """Recall and precision have explicit, different denominators and independent bars."""
    fig = go.Figure()
    for metric, name, color, denominator in (
        ("recall", "Severe recall", fg.RECALL, data.tp+data.fn),
        ("precision", "Alert precision", fg.PRECISION, data.tp+data.fp)):
        values = data.tp/denominator.where(denominator > 0)
        fig.add_trace(go.Bar(x=values, y=data.model, name=name, orientation="h",
            marker=dict(color=color, cornerradius=2),
            text=[f"{v:.1%}" if isfinite(v) else "—" for v in values],
            textposition="outside", textfont=dict(size=16, color=fg.INK), cliponaxis=False,
            customdata=data.assign(denominator=denominator)[["tp", "denominator", "n"]].to_numpy(),
            hovertemplate="<b>%{y}</b><br>"+name+": %{x:.2%}<br>%{customdata[0]:,.0f} / %{customdata[1]:,.0f} "
                +("actual severe" if metric == "recall" else "model alerts")+
                "<br>%{customdata[2]:,.0f} evaluated reports<extra></extra>"))
    _comparison_bars(fig, data.model, max(360, 130+72*len(data)))
    fig.update_xaxes(range=[0, 1], tickvals=[0, .5, 1], tickformat=".0%",
                     title="Recall / precision (%)")
    return fig


def false_alarms(data):
    """Review workload uses its own count-per-10,000 axis, separate from percentages."""
    fig = go.Figure(go.Bar(x=data.alarms_per_10000, y=data.model, orientation="h",
        marker=dict(color=fg.CAUTION, cornerradius=2), text=[f"{v:,.0f}" for v in data.alarms_per_10000],
        textposition="outside", textfont=dict(size=16, color=fg.INK), cliponaxis=False,
        customdata=data[["fp", "n"]].to_numpy(),
        hovertemplate="<b>%{y}</b><br>%{x:,.1f} false alarms per 10,000 reports"
                      "<br>%{customdata[0]:,.0f} false alarms / %{customdata[1]:,.0f} evaluated reports<extra></extra>"))
    _comparison_bars(fig, data.model, max(330, 120+52*len(data)), legend=False)
    limits, ticks = fg.count_axis(data.alarms_per_10000.max(), coarse=True)
    fig.update_xaxes(range=limits, tickvals=ticks, tickformat="~s",
                     title="False alarms per 10,000<br>evaluated reports")
    return fig


def _curve_style(row):
    return fg.mark_style(row.family, bool(row.refit))


def _legend_below(fig, count):
    # Reserve enough space even when responsive wrapping puts every entry on its own row.
    bottom = 86 + 23*count
    fig.update_layout(height=max(480, 355+bottom), showlegend=True,
                      margin=dict(l=8, r=22, t=18, b=bottom),
                      legend=dict(orientation="h", x=0, xref="container", y=0, yref="container",
                                  xanchor="left", yanchor="bottom", entrywidth=220,
                                  entrywidthmode="pixels", font=dict(size=15, color=fg.INK),
                                  bgcolor="rgba(0,0,0,0)", itemclick=False, itemdoubleclick=False))


def roc(points, aucs, focus=None):
    fig = go.Figure(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", showlegend=False,
                              line=dict(color=fg.REF, width=1.4, dash="dot"), hoverinfo="skip"))
    for row in aucs.itertuples():
        group = points[points.model == row.model]
        active = focus == row.model
        fig.add_trace(go.Scatter(x=group.fpr, y=group.tpr, mode="lines+markers",
            name=row.model, customdata=[row.model]*len(group),
            opacity=1 if focus is None or active else .24,
            line=dict(color=COLORS[row.model], width=4 if active else 2.5, dash=_curve_style(row)["dash"]),
            marker=dict(size=5 if active else 3, color=COLORS[row.model]),
            selected=dict(marker=dict(opacity=1)), unselected=dict(marker=dict(opacity=1)),
            hovertemplate=f"<b>{row.model}</b> · AUC {row.roc_auc:.4f}<br>False-positive rate %{{x:.1%}}"
                          "<br>Severe recall (TPR) %{y:.1%}<extra></extra>"))
    fg._style(fig, "", "", 510)
    _legend_below(fig, len(aucs))
    fig.update_layout(clickmode="event+select", dragmode="zoom", hovermode="closest",
                      legend=dict(itemclick="toggle", itemdoubleclick="toggleothers"))
    grid = dict(showgrid=True, gridcolor=fg.GRID, tickvals=[0, .25, .5, .75, 1], range=[0, 1], tickformat=".0%")
    fig.update_xaxes(title="False-positive rate", **grid)
    fig.update_yaxes(title="Severe recall", **grid)
    fig.update_xaxes(fixedrange=False, minallowed=0, maxallowed=1)
    fig.update_yaxes(fixedrange=False, minallowed=0, maxallowed=1)
    return fig



def cost(data):
    """Observed fit durations in readable units, from zero, without a redundant score axis."""
    divisor, unit = (60, "minutes") if data.fit_seconds.max() >= 180 else (1, "seconds")
    times = data.fit_seconds/divisor
    limits, ticks = fg.count_axis(float(times.max()), integer=False, coarse=True)
    fig = go.Figure(go.Bar(x=times, y=data.model, orientation="h", marker_color=fg.OTHER,
        text=[f"{v:.1f}" for v in times], textposition="outside", textfont_size=16, cliponaxis=False,
        customdata=data[["fit_seconds", "macro_f1"]].to_numpy(),
        hovertemplate="<b>%{y}</b><br>Fit time %{customdata[0]:,.2f} seconds"
                      "<br>Macro-F1 %{customdata[1]:.4f}<extra></extra>"))
    fg._style(fig, "", "", max(350, 100+48*len(data)))
    fig.update_layout(margin=dict(l=8, r=45, t=25, b=55), bargap=.45)
    fig.update_yaxes(type="category", categoryorder="array", categoryarray=list(data.model), autorange="reversed")
    fig.update_yaxes(tickvals=list(data.model), ticktext=_model_labels(data.model), tickfont_size=14)
    fig.update_xaxes(type="linear", range=limits, tickvals=ticks, tickformat=",.1~f",
                     tickangle=0, title=f"Observed fitting time<br>({unit})", title_font_size=14,
                     showgrid=True, gridcolor=fg.GRID)
    return fig
