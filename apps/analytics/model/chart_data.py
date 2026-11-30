"""The exact rows each chart plots, taken straight from the loaded bundle files.

Every value is copied from one result file (named in the docstring); nothing is averaged, scored or re-ranked here
beyond sorting. Computed values: confusion-matrix shares (count / row total), the more-severe recall and precision read
off a confusion matrix, and ``area_under_plotted_points`` in ``roc_auc_table`` (a check, never shown in place of the
metrics-file AUC). The per-model confusion matrices are rebuilt and verified by the loader (``data.rebuild_confusion``).

An *entry* is one thing the page can show: each of the six models on the chosen split and, on the chronological test,
the selected model refit on the development split (its own file rows: ``selected_model_*``).

The ``*_takeaway`` functions and ``findings`` turn those rows into the one-line statements the page prints above each
chart and in the key-findings row; every number in them is a value from the files (or a ratio of two of them).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import CLASS_KEYS, CLASS_LABELS, FROM_FIT, METRICS, REFIT, VALIDATION, BaselineRun, trapezoid_auc

# Colour marks one thing only: the chosen model (blue) against the others (grey), so every chart reads the same in
# grayscale. Model identity comes from labels; the family from line dash and marker shape (figures.mark_style).
TREE, LINEAR = "Tree ensemble", "Linear model"
FAMILY = {"Random Forest": TREE, "XGBoost": TREE, "HistGradientBoosting": TREE,
          "Logistic Regression": LINEAR, "Support Vector Machine": LINEAR, "SGDClassifier": LINEAR}
SPLIT_NAMES = {VALIDATION: "Validation", FROM_FIT: "Chronological test"}
REFIT_SUFFIX = " (refit)"


def refit_label(run: BaselineRun) -> str:
    return f"{run.pipeline_pick}{REFIT_SUFFIX}"


def entries(run: BaselineRun, split: str) -> list[str]:
    """What a split shows, in display order: the six models, plus the selected model's refit on the chronological test."""
    return run.models + ([refit_label(run)] if split == FROM_FIT else [])


def source(run: BaselineRun, split: str, entry: str) -> tuple[str, str]:
    """(model, split key in the files) behind a displayed entry."""
    return (run.pipeline_pick, REFIT) if entry == refit_label(run) else (entry, split)


def is_refit(run: BaselineRun, entry: str) -> bool:
    return entry == refit_label(run)


def style(run: BaselineRun, entry: str) -> dict:
    """Family and whether the entry is the refit; figures turn these into line dash, marker shape and hatching."""
    model = source(run, FROM_FIT, entry)[0]
    return {"family": FAMILY[model], "refit": is_refit(run, entry)}


def split_title(split: str, run: BaselineRun) -> str:
    """Name of a split with its row count from the run summary (and the start date of the chronological test)."""
    c = run.counts
    if split == VALIDATION:
        return f"Validation split · {c['validation_sample']:,} rows"
    start = run.cleaning.get("holdout_start")
    return f"Chronological test split · {c['chronological_test_sample']:,} rows" + (f" from {start}" if start else "")


def metric_label(metric: str) -> str:
    info = METRICS[metric]
    return f"{info['label']} ({'higher' if info['higher'] else 'lower'} is better)"


def _split_frame(run: BaselineRun, split: str) -> pd.DataFrame:
    return {VALIDATION: run.validation, FROM_FIT: run.chronological, REFIT: run.selected}[split]


def _value(run: BaselineRun, split: str, entry: str, column: str) -> float:
    model, key = source(run, split, entry)
    f = _split_frame(run, key)
    return float(f.loc[f["model"] == model, column].iloc[0])


def _by_model(d: pd.DataFrame) -> pd.DataFrame:
    return d.set_index("model")


def metric_bars(run: BaselineRun, split: str, metric: str) -> pd.DataFrame:
    """One row per entry in display order: ``metric`` from the split's metrics file (the refit: its own file)."""
    order = entries(run, split)
    rows = [{"model": e, "value": _value(run, split, e, metric), **style(run, e)} for e in order]
    return pd.DataFrame(rows)


def ranking(run: BaselineRun, split: str, metric: str) -> pd.DataFrame:
    """``metric_bars`` sorted best first (descending when higher is better, ascending otherwise; ties by name)."""
    d = metric_bars(run, split, metric)
    best_first = d.sort_values(["value", "model"], ascending=[not METRICS[metric]["higher"], True], kind="mergesort")
    return best_first.reset_index(drop=True)


def metric_axis_max(run: BaselineRun, metric: str) -> float:
    """Shared x-axis end for a metric on every split: 1 for bounded metrics, else 15% above the largest value."""
    if METRICS[metric]["bounded"]:
        return 1.0
    hi = max(float(f[metric].max()) for f in (run.validation, run.chronological, run.selected))
    return hi * 1.15


def cost_points(run: BaselineRun, split: str, metric: str) -> pd.DataFrame:
    """Per candidate model: ``seconds`` (wall-clock model.fit on the fit split) and ``metric`` on the split, display
    order. The refit is left out: it was fitted on the development split (fit + validation), so its time is not
    comparable with the others."""
    d = metric_bars(run, split, metric)
    d = d[~d["refit"]].reset_index(drop=True)
    d.insert(1, "seconds", [_value(run, split, e, "seconds") for e in d["model"]])
    return d


def scorecard(run: BaselineRun, split: str, metric: str, models: list[str]) -> pd.DataFrame:
    """``ranking`` limited to ``models`` (best first on ``metric``), with each entry's more-severe recall and precision
    from its confusion matrix (NaN when no verified matrix exists)."""
    d = ranking(run, split, metric)
    d = d[d["model"].isin(models)].reset_index(drop=True)
    rates = []
    for e in d["model"]:
        cm = confusion_matrix(run, split, e)
        rates.append(more_severe_rates(cm) if cm is not None else {"recall": float("nan"), "precision": float("nan")})
    d["recall"] = [r["recall"] for r in rates]
    d["precision"] = [r["precision"] for r in rates]
    return d


def only(d: pd.DataFrame, models: list[str]) -> pd.DataFrame:
    """Rows of ``d`` whose model is one of ``models`` (the model filter), order kept."""
    return d[d["model"].isin(models)].reset_index(drop=True)


def roc_curves(run: BaselineRun, split: str) -> pd.DataFrame:
    """Stored points of roc_curve_points_thinned.csv for one split's entries (positive class: more severe)."""
    parts = []
    for e in entries(run, split):
        model, key = source(run, split, e)
        g = run.roc[(run.roc["split"] == key) & (run.roc["model"] == model)].copy()
        g["model"] = e
        parts.append(g)
    d = pd.concat(parts)
    cols = ["model", "point", "fpr", "tpr"] + (["threshold"] if "threshold" in d.columns else [])
    return d.sort_values(["model", "point"])[cols].reset_index(drop=True)


def roc_auc_table(run: BaselineRun, split: str) -> pd.DataFrame:
    """Per curve, best AUC first: the metrics-file ROC-AUC (shown) next to the area under the plotted points (check)."""
    pts = roc_curves(run, split)
    full = {(c.get("model"), c.get("split")): c.get("points_full") for c in (run.run.get("roc_thinning") or {}).get("curves", [])}
    rows = []
    for e in [e for e in entries(run, split) if e in set(pts["model"])]:
        g = pts[pts["model"] == e]
        auc_file = _value(run, split, e, "roc_auc_more_severe_3_4")
        area = trapezoid_auc(g["fpr"], g["tpr"])
        rows.append({"model": e, "roc_auc_more_severe_3_4": auc_file, "area_under_plotted_points": area,
                     "abs_difference": abs(area - auc_file), "points_plotted": len(g),
                     "points_before_thinning": full.get(source(run, split, e)), **style(run, e)})
    out = pd.DataFrame(rows)
    return out.sort_values(["roc_auc_more_severe_3_4", "model"], ascending=[False, True], kind="mergesort").reset_index(drop=True)


def confusion_matrix(run: BaselineRun, split: str | None = None, entry: str | None = None) -> pd.DataFrame | None:
    """Counts with readable labels (rows = actual class, columns = predicted class) for an entry on a split; None when
    the loader could not verify a rebuilt matrix for it. Without arguments: the stored refit matrix."""
    key = (run.pipeline_pick, REFIT) if entry is None else source(run, split, entry)
    cm = run.matrices.get(key, run.confusion if key == (run.pipeline_pick, REFIT) else None)
    if cm is None:
        return None
    cm = cm.copy()
    cm.index = [CLASS_LABELS[k] for k in CLASS_KEYS]
    cm.columns = [CLASS_LABELS[k] for k in CLASS_KEYS]
    return cm


def confusion_shares(cm: pd.DataFrame) -> pd.DataFrame:
    """Each count divided by its row total (the share of that actual class predicted as each class)."""
    cm = cm.astype(float)
    return cm.div(cm.sum(axis=1), axis=0)


def more_severe_rates(cm: pd.DataFrame) -> dict:
    """Recall and precision of the more-severe class, read off a confusion matrix."""
    m = cm.to_numpy(float)
    tp, fn, fp = m[1, 1], m[1, 0], m[0, 1]
    return {"recall": tp / (tp + fn) if tp + fn else float("nan"), "precision": tp / (tp + fp) if tp + fp else float("nan")}


KPI_METRICS = (("Macro-F1", "macro_f1"), ("Balanced accuracy", "balanced_accuracy"),
               ("ROC-AUC", "roc_auc_more_severe_3_4"), ("Accuracy", "accuracy"))


def kpis(run: BaselineRun, split: str, entry: str) -> list[dict]:
    """Score tiles for an entry: four metrics from its file row, then more-severe recall and precision from its
    confusion matrix (left out when no verified matrix exists)."""
    out = [{"label": label, "column": col, "value": _value(run, split, entry, col), "source": "file"}
           for label, col in KPI_METRICS]
    cm = confusion_matrix(run, split, entry)
    if cm is not None:
        r = more_severe_rates(cm)
        out += [{"label": "Recall · more severe", "column": "recall", "value": r["recall"], "source": "matrix"},
                {"label": "Precision · more severe", "column": "precision", "value": r["precision"], "source": "matrix"}]
    return out


# ----------------------------------------------------------------------------
# Takeaways: one sentence per chart, and the key findings of the run
# ----------------------------------------------------------------------------
def _and(names: list[str]) -> str:
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def inline(label: str) -> str:
    """A metric label inside a sentence: "Macro-F1" -> "macro-F1", "Log loss" -> "log loss"; "ROC-AUC" stays."""
    return label if label[:2].isupper() else label[0].lower() + label[1:]


def class_rates(cm: pd.DataFrame) -> dict:
    """Recall (more severe) and false-positive rate (less severe flagged as more severe) of a count matrix."""
    m = cm.to_numpy(float)
    return {"recall": m[1, 1] / m[1].sum(), "false_positive_rate": m[0, 1] / m[0].sum()}


def confusion_takeaway(entry: str, cm: pd.DataFrame) -> str:
    return f"{entry} catches {class_rates(cm)['recall']:.1%} of more-severe accidents"


def ranking_takeaway(d: pd.DataFrame, metric: str) -> str:
    """``d`` = ``ranking`` or ``scorecard`` (best first). Ties are judged at the 3 decimals the chart prints."""
    label = inline(METRICS[metric]["label"])
    shown = d["value"].round(3)
    top = shown.iloc[0]
    tied = list(d.loc[shown == top, "model"])
    if len(d) == 1:
        return f"{tied[0]}: {label} {top:.3f}"
    return (f"{_and(tied)} tie for first on {label} ({top:.3f})" if len(tied) > 1
            else f"{tied[0]} ranks first on {label} ({top:.3f})")


def _span(v: pd.Series) -> str:
    lo, hi = f"{v.min():.3f}", f"{v.max():.3f}"
    return lo if lo == hi else f"{lo}–{hi}"


def roc_takeaway(aucs: pd.DataFrame) -> str:
    """``aucs`` = ``roc_auc_table``. Compares the families when one family is ahead across the board."""
    cand = aucs[~aucs["refit"]]
    tree = cand.loc[cand["family"] == TREE, "roc_auc_more_severe_3_4"]
    lin = cand.loc[cand["family"] == LINEAR, "roc_auc_more_severe_3_4"]
    if len(tree) and len(lin) and tree.min() > lin.max():
        return f"Tree ensembles lead on ROC-AUC: {_span(tree)} vs {_span(lin)} for linear models"
    best = aucs.iloc[0]
    if len(aucs) == 1:
        return f"{best['model']}: ROC-AUC {best['roc_auc_more_severe_3_4']:.3f}"
    return f"{best['model']} has the highest ROC-AUC ({best['roc_auc_more_severe_3_4']:.3f})"


def cost_takeaway(d: pd.DataFrame, metric: str) -> str:
    """``d`` = ``cost_points``: what the best model's fit time buys over the runner-up."""
    label = inline(METRICS[metric]["label"])
    if len(d) == 1:
        return f"{d['model'].iloc[0]} fits in {float(d['seconds'].iloc[0]):,.0f} s"
    order = d.sort_values(["value", "model"], ascending=[not METRICS[metric]["higher"], True], kind="mergesort")
    best, runner = order.iloc[0], order.iloc[1]
    fastest = d.loc[d["seconds"].idxmin()]
    if fastest["model"] == best["model"]:
        return f"{best['model']} is the best on {label} and the fastest to fit"
    if runner["seconds"] < best["seconds"]:
        return (f"{runner['model']}: 2nd on {label}, fits {best['seconds'] / runner['seconds']:.1f}× faster than "
                f"{best['model']}")
    return f"{best['model']} is best on {label}; {fastest['model']} fits fastest"


def findings(run: BaselineRun) -> list[dict]:
    """The run's key findings, each a lead figure and one line; a finding whose inputs are missing is left out."""
    v = run.validation.set_index("model")
    pick, bench = run.pipeline_pick, run.benchmark_pick
    rule = "" if pick == bench else f"; the team benchmark picks {bench}"
    out = [{"key": "best", "lead": f"{float(v.loc[pick, 'macro_f1']):.3f}",
            "text": f"{pick}: best validation macro-F1{rule}"}]
    sizes = run.class_sizes
    if sizes:
        pv, pt = (sizes[s][1] / sum(sizes[s]) for s in (VALIDATION, FROM_FIT))
        start = run.cleaning.get("holdout_start")
        out.append({"key": "shift", "lead": f"{pv:.1%} → {pt:.1%}",
                    "text": "more-severe share: validation → test" + (f" (from {start})" if start else "")})
    cv, ct = confusion_matrix(run, VALIDATION, pick), confusion_matrix(run)
    if cv is not None and ct is not None:
        a, b = more_severe_rates(cv)["precision"], more_severe_rates(ct)["precision"]
        out.append({"key": "precision", "lead": f"{a:.3f} → {b:.3f}",
                    "text": f"{pick} more-severe precision: validation → test ({1 - b:.0%} false alarms)"})
    c = cost_points(run, VALIDATION, "macro_f1").sort_values(["value", "model"], ascending=[False, True])
    best, runner = c.iloc[0], c.iloc[1]
    if runner["seconds"] < best["seconds"]:
        out.append({"key": "cost", "lead": f"{best['seconds'] / runner['seconds']:.1f}× faster",
                    "text": f"{runner['model']} fits faster than {best['model']}, {best['value'] - runner['value']:.3f} "
                            "lower macro-F1"})
    return out


def benchmark_scores(run: BaselineRun) -> pd.DataFrame:
    """benchmark_rank and benchmark_score per model from benchmark_validation_ranking.csv, rank order."""
    d = run.ranking.sort_values(["benchmark_rank", "model"])
    return pd.DataFrame({"benchmark_rank": d["benchmark_rank"].astype(int).to_numpy(), "model": d["model"].to_numpy(),
                         "value": d["benchmark_score"].astype(float).to_numpy(),
                         "selected": (d["model"] == run.benchmark_pick).to_numpy()})


def benchmark_weights(run: BaselineRun) -> pd.DataFrame:
    """Weights from industrial_model_decision.json, in the file's order."""
    rows = []
    for m, w in (run.decision.get("weights") or {}).items():
        info = METRICS.get(m)
        label = info["label"] if info else ("ROC-AUC" if m == "roc_auc_macro_ovr" else m)
        rows.append({"metric": label, "column": m, "weight": float(w)})
    return pd.DataFrame(rows)


def finite(x) -> bool:
    try:
        return bool(np.isfinite(float(x)))
    except (TypeError, ValueError):
        return False
