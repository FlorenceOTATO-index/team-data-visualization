"""Selected model metrics, verified confusion counts and stored ROC points."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import CLASS_LABELS, FROM_FIT, METRICS, REFIT, VALIDATION, BaselineRun, trapezoid_auc

TREE, LINEAR = "Tree ensemble", "Linear model"
FAMILY = {"Random Forest": TREE, "XGBoost": TREE, "HistGradientBoosting": TREE,
          "Logistic Regression": LINEAR, "Support Vector Machine": LINEAR, "SGDClassifier": LINEAR}
SPLIT_NAMES = {VALIDATION: "Validation", FROM_FIT: "Future-period test"}


def refit_label(run: BaselineRun) -> str:
    return f"{run.pipeline_pick} (refit)"


def entries(run: BaselineRun, split: str) -> list[str]:
    return run.models + ([refit_label(run)] if split == FROM_FIT else [])


def source(run: BaselineRun, split: str, entry: str) -> tuple[str, str]:
    return (run.pipeline_pick, REFIT) if is_refit(run, entry) else (entry, split)


def is_refit(run: BaselineRun, entry: str) -> bool:
    return entry == refit_label(run)


def style(run: BaselineRun, entry: str) -> dict:
    return {"family": FAMILY[source(run, FROM_FIT, entry)[0]], "refit": is_refit(run, entry)}


def _value(run: BaselineRun, split: str, entry: str, column: str) -> float:
    model, key = source(run, split, entry)
    frame = {VALIDATION: run.validation, FROM_FIT: run.chronological, REFIT: run.selected}[key]
    return float(frame.loc[frame.model == model, column].iloc[0])


def confusion_matrix(run: BaselineRun, split: str | None = None, entry: str | None = None) -> pd.DataFrame | None:
    key = (run.pipeline_pick, REFIT) if entry is None else source(run, split, entry)
    cm = run.matrices.get(key, run.confusion if key == (run.pipeline_pick, REFIT) else None)
    if cm is None:
        return None
    cm = cm.copy()
    cm.index = list(CLASS_LABELS.values())
    cm.columns = list(CLASS_LABELS.values())
    return cm


def confusion_shares(cm: pd.DataFrame) -> pd.DataFrame:
    return cm.astype(float).div(cm.sum(axis=1), axis=0)


def comparison(run: BaselineRun, split: str, models: list[str]) -> pd.DataFrame:
    """Only checked models. Error rates use the entire evaluation cohort, not the class size."""
    rows = []
    for entry in models:
        row = {"model": entry, **{k: _value(run, split, entry, k) for k in METRICS},
               "fit_seconds": _value(run, split, entry, "seconds"), **style(run, entry)}
        cm = confusion_matrix(run, split, entry)
        if cm is not None:
            tn, fp, fn, tp = (int(v) for v in cm.to_numpy().ravel())
            total = tn + fp + fn + tp
            row.update(tn=tn, fp=fp, fn=fn, tp=tp, n=total,
                       recall=tp/(tp+fn) if tp+fn else np.nan,
                       precision=tp/(tp+fp) if tp+fp else np.nan,
                       missed_per_10000=fn/total*10000, alarms_per_10000=fp/total*10000)
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["macro_f1", "model"], ascending=[False, True]).reset_index(drop=True)


def roc_curves(run: BaselineRun, split: str, models: list[str]) -> pd.DataFrame:
    parts = []
    for entry in models:
        model, key = source(run, split, entry)
        group = run.roc[(run.roc.split == key) & (run.roc.model == model)].copy()
        group["model"] = entry
        parts.append(group)
    return pd.concat(parts).sort_values(["model", "point"]).reset_index(drop=True)


def roc_auc_table(run: BaselineRun, split: str, models: list[str]) -> pd.DataFrame:
    points = roc_curves(run, split, models)
    rows = []
    for entry in models:
        group = points[points.model == entry]
        rows.append({"model": entry, "roc_auc": _value(run, split, entry, "roc_auc_more_severe_3_4"),
                     "plotted_auc": trapezoid_auc(group.fpr, group.tpr), **style(run, entry)})
    return pd.DataFrame(rows).sort_values(["roc_auc", "model"], ascending=[False, True]).reset_index(drop=True)
