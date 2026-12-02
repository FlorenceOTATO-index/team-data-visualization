"""Validated, model-specific row cohorts and descriptive subgroup diagnostics."""
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import explain as ex
from .full_test import read_full_test

TARGETS = ["y_true", "y_pred", "p_more_severe"]


@dataclass
class Cohort:
    model: str
    frame: pd.DataFrame
    source: str

    @property
    def features(self):
        return [f for f in self.frame if f not in TARGETS]


def validate_frame(frame):
    if "row_id" not in frame or not set(TARGETS).issubset(frame):
        raise ValueError("row_id, y_true, y_pred and p_more_severe are required")
    if frame.empty or frame.row_id.isna().any() or frame.row_id.duplicated().any():
        raise ValueError("row IDs must be non-null and unique in a nonempty cohort")
    if any(not frame[col].isin([0, 1]).all() for col in TARGETS[:2]):
        raise ValueError("saved labels must be binary (0 = less severe, 1 = more severe)")
    scores = pd.to_numeric(frame.p_more_severe, errors="coerce")
    if not np.isfinite(scores).all() or not scores.between(0, 1).all():
        raise ValueError("model scores must be finite and in [0, 1]")
    if len(set(frame)-set(TARGETS)-{"row_id"}) == 0:
        raise ValueError("at least one observed feature is required")
    return frame.assign(p_more_severe=scores).set_index("row_id")


def load(root: Path, explanation):
    """Prefer full-test predictions; the archived SHAP sample is only a legacy source.

    Once RF is registered, missing or invalid full-test data must never silently
    switch its charts back to the 3,000-row explanation sample.
    """
    cohorts, errors = {}, []
    registry = root / "data/model_cohorts/registry.json"
    if not registry.exists() and explanation.ready:
        frame = explanation.features.join(explanation.values[TARGETS], validate="one_to_one")
        cohorts[ex.SHAP_MODEL] = Cohort(ex.SHAP_MODEL, frame,
            "Random sample of 3,000 future-period test accidents · saved RF refit predictions")
    if not registry.exists():
        return cohorts, errors
    try:
        meta = json.loads(registry.read_text())
        if not isinstance(meta, dict) or meta.get("schema_version") != 1 or not isinstance(meta.get("models"), list):
            raise ValueError("registry schema_version must be 1 with a models list")
        for entry in meta["models"]:
            if not isinstance(entry, dict):
                raise ValueError("each model registry entry must be an object")
            name = entry.get("name", "Unnamed model")
            try:
                if not isinstance(name, str) or not name.strip() or name in cohorts:
                    raise ValueError("model names must be nonempty and unique")
                if entry.get("split") != "future_period_test" or not entry.get("source_commit"):
                    raise ValueError("future_period_test and source_commit metadata are required")
                path = (registry.parent / entry["file"]).resolve()
                path.relative_to(registry.parent.resolve())
                if name == ex.SHAP_MODEL:
                    frame = read_full_test(path, entry, explanation)
                    source = f"Full future-period test · {len(frame):,} accidents · saved RF refit predictions"
                else:
                    frame = validate_frame(pd.read_parquet(path))
                    source = f"Future-period test · source {entry['source_commit']}"
                cohorts[name] = Cohort(name, frame, source)
            except (ValueError, KeyError, OSError, TypeError) as error:
                errors.append(f"{name}: {error}")
        if not any(entry.get("name") == ex.SHAP_MODEL for entry in meta["models"]) and explanation.ready:
            frame = explanation.features.join(explanation.values[TARGETS], validate="one_to_one")
            cohorts = {ex.SHAP_MODEL: Cohort(ex.SHAP_MODEL, frame,
                "Random sample of 3,000 future-period test accidents · saved RF refit predictions"), **cohorts}
    except (ValueError, OSError, TypeError) as error:
        errors.append(f"Model-cohort registry: {error}")
    return cohorts, errors


def groups(frame, feature):
    """Create fixed groups from the model's full cohort, before any interactive filters."""
    values = frame[feature]
    if feature == "Start_DayOfWeek":
        return values.map(dict(enumerate(ex.DAYS))).fillna("Missing")
    if feature == "Start_Hour":
        return pd.cut(values, [-.01, 3, 7, 11, 15, 19, 23],
                      labels=["00–03", "04–07", "08–11", "12–15", "16–19", "20–23"]).astype(object).fillna("Missing")
    if pd.api.types.is_numeric_dtype(values):
        unique = set(values.dropna())
        if unique <= {0, 1}:
            return values.map({0: "No", 1: "Yes"}).fillna("Missing")
        if values.nunique() > 6:
            numeric = pd.to_numeric(values, errors="coerce").replace([np.inf, -np.inf], np.nan)
            bins = pd.qcut(numeric, 5, duplicates="drop")
            ranges = {interval: f"{numeric[bins == interval].min():g} to {numeric[bins == interval].max():g}"
                      for interval in bins.cat.categories}
            return bins.astype(object).map(lambda interval: ranges.get(interval, "Missing"))
    return values.astype(object).where(values.notna(), "Missing").astype(str)


def counts(frame):
    actual, predicted = frame.y_true == 1, frame.y_pred == 1
    return {"n": len(frame), "tp": int((actual & predicted).sum()), "fn": int((actual & ~predicted).sum()),
            "fp": int((~actual & predicted).sum()), "tn": int((~actual & ~predicted).sum())}


def group_order(frame, feature, labels=None):
    """Calendar/numeric order from the full cohort; nominal and flag groups have no natural order."""
    labels = groups(frame, feature) if labels is None else labels
    present = set(labels)
    if feature == "Start_DayOfWeek":
        order = [*ex.DAYS, "Missing"]
    elif feature == "Start_Hour":
        order = ["00–03", "04–07", "08–11", "12–15", "16–19", "20–23", "Missing"]
    elif pd.api.types.is_numeric_dtype(frame[feature]) and not set(frame[feature].dropna()) <= {0, 1}:
        values = pd.to_numeric(frame[feature], errors="coerce").replace([np.inf, -np.inf], np.nan)
        bounds = pd.DataFrame({"group": labels, "value": values}).dropna(subset=["value"])
        order = bounds.groupby("group", sort=False).value.min().sort_values(kind="stable").index.tolist()
        if "Missing" in present:
            order.append("Missing")
    else:
        return None
    return [group for group in order if group in present]


def group_size_options(sizes, limit=12):
    """Minimum report counts that each retain a different, nonempty set of displayed groups."""
    sizes = sizes[sizes > 0].sort_values(ascending=False, kind="stable")
    options, previous = {}, None
    for minimum in sorted({1, *map(int, sizes)}):
        groups = tuple(sizes[sizes >= minimum].head(limit).index)
        if groups and groups != previous:
            options[minimum] = len(groups)
            previous = groups
    return options


def wilson(successes, total):
    """95% Wilson interval; undefined proportions remain NaN, never a fabricated zero."""
    if not total:
        return np.nan, np.nan
    p, z = successes/total, 1.959963984540054
    denominator = 1 + z*z/total
    centre = (p + z*z/(2*total))/denominator
    half = z*np.sqrt(p*(1-p)/total + z*z/(4*total*total))/denominator
    return max(0., centre-half), min(1., centre+half)


def summary(frame):
    c = counts(frame)
    positive, alerts = c["tp"]+c["fn"], c["tp"]+c["fp"]
    recall = c["tp"]/positive if positive else np.nan
    specificity = c["tn"]/(c["tn"]+c["fp"]) if c["tn"]+c["fp"] else np.nan
    f1_denominator = 2*c["tp"]+c["fp"]+c["fn"]
    return {**c, "severe": positive, "alerts": alerts,
            "balanced_accuracy": (recall+specificity)/2,
            "severe_f1": 2*c["tp"]/f1_denominator if f1_denominator else np.nan,
            "recall": c["tp"]/positive if positive else np.nan,
            "precision": c["tp"]/alerts if alerts else np.nan,
            "alarms_per_10000": c["fp"]/c["n"]*10000 if c["n"] else np.nan,
            "mean_score": frame.p_more_severe.mean(), "recorded_share": positive/c["n"] if c["n"] else np.nan,
            "flagged_share": alerts/c["n"] if c["n"] else np.nan,
            "recall_low": wilson(c["tp"], positive)[0], "recall_high": wilson(c["tp"], positive)[1],
            "precision_low": wilson(c["tp"], alerts)[0], "precision_high": wilson(c["tp"], alerts)[1]}


def grouped(frame):
    return pd.DataFrame([{**summary(g), "group": name} for name, g in frame.groupby("_group", sort=False, observed=True)])


def reliability(frame, bins=10):
    """Descriptive score bins and observed severe shares. No calibrator is fitted."""
    if frame.empty:
        return pd.DataFrame(columns=["score", "observed", "n", "severe", "low", "high"])
    if frame.p_more_severe.nunique() == 1:
        keys = pd.Series(0, index=frame.index)
    else:
        keys = pd.qcut(frame.p_more_severe, min(bins, max(2, len(frame)//30)), labels=False, duplicates="drop")
    result = []
    for _, group in frame.groupby(keys, observed=True):
        n, positive = len(group), int(group.y_true.sum())
        low, high = wilson(positive, n)
        result.append({"score": group.p_more_severe.mean(), "observed": positive/n, "n": n,
                       "severe": positive, "low": low, "high": high})
    return pd.DataFrame(result).sort_values("score").reset_index(drop=True)
