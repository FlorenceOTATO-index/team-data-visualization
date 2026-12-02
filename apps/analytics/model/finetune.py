"""Random Forest fine-tuning, before vs after: the output folder of ``scripts/ml_random_forest.py`` at ``d2b676d``.

Location: ``data/rf_tuning/d2b676d/`` (override with ``DATA230_RF_TUNING_DIR``). Until the folder holds every required
file the page shows "Pending" and no number.

Both variants come from one run: the same 12 selected features, the same training rows (``Split_Time`` "train") and the
same chronological test rows (``Split_Time`` "test"). "Before" is cuML's default forest (``untuned_model_metrics.json``,
``UNTUNED_PARAMS`` in the script). "After" is the setting with the best mean macro-F1 over expanding chronological
folds of the training rows, refit on all of them (``best_model_metrics.json``). The test rows are scored once, after
the choice. Neither variant is the baseline Random Forest of the six-model comparison (scikit-learn, every onset
feature).

Every number shown is copied from the files. The loader recomputes the scores from both confusion matrices and checks
the other files against them; the contract is written out in ``README.md``.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .data import CLASS_KEYS, TOL, BaselineRun, confusion_scores, trapezoid_auc

SOURCE_COMMIT = "d2b676d"
DEFAULT_DIR = Path("data") / "rf_tuning" / SOURCE_COMMIT
REQUIRED = {
    "after": "best_model_metrics.json",
    "before": "untuned_model_metrics.json",
    "params": "best_model_params.json",
    "after_cm": "confusion_matrix.csv",
    "before_cm": "untuned_confusion_matrix.csv",
    "search": "hyperparameter_search_results.csv",
    "folds": "hyperparameter_fold_results.csv",
}
OPTIONAL = {
    "report": "classification_report.csv",
    "roc": "roc_curve_points.csv",
    "failed": "failed_configurations.json",
}
METRIC_KEYS = ("accuracy", "balanced_accuracy", "macro_f1", "more_severe_recall", "roc_auc", "rmse")
RUN_KEYS = ("train_rows", "chronological_test_rows", "selected_features", "cv_folds")
PARAM_NAMES = ("n_estimators", "max_depth", "min_samples_leaf", "max_features")
UNTUNED_PARAMS = {"n_estimators": 100, "max_depth": 16, "min_samples_leaf": 1, "max_features": "sqrt"}
# Shown, in this order. RMSE of the 0/1 label is sqrt(1 - accuracy), so it adds nothing to the chart; it is only checked.
SHOWN = (("macro_f1", "Macro-F1"), ("balanced_accuracy", "Balanced accuracy"), ("roc_auc", "ROC-AUC"),
         ("more_severe_recall", "Severe recall"), ("precision", "Alert precision"), ("accuracy", "Accuracy"))
VARIANTS = ("before", "after")
VARIANT_NAMES = {"before": "cuML RF · defaults", "after": "cuML RF · tuned"}
COUNT_SETTINGS = ("n_estimators", "max_depth", "min_samples_leaf")
SETTING_WORDS = {"n_estimators": "{} trees", "max_depth": "depth {}", "min_samples_leaf": "leaf {}",
                 "max_features": "max_features {}"}
# The bundle records incomplete settings, but cannot establish a memory-limit cause.
FAILED_REASON = "incomplete folds; termination cause not established by this bundle"
ROC_TOL = 1e-6  # area under the full stored ROC curve vs roc_auc (same points, written as text)


class _Invalid(ValueError):
    pass


@dataclass
class TuningRun:
    root: Path
    status: str = "missing"  # missing | incomplete | invalid | ready
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    checks: list[str] = field(default_factory=list)
    missing_files: list[str] = field(default_factory=list)
    metrics: dict = field(default_factory=dict)  # variant -> its metrics JSON
    params: dict = field(default_factory=dict)  # variant -> its four settings
    matrices: dict = field(default_factory=dict)  # variant -> 2x2 counts (rows actual, columns predicted)
    search: pd.DataFrame | None = None
    failed: list = field(default_factory=list)

    @property
    def ready(self) -> bool:
        return self.status == "ready"

    @property
    def test_rows(self) -> int:
        return int(self.metrics["after"]["chronological_test_rows"])

    @property
    def configurations(self) -> int:
        """Distinct settings with a full cross-validation (the focused search re-lists the randomized best)."""
        return len(self.search.drop_duplicates(list(PARAM_NAMES)))


def _json(path: Path):
    try:
        return json.loads(path.read_text())
    except json.JSONDecodeError as exc:
        raise _Invalid(f"{path.name} is not valid JSON ({exc}).") from exc


def _csv(path: Path, **kw) -> pd.DataFrame:
    try:
        return pd.read_csv(path, **kw)
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError) as exc:
        raise _Invalid(f"{path.name} cannot be read as CSV ({exc}).") from exc


def same_setting(a, b) -> bool:
    """Settings as json.dumps(default=float) writes them: numbers compare as numbers, words as words."""
    if isinstance(a, str) or isinstance(b, str):
        return str(a) == str(b)
    return abs(float(a) - float(b)) <= 1e-12


def _metrics(path: Path, params_key: str) -> dict:
    m = _json(path)
    if not isinstance(m, dict):
        raise _Invalid(f"{path.name} must be a JSON object.")
    missing = [k for k in (*METRIC_KEYS, *RUN_KEYS, params_key) if k not in m]
    if missing:
        raise _Invalid(f"{path.name} lacks {', '.join(missing)}.")
    for k in METRIC_KEYS:
        v = m[k]
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not 0 <= float(v) <= 1:
            raise _Invalid(f"{path.name}: {k} must be a number from 0 to 1.")
    if not isinstance(m[params_key], dict) or set(m[params_key]) != set(PARAM_NAMES):
        raise _Invalid(f"{path.name}: {params_key} must hold exactly {', '.join(PARAM_NAMES)}.")
    return m


def _matrix(path: Path) -> pd.DataFrame:
    raw = _csv(path, index_col=0)
    rows, cols = [f"true_{k}" for k in CLASS_KEYS], [f"pred_{k}" for k in CLASS_KEYS]
    if list(raw.index) != rows or list(raw.columns) != cols:
        raise _Invalid(f"{path.name} must be the 2x2 matrix {rows} x {cols}.")
    v = raw.to_numpy(float)
    if not np.isfinite(v).all() or (v < 0).any() or (v != np.round(v)).any():
        raise _Invalid(f"{path.name} must hold whole, non-negative counts.")
    out = raw.astype("int64")
    out.index, out.columns = list(CLASS_KEYS), list(CLASS_KEYS)
    return out


def load_tuning(root: Path, baseline: BaselineRun | None = None) -> TuningRun:
    """Read and cross-check the tuning folder. Never raises on bad data: the status and messages say what is wrong."""
    root = Path(root).expanduser()
    t = TuningRun(root=root)
    if not root.is_dir():
        return t
    t.missing_files = [f for f in REQUIRED.values() if not (root / f).is_file()]
    if t.missing_files:
        t.status = "incomplete"
        return t
    try:
        _read(t, root)
        _check(t, baseline)
    except OSError as exc:  # a file vanished while the folder was being copied
        t.missing_files = [Path(exc.filename).name if exc.filename else str(exc)]
        t.status = "incomplete"
        return t
    except (_Invalid, KeyError, TypeError, ValueError) as exc:
        t.errors.append(str(exc) if isinstance(exc, _Invalid) else f"The tuning files cannot be read ({type(exc).__name__}: {exc}).")
    t.status = "invalid" if t.errors else "ready"
    return t


def _read(t: TuningRun, root: Path) -> None:
    t.metrics = {"after": _metrics(root / REQUIRED["after"], "best_params"),
                 "before": _metrics(root / REQUIRED["before"], "params")}
    t.params = {"after": t.metrics["after"]["best_params"], "before": t.metrics["before"]["params"]}
    t.matrices = {"after": _matrix(root / REQUIRED["after_cm"]), "before": _matrix(root / REQUIRED["before_cm"])}
    t.search = _csv(root / REQUIRED["search"])
    need = ["stage", *PARAM_NAMES, "folds", *(f"mean_{k}" for k in METRIC_KEYS)]
    missing = [c for c in need if c not in t.search.columns]
    if missing or t.search.empty:
        raise _Invalid(f"{REQUIRED['search']} needs at least one row and the columns {', '.join(missing or need)}.")
    if (root / OPTIONAL["failed"]).is_file():
        t.failed = _json(root / OPTIONAL["failed"])
        if not isinstance(t.failed, list) or not all(isinstance(r, dict) and set(PARAM_NAMES) <= set(r)
                                                         for r in t.failed):
            raise _Invalid(f"{OPTIONAL['failed']} must be a JSON list of settings ({', '.join(PARAM_NAMES)}).")


def _ok(t: TuningRun, ok: bool, passed: str, failed: str) -> None:
    (t.checks if ok else t.errors).append(passed if ok else failed)


def _check(t: TuningRun, b: BaselineRun | None) -> None:
    after, before = t.metrics["after"], t.metrics["before"]
    _ok(t, all(after[k] == before[k] for k in RUN_KEYS),
        f"Before and after share the training rows ({after['train_rows']:,}), the chronological test rows "
        f"({after['chronological_test_rows']:,}), the {len(after['selected_features'])} features and the "
        f"{after['cv_folds']} folds.",
        "Before and after differ in training rows, test rows, features or folds, so they cannot be compared.")
    _ok(t, all(same_setting(before["params"][k], v) for k, v in UNTUNED_PARAMS.items()),
        "Before = cuML defaults (" + ", ".join(f"{k} {v}" for k, v in UNTUNED_PARAMS.items()) + ").",
        f"{REQUIRED['before']} does not hold the cuML default settings {UNTUNED_PARAMS}.")
    best = _json(t.root / REQUIRED["params"])
    _ok(t, isinstance(best, dict) and set(best) == set(PARAM_NAMES)
        and all(same_setting(best[k], after["best_params"][k]) for k in PARAM_NAMES),
        f"{REQUIRED['params']} equals best_params in {REQUIRED['after']}.",
        f"{REQUIRED['params']} differs from best_params in {REQUIRED['after']}.")

    s = t.search
    chosen = np.ones(len(s), bool)
    for k in PARAM_NAMES:
        chosen &= np.array([same_setting(v, after["best_params"][k]) for v in s[k]])
    top = float(s["mean_macro_f1"].max())
    _ok(t, bool(chosen.any()) and abs(float(s.loc[chosen, "mean_macro_f1"].max()) - top) <= TOL
        and bool((s["folds"] == after["cv_folds"]).all()),
        f"The tuned settings have the best mean macro-F1 ({top:.4f}) of the {t.configurations} searched settings, each "
        f"over {after['cv_folds']} chronological folds of the training rows.",
        f"The tuned settings are not the best mean macro-F1 in {REQUIRED['search']}, or a row lacks its "
        f"{after['cv_folds']} folds.")

    folds = _csv(t.root / REQUIRED["folds"])
    need = ["stage", "fold", *PARAM_NAMES, *METRIC_KEYS, "fit_seconds"]
    if not set(need).issubset(folds.columns):
        raise _Invalid("The fold results are missing required columns.")
    keys = ["stage", *PARAM_NAMES]
    if folds.duplicated(keys + ["fold"]).any():
        raise _Invalid("The fold results contain duplicate settings/folds.")
    valid = True
    for _, setting in s.iterrows():
        subset = folds[folds.stage == setting.stage]
        for key in PARAM_NAMES:
            subset = subset[subset[key].map(lambda x: same_setting(x, setting[key]))]
        valid &= set(subset.fold) == set(range(1, after["cv_folds"] + 1))
        valid &= all(abs(float(subset[key].mean()) - float(setting[f"mean_{key}"])) <= TOL
                     for key in (*METRIC_KEYS, "fit_seconds"))
    _ok(t, bool(valid), "Every scored configuration has five distinct folds; their raw metrics reproduce every search mean.",
        "Search means do not agree with the saved individual fold results.")

    ok = True
    for v in VARIANTS:
        d, m = confusion_scores(t.matrices[v]), t.metrics[v]
        ok &= d["n"] == m["chronological_test_rows"]
        ok &= all(abs(d[k] - float(m[k])) <= TOL for k in ("accuracy", "balanced_accuracy", "macro_f1"))
        ok &= abs(d["recall"][1] - float(m["more_severe_recall"])) <= TOL
        ok &= abs(float(np.sqrt(1 - d["accuracy"])) - float(m["rmse"])) <= TOL
    _ok(t, bool(ok), "Both confusion matrices sum to the test rows and reproduce accuracy, balanced accuracy, macro-F1, "
                     "more-severe recall and RMSE of their metrics file.",
        "A confusion matrix does not sum to the test rows or does not reproduce its metrics file.")

    sizes = {v: t.matrices[v].sum(axis=1) for v in VARIANTS}
    _ok(t, bool((sizes["before"] == sizes["after"]).all()),
        "Both confusion matrices hold the same actual classes: " + " and ".join(
            f"{int(n):,} {SHORT_LABELS[k].lower()}" for k, n in sizes["after"].items()) + " accidents.",
        "The two confusion matrices hold different actual classes, so they are not the same test rows.")

    if (t.root / OPTIONAL["report"]).is_file():
        rep, d = _csv(t.root / OPTIONAL["report"], index_col=0), confusion_scores(t.matrices["after"])
        cols = ("precision", "recall", "f1-score", "support")
        good = all(k in rep.index for k in CLASS_KEYS) and all(c in rep.columns for c in cols) and all(
            abs(float(rep.loc[k, c]) - want) <= TOL for i, k in enumerate(CLASS_KEYS)
            for c, want in zip(cols, (d["precision"][i], d["recall"][i], d["f1"][i], d["support"][i])))
        _ok(t, good, f"{OPTIONAL['report']} agrees with the tuned confusion matrix.",
            f"{OPTIONAL['report']} disagrees with {REQUIRED['after_cm']}.")
    if (t.root / OPTIONAL["roc"]).is_file():
        roc = _csv(t.root / OPTIONAL["roc"], usecols=["fpr", "tpr"])
        area = trapezoid_auc(roc["fpr"], roc["tpr"])
        _ok(t, abs(area - float(after["roc_auc"])) <= ROC_TOL,
            f"The area under the tuned model's {len(roc):,} ROC points agrees with its ROC-AUC within 1e-6 (display curve compressed).",
            f"The area under {OPTIONAL['roc']} ({area:.6f}) differs from the tuned ROC-AUC ({float(after['roc_auc']):.6f}).")

    if b is not None and b.ready:
        c = b.counts
        if (after["train_rows"], after["chronological_test_rows"]) == (c["development_sample"], c["chronological_test_sample"]):
            t.checks.append(f"Same row counts as the baseline run: {after['train_rows']:,} training rows (its development "
                            f"split) and {after['chronological_test_rows']:,} chronological test rows.")
        else:
            t.warnings.append(f"The tuning run has {after['train_rows']:,} training and {after['chronological_test_rows']:,} "
                              f"test rows; the baseline run has {c['development_sample']:,} development and "
                              f"{c['chronological_test_sample']:,} chronological test rows.")


def alert_metrics(t: TuningRun, variant: str) -> dict:
    """Alert reliability and review workload from the verified confusion counts."""
    matrix = t.matrices[variant]
    tp = int(matrix.loc[CLASS_KEYS[1], CLASS_KEYS[1]])
    fp = int(matrix.loc[CLASS_KEYS[0], CLASS_KEYS[1]])
    rows, alerts = int(matrix.to_numpy().sum()), tp+fp
    return {"precision": tp/alerts if alerts else np.nan,
            "alarms_per_10000": fp/rows*10000 if rows else np.nan}


def tuning_bars(t: TuningRun) -> pd.DataFrame:
    """Saved metrics plus precision computed from the verified confusion matrices."""
    values = {v: {**t.metrics[v], **alert_metrics(t, v)} for v in VARIANTS}
    return pd.DataFrame([{"metric": label, "column": k, "variant": v, "value": float(values[v][k])}
                         for k, label in SHOWN for v in VARIANTS])


SHORT_LABELS = {"less_severe_1_2": "Less severe", "more_severe_3_4": "More severe"}


def labelled_matrix(t: TuningRun, variant: str) -> pd.DataFrame:
    """A variant's counts with short class names for the small matrices (the tile names the severity groups)."""
    cm = t.matrices[variant].copy()
    cm.index = [SHORT_LABELS[k] for k in CLASS_KEYS]
    cm.columns = [SHORT_LABELS[k] for k in CLASS_KEYS]
    return cm


def show_setting(name: str, v) -> str:
    """A setting as people read it. Counts are whole numbers (also when written as 24.0). A max_features number written
    with a decimal point is a share of the features, so 1.0 stays 1.0 (every feature), never 1 (one feature)."""
    if isinstance(v, str):
        return v
    x = float(v)
    if name in COUNT_SETTINGS and x.is_integer():
        return str(int(x))
    if name == "max_features" and isinstance(v, float) and x.is_integer():
        return f"{x:.1f}"
    return f"{x:g}"


def changed_params(t: TuningRun) -> list[tuple[str, str, str]]:
    """(setting, before, after) for every setting the tuning changed, in the script's order. A max_features share of
    1.0 says what it means: every feature is a split candidate."""
    out = []
    for k in PARAM_NAMES:
        b, a = t.params["before"][k], t.params["after"][k]
        if not same_setting(b, a):
            shown = show_setting(k, a)
            out.append((k, show_setting(k, b), shown + (" (all features)" if shown == "1.0" else "")))
    return out


def skipped_settings(t: TuningRun) -> tuple[list[str], str]:
    """The settings the search skipped (failed_configurations.json), each as "50 trees, depth 24, leaf 1", and the
    values they all share, written once ("max_features 1.0"; empty for a single setting)."""
    rows = t.failed
    shared = [k for k in PARAM_NAMES if len(rows) > 1 and len({show_setting(k, r[k]) for r in rows}) == 1]
    word = lambda k, v: SETTING_WORDS[k].format(show_setting(k, v))  # noqa: E731
    each = [", ".join(word(k, r[k]) for k in PARAM_NAMES if k not in shared) for r in rows]
    return each, ", ".join(word(k, rows[0][k]) for k in shared)


def always_one_class(t: TuningRun) -> tuple[str, float, float]:
    """(name of the larger actual class, accuracy of predicting it for every test accident, more-severe share). The
    two matrices hold the same actual classes (a check), so this is the same for both variants."""
    sizes = t.matrices["after"].sum(axis=1)
    k = sizes.idxmax()
    return SHORT_LABELS[k], float(sizes[k] / sizes.sum()), float(sizes[CLASS_KEYS[1]] / sizes.sum())
