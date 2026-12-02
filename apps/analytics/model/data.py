"""Load and cross-check the binary baseline bundle (``data/ml_binary``) for the baseline dashboard.

The bundle holds the outputs of the team pipeline ``scripts/ml_baseline_pipeline.py`` and benchmark
``scripts/ml_model_benchmark.py`` (GitHub ``jue/ml-baseline-models`` @ ``acaf559``), copied from the remote run by
``scripts/import_binary_run.py`` together with ``RUN.json`` (checksums, ROC thinning record) and ``provenance/``.

Target: original Severity 1-2 -> 0 "less severe", Severity 3-4 -> 1 "more severe".

Nothing here produces numbers for display. The few recomputations (confusion-matrix scores, the benchmark weighted
sum, the trapezoid area under the stored ROC points) are consistency checks only: a failed check makes the bundle
``invalid`` and the app shows the error instead of a chart. The loader never writes to the bundle.

Statuses: ``missing`` (directory or a required file absent), ``invalid`` (a file cannot be read or contradicts another
file), ``ready``.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

ML_DIR = "ml_baseline"
FILES = {
    "summary": "all_models_run_summary.json",
    "validation": "all_models_validation_metrics.csv",
    "chronological": "all_models_chronological_metrics.csv",
    "selected": "selected_model_test_metrics.csv",
    "confusion": "selected_model_confusion_matrix.csv",
    "report": "selected_model_classification_report.csv",
    "ranking": "benchmark_validation_ranking.csv",
    "comparison": "industrial_model_comparison.csv",
    "chrono_comparison": "industrial_chronological_test_comparison.csv",
    "decision": "industrial_model_decision.json",
    "roc": "roc_curve_points_thinned.csv",
}
RUN_FILE = "RUN.json"
MODELS_FILE = "provenance/MODELS.json"

# The six baseline models, named exactly as the pipeline writes them.
EXPECTED_MODELS = ("Random Forest", "HistGradientBoosting", "SGDClassifier", "XGBoost", "Logistic Regression",
                   "Support Vector Machine")
ESTIMATORS = {  # scikit-learn / XGBoost estimator behind each name in ml_baseline_pipeline.py @ acaf559
    "Random Forest": "RandomForestClassifier",
    "HistGradientBoosting": "HistGradientBoostingClassifier",
    "SGDClassifier": "SGDClassifier (log loss)",
    "XGBoost": "XGBClassifier",
    "Logistic Regression": "LogisticRegression (saga)",
    "Support Vector Machine": "LinearSVC",
}

VALIDATION, FROM_FIT, REFIT = "validation", "chronological_test_from_fit", "chronological_test_refit"
SPLITS = (VALIDATION, FROM_FIT, REFIT)
CLASS_KEYS = ("less_severe_1_2", "more_severe_3_4")
CLASS_LABELS = {"less_severe_1_2": "Less severe (Severity 1-2)", "more_severe_3_4": "More severe (Severity 3-4)"}
POSITIVE = "more_severe_3_4"

# Metric columns shared by the three metric files, in display order. higher: True if higher is better;
# bounded: the value lies in [0, 1].
METRICS = {
    "macro_f1": {"label": "Macro-F1", "higher": True, "bounded": True},
    "balanced_accuracy": {"label": "Balanced accuracy", "higher": True, "bounded": True},
    "accuracy": {"label": "Accuracy", "higher": True, "bounded": True},
    "weighted_f1": {"label": "Weighted F1", "higher": True, "bounded": True},
    "roc_auc_more_severe_3_4": {"label": "ROC-AUC (more severe class)", "higher": True, "bounded": True},
    "log_loss": {"label": "Log loss", "higher": False, "bounded": False},
    "hard_label_rmse": {"label": "Hard-label RMSE", "higher": False, "bounded": True},
    "expected_severity_rmse": {"label": "Expected-label RMSE", "higher": False, "bounded": True},
}
EXTRA_COLS = ("roc_auc_macro_ovr", "roc_auc_less_severe_1_2")
METRIC_FILE_COLS = ("model", "split", "seconds", *METRICS, *EXTRA_COLS)
ROC_COLS = ("model", "split", "positive_class", "point", "fpr", "tpr")

TOL = 1e-9  # the same number copied between two files
ROC_AUC_TOL = 1e-4  # trapezoid area of the thinned points vs the metrics-file AUC
WHOLE_TOL = 1e-6  # a rebuilt record count must lie this close to a whole number


class _Invalid(ValueError):
    """A file that cannot be used as it is."""


@dataclass
class BaselineRun:
    root: Path
    status: str = "missing"
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    checks: list[str] = field(default_factory=list)
    run: dict = field(default_factory=dict)
    summary: dict = field(default_factory=dict)
    decision: dict = field(default_factory=dict)
    models_json: dict = field(default_factory=dict)
    cleaning: dict = field(default_factory=dict)
    validation: pd.DataFrame | None = None
    chronological: pd.DataFrame | None = None
    selected: pd.DataFrame | None = None
    confusion: pd.DataFrame | None = None
    report: pd.DataFrame | None = None
    ranking: pd.DataFrame | None = None
    comparison: pd.DataFrame | None = None
    chrono_comparison: pd.DataFrame | None = None
    roc: pd.DataFrame | None = None
    # Rebuilt from the metrics files (see rebuild_confusion); empty when the rebuild checks fail.
    class_sizes: dict = field(default_factory=dict)  # split -> (less severe, more severe) records
    matrices: dict = field(default_factory=dict)  # (model, split) -> 2x2 counts, same layout as the stored matrix

    @property
    def ready(self) -> bool:
        return self.status == "ready"

    @property
    def models(self) -> list[str]:
        """Models in display order: validation macro-F1, highest first (the pipeline's selection metric)."""
        if self.validation is None:
            return []
        return list(self.validation.sort_values(["macro_f1", "model"], ascending=[False, True])["model"])

    @property
    def counts(self) -> dict[str, int]:
        keys = ("fit_sample", "validation_sample", "development_sample", "chronological_test_sample")
        return {k: self.summary.get(k) for k in keys}

    @property
    def pipeline_pick(self) -> str | None:
        return self.summary.get("selected_model")

    @property
    def benchmark_pick(self) -> str | None:
        return self.decision.get("selected_model")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


IMPORT_SIBLINGS = (".tmp", ".old", ".new")


def fingerprint(*paths: Path) -> tuple:
    """Hashable cache key: path, size and mtime of every file under the given paths."""
    sig: list = []
    for root in paths:
        root = Path(root).expanduser()
        try:
            if root.is_file():
                s = root.stat()
                sig.append((str(root), s.st_size, s.st_mtime_ns))
            elif root.is_dir():
                for p in sorted(root.rglob("*")):
                    try:
                        if p.is_file():
                            s = p.stat()
                            sig.append((str(p), s.st_size, s.st_mtime_ns))
                    except OSError:  # removed while scanning (a re-import in progress)
                        sig.append((str(p), "vanished"))
            else:
                sig.append((str(root), "missing"))
        except OSError:  # the folder itself was moved away while scanning
            sig.append((str(root), "vanished"))
    return tuple(sig)


def import_in_progress(root: Path) -> list[Path]:
    """Sibling folders that scripts/import_binary_run.py (``.tmp``, ``.old``) or a manual swap (``.new``) leave while
    the bundle at ``root`` is being replaced. While one exists, a missing or unreadable bundle is a passing state."""
    root = Path(root).expanduser()
    return [q for q in (root.with_name(root.name + sfx) for sfx in IMPORT_SIBLINGS) if q.exists()]


def trapezoid_auc(fpr, tpr) -> float:
    """Area under a ROC polyline given in curve order (a check on the stored points, not a displayed metric)."""
    x, y = np.asarray(fpr, float), np.asarray(tpr, float)
    return float(np.sum((x[1:] - x[:-1]) * (y[1:] + y[:-1]) / 2.0))


def confusion_scores(cm: pd.DataFrame) -> dict:
    """Per-class precision / recall / F1 / support and the summary scores of a 2x2 count matrix (check only)."""
    m = cm.to_numpy(float)
    n = m.sum()
    out: dict = {"n": int(n), "accuracy": float(np.trace(m) / n) if n else float("nan")}
    prec, rec, f1, sup = [], [], [], []
    for k in range(2):
        tp, row, col = m[k, k], m[k].sum(), m[:, k].sum()
        p = tp / col if col else 0.0
        r = tp / row if row else 0.0
        prec.append(p)
        rec.append(r)
        f1.append(2 * p * r / (p + r) if p + r else 0.0)
        sup.append(row)
    w = np.asarray(sup) / n if n else np.zeros(2)
    out.update(precision=prec, recall=rec, f1=f1, support=sup, balanced_accuracy=float(np.mean(rec)), macro_f1=float(np.mean(f1)),
               macro_precision=float(np.mean(prec)), weighted_precision=float(np.dot(w, prec)),
               weighted_recall=float(np.dot(w, rec)), weighted_f1=float(np.dot(w, f1)))
    return out


def rebuild_confusion(accuracy: float, balanced_accuracy: float, n_less: int, n_more: int) -> np.ndarray:
    """The 2x2 counts [[TN, FP], [FN, TP]] (rows: actual less / more severe; columns: predicted) behind an accuracy and a
    balanced accuracy on a split with these class sizes.

    With two classes of different size the two equations
        TPR * n_more + TNR * n_less = accuracy * (n_more + n_less)   and   TPR + TNR = 2 * balanced_accuracy
    have exactly one solution, so the counts are exact up to float rounding, not an estimate.
    """
    p, n = float(n_more), float(n_less)
    tpr = (accuracy * (p + n) - 2 * balanced_accuracy * n) / (p - n)
    tnr = 2 * balanced_accuracy - tpr
    return np.array([[tnr * n, (1 - tnr) * n], [(1 - tpr) * p, tpr * p]])


def solve_class_sizes(frame: pd.DataFrame, total: int) -> list[int]:
    """Every number of more-severe records (1 .. total-1) at which all rows of ``frame`` rebuild to whole counts.

    The scores are symmetric in the two classes, so a solution n always comes with its mirror total - n (labels swapped).
    """
    more = np.arange(1, total, dtype=float)
    less = total - more
    ok = more != less
    with np.errstate(divide="ignore", invalid="ignore"):
        for acc, bacc in frame[["accuracy", "balanced_accuracy"]].to_numpy(float):
            tpr = (acc * total - 2 * bacc * less) / (more - less)
            tnr = 2 * bacc - tpr
            for rate, size in ((tpr, more), (tnr, less)):
                count = rate * size
                ok &= (rate >= -WHOLE_TOL) & (rate <= 1 + WHOLE_TOL) & (np.abs(count - np.round(count)) <= WHOLE_TOL)
    return [int(v) for v in more[ok]]


def _roc_rounding(roc: pd.DataFrame, less: int, more: int) -> float:
    """Largest distance from a whole record count of TPR x more-severe and FPR x less-severe over the given ROC points."""
    worst = 0.0
    for rate, size in ((roc["tpr"], more), (roc["fpr"], less)):
        count = rate.to_numpy(float) * size
        worst = max(worst, float(np.max(np.abs(count - np.round(count)))) if len(count) else 0.0)
    return worst


def _json(path: Path) -> dict:
    try:
        return json.loads(Path(path).read_text())
    except json.JSONDecodeError as exc:
        raise _Invalid(f"{Path(path).name} is not valid JSON: {exc}.") from exc


def _csv(path: Path, **kw) -> pd.DataFrame:
    try:
        return pd.read_csv(path, **kw)
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError) as exc:
        raise _Invalid(f"{Path(path).name} cannot be read as CSV: {exc}.") from exc


def _need(frame: pd.DataFrame, cols, name: str) -> None:
    miss = [c for c in cols if c not in frame.columns]
    if miss:
        raise _Invalid(f"{name} lacks columns: {', '.join(miss)}.")


def _metric_file(path: Path, split: str) -> pd.DataFrame:
    d = _csv(path)
    _need(d, METRIC_FILE_COLS, path.name)
    if set(d["split"].astype(str)) != {split}:
        raise _Invalid(f"{path.name} should hold split '{split}' only; found {sorted(set(d['split'].astype(str)))}.")
    if d["model"].duplicated().any():
        raise _Invalid(f"{path.name} lists a model twice.")
    v = d[["seconds", *METRICS, *EXTRA_COLS]].to_numpy(float)
    if not np.isfinite(v).all():
        raise _Invalid(f"{path.name} has a missing or non-finite value.")
    bounded = [m for m, info in METRICS.items() if info["bounded"]] + list(EXTRA_COLS)
    b = d[bounded].to_numpy(float)
    if (b < 0).any() or (b > 1).any() or (d["log_loss"] < 0).any() or (d["seconds"] <= 0).any():
        raise _Invalid(f"{path.name} has a value outside its valid range.")
    return d.reset_index(drop=True)


class _Checks:
    def __init__(self, run: BaselineRun):
        self.run = run

    def __call__(self, ok: bool, passed: str, failed: str) -> bool:
        (self.run.checks if ok else self.run.errors).append(passed if ok else failed)
        return bool(ok)


def _same(a, b, tol: float = TOL) -> bool:
    a, b = np.asarray(a, float), np.asarray(b, float)
    return a.shape == b.shape and bool(np.all(np.abs(a - b) <= tol))


def _by_model(d: pd.DataFrame) -> pd.DataFrame:
    return d.set_index("model").sort_index()


def _check_checksums(r: BaselineRun, check: _Checks) -> None:
    files = r.run.get("files") or {}
    if not files:
        r.warnings.append("RUN.json lists no file checksums, so the bundle files were not verified.")
        return
    bad, seen = [], 0
    for rel, info in files.items():
        p = r.root / rel
        if not p.is_file():
            r.warnings.append(f"RUN.json lists {rel}, which is not in the bundle.")
            continue
        seen += 1
        if sha256(p) != info.get("sha256"):
            bad.append(rel)
    check(not bad, f"SHA-256 of {seen} bundled files matches RUN.json.",
          "SHA-256 differs from RUN.json for: " + ", ".join(bad) + ". Re-import the bundle.")
    required = {f"{ML_DIR}/{f}" for f in FILES.values()}
    unlisted = sorted(required - set(files))
    if unlisted:
        r.warnings.append("RUN.json has no checksum for: " + ", ".join(unlisted) + ".")


def _check_summary(r: BaselineRun, check: _Checks) -> None:
    s = r.summary
    td = s.get("target_definition") or {}
    if not {"less_severe", "more_severe"} <= set(td):
        raise _Invalid("all_models_run_summary.json has no binary target_definition; this is not the binary run.")
    if set(s.get("models") or []) != set(EXPECTED_MODELS) or len(s.get("models") or []) != len(EXPECTED_MODELS):
        raise _Invalid(f"The run summary lists models {s.get('models')}, not the six baseline models.")
    counts = r.counts
    if any(not isinstance(v, int) or isinstance(v, bool) or v <= 0 for v in counts.values()):
        raise _Invalid("The run summary lacks positive record counts for fit, validation, development and test.")
    check(counts["fit_sample"] + counts["validation_sample"] == counts["development_sample"],
          f"Fit {counts['fit_sample']:,} + validation {counts['validation_sample']:,} = development {counts['development_sample']:,} rows.",
          f"Fit + validation rows ({counts['fit_sample'] + counts['validation_sample']:,}) differ from development "
          f"rows ({counts['development_sample']:,}).")
    if s.get("full_parquet_run") is not True:
        r.warnings.append("full_parquet_run is not true: this bundle may be a sampled run, not the full data.")


def _check_metric_files(r: BaselineRun, check: _Checks) -> None:
    models = set(EXPECTED_MODELS)
    for name, frame in (("validation", r.validation), ("chronological", r.chronological)):
        if set(frame["model"]) != models:
            raise _Invalid(f"{FILES[name]} models {sorted(frame['model'])} differ from the six baseline models.")
    v, c = _by_model(r.validation), _by_model(r.chronological)
    check(_same(v["seconds"], c["seconds"], 1e-6), "Fit seconds are identical in the validation and chronological files.",
          "Fit seconds differ between the validation and chronological files for the same model.")
    sel = r.selected
    if len(sel) != 1:
        raise _Invalid(f"{FILES['selected']} must hold exactly one row; it holds {len(sel)}.")
    if set(sel["split"].astype(str)) != {REFIT}:
        raise _Invalid(f"{FILES['selected']} should hold split '{REFIT}'.")
    s = r.summary
    pick = str(r.validation.loc[r.validation["macro_f1"].idxmax(), "model"])
    check(s.get("selection_metric") == "macro_f1" and s.get("selected_model") == pick == str(sel.loc[0, "model"]),
          f"Pipeline rule: highest validation macro-F1 is {pick}, the summary's selected model and the refit row.",
          f"Highest validation macro-F1 is {pick}, but the summary says {s.get('selected_model')} "
          f"(selection metric {s.get('selection_metric')}) and the refit row is {sel.loc[0, 'model']}.")
    stm = s.get("selected_model_test_metrics") or {}
    cols = [c for c in ("seconds", *METRICS, *EXTRA_COLS) if c in stm]
    check(len(cols) == len(METRICS) + len(EXTRA_COLS) + 1 and _same([stm[c] for c in cols], sel.loc[0, cols], 1e-9),
          "The summary's selected_model_test_metrics equal selected_model_test_metrics.csv.",
          "The summary's selected_model_test_metrics differ from selected_model_test_metrics.csv.")


def _check_benchmark(r: BaselineRun, check: _Checks) -> None:
    rank, dec = r.ranking, r.decision
    weights = dec.get("weights") or {}
    if not weights:
        raise _Invalid(f"{FILES['decision']} has no weights.")
    need = ["model", "benchmark_score", "benchmark_rank", *weights, *(f"normalized_{m}" for m in weights),
            *(f"rank_{m}" for m in weights)]
    _need(rank, need, FILES["ranking"])
    if set(rank["model"]) != set(EXPECTED_MODELS) or rank["model"].duplicated().any():
        raise _Invalid(f"{FILES['ranking']} does not list the six baseline models once each.")
    rk, v = _by_model(rank), _by_model(r.validation)
    shared = [c for c in ("seconds", *METRICS, *EXTRA_COLS) if c in rk.columns]
    check(_same(rk[shared], v[shared]), f"{FILES['ranking']} metric values equal the validation file.",
          f"{FILES['ranking']} metric values differ from {FILES['validation']}.")
    check(abs(sum(weights.values()) - 1) <= 1e-9, f"Benchmark weights sum to 1 ({len(weights)} metrics).",
          f"Benchmark weights sum to {sum(weights.values()):.6f}, not 1.")
    lower = {m for m, info in METRICS.items() if not info["higher"]}
    norm_ok = True
    for m in weights:
        x = rk[m].astype(float)
        span = x.max() - x.min()
        scaled = (x - x.min()) / span if span else pd.Series(0.5, index=x.index)
        if m in lower:
            scaled = 1 - scaled
        norm_ok &= _same(scaled, rk[f"normalized_{m}"], 1e-9)
    check(norm_ok, "Each normalized_* column is the min-max scaling of its metric across the six models.",
          "A normalized_* column is not the min-max scaling of its metric across the six models.")
    score = sum(w * rk[f"normalized_{m}"].astype(float) for m, w in weights.items())
    check(_same(score, rk["benchmark_score"], 1e-9), "benchmark_score is the weighted sum of the normalized metrics.",
          "benchmark_score is not the weighted sum of the normalized metrics in the decision file.")
    order = rank.sort_values("benchmark_score", ascending=False)["model"].tolist()
    by_rank = rank.sort_values("benchmark_rank")["model"].tolist()
    top = str(rank.loc[rank["benchmark_rank"].idxmin(), "model"])
    check(order == by_rank and dec.get("selected_model") == top,
          f"Benchmark rule: rank 1 is {top}, the decision file's selected model.",
          f"The benchmark decision names {dec.get('selected_model')}, but its ranking puts {top} first.")
    vm, cm = dec.get("validation_metrics") or {}, dec.get("chronological_test_metrics") or {}
    cols = [c for c in (*METRICS, *EXTRA_COLS) if c in vm]
    ok_v = vm.get("model") == top and len(cols) == len(METRICS) + len(EXTRA_COLS) and _same([vm[c] for c in cols], v.loc[top, cols])
    sel = r.selected.iloc[0]
    cols = [c for c in (*METRICS, *EXTRA_COLS) if c in cm]
    ok_c = cm.get("model") == sel["model"] and cm.get("split") == REFIT and len(cols) == len(METRICS) + len(EXTRA_COLS) \
        and _same([cm[c] for c in cols], sel[cols])
    check(ok_v and ok_c, "The decision file's validation and test metrics equal the metrics files.",
          "The decision file's validation or chronological-test metrics differ from the metrics files.")


def _check_comparisons(r: BaselineRun, check: _Checks) -> None:
    comp, cc = r.comparison, r.chrono_comparison
    for name, frame in (("comparison", comp), ("chrono_comparison", cc)):
        _need(frame, ["model"], FILES[name])
        if set(frame["model"]) != set(EXPECTED_MODELS) or frame["model"].duplicated().any():
            raise _Invalid(f"{FILES[name]} does not list the six baseline models once each.")
    v, c, k, rk = _by_model(r.validation), _by_model(r.chronological), _by_model(comp), _by_model(r.ranking)
    gap_metrics = [m for m in (*METRICS, "roc_auc_macro_ovr") if f"chronological_{m}" in k.columns]
    val_cols = [m for m in (*METRICS, "roc_auc_macro_ovr", "seconds") if m in k.columns]
    ok = _same(k[val_cols], v[val_cols]) and _same(k[[f"chronological_{m}" for m in gap_metrics]], c[gap_metrics])
    ok &= _same(k[["benchmark_score", "benchmark_rank"]], rk[["benchmark_score", "benchmark_rank"]])
    check(ok, f"{FILES['comparison']} values equal the validation, chronological and ranking files.",
          f"{FILES['comparison']} values differ from the validation, chronological or ranking files.")
    gaps = [m for m in gap_metrics if f"generalization_gap_{m}" in k.columns]
    check(all(_same(k[f"generalization_gap_{m}"], k[m] - k[f"chronological_{m}"]) for m in gaps),
          f"Each generalization_gap_* column ({len(gaps)}) is validation minus chronological test.",
          "A generalization_gap_* column is not validation minus chronological test.")
    kc = _by_model(cc)
    cols = [m for m in kc.columns if m in c.columns]
    check(bool(cols) and _same(kc[cols], c[cols]), f"{FILES['chrono_comparison']} equals {FILES['chronological']}.",
          f"{FILES['chrono_comparison']} differs from {FILES['chronological']}.")


def _read_confusion(path: Path) -> pd.DataFrame:
    raw = _csv(path, index_col=0)
    rows, cols = [f"true_{k}" for k in CLASS_KEYS], [f"pred_{k}" for k in CLASS_KEYS]
    if list(raw.index) != rows or list(raw.columns) != cols:
        raise _Invalid(f"{path.name} must be the 2x2 matrix {rows} x {cols}.")
    v = raw.to_numpy(float)
    if not np.isfinite(v).all() or (v < 0).any() or (v != np.round(v)).any():
        raise _Invalid(f"{path.name} must hold non-negative whole counts.")
    return raw.astype("int64")


def _check_selected(r: BaselineRun, check: _Checks) -> None:
    cm, rep, sel = r.confusion, r.report, r.selected.iloc[0]
    n_test = r.counts["chronological_test_sample"]
    d = confusion_scores(cm)
    check(d["n"] == n_test, f"The confusion matrix sums to the {n_test:,} chronological test rows.",
          f"The confusion matrix sums to {d['n']:,}, not the {n_test:,} chronological test rows.")
    keys = ("accuracy", "balanced_accuracy", "macro_f1", "weighted_f1")
    check(all(abs(d[k] - float(sel[k])) <= TOL for k in keys),
          "Accuracy, balanced accuracy, macro-F1 and weighted F1 from the confusion matrix equal the refit test row.",
          "A score recomputed from the confusion matrix differs from selected_model_test_metrics.csv.")
    _need(rep, ["precision", "recall", "f1-score", "support"], FILES["report"])
    need_rows = [*CLASS_KEYS, "accuracy", "macro avg", "weighted avg"]
    if any(k not in rep.index for k in need_rows):
        raise _Invalid(f"{FILES['report']} must have rows {need_rows}.")
    ok = True
    for i, k in enumerate(CLASS_KEYS):
        ok &= _same(rep.loc[k, ["precision", "recall", "f1-score", "support"]],
                    [d["precision"][i], d["recall"][i], d["f1"][i], d["support"][i]])
    ok &= _same(rep.loc["macro avg", ["precision", "recall", "f1-score"]], [d["macro_precision"], d["balanced_accuracy"], d["macro_f1"]])
    ok &= _same(rep.loc["weighted avg", ["precision", "recall", "f1-score"]], [d["weighted_precision"], d["weighted_recall"], d["weighted_f1"]])
    ok &= abs(float(rep.loc["accuracy", "f1-score"]) - d["accuracy"]) <= TOL
    check(ok, "The classification report agrees with the confusion matrix (precision, recall, F1, support).",
          "The classification report disagrees with the confusion matrix.")


def _check_roc(r: BaselineRun, check: _Checks) -> None:
    roc = r.roc
    _need(roc, ROC_COLS, FILES["roc"])
    if set(roc["positive_class"].astype(str)) != {POSITIVE}:
        raise _Invalid(f"{FILES['roc']} should hold positive class '{POSITIVE}' only.")
    v = roc[["fpr", "tpr"]].to_numpy(float)
    if not np.isfinite(v).all() or (v < 0).any() or (v > 1).any():
        raise _Invalid(f"{FILES['roc']} has a rate outside 0-1.")
    want = {(m, s) for m in EXPECTED_MODELS for s in (VALIDATION, FROM_FIT)} | {(r.pipeline_pick, REFIT)}
    have = set(map(tuple, roc[["model", "split"]].drop_duplicates().to_numpy().tolist()))
    if have != want:
        extra, miss = sorted(have - want), sorted(want - have)
        raise _Invalid(f"{FILES['roc']} curves differ from the expected 13 (missing {miss}, unexpected {extra}).")
    files = {VALIDATION: r.validation, FROM_FIT: r.chronological, REFIT: r.selected}
    thin = {(c.get("model"), c.get("split")): c for c in (r.run.get("roc_thinning") or {}).get("curves", [])}
    shape_ok, auc_ok, thin_ok, worst = True, True, True, 0.0
    for (m, s), g in roc.groupby(["model", "split"], sort=False):
        g = g.sort_values("point")
        x, y = g["fpr"].to_numpy(float), g["tpr"].to_numpy(float)
        shape_ok &= bool((np.diff(x) >= 0).all() and (np.diff(y) >= 0).all() and x[0] == 0 and y[0] == 0 and x[-1] == 1 and y[-1] == 1)
        f = files[s]
        auc_file = float(f.loc[f["model"] == m, "roc_auc_more_severe_3_4"].iloc[0])
        diff = abs(trapezoid_auc(x, y) - auc_file)
        worst = max(worst, diff)
        auc_ok &= diff <= ROC_AUC_TOL
        t = thin.get((m, s))
        if t is not None:
            thin_ok &= int(t.get("points_thinned", -1)) == len(g) and abs(float(t.get("trapezoid_auc_thinned", np.nan)) - trapezoid_auc(x, y)) <= 1e-9
    check(shape_ok, "Each of the 13 ROC curves runs from (0, 0) to (1, 1) without stepping back.",
          "A stored ROC curve does not run monotonically from (0, 0) to (1, 1).")
    check(auc_ok, f"The area under every stored ROC curve matches the metrics-file ROC-AUC (largest difference {worst:.1e}).",
          f"The area under a stored ROC curve differs from its metrics-file ROC-AUC by {worst:.1e} (> {ROC_AUC_TOL:g}).")
    if thin:
        check(thin_ok, "Point counts and areas of the thinned ROC curves match the thinning record in RUN.json.",
              "The thinned ROC points differ from the thinning record in RUN.json.")


def _matrix_frame(m: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame(np.round(m).astype("int64"), index=[f"true_{k}" for k in CLASS_KEYS],
                        columns=[f"pred_{k}" for k in CLASS_KEYS])


def _rebuild_matrices(r: BaselineRun) -> None:
    """Per-model confusion matrices for both splits, rebuilt from accuracy and balanced accuracy (``rebuild_confusion``).

    The pipeline stores a matrix for the refit model only. The rebuilt ones are kept only if both checks pass:
    1. Class sizes: per split, exactly one size turns every model's two scores into whole counts AND makes every stored
       ROC point (TPR x more severe, FPR x less severe; an independent file) a whole count. The scores alone also allow
       the mirror size with the classes swapped; the ROC points rule it out. On the test split the size must equal the
       classification report's support.
    2. The rebuilt matrices reproduce accuracy, balanced accuracy, macro-F1 and weighted F1, and the refit one equals the
       stored matrix.
    Otherwise a warning says why, and only the stored refit matrix is shown.
    """
    r.matrices = {(r.pipeline_pick, REFIT): r.confusion}
    problems: list[str] = []
    totals = {VALIDATION: r.counts["validation_sample"], FROM_FIT: r.counts["chronological_test_sample"]}
    frames = {VALIDATION: r.validation, FROM_FIT: r.chronological}
    roc = {s: r.roc[r.roc["split"].isin([s] if s == VALIDATION else [FROM_FIT, REFIT])] for s in totals}
    sizes, worst = {}, 0.0
    for s in (VALIDATION, FROM_FIT):
        fits = [(totals[s] - m, m) for m in solve_class_sizes(frames[s], totals[s])]
        found = [(ls, ms, e) for ls, ms in fits if (e := _roc_rounding(roc[s], ls, ms)) <= WHOLE_TOL]
        if len(found) == 1:
            sizes[s] = found[0][:2]
            worst = max(worst, found[0][2])
        else:
            problems.append(f"{len(found)} class sizes fit the {s} scores and ROC points (need exactly one)")
    support = tuple(int(round(float(r.report.loc[k, "support"]))) for k in CLASS_KEYS)
    if FROM_FIT in sizes and sizes[FROM_FIT] != support:
        problems.append(f"test class sizes {sizes[FROM_FIT]} differ from the report's support {support}")
    if problems:
        r.warnings.append("Per-model confusion matrices are not shown: " + "; ".join(problems) + ".")
        return
    sizes[REFIT] = sizes[FROM_FIT]
    rows = [(row["model"], s, row) for s, f in ((VALIDATION, r.validation), (FROM_FIT, r.chronological), (REFIT, r.selected))
            for row in f.to_dict("records")]
    matrices, ok = {}, True
    for m, s, row in rows:
        raw = rebuild_confusion(row["accuracy"], row["balanced_accuracy"], *sizes[s])
        ok &= bool(np.all(np.abs(raw - np.round(raw)) <= WHOLE_TOL))
        cm = _matrix_frame(raw)
        d = confusion_scores(cm)
        ok &= all(abs(d[k] - float(row[k])) <= TOL for k in ("accuracy", "balanced_accuracy", "macro_f1", "weighted_f1"))
        matrices[(m, s)] = cm
    ok &= matrices[(r.pipeline_pick, REFIT)].equals(r.confusion)
    if not ok:
        r.warnings.append("Per-model confusion matrices are not shown: a rebuilt matrix does not reproduce its file's "
                          "scores, or the refit one differs from the stored matrix.")
        return
    (lv, mv), (lt, mt) = sizes[VALIDATION], sizes[FROM_FIT]
    r.checks += [
        f"Class sizes: validation {mv:,} more / {lv:,} less severe; chronological test {mt:,} / {lt:,} (= the "
        f"classification report's support). Per split, only this size makes all six models' accuracy and balanced "
        f"accuracy whole record counts and all its stored ROC points whole counts (largest rounding {worst:.1e}).",
        f"The {len(matrices)} confusion matrices rebuilt from accuracy and balanced accuracy reproduce macro-F1 and "
        f"weighted F1; the refit one equals {FILES['confusion']}.",
    ]
    r.class_sizes, r.matrices = sizes, matrices


def _check_provenance(r: BaselineRun, check: _Checks) -> None:
    rows = r.models_json.get("models") or []
    if not rows:
        r.warnings.append("provenance/MODELS.json is missing or lists no models; training-row provenance is not shown.")
        return
    c = r.counts
    cand = [m for m in rows if m.get("role") == "candidate_from_fit"]
    refit = [m for m in rows if m.get("role") == "selected_refit"]
    ok = {m.get("model") for m in cand} == set(EXPECTED_MODELS) and all(m.get("training_rows") == c["fit_sample"] for m in cand)
    ok &= len(refit) == 1 and refit[0].get("model") == r.pipeline_pick and refit[0].get("training_rows") == c["development_sample"]
    check(ok, "MODELS.json: six candidates trained on the fit rows; the selected model refit on the development rows.",
          "MODELS.json training rows or roles disagree with the run summary.")


def _read_cleaning(r: BaselineRun, path: Path | None, check: _Checks) -> None:
    if path is None or not Path(path).is_file():
        r.warnings.append("The cleaning log is not available, so the chronological boundary date is not shown.")
        return
    try:
        final = (json.loads(Path(path).read_text()) or {}).get("final") or {}
    except json.JSONDecodeError:
        r.warnings.append("The cleaning log is not valid JSON, so the chronological boundary date is not shown.")
        return
    start, rows = final.get("time split: hold-out starts"), final.get("time split: train / test rows")
    if not start:
        r.warnings.append("The cleaning log has no chronological boundary date.")
        return
    r.cleaning = {"path": str(path), "holdout_start": str(start), "train_test_rows": rows}
    if rows:
        try:
            train, test = (int(p.strip().replace(",", "")) for p in str(rows).split("/"))
        except ValueError:
            r.warnings.append(f"The cleaning log's train / test rows '{rows}' cannot be read.")
            return
        c = r.counts
        check(train == c["development_sample"] and test == c["chronological_test_sample"],
              f"Cleaning log: {train:,} rows before {start} (= development) and {test:,} from {start} (= chronological test).",
              f"Cleaning-log rows {train:,} / {test:,} differ from the run's development / test rows "
              f"{c['development_sample']:,} / {c['chronological_test_sample']:,}.")


def load_run(root: Path, cleaning_log: Path | None = None) -> BaselineRun:
    """Read the bundle at ``root`` (``data/ml_binary``) and cross-check every file; never raises on bad data."""
    root = Path(root).expanduser()
    r = BaselineRun(root=root)
    ml = root / ML_DIR
    if not root.is_dir():
        r.errors.append(f"No binary run bundle at {root}.")
        return _maybe_updating(r)
    missing = [f for f in FILES.values() if not (ml / f).is_file()]
    if missing:
        r.errors.append(f"Required files are missing from {ml}: " + ", ".join(missing) + ".")
        return _maybe_updating(r)
    check = _Checks(r)
    try:
        if (root / RUN_FILE).is_file():
            r.run = _json(root / RUN_FILE)
            _check_checksums(r, check)
        else:
            r.warnings.append("RUN.json is missing, so the bundle files were not verified against checksums.")
        if (root / MODELS_FILE).is_file():
            r.models_json = _json(root / MODELS_FILE)
        r.summary = _json(ml / FILES["summary"])
        r.decision = _json(ml / FILES["decision"])
        _check_summary(r, check)
        r.validation = _metric_file(ml / FILES["validation"], VALIDATION)
        r.chronological = _metric_file(ml / FILES["chronological"], FROM_FIT)
        r.selected = _metric_file(ml / FILES["selected"], REFIT)
        _check_metric_files(r, check)
        r.ranking = _csv(ml / FILES["ranking"])
        r.comparison = _csv(ml / FILES["comparison"])
        r.chrono_comparison = _csv(ml / FILES["chrono_comparison"])
        _check_benchmark(r, check)
        _check_comparisons(r, check)
        r.confusion = _read_confusion(ml / FILES["confusion"])
        r.report = _csv(ml / FILES["report"], index_col=0)
        _check_selected(r, check)
        r.roc = _csv(ml / FILES["roc"])
        _check_roc(r, check)
        if not r.errors:
            _rebuild_matrices(r)
        _check_provenance(r, check)
        _read_cleaning(r, cleaning_log, check)
    except (_Invalid, KeyError, TypeError, ValueError) as exc:
        r.errors.append(str(exc) if isinstance(exc, _Invalid) else f"The bundle could not be read: {type(exc).__name__}: {exc}.")
    except OSError as exc:  # a file vanished between the listing and the read
        r.errors.append(f"The bundle could not be read: {type(exc).__name__}: {exc}.")
        return _maybe_updating(r, otherwise="invalid")
    r.status = "invalid" if r.errors else "ready"
    return r


def _maybe_updating(r: BaselineRun, otherwise: str = "missing") -> BaselineRun:
    """``updating`` while a re-import's sibling folder exists, else ``otherwise``."""
    r.status = "updating" if import_in_progress(r.root) else otherwise
    return r
