"""Run the six requested supervised-learning baseline models.

Models
------
* Random Forest
* HistGradientBoosting
* Stochastic Gradient Descent (SGDClassifier)
* XGBoost
* Logistic Regression
* Support Vector Machine (LinearSVC)

Target
------
The original four-level ``Severity`` target is converted to two classes:
Severity 1--2 = ``0`` (less severe) and Severity 3--4 = ``1`` (more severe).

The script is intended to run from the repository root:

    python scripts/ml_baseline_pipeline.py

It uses only onset-time features from ``src/cleaning/us_accidents_cleaning.py``
and writes all outputs to ``results/ml_baseline/``.  The chronological split
is used as the primary test because it represents future accidents.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
    roc_curve,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.svm import LinearSVC
from sklearn.base import BaseEstimator, ClassifierMixin

try:
    from xgboost import XGBClassifier
except ImportError as exc:  # pragma: no cover - message is for end users
    raise SystemExit(
        "XGBoost is required. Install project dependencies with: pip install -r requirements.txt"
    ) from exc

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "cleaning"))
import us_accidents_cleaning as uc  # noqa: E402


LABELS = np.array([0, 1])
CLASS_NAMES = ["less_severe_1_2", "more_severe_3_4"]
DEFAULT_SEED = 230
DEFAULT_DATA_PATH = Path("data/processed/us_accidents_clean")
DEFAULT_STATS_PATH = Path("data/processed/imputation_stats.csv")
DEFAULT_OUT_DIR = Path("results/ml_baseline")


class XGBSeverityClassifier(BaseEstimator, ClassifierMixin):
    """XGBoost adapter for binary less-severe/more-severe labels."""

    def __init__(self, seed: int):
        self.seed = seed
        self.model = XGBClassifier(
            n_estimators=160,
            max_depth=8,
            learning_rate=0.08,
            min_child_weight=5,
            subsample=0.85,
            colsample_bytree=0.85,
            objective="binary:logistic",
            eval_metric="mlogloss",
            tree_method="hist",
            n_jobs=-1,
            random_state=seed,
        )
        self.classes_ = LABELS.copy()

    def fit(self, X, y):
        y0 = np.asarray(y, dtype=int)
        counts = np.bincount(y0, minlength=2)
        weights = len(y0) / (2 * counts)
        sample_weight = weights[y0]
        self.model.fit(X, y0, sample_weight=sample_weight)
        return self

    def predict(self, X):
        return self.model.predict(X).astype(int)

    def predict_proba(self, X):
        return self.model.predict_proba(X)


def score_values(model, X):
    """Return a two-column probability-like score matrix."""
    if hasattr(model, "predict_proba"):
        scores = np.asarray(model.predict_proba(X), dtype=float)
        scores = np.clip(scores, 1e-15, None)
        return scores / scores.sum(axis=1, keepdims=True)
    if hasattr(model, "decision_function"):
        scores = model.decision_function(X)
        if scores.ndim == 1:
            scores = np.column_stack([-scores, scores])
        # roc_auc_score requires a multiclass score matrix whose rows sum to
        # one. LinearSVC supplies margins, so convert them to softmax scores.
        scores = scores - scores.max(axis=1, keepdims=True)
        scores = np.exp(scores)
        return scores / scores.sum(axis=1, keepdims=True)
    return None


def metric_row(model_name, split_name, y_true, y_pred, scores, elapsed):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    row = {
        "model": model_name,
        "split": split_name,
        "seconds": elapsed,
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro", labels=LABELS),
        "weighted_f1": f1_score(y_true, y_pred, average="weighted"),
        # RMSE is secondary because the task is binary classification.
        "hard_label_rmse": float(np.sqrt(np.mean((y_true - y_pred) ** 2))),
        "expected_severity_rmse": np.nan,
        "log_loss": np.nan,
        "roc_auc_macro_ovr": np.nan,
        "roc_auc_less_severe_1_2": np.nan,
        "roc_auc_more_severe_3_4": np.nan,
    }
    if scores is not None:
        try:
            scores = np.asarray(scores, dtype=float)
            expected_severity = scores @ LABELS.astype(float)
            row["expected_severity_rmse"] = float(np.sqrt(np.mean((y_true - expected_severity) ** 2)))
            row["log_loss"] = log_loss(y_true, scores, labels=LABELS)
            row["roc_auc_macro_ovr"] = roc_auc_score(y_true, scores[:, 1])
            row["roc_auc_less_severe_1_2"] = roc_auc_score(y_true == 0, scores[:, 0])
            row["roc_auc_more_severe_3_4"] = roc_auc_score(y_true == 1, scores[:, 1])
        except ValueError:
            # Some small validation samples can lack a class. Other metrics are
            # still valid and are retained in the exported files.
            pass
    return row


def roc_curve_rows(model_name, split_name, y_true, scores):
    """Return ROC curve points for the more-severe class."""
    if scores is None:
        return []
    rows = []
    try:
        fpr, tpr, thresholds = roc_curve(np.asarray(y_true), scores[:, 1])
    except ValueError:
        return rows
    for point, (fpr_value, tpr_value, threshold) in enumerate(zip(fpr, tpr, thresholds)):
        rows.append({
            "model": model_name, "split": split_name,
            "positive_class": "more_severe_3_4", "point": point,
            "fpr": float(fpr_value), "tpr": float(tpr_value),
            "threshold": float(threshold) if np.isfinite(threshold) else np.nan,
        })
    return rows


def make_preprocessors(X):
    categorical = X.select_dtypes(include=["category", "object", "string"]).columns.tolist()
    numeric = [c for c in X.columns if c not in categorical]
    onehot = ColumnTransformer(
        [
            ("num", StandardScaler(), numeric),
            ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=10, dtype=np.float32), categorical),
        ],
        remainder="drop",
    )
    ordinal = ColumnTransformer(
        [
            ("num", "passthrough", numeric),
            ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1, dtype=np.float32), categorical),
        ],
        remainder="drop",
    )
    return onehot, ordinal


def build_models(X_fit, seed):
    onehot, ordinal = make_preprocessors(X_fit)
    return {
        "Random Forest": Pipeline(
            [
                ("prep", ordinal),
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=160,
                        max_depth=24,
                        min_samples_leaf=3,
                        class_weight="balanced_subsample",
                        n_jobs=-1,
                        random_state=seed,
                    ),
                ),
            ]
        ),
        "HistGradientBoosting": Pipeline(
            [
                ("prep", ordinal),
                (
                    "model",
                    HistGradientBoostingClassifier(
                        max_iter=180,
                        learning_rate=0.08,
                        max_leaf_nodes=31,
                        l2_regularization=1.0,
                        class_weight="balanced",
                        random_state=seed,
                    ),
                ),
            ]
        ),
        "SGDClassifier": Pipeline(
            [
                ("prep", onehot),
                (
                    "model",
                    SGDClassifier(
                        loss="log_loss",
                        penalty="l2",
                        alpha=1e-5,
                        max_iter=100,
                        early_stopping=True,
                        validation_fraction=0.1,
                        class_weight="balanced",
                        random_state=seed,
                    ),
                ),
            ]
        ),
        "XGBoost": Pipeline(
            [("prep", ordinal), ("model", XGBSeverityClassifier(seed))]
        ),
        "Logistic Regression": Pipeline(
            [
                ("prep", onehot),
                (
                    "model",
                    LogisticRegression(
                        C=1.0,
                        max_iter=200,
                        class_weight="balanced",
                        solver="saga",
                    ),
                ),
            ]
        ),
        "Support Vector Machine": Pipeline(
            [
                ("prep", onehot),
                (
                    "model",
                    LinearSVC(
                        C=1.0,
                        class_weight="balanced",
                        max_iter=1000,
                        random_state=seed,
                    ),
                ),
            ]
        ),
    }


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    # Zero means "use every available row".  The old defaults were smoke-test
    # caps and could silently produce a sample-only benchmark.
    parser.add_argument("--train-sample", type=int, default=0)
    parser.add_argument("--validation-sample", type=int, default=0)
    parser.add_argument("--test-sample", type=int, default=0)
    parser.add_argument(
        "--validation-fraction", type=float, default=0.15,
        help="Used only when --validation-sample=0; fraction of chronological training rows.",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--data-path", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--stats-path", type=Path, default=DEFAULT_STATS_PATH)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    return parser.parse_args()


def binary_severity(y):
    """Map Severity 1--2 to 0 and Severity 3--4 to 1."""
    return (np.asarray(y, dtype=np.int8) >= 3).astype(np.int8)


def load_split(path, columns, split_name):
    """Read one parquet split at a time to keep the full run memory-bounded."""
    import pyarrow.dataset as ds
    dataset = ds.dataset(path, format="parquet")
    table = dataset.to_table(columns=columns, filter=ds.field("Split_Time") == split_name)
    return table.to_pandas()


def main():
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    feature_cols = list(
        dict.fromkeys(uc.feature_columns() + ["Start_Month", "Severity", "Split_Time"])
    )
    print(f"Loading {len(feature_cols)} columns from cleaned Parquet parts...", flush=True)
    stats = uc.load_imputation_stats(args.stats_path)
    raw = uc.load_clean(args.data_path, columns=feature_cols)
    train_raw = raw[raw["Split_Time"] == "train"].copy()
    test_raw = raw[raw["Split_Time"] == "test"].copy()
    if args.train_sample < 0 or args.validation_sample < 0 or args.test_sample < 0:
        raise ValueError("Sample sizes must be non-negative; use 0 for all rows.")
    if not 0 < args.validation_fraction < 1:
        raise ValueError("--validation-fraction must be between 0 and 1.")
    if args.train_sample > len(train_raw):
        raise ValueError(f"--train-sample exceeds available chronological training rows: {len(train_raw):,}")

    if args.train_sample:
        train_raw, _ = train_test_split(train_raw, train_size=args.train_sample,
                                        stratify=train_raw["Severity"], random_state=args.seed)
    validation_size = args.validation_sample or args.validation_fraction
    fit_raw, val_raw = train_test_split(train_raw, test_size=validation_size,
                                        stratify=train_raw["Severity"], random_state=args.seed)

    X_fit, y_fit_raw = uc.build_model_frame(fit_raw, stats)
    y_fit = binary_severity(y_fit_raw)
    validation_count, test_count = len(val_raw), len(test_raw)
    del raw, train_raw, fit_raw
    gc.collect()

    if args.test_sample > len(test_raw):
        raise ValueError(f"--test-sample exceeds available chronological test rows: {len(test_raw):,}")
    if args.test_sample:
        test_raw, _ = train_test_split(test_raw, train_size=args.test_sample,
                                       stratify=test_raw["Severity"], random_state=args.seed)
    print(
        f"Samples: fit={len(X_fit):,}, validation={validation_count:,}, "
        f"chronological_test={test_count:,}",
        flush=True,
    )

    model_names = list(build_models(X_fit, args.seed))
    validation_rows = []
    chronological_rows = []
    roc_rows = []
    for name in model_names:
        print(f"Training {name}...", flush=True)
        model = build_models(X_fit, args.seed)[name]
        start = time.perf_counter()
        model.fit(X_fit, y_fit)
        fit_seconds = time.perf_counter() - start

        X_val, y_val_raw = uc.build_model_frame(val_raw, stats)
        y_val = binary_severity(y_val_raw)
        val_pred = model.predict(X_val)
        val_scores = score_values(model, X_val)
        validation_rows.append(
            metric_row(name, "validation", y_val, val_pred, val_scores, fit_seconds)
        )
        roc_rows.extend(roc_curve_rows(name, "validation", y_val, val_scores))
        del X_val, y_val, y_val_raw, val_pred, val_scores
        gc.collect()

        X_test, y_test_raw = uc.build_model_frame(test_raw, stats)
        y_test = binary_severity(y_test_raw)
        test_pred = model.predict(X_test)
        test_scores = score_values(model, X_test)
        chronological_rows.append(
            metric_row(name, "chronological_test_from_fit", y_test, test_pred, test_scores, fit_seconds)
        )
        roc_rows.extend(roc_curve_rows(name, "chronological_test_from_fit", y_test, test_scores))
        del X_test, y_test, y_test_raw, model, test_pred, test_scores
        gc.collect()

    validation = pd.DataFrame(validation_rows).sort_values("macro_f1", ascending=False)
    chronological = pd.DataFrame(chronological_rows).sort_values("macro_f1", ascending=False)
    validation.to_csv(args.out_dir / "all_models_validation_metrics.csv", index=False)
    chronological.to_csv(args.out_dir / "all_models_chronological_metrics.csv", index=False)
    pd.DataFrame(roc_rows).to_csv(args.out_dir / "all_models_roc_curve_points.csv", index=False)

    best_name = str(validation.iloc[0]["model"])
    print(f"Best validation model by macro-F1: {best_name}", flush=True)

    # Follow the course workflow: refit only the selected model on all available
    # chronological-training sample rows, then test once on the future holdout.
    X_val, y_val_raw = uc.build_model_frame(val_raw, stats)
    X_test, y_test_raw = uc.build_model_frame(test_raw, stats)
    y_val = binary_severity(y_val_raw)
    y_test = binary_severity(y_test_raw)
    del val_raw, test_raw
    X_dev = pd.concat([X_fit, X_val], ignore_index=True)
    y_dev = np.concatenate([y_fit, y_val])
    gc.collect()
    best_model = build_models(X_dev, args.seed)[best_name]
    start = time.perf_counter()
    best_model.fit(X_dev, y_dev)
    refit_seconds = time.perf_counter() - start
    best_pred = best_model.predict(X_test)
    best_scores = score_values(best_model, X_test)
    best_row = metric_row(
        best_name, "chronological_test_refit", y_test, best_pred, best_scores, refit_seconds
    )
    selected_roc_rows = roc_curve_rows(
        best_name, "chronological_test_refit", y_test, best_scores
    )
    pd.DataFrame([best_row]).to_csv(args.out_dir / "selected_model_test_metrics.csv", index=False)
    pd.DataFrame(selected_roc_rows).to_csv(
        args.out_dir / "selected_model_roc_curve_points.csv", index=False
    )
    pd.DataFrame(
        confusion_matrix(y_test, best_pred, labels=LABELS),
        index=[f"true_{x}" for x in CLASS_NAMES],
        columns=[f"pred_{x}" for x in CLASS_NAMES],
    ).to_csv(args.out_dir / "selected_model_confusion_matrix.csv")
    pd.DataFrame(
        classification_report(
            y_test, best_pred, labels=LABELS, target_names=CLASS_NAMES,
            output_dict=True, zero_division=0
        )
    ).T.to_csv(args.out_dir / "selected_model_classification_report.csv")

    summary = {
        "seed": args.seed,
        "models": model_names,
        "feature_count": len(X_fit.columns),
        "features": list(X_fit.columns),
        "fit_sample": len(X_fit),
        "validation_sample": len(X_val),
        "development_sample": len(X_dev),
        "chronological_test_sample": len(X_test),
        "full_parquet_run": not any((args.train_sample, args.validation_sample, args.test_sample)),
        "data_path": str(args.data_path),
        "selection_metric": "macro_f1",
        "target_definition": {
            "less_severe": "original Severity 1 or 2 -> binary label 0",
            "more_severe": "original Severity 3 or 4 -> binary label 1",
        },
        "selected_model": best_name,
        "selected_model_test_metrics": best_row,
        "leakage_control": "onset-only features from build_model_frame; post-event columns excluded",
    }
    (args.out_dir / "all_models_run_summary.json").write_text(
        json.dumps(summary, indent=2, default=float)
    )

    print("\nValidation ranking:")
    print(validation[["model", "macro_f1", "balanced_accuracy", "accuracy", "roc_auc_macro_ovr"]].to_string(index=False))
    print("\nSelected-model chronological test:")
    print(pd.Series(best_row).to_string())


if __name__ == "__main__":
    main()
