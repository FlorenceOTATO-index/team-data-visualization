"""GPU Random Forest feature importance using a stratified 10% sample.

Target:
    Original Severity 1--2 -> 0 (less severe)
    Original Severity 3--4 -> 1 (more severe)

The complete cleaned parquet relation is read, then exactly 10% of each
chronological partition is sampled with binary-target stratification. The
Random Forest is trained with RAPIDS cuML on the GPU.

Run from the repository root:
    python scripts/rf_feature_importance.py
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OrdinalEncoder

try:
    import cupy as cp
    from cuml.ensemble import RandomForestClassifier
except ImportError:
    cp = None
    RandomForestClassifier = None

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "cleaning"))
import us_accidents_cleaning as uc  # noqa: E402


SEED = 230
SAMPLE_FRACTION = 0.10
DATA_PATH = Path("data/processed/us_accidents_clean")
STATS_PATH = Path("data/processed/imputation_stats.csv")
OUT_DIR = Path("results/rf_feature_importance")


def binary_severity(y):
    """Map original Severity 1--2 to 0 and 3--4 to 1."""
    return (np.asarray(y, dtype=np.int8) >= 3).astype(np.int8)


def to_numpy(value):
    """Convert NumPy, CuPy, or cuDF-like values to a NumPy array."""
    if hasattr(value, "to_numpy"):
        value = value.to_numpy()
    if hasattr(value, "get"):
        value = value.get()
    return np.asarray(value)


def stratified_tenth(frame, seed):
    """Take exactly 10% of a partition while preserving binary target shares."""
    sample_size = max(2, int(len(frame) * SAMPLE_FRACTION))
    labels = binary_severity(frame["Severity"])
    sampled, _ = train_test_split(
        frame,
        train_size=sample_size,
        stratify=labels,
        random_state=seed,
    )
    return sampled


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-path", type=Path, default=DATA_PATH)
    parser.add_argument("--stats-path", type=Path, default=STATS_PATH)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--n-estimators", type=int, default=40)
    parser.add_argument("--max-depth", type=int, default=16)
    parser.add_argument("--min-samples-leaf", type=int, default=5)
    parser.add_argument("--seed", type=int, default=SEED)
    return parser.parse_args()


def main():
    args = parse_args()
    if cp is None or RandomForestClassifier is None:
        raise SystemExit(
            "GPU support requires RAPIDS cuML and CuPy. Install a compatible "
            "RAPIDS environment before running this script."
        )
    if args.n_estimators < 1 or args.max_depth < 1 or args.min_samples_leaf < 1:
        raise ValueError("n_estimators, max_depth, and min_samples_leaf must be positive.")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    columns = list(
        dict.fromkeys(uc.feature_columns() + ["Start_Month", "Severity", "Split_Time"])
    )
    print(f"Loading {len(columns)} columns from all parquet parts...", flush=True)
    raw = uc.load_clean(args.data_path, columns=columns)
    train_raw = raw[raw["Split_Time"] == "train"].copy()
    test_raw = raw[raw["Split_Time"] == "test"].copy()
    train_raw = stratified_tenth(train_raw, args.seed)
    test_raw = stratified_tenth(test_raw, args.seed)
    stats = uc.load_imputation_stats(args.stats_path)

    X_train, y_train_raw = uc.build_model_frame(train_raw, stats)
    X_test, y_test_raw = uc.build_model_frame(test_raw, stats)
    y_train = binary_severity(y_train_raw)
    y_test = binary_severity(y_test_raw)
    del raw, train_raw, test_raw, y_train_raw, y_test_raw

    categorical = X_train.select_dtypes(
        include=["category", "object", "string"]
    ).columns.tolist()
    numeric = [column for column in X_train.columns if column not in categorical]
    preprocessor = ColumnTransformer(
        [
            ("num", "passthrough", numeric),
            (
                "cat",
                OrdinalEncoder(
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                    dtype=np.float32,
                ),
                categorical,
            ),
        ],
        remainder="drop",
    )

    print(
        f"GPU Random Forest: train={len(X_train):,}, test={len(X_test):,}, "
        f"trees={args.n_estimators}, max_depth={args.max_depth}",
        flush=True,
    )
    start = time.perf_counter()
    X_train_encoded = preprocessor.fit_transform(X_train).astype(np.float32, copy=False)
    X_test_encoded = preprocessor.transform(X_test).astype(np.float32, copy=False)
    feature_names = list(preprocessor.get_feature_names_out())

    model = RandomForestClassifier(
        n_estimators=args.n_estimators,
        max_depth=args.max_depth,
        min_samples_leaf=args.min_samples_leaf,
        max_features=1.0,
        n_streams=4,
        random_state=args.seed,
    )
    model.fit(cp.asarray(X_train_encoded), cp.asarray(y_train))
    fit_seconds = time.perf_counter() - start

    predictions = to_numpy(model.predict(cp.asarray(X_test_encoded))).astype(np.int8)
    probability_values = to_numpy(model.predict_proba(cp.asarray(X_test_encoded)))
    probabilities = probability_values[:, 1]
    metrics = {
        "model": "GPU Random Forest",
        "target": "Severity 1-2 versus Severity 3-4",
        "sample_fraction_per_split": SAMPLE_FRACTION,
        "train_rows": len(X_train),
        "test_rows": len(X_test),
        "fit_seconds": fit_seconds,
        "accuracy": accuracy_score(y_test, predictions),
        "balanced_accuracy": balanced_accuracy_score(y_test, predictions),
        "macro_f1": f1_score(y_test, predictions, average="macro"),
        "roc_auc_more_severe": roc_auc_score(y_test, probabilities),
    }

    importances = to_numpy(model.feature_importances_)
    importance = pd.DataFrame(
        {
            "feature": [name.split("__", 1)[-1] for name in feature_names],
            "importance": importances,
        }
    ).sort_values("importance", ascending=False, ignore_index=True)
    importance["importance_percent"] = importance["importance"] * 100
    importance["rank"] = np.arange(1, len(importance) + 1)
    importance.to_csv(args.out_dir / "random_forest_feature_importance.csv", index=False)
    (args.out_dir / "random_forest_feature_importance_metrics.json").write_text(
        json.dumps(metrics, indent=2, default=float)
    )

    print("\nTop 15 features:")
    print(importance.head(15).to_string(index=False))
    print("\nTest metrics:")
    print(pd.Series(metrics).to_string())


if __name__ == "__main__":
    main()
