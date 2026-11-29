"""Train Random Forest on the complete parquet training partition and export
binary Severity feature importance.

Target:
    Severity 1--2 -> 0 (less severe)
    Severity 3--4 -> 1 (more severe)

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
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.preprocessing import OrdinalEncoder

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "cleaning"))
import us_accidents_cleaning as uc  # noqa: E402


SEED = 230
LABELS = np.array([0, 1])
DATA_PATH = Path("data/processed/us_accidents_clean")
STATS_PATH = Path("data/processed/imputation_stats.csv")
OUT_DIR = Path("results/rf_feature_importance")


def binary_severity(y):
    """Map original Severity 1--2 to 0 and 3--4 to 1."""
    return (np.asarray(y, dtype=np.int8) >= 3).astype(np.int8)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-path", type=Path, default=DATA_PATH)
    parser.add_argument("--stats-path", type=Path, default=STATS_PATH)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--n-estimators", type=int, default=100)
    parser.add_argument("--max-depth", type=int, default=None)
    parser.add_argument("--seed", type=int, default=SEED)
    return parser.parse_args()


def main():
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    columns = list(dict.fromkeys(uc.feature_columns() + ["Start_Month", "Severity", "Split_Time"]))
    print(f"Loading {len(columns)} columns from all parquet parts...", flush=True)
    raw = uc.load_clean(args.data_path, columns=columns)
    train_raw = raw[raw["Split_Time"] == "train"].copy()
    test_raw = raw[raw["Split_Time"] == "test"].copy()
    stats = uc.load_imputation_stats(args.stats_path)

    X_train, y_train_raw = uc.build_model_frame(train_raw, stats)
    X_test, y_test_raw = uc.build_model_frame(test_raw, stats)
    y_train = binary_severity(y_train_raw)
    y_test = binary_severity(y_test_raw)
    del raw, train_raw, test_raw, y_train_raw, y_test_raw

    categorical = X_train.select_dtypes(include=["category", "object", "string"]).columns.tolist()
    numeric = [column for column in X_train.columns if column not in categorical]
    preprocessor = ColumnTransformer(
        [
            ("num", "passthrough", numeric),
            (
                "cat",
                OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1, dtype=np.float32),
                categorical,
            ),
        ],
        remainder="drop",
    )

    print(f"Training rows: {len(X_train):,}; test rows: {len(X_test):,}", flush=True)
    start = time.perf_counter()
    X_train_encoded = preprocessor.fit_transform(X_train).astype(np.float32, copy=False)
    X_test_encoded = preprocessor.transform(X_test).astype(np.float32, copy=False)
    feature_names = list(preprocessor.get_feature_names_out())

    model = RandomForestClassifier(
        n_estimators=args.n_estimators,
        max_depth=args.max_depth,
        min_samples_leaf=3,
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=args.seed,
    )
    model.fit(X_train_encoded, y_train)
    fit_seconds = time.perf_counter() - start

    predictions = model.predict(X_test_encoded)
    probabilities = model.predict_proba(X_test_encoded)[:, 1]
    metrics = {
        "model": "Random Forest",
        "target": "Severity 1-2 versus Severity 3-4",
        "train_rows": len(X_train),
        "test_rows": len(X_test),
        "fit_seconds": fit_seconds,
        "accuracy": accuracy_score(y_test, predictions),
        "balanced_accuracy": balanced_accuracy_score(y_test, predictions),
        "macro_f1": f1_score(y_test, predictions, average="macro"),
        "roc_auc_more_severe": roc_auc_score(y_test, probabilities),
    }

    importance = pd.DataFrame(
        {
            "feature": [name.split("__", 1)[-1] for name in feature_names],
            "importance": model.feature_importances_,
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
