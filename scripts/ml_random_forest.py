"""Industrial GPU Random Forest training with chronological CV and tuning.

Target:
    Original Severity 1--2 -> 0 (less severe)
    Original Severity 3--4 -> 1 (more severe)

The script:
    1. Uses the selected 12 onset-time features.
    2. Keeps the future chronological holdout untouched.
    3. Performs five expanding chronological validation folds.
    4. Runs randomized hyperparameter search.
    5. Runs a focused search around the best randomized configuration.
    6. Refits the selected GPU Random Forest on all chronological training rows.
    7. Evaluates once on the future holdout.

Run from the repository root:
    python scripts/rf_selected_features_tuning.py
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_squared_error,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import TimeSeriesSplit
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
LABELS = np.array([0, 1])
CLASS_NAMES = ["less_severe_1_2", "more_severe_3_4"]
DATA_PATH = Path("data/processed/us_accidents_clean")
STATS_PATH = Path("data/processed/imputation_stats.csv")
OUT_DIR = Path("results/rf_selected_features_tuning")

SELECTED_FEATURES = [
    "Road_Type",
    "Pressure(in)",
    "Temperature(F)",
    "Wind_Speed(mph)",
    "Humidity(%)",
    "Start_Hour",
    "State",
    "Wind_Direction",
    "Start_DayOfWeek",
    "Traffic_Signal",
    "Crossing",
    "Weather_Group",
]


def binary_severity(y):
    """Map original Severity 1--2 to 0 and 3--4 to 1."""
    return (np.asarray(y, dtype=np.int8) >= 3).astype(np.int8)


def to_numpy(value):
    """Convert NumPy, CuPy, or cuDF-like values to NumPy."""
    if hasattr(value, "to_numpy"):
        value = value.to_numpy()
    if hasattr(value, "get"):
        value = value.get()
    return np.asarray(value)


def make_model(params, seed):
    """Create one cuML Random Forest with a parameter dictionary."""
    return RandomForestClassifier(
        n_estimators=int(params["n_estimators"]),
        max_depth=int(params["max_depth"]),
        min_samples_leaf=int(params["min_samples_leaf"]),
        max_features=float(params["max_features"]),
        n_streams=4,
        random_state=seed,
    )


def evaluate_model(model, X, y):
    predictions = to_numpy(model.predict(X)).astype(np.int8)
    probabilities = to_numpy(model.predict_proba(X))[:, 1]
    return {
        "accuracy": accuracy_score(y, predictions),
        "balanced_accuracy": balanced_accuracy_score(y, predictions),
        "macro_f1": f1_score(y, predictions, average="macro"),
        "more_severe_recall": recall_score(y, predictions, pos_label=1, zero_division=0),
        "roc_auc": roc_auc_score(y, probabilities),
        "rmse": float(mean_squared_error(y, predictions) ** 0.5),
    }


def selection_key(row):
    """Primary metric plus safety-oriented tie breakers."""
    return (
        row["mean_macro_f1"],
        row["mean_balanced_accuracy"],
        row["mean_more_severe_recall"],
        row["mean_roc_auc"],
        -row["mean_rmse"],
    )


def run_cv(params, X, y, splitter, seed, stage):
    fold_rows = []
    for fold, (train_idx, valid_idx) in enumerate(splitter.split(X), start=1):
        model = make_model(params, seed + fold)
        start = time.perf_counter()
        model.fit(X[train_idx], cp.asarray(y[train_idx]))
        fit_seconds = time.perf_counter() - start
        metrics = evaluate_model(model, X[valid_idx], y[valid_idx])
        fold_rows.append(
            {
                "stage": stage,
                "fold": fold,
                **params,
                "fit_seconds": fit_seconds,
                **metrics,
            }
        )
        del model
        cp.get_default_memory_pool().free_all_blocks()

    fold_frame = pd.DataFrame(fold_rows)
    summary = {
        "stage": stage,
        **params,
        "folds": len(fold_frame),
        "mean_accuracy": fold_frame["accuracy"].mean(),
        "mean_balanced_accuracy": fold_frame["balanced_accuracy"].mean(),
        "mean_macro_f1": fold_frame["macro_f1"].mean(),
        "mean_more_severe_recall": fold_frame["more_severe_recall"].mean(),
        "mean_roc_auc": fold_frame["roc_auc"].mean(),
        "mean_rmse": fold_frame["rmse"].mean(),
        "mean_fit_seconds": fold_frame["fit_seconds"].mean(),
    }
    return fold_frame, summary


def randomized_parameters(seed, n_iter):
    rng = np.random.default_rng(seed)
    space = {
        "n_estimators": [50, 75, 100, 150, 200],
        "max_depth": [8, 12, 16, 20, 24],
        "min_samples_leaf": [1, 5, 10, 20],
        "max_features": [0.50, 0.75, 1.00],
    }
    candidates = []
    seen = set()
    while len(candidates) < n_iter:
        values = tuple(rng.choice(space[key]) for key in space)
        if values in seen:
            continue
        seen.add(values)
        candidates.append(dict(zip(space, values)))
    return candidates


def focused_parameters(best):
    candidates = [
        {
            "n_estimators": best["n_estimators"],
            "max_depth": best["max_depth"],
            "min_samples_leaf": best["min_samples_leaf"],
            "max_features": best["max_features"],
        },
        {
            **best,
            "n_estimators": min(250, best["n_estimators"] + 50),
        },
        {
            **best,
            "max_depth": min(28, best["max_depth"] + 4),
        },
        {
            **best,
            "min_samples_leaf": max(1, best["min_samples_leaf"] // 2),
        },
        {
            **best,
            "max_features": min(1.0, best["max_features"] + 0.25),
        },
    ]
    unique = []
    seen = set()
    for candidate in candidates:
        key = tuple(candidate.values())
        if key not in seen:
            unique.append(candidate)
            seen.add(key)
    return unique


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-path", type=Path, default=DATA_PATH)
    parser.add_argument("--stats-path", type=Path, default=STATS_PATH)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--cv-folds", type=int, default=5)
    parser.add_argument("--random-iterations", type=int, default=10)
    parser.add_argument("--seed", type=int, default=SEED)
    return parser.parse_args()


def main():
    args = parse_args()
    if cp is None or RandomForestClassifier is None:
        raise SystemExit("This script requires RAPIDS cuML and CuPy for GPU training.")
    if args.cv_folds < 2 or args.random_iterations < 1:
        raise ValueError("cv-folds must be at least 2 and random-iterations must be positive.")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    columns = list(
        dict.fromkeys(SELECTED_FEATURES + ["Start_Month", "Severity", "Split_Time", "Start_Time"])
    )
    print("Loading selected features from cleaned parquet parts...", flush=True)
    raw = uc.load_clean(args.data_path, columns=columns)
    raw = raw.sort_values("Start_Time").reset_index(drop=True)
    train_raw = raw[raw["Split_Time"] == "train"].copy()
    test_raw = raw[raw["Split_Time"] == "test"].copy()
    stats = uc.load_imputation_stats(args.stats_path)

    X_train, y_train_raw = uc.build_model_frame(train_raw, stats)
    X_test, y_test_raw = uc.build_model_frame(test_raw, stats)
    X_train = X_train[SELECTED_FEATURES]
    X_test = X_test[SELECTED_FEATURES]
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
    X_train_encoded = preprocessor.fit_transform(X_train).astype(np.float32, copy=False)
    X_test_encoded = preprocessor.transform(X_test).astype(np.float32, copy=False)
    feature_names = [name.split("__", 1)[-1] for name in preprocessor.get_feature_names_out()]
    X_gpu = cp.asarray(X_train_encoded)
    X_test_gpu = cp.asarray(X_test_encoded)

    splitter = TimeSeriesSplit(n_splits=args.cv_folds)
    all_fold_rows = []
    all_summaries = []

    print(f"Running randomized search: {args.random_iterations} configurations...", flush=True)
    random_candidates = randomized_parameters(args.seed, args.random_iterations)
    for number, params in enumerate(random_candidates, start=1):
        print(f"Random search {number}/{len(random_candidates)}: {params}", flush=True)
        folds, summary = run_cv(params, X_gpu, y_train, splitter, args.seed, "randomized")
        all_fold_rows.append(folds)
        all_summaries.append(summary)

    random_summary = max(all_summaries, key=selection_key)
    random_best = {key: random_summary[key] for key in random_candidates[0]}

    print(f"Best randomized configuration: {random_best}", flush=True)
    focused_candidates = focused_parameters(random_best)
    for number, params in enumerate(focused_candidates, start=1):
        print(f"Focused search {number}/{len(focused_candidates)}: {params}", flush=True)
        folds, summary = run_cv(params, X_gpu, y_train, splitter, args.seed, "focused")
        all_fold_rows.append(folds)
        all_summaries.append(summary)

    search_summary = pd.DataFrame(all_summaries)
    best_summary = max(all_summaries, key=selection_key)
    best_params = {
        key: best_summary[key]
        for key in ["n_estimators", "max_depth", "min_samples_leaf", "max_features"]
    }
    pd.concat(all_fold_rows, ignore_index=True).to_csv(
        args.out_dir / "hyperparameter_fold_results.csv", index=False
    )
    search_summary.sort_values(
        ["mean_macro_f1", "mean_balanced_accuracy", "mean_roc_auc"],
        ascending=[False, False, False],
    ).to_csv(args.out_dir / "hyperparameter_search_results.csv", index=False)

    print(f"Refitting best configuration on all chronological training rows: {best_params}", flush=True)
    start = time.perf_counter()
    final_model = make_model(best_params, args.seed)
    final_model.fit(X_gpu, cp.asarray(y_train))
    fit_seconds = time.perf_counter() - start
    final_metrics = evaluate_model(final_model, X_test_gpu, y_test)
    final_metrics.update(
        {
            "model": "GPU Random Forest",
            "target": "Severity 1-2 versus Severity 3-4",
            "train_rows": len(y_train),
            "chronological_test_rows": len(y_test),
            "fit_seconds": fit_seconds,
            "cv_folds": args.cv_folds,
            "selected_features": SELECTED_FEATURES,
            "best_params": best_params,
        }
    )
    (args.out_dir / "best_model_metrics.json").write_text(
        json.dumps(final_metrics, indent=2, default=float)
    )
    (args.out_dir / "best_model_params.json").write_text(
        json.dumps(best_params, indent=2, default=float)
    )

    predictions = to_numpy(final_model.predict(X_test_gpu)).astype(np.int8)
    probabilities = to_numpy(final_model.predict_proba(X_test_gpu))[:, 1]
    pd.DataFrame(
        confusion_matrix(y_test, predictions, labels=LABELS),
        index=[f"true_{name}" for name in CLASS_NAMES],
        columns=[f"pred_{name}" for name in CLASS_NAMES],
    ).to_csv(args.out_dir / "confusion_matrix.csv")
    pd.DataFrame(
        classification_report(
            y_test,
            predictions,
            labels=LABELS,
            target_names=CLASS_NAMES,
            output_dict=True,
            zero_division=0,
        )
    ).T.to_csv(args.out_dir / "classification_report.csv")

    fpr, tpr, thresholds = roc_curve(y_test, probabilities)
    pd.DataFrame(
        {"positive_class": "more_severe_3_4", "fpr": fpr, "tpr": tpr, "threshold": thresholds}
    ).to_csv(args.out_dir / "roc_curve_points.csv", index=False)

    importance = pd.DataFrame(
        {
            "feature": feature_names,
            "importance": to_numpy(final_model.feature_importances_),
        }
    ).sort_values("importance", ascending=False, ignore_index=True)
    importance["importance_percent"] = importance["importance"] * 100
    importance["cumulative_importance"] = importance["importance"].cumsum()
    importance["cumulative_importance_percent"] = importance["cumulative_importance"] * 100
    importance["rank"] = np.arange(1, len(importance) + 1)
    importance.to_csv(args.out_dir / "final_feature_importance.csv", index=False)

    with open(args.out_dir / "best_random_forest_model.pkl", "wb") as file:
        pickle.dump(final_model, file)

    print("\nSelected parameters:")
    print(best_params)
    print("\nFuture chronological test metrics:")
    print(pd.Series(final_metrics).to_string())


if __name__ == "__main__":
    main()
