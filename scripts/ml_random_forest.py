"""GPU Random Forest tuning with chronological CV (binary severity target).

Target:
    Original Severity 1--2 -> 0 (less severe)
    Original Severity 3--4 -> 1 (more severe)

The script:
    1. Loads the 12 selected onset-time features one parquet part at a time, so host
       memory stays low (free Colab has 12.7 GB).
    2. Keeps the future chronological holdout untouched until the end.
    3. Runs five expanding chronological validation folds on the training period.
    4. Runs a randomized search, then a focused search around the best configuration.
    5. Refits the best configuration on all training rows and evaluates it once on the
       holdout, next to an untuned reference forest (cuML defaults) on the same data.

Resume: every finished fold is appended to `fold_progress.jsonl` in --out-dir, and
running the same command again continues from there. A fold that was started twice and
never finished (the process was killed, for example out of memory) marks its
configuration as failed; the search continues without it and the failure is reported.

Run from the repository root on one GPU:
    python scripts/ml_random_forest.py --out-dir <folder>
"""

from __future__ import annotations

import argparse
import gc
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
MAX_ATTEMPTS = 2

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
PARAM_NAMES = ["n_estimators", "max_depth", "min_samples_leaf", "max_features"]
METRIC_NAMES = ["accuracy", "balanced_accuracy", "macro_f1", "more_severe_recall", "roc_auc", "rmse"]
# cuML RandomForestClassifier defaults: the "before tuning" reference.
UNTUNED_PARAMS = {"n_estimators": 100, "max_depth": 16, "min_samples_leaf": 1, "max_features": "sqrt"}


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


def free_gpu():
    gc.collect()
    cp.get_default_memory_pool().free_all_blocks()


def load_frame(data_path, stats):
    """Selected features, binary label and split for every row, built part by part.

    build_model_frame works row by row (imputation uses the train-fitted stats file), so
    building it per part gives the same values as on the full table at a fraction of the
    memory. Rows keep the order of the parts, as uc.load_clean would return them.
    """
    columns = list(
        dict.fromkeys(uc.feature_columns() + ["Start_Month", "Severity", "Split_Time", "Start_Time"])
    )
    parts = []
    for path in sorted(Path(data_path).glob("part_*.parquet")):
        raw = uc._load_parts([path], columns)
        X, y = uc.build_model_frame(raw, stats)
        part = X[SELECTED_FEATURES].copy()
        part["y"] = binary_severity(y)
        part["Split_Time"] = raw["Split_Time"].astype(str).to_numpy()
        part["Start_Time"] = raw["Start_Time"].to_numpy()
        parts.append(part)
        del raw, X, y
    if not parts:
        raise SystemExit(f"No part_*.parquet files in {data_path}")
    # Categories differ between parts, so categorical columns become object columns here;
    # the ordinal encoder below sorts the values either way.
    frame = pd.concat(parts, ignore_index=True)
    del parts
    gc.collect()
    return frame.sort_values("Start_Time").reset_index(drop=True)


def make_model(params, seed):
    """Create one cuML Random Forest with a parameter dictionary."""
    max_features = params["max_features"]
    return RandomForestClassifier(
        n_estimators=int(params["n_estimators"]),
        max_depth=int(params["max_depth"]),
        min_samples_leaf=int(params["min_samples_leaf"]),
        max_features=max_features if isinstance(max_features, str) else float(max_features),
        n_streams=4,
        random_state=seed,
    )


def evaluate_model(model, X, y):
    """Metrics and more-severe probabilities; the label is probability > 0.5."""
    probabilities = to_numpy(model.predict_proba(X))[:, 1]
    predictions = (probabilities > 0.5).astype(np.int8)
    metrics = {
        "accuracy": accuracy_score(y, predictions),
        "balanced_accuracy": balanced_accuracy_score(y, predictions),
        "macro_f1": f1_score(y, predictions, average="macro"),
        "more_severe_recall": recall_score(y, predictions, pos_label=1, zero_division=0),
        "roc_auc": roc_auc_score(y, probabilities),
        "rmse": float(mean_squared_error(y, predictions) ** 0.5),
    }
    return metrics, predictions, probabilities


def selection_key(row):
    """Primary metric plus safety-oriented tie breakers."""
    return (
        row["mean_macro_f1"],
        row["mean_balanced_accuracy"],
        row["mean_more_severe_recall"],
        row["mean_roc_auc"],
        -row["mean_rmse"],
    )


def fold_key(params, fold):
    return tuple(float(params[name]) for name in PARAM_NAMES) + (int(fold),)


def read_progress(path):
    """Finished folds by key, and how often each fold was started."""
    done, attempts = {}, {}
    if path.exists():
        for line in path.read_text().splitlines():
            row = json.loads(line)
            key = fold_key(row, row["fold"])
            if row["status"] == "done":
                done[key] = row
            else:
                attempts[key] = attempts.get(key, 0) + 1
    return done, attempts


def log_progress(path, row):
    with path.open("a") as file:
        file.write(json.dumps(row, default=float) + "\n")


def run_cv(params, X, y_gpu, y, folds, seed, progress, done, attempts):
    """Cross-validate one configuration; returns its fold rows, or None if it failed."""
    rows = []
    for fold, (train, valid) in enumerate(folds, start=1):
        key = fold_key(params, fold)
        if key in done:
            rows.append(done[key])
            continue
        if attempts.get(key, 0) >= MAX_ATTEMPTS:
            print(f"  fold {fold} was killed {MAX_ATTEMPTS} times: configuration failed", flush=True)
            return None
        log_progress(progress, {"status": "started", "fold": fold, **params})
        model = make_model(params, seed + fold)
        start = time.perf_counter()
        model.fit(X[train], y_gpu[train])
        fit_seconds = time.perf_counter() - start
        metrics, _, _ = evaluate_model(model, X[valid], y[valid])
        del model
        free_gpu()
        row = {"status": "done", "fold": fold, **params, "fit_seconds": fit_seconds, **metrics}
        log_progress(progress, row)
        done[key] = row
        rows.append(row)
        print(f"  fold {fold}: macro-F1 {metrics['macro_f1']:.4f}, fit {fit_seconds:.0f} s", flush=True)
    return rows


def summarize(rows, stage):
    frame = pd.DataFrame(rows)
    return {
        "stage": stage,
        **{name: rows[0][name] for name in PARAM_NAMES},
        "folds": len(frame),
        **{f"mean_{name}": frame[name].mean() for name in METRIC_NAMES},
        "mean_fit_seconds": frame["fit_seconds"].mean(),
    }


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
        candidates.append({key: value.item() for key, value in zip(space, values)})
    return candidates


def focused_parameters(best):
    candidates = [
        dict(best),
        {**best, "n_estimators": min(250, best["n_estimators"] + 50)},
        {**best, "max_depth": min(28, best["max_depth"] + 4)},
        {**best, "min_samples_leaf": max(1, best["min_samples_leaf"] // 2)},
        {**best, "max_features": min(1.0, best["max_features"] + 0.25)},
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
    progress = args.out_dir / "fold_progress.jsonl"
    run_start = time.perf_counter()

    print("Loading the selected features part by part...", flush=True)
    frame = load_frame(args.data_path, uc.load_imputation_stats(args.stats_path))
    is_train = (frame["Split_Time"] == "train").to_numpy()
    is_test = (frame["Split_Time"] == "test").to_numpy()
    X_train = frame.loc[is_train, SELECTED_FEATURES]
    X_test = frame.loc[is_test, SELECTED_FEATURES]
    y_train = frame.loc[is_train, "y"].to_numpy(np.int8)
    y_test = frame.loc[is_test, "y"].to_numpy(np.int8)
    del frame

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
    # Features and labels go to the GPU once. Expanding time-series folds are contiguous
    # row ranges, so each fold is a slice of the same GPU arrays.
    X_gpu = cp.asarray(preprocessor.fit_transform(X_train).astype(np.float32, copy=False))
    X_test_gpu = cp.asarray(preprocessor.transform(X_test).astype(np.float32, copy=False))
    feature_names = [name.split("__", 1)[-1] for name in preprocessor.get_feature_names_out()]
    del X_train, X_test
    gc.collect()
    y_gpu = cp.asarray(y_train, dtype=cp.int32)
    folds = [
        (slice(int(train[0]), int(train[-1]) + 1), slice(int(valid[0]), int(valid[-1]) + 1))
        for train, valid in TimeSeriesSplit(n_splits=args.cv_folds).split(y_train)
    ]
    print(
        f"Data ready in {time.perf_counter() - run_start:.0f} s: "
        f"{len(y_train):,} training rows, {len(y_test):,} holdout rows.",
        flush=True,
    )

    done, attempts = read_progress(progress)
    fold_rows, summaries, failed = [], [], []

    def search(candidates, stage):
        for number, params in enumerate(candidates, start=1):
            print(f"{stage.capitalize()} search {number}/{len(candidates)}: {params}", flush=True)
            rows = run_cv(params, X_gpu, y_gpu, y_train, folds, args.seed, progress, done, attempts)
            if rows is None:
                failed.append({"stage": stage, **params})
                continue
            fold_rows.extend({**row, "stage": stage} for row in rows)
            summaries.append(summarize(rows, stage))

    search(randomized_parameters(args.seed, args.random_iterations), "randomized")
    if not summaries:
        raise SystemExit("Every randomized configuration failed.")
    random_best = max(summaries, key=selection_key)
    random_best = {name: random_best[name] for name in PARAM_NAMES}
    print(f"Best randomized configuration: {random_best}", flush=True)
    search(focused_parameters(random_best), "focused")

    best_summary = max(summaries, key=selection_key)
    best_params = {name: best_summary[name] for name in PARAM_NAMES}
    pd.DataFrame(fold_rows).drop(columns="status").to_csv(
        args.out_dir / "hyperparameter_fold_results.csv", index=False
    )
    pd.DataFrame(summaries).sort_values(
        ["mean_macro_f1", "mean_balanced_accuracy", "mean_roc_auc"],
        ascending=[False, False, False],
    ).to_csv(args.out_dir / "hyperparameter_search_results.csv", index=False)
    (args.out_dir / "failed_configurations.json").write_text(json.dumps(failed, indent=2))

    def fit_on_all_training_rows(params):
        model = make_model(params, args.seed)
        start = time.perf_counter()
        model.fit(X_gpu, y_gpu)
        fit_seconds = time.perf_counter() - start
        metrics, predictions, probabilities = evaluate_model(model, X_test_gpu, y_test)
        metrics.update(
            {
                "model": "GPU Random Forest",
                "target": "Severity 1-2 versus Severity 3-4",
                "train_rows": len(y_train),
                "chronological_test_rows": len(y_test),
                "fit_seconds": fit_seconds,
                "cv_folds": args.cv_folds,
                "selected_features": SELECTED_FEATURES,
                "params": params,
            }
        )
        return model, metrics, predictions, probabilities

    print(f"Refitting the best configuration on all training rows: {best_params}", flush=True)
    final_model, final_metrics, predictions, probabilities = fit_on_all_training_rows(best_params)
    final_metrics["best_params"] = final_metrics.pop("params")
    (args.out_dir / "best_model_metrics.json").write_text(json.dumps(final_metrics, indent=2, default=float))
    (args.out_dir / "best_model_params.json").write_text(json.dumps(best_params, indent=2, default=float))
    pd.DataFrame(
        confusion_matrix(y_test, predictions, labels=LABELS),
        index=[f"true_{name}" for name in CLASS_NAMES],
        columns=[f"pred_{name}" for name in CLASS_NAMES],
    ).to_csv(args.out_dir / "confusion_matrix.csv")
    pd.DataFrame(
        classification_report(
            y_test, predictions, labels=LABELS, target_names=CLASS_NAMES, output_dict=True, zero_division=0
        )
    ).T.to_csv(args.out_dir / "classification_report.csv")
    fpr, tpr, thresholds = roc_curve(y_test, probabilities)
    pd.DataFrame(
        {"positive_class": "more_severe_3_4", "fpr": fpr, "tpr": tpr, "threshold": thresholds}
    ).to_csv(args.out_dir / "roc_curve_points.csv", index=False)

    importance = pd.DataFrame(
        {"feature": feature_names, "importance": to_numpy(final_model.feature_importances_)}
    ).sort_values("importance", ascending=False, ignore_index=True)
    importance["importance_percent"] = importance["importance"] * 100
    importance["cumulative_importance"] = importance["importance"].cumsum()
    importance["cumulative_importance_percent"] = importance["cumulative_importance"] * 100
    importance["rank"] = np.arange(1, len(importance) + 1)
    importance.to_csv(args.out_dir / "final_feature_importance.csv", index=False)
    with open(args.out_dir / "best_random_forest_model.pkl", "wb") as file:
        pickle.dump(final_model, file)
    del final_model
    free_gpu()

    print(f"Fitting the untuned reference on all training rows: {UNTUNED_PARAMS}", flush=True)
    untuned_model, untuned_metrics, untuned_predictions, _ = fit_on_all_training_rows(UNTUNED_PARAMS)
    (args.out_dir / "untuned_model_metrics.json").write_text(json.dumps(untuned_metrics, indent=2, default=float))
    pd.DataFrame(
        confusion_matrix(y_test, untuned_predictions, labels=LABELS),
        index=[f"true_{name}" for name in CLASS_NAMES],
        columns=[f"pred_{name}" for name in CLASS_NAMES],
    ).to_csv(args.out_dir / "untuned_confusion_matrix.csv")
    del untuned_model

    print(f"\nSelected parameters: {best_params}")
    print(f"Failed configurations: {len(failed)}")
    print("\nFuture chronological test metrics (tuned vs untuned):")
    print(pd.DataFrame({"tuned": final_metrics, "untuned": untuned_metrics}).loc[METRIC_NAMES].to_string())
    print(f"\nTotal time: {time.perf_counter() - run_start:.0f} s")


if __name__ == "__main__":
    main()
