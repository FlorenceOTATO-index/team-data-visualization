"""Industrial-style benchmark and model-selection report.

This script does not retrain models. It consumes the standardized outputs from
``scripts/ml_baseline_pipeline.py`` and creates one auditable comparison,
ranking, generalization-gap table, and selection decision.

Run from the repository root after the six-model pipeline:

    python scripts/ml_model_benchmark.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


DEFAULT_RESULTS = Path("results/ml_baseline")
EXPECTED_MODELS = {
    "Random Forest",
    "HistGradientBoosting",
    "SGDClassifier",
    "XGBoost",
    "Logistic Regression",
    "Support Vector Machine",
}
HIGHER_IS_BETTER = {
    "accuracy": True,
    "balanced_accuracy": True,
    "macro_f1": True,
    "weighted_f1": True,
    "roc_auc_macro_ovr": True,
    "log_loss": False,
    "hard_label_rmse": False,
    "expected_severity_rmse": False,
}


def scale_higher_is_better(series: pd.Series) -> pd.Series:
    """Min-max scale a metric; constant metrics receive a neutral score."""
    low, high = series.min(), series.max()
    if pd.isna(low) or pd.isna(high) or high == low:
        return pd.Series(0.5, index=series.index)
    return (series - low) / (high - low)


def add_benchmark_score(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    # Selection emphasizes minority-class performance and ranking quality.
    # Accuracy and RMSE are secondary because the binary target can still be imbalanced.
    components = {
        "macro_f1": (0.30, True),
        "balanced_accuracy": (0.25, True),
        "roc_auc_macro_ovr": (0.20, True),
        "expected_severity_rmse": (0.10, False),
        "hard_label_rmse": (0.05, False),
        "accuracy": (0.05, True),
        "weighted_f1": (0.05, True),
    }
    score = pd.Series(0.0, index=frame.index)
    for metric, (weight, higher_is_better) in components.items():
        values = frame[metric].astype(float)
        scaled = scale_higher_is_better(values)
        if not higher_is_better:
            scaled = 1.0 - scaled
        frame[f"normalized_{metric}"] = scaled
        score += weight * scaled
        frame[f"rank_{metric}"] = values.rank(ascending=not higher_is_better, method="min")
    frame["benchmark_score"] = score
    frame["benchmark_rank"] = frame["benchmark_score"].rank(
        ascending=False, method="min"
    ).astype(int)
    return frame.sort_values(["benchmark_rank", "model"])


def validate_inputs(validation: pd.DataFrame, chronological: pd.DataFrame):
    required = {
        "model",
        "accuracy",
        "balanced_accuracy",
        "macro_f1",
        "weighted_f1",
        "hard_label_rmse",
        "expected_severity_rmse",
        "roc_auc_macro_ovr",
    }
    missing = required - set(validation.columns)
    missing |= required - set(chronological.columns)
    if missing:
        raise ValueError(
            "The baseline pipeline outputs are missing new benchmark metrics: "
            + ", ".join(sorted(missing))
            + ". Rerun scripts/ml_baseline_pipeline.py first."
        )
    models = set(validation["model"]) | set(chronological["model"])
    missing_models = EXPECTED_MODELS - models
    if missing_models:
        raise ValueError(f"Missing expected models: {sorted(missing_models)}")


def main():
    parser = __import__("argparse").ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS)
    args = parser.parse_args()
    out = args.results_dir

    validation = pd.read_csv(out / "all_models_validation_metrics.csv")
    chronological = pd.read_csv(out / "all_models_chronological_metrics.csv")
    validate_inputs(validation, chronological)

    validation_ranked = add_benchmark_score(validation)
    validation_ranked.to_csv(out / "benchmark_validation_ranking.csv", index=False)

    test_columns = [
        "model",
        "accuracy",
        "balanced_accuracy",
        "macro_f1",
        "weighted_f1",
        "hard_label_rmse",
        "expected_severity_rmse",
        "log_loss",
        "roc_auc_macro_ovr",
        "seconds",
    ]
    test_view = chronological[[c for c in test_columns if c in chronological.columns]].copy()
    test_view = test_view.sort_values("macro_f1", ascending=False)

    selected_name = str(validation_ranked.iloc[0]["model"])
    validation_best = validation_ranked.iloc[0]
    selected_test = chronological[chronological["model"] == selected_name].iloc[0]
    final_test_path = out / "selected_model_test_metrics.csv"
    if final_test_path.exists():
        final_test = pd.read_csv(final_test_path)
        if not final_test.empty and final_test.iloc[0]["model"] == selected_name:
            selected_test = final_test.iloc[0]

    comparison = validation_ranked[
        ["model", "benchmark_rank", "benchmark_score", "accuracy",
         "balanced_accuracy", "macro_f1", "weighted_f1",
         "hard_label_rmse", "expected_severity_rmse",
         "log_loss", "roc_auc_macro_ovr", "seconds"]
    ].copy()
    test_lookup = chronological.set_index("model")
    # Add every available test metric and an explicit validation-to-future gap.
    for metric in HIGHER_IS_BETTER:
        if metric in validation_ranked and metric in test_lookup:
            comparison[f"chronological_{metric}"] = comparison["model"].map(test_lookup[metric])
            comparison[f"generalization_gap_{metric}"] = (
                comparison[metric] - comparison[f"chronological_{metric}"]
            )
    comparison.to_csv(out / "industrial_model_comparison.csv", index=False)
    test_view.to_csv(out / "industrial_chronological_test_comparison.csv", index=False)

    decision = {
        "selected_model": selected_name,
        "selection_rule": (
            "Highest weighted validation benchmark score; final chronological test "
            "is diagnostic only and is not used to select the model."
        ),
        "weights": {
            "macro_f1": 0.30,
            "balanced_accuracy": 0.25,
            "roc_auc_macro_ovr": 0.20,
            "expected_severity_rmse": 0.10,
            "hard_label_rmse": 0.05,
            "accuracy": 0.05,
            "weighted_f1": 0.05,
        },
        "validation_metrics": validation_best.to_dict(),
        "chronological_test_metrics": selected_test.to_dict(),
        "all_models_compared": sorted(validation["model"].tolist()),
        "benchmark_outputs": [
            "industrial_model_comparison.csv",
            "industrial_chronological_test_comparison.csv",
            "benchmark_validation_ranking.csv",
            "industrial_model_benchmark.md",
        ],
        "interpretation": (
            "The target is binary: original Severity 1--2 is less severe and "
            "Severity 3--4 is more severe. Macro-F1 and balanced accuracy "
            "prioritize both groups. ROC-AUC measures ranking quality, while "
            "RMSE is a secondary binary-label error metric."
        ),
    }
    (out / "industrial_model_decision.json").write_text(
        json.dumps(decision, indent=2, default=float)
    )

    lines = [
        "# Industrial model benchmark",
        "",
        f"Selected model: **{selected_name}**",
        "",
        "The model was selected using validation data only. The chronological "
        "test results measure future-period generalization and were not used for selection.",
        "",
        "## Validation ranking",
        "",
        validation_ranked[
            ["benchmark_rank", "model", "benchmark_score", "macro_f1",
             "balanced_accuracy", "roc_auc_macro_ovr",
             "expected_severity_rmse", "hard_label_rmse"]
        ].to_markdown(index=False),
        "",
        "## Selected model on chronological test",
        "",
        pd.DataFrame([selected_test])[test_columns].to_markdown(index=False),
        "",
        "## Selection interpretation",
        "",
        "- Macro-F1 and balanced accuracy prioritize minority-class performance.",
        "- ROC-AUC evaluates ranking quality for the more-severe (Severity 3--4) class.",
        "- Expected-label RMSE uses the probability-weighted binary label.",
        "- Hard-label RMSE measures binary prediction error: less severe versus more severe.",
        "- Accuracy is reported but receives low weight when the two groups are imbalanced.",
        "- The validation-to-chronological generalization gap is reported as a temporal-drift diagnostic.",
    ]
    (out / "industrial_model_benchmark.md").write_text("\n".join(lines) + "\n")
    print(validation_ranked[[
        "benchmark_rank", "model", "benchmark_score", "macro_f1",
        "balanced_accuracy", "roc_auc_macro_ovr",
        "expected_severity_rmse", "hard_label_rmse",
    ]].to_string(index=False))
    print(f"\nSelected model: {selected_name}")


if __name__ == "__main__":
    main()
