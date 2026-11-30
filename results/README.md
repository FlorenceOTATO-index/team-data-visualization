# Binary full-data results: Random Forest feature importance and six-model metrics

These results come from the team scripts at commit
`acaf559cf9500c5a3198e9b6ddc8bc213ef922f1` (branch `jue/ml-baseline-models`), run without modification
on all 7,610,699 cleaned records. This branch starts at that commit.

Target: original Severity 1–2 → 0 (*less severe*), Severity 3–4 → 1 (*more severe*).

## Contents

| Path | What it is |
|---|---|
| `rf_feature_importance/random_forest_feature_importance.csv` | Impurity (mean decrease in impurity) importance for all 33 features, ranked; written by `scripts/rf_feature_importance.py` |
| `rf_feature_importance/random_forest_feature_importance_metrics.json` | That Random Forest's training rows, fit time and chronological-test metrics |
| `ml_baseline/all_models_validation_metrics.csv` | Six candidates on the validation split (fit on the fit split) |
| `ml_baseline/all_models_chronological_metrics.csv` | The same six fitted candidates on the chronological test (from-fit) |
| `ml_baseline/selected_model_test_metrics.csv` | Selected model refit on fit + validation and scored once on the chronological test |
| `ml_baseline/selected_model_confusion_matrix.csv`, `selected_model_classification_report.csv` | 2×2 matrix and class report of that refit |
| `ml_baseline/all_models_run_summary.json` | Run summary: counts, features, target, selection. The server-local `data_path` is replaced by `<workspace>/…`; every other field is unchanged |
| `ml_baseline/benchmark_validation_ranking.csv`, `industrial_model_*.csv/.json/.md` | Output of `scripts/ml_model_benchmark.py` (weighted validation score; no retraining) |
| `ml_baseline/roc_curve_points_thinned.csv` | ROC points for the more-severe class, thinned (see below) |

Not included:

- No model files and no row-level predictions.
- The raw ROC tables are left out: `all_models_roc_curve_points.csv` is 452 MB and `selected_model_roc_curve_points.csv` is 45 MB (4,222,270 points in all).
- `roc_curve_points_thinned.csv` keeps at most 400 points per model and split (13 curves, 5,200 points). The points are spread evenly along each curve's arc length, and both end points are kept.
- `source_point` is the row's index in the original table.
- The largest change in trapezoid AUC between a full and a thinned curve is 5.7e-6. Use the exported AUC columns in the metric tables, not AUCs recomputed from the thinned points.

## Records

| Split | Records |
|---|---:|
| Fit | 5,311,578 |
| Validation | 937,338 |
| Development (fit + validation; refit and `rf_feature_importance.py` training) | 6,248,916 |
| Chronological test (from 2022-05-01) | 1,361,783 (75,804 more severe, 5.57%) |

## Random Forest feature importance (`scripts/rf_feature_importance.py`)

- **Model:** 100 trees, no depth limit, `min_samples_leaf=3`, `class_weight="balanced_subsample"`, seed 230. Trained on the 6,248,916 train-split records.
- **Fit time:** 156 s.
- **Chronological test:** accuracy 0.7771, balanced accuracy 0.6361, macro-F1 0.5316, ROC-AUC (more severe) 0.7324.
- **Top ten (share of total impurity decrease):**

  | Rank | Feature | Share |
  |---:|---|---:|
  | 1 | Road_Type | 15.2% |
  | 2 | Start_Lng | 15.0% |
  | 3 | Start_Lat | 14.9% |
  | 4 | Pressure(in) | 8.0% |
  | 5 | Temperature(F) | 5.9% |
  | 6 | Wind_Speed(mph) | 5.8% |
  | 7 | Humidity(%) | 5.2% |
  | 8 | Start_Hour | 4.5% |
  | 9 | State | 4.2% |
  | 10 | Wind_Direction | 3.7% |

Impurity importance comes from training statistics. It favours features with many distinct values, such as coordinates and continuous weather. It shows neither held-out usefulness nor direction.

This Random Forest is not the pipeline's selected model. The selected refit below uses the pipeline's own Random Forest settings.

## Six-model results (`scripts/ml_baseline_pipeline.py`, `scripts/ml_model_benchmark.py`)

| Model | Validation macro-F1 | Validation ROC-AUC | Test macro-F1 (from-fit) | Fit seconds |
|---|---:|---:|---:|---:|
| Random Forest | 0.7410 | 0.8687 | 0.4947 | 181 |
| XGBoost | 0.7112 | 0.8510 | 0.4809 | 39 |
| HistGradientBoosting | 0.7010 | 0.8390 | 0.4763 | 54 |
| Logistic Regression | 0.6548 | 0.7666 | 0.4446 | 971 |
| Support Vector Machine | 0.6548 | 0.7661 | 0.4442 | 653 |
| SGDClassifier | 0.6479 | 0.7634 | 0.4407 | 53 |

- Both selection rules pick **Random Forest**: the pipeline's highest validation macro-F1, and the benchmark's weighted validation score (1.000; XGBoost second at 0.734).
- **Refit** on 6,248,916 records, then scored on the chronological test:
  - Accuracy 0.6936, balanced accuracy 0.6443, macro-F1 0.4940, ROC-AUC 0.7166.
  - More-severe recall 0.589 (44,628 of 75,804) and precision 0.104 (44,628 of 430,712 flagged).
- The drop from validation to the later test period is large for every model. The test period has a much smaller more-severe share.
- Logistic Regression (saga) hit `max_iter` during the fit and reported a `ConvergenceWarning`. The script was not changed.

## How it was run

```bash
# Workspace layout: code/ = `git archive acaf559`; env/venv = the environment below.
export OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16 LOKY_MAX_CPU_COUNT=16
DATA=<workspace>/rapids/input/us_accidents_clean        # the 31 cleaned Parquet parts, identical to data/processed/us_accidents_clean
STATS=<workspace>/meta/imputation_stats.csv              # identical to data/processed/imputation_stats.csv
cd code
# 1) Six-model pipeline. It was called through a thin wrapper that runs ml_baseline_pipeline.main() unchanged and
#    also saves the fitted models for later SHAP. On a 40k/10k sample the wrapper gave the same outputs as the plain command:
taskset -c 24-39 python scripts/ml_baseline_pipeline.py --data-path $DATA --stats-path $STATS --out-dir <workspace>/out/ml_baseline
# 2) Weighted benchmark (reads step 1's files; no retraining)
taskset -c 24-39 python scripts/ml_model_benchmark.py --results-dir <workspace>/out/ml_baseline
# 3) Random Forest feature importance
taskset -c 24-39 python scripts/rf_feature_importance.py --data-path $DATA --stats-path $STATS --out-dir <workspace>/out/rf_feature_importance
```

- **Timing (UTC, 2026-11-30):**
  - Pipeline 00:39:53–01:19:27 (39.6 min).
  - Benchmark under 1 s.
  - Feature importance 01:19:27–01:22:38 (3.2 min).
- **Data checks:** the 31 Parquet parts match git tree `bedacfa`. `imputation_stats.csv` SHA-256 is `d2d8b8e48c859f6746139a62c40eb1a7352cc7191d5f65762a5a2047d95d77fe`.
- **Environment:**
  - Python 3.12.2, scikit-learn 1.5.2, xgboost 3.4.1, pandas 2.2.3, numpy 2.2.6, pyarrow 26.0.1, scipy 1.18.1, joblib 1.6.0, tabulate 0.10.0.
  - Ubuntu 22.04.5, Intel Xeon w5-3535X, 502 GB RAM. Every step was pinned to 16 logical CPUs (`taskset -c 24-39`).
- **Checksums:** `SHA256SUMS.txt` lists every file in this folder.
