# Binary full-data results: six-model metrics and Random Forest feature importance

The six-model results come from the team scripts at commit
`acaf559cf9500c5a3198e9b6ddc8bc213ef922f1` (branch `jue/ml-baseline-models`), run without modification
on all 7,610,699 cleaned records. This branch starts at that commit.

The feature importance in `rf_feature_importance/` is the **GPU Random Forest (cuML) version on a stratified 10% sample**,
from the newer `scripts/rf_feature_importance.py` at team commit `2abd74f`. It replaced the CPU version at the user's request.
Its provenance is in `rf_feature_importance/README.md`, and the CPU files remain in commit `c7ce11b`.

Target: original Severity 1–2 → 0 (*less severe*), Severity 3–4 → 1 (*more severe*).

## Contents

| Path | What it is |
|---|---|
| `rf_feature_importance/random_forest_feature_importance.csv` | GPU Random Forest (cuML) impurity importance for all 33 features, ranked; stratified 10% sample; `scripts/rf_feature_importance.py` at `2abd74f` |
| `rf_feature_importance/random_forest_feature_importance_metrics.json` | That model's training rows, fit time and metrics on the 10% test sample (136,178 records) |
| `rf_feature_importance/README.md` | Provenance of the GPU version and pointer to the CPU version in `c7ce11b` |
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
| Development (fit + validation; refit training) | 6,248,916 |
| Chronological test (from 2022-05-01) | 1,361,783 (75,804 more severe, 5.57%) |

## Random Forest feature importance: GPU (cuML), stratified 10% sample

- **Source:** `scripts/rf_feature_importance.py` at team commit `2abd74f`, unmodified, default arguments (seed 230). RAPIDS cuML 26.10 on one NVIDIA RTX A6000.
- **Sample:** stratified 10% of each split. Train 624,891 records; test 136,178 records.
- **Model:** 40 trees, `max_depth=16`, `min_samples_leaf=5`, no class weighting. Fit time 6.4 s.
- **On the 10% test sample:** accuracy 0.8980, balanced accuracy 0.5668, macro-F1 0.5602, ROC-AUC (more severe) 0.7113.
- **Top ten (share of total impurity decrease):**

  | Rank | Feature | Share |
  |---:|---|---:|
  | 1 | Road_Type | 24.6% |
  | 2 | Start_Lng | 12.5% |
  | 3 | Start_Lat | 9.8% |
  | 4 | Pressure(in) | 8.7% |
  | 5 | Wind_Speed(mph) | 8.4% |
  | 6 | State | 5.0% |
  | 7 | Temperature(F) | 4.9% |
  | 8 | Start_Hour | 4.8% |
  | 9 | Humidity(%) | 3.9% |
  | 10 | Wind_Direction | 3.4% |

The CPU version (`acaf559` script) is in commit `c7ce11b`. It used scikit-learn with 100 trees and no depth limit, trained on all 6,248,916 train-split records, and scored ROC-AUC 0.7324 on the full test. Its top-10 set is the same as the GPU one, and the two rankings have a rank correlation of 0.967.

Impurity importance comes from training statistics. It favours features with many distinct values, such as coordinates and continuous weather. It shows neither held-out usefulness nor direction. Neither Random Forest here is the pipeline's selected model.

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
# 3) Random Forest feature importance: GPU version shipped here (script from team commit 2abd74f; RAPIDS cuML 26.10 environment)
python scripts/rf_feature_importance.py --data-path $DATA --stats-path $STATS --out-dir <out_dir> --seed 230
```

- **Timing (UTC, 2026-11-30):**
  - Pipeline 00:39:53–01:19:27 (39.6 min).
  - Benchmark under 1 s.
  - GPU feature importance 01:24:19–01:24:46 (15 s of script time).
- **Data checks:** the 31 Parquet parts match git tree `bedacfa`. `imputation_stats.csv` SHA-256 is `d2d8b8e48c859f6746139a62c40eb1a7352cc7191d5f65762a5a2047d95d77fe`.
- **Environment** (six-model pipeline and benchmark; the GPU environment is in `rf_feature_importance/README.md`):
  - Python 3.12.2, scikit-learn 1.5.2, xgboost 3.4.1, pandas 2.2.3, numpy 2.2.6, pyarrow 26.0.1, scipy 1.18.1, joblib 1.6.0, tabulate 0.10.0.
  - Ubuntu 22.04.5, Intel Xeon w5-3535X, 502 GB RAM. The pipeline and benchmark were pinned to 16 logical CPUs (`taskset -c 24-39`).
- **Checksums:** `SHA256SUMS.txt` lists every file in this folder.
