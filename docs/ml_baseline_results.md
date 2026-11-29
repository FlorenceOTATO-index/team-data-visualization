# Machine-learning baseline results

## Six-model baseline pipeline

The GitHub-ready runner is `scripts/ml_baseline_pipeline.py`. It compares the
six requested models:

- Random Forest
- HistGradientBoosting
- SGDClassifier
- XGBoost
- Logistic Regression
- Support Vector Machine (`LinearSVC`)

Install the dependencies and run it from the repository root:

```bash
pip install -r requirements.txt
python scripts/ml_baseline_pipeline.py
```

The exported files are written to `results/ml_baseline/`. The pipeline selects
the model by validation macro-F1, refits that model on the full development
sample, and evaluates it once on the chronological test sample.

### Six-model validation results

| Model | Accuracy | Balanced accuracy | Macro-F1 | Macro ROC-AUC |
|---|---:|---:|---:|---:|
| Random Forest | 0.778 | 0.444 | **0.457** | 0.836 |
| XGBoost | 0.632 | 0.611 | 0.394 | **0.839** |
| Support Vector Machine | 0.730 | 0.399 | 0.374 | 0.777 |
| HistGradientBoosting | 0.569 | **0.622** | 0.363 | 0.828 |
| SGDClassifier | 0.600 | 0.417 | 0.316 | 0.719 |
| Logistic Regression | 0.450 | 0.536 | 0.300 | 0.760 |

Random Forest is the validation-selected model by macro-F1. XGBoost is a
particularly strong alternative because it has the highest validation ROC-AUC
and nearly the best balanced accuracy. HistGradientBoosting has the highest
validation balanced accuracy, so it is useful for minority-class comparison.

## Task and protocol

The target is multiclass `Severity` (1–4). The baseline uses the repository's
`build_model_frame()` function, so only onset-time predictors enter `X`; the
post-event fields `End_Time`, `End_Lat`, `End_Lng`, `Distance(mi)`,
`Duration_min`, and `Description` are excluded. Weather values are imputed
from the training-fitted State × Month statistics.

The benchmark follows the lecture workflow:

1. Use the cleaned table and make a stratified development sample from the
   chronological training period.
2. Split that sample into a training portion (300,000 rows) and validation
   portion (100,000 rows).
3. Compare a majority dummy, logistic regression, random forest, extra trees,
   and histogram gradient boosting.
4. Select by validation macro-F1, then refit the selected model on all 400,000
   development rows.
5. Evaluate once on a 100,000-row stratified sample from the chronological
   holdout.

The random seed is 230. The full chronological holdout is the correct final
run for the report; these samples make model comparison practical before
full-scale training.

## Validation comparison

| Model | Accuracy | Balanced accuracy | Macro-F1 | Macro ROC-AUC |
|---|---:|---:|---:|---:|
| Random Forest | 0.778 | 0.444 | **0.457** | **0.836** |
| Extra Trees | 0.759 | 0.464 | 0.456 | 0.824 |
| HistGradientBoosting | 0.569 | **0.622** | 0.363 | 0.828 |
| Logistic Regression | 0.450 | 0.536 | 0.300 | 0.760 |
| Majority dummy | 0.768 | 0.250 | 0.217 | 0.500 |

The random forest is the best validation choice if macro-F1 is the primary
selection metric. HistGradientBoosting is the best choice if balanced accuracy
is the priority, because it covers the four classes more evenly.

## Chronological holdout comparison

| Model | Accuracy | Balanced accuracy | Macro-F1 | Macro ROC-AUC |
|---|---:|---:|---:|---:|
| Random Forest | 0.723 | 0.367 | **0.273** | 0.697 |
| Extra Trees | 0.679 | **0.379** | 0.269 | 0.683 |
| HistGradientBoosting | 0.447 | 0.472 | 0.238 | **0.711** |
| Logistic Regression | 0.347 | 0.449 | 0.201 | 0.665 |
| Majority dummy | **0.918** | 0.250 | 0.239 | 0.500 |

The future period has a very different class distribution: Severity 2 is about
92% of the sampled chronological holdout. Therefore the dummy model has high
accuracy but no minority-class skill. The primary report should emphasize
macro-F1, balanced accuracy, per-class recall, and the confusion matrix rather
than accuracy alone.

## Recommendation

- **Primary baseline:** Random Forest, selected by validation macro-F1.
- **Minority-class comparison:** Extra Trees, which has the best chronological
  balanced accuracy among the tree baselines.
- **Additional comparator:** HistGradientBoosting, which has the best
  chronological macro ROC-AUC and validation balanced accuracy.

The next full-data experiment should tune these three models with 3-fold CV,
then refit the winner using all chronological-training rows and evaluate on
the complete chronological holdout. Because the class distribution changes
over time, report the random split only as a secondary sensitivity analysis.

## Cross-validated tuning check

The resource-safe tuning runner used 3-fold CV on a 60,000-row stratified
subset, searched two candidates per tree model, then refit each selected
configuration on the 300,000-row model-training sample. The tuned results were:

| Model | Validation macro-F1 | Chronological macro-F1 | Chronological balanced accuracy | Chronological ROC-AUC |
|---|---:|---:|---:|---:|
| Random Forest tuned | 0.385 | **0.280** | 0.357 | 0.672 |
| Extra Trees tuned | 0.442 | 0.277 | 0.346 | 0.667 |
| HistGradientBoosting tuned | 0.363 | 0.238 | **0.472** | **0.711** |

The tuned search confirms the model-family tradeoff but does not replace the
validation selection rule: the untuned random forest had the highest validation
macro-F1 (0.457). For a final presentation, show the untuned comparison as the
transparent baseline and describe the tuned random forest as a robustness
check, not as evidence that tuning solved the temporal drift problem.

## Reproducibility

- `scripts/ml_baseline.py` runs the completed comparison and writes metrics,
  a confusion matrix, and a classification report under `results/ml_baseline/`.
- `scripts/ml_baseline_tune.py` provides a resource-safe 3-fold randomized
  search for the three leading tree models.
- `results/ml_baseline/validation_metrics.csv` contains the validation ranking.
- `results/ml_baseline/chronological_test_all_models.csv` contains the
  chronological comparison.
- `results/ml_baseline/test_metrics.csv`, `confusion_matrix.csv`, and
  `classification_report.csv` contain the selected random-forest holdout
  results.

