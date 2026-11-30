# US Accidents · Model results

One Streamlit app with four workspaces: **Model evaluation**, **Feature impact**, **RF explanations**, and **RF fine-tuning**. The interface and submission-facing documentation are in English. Data, models and explanation sources are explicitly distinguished.

## Launch

Use Python 3.12 or later. From this directory on macOS or Linux:

```sh
./start.command
```

The launcher creates a local environment, installs the five pinned app dependencies and serves **http://localhost:8501**. Choose another port with `./start.command --server.port 18503`.

Manual equivalent:

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run app.py
```

No GPU, training libraries, full raw dataset or model binaries are required. Start from this directory so `.streamlit/config.toml` supplies the dark theme.

To obtain this directory without downloading the repository's historical full dataset:

```sh
 gh repo clone FlorenceOTATO-index/team-data-visualization team-analytics -- --filter=blob:none --sparse --branch matt/rapids-dashboard-quality
 cd team-analytics
 git sparse-checkout set apps/analytics
 cd apps/analytics
 ./start.command
```

## Model evaluation

**Models to compare** is the single model selector. Check models in its dropdown; every plot includes only the checked models, and every checked model gets its own confusion matrix. Clear the selection to show no model results. Model selection persists when visiting another workspace. Legends identify series; filtering is controlled by the model dropdown.

**Evaluation data** chooses one of two genuinely different cohorts:

- **Validation:** 937,338 accidents, used to compare the six candidates before model selection. Candidates were trained on 5,311,578 fit records. Both cohorts are stratified random subsets of the earlier-period development data.
- **Future-period test:** 1,361,783 accidents from 2022-05-01 onward, excluded from model selection. Candidate results use the fit-only models. The separately labeled Random Forest refit uses all 6,248,916 development records.

KPI cards replace the cohort subtitle and summarize evaluated records, the recorded severe share, selected models and majority-class accuracy. Chart cards show concrete leaders among the checked models; they do not select a new model using test results. Predicting every accident as less severe can achieve high accuracy, particularly on the future-period test. Class-balanced scores and the two error types therefore remain central.

Each comparison answers a different question:

- **Grouped model performance:** macro-F1, balanced accuracy and ROC-AUC, with fixed 0–1 score ticks and larger labels. Higher is better. Each model occupies a row; colors identify metrics. The refit uses solid metric colors and is explicitly named because it uses more training rows.
- **Detection versus review workload:** two aligned dot panels compare severe-case recall (higher is better) and false alarms per **10,000 evaluated accident reports** (lower is better). Recall uses recorded severe cases as its denominator; workload uses all evaluated reports. This separates detection quality from review volume when severe cases are rare. Hover shows exact counts, class support and flag precision. No monetary costs are assigned to the two error types.
- **ROC curves:** ranking quality across stored score thresholds. AUCs shown on hover and in the performance chart come from the metrics files; the dotted diagonal represents chance. Click a curve point to keep its model, AUC and operating rates visible while dimming the other curves. Double-clicking a legend name isolates that curve. This inspection affects only the ROC chart.
- **Training time versus macro-F1:** the observed quality/time trade-off for candidates trained on the same fit cohort. Time uses a linear axis starting at zero; macro-F1 uses the full 0–1 range. There was one observed fit per model, so this is not a controlled speed benchmark. The refit is excluded because its training cohort is larger.
- **Confusion matrices:** a dedicated Result view opens the matrices directly, with compact cards that wrap to the available screen width. There is one matrix per checked model. Rows are actual classes and columns are predicted classes. The large percentage uses the actual row as its denominator; the count is on a separate line. All matrices use the same 0–100% scale. Class definitions appear once in the app heading.

Each series has a directly visible pair of compact ↑ / ↓ sorting buttons beside its name, with the active direction highlighted. No sorting menu is required. A shared category order follows the chosen series; sorting does not alter values, cohorts or the checked models.

The metrics/counts expander and CSV download contain only the checked models. Future-period results are diagnostic; they do not retrospectively select the trained model. Individual prediction scores are unavailable for all candidates, so the app does not fabricate calibration, precision–recall curves or threshold simulations.

## Feature impact: questions before charts

The **Feature impact** workspace investigates three practical questions for a selected model:

- **Detection gaps:** which groups have weak severe-case recall, and which groups account for the most missed severe cases? Recall dots with 95% Wilson intervals are paired with absolute missed-case counts. A low rate in a tiny group and a large missed-case volume answer different questions.
- **Alert workload:** which groups contribute the most false alarms, and how often is a flag correct? Stacked true/false alert counts are paired with precision and its sampling intervals.
- **Score drivers:** do mean scores and flag fractions track recorded severe shares, and how does the selected feature contribute to individual scores? Grouped bars are paired with the matching RF SHAP distributions on a fixed −100 to +100 percentage-point scale. These are associations and explanations of saved predictions, not feature interventions.

The current source is the **3,000-row random future-period test SHAP cohort for Random Forest (refit)**, not the full 1,361,783-row test set. It contains 175 recorded severe cases before filtering. The user can choose a feature, filter groups and road/weather/daylight context, and set a minimum group size. Numeric bins are defined from the full model-specific saved cohort before filters; hour and weekday groups retain their calendar meaning. At most 12 eligible groups are displayed. Excluded rows are disclosed; all KPI cards, insights, charts and downloads use exactly the same remaining rows.

KPI cards report analyzed rows, severe-case recall, flag precision, false alarms per 10,000 and a question-specific insight. The lowest-recall card only ranks groups with at least 10 recorded severe cases. A zero denominator yields an undefined rate, never a fabricated zero. Wilson intervals describe sampling uncertainty in observed proportions; they do not include retraining uncertainty or establish significance across multiple subgroup comparisons. See [metric definitions](https://scikit-learn.org/stable/modules/model_evaluation.html) and [NIST's Wilson interval reference](https://www.itl.nist.gov/div898/handbook/prc/section2/prc241.htm).

### Connecting another model

No additional model is presented as having RF explanations. To add saved row-level results, place a Parquet file and `registry.json` in `data/model_cohorts/`:

```json
{
  "schema_version": 1,
  "models": [{
    "name": "XGBoost",
    "file": "xgboost_test_sample.parquet",
    "split": "future_period_test",
    "source_commit": "MODEL_TRAINING_COMMIT"
  }]
}
```

Each row must contain a unique non-null `row_id`, binary `y_true` and `y_pred` (0 = less severe; 1 = more severe), finite `p_more_severe` in [0, 1], and observed feature columns. Use the saved model's original labels and score transformation; retain its training/threshold provenance with the source results. Feature columns must describe observed inputs, not SHAP values. Standard calendar fields use `Start_Hour` 0–23 and `Start_DayOfWeek` 0 = Monday. Files must remain inside the registry directory. Invalid models are excluded with a validation message. Use a representative held-out sample and disclose its sampling design with the source results; do not mix fit, validation and test rows.

The new model becomes available in the single model selector. Its charts use its own rows and predictions. Without matching saved SHAP values, it receives prediction/group diagnostics and an explicit unavailable state for contribution distributions; RF SHAP values are never reused for it. This connector performs no training or inference in the web app. The curated source manifest remains separate from optional, user-supplied cohorts.

## RF explanations and fine-tuning

The **3,000-record SHAP cohort** explains the selected full-data scikit-learn Random Forest refit. Feature patterns links global importance to feature dependence. Individual record separately states the recorded class, predicted class, more-severe model score, classification cutoff and SHAP reference score. The signed contribution chart uses a fixed −100 to +100 percentage-point axis centred on zero; its eight largest individual effects and the sum of remaining effects reconstruct the score from the reference. These explain a prediction, not causal effects or calibrated accident risk.

The impurity-importance panel belongs to a **different cuML forest trained on stratified 10% samples** (624,891 train / 136,178 test records). Its source is labeled beside the SHAP source. It must not be attributed to the full-data refit or tuned forest.

**RF fine-tuning** compares cuML defaults and the selected tuned configuration on the same 12 features, 6,248,916 training records and 1,361,783 future-period test records. Macro-F1 changes from **0.5407 to 0.5566**, severe-class recall from **0.1074 to 0.1633**, and accuracy from **0.9165 to 0.9064**. Grouped scores and separate before/after confusion matrices expose this trade-off. Selection uses five chronological training folds, not the test cohort. All saved fold means are verified; incomplete configurations are excluded without asserting an unproven termination cause.

## Saved evidence and checks

The baseline outputs come from team commit `acaf559`; sampled cuML importance from `2abd74f`; full-data RF tuning from `d2b676d`. `data/ml_binary/RUN.json` records row counts, sources and checksums. Loaders reconcile metric files, confusion counts, ROC areas, SHAP additivity and source cohorts. The tuning loader checks all 55 saved individual fold rows against the search summaries.

`data/ARTIFACTS.json` hashes the curated saved results. Training metrics and raw counts are unchanged. The tuned display ROC retains 906 of 392,745 original vertices, including endpoints; the recorded AUC error is approximately 4.4e-7. Its source hash and error bounds are in `roc_display_provenance.json`. Host-specific paths and coordination metadata were removed from published metadata. Large models, raw datasets, runtime logs, checkpoints and environments are excluded.

```sh
.venv/bin/python -m unittest discover -s tests -v
```

The tests cover artifact integrity, numeric consistency, error denominators, real model filtering, cohort switching, refit rendering, full-scale axes, chart sorting, ROC selection scope, SHAP additivity after sorting, compact matrices, empty selections and workspace navigation. Only the selected workspace renders, and there is no polling or training in the app. Use **Reload results** after replacing a complete result bundle.

Optional input overrides: `DATA230_BINARY_DIR`, `DATA230_RF_TUNING_DIR`, `DATA230_CLEANING_LOG`. Do not mix files from different runs.

The original RAPIDS experiment is retained separately for the technical report: [methods, evidence and reproduction](experiments/README.md). It has no dashboard page and is not presented as an ML result.

## Attribution

Dataset: Sobhan Moosavi et al., [US Accidents (2016–2023)](https://www.kaggle.com/sobhanmoosavi/us-accidents/metadata), CC BY-NC-SA 4.0. Cite S. Moosavi, M. H. Samavatian, S. Parthasarathy and R. Ramnath, [“A Countrywide Traffic Accident Dataset,” 2019](https://arxiv.org/abs/1906.05409), in the report. The team's cleaned and engineered dataset differs from the raw release. Severity describes recorded traffic impact, not injury severity.

Libraries: [Streamlit](https://docs.streamlit.io/), [Plotly](https://plotly.com/python/), pandas, NumPy and PyArrow. Figures use the team's saved outputs. No third-party dashboard figures are copied.

AI-assisted coding and editing supported implementation, visual refinement and verification. Measurements and explanations come from the recorded team outputs. The team should review scientific interpretations and acknowledge this assistance in the final report.
