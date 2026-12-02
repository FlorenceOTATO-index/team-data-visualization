# US Accidents · Model results

One Streamlit app with three workspaces: **Model evaluation**, **Model diagnostics**, and **RF fine-tuning**. The interface and submission-facing documentation are in English. Data, models and explanation sources are explicitly distinguished.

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

No GPU, training libraries, full raw dataset or model binaries are required. Start from this directory so `.streamlit/config.toml` supplies the light theme.

To obtain this directory without downloading the repository's historical full dataset:

```sh
 gh repo clone FlorenceOTATO-index/team-data-visualization team-analytics -- --filter=blob:none --sparse --branch matt/rapids-dashboard-quality
 cd team-analytics
 git sparse-checkout set apps/analytics
 cd apps/analytics
 ./start.command
```

## Streamlit Community Cloud deployment

Live app: [US Accidents · Model results](https://us-accidents-model-results-matt.streamlit.app/).

- Deployment repository: `Matt-1212/team-data-visualization`
- Branch: `matt/rapids-dashboard-quality`
- Main file: `apps/analytics/app.py`
- Python: `3.14`
- Dependencies: the five pinned packages in `apps/analytics/requirements.txt`

The deployment uses a fork because Community Cloud [requires repository admin access](https://docs.streamlit.io/deploy/streamlit-community-cloud/get-started/connect-your-github-account). Keep this branch synchronized with `FlorenceOTATO-index/team-data-visualization` when publishing updates. PyArrow is pinned to the compatible version installed by the cloud host.

The repository-root `.streamlit/config.toml` supplies the light theme when the host starts from the repository root. The app-local copy supports the local launcher and sparse clones. No secrets, training service, model binaries or full raw dataset are required. See the [official file-organization guide](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/file-organization).

For a root-directory smoke check, run `apps/analytics/.venv/bin/python -m streamlit run apps/analytics/app.py` from the repository root.

## Model evaluation

**Models** is the single model-selection dropdown. Check models in its dropdown; every plot includes only the checked models, and every checked model gets its own confusion matrix. Clear the selection to show no model results. Model selection persists when visiting another workspace. Legends identify series; filtering is controlled by the model dropdown.

**Evaluation data** chooses one of two genuinely different cohorts:

- **Validation:** 937,338 accidents, used to compare the six candidates before model selection. Candidates were trained on 5,311,578 fit records. Both cohorts are stratified random subsets of the earlier-period development data.
- **Future-period test:** 1,361,783 accidents from 2022-05-01 onward, excluded from model selection. Candidate results use the fit-only models. The separately labeled Random Forest refit uses all 6,248,916 development records.

A compact scope line identifies the split, evaluated report count, severe support and checked models. Three KPI cards show the highest displayed Macro-F1, severe recall and alert precision. They do not select a new model using test results. Predicting every accident as less severe can achieve high accuracy, particularly on the future-period test. Class-balanced scores and the two error types therefore remain central.

Each comparison answers a different question:

- **Primary comparison:** grouped horizontal bars directly compare Macro-F1, balanced accuracy and ROC-AUC on the full 0–1 scale. Every metric has an exact label and a separate, solid bar; the refit is explicitly named.
- **Severe detection and alert reliability:** grouped horizontal bars show recall and precision on a 0–100% axis. Recall uses actual severe cases as its denominator; precision uses all model alerts. Hover shows the exact numerator and denominator. Undefined rates are not drawn as zero.
- **False-alarm review workload:** a separate horizontal count-based chart shows false alarms per **10,000 evaluated accident reports**, with raw false alarms and evaluated support on hover. Counts are not mixed with percentages or placed on a second axis.
- **ROC curves:** ranking quality across stored score thresholds. AUCs shown on hover and in the performance chart come from the metrics files; the dotted diagonal represents chance. The wrapping legend sits below the axes. Click a curve point to keep its model, AUC and operating rates visible while dimming the other curves. Double-clicking a legend name isolates that curve. This inspection affects only the ROC chart.
- **Observed fitting time:** zero-based horizontal bars show candidate fit durations in minutes (or seconds for short runs). Exact labels and rounded ticks replace the earlier scatterplot. Times are individual observations on the same fit cohort, not a controlled speed benchmark; the larger-data refit is excluded.
- **Confusion matrices:** a dedicated Result view opens the matrices directly, with compact cards that wrap to the available screen width. There is one matrix per checked model. Rows are actual classes and columns are predicted classes. The large percentage uses the actual row as its denominator; the count is on a separate line. All matrices use the same 0–100% scale. Class definitions appear once in the app heading.

Each series has a directly visible pair of compact ↑ / ↓ sorting buttons beside its name, with the active direction highlighted. No sorting menu is required. The score bars, detection bars and false-alarm workload share one sorting control and identical model order; sorting does not alter values, cohorts or the checked models.

The metrics/counts expander and CSV download contain only the checked models. Future-period results are diagnostic; they do not retrospectively select the trained model. Individual prediction scores are not available for every candidate, so the app does not fabricate calibration, precision–recall curves or threshold simulations.

## Model diagnostics: one cohort, four questions

The merged **Model diagnostics** workspace replaces Feature impact and RF diagnostics. It investigates four questions for a selected model:

- **Detection gaps:** which groups have weak severe-case recall, and which groups account for the most missed severe cases? Recall dots with 95% Wilson intervals are paired with absolute missed-case counts. A low rate in a tiny group and a large missed-case volume answer different questions.
- **Alert workload:** which groups contribute the most false alarms, and how often is a flag correct? Separate, grouped true/false alert counts are paired with precision and its sampling intervals.
- **Score reliability:** do model scores track recorded severe shares? Paired dots compare group mean scores with observed severity. They are paired with a reliability curve: mean model score in each bin versus its observed severe share, with 95% Wilson intervals. The diagonal represents equality. This inspects saved held-out predictions; it fits no calibrator and performs no feature intervention.
- **Individual record:** inspect a saved RF prediction, actual outcome, observed inputs and the outcomes of nearby-score records. This view uses the full saved cohort and does not inherit subgroup filters.

The current source is the **3,000-row random future-period test SHAP cohort for Random Forest (refit)**, not the full 1,361,783-row test set. It contains 175 recorded severe cases before filtering. The user can choose a feature, filter groups and road/weather/daylight context, and choose a minimum report count per group. Threshold choices come from the current filtered group sizes: each choice keeps a different, nonempty set of up to 12 displayed groups. Each option shows the retained group count; the scope line also shows retained versus available groups. Thresholds persist separately for each model and feature. A single available choice is disabled. Numeric bins are defined from the full model-specific saved cohort before filters; hour and weekday groups retain their calendar meaning. Calendar groups and numeric bins default to chronological or numeric order. Manual ordering persists separately for each model and feature. At most 12 eligible groups are displayed. Excluded rows are disclosed; all KPI cards, charts and downloads use exactly the same remaining rows.

Each question has three focused KPI cards and one main analytical heading. A consistent scope line reports the saved cohort size, analyzed rows, severe support and rows excluded by group limits. Shared filters persist across questions and workspace changes. Denominators are explicit beside each rate estimate. Hollow markers identify fewer than 10 severe cases (recall) or fewer than 10 alerts (precision); this cue is not a significance threshold. Groups with a zero denominator have no rate estimate. Wilson intervals describe sampling uncertainty in observed proportions, not retraining uncertainty, and do not establish significance across multiple subgroup comparisons. See [metric definitions](https://scikit-learn.org/stable/modules/model_evaluation.html) and [NIST's Wilson interval reference](https://www.itl.nist.gov/div898/handbook/prc/section2/prc241.htm).

### Connecting another model

Each model is assessed from its own saved predictions. To add saved row-level results, place a Parquet file and `registry.json` in `data/model_cohorts/`:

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

The new model becomes available in the single model selector. All group metrics and reliability curves use its own rows and predictions. No feature-attribution outputs are required. This connector performs no training or inference in the web app. The curated source manifest remains separate from optional, user-supplied cohorts.

## Individual records and RF fine-tuning

**Individual record** shows a saved accident's actual class, predicted class and model score. Two vertically aligned score-distribution panels separate the actual classes, using identical **0–100% model-score x-axes**, percentage y-scales and 5-point score bins. Each class is normalized separately to 100%; sample counts are calculated from the displayed cohort. Both panels mark the saved classification cutoff and current record. Three KPI cards show the saved model score, observed severe share within ±5 percentage points, and the actual prediction outcome. Nearby support and score boundaries are explicit. These descriptive nearby outcomes do not recalibrate the selected record. An observed-input table gives the case context. This replaces the earlier contribution plots and the mixture of full-data SHAP and sampled-model impurity importance.

The layout takes its hierarchy from the repository's `reports/230_final.twbx`: a focused KPI strip, direct values, shared ordering and explicit units. This app's content remains model evaluation, errors and score reliability, rather than EDA rates.

**RF fine-tuning** compares cuML defaults and the selected tuned configuration on the same 12 features, 6,248,916 training records and 1,361,783 future-period test records. Four KPI cards show Macro-F1, severe recall, alert precision and false alarms per 10,000 reports, with tuned values above the default reference. Precision and workload are derived from the verified confusion counts. Six grouped metric rows include precision and accuracy; accuracy retains its majority-class reference. Separate confusion matrices label actual rows and predicted columns. Selection uses five chronological training folds, not the test cohort. Saved fold checks, parameter changes and incomplete configurations remain in the verification expander.

## Comparison design rules

Use white surfaces and dark-grey text, following the light background and warm error emphasis of the repository Tableau reference. Primary metric bars use three blue shades; severe recall and alert precision use two teal shades. False alarms use orange; missed severe cases use brick red. ROC model colours avoid those two error colours. In score reliability, filled teal markers represent mean model scores and hollow dark markers represent recorded severe shares. Labels, grouped positions and curve styles remain essential grayscale cues. Shared colour roles live in `model/figures.py`. Confusion matrices use a pale-to-dark blue scale with black/white labels selected for contrast. The dashboard supports an oral presentation through charts and compact labels, without adding narrative conclusions or recommendations.

Do not use stacked or overlapping bars, including two-colour proportional tracks, to compare classes or model outcomes. Primary model and outcome comparisons must be charts: use separate grouped bars or aligned panels with common scales. Numeric tables belong in collapsed verification sections, not as replacements for these visualizations. Show each rate's denominator and keep count axes zero-based. Count and time limits are rounded from the displayed maximum, with integer report ticks and explicit time units. Macro-F1, ROC, group score comparisons and reliability use their full valid 0–1 domain. Recall/precision interval axes include zero and the full 95% interval, with at least a 20-percentage-point span; precision can therefore use 0–30% instead of wasting most of a 0–100% axis. Histograms share a 0–100% score axis and identical zero-based within-class percentage limits, never above 100%. Do not restore the removed proportional tracks or overlaid class histograms in later revisions.

## Saved evidence and checks

The baseline outputs come from team commit `acaf559`; sampled cuML importance from `2abd74f`; full-data RF tuning from `d2b676d`. `data/ml_binary/RUN.json` records row counts, sources and checksums. Loaders reconcile metric files, confusion counts, ROC areas, SHAP additivity and source cohorts. The tuning loader checks all 55 saved individual fold rows against the search summaries.

`data/ARTIFACTS.json` hashes the curated saved results. Training metrics and raw counts are unchanged. The tuned display ROC retains 906 of 392,745 original vertices, including endpoints; the recorded AUC error is approximately 4.4e-7. Its source hash and error bounds are in `roc_display_provenance.json`. Host-specific paths and coordination metadata were removed from published metadata. Large models, raw datasets, runtime logs, checkpoints and environments are excluded.

```sh
.venv/bin/python -m unittest discover -s tests -v
```

The tests cover artifact integrity, numeric consistency, error denominators, real model filtering, cohort switching, refit rendering and share-link restoration, legacy test links, full-scale axes, chart sorting and natural group order, ROC selection scope, score-bin reconciliation, per-class histogram normalization, compact matrices, empty selections and workspace navigation. Only the selected workspace renders, and there is no polling or training in the app. Use **Reload results** after replacing a complete result bundle.

Optional input overrides: `DATA230_BINARY_DIR`, `DATA230_RF_TUNING_DIR`, `DATA230_CLEANING_LOG`. Do not mix files from different runs.

The original RAPIDS experiment is retained separately for the technical report: [methods, evidence and reproduction](experiments/README.md). It has no dashboard page and is not presented as an ML result.

## Attribution

Dataset: Sobhan Moosavi et al., [US Accidents (2016–2023)](https://www.kaggle.com/sobhanmoosavi/us-accidents/metadata), CC BY-NC-SA 4.0. Cite S. Moosavi, M. H. Samavatian, S. Parthasarathy and R. Ramnath, [“A Countrywide Traffic Accident Dataset,” 2019](https://arxiv.org/abs/1906.05409), in the report. The team's cleaned and engineered dataset differs from the raw release. Severity describes recorded traffic impact, not injury severity.

Libraries: [Streamlit](https://docs.streamlit.io/), [Plotly](https://plotly.com/python/), pandas, NumPy and PyArrow. Figures use the team's saved outputs. No third-party dashboard figures are copied.

AI-assisted coding and editing supported implementation, visual refinement and verification. Measurements and explanations come from the recorded team outputs. The team should review scientific interpretations and acknowledge this assistance in the final report.

Older Feature impact, RF diagnostics and RF explanations links redirect to Model diagnostics.

The main content has a top clearance below Streamlit’s fixed header so navigation and reload controls remain unobscured.
