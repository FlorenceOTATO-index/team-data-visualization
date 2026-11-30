# US Accidents · Analytics

A compact Streamlit application for the DATA230 final project. It connects **validated RAPIDS EDA results**, **six binary severity models**, **Random Forest SHAP explanations**, and **completed full-data GPU RF tuning**. All views and submission-facing text are in English.

## Run the dashboard

Use Python 3.12 or later. From this directory on macOS or Linux:

```sh
./start.command
```

The launcher creates a local environment, installs the five pinned app dependencies, and opens Streamlit. The default address is **http://localhost:8501**. To choose another port:

```sh
./start.command --server.port 8503
```

Manual equivalent:

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run app.py
```

The app reads approximately **2.65 MB of saved results**. It requires **no GPU, raw accident dataset, training library, model binary or network request after installation**. Keep this directory intact. Launch from here so `.streamlit/config.toml` supplies the native dark theme.

To obtain only this app from GitHub, without downloading the large historical Parquet files:

```sh
gh repo clone FlorenceOTATO-index/team-data-visualization team-analytics -- --filter=blob:none --sparse --branch matt/rapids-dashboard-quality
cd team-analytics
git sparse-checkout set apps/analytics
cd apps/analytics
./start.command
```

## What to explore

- **RAPIDS & EDA → Compute comparison.** Choose an operation and input size. Compare medians, every measured repeat, scaling and an explicitly labeled transfer-amortization scenario. Speedup means CPU median divided by GPU median; parity is 1×. Logarithmic axes display actual values, not log-transformed numbers.
- **RAPIDS & EDA → Linked EDA.** Coordinate state, weather, local-hour and support filters across six charts: severity mix, hourly report volume, hourly severe share, weather-group severe share, high-volume state case mix and hour × weather severe share. Empty state/weather selections mean all values. Unsupported rate cells are blank, not zero. Tooltips expose the numerator and denominator. Blank weather values are labeled Not recorded. The state view adds an all-state reference under the same weather/hour selection; the heatmap states its adaptive scale explicitly.
- **Time context.** Two monthly charts use independently saved full-data aggregates. They deliberately retain their full-dataset scope when the linked EDA filters change.
- **Model evaluation.** Compare the six candidates and the selected refit, change the metric/split, and click a bar or curve to focus a model. The scorecard, confusion matrix, ROC curves and fit-time trade-off serve different decisions. Validation and future-period test are labeled separately; test results do not select the model.
- **RF explanations.** Select or click a feature to connect global importance, SHAP dependence and an individual accident's waterfall. The 3,000-record SHAP cohort explains the selected full-data scikit-learn refit. Impurity importance belongs to a different, clearly labeled 10% sampled cuML model; it must not be attributed to the refit or tuned forest.
- **RF fine-tuning.** Compare the completed cuML default and tuned forests on the same chronological test. Tuning increases macro-F1 from **0.5407 to 0.5566** and more-severe recall from **0.1074 to 0.1633**, while accuracy falls from **0.9165 to 0.9064**. Neither result supports relying on accuracy alone in this imbalanced cohort.

The deep navy surfaces, high-contrast text, quiet value-axis grids, direct labels and consistent focus color are shared across the app. Color is supplemented by model names, line styles, patterns or signed directions. Only the selected workspace renders; filters survive navigation. **Reload results** clears caches after a complete artifact update. There is no polling, training or repeated benchmark computation in the app.

## RAPIDS evidence and interpretation

The measured run used **31 committed cleaned Parquet parts, 7,610,699 rows and 79 source columns**, pinned by file SHA-256 in `data/rapids/source_manifest.json` (source commit `45f256f`). Nine columns were projected for the benchmark: severity, timestamp, hour, weekday, state, weather, temperature, visibility and event key.

Six identical public DataFrame operations ran in native pandas and native cuDF: dashboard group counts; weather numeric aggregation; severe/low-visibility filtering; month extraction and counts; event-key deduplication; and chronological sorting. The two smaller sizes use deterministic, evenly spaced physical row positions. They are scaling inputs, not independent population samples.

The completed **protocol 1** run has **three input sizes × six tasks × two backends × three measured repetitions = 108 raw timings**, preceded by one warmup for each backend/task/size. CPU-first/GPU-first order alternates by repetition. `perf_counter` measures wall time with GPU synchronization immediately before and after the operation. All 18 CPU/GPU task/size equivalence checks passed: exact keys and counts; float rtol 1e-6, atol 1e-5.

Hardware: **RTX 5000 Ada 32 GB**, shared Linux host, Intel Xeon w5-3535X, Python 3.12.2. This is distinct from the **Colab T4 RF tuning run**. The full measured package lock and environment/resource snapshots are retained. Numeric inputs match; native string storage differs (pandas object strings versus cuDF GPU strings).

**Timing scope:** resident-input compute, including allocation and dispatch. Parquet I/O, preparation, H2D transfer, result copyback, canonicalization, plotting and import/context setup are excluded. The full-data compute-only ratios span **2.65×–122.90×**, with substantial variability in some GPU repetitions. The app shows the raw observations and observed ranges, not confidence intervals or a universal acceleration claim.

The dashboard-cube operation has CPU/GPU medians of approximately **1.219 / 0.460 s** and one observed full-input H2D transfer of **1.201 s**. Thus compute-only savings recover that transfer after **two identical queries**, under the displayed arithmetic scenario. This excludes copyback and startup; it is **not** an end-to-end measurement. The first strictly faster integer query count is `floor(H2D / (CPUmedian − GPUmedian)) + 1` when CPUmedian > GPUmedian.

Report counts and conditional severe shares describe **recorded traffic impact**, not injury severity or population crash risk. There is no vehicle-distance, traffic-volume or exposure denominator. Changing coverage and case mix can affect temporal/geographic comparisons. EDA motivates class-balanced metrics, candidate feature interactions and chronological evaluation; it does not establish causal effects or model performance.

## Reproduce or extend the experiment

Offline validation of the published run needs only the app dependencies:

```sh
.venv/bin/python experiments/rapids.py --validate --output-dir data/rapids
.venv/bin/python -m unittest discover -s tests -v
```

`experiments/rapids.py` is **protocol 2**, preserving the six scientific operations while improving portability and repeatability:

- CUDA 12/13 distribution discovery and toolkit-path detection, rather than fixed server paths/device exclusions.
- Three warmups and ten measured repeats by default; alternating backend order and reversed task order for alternate sizes.
- Source hashes, environment fingerprints, per-task checkpoints and an OS lock preventing duplicate runs in one result directory.
- Explicit synchronization, correctness checks after each warmup, saved individual observations and separately recorded setup costs.
- A completed matching checkpoint is validated and reused; changed code, packages or protocol require another output directory.

The new GPU execution path **has not been run in this release**. Its CPU operations and comparison logic are tested on controlled fixtures; the published original GPU evidence is validated offline. The original measurements have not been relabeled as protocol 2. A shared host and a small repeat count still limit inferential claims.

For a new measured run, use an idle Linux NVIDIA allocation with compatible cuDF, CuPy, pandas, NumPy, PyArrow and RMM. Select packages using the [official NVIDIA installation guide](https://docs.nvidia.com/datascience/install/), matching the installed CUDA toolkit. The historical lock records the original environment; it is not an instruction to downgrade a working Colab environment.

Restore the pinned cleaned Parquet parts separately; they are intentionally absent from this app package. A manifest can be created from a full team checkout:

```sh
python apps/analytics/experiments/rapids.py --make-manifest --repo . --data-dir data/processed/us_accidents_clean --output-dir /content/rapids_results_v2
CUDA_VISIBLE_DEVICES=0 python apps/analytics/experiments/rapids.py --run --data-dir data/processed/us_accidents_clean --output-dir /content/rapids_results_v2 --warmups 3 --repeats 10
```

These two commands run from the **repository root in the GPU environment**. Preserve the output folder to resume. Use a new folder to change the protocol or environment. To display a completed new run without copying it into the app:

```sh
DATA230_RAPIDS_DIR=/path/to/rapids_results_v2 .venv/bin/python -m streamlit run app.py
```

## Result integrity and maintenance

`data/ARTIFACTS.json` hashes the curated result bundle. `data/ml_binary/RUN.json` preserves model sources, row counts and per-file hashes. Loaders reconcile metrics, confusion counts, ROC areas, SHAP additivity and cohort values. The tuning loader recomputes search means from the 55 saved individual fold rows. Failed/incomplete configurations are excluded from selection; their termination cause is not inferred from a signal alone.

The tuned ROC display file retains **906 of 392,745 original vertices** (including endpoints), using Ramer–Douglas–Peucker with maximum FPR/TPR-space distance 0.0001. Its AUC differs from the recorded metric by approximately **4.4e-7**. `roc_display_provenance.json` records the original hash, point counts and error bounds. Model scores, confusion counts and raw RAPIDS timings are unchanged. Private machine paths and coordination metadata were removed from published metadata. Large models, raw records, logs, checkpoints, environments and duplicate historical dashboards are excluded from this directory.

Optional overrides: `DATA230_BINARY_DIR`, `DATA230_RF_TUNING_DIR`, `DATA230_CLEANING_LOG`, `DATA230_RAPIDS_DIR`. Replace a whole result folder, verify it, then reload; do not mix files from different runs. The baseline comparison comes from team commit `acaf559`, sampled cuML importance from `2abd74f`, and full-data tuning from `d2b676d`. The selected-refit SHAP source and validation hashes are embedded in its metadata.

## Rubric coverage and attribution

This app provides six coordinated EDA visuals plus two temporal views, explicit CPU/GPU evidence, four model-evaluation visuals, three explainability visuals and two tuning visuals. Each view states its question, source, cohort and interpretation. This supports the final project's EDA, RAPIDS comparison, ML interpretation and dashboard-storytelling criteria. It does not replace the team's separate Power BI dashboard, IEEE report, preprocessing before/after discussion, presentation screenshots or contribution evidence.

Dataset: Sobhan Moosavi et al., [US Accidents (2016–2023), data card](https://www.kaggle.com/sobhanmoosavi/us-accidents/metadata), CC BY-NC-SA 4.0. Cite S. Moosavi, M. H. Samavatian, S. Parthasarathy and R. Ramnath, [“A Countrywide Traffic Accident Dataset,” 2019](https://arxiv.org/abs/1906.05409), in the technical report. The team's cleaned/engineered dataset differs from the raw release.

Implementation references: [Streamlit chart selection](https://docs.streamlit.io/develop/api-reference/charts/st.plotly_chart), [Plotly axes](https://plotly.com/python/axes/), [CuPy timing and warmup guidance](https://docs.cupy.dev/en/stable/user_guide/performance.html). Figures are rendered from this team's saved aggregates and experiment outputs; no third-party dashboard figures are copied.

AI use: AI-assisted coding and editing supported this application's implementation, visual refinement and verification. Experiment measurements and explanation data come from the recorded team outputs. The team should review the interpretations and carry this acknowledgment into the final report.
