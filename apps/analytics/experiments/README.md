# Offline RAPIDS experiment

The web app presents ML results. These experiment artifacts and methods are retained for report reproduction. Commands below use the paths stated for each working directory.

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

These two commands run from the **repository root in the GPU environment**. Preserve the output folder to resume. Use a new folder to change the protocol or environment. Validate a completed new run with `python experiments/rapids.py --validate --output-dir /path/to/results`. The experiment is separate from the ML dashboard. Its original evidence remains under `data/rapids/` for the technical report.
