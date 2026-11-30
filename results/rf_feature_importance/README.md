# GPU Random Forest (cuML) feature importance, stratified 10% sample

These two files are the unmodified output of `scripts/rf_feature_importance.py` at team commit
`2abd74f` ("Add GPU stratified Random Forest feature importance", branch `jue/ml-baseline-models`;
script SHA-256 `eebddcb15272e3f49b527b4a3949e0d13666095dd9316a2d7a4e67c252763966`).

- **Run:** 2026-11-30 01:24 UTC, default arguments (`--seed 230`), on the full cleaned Parquet data (31 parts, git tree `bedacfa`) and `data/processed/imputation_stats.csv`.
- **Sample:** a stratified 10% sample of each chronological split (stratified on the binary target).
  - Train: 624,891 of 6,248,916 records.
  - Test: 136,178 of 1,361,783 records.
- **Model:** `cuml.ensemble.RandomForestClassifier` with 40 trees, `max_depth=16`, `min_samples_leaf=5`, `max_features=1.0`, `n_streams=4`, `random_state=230`, and no class weighting. Fit time 6.4 s.
- **Importance:** impurity importance, the share of the total impurity decrease per feature.
- **Metrics:** the metrics JSON is computed on the 10% test sample (136,178 records), not on the full chronological test:
  - Accuracy 0.8980
  - Balanced accuracy 0.5668
  - Macro-F1 0.5602
  - ROC-AUC (more severe) 0.7113
- **Environment:**
  - RAPIDS cuML 26.10.0, cuDF 26.10.2, CuPy 14.2.0, CUDA toolkit 12.9.
  - Python 3.12.2, pandas 3.0.6, numpy 2.4.6, scikit-learn 1.8.0 (sampling only), pyarrow 26.0.1.
  - One NVIDIA RTX A6000.

## Earlier CPU version

This replaces the CPU version, at the user's request. The CPU version came from `scripts/rf_feature_importance.py` at commit `acaf559`: a scikit-learn Random Forest with 100 trees and no depth limit, trained on all 6,248,916 train-split records and tested on all 1,361,783 records (ROC-AUC 0.7324). Its files are in commit `c7ce11b` of this branch:

```bash
git show c7ce11b:results/rf_feature_importance/random_forest_feature_importance.csv
```

The two rankings agree closely: rank correlation 0.967, and the top-10 feature sets are identical. When both models were scored on one common held-out set, the GPU model reached ROC-AUC 0.711 and the CPU model 0.736. Impurity importance is computed from training statistics. It favours features with many distinct values and shows neither held-out usefulness nor direction.
