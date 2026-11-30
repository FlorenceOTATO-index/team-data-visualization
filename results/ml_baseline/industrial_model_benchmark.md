# Industrial model benchmark

Selected model: **Random Forest**

The model was selected using validation data only. The chronological test results measure future-period generalization and were not used for selection.

## Validation ranking

|   benchmark_rank | model                  |   benchmark_score |   macro_f1 |   balanced_accuracy |   roc_auc_macro_ovr |   expected_severity_rmse |   hard_label_rmse |
|-----------------:|:-----------------------|------------------:|-----------:|--------------------:|--------------------:|-------------------------:|------------------:|
|                1 | Random Forest          |         1         |   0.740998 |            0.786009 |            0.868724 |                 0.376426 |          0.457878 |
|                2 | XGBoost                |         0.734106  |   0.711184 |            0.770276 |            0.850977 |                 0.40111  |          0.494015 |
|                3 | HistGradientBoosting   |         0.62129   |   0.701    |            0.759749 |            0.83903  |                 0.408585 |          0.503553 |
|                4 | Logistic Regression    |         0.0597588 |   0.65484  |            0.706163 |            0.766622 |                 0.444295 |          0.542351 |
|                5 | Support Vector Machine |         0.0554827 |   0.654796 |            0.705233 |            0.766141 |                 0.445178 |          0.541843 |
|                6 | SGDClassifier          |         0         |   0.647905 |            0.703675 |            0.763382 |                 0.450749 |          0.551365 |

## Selected model on chronological test

| model         |   accuracy |   balanced_accuracy |   macro_f1 |   weighted_f1 |   hard_label_rmse |   expected_severity_rmse |   log_loss |   roc_auc_macro_ovr |   seconds |
|:--------------|-----------:|--------------------:|-----------:|--------------:|------------------:|-------------------------:|-----------:|--------------------:|----------:|
| Random Forest |   0.693593 |            0.644252 |   0.494005 |      0.776415 |          0.553541 |                 0.427891 |    0.53158 |            0.716611 |   216.429 |

## Selection interpretation

- Macro-F1 and balanced accuracy prioritize minority-class performance.
- ROC-AUC evaluates ranking quality for the more-severe (Severity 3--4) class.
- Expected-label RMSE uses the probability-weighted binary label.
- Hard-label RMSE measures binary prediction error: less severe versus more severe.
- Accuracy is reported but receives low weight when the two groups are imbalanced.
- The validation-to-chronological generalization gap is reported as a temporal-drift diagnostic.
