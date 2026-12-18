# UCI Diabetes — development ROC-AUC by patient-grouped fold

| Fold / statistic | Logistic regression | Random forest | XGBoost | XGBoost − RF |
|---|---:|---:|---:|---:|
| Fold 0 | 0.6661991902 | 0.6705132992 | 0.6723901214 | 0.001876822225350 |
| Fold 1 | 0.6759561859 | 0.6805284439 | 0.6793309211 | -0.0011975228206250 |
| Fold 2 | 0.6672887504 | 0.6766673557 | 0.6754669362 | -0.0012004195351080 |
| Fold 3 | 0.6642382275 | 0.6671808065 | 0.6702813543 | 0.0031005478013810 |
| Fold 4 | 0.6393145677 | 0.6516442512 | 0.6500376349 | -0.0016066163115936 |
| Mean | 0.6625993843 | 0.6693068313 | 0.6695013936 | 0.00019456227188088 |
| SD (ddof = 0) | 0.0123143932 | 0.0099804228 | 0.0101980224 | 0.0019184822065833303 |
| Min | 0.6393145677 | 0.6516442512 | 0.6500376349 | -0.0016066163115936 |
| Max | 0.6759561859 | 0.6805284439 | 0.6793309211 | 0.0031005478013810 |

Each column is summarized across five equally weighted folds. The difference column summarizes the paired fold differences.

Logistic regression used C = 0.1. Random forest used 300 trees, depth 20 and a minimum of 20 samples per leaf. XGBoost used 400 trees, depth 3 and a learning rate of 0.05.

The highest mean met the historical selection rule. Fold variability alone does not establish statistical superiority.
