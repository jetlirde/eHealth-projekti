# Historical results before the 27-input hold-out analysis

For the updated comparison see [the final analysis](thesis_phase5_final_validation.md).

## Numerical record and reconciliation

### Import and integration

| Evidence series | Verified result | Interpretation |
|---|---|---|
| Historical batch logs | Initial 104.519 s, unchanged repeat 70.459 s | The separate historical demonstration claim of 50.9 s lacks a primary timing record. |
| Phase 2 rehearsal | 49.762 s initial, 45.612 s repeat, 46.491 s wizard. Another rolled-back verification took 32.987 s. | Development observations only. |
| Phase 2 final isolated run | 39.754 s initial, 43.529 s unchanged repeat, 43.061 s wizard | Server-side wizard on populated data excludes browser latency. Batch timers exclude setup and outer commits. Each number is one observation. |
| Phase 2 import scope | 28,911 entries = 16,485 supported records + 81 referenced Medication resources + 12,345 skipped entries. Matched 31,134 relational links + 81 medication projections = 31,215. | Counts apply to consumed references in the 15 bundles. Components are separate. |
| Historical replay | 29 ended inpatient encounters, 24 scorable and five rejected. Multisets of all 24 original vector hashes and four-decimal results matched. | Evidence of same-input replay under the legacy builder. The exact original database snapshot remains unverified. |
| Corrected extraction on the same reconstruction | Five vectors changed, 19 remained unchanged. Three inpatient counts decreased by one each. Two laboratory counts fell by 37 in total. Three raw and three rounded scores changed. Maximum absolute difference 0.10886732. | Direct frozen old-versus-new comparison. Zero of 24 met every local population check. Do not substitute historical predictions for corrected scores. |
| Separate independent fixtures | 59 bundles, 536 supported records, 984 scoped references. 55 scorable = 32 locally eligible + 23 demonstration only. 55 × 26 = 1,430 exact values. 55 real HTTP results matched direct inference with maximum absolute difference 0.0. All 55 stored scores matched at four decimals. | Four blocked cases caused zero calls and no score-state change. All 59 committed states were reread. The zero difference compares equivalent inputs, unlike the 0.10886732 extraction change. |

B lines 161–170 record 29 initial regression failures among 53 tests, followed by 174/174 and finally 183/183 addon passes plus nine selected service checks. These overlapping runs should not be summed. The final 59 fixtures supersede the earlier 52-case rehearsal. Phase 4 used the existing validation record without running Odoo.

### UCI model results

The unchanged hold-out has 19,845 hospitalizations, 13,996 people, 2,298 positives and prevalence 0.11579743. The same hold-out was used for verification more than once. The original selection code uses development data.

| Variant | Test ROC-AUC | Average Precision | Raw Brier, replayed | Sigmoid Brier, historical | Mean CV ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Full, 30 inputs | 0.6794242473 | 0.2340058228 | 0.2189596338 | 0.0971334491 | 0.6695013936 |
| Platform, 26 inputs | 0.6473759174 | 0.2087370925 | 0.2256027658 | 0.0987455008 | 0.6443583529 |
| Platform plus discharge disposition, 27 inputs | — | — | — | — | 0.6696183521 |

Dashes denote a development-only comparison here. Adding disposition gave +0.02526000 mean CV ROC-AUC relative to the 26-input variant. It does not establish causal importance, platform availability or superiority over all 30 inputs. Source for the variant means is `ml/results/final_validation/model_validation.json` lines 1084–1216, as documented in A R11. C independently reproduced the raw test metrics and added AP. The 27-input variant was never used for Odoo inference in this work.

Full-model F1 at 0.55 was **0.2949720670**. Compared with 0.50, precision rose 0.03191223, recall fell 0.12445605 and F1 rose 0.01365984. There were 2,095 fewer false positives and 286 more missed positive hospitalizations. The 0.55 threshold came from development F1. Odoo stores the uncalibrated 26-input ranking score. The platform test result at 0.50 was F1 0.2621136174. See [threshold values](../ml/results/thesis_phase3/threshold_metrics.csv) and [aggregate evidence](../ml/results/thesis_phase3/evaluation_summary.json).

The historical grouped CV population SDs were 0.01231439 for logistic regression, 0.00998042 for random forest and 0.01019802 for XGBoost. XGBoost led random forest in two folds. The logistic-regression simplification rule did not apply because its mean ROC-AUC gap exceeded 0.005. There was no post-hoc significance test.
