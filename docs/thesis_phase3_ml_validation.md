# Phase 3 · UCI readmission model validation

17 December 2026 · Primary cohort with all eligible hospitalizations · `uci_readmission_v1`

## Findings for the thesis

| Requirement | Status | What the evidence supports |
|---|---|---|
| R03 · Splitting and medications | Split verified. Sensitivity check complete. Historical screening population uncertain. | All 99,316 saved assignments agree with independent reconstruction. All eight medication checks yield the same eight retained drugs. |
| R07 · Cross-validation variability | Verified from saved folds | XGBoost met the original rule. Its mean ROC-AUC exceeded random forest by 0.00019456. Random forest led on three of five folds. |
| R08 · Precision–recall and calibration | Raw inference and operating points reproduced. Sigmoid results verified from historical aggregates only. | On 19,845 held-out hospitalizations, Average Precision was 0.234006 for the full model and 0.208737 for the platform model. Positive prevalence was 0.115797. |

This analysis extends [the historical analysis](feature_mapping_source.md) and preserves [the Phase 2 integration findings](thesis_phase2_odoo_validation.md). It uses the historical UCI hold-out again for verification. It provides no new external test population. All model, feature and threshold decisions were already fixed. Phase 3 performed inference and arithmetic checks only. No classifier, calibrator or diagnostic regression was fitted.

## R03 · Population and splitting

### Unit of analysis and outcome

One row represents one hospitalization. A person can contribute several rows. The binary target `readmitted_30d` equals 1 for the source category `<30` and 0 for `>30` or `NO`. The source category alone cannot distinguish planned from unplanned returns. All performance measures here weight hospitalizations equally.

The source contains 101,766 rows for 71,518 people. Ordered exclusions removed 1,652 expired discharges (codes 11, 19, 20, 21), 771 hospice discharges (13, 14), 24 records without a completed discharge (9, 12) and 3 records with invalid gender. The primary cohort keeps every remaining hospitalization.

### Deterministic patient assignment

1. Use the patient key as a string. Before exclusions, group all raw rows by patient. Form two strata according to whether any raw row for that patient has `<30`. The strata contain 8,834 and 62,684 patients respectively. This uses outcomes for stratification only.
2. Within each stratum, sort patients ascending by `hashlib.sha256(f'42:{patient}'.encode()).hexdigest()`. The UTF-8 hash input uses seed 42 and the original string key. The implementation is a custom splitter.
3. For stratum size `n`, assign the first `n_test = round(0.2 * n)` patients to test (1,767 and 12,537 before exclusions). For zero-based sorted position `i >= n_test` assign development fold `(i - n_test) % 5`. Restart the sequence for each stratum. Filtering can remove whole patients, so the final proportions need only approximate 80/20.
4. Each retained encounter inherits the assignment. The saved `holdout` value `train` denotes development. `test` rows have no fold. For each fold 0 through 4, validation uses that fold and training uses the other four development folds. The test rows stay outside all five passes.

Phase 3 independently computed expected membership in memory and compared it to both saved fields for every eligible row. All matched. The analysis used the original saved masks. Development and hold-out shared **zero patients**. Each of the five validation sets also shared **zero patients** with its training complement.

| Partition | Hospitalizations | Patients | Positive | Negative |
|---|---:|---:|---:|---:|
| Eligible | 99,316 | 69,977 | 11,303 | 88,013 |
| Development | 79,471 | 55,981 | 9,005 | 70,466 |
| ↳ Validation 0 | 16,058 | 11,206 | 1,829 | 14,229 |
| ↳ Validation 1 | 15,980 | 11,205 | 1,829 | 14,151 |
| ↳ Validation 2 | 15,813 | 11,200 | 1,796 | 14,017 |
| ↳ Validation 3 | 15,765 | 11,170 | 1,785 | 13,980 |
| ↳ Validation 4 | 15,855 | 11,200 | 1,766 | 14,089 |
| Hold-out | 19,845 | 13,996 | 2,298 | 17,547 |

The five indented rows partition development. They are included in the development total. Grouping prevents a patient from appearing on both sides of an evaluation. Repeated observations can remain within a partition. This design does not measure performance in a later period or at a new hospital.

### Historical training and preprocessing

The original comparison fitted a new scikit-learn `Pipeline` with a `ColumnTransformer` on each training complement. Numeric medians, scaling parameters, one-hot categories and rare-category groupings were learned from training rows. Logistic regression applied `log1p` to the three prior outpatient, emergency and inpatient counts after median imputation and standardized numeric inputs. The tree pipelines used median imputation. The common encoder used `min_frequency=50`, `handle_unknown='infrequent_if_exist'` and `sparse_output=False`.

Logistic regression and random forest used balanced class weights. XGBoost used `scale_pos_weight` equal to training negatives divided by training positives. The tree estimators used `random_state=42`. Logistic regression had no explicit random state. Patient and encounter keys, partition fields, outcome fields and the race audit variable were excluded from predictors. Both final saved pipelines were fitted on development only. The upstream drug list was fixed separately.

### Medication selection and sensitivity analysis

The preprocessor fixes eight medication columns. The documented rule retains a drug if at least 1% of encounter rows have a value other than `No`. `Steady`, `Up` and `Down` all count. For each drug we checked `100 × count >= number of rows` without rounding. The retained columns preserve the drug status in lowercase. `rare_diabetes_medications` counts how many of the other 15 drugs are present on that row.

**Historical evidence.** The raw-data audit describes drug frequencies across the full source. The preprocessing code supplies constants and the rule. The original selection run and denominator were not recorded. A full-population screen could have used hold-out covariate frequencies. There is no evidence of outcome-based drug selection. The historical evidence supports neither a development-only nor a per-fold selection claim.

**Post-hoc check.** Each eligible row was matched to the original 23 medication fields by its unique encounter key, with patient and label agreement checked in memory. The table reports count and percentage of rows within each population. Both plausible full-population denominators are shown because the original screening population is uncertain. The last column describes the fixed representation.

| Source medication | Raw (101,766) | Eligible (99,316) | Development (79,471) | Separate feature |
|---|---:|---:|---:|---|
| metformin | 19,988 (19.6411%) | 19,838 (19.9746%) | 15,829 (19.9180%) | `med_metformin` |
| repaglinide | 1,539 (1.5123%) | 1,518 (1.5285%) | 1,186 (1.4924%) | `med_repaglinide` |
| nateglinide | 703 (0.6908%) | 689 (0.6937%) | 542 (0.6820%) | Pooled |
| chlorpropamide | 86 (0.0845%) | 85 (0.0856%) | 68 (0.0856%) | Pooled |
| glimepiride | 5,191 (5.1009%) | 5,122 (5.1573%) | 4,063 (5.1126%) | `med_glimepiride` |
| acetohexamide | 1 (0.0010%) | 1 (0.0010%) | 1 (0.0013%) | Pooled |
| glipizide | 12,686 (12.4659%) | 12,527 (12.6133%) | 9,885 (12.4385%) | `med_glipizide` |
| glyburide | 10,650 (10.4652%) | 10,520 (10.5925%) | 8,328 (10.4793%) | `med_glyburide` |
| tolbutamide | 23 (0.0226%) | 21 (0.0211%) | 15 (0.0189%) | Pooled |
| pioglitazone | 7,328 (7.2008%) | 7,254 (7.3040%) | 5,783 (7.2769%) | `med_pioglitazone` |
| rosiglitazone | 6,365 (6.2545%) | 6,301 (6.3444%) | 5,098 (6.4149%) | `med_rosiglitazone` |
| acarbose | 308 (0.3027%) | 305 (0.3071%) | 244 (0.3070%) | Pooled |
| miglitol | 38 (0.0373%) | 38 (0.0383%) | 29 (0.0365%) | Pooled |
| troglitazone | 3 (0.0029%) | 3 (0.0030%) | 3 (0.0038%) | Pooled |
| tolazamide | 39 (0.0383%) | 39 (0.0393%) | 30 (0.0377%) | Pooled |
| examide | 0 (0.0000%) | 0 (0.0000%) | 0 (0.0000%) | Pooled |
| citoglipton | 0 (0.0000%) | 0 (0.0000%) | 0 (0.0000%) | Pooled |
| insulin | 54,383 (53.4393%) | 52,950 (53.3147%) | 42,498 (53.4761%) | `med_insulin` |
| glyburide-metformin | 706 (0.6937%) | 698 (0.7028%) | 559 (0.7034%) | Pooled |
| glipizide-metformin | 13 (0.0128%) | 13 (0.0131%) | 7 (0.0088%) | Pooled |
| glimepiride-pioglitazone | 1 (0.0010%) | 1 (0.0010%) | 1 (0.0013%) | Pooled |
| metformin-rosiglitazone | 2 (0.0020%) | 2 (0.0020%) | 1 (0.0013%) | Pooled |
| metformin-pioglitazone | 1 (0.0010%) | 1 (0.0010%) | 1 (0.0013%) | Pooled |

Development required at least 795 rows. Repaglinide, the least frequent retained drug, appeared in 1,186 rows. Glyburide-metformin, the most frequent excluded drug, appeared in 559. In each of the three populations **12** of the 15 pooled drugs fell below 0.1%. The comment in `uci_preprocessing.py` gives 13. Nateglinide, acarbose and glyburide-metformin account for the three exceptions.

| Validation fold omitted | Training rows | Minimum count for 1% | Smallest retained count | Largest pooled count | Same eight |
|---|---:|---:|---:|---:|---|
| 0 | 63,413 | 635 | 985 | 452 | Yes |
| 1 | 63,491 | 635 | 929 | 437 | Yes |
| 2 | 63,658 | 637 | 945 | 459 | Yes |
| 3 | 63,706 | 638 | 931 | 451 | Yes |
| 4 | 63,616 | 637 | 954 | 449 | Yes |

All eight populations gave exactly the fixed feature set. Consequently the complementary pool also stayed the same. Restricting the denominator would have left these columns unchanged in this cohort. It cannot recover the original selection procedure or establish stability elsewhere. A future prospective evaluation should record the denominator and perform any data-driven screening inside each training partition.

## R07 · Development ROC-AUC by fold

These are the archived full-input configurations. Logistic regression used `C=0.1`. Random forest used 300 trees, maximum depth 20 and minimum leaf size 20. XGBoost used 400 trees, maximum depth 3 and learning rate 0.05. Each series comes from the configuration matching the original `best` record, with folds paired by their stored indices.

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

Each fold has weight 1/5. The mean is the arithmetic mean and SD uses `ddof=0`, with divisor 5. Minima and maxima refer to the five values in the same column. Model scores above are rounded to ten decimal places. Paired differences use exact subtraction of the stored decimal fold scores before rounding. The mean paired difference is **+0.00019456227188088**. Subtracting the two archived floating-point means (0.6695013935801483 and 0.6693068313082674) gives 0.0001945622718808604 in binary floating-point arithmetic. The negligible difference comes from numerical precision.

The original rule selected the highest mean CV ROC-AUC within each family, then the highest across families, with a preference for logistic regression if it trailed by at most 0.005 ROC-AUC **and** 0.01 F1. Its ROC-AUC gap of 0.00690201 exceeded the tolerance even though its F1 gap was only 0.00214350. No similar preference applied to random forest. XGBoost therefore met the rule. It led random forest on folds 0 and 3 only. The training sets overlap and the same folds informed hyperparameter choice. The observed difference is descriptive. No significance test was conducted and superiority has not been established.

[Full-precision CSV](../ml/results/thesis_phase3/cross_validation_metrics.csv) · [Standalone Markdown table](../ml/results/thesis_phase3/cross_validation_metrics.md)

## R08 · Precision–recall on the unchanged hold-out

### Inference and validation gates

The generator checks SHA-256 values before deserializing the two frozen artifacts. It verifies dataset provenance, training library versions, the selected XGBoost parameters and the `uci_readmission_v1` version against the historical files. The full-model hash is the measured audit reference. The platform hash also matches the Odoo contract.

| Frozen input | SHA-256 |
|---|---|
| `diabetic_data.csv` | `0689e7ec031237dc63031b938805c48377748761a3b26acab621567afa24df97` |
| `uci_readmission.csv` | `391c9425c9028b94e1342ea47a4033e7566af9ebe099c0df39dff2b6effd447a` |
| `full.joblib` | `48ec49d4d34f5717ff4d8528e25f49054caef036169b2db04c44b71493f7797e` |
| `platform.joblib` | `936d5992cd97bfe9cd811ff82622eef6a6348d47adf6f6acd3a1030df9bd9419` |

The original loader treats only empty cells as missing, preserving categorical strings such as `none` and `missing`. The program verifies unique encounter keys, source patient matches, original labels and binary targets, and the unchanged test order. Both input frames and labels use the same ordered test rows. The numeric and categorical names, sequence and counts agree with the saved metadata, source lists and fitted transformer. The platform contract additionally agrees on names, types and categorical levels. The platform pipeline omits `num_procedures`, `medical_specialty`, `diabetes_medication_change` and `discharge_disposition`.

Each saved pipeline applies its own fitted preprocessing through `predict_proba`. Both class arrays are `[0, 1]`, so column 1 corresponds to `<30`. All 19,845 rows per model returned two finite values in [0, 1], each pair summing to 1 within absolute tolerance 10⁻⁷. Scores were used at their returned precision, converted to float64 without display rounding. The class-weighted outputs serve as raw ranking scores.

Before plotting, the generator requires exact confusion counts and agreement within **absolute error 10⁻¹²** for the unrounded archived ROC-AUC, accuracy, precision, recall, F1, raw Brier, mean score and raw expected calibration error (ECE). All comparisons passed. Specificity was calculated directly from the counts. No confusion matrix was used to reconstruct a curve.

### Results and interpretation

| XGBoost pipeline | Inputs | Distinct scores | ROC-AUC | Average Precision | AP above prevalence |
|---|---:|---:|---:|---:|---:|
| Full | 30 | 19,821 | 0.679424247290 | 0.234005822753 | 0.118208392670 |
| Platform | 26 | 19,806 | 0.647375917361 | 0.208737092454 | 0.092939662371 |

The no-skill precision baseline is the actual positive fraction, **2,298 / 19,845 = 0.11579743008314437** (11.58%). Both models ranked positive hospitalizations above this reference on average. Full-model AP exceeded platform AP by **0.02526873** on these same rows. This comparison describes the two complete pipelines. It cannot isolate the causal contribution of any one omitted feature. Precision fluctuates at very low recall because only a few rows are flagged. As recall approaches 1, including nearly the entire cohort brings precision back toward prevalence.

The analysis used scikit-learn `roc_auc_score`, `precision_recall_curve(pos_label=1, drop_intermediate=False)` and `average_precision_score(pos_label=1)` on raw scores. At each distinct score, all ties enter together. With the returned decreasing recalls, AP is `Σ (Rᵢ − Rᵢ₊₁) Pᵢ`. The last point (recall 0, precision 1) is a plotting endpoint without a threshold. AP weights precision by increases in recall when moving from high to low thresholds. Trapezoidal integration would linearly interpolate between points and gives a different definition. Here the step curve uses all observed score groups. Direct threshold counts locate the full-model markers.

![Precision–recall curves for the two frozen XGBoost models on the UCI hold-out, with prevalence and the full-model operating points.](../ml/results/thesis_phase3/precision_recall_curve.png)

*Kurbat e precizionit dhe të ndjeshmërisë për modelet XGBoost me 30 dhe 26 tipare në grupin e testimit UCI (19 845 shtrime, 2 298 raste pozitive). Vija me pika tregon prevalencën. Rrethi dhe rombi shënojnë pragjet 0,50 dhe 0,55 të modelit të plotë, të zbatuara mbi rezultatet e pakalibruara.*

[Vector PDF](../ml/results/thesis_phase3/precision_recall_curve.pdf) · [Vector SVG](../ml/results/thesis_phase3/precision_recall_curve.svg) · [400 DPI PNG](../ml/results/thesis_phase3/precision_recall_curve.png)

### Operating points

A score greater than or equal to the stated threshold flags a hospitalization. The artifact records 0.50. The historical validation chose 0.55 for the full model using raw development out-of-fold (OOF) predictions. It evaluated 0.30 through 0.70 in increments of 0.05 and maximized the unweighted mean fold F1 rounded to four decimals, breaking ties by proximity to 0.50. The stored development means were 0.2831695235 at 0.55 and 0.2757404200 at 0.50. Phase 3 evaluated only the requested pre-existing operating points.

| Model | Threshold | TN | FP | FN | TP | Flagged |
|---|---:|---:|---:|---:|---:|---:|
| Full | 0.50 | 11,646 | 5,901 | 956 | 1,342 | 7,243 |
| Full | 0.55 | 13,741 | 3,806 | 1,242 | 1,056 | 4,862 |
| Platform | 0.50 | 11,524 | 6,023 | 1,043 | 1,255 | 7,278 |

| Model | Threshold | Accuracy | Precision | Recall | F1 | Specificity |
|---|---:|---:|---:|---:|---:|---:|
| Full | 0.50 | 0.654472159234 | 0.185282341571 | 0.583986074848 | 0.281312231422 | 0.663703197128 |
| Full | 0.55 | 0.745628621819 | 0.217194570136 | 0.459530026110 | 0.294972067039 | 0.783096825668 |
| Platform | 0.50 | 0.643940539179 | 0.172437482825 | 0.546127067015 | 0.262113617377 | 0.656750441671 |

The denominators are all rows for accuracy, flagged rows for precision, actual positives for recall and actual negatives for specificity. The respective numerators are TP + TN, TP, TP and TN. F1 equals `2TP / (2TP + FP + FN)`. The [threshold CSV](../ml/results/thesis_phase3/threshold_metrics.csv) preserves the unrounded values.

**Full model, 0.55 minus 0.50.** F1 rose by 0.013659835617 and precision by 0.031912228565. Recall fell by 0.124456048738, or 12.45 percentage points. The higher cutoff flagged 2,381 fewer rows, avoiding 2,095 false positives at the cost of **286 additional missed readmissions** (956 to 1,242 false negatives). These are positive index hospitalizations, potentially including repeated patients. Even at 0.55 only 21.72% of flagged rows were positive and 54.05% of positives were missed.

The higher F1 reflects the historical objective. It gives no information about the relative clinical costs of a missed readmission and an unnecessary intervention, local staffing capacity or the effect of acting on an alert. The cutoffs apply to raw scores. Neither cutoff has been validated as a clinical decision rule or a percentage risk.

## R08 · What can be verified about calibration

### Historical procedure

1. For each model variant, the original validation code took the selected hyperparameters and generated base OOF scores on the five saved patient-grouped development folds. Each validation patient was scored by a base model learned on the other four folds. The final hold-out was outside these fits.
2. The Platt-style sigmoid was `LogisticRegression(C=1e6, max_iter=1000)` with the remaining scikit-learn defaults, including an intercept. Its single input was the untransformed positive-class score `s` reshaped to one column. The returned probability was `sigmoid(a + b × s)` from column 1. The input was neither an XGBoost margin nor a logit. The comparator was `IsotonicRegression(out_of_bounds='clip', y_min=0.0, y_max=1.0)`.
3. For each fold, each map used OOF score–label pairs from the other four folds to predict that fold. The historical code pooled the resulting predictions and selected the lower development Brier of the two maps separately for each model. Sigmoid won both comparisons. The selected map was fitted on all development OOF pairs and applied to the corresponding frozen pipeline's hold-out scores. Hold-out labels did not train or select the mapping.
4. This was cross-fitting with incomplete nesting. A base model producing calibration inputs for another fold could have learned from patients in the fold currently being assessed. The same development folds informed hyperparameter choice. Those dependencies can make development performance optimistic. The hold-out was separate from fitting and selection but was accessed in the original comparison, later validation and this verification.

### Metrics and provenance

For the archived calibration metrics, probabilities were clipped to [10⁻⁶, 1 − 10⁻⁶]. Brier is the mean of `(p − y)²`. A predictor constant at the evaluation prevalence π has reference Brier `π(1 − π)`, here 0.10238838526928366. Brier skill is `1 − Brier / reference`. Calibration-in-the-large in this implementation is mean prediction minus observed prevalence.

ECE uses 11 empirical quantile edges at 0%, 10%, …, 100%. Duplicated edges collapse. The bin index is `searchsorted(edges, p, side='right') − 1` clipped to the available range. For each nonempty bin, multiply the absolute difference between mean prediction and observed rate by its share of all rows, then sum. The archived **diagnostic slope** is the coefficient from a separate `LogisticRegression(C=1e6, max_iter=1000)` of labels on `log(p / (1 − p))` within the evaluated sample. That evaluation used its labels to estimate a diagnostic intercept and slope. Neither coefficient recovers the fitted Platt map.

| Evidence class | Available evidence | Limit |
|---|---|---|
| A · Independently reproduced | Both raw test ROC-AUCs, operating points, mean scores, raw Brier and ECE. PR coordinates and AP calculated from frozen inference. | Applies to the saved UCI cohort and uncalibrated scores. |
| B · Historical evidence | Saved fold scores and derived summaries, original threshold rule, development calibration comparisons, chosen methods, test sigmoid metrics and all diagnostic slopes. | Aggregate values checked against the stored results and implementation. No calibration refit. |
| C · Unavailable for independent replay | Original development OOF vectors, fitted sigmoid maps or coefficients and individual calibrated test scores were unavailable. | Replaying the map needs the original map or additional fitting. Recomputing slopes also requires fitting. Historical summaries and bin means cannot replace these inputs. |

| Model | Development raw Brier (B) | Sigmoid Brier (B) | Isotonic Brier (B) | Hold-out raw Brier (A) | Hold-out sigmoid Brier (B) |
|---|---:|---:|---:|---:|---:|
| Full | 0.221134451731 | 0.095977824158 | 0.096048382755 | 0.218959633841 | 0.097133449071 |
| Platform | 0.226782737182 | 0.097183340056 | 0.097248115150 | 0.225602765779 | 0.098745500840 |

The first three columns of Brier values use pooled development predictions. Hold-out diagnostics below use the same 2,298 observed positives for each model.

| Model and score | Mean prediction | ECE | Diagnostic slope (B) |
|---|---:|---:|---:|
| Full raw (A) | 0.4575133680 | 0.3417159379 | 1.1054578881 |
| Full sigmoid (B) | 0.1126472882 | 0.0064993208 | 1.0789527399 |
| Platform raw (A) | 0.4653395957 | 0.3495421657 | 1.0159715997 |
| Platform sigmoid (B) | 0.1128530214 | 0.0060627326 | 1.0480368979 |

Both raw mean scores greatly exceed the observed 0.115797 prevalence. The historical sigmoid Brier scores were lower than the constant reference, with skill 0.05132 and 0.03558 respectively. The historical sigmoid results passed the project's internal checks of positive skill, absolute mean error ≤0.01, slope from 0.8 to 1.2 and ECE ≤0.02. These results concern experimental calibration on UCI. They establish neither clinical utility nor transportability to another population.

**Odoo boundary.** The service exposes the uncalibrated 26-input ranking score. The stored `risk_score` must not be interpreted as an individual probability or used to imply that an experimental sigmoid was deployed. Phase 3 left the service and Odoo unchanged.

## Reproduction and quality assurance

From the project root, use the existing local ML environment and the unchanged data, artifacts and historical result files listed below. The verified run used Python 3.12.2, scikit-learn 1.9.1, XGBoost 3.4.1, NumPy 2.5.5, pandas 3.1.1, joblib 1.6.0, Matplotlib 3.11.2 and Pillow 13.0.0. See `requirements-ml.lock.txt`. Run only the Phase 3 entry points.

```powershell
.\.venv-ml\Scripts\python.exe -B ml\src\thesis_phase3.py
.\.venv-ml\Scripts\python.exe -B ml\tests\test_thesis_phase3.py -v
```

The [generator](../ml/src/thesis_phase3.py) writes seven files under `ml/results/thesis_phase3/`. Repeating it replaces only those Phase 3 outputs. The [aggregate JSON](../ml/results/thesis_phase3/evaluation_summary.json) contains input hashes, population and drug counts, selected configurations, fold values, inference, historical calibration summaries, operating points and changes. The repository ignores this results directory. Keep a local copy of the exports alongside the report for review.

The [focused tests](../ml/tests/test_thesis_phase3.py) compare a fresh inference run to the exports. Independent checks group descending scores at ties and reconstruct every precision and recall coordinate from cumulative counts, then calculate AP from the added positives per group. They also recompute operating metrics from the integer cells, check prevalence, compare the tables with this report and verify figure formats. Population, label, schema, version, score validity and checksum checks run during evaluation. The privacy checks cover the aggregate schema and identifier field names. No row-level keys, labels or patient score lists are exported.

**QA results.** The focused suite ran 13 tests. All 13 passed, with 0 failures, 0 errors and 0 skips. Two consecutive runs generated byte-identical copies of all seven outputs. The PDF and PNG were visually checked for legible text, axis limits, legend and marker placement. The PNG measures 3,280 × 2,340 pixels at 400 DPI.

The generator compares file inventories and SHA-256 digests for the frozen model directory and both historical results directories before and after export. The eight pinned source inputs are also checked. Neither historical outputs nor frozen artifacts changed. No historical training or validation entry point was executed.

## Evidence and remaining gaps

Paths are project-relative. For source line ranges before the documentation cleanup, see revision `2868042`.

| Evidence | Files and relevant locations |
|---|---|
| Prior findings and limits | `docs/feature_mapping_source.md` lines 75–107 and 225–281. `docs/thesis_phase2_odoo_validation.md` lines 3–14 and 204–206. |
| Source and fixed cohort | `data/uci_diabetes/raw/diabetic_data.csv` and `data/uci_diabetes/raw/MANIFEST.json`. Under `data/processed/ml/uci_diabetes/primary_all_encounters/`, see `uci_readmission.csv` and `cohort_report.json` lines 3–59 and 149–194. |
| Target, split and drugs | `ml/src/uci_preprocessing.py` lines 27–49, 79–91, 179–195, 238–274 and 363–378. `ml/src/uci_readmission_data.py` lines 45–49 and 109–194. The historical `uci_readmission_dataset` notes (lines 154–155) are unavailable. See the [medication selection audit](#medication-selection-and-sensitivity-analysis). |
| Model comparison | `ml/src/uci_models.py` lines 54–76, 84–193 and 253–317. `ml/results/uci_model_comparison/results.json` lines 2–77, 248–287, 608–647, 970–1009, 1256–1350 and 1426–1451. |
| Frozen pipelines | `ml/models/uci_readmission_v1/` contains `full.joblib`, `platform.joblib` and `metadata.json` (lines 4–226 and 236–248). |
| Calibration and thresholds | `ml/src/uci_validation.py` lines 40–44, 52–100, 105–120 and 182–235. `ml/results/final_validation/model_validation.json` lines 2–69, 116–445, 446–774, 776–862 and 863–910. |
| Application boundary | `ml/service/readmission_service.py` lines 49, 121–130 and 169–176. Under `odoo/custom_addons/ehealth_core/`, see `services/readmission_model_contract.json` lines 1–263 and `models/ehealth_encounter_readmission.py` lines 20–23 and 60–80. |

The unresolved historical questions concern the original medication-screen denominator and independent recovery of the calibration maps. The saved fold data also do not establish statistical superiority. External performance, clinical costs, intervention effects and decision safety remain unevaluated. These limits apply even though all requested raw metrics matched the archive.
