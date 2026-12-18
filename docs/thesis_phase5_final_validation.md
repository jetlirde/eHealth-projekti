# Phase 5 · Internal discrimination and discharge disposition

18 December 2026 · Final technical corrections for the thesis

**Main result.** On the reused UCI test partition, the full model exceeded the platform model by 0.032048 ROC-AUC. With discharge disposition as the only additional predictor, the experimental model exceeded the platform model by 0.028040. Both paired 95% intervals exclude zero. These are internal comparisons of fixed scores under UCI coding. The results provide no estimate of prospective clinical utility or of predictive performance on Odoo data.

## 1. Cohort, provenance and analysis

The UCI endpoint is the source value `<30` versus `>30` or `NO`, with no distinction between planned and unplanned returns. We used the original primary all-encounter CSV, verified against the [Phase 3](thesis_phase3_ml_validation.md) SHA-256 and fixed assignments. Phase 3 had independently reconstructed all split fields. The patient intersection was again empty. Each eligible hospitalization contributes equally to each metric.

| Ndarja | Shtrime | Pacientë | Pozitive | Negative |
|---|---:|---:|---:|---:|
| Zhvillimi | 79,471 | 55,981 | 9,005 | 70,466 |
| Testimi i brendshëm | 19,845 | 13,996 | 2,298 | 17,547 |

The validated `uci_readmission_v1` full and platform pipelines were loaded after digest verification. Both reproduced the specified six-decimal ROC-AUC values. The only fit was `ml/experiments/phase5/disposition27.joblib`. It used the historical development rows in original order, retaining all 26 platform predictors and inserting `discharge_disposition` between admission type and source, as in the prior feature ablation. Dose change, procedure count and admitting specialty remain absent. No patient key, audit column or split field entered the model.

We reused the original pipeline builder and compared the entire XGBoost configuration with the frozen platform estimator. The 11 numeric inputs use median imputation. The 16 categorical inputs use dense one-hot encoding with minimum frequency 50 and `infrequent_if_exist` handling. Parameters and categories were fitted on development only. XGBoost used 400 trees, depth 3, learning rate 0.05, row and column subsampling 0.8, histogram trees, binary logistic objective, log loss, four threads, seed 42 and positive weight 70,466/9,005. No search, threshold selection or recalibration was performed. [Detailed parameters, hashes and inputs](../ml/results/thesis_phase5/uci.json) document the experiment.

**Prior access matters.** Earlier comparisons and validation had already examined this hold-out. Phase 3 replayed the two raw pipelines. The earlier 27-feature result of 0.6696183521 was the mean across development folds. The present test of that candidate is exploratory and post hoc. It supersedes the blank test cells in the [earlier matrix](historical_results.md). It does not constitute an untouched confirmatory test, temporal evaluation or external validation. The historical drug-screening population remains uncertain, as documented in Phase 3.

## 2. Performance and uncertainty

**Tabela 1. Performanca në testimin e brendshëm.** Positive predictions use the raw positive-class score ≥ 0.50. AP is non-interpolated average precision. ROC-AUC, AP and Brier use continuous scores. Only the classification metrics and counts depend on the threshold.

| Modeli | ROC-AUC | AP | Saktësia | Precizioni | Ndjeshmëria | F1 | Brier |
|---|---:|---:|---:|---:|---:|---:|---:|
| Platforma · 26 | 0.647376 | 0.208737 | 0.643941 | 0.172437 | 0.546127 | 0.262114 | 0.225603 |
| Eksperimental · 27 | 0.675416 | 0.231257 | 0.656488 | 0.184471 | 0.574848 | 0.279311 | 0.219156 |
| I plotë · 30 | 0.679424 | 0.234006 | 0.654472 | 0.185282 | 0.583986 | 0.281312 | 0.218960 |

**Tabela 2. Matricat e konfuzionit.** Rows are actual classes 0 and 1. Columns are predictions 0 and 1. Each matrix totals 19,845 encounters.

| Modeli | Rreshti negativ [TN, FP] | Rreshti pozitiv [FN, TP] |
|---|---:|---:|
| 26 | [11,524, 6,023] | [1,043, 1,255] |
| 27 | [11,707, 5,840] | [977, 1,321] |
| 30 | [11,646, 5,901] | [956, 1,342] |

At this threshold the experiment identified 66 more true positives and produced 183 fewer false positives than the platform model. Its 1,321 true positives came with 5,840 false alarms. AP should be interpreted against prevalence 0.115797. The lower Brier score is favorable relative to the platform model, but all three class-weighted raw scores have much larger squared error than a constant prediction at test prevalence (about 0.1024, descriptive reference only). Treating these scores as calibrated risks would be misleading.

**Tabela 3. ROC-AUC dhe intervalet e besimit 95%.**

| Modeli ose diferenca | Vlera | Kufiri i poshtëm | Kufiri i sipërm |
|---|---:|---:|---:|
| Platforma · 26 | 0.647376 | 0.633390 | 0.661082 |
| Eksperimental · 27 | 0.675416 | 0.662403 | 0.688615 |
| I plotë · 30 | 0.679424 | 0.666408 | 0.692446 |
| 30 − 26 | +0.032048 | +0.025125 | +0.039185 |
| 27 − 26 | +0.028040 | +0.021467 | +0.034766 |

![ROC-AUC dhe diferencat e çiftuara](../ml/results/thesis_phase5/auc_sq.png)

**Bootstrap.** Sort unique patient strings lexicographically. In each of 5,000 unstratified replicates draw 13,996 patients with replacement using NumPy PCG64, seed 42. Every hospitalization of a selected patient receives the patient's draw multiplicity, including all repeat stays and all copies. Encounter totals and class counts can vary. Use identical weights for the three models and subtract within each draw. ROC-AUC gives half credit to tied scores. AP groups tied thresholds. All 5,000 draws had both classes. The bounds are the 2.5th and 97.5th percentiles with linear interpolation. Point estimates use the observed sample.

The intervals reflect patient sampling conditional on these pipelines and the observed source population. They assume independent patient clusters, omit site dependence, refitting and selection uncertainty, and do not correct test reuse or multiple comparisons. Both differences are compatible with a positive internal ranking gain. The 27-input point estimate trails the full model by 0.004009. No equivalence or noninferiority margin was tested. The gain cannot establish a causal effect of disposition or a benefit from changing clinical decisions.

**Tabela 4. Ndryshimet e çiftuara për 27 kundrejt 26 veçorive.**

| Treguesi | Diferenca | IB 95% |
|---|---:|---:|
| Precizioni mesatar | +0.022520 | [0.015766, 0.029907] |
| Saktësia | +0.012547 | [0.007551, 0.017528] |
| Precizioni | +0.012034 | [0.007359, 0.016812] |
| Ndjeshmëria | +0.028721 | [0.013218, 0.044751] |
| F1 | +0.017197 | [0.010169, 0.024294] |
| Brier | −0.006447 | [−0.007283, −0.005630] |

[All 35 estimates and intervals](../ml/results/thesis_phase5/intervals.csv) · [Confusion counts](../ml/results/thesis_phase5/confusion.csv) · [Albanian tables](../ml/results/thesis_phase5/tables_sq.md) · [Vector figure](../ml/results/thesis_phase5/auc_sq.pdf)

## 3. Disposition in the Synthea FHIR exports

**Denominator.** We scanned the 12 available run or sample directories in [the input inventory](../ml/results/thesis_phase5/fhir_inputs.csv). Only five Phase 4 runs form the primary population. These contain 5,739 people, 3,333 with eligible episodes. The [Phase 4](thesis_phase4_synthea_validation.md) rule selects acute IMP encounters, omitting the SNF reason code 25675004. Overlapping encounters and gaps of at most 24 hours form a stay. Admission must fall within complete history, the patient must survive discharge, and 30 days of follow-up must fit before the run cutoff. These are the synthetic index criteria. No UCI diagnosis restriction was imposed.

Across the five batches the reconstructed eligible patient and first-encounter key sets agreed with the archived index files. For disposition we use the component with the latest end time, since this is the episode discharge. No maximum-end ties occurred. We report all components and the original first encounter separately. A populated code requires a nonempty `coding.code` within `Encounter.hospitalization.dischargeDisposition`. Counts for presence and coding agreed. There were no text-only values.

**Tabela 5. Mbulimi sipas emëruesit, grupet 42–46.**

| Popullata | Me kod | Gjithsej | Mbulimi |
|---|---:|---:|---:|
| Të gjitha vizitat | 1,406 | 922,563 | 0.152% |
| Shtrime IMP | 711 | 13,504 | 5.265% |
| Shtrime akute para bashkimit | 711 | 10,359 | 6.864% |
| Shtrime përbërëse të episodeve të pranueshme | 708 | 10,286 | 6.883% |
| Vizita e parë e episodit | 310 | 9,710 | 3.193% |
| Vizita përfundimtare e episodit | 707 | 9,710 | 7.281% |

There were **9,003 missing terminal dispositions** (92.719%). Main terminal counts for seeds 42–46 were 141/1,881, 145/1,893, 148/2,105, 141/1,840 and 132/1,991. The older approximately 0.3% estimate is consistent with **18/6,301 all-class encounters** in the 100-living pilot. That pilot had just 1/94 eligible terminal encounters coded. The 15-file import sample had 6/20 and was copied from the main seed-42 run. Three small configuration checks each had 5/124, the fixed-end check 1/46 and the superseded run 141/1,881. These overlapping or differently configured sources are excluded from the pooled estimate. The three reduced addon test bundles are subsets of the pilot. Their single IMP has no disposition and their truncated histories cannot define a new cohort.

### Coding and missing values

All observed codings used `http://www.nubc.org/patient-discharge`. FHIR R4 defines an optional CodeableConcept with an example binding in the [Encounter definition](https://hl7.org/fhir/R4/encounter-definitions.html#Encounter.hospitalization.dischargeDisposition). The UCI IDs index a separate local dictionary. We compared the exported code and display with `IDS_mapping.csv`, using [ResDAC's historical patient status table](https://resdac.org/cms-data/variables/patient-status) as context only. Exact matches below refer to the destination category. No shared code identity, terminology certification or implemented translation is implied.

**Tabela 6. Përputhja semantike e kodeve.** Counts are for eligible terminal encounters. The [full code table](../ml/results/thesis_phase5/fhir_codes.csv) preserves raw strings, displays, scopes and batch counts. Read codes as text to preserve leading zeros.

| Kodi FHIR | Numri | ID në UCI | Interpretimi |
|---|---:|---|---|
| `01` | 643 | 1 | Routine home/self-care matches home. No evidence for home health (6) or IV care (8). A second home display occurs outside IMP. |
| `1` | 6 | 1, approximate | Unpadded home variant supported by its display. Retain separately in the audit. |
| `02` | 0 | 2 | Short-term hospital destination matches at category level. |
| `04` | 58 | unresolved | Custodial or supportive care does not establish UCI 4 (ICF), 3 (SNF) or 24 (specific facility certification). Do not force a mapping. |
| `41` | 0 | 20, approximate | Death in a facility overlaps the UCI category. Medicaid/hospice qualifications cannot be confirmed. UCI excludes deaths. |
| `50` | 0 | 13 | Home hospice matches the excluded UCI category. |

Among eligible discharges, 643 directly match at the category level, six more have a plausible home interpretation, and 58 remain ambiguous. Treating all absent entries as home or inferring a destination from subsequent care would introduce unsupported information. No mapping was used to score Synthea. The [30-ID UCI dictionary audit](../ml/results/thesis_phase5/uci_disposition.csv) verified the transformed levels for every eligible UCI row. IDs 18, 25 and 26 become the explicit `missing` category, covering 3,741 development and 939 test rows. The UCI exclusions are deaths (11, 19–21), hospice (13–14) and incomplete discharges (9, 12). The absence of an exported FHIR value has no established equivalence to a UCI administrative missing code.

### Temporal evidence

All 9,710 eligible terminal records were marked finished with a valid `period.end`. Among the 707 coded discharges, none supplied `Encounter.meta.lastUpdated`, a version ID, a status history, a disposition extension or a bundle timestamp that could establish earlier recording. The encounter end describes the event. Even a resource [lastUpdated](https://hl7.org/fhir/R4/resource-definitions.html#Meta.lastUpdated) would describe a version change. It does not isolate the first entry of one field.

A separate pass matched `Provenance.target` to the exact encounter URL or relative reference, took the earliest parseable `recorded` timestamp, normalized timestamps to UTC and compared it with that encounter's end. In the five principal runs all **707/707** coded eligible terminal encounters had a linked record **after** discharge, zero at or before discharge and zero without a link. The same pattern held for all 711 coded IMP encounters. A later provenance record cannot prove that a value was unavailable earlier. It also cannot establish that the field was known when scoring would have occurred. Thus **availability at the decision time remains unverified**. See [provenance counts](../ml/results/thesis_phase5/provenance.csv) and [coverage by run and scope](../ml/results/thesis_phase5/fhir_coverage.csv).

## 4. Decision and limitations

The experimental result supports investigating disposition for future data collection. The current synthetic data lack adequate documented coverage, timing and category correspondence. In particular, observed eligible codes do not identify UCI's common SNF or home-health groups. A future evaluation would require contemporaneous recording evidence, site-specific terminology review, a prespecified missing-data policy and independent outcomes. The corrected Odoo extractor, its contract and FastAPI remain at 26 inputs. No 27-feature workflow was integrated or deployed.

**Verification.** Both historical pipelines and the original cohort matched their pinned hashes. Replaying the saved experiment reproduced every interval and confusion count. Tests compared the optimized bootstrap with explicitly copying all rows of sampled patients, including repeated draws, unequal cluster sizes, score ties and the inclusive 0.50 rule. The distribution includes the [reproduction guide](thesis_reproducibility_guide.md). The development database and prior results were left unchanged.

**Open qualifications.** The temporal limitation above cannot be resolved from these exports. The earlier uncertainty about original medication screening, missing historical timing evidence and unavailable pre-change artifacts remains as described in Phases 1–4. No external population was supplied. Phase 5 neither re-estimates historical integration timings nor reruns the Odoo database study.
