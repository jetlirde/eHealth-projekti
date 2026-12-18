# Phase 4 · Synthea evidence reconstruction

17 December 2026 · Synthea evaluation · Stage 1, five completed batches

**R10 is technically complete for a descriptive reconstruction and the recorded suitability decision.** The five runs yielded 82 initially labelled unplanned positives in 9,710 eligible hospitalizations (0.84449%). All 82 can be accounted for without changing a label. The evidence cannot establish individual intent, clinical urgency or the exact simulator branch for each event.

The local protocol failed two statistical feasibility checks and both simulator-structure checks. No Synthea predictive models were trained. The defensible thesis conclusion is that this particular population and endpoint failed the project's suitability requirements. The FHIR data still supported software testing. The UCI experiments address a different population and endpoint.

## Provenance and batch reconstruction

The original study used an existing pilot and four later batches. Phase 4 read existing manifests, logs, metadata, reference labels, feature files and the encounter resources for the positive returns. It reconstructed the original folds and lookup from saved inputs. It did not generate patients, recreate feature datasets, train classifiers, fit calibration maps, access databases or change the application. See the [batch CSV](../ml/results/thesis_phase4/synthea_batches.csv) for the full configuration and counts.

| Batch | Population / clinician seed | Target / living | Exported | Deceased | People with acute / eligible episodes | Acute episodes | Death / short follow-up | Eligible | Initial positives | All-cause |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 42 / 42 | 1,000 / 1,000 | 1,131 | 131 | 656 / 654 | 1,893 | 9 / 3 | 1,881 | 11 | 70 |
| 2 | 43 / 43 | 1,000 / 1,000 | 1,158 | 158 | 663 / 660 | 1,906 | 6 / 7 | 1,893 | 24 | 104 |
| 3 | 44 / 44 | 1,000 / 1,000 | 1,164 | 164 | 685 / 683 | 2,120 | 10 / 5 | 2,105 | 12 | 208 |
| 4 | 45 / 45 | 1,000 / 1,000 | 1,141 | 141 | 681 / 676 | 1,850 | 2 / 8 | 1,840 | 21 | 135 |
| 5 | 46 / 46 | 1,000 / 1,000 | 1,145 | 145 | 662 / 660 | 2,005 | 10 / 4 | 1,991 | 14 | 140 |
| Total | — | 5,000 / 5,000 | 5,739 | 739 | 3,347 / 3,333 | 9,774 | 37 / 27 | 9,710 | 82 | 657 |

**Version and coverage.** The project, run directories and JAR paths use `4.0.0`. The five Synthea-generated metadata files, plus `version.txt` and `META-INF/MANIFEST.MF` inside the currently referenced JARs, report `v3.4.0-18-ga07a65555`. Both current files have SHA-256 `ed43c20ad40ba5c3bc724503a5af032715fe3c491620b766148e7c2361e6ecc1`. The manifests lack a generation-time binary digest. Retain both strings with their provenance. There is no evidence of two different builds across these batches, and the current binary cannot establish historical byte identity.

Every manifest specifies reference and end date **2026-11-22**, full lifetime export (`years_of_history=0`), a population seed and a matching clinician seed. No further generation seed is documented. Metadata records Massachusetts, all modules and Java 21.0.13.1. Commands enable FHIR transaction bundles, US Core 6.1.0, hospital, practitioner and metadata output. They disable bulk and CSV output and exclude Claim and ExplanationOfBenefit. These are exporter settings, with no assertion of formal profile conformance.

| Seed | Start UTC | Runtime reported by generator | Threads | Maximum heap | Collector evidence |
|---:|---|---:|---:|---|---|
| 42 | 2026-11-23 14:22:05 | 209 s | 4 | 3g | G1 reported only, flag unverified |
| 43 | 2026-12-03 20:23:53 | 1,156 s | 1 | 1200m | SerialGC in log |
| 44 | 2026-12-03 20:51:02 | 451 s | 1 | 1200m | SerialGC in log |
| 45 | 2026-12-03 21:06:47 | 423 s | 1 | 1200m | SerialGC in log |
| 46 | 2026-12-03 21:20:57 | 521 s | 1 | 1200m | SerialGC in log |

**Execution limits.** The pilot predates the extension and its manifest points to earlier locations. The historical evaluation describes a separate failed single 5,000-patient attempt due to a JVM memory commit limit. That partial attempt contributes no data. It attributes the longer seed-43 run to paging. The extension used lower resource limits. An earlier pilot settings comparison is indirect evidence only. The planned matching settings check was never run. Neither configuration equivalence nor interchangeability with a single run is established. The historical evaluation (line 94) reports 1,141–1,164 exported patients for the four extension seeds alone. Including the pilot gives **1,131–1,164**.

## Cohort and label definitions

**Encounter selection.** Resolve the subject to a patient and require parseable start and end instants with end at or after start. The historical script selects class `IMP` and removes skilled nursing using reason `25675004`. Emergency, ambulatory and other non-IMP visits do not themselves constitute a return. The original labeler has no additional final-status restriction. Encounter type and reason come from the first SNOMED coding of their respective lists. No diabetes, adulthood or minimum stay restriction applies.

**Index construction.** Sort acute encounters within each patient by start. Merge an overlap, a touching interval or a gap of at most 24 hours into the current episode, extending its end to the maximum end seen. Apply the rule repeatedly to the current extended end. This treats close transfers and continuations as one hospitalization without verifying intent. Each episode takes its first encounter's type and reason, starts on the first admission and ends at the merged discharge. Every eligible episode, including a planned one, can be an index. A return can later serve as another index.

**Eligibility and mortality.** Exclude admissions before the complete-history boundary first. With lifetime history this removed none. Then exclude death on or before episode discharge. Next require discharge plus 30 elapsed days at or before **2026-11-22 00:00 UTC**. Exactly 30 days of potential follow-up suffices. Death in the open-left, closed-right interval after discharge through day 30 flags a competing event. These 97 flags remain in the eligible population and are no additional subtraction. Subsequent death alone does not create a positive.

**Outcomes.** All-cause tests whether the next acute episode begins within 30 days of discharge, inclusive. The primary definition looks forward to the first acute episode whose first encounter is outside the planned list, skipping any intervening planned episodes, with the same inclusive limit. A later return need not itself qualify for a new index. The code treats transplant types `305432006` and `308251003`, rehabilitation type `56876005`, and type `185347001` with any of the following chemotherapy reasons as planned.

`424132000`, `425048006`, `422968005`, `423121009`, `67811000119102`, `67821000119109`, `67831000119107`, `67841000119103`, `91861009`.

Unmatched means initially labelled unplanned. Scheduled and miscoded care can pass the filter. UCI instead supplies the category `<30` as positive and `>30` or `NO` as negative. Its exact day-30 timing and planning status cannot be recovered. The UCI primary cohort counts eligible encounters without applying the Synthea merger. The two rates should not be interpreted as equivalent measures of clinical risk.

### Cohort flow

Rows switch units deliberately. Percentages use the denominator in their own row. The two outcomes and the competing-death measure overlap.

| Measure | Unit | Count | Denominator | Percent |
|---|---|---:|---:|---:|
| Living target achieved | patients | 5,000 | 5,739 | 87.12319% |
| Deceased exported | patients | 739 | 5,739 | 12.87681% |
| All exported | patients | 5,739 | 5,739 | 100.00000% |
| With acute episode | patients | 3,347 | 5,739 | 58.32026% |
| With eligible index | patients | 3,333 | 3,347 | 99.58171% |
| Inpatient class | encounters | 13,504 | 13,504 | 100.00000% |
| Skilled nursing removed | encounters | 3,145 | 13,504 | 23.28940% |
| Acute before merging | encounters | 10,359 | 13,504 | 76.71060% |
| Additional components merged | encounters | 585 | 10,359 | 5.64726% |
| Initial acute episodes | episodes | 9,774 | 9,774 | 100.00000% |
| Death by discharge | episodes | 37 | 9,774 | 0.37856% |
| Inadequate follow-up | episodes | 27 | 9,774 | 0.27624% |
| Eligible index episodes | episodes | 9,710 | 9,774 | 99.34520% |
| Initial unplanned positives | episodes | 82 | 9,710 | 0.84449% |
| Initial negatives | episodes | 9,628 | 9,710 | 99.15551% |
| With initial positive | patients | 73 | 3,333 | 2.19022% |
| All-cause positives | episodes | 657 | 9,710 | 6.76622% |
| All-cause negatives | episodes | 9,053 | 9,710 | 93.23378% |
| With all-cause positive | patients | 123 | 3,333 | 3.69037% |
| Death within 30 days after discharge | episodes | 97 | 9,710 | 0.99897% |

The total exported is 5,000 living plus 739 deceased. Of 3,347 people with acute episodes, 14 had no eligible index. The 585 merged components reduce 10,359 acute encounters to 9,774 episodes. Removing 37 + 27 leaves **9,710 = 82 + 9,628 = 657 + 9,053**. The 657 all-cause positives comprise 568 chemotherapy, 4 rehabilitation, 3 transplant and 82 unmatched next admissions. All 82 initially positive rows had the same immediate and first unmatched return in these data. There were 82 distinct return encounters in 73 patients. These counts do not add to 657 a second time. [Cohort CSV](../ml/results/thesis_phase4/synthea_cohort_flow.csv)

## Original grouped evaluation and reconstructed fold sizes

All five feature files matched the archived SHA-256 values. Both binary labels agreed on every eligible patient–index pair across the reference and feature files. The two pipelines share outcome logic. Agreement establishes consistency. No patient key recurred across batches. Preserve the feature CSV row order and concatenate seeds 42 through 46. For each repeat, use `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)` on the pooled primary outcome, grouping by `split_group`, verified equal to the patient key.

The archive preserves positive counts by fold. Patient totals, row counts, negatives and rates below are **exact reconstructions** from the historical splitter and inputs. They are neither estimates nor individually archived membership lists. The repeated random states happen to match the population seeds. Each repeat covers the entire cohort, with no patient crossing its training and test partitions.

| Repeat | Random state | Test fold | Patients | Eligible episodes | Positive | Negative | Positive % |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 42 | 0 | 666 | 1,943 | 17 | 1,926 | 0.87494% |
| 1 | 42 | 1 | 667 | 1,942 | 17 | 1,925 | 0.87539% |
| 1 | 42 | 2 | 667 | 1,941 | 16 | 1,925 | 0.82432% |
| 1 | 42 | 3 | 665 | 1,941 | 16 | 1,925 | 0.82432% |
| 1 | 42 | 4 | 668 | 1,943 | 16 | 1,927 | 0.82347% |
| 2 | 43 | 0 | 666 | 1,943 | 17 | 1,926 | 0.87494% |
| 2 | 43 | 1 | 667 | 1,942 | 17 | 1,925 | 0.87539% |
| 2 | 43 | 2 | 666 | 1,941 | 16 | 1,925 | 0.82432% |
| 2 | 43 | 3 | 665 | 1,941 | 16 | 1,925 | 0.82432% |
| 2 | 43 | 4 | 669 | 1,943 | 16 | 1,927 | 0.82347% |
| 3 | 44 | 0 | 666 | 1,943 | 17 | 1,926 | 0.87494% |
| 3 | 44 | 1 | 665 | 1,941 | 16 | 1,925 | 0.82432% |
| 3 | 44 | 2 | 668 | 1,941 | 16 | 1,925 | 0.82432% |
| 3 | 44 | 3 | 668 | 1,943 | 16 | 1,927 | 0.82347% |
| 3 | 44 | 4 | 666 | 1,942 | 17 | 1,925 | 0.87539% |
| 4 | 45 | 0 | 666 | 1,942 | 16 | 1,926 | 0.82389% |
| 4 | 45 | 1 | 668 | 1,943 | 17 | 1,926 | 0.87494% |
| 4 | 45 | 2 | 667 | 1,943 | 17 | 1,926 | 0.87494% |
| 4 | 45 | 3 | 667 | 1,941 | 16 | 1,925 | 0.82432% |
| 4 | 45 | 4 | 665 | 1,941 | 16 | 1,925 | 0.82432% |
| 5 | 46 | 0 | 666 | 1,942 | 16 | 1,926 | 0.82389% |
| 5 | 46 | 1 | 666 | 1,943 | 17 | 1,926 | 0.87494% |
| 5 | 46 | 2 | 667 | 1,943 | 17 | 1,926 | 0.87494% |
| 5 | 46 | 3 | 666 | 1,941 | 16 | 1,925 | 0.82432% |
| 5 | 46 | 4 | 668 | 1,941 | 16 | 1,925 | 0.82432% |

Each repeat sums to 3,333 patients, 9,710 rows, 82 positives and 9,628 negatives. No pooling across repeats as new observations is appropriate. The minimum was **16**, the maximum **17**, and the mean **82 / 5 = 16.4** per test fold. Fifteen folds had 16 positives and ten had 17. All 25 fell short of 20. Meeting 20 in every fold would require at least 100 total positives, and 100 alone would not guarantee the minimum under grouping. Replace the historical phrase “at most 16” with the measured range. [Fold CSV](../ml/results/thesis_phase4/synthea_fold_distribution.csv)

## Accounting for the 82 initial positives

Labeling, protocol classification and post-hoc interpretation answer separate questions. The first sets the target. The second tests prespecified simulator signatures on the returning encounter. The third describes only the residual. Phase 4 matched type and reason in the raw FHIR returns for 82/82 events and matched the linked Procedure and Condition display sets to all 24 historical traces. These are documentary matches with no clinical adjudication.

### Local protocol classification

| Return signature | 42 | 43 | 44 | 45 | 46 | Total | % of 82 |
|---|---:|---:|---:|---:|---:|---:|---:|
| CABG ward signature | 7 | 11 | 9 | 14 | 5 | 46 | 56.0976% |
| CHF reason | 3 | 4 | 0 | 3 | 0 | 10 | 12.1951% |
| CABG work-up | 1 | 1 | 0 | 0 | 0 | 2 | 2.4390% |
| Initially unclassified | 0 | 8 | 3 | 4 | 9 | 24 | 29.2683% |
| **Total** | 11 | 24 | 12 | 21 | 14 | **82** | **100** |

The source applies an ordered decision to the first returning encounter. The following table records how strongly each observation supports a proposed interpretation.

| Class | Rule and evidence | Limits |
|---|---|---|
| CABG ward | Exact ward admission plus history of coronary artery bypass grafting (CABG). The local `modules/heart/cabg/postop.json` lines 234–250 and 358–366 include a fixed 0.106 branch and a 1–30 day delay. | Strong match. The branch probability 10.6% is distinct from the observed share 46/82. No random draw or repeat operation is verified. |
| CHF | Exact chronic congestive heart failure reason. `modules/congestive_heart_failure.json` lines 167–181, 239–290, 376–389 and 598–621 describe several possible paths. | Direct reason, uncertain flare mechanism or routing. Excluded from the fixed/scheduled numerator. |
| CABG work-up | Reason begins with “Abnormal findings diagnostic imaging heart”. Both returns include testing and scheduling. See `modules/heart/cabg/cabg_referral.json` lines 63–74 and 258–269. | Supported scheduling inference. Elective intent was not separately recorded. |
| Unclassified | Every return remaining after these rules. `dataset.json` lines 305–400. | Definite residual count. Its 24 events stay in the protocol denominator. No presumption of urgency. |

### Post-hoc review confined to the original 24

Each row below is a mutually exclusive return category. The trace references are line numbers in `unclassified_trace.json`. Percentages retain the **82-event** denominator.

| Category | Events | % of 82 | Evidence and method | Interpretation limit |
|---|---:|---:|---|---|
| Aortic valve pathway | 7 | 8.5366% | Valve reason and procedure, referral or work-up. 29-47,74-165,215-235,303-340. | Five interventions, two planning signals. Seven operations cannot be inferred. |
| Dental inpatient coding | 9 | 10.9756% | Caries, dental procedures or D9221. 48-73,166-183,249-274,341-381,395-408. | Strong coding evidence. Admission necessity unknown. |
| Sleep testing | 2 | 2.4390% | Apnea assessment and monitoring. 184-198,288-302. | Direct test evidence. Planning inferred. |
| Tubal pregnancy treatment | 3 | 3.6585% | Tubal pregnancy and methotrexate. 3-15,236-248,275-287. | Direct treatment evidence. Urgency and relation unknown. |
| Patellar tendon rupture care | 1 | 1.2195% | Tendon rupture and knee manipulation. 16-28. | Direct reason and procedure. Urgency unclear given non-urgent admission type. |
| Breast lesion excision | 1 | 1.2195% | Recorded lesion excision. 382-394. | Direct procedure. Elective status inferred. |
| CABG-associated ICU transfer | 1 | 1.2195% | ICU transfer with CABG history. 199-214. | Direct transfer, indirect association. No proof of new surgery or intent. |

For the valve group, four traces include transcatheter implantation, one replacement with bypass, one surgical referral and one preoperative work-up. This supports five explicit interventions and two additional pathway matches. The relevant local module evidence includes `heart/avrr/sequence.json` lines 15–25, `heart/avrr/avrr_referral.json` lines 319–358, `dental/dental_hospital.json` lines 7–18 and `sleep_apnea.json` lines 133–146 under `modules/`. A matching procedure or code does not establish the precise path traversed.

**Reconciliation**  
Original grouping gives 46 + 10 + 2 + 24 = 82. The residual is 7 + 9 + 2 + 3 + 1 + 1 + 1 = 24. Replacing the parent subtotal gives **46 + 10 + 2 + 7 + 9 + 2 + 3 + 1 + 1 + 1 = 82**. In the [event CSV](../ml/results/thesis_phase4/synthea_event_accounting.csv), filter `include_in_expanded_sum=True` before adding the expanded counts.

The historical exploration grouped 55 possible fixed/scheduled returns (46 + 2 + 7), 11 coding-related returns (9 + 2), 10 CHF matches and six others. The six include three tubal treatments, knee care, breast excision and an ICU transfer. The old narrative's description of four as acute and two as elective exceeds the available evidence. The knee encounter even carries a non-urgent type. The ICU trace supports a CABG association but cannot establish a new operation. Neither four genuine events nor any replacement clinical event count is identifiable. The separate dental check sampled **index** signatures (40/40 matches among a sample from 3,245 indices, five positive indices). Its denominator differs from nine dental **returns**.

No retrospective interpretation changes the original timestamps, planned-event rules, labels or gate calculations. In particular the protocol B1 numerator remains 48. The exploratory 55/82 (67.07%) is a sensitivity description only.

## Suitability decision

The saved local protocol is timestamped **2026-12-03 20:38:09 UTC**, after the pilot and after seed 43 began at 20:23:53 UTC, before the pooled report at 21:41:37 UTC. Its 15 substantive top-level entries match the present protocol function after JSON normalization. The source hash and timestamp differ. This supports a locally specified protocol before the pooled report. Neither external preregistration nor an unchanged historical source tree is established.

All seven gates below belong to that protocol. The observed values were checked against `protocol.json`, `dataset.json` lines 929–1053 and 1130–1186, and `synthea_extended.py` lines 111–126, 281–313, 485–519 and 631–659. The [protocol CSV](../ml/results/thesis_phase4/synthea_protocol_criteria.csv) records origin, evidence and calculation for each one.

| Gate | Definition | Required | Observed | Decision |
|---|---|---|---|---|
| A1 | Initial positives | ≥ 100 | 82 | Fail |
| A2 | Positive patients | ≥ 50 | 73 | Pass |
| A3 | Maximum concentration | ≤ 0.05 | 3/82 = 3.65853659% | Pass |
| A4 | Minimum test events | ≥ 20 | 16 | Fail |
| A5 | Ten-parameter minimum | ≥ 6,412 rows (55 implied events) | 9710 rows, 82 events | Pass |
| B1 | Fixed or scheduled share | ≤ 0.5 | 48/82 = 58.53658537% | Fail |
| B2 | Index lookup ROC-AUC | < 0.8 | 0.8308603210149261 | Fail |

**A1–A4.** Sum original labels, count distinct positive patients, divide the largest individual positive count by the event total and take the minimum of the 25 grouped test counts. Repeated episodes matter even though no patient contributed more than three positives.

**A5.** The historical Riley calculation uses ten parameters, prevalence `p = 82/9710`, maximum Cox–Snell R² `M = 1 − (p^p × (1−p)^(1−p))²`, anticipated `R = 0.15 M`, shrinkage 0.90, optimism 0.05 and margin 0.05. For `s = 0.90` and then `s = R/(R + 0.05 M)`, compute `10 / ((s−1) ln(1−R/s))`. The third estimate is `(1.96/0.05)² p(1−p)`. Rounded components are 6,412, 2,134 and 13 rows. The ceiling of the largest unrounded value is 6,412. The implied ceiling event count is 55. The implemented gate compares **rows**. Passing this ten-parameter calculation does not establish adequacy for 54 columns or 112 encoded parameters. The historical estimate for 112 was 71,810 rows. The calculation uses rows without a repeated-patient adjustment.

**B1.** The fixed probability and scheduled pathway classes comprise 46 ward and 2 work-up signatures. Their sum divided by all 82 positives exceeds one half, even keeping all 24 unmatched returns outside the numerator.

**B2.** The simple diagnostic lookup uses only `index_planned_category`, `index_type_code` and `index_reason_code`. In each training complement, calculate the primary positive fraction per joint key. Assign that rate to matching test rows and the overall training fraction to unseen keys. Pool one score per row across five held-out folds in each repeat. Compute ROC-AUC on all 9,710 pooled rows once per repeat, then take the arithmetic mean across repeats. Phase 4 independently grouped the three columns and reproduced every saved area within absolute tolerance 10⁻¹².

| Random state | Pooled out-of-fold lookup ROC-AUC |
|---:|---:|
| 42 | 0.835049195942728 |
| 43 | 0.8358060078835104 |
| 44 | 0.8108362803611419 |
| 45 | 0.8322923738688986 |
| 46 | 0.8403177470183509 |
| **Mean** | **0.8308603210149261** |

The in-sample three-field lookup (0.92237579) and the coarser index-group CV lookup (0.80252250) are separate diagnostics. A strong simple lookup is a warning under B2 because the index coding alone can identify simulator structure. It does not establish patient-level clinical predictability.

**Decision.** A1 and A4 failed. Tier A therefore barred classifier training. A passing A with a failing B would have permitted only a diagnostic experiment. Both tiers would have to pass for risk modeling. B1 and B2 also failed here. A linear projection of 164 events for 10,000 living patients met a local trigger for considering another stage. That projection supplies neither observed counts nor guaranteed fold sizes. There was no second-stage population or experiment.

## Two separate temporal validation questions

| Aspect | Historical Synthea analysis | Corrected Odoo extraction, Phase 2 |
|---|---|---|
| Population and fields | Five batches, 9,710 eligible index rows, 54 candidate predictors including utilization, clinical history and index codes. | UCI-compatible 26-input schema on individual Odoo encounters. Separate 15-file sample, historical reconstruction and 59 constructed FHIR fixtures. |
| Method | Role separation for identifiers, targets and outcome audit fields. Reference label agreement and patient grouping. Historical truncation sampled all 123 patients with either outcome plus 40 other patients per batch using seed 42. | Explicit expected inputs from independently specified fixtures, actual import, fresh database reads, local HTTP calls, direct frozen predictions and persisted score checks. |
| Time semantics | Hide later death, cap ongoing encounter ends, remove later starts and facts, hide later abatement, use recorded date or onset fallback, observation effective time and request authored time. | Compare UTC instants with fractions, require final Observation effective during stay and issued by discharge, check version timestamps, visit ownership, condition recording and onset, order state, prior completion and ED end. |
| Result | Archived 323 patients, 2,674 index rows, zero raw reproduction discrepancies and zero changes under truncation. Minimum positive return gap 1.02 days. | 55/55 scored vectors matched 1,430 values. All 55 real API results agreed with direct inference, four blocks made no call. Five historical vectors and three scores changed under correction. |
| Limit | Testing the same extraction under truncated inputs can miss systematic errors. Effective time alone cannot prove result availability. The sampled check does not test Odoo. | Exact agreement tests the explicit fixture policy. Missing timestamps, revised resources, proxy semantics and incomplete histories still limit historical reconstruction. These fixtures provide no UCI or synthetic outcome accuracy. |

Phase 4 rechecked the stored in-sample univariate flag. The historical scan ranked numeric values on nonmissing rows and mapped categorical levels to their own observed rates. With a separation threshold of 0.90, `index_reason_code` alone was flagged (ROC-AUC 0.9198697650). This is an in-sample signal requiring interpretation, distinct from the out-of-fold B2 result. The historical truncation and Phase 2 database experiments were **not rerun**.

### Final feature mapping

The [consolidated Markdown](../ml/results/thesis_phase4/final_feature_mapping.md) and [CSV](../ml/results/thesis_phase4/final_feature_mapping.csv) retain the Phase 1 numbering and give each feature's original artifact position. The first 26 match the platform contract in order. Only the accepted binary gender encoding is exact at the coding level. The remaining 25 are proxies. Dose change, procedure count, discharge disposition and admitting specialty remain unavailable. Column deletion on UCI does not measure errors introduced by those proxies. The historical 54-feature Synthea design is a separate schema.

## Reproduction and sources

Use the existing `.venv-ml` at the project root, including Python 3.12.2, pandas 3.1.1 and scikit-learn 1.9.1. Keep the original local layout and both current JAR paths from the manifests. The first command validates the data and replaces only seven aggregate Phase 4 outputs. The optional second command packages the five reviewed documents and the Phase 3 and 4 exports in a local allowlisted ZIP.

```powershell
.\.venv-ml\Scripts\python.exe -B ml\src\thesis_phase4.py
.\.venv-ml\Scripts\python.exe -B ml\src\thesis_phase4.py --package
```

**Checks completed.** Five batches and all original label pairs matched, all 82 raw returns and 24 residual traces reconciled, 25 grouped folds and five pooled areas matched, and all seven gate decisions agreed. Six CSV files passed round-trip checks, with 5, 20, 25, 11, 7 and 30 rows respectively. The mapping matched both feature schemas. All 77 tracked historical files retained identical SHA-256 digests before and after table export. The raw bundle directory was read only. No case-level file belongs to the package.

| Evidence | Local source (code line numbers before cleanup, revision `2868042`) |
|---|---|
| Earlier findings | [Phase 1](feature_mapping_source.md) lines 41–59, 109–164, 307–400. [Phase 2](thesis_phase2_odoo_validation.md) lines 15–63, 65–170. [Phase 3](thesis_phase3_ml_validation.md) population, inference and calibration sections. |
| Runs | RUN denotes `synthea-4.0.0_p1000_seed{n}_ref20261122_hist0_excl-Claim-ExplanationOfBenefit` for n = 42 through 46. Under `../data/synthea_raw/RUN/` use `generation.json`, the single `metadata/` JSON and the relevant `fhir/` bundles. See `../data/synthea_logs/RUN.log` totals at lines 1775, 1834, 1818, 1794 and 1801 respectively. |
| Configuration and execution | `scripts/generate_synthea.ps1` lines 63–84, 106–121. `scripts/run_synthea_batches.ps1` lines 7–24, 43–72. See the [batch records](../ml/results/thesis_phase4/synthea_batches.csv). Historical notes unavailable here include `synthea_fhir_analysis` (lines 58–60) and `synthea_ml_extended_evaluation` (lines 75–105, 133–144, 198–248 and 327–345). |
| Cohort | `scripts/analyze_synthea_fhir.py` lines 46–66, 95–109, 237–276, 312–391 and 480–493. `data/processed/RUN/readmission_analysis.csv` and `readmission_analysis.report.txt` in the same folder. Under `data/processed/ml/RUN/` use `readmission_features.csv`, its column definitions and report. |
| Historical experiment | `ml/results/synthea_extended/protocol.json` and `stage1_5000/` there, including `dataset.json` lines 11–229, 305–400, 929–1186, `unclassified_trace.json` and `post_hoc_supplement.json`. The raw traces remain outside the package. |
| Analysis | `ml/src/synthea_extended.py` lines 90–136, 166–268, 281–313, 326–353, 485–519, 523–659, 1075–1112 and 1153–1166. `ml/src/readmission_features.py` lines 115–130 and 176–178. [Phase 4 verification script](../ml/src/thesis_phase4.py) in the local workspace only. |

