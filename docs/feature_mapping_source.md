# Feature mapping source and historical validation notes

The R04 table supplies the 30 original inputs to ml/src/thesis_phase4.py. For current extraction rules see [the corrected mapping](../ml/results/thesis_phase4/final_feature_mapping.md). Historical line numbers in other reports refer to the original study records.

### Evidence conventions

Paths are relative to the project unless absolute. Line numbers are one-based. For source code before the documentation cleanup, see revision `2868042`. The following abbreviations expand to exact paths throughout, including the mapping table. JSON references use file lines, CSV checks use the header at line 1 and all data lines unless specified. **MISSING EVIDENCE** means the available material cannot establish the claim. A verified historical measurement need not have been repeated. Status concerns the audit question, not readiness for clinical use.

| Key | File or directory |
|---|---|
| P, M, V | `ml/src/uci_preprocessing.py`, `ml/src/uci_models.py`, `ml/src/uci_validation.py` |
| U, C | `ml/results/uci_model_comparison/results.json`, `data/processed/ml/uci_diabetes/primary_all_encounters/cohort_report.json` |
| B, F | `ml/models/uci_readmission_v1/`, `ml/results/final_validation/` |
| J | `ml/results/final_validation/model_validation.json` |
| O | `odoo/custom_addons/ehealth_core/` |
| R, G, I | `odoo/custom_addons/ehealth_core/services/readmission_risk.py`, `odoo/custom_addons/ehealth_core/services/fhir_mapping.py`, `odoo/custom_addons/ehealth_core/services/fhir_importer.py` |
| A, T | `odoo/custom_addons/ehealth_core/models/ehealth_encounter_readmission.py`, `odoo/custom_addons/ehealth_core/tests/test_readmission_risk.py` |
| H, X | `scripts/analyze_synthea_fhir.py`, `ml/src/synthea_extended.py` |
| S, D | `ml/results/synthea_extended/stage1_5000/`, `ml/results/synthea_extended/stage1_5000/dataset.json` |


## R01 — Abstract and dataset definitions · VERIFIED

**Requirement and implementation.** Separate population, exported records, eligible discharges, people and outcomes. D L11–229 and the five original CSV pairs in R10 give the following flow.

- Five targets of 1,000 living people produced 5,739 exported patients including 739 deceased. Of 3,347 with an acute episode, 3,333 had an eligible index. 9,774 episodes minus 37 deaths by discharge and 27 with inadequate follow-up left 9,710.
- 82 positive index rows among 73 people give 82/9,710 = 0.84449%, or **0.84% initially labelled unplanned**. The 9,628 negatives refer to this endpoint. All-cause positives were 657/9,710 = 6.7662% from 123 people. Their next admissions were 82 unmatched by the planned rules, 568 chemotherapy, 4 rehabilitation and 3 transplant. The 82 are included in 657. R10 traces their subsequent investigation.
- H L46–66, 95–109, 312–360, 384–391, 449–450, 480–493 and `ml/src/readmission_features.py` L115–130 use encounters with patient, start and end, class IMP excluding skilled nursing reason 25675004. By patient and start, merge overlaps and gaps ≤24 h, extending to the maximum end. Require admission within complete history, no death on/before discharge and discharge +30 days ≤ data end (2026-11-22 00:00 UTC). Full history gives no finite lower cutoff. No adult, diabetes or minimum-stay filter. Planned indices can qualify. A death within the subsequent window is flagged separately.
- All-cause uses the next episode starting ≤30 days after discharge. The primary label looks ahead to the first episode whose **first** encounter is outside the planned list, even across planned episodes, within that same window. Transplant types 305432006/308251003, rehabilitation 56876005 and type 185347001 with one of H L60–66's nine reasons are filtered. This negative definition can admit scheduled care. It is neither adjudication nor a count of confirmed emergencies.

**UCI evidence.** Raw `data/uci_diabetes/raw/diabetic_data.csv` L1–101767 matches `data/uci_diabetes/raw/MANIFEST.json` L17–19. See `data/processed/ml/uci_diabetes/raw_audit.json` L2–8, 42–56, 614–616, C L3–59 and `data/processed/ml/uci_diabetes/primary_all_encounters/uci_readmission.csv` L1–99317. Recounted and aligned raw and processed rows by encounter internally. No patient or outcome disagreement in the retained rows.

| Cohort | Encounters | Unique people | <30 = 1 | >30 = 0 | NO = 0 | Total negatives |
|---|---:|---:|---:|---:|---:|---:|
| Original | 101,766 | 71,518 | 11,357 | 35,545 | 54,864 | 90,409 |
| Primary, all eligible encounters | 99,316 | 69,977 | 11,303 | 35,500 | 52,513 | 88,013 |

P L27–49, 150–157, 168–177, 201–208 and `ml/src/uci_readmission_data.py` L36–59 remove in order 1,652 expired (11/19/20/21), 771 hospice (13/14), 24 non-discharges (9/12), 3 invalid gender. `readmitted_30d` maps the supplied category only. Use “recorded readmission in the UCI <30 category” (11.38% final). NO denotes no recorded readmission. Exact day 30 cannot be recovered. No reliable planned/unplanned indicator or linked timing for this distinction exists in the supplied columns. Do not equate UCI with Synthea's inclusive, rule-filtered endpoint or call all encounters unique patients.


## R03 — Splitting and medication selection · PARTIALLY VERIFIED

**Requirement and implementation.** P L27–30, 238–274, 363–378 implements a custom Python split, not a scikit-learn splitter. Before exclusions, group by string `patient_nbr` and stratify by **any raw** `<30`. Within each stratum sort by `hashlib.sha256(f'42:{patient}'.encode()).hexdigest()`. Take the first `round(0.2*n)` patients as test and assign the rest in order by `(i-n_test) % 5`. Raw strata 8,834 and 62,684 contributed 1,767 and 12,537 test patients before filtering. Both cohorts reuse this assignment. No splitter `random_state` argument. Seed 42 controls the hash, RF and XGBoost use `random_state=42`, LR has no explicit random state.

**Verified evidence.** Recomputed assignments from raw labels and compared to all retained rows, with zero discrepancies. C L149–194, U L2–19, J L60–69 and M L84–108, 172–181 agree. `holdout=train` means development. Each pass validates the indicated `cv_fold` and trains on its complement. Both levels assert empty patient intersections. No patient crosses a fold boundary within a pass.

| Partition | Rows | Patients | Positive | Negative |
|---|---:|---:|---:|---:|
| Total | 99,316 | 69,977 | 11,303 | 88,013 |
| Development | 79,471 | 55,981 | 9,005 | 70,466 |
| Validation 0 | 16,058 | 11,206 | 1,829 | 14,229 |
| Validation 1 | 15,980 | 11,205 | 1,829 | 14,151 |
| Validation 2 | 15,813 | 11,200 | 1,796 | 14,017 |
| Validation 3 | 15,765 | 11,170 | 1,785 | 13,980 |
| Validation 4 | 15,855 | 11,200 | 1,766 | 14,089 |
| Hold-out | 19,845 | 13,996 | 2,298 | 17,547 |

M L54–64, 111–155, 172–193, 267–308 fits a fresh sklearn Pipeline/ColumnTransformer per training partition. Median imputation, LR scaling and log1p of three prior counts, one-hot levels and frequency grouping (minimum 50 training rows), balanced LR/RF weights and XGBoost negative/positive weight use training data. The two final pipelines fit development only. No test metric enters grid, algorithm, threshold or calibration selection in the code. Test membership uses outcome stratification. The same test was evaluated again later (V L182–246), so avoid claiming only one access. See `ml/tests/test_uci_models.py` L53–68, 103–111, 152–166 and `ml/tests/test_uci_readmission.py` L207–230.

**Medication selection.** P L79–91, 179–195 hard-codes eight drugs and counts non-`No` values among the other 15. The stated rule is ≥1% prescribed rows (`Steady`, `Up` or `Down`). `ml/src/uci_readmission_data.py` L45–49, 109–194 audits all raw columns. The unavailable `uci_readmission_dataset` notes (L154–155) and full-data statistics are consistent with full-data screening. See the [Phase 3 medication audit](thesis_phase3_ml_validation.md#medication-selection-and-sensitivity-analysis). No executable original selector, denominator log or evidence of fold-specific selection was found. Fixed upstream choices may use test covariate frequencies. This is potential unsupervised selection bias, with no evidence that target labels were used to choose these drugs.

**Independent sensitivity check, no fitting.** Joined retained encounters back to the 23 original drug columns. Counted rows with value different from `No` for each drug on each partition, including the five training complements. All eight comparisons (raw, final, development and five training folds) yielded exactly the same set.

| Drug | Development count / 79,471 | Drug | Development count / 79,471 |
|---|---:|---|---:|
| insulin | 42,498 | metformin | 15,829 |
| glipizide | 9,885 | glyburide | 8,328 |
| pioglitazone | 5,783 | rosiglitazone | 5,098 |
| glimepiride | 4,063 | repaglinide | 1,186 |

Smallest retained vs largest excluded counts were 1,539/706 raw, 1,518/698 final and 1,186/559 development (threshold 795). Training complements 0–4 gave 985/452, 929/437, 945/459, 931/451, 954/449 respectively. **12**, not 13, of the 15 excluded drugs were below 0.1% in raw, final and development. The three exceptions in development were glyburide-metformin 559, nateglinide 542 and acarbose 244.


## R04 — Complete feature mapping · VERIFIED

**Requirement and evidence.** All 30 raw inputs, before one-hot encoding, are below. Rows 1–26 are in platform order. Both loaded feature lists matched `B/metadata.json` L21–226 and the platform order matched `O/services/readmission_model_contract.json` L1–262. P L81–103, 121–147, 158–195 supplies source names, transformations and exclusions. M L59–64, 90–94 removes exactly the four unavailable inputs. “Exact” means deterministic equivalence of the stated encoding under the supplied fields. It does not establish identical recording practices. “Approx.” denotes a proxy. “Unavailable” has no implemented FHIR-to-Odoo extraction.

### How to read the compact paths

The following definitions are part of each row. Paths start at `Bundle.entry[].resource` (G L424–447). P in a line citation always means the preprocessing file. Each resource and model prefix below expands literally. I L53–110, 144–166 resolves `subject.reference` to `patient_id` and optional `encounter.reference` to `encounter_id`. Stay searches filter by patient and time, without requiring that encounter link.

| Prefix | FHIR resource and exact fields | Corresponding Odoo model and fields | Sources |
|---|---|---|---|
| PT | Patient `birthDate`, `gender`, `deceasedDateTime` | `ehealth.patient` · `birth_date`, `gender`, `deceased_datetime` | G L164–189, `O/models/ehealth_patient.py` L13–31 |
| E | Encounter `period.start`, `period.end`, `class.code`, `status`, `reasonCode[].coding[].{system,code,display}` (first SNOMED) | `ehealth.encounter` · `period_start`, `period_end`, `encounter_class`, `status`, `reason_code`, `reason_display` | G L192–251, 507–523, `O/models/ehealth_encounter.py` L14–48 |
| L | Observation `effectiveDateTime`, `category[].coding[].{system,code}`, `code.coding[].{system,code,display}` (prefer LOINC), `valueQuantity.{value,unit}` | `ehealth.observation` · `effective_datetime`, `category`, `code_system`, `code`, `code_display`, `value_type`, `value_quantity`, `value_unit` | G L294–340, 526–558, 608–630, `O/models/ehealth_observation.py` L12–28, 50–70 |
| Cdx | Condition `recordedDate`, `onsetDateTime`, `abatementDateTime`, `code.coding[].{system,code,display}` (prefer SNOMED) | `ehealth.condition` · `recorded_datetime`, `onset_datetime`, `abatement_datetime`, `code_system`, `code`, `code_display` | G L255–291, 526–543, `O/models/ehealth_condition.py` L15–42 |
| Rx | MedicationRequest `authoredOn` and `medicationCodeableConcept.coding[].{system,code,display}` or `medicationReference.reference` → Medication `code.coding[].{system,code,display}` (prefer RxNorm) | `ehealth.medication.request` · `authored_on`, `medication_code_system`, `medication_code`, `medication_display`. Referenced coding is copied. | G L343–419, I L83–110, `O/models/ehealth_medication_request.py` L21–49 |

**Window and missing-value key.** A0 = index admission, D0 = discharge, UTC seconds. Stay = [A0,D0] via L effective or Rx authored. Prior = [A0−365 days,A0) via E start, excluding the index. ED = EMER start < A0 and end ≥ A0−24 h, no upper end bound. Dx = recorded by D0, fallback to onset only when recorded is absent, abatement absent or ≥ A0, excluding R L55–57 display suffixes. Eligibility at R L151–181 blocks non-acute, unfinished, missing end, missing birth date, nonbinary/unknown coded gender and death by discharge. E start is required. Missing L effective, Rx authored or Cdx onset is an import error. Zero counts reflect absence of qualifying records, including incomplete capture.

N = numeric, ordinal or binary. A genuine null becomes NaN and is median-imputed from training. Explicit zeros remain zeros. K = categorical. Named strings are levels, one-hot encoded with infrequent grouping. No categorical imputer. The API enforces allowed categories before inference. See M L119–145, R L265–276 and `ml/service/readmission_service.py` L89–130. UCI uses lower-case drug statuses, `None` → `not_measured`, `Norm` → `norm`, unknown ID labels and missing diagnosis/specialty → `missing` (P L52–76, 158–195). C L67–75 reports no empty predictor cells.

**Shared calculations.** Drug match lowercases display text, tests ingredient substrings and returns matching combinations before individual ingredients. Union across requests. No administration, dosage or active-status check. Rare set = the 23 names at `ml/src/uci_readmission_data.py` L45–49 minus rows 19–26. Dx rank = E reason first if present, else first during-stay diagnosis by recording time then record ID, else most recent earlier active one. Continue in that order, deduplicating by code alone. UCI groups ICD-9 using P L52–76 (250 diabetes, E/V other, numeric chapters and exceptions). Odoo uses ICD-10 prefixes or first matching display keyword, else `other` (R L59–99). No validated SNOMED-to-ICD crosswalk.

| # | Implemented input | Meaning | UCI variable | FHIR path via key | Odoo field via key | Transformation | Window | Odoo absence / ML | Fidelity | Code lines |
|---:|---|---|---|---|---|---|---|---|---|---|
|1|`time_in_hospital`|Stay days|time_in_hospital|E period.start/end|E period_start/end|UTC date difference, no rounding of elapsed hours or clamping|A0 to D0|block / N|Approx. date convention|G 226–251, R 173–186,219|
|2|`num_lab_procedures`|Lab tests|num_lab_procedures|L category + effectiveDateTime|L category, effective_datetime|Count laboratory Observation rows, no separate component or Procedure count|Stay|0 / N|Approx.|G 304–339, R 194,220|
|3|`num_medications`|Distinct medications|num_medications|Rx code + authoredOn|Rx medication_code, authored_on|Distinct code strings, irrespective of system, requests rather than administration|Stay|0 / N|Approx.|G 358–398, R 195,221|
|4|`number_outpatient`|Prior outpatient visits|number_outpatient|E class.code, period.start|E encounter_class, period_start|Count AMB including wellness|Prior|0 / N|Approx.|G 208–251, R 128–132,222|
|5|`number_emergency`|Prior emergency visits|number_emergency|E class.code, period.start|E encounter_class, period_start|Count EMER, including an ED lead-in|Prior|0 / N|Approx.|G 208–251, R 128–132,223|
|6|`number_inpatient`|Prior admissions|number_inpatient|E class.code, period.start, reasonCode|E encounter_class, period_start, reason_code|Count IMP except 25675004, no transfer merging|Prior|0 / N|Approx.|G 208–251, R 24,128–132,224|
|7|`number_diagnoses`|Diagnoses recorded|number_diagnoses|Cdx code and dates + E reasonCode|Cdx code_system, code, code_display and dates + E reason_code/display|Distinct (system, code) plus qualifying primary reason|Dx + E at D0|0 / N|Approx.|G 238–290, R 134–141,214–216,225|
|8|`rare_diabetes_medications`|Other diabetes drugs|15 remaining columns|Rx display + authoredOn|Rx medication_display, authored_on|Count distinct rare matches vs UCI sum of non-No|Stay|0 / N|Approx.|P 83,181, R 41–54,102–108,200–202,226|
|9|`age_decade`|Age band lower bound|age|PT birthDate + E period.end|PT birth_date + E period_end|Completed years at UTC discharge, floor to decade, cap 90 vs UCI bracket start|D0|block / N|Approx. reference date|G 187,251, P 182, R 193–205,227|
|10|`gender_female`|Female indicator|gender|PT gender|PT gender|female 1, male 0|Current PT at scoring|block / N|Exact for accepted codes|G 171–186, P 183, R 164,228|
|11|`diabetes_medication`|Any diabetes medication|diabetesMed|Rx display + authoredOn|Rx medication_display, authored_on|Any of 23 matches vs Yes/No|Stay|0 / N|Approx.|P 185, R 41–54,102–108,229|
|12|`admission_type`|Admission urgency/type|admission_type_id|E class.code + period.start/end|E encounter_class, period_start/end|ED → emergency, no elective or urgent inference|ED|missing / K|Approx.|P 186, R 143–147,230|
|13|`admission_source`|Origin of admission|admission_source_id|E class.code + period.start/end|E encounter_class, period_start/end|ED → emergency_room|ED|missing / K|Approx.|P 188, R 143–147,231|
|14|`diag_1_group`|Principal diagnosis group|diag_1|E reasonCode + Cdx code and dates|E reason_code/display + Cdx coding and dates|Group rank 1|Dx + E at D0|missing / K|Approx.|P 189–190, R 89–99,206–208,232,242–262|
|15|`diag_2_group`|Second diagnosis group|diag_2|Cdx code and dates + E reasonCode|Cdx coding and dates + E reason_code/display|Group rank 2|Dx + E at D0|missing / K|Approx.|P 189–190, R 89–99,206–208,232,242–262|
|16|`diag_3_group`|Third diagnosis group|diag_3|Cdx code and dates + E reasonCode|Cdx coding and dates + E reason_code/display|Group rank 3|Dx + E at D0|missing / K|Approx.|P 189–190, R 89–99,206–208,232,242–262|
|17|`max_glu_serum`|Highest glucose band|max_glu_serum|L code, effectiveDateTime, valueQuantity|L code, effective_datetime, value_type/quantity/unit|2339-0 or 2345-7 quantity mg/dL, maximum >300, else >200, else norm|Stay|not_measured / K|Approx.|G 304–339, P 191, R 27,210–211,233–234|
|18|`a1c_result`|HbA1c band|A1Cresult|L code, effectiveDateTime, valueQuantity|L code, effective_datetime, value_type/quantity/unit|4548-4 quantity %, latest by time then ID, >8, else >7, else norm|Stay|not_measured / K|Approx.|G 304–339, P 192, R 28,212–213,235–236|
|19|`med_metformin`|metformin prescription status|metformin|Rx display + authoredOn|Rx medication_display, authored_on|metformin match → steady, else no|Stay|no / K|Approx.|P 193–194, R 41–54,102–108,200–202,237|
|20|`med_repaglinide`|repaglinide prescription status|repaglinide|Rx display + authoredOn|Rx medication_display, authored_on|repaglinide match → steady, else no|Stay|no / K|Approx.|P 193–194, R 41–54,102–108,200–202,237|
|21|`med_glimepiride`|glimepiride prescription status|glimepiride|Rx display + authoredOn|Rx medication_display, authored_on|glimepiride match → steady, else no|Stay|no / K|Approx.|P 193–194, R 41–54,102–108,200–202,237|
|22|`med_glipizide`|glipizide prescription status|glipizide|Rx display + authoredOn|Rx medication_display, authored_on|glipizide match → steady, else no|Stay|no / K|Approx.|P 193–194, R 41–54,102–108,200–202,237|
|23|`med_glyburide`|glyburide prescription status|glyburide|Rx display + authoredOn|Rx medication_display, authored_on|glyburide match → steady, else no|Stay|no / K|Approx.|P 193–194, R 41–54,102–108,200–202,237|
|24|`med_pioglitazone`|pioglitazone prescription status|pioglitazone|Rx display + authoredOn|Rx medication_display, authored_on|pioglitazone match → steady, else no|Stay|no / K|Approx.|P 193–194, R 41–54,102–108,200–202,237|
|25|`med_rosiglitazone`|rosiglitazone prescription status|rosiglitazone|Rx display + authoredOn|Rx medication_display, authored_on|rosiglitazone match → steady, else no|Stay|no / K|Approx.|P 193–194, R 41–54,102–108,200–202,237|
|26|`med_insulin`|insulin prescription status|insulin|Rx display + authoredOn|Rx medication_display, authored_on|insulin match → steady, else no|Stay|no / K|Approx.|P 193–194, R 41–54,102–108,200–202,237|
|27|`diabetes_medication_change`|Drug or dose change|change|No path read for change|No mapped field|UCI Ch=1, No=0, no longitudinal dose comparison|UCI stay only|omitted / full N|Unavailable|P 140,184, G 358–401|
|28|`num_procedures`|Non-lab procedures|num_procedures|Procedure not imported|No model/field|UCI integer count|UCI stay only|omitted / full N|Unavailable|P 141,179–180, I 28–41|
|29|`discharge_disposition`|Discharge destination/status|discharge_disposition_id|E hospitalization.dischargeDisposition not read|No mapped field|UCI ID dictionary, normalize label|UCI discharge only|omitted / full missing level K|Unavailable|P 144,158–161,187, G 241–251|
|30|`medical_specialty`|Admitting specialty|medical_specialty|No path read, no PractitionerRole import|No model/field|UCI specialty, ? → missing|UCI admission only|omitted / full missing level K|Unavailable|P 145,195, I 28–41|

**Risks and action.** Display absence can yield a positive drug count with all diabetes flags negative. Neither glucose nor HbA1c enforces code system, category, final status or release date. A1c exactly 7 is norm, exactly 8 is >7. UCI drug categories also include up/down, which Odoo never produces. The 26-feature UCI experiment simply deletes columns, so its AUC cannot quantify these proxy errors. Publish the mapping and limitations. Code no for documentation · tests yes under R05/R09 · retraining no for mapping · thesis-only yes for this table, insufficient for equivalence.

## R05 — Temporal correctness of Odoo · IMPLEMENTATION DEFECT

**Requirement.** Can information unavailable at discharge affect any of the 26 inputs? Yes by construction. No claim is made that a historical score actually changed due to late data. Row numbers refer to R04.

| Inputs | Present protection | Finding, evidence and minimal next step |
|---|---|---|
| 1, 9, 10 and eligibility | E requires start and nonnegative period, finished IMP and end, demographic and death checks (R L151–186, 193–205, `O/models/ehealth_encounter.py` L35–48). | UTC calendar days may differ from local dates. Current patient demographics and encounter reasons lack as-of versions. Test midnight, birthday, leap day, corrected records, death exactly at vs after D0, zero and >14 days. Report retrospective snapshot assumptions. |
| 2, 17, 18 | Effective time inside closed stay (R L124–126, 176–178, 194, 210–213, 220, 233–236). | **IMPLEMENTATION DEFECT.** G L294–340 does not persist `Observation.issued`. A pre-discharge specimen first released after D0 can change count, eligibility, maximum or latest. Store release time, require effective and known release ≤D0, define conservative missing-release and amended-result behavior. An issue time alone cannot recover earlier versions. |
| 3, 8, 11, 19–26 | Authored time bounded inclusively (G L370–398, R L179, 195–202, 221, 226, 229, 237). | Later authored requests excluded at whole-second precision. Backdated or subsequently edited requests may pass. No administration check. Require trusted availability or explicitly constrain to snapshot orders. Test missing, boundary, cancelled and amended orders. |
| 4–6 | Prior start only (R L128–132, 222–224). Future starts excluded. | Prior starts remain counted when encounters are unfinished, overlap, end after D0 or form part of one transfer. A known start alone need not leak a future fact. It can still contaminate a completed-visit measure. Specify prior completed visits vs starts, exclude current episode segments and test gaps 0, 24 h and just over. No Synthea episode merging here. |
| 12–13 | ED must start before A0 and have an end ≥A0−24 h (R L143–147, 230–231). | **IMPLEMENTATION DEFECT.** An ED with missing end fails, but adding an end after D0 satisfies the predicate. The discharge-time reconstruction depends on later documentation. Require known end ≤D0 for this proxy and explicitly decide which overlaps through A0 qualify. Test ongoing ED, end at A0−24 h, one second earlier, at D0 and after D0. |
| 7, 14–16 and eligibility | Recorded after D0 excluded even with early onset. If missing, onset substitutes. Abatement before A0 excluded (R L134–141, 171–172, 214–216, 242–262). | Missing recorded time cannot prove knowledge. Earlier recording with future onset can enter. Encounter reason has no independent availability check. Test both inversions, missing dates, resolution on A0, future abatement and later reason edits. Require onset ≤D0 and known recording/availability for strict reconstruction or flag uncertain rows. |

**Cross-cutting defects and risks.** G L651–665 requires zoned timestamps and drops fractional seconds after UTC conversion. A fact at D0 +0.5 s can compare equal to a whole-second D0. Preserve sufficient precision for comparison or reject ambiguous inputs and state the precision limit. I L169–184 updates current records in place. Historical extraction cannot guarantee “as known” reconstruction from mutable snapshots alone. Prioritize comparisons against a frozen discharge snapshot.

R L124–147 filters by patient, not linked stay. In a read-only check of the R06 sample, 23 non-SNF IMP windows contained 1,029 Observation/window pairs, **39 linked to another encounter**, and 43 MedicationRequest/window pairs. No effective-in-window Observation had `issued` later than that discharge at UTC-second precision. This counts pairs, not necessarily distinct features or the R09 database population. Explicitly define same-stay/episode attribution for labs and orders and rules for unlinked data. Retain longitudinal history where intended. These observations establish exposure to overlap, not a quantified prediction error.

**Automated coverage inspected.** T L82–164 builds ORM records including previous, later and SNF visits, repeated and combination orders, multiple labs and active disease. T L165–178 checks contract and one expected vector. L180–201 tests later glucose/A1c, discharge equality for glucose, late recorded diagnosis, future abatement and late order. L202–219 tests prior lower bound inclusive, one second outside, prior counts and missing representations. L221–266 tests grouping, drugs, eligibility, death and demonstration cases. L271–356 tests mocked HTTP, writes, failures and access. `O/tests/test_fhir_mapping.py` L95–113 covers UTC rollover and fraction removal. `O/tests/test_fhir_mapping_clinical.py` L154–157, 210–228, 299–300 tests missing/unsupported dates separately. No independent imported-fixture assertions found for the late-release, ED, transfer, version, conflicting-link, subsecond and ambiguous-date cases above. D L1054–1129 and X L541–630 concern a separate 54-feature pipeline (323 patients, 2,674 rows, zero changes under its truncation check). They cannot validate R.


## R06 — FHIR import validation · PARTIALLY VERIFIED

**Requirement and provenance.** `data/synthea/fhir/p1000_seed42_n15.manifest.json` L1–88 identifies the seed-42 pilot described in R10. `scripts/make_fhir_sample.py` L32, 48–55, 70–95 sorts patient JSON filenames excluding hospitalInformation and practitionerInformation prefixes, samples 15 without replacement with `random.Random(42).sample`, sorts again and copies unchanged. Deterministic pseudorandom selection, no manual case choice. Recomputing the draw over 1,131 files reproduced the sample. The 15 files under `data/synthea/fhir/p1000_seed42_n15/` were byte-identical to the originals. SHA-256 values were present in the manifest and both reports.

**Primary records.** `data/processed/fhir_import/p1000_seed42_n15_run1.json` and `data/processed/fhir_import/p1000_seed42_n15_run2.json` L1–9, 10–735 and 736–790 respectively cover run settings, bundle details and totals. Each read 61,245,648 bytes and 28,911 entries, with 15 successful bundles and zero failures. A fresh input count agrees.

| Type | Sample | Run 1 created | Run 2 unchanged |
|---|---:|---:|---:|
| Patient | 15 | 15 | 15 |
| Encounter | 2,291 | 2,291 | 2,291 |
| Condition | 1,156 | 1,156 | 1,156 |
| Observation | 12,262 | 12,262 | 12,262 |
| MedicationRequest | 761 | 761 | 761 |
| Total supported | 16,485 | 16,485 | 16,485 |

Zero updates in both, zero unchanged in run 1, zero creations in run 2. Another **81 Medication entries** were resolved into requests, with no standalone model. Exactly **12,345** unsupported entries skipped by type (I L28–41, 127–142) comprise Procedure 4,971, DiagnosticReport 3,589, DocumentReference 2,291, Immunization 827, SupplyDelivery 221, CarePlan 131, CareTeam 131, MedicationAdministration 81, Device 30, AllergyIntolerance 29, ImagingStudy 29 and Provenance 15. Together 16,485 + 81 + 12,345 = 28,911.

**References.** The historical reports count Medication resources and bundle failures, with no general resolved/unresolved counters. Independently indexed each raw bundle by `fullUrl` and `resourceType/id`, checked expected type and compared resolved patient identities across encounter and reason links (G L375–384, 424–464, I L53–110, 144–166). Results count reference occurrences, not unique targets or observed database joins.

| Consumed link | Resolved locally |
|---|---:|
| Encounter.subject | 2,291 |
| Condition.subject / encounter | 1,156 / 1,156 |
| Observation.subject / encounter | 12,262 / 12,262 |
| MedicationRequest.subject / encounter | 761 / 761 |
| MedicationRequest.reasonReference / medicationReference | 485 / 81 |
| **Total** | **31,215 resolved, 0 unresolved, 0 cross-patient mismatches** |

A broader recursive count of literal string `reference` fields across **all** entries yields 113,220 occurrences, 91,879 exact in-bundle matches and 21,341 without such a match. This includes paths outside the importer, including references requiring other resolution mechanisms. Local nonmatches cannot be labelled import errors or proof of invalid FHIR. Do not claim zero unresolved globally.

**Identity and updates.** No duplicate supported (type,id) keys in the sample. Per-model unique `fhir_id` (`O/models/fhir_resource_mixin.py` L16–31), lookup, create on miss, compare and write changed fields only, replacing changed component sets (I L169–210). Repeated entries are processed, so unchanged duplicates can contribute to counters. Same-ID conflicting versions are not a version history. `O/tests/test_fhir_importer.py` L46–61, 83–90 tests unchanged and changed patient name. `O/tests/test_clinical_importer.py` L81–90, 178–207, 223–246 covers component replacement, changed Condition status and cleared abatement, repeated Observation, missing and cross-patient links. `O/tests/test_fhir_import_workflow.py` L106–118 checks repeat workflow. No equivalent changed Encounter or MedicationRequest assertion identified. The measured repeat demonstrates idempotence for unchanged inputs only.

**Timing.** Both reports specify the same sample, database `ehealth_thesis`, admin execution and dry run false. `scripts/import_fhir_bundles.py` L46–73 runs the registry cursor without HTTP, calls the batch service and commits afterward. `O/services/fhir_batch_import.py` L184–229 times the file loop via `perf_counter`, including read, checksum, JSON decoding, per-bundle savepoint and import. Registry startup, final outer commit and report writing lie outside. Run 1 **104.519 s** (157.7 supported/s), run 2 **70.459 s** (234.0/s) are descriptive create vs unchanged workloads. Neither establishes an isolated performance effect.

**MISSING EVIDENCE.** No primary report for **50.9 s**, its sample, UI/server boundary, transaction mode or conditions. The historical `odoo_fhir_import` notes (L151–177, unavailable here) mention a separate 78.7 s rolled-back wizard call and baseline counts. See [Phase 2](thesis_phase2_odoo_validation.md) for the available timing evidence. Do not substitute or average these. No inference about hardware, caches or baseline database state.


## R07 — Cross-validation variability · VERIFIED

**Requirement and evidence.** Extracted the selected configurations directly from U L149–360, 361–650, 651–1229 and checked their maxima against U L1256–1350. Per-fold blocks are U L248–287, 608–647, 970–1009. Values below are rounded from original fold scores.

| Validation fold | Logistic regression | Random forest | XGBoost |
|---|---:|---:|---:|
| 0 | 0.66619919 | 0.67051330 | 0.67239012 |
| 1 | 0.67595619 | 0.68052844 | 0.67933092 |
| 2 | 0.66728875 | 0.67666736 | 0.67546694 |
| 3 | 0.66423823 | 0.66718081 | 0.67028135 |
| 4 | 0.63931457 | 0.65164425 | 0.65003763 |
| **Mean** | **0.66259938** | **0.66930683** | **0.66950139** |
| Population SD | 0.01231439 | 0.00998042 | 0.01019802 |
| Minimum | 0.63931457 | 0.65164425 | 0.65003763 |
| Maximum | 0.67595619 | 0.68052844 | 0.67933092 |

M L67–76, 103–108, 167–193, 267–295 uses the same stored validation masks, unweighted `np.mean` and `np.std` (ddof 0, divisor 5). Selected LR C=0.1, RF 300 trees/depth 20/minimum leaf 20, XGB 400 trees/depth 3/learning rate 0.05. Highest mean CV AUC within and across families wins unless LR trails by ≤0.005 AUC **and** ≤0.01 F1. LR trails XGB by 0.00690201 AUC despite F1 difference only 0.00214350. No RF preference rule. XGB selection is consistent (`ml/tests/test_uci_models.py` L127–137).

**Interpretation and action.** Logged means 0.6695013935801483 − 0.6693068313082674 give **+0.0001945622718809** (floating-point subtraction 0.0001945622718808604), approximately 0.0002. Three-decimal display 0.670 vs 0.669 exaggerates the visible gap. XGB leads on only folds 0 and 3. Fold dispersion describes variability, not a significance test. Training sets overlap and the same CV selected hyperparameters. No inferential superiority shown. Include the table and rule. Code no · tests no · retraining no · thesis-only yes.

## R08 — Precision–recall and calibration · PARTIALLY VERIFIED

**Requirement and recovery.** No saved row-level UCI hold-out score file located in the experiment outputs. `F/integration_check.json` contains synthetic integration vectors only. M L302–317, 340–371 and V L182–203, 248–254 retain pipelines and aggregate results. A full precision–recall curve and Average Precision (AP) are recoverable **without retraining** by scoring the saved hold-out rows. Two confusion matrices or ROC images cannot supply the curve.

| Input | Identification and integrity |
|---|---|
| Primary cohort in R01 | SHA-256 `391c9425c9028b94e1342ea47a4033e7566af9ebe099c0df39dff2b6effd447a` matches C L194, U L2–16 and `B/metadata.json` L4–10 |
| `B/full.joblib` | `uci_readmission_v1`, XGBoost 3.4.1, 30 inputs, SHA-256 measured `48ec49d4d34f5717ff4d8528e25f49054caef036169b2db04c44b71493f7797e` |
| `B/platform.joblib` | Same version, 26 inputs, SHA-256 `936d5992cd97bfe9cd811ff82622eef6a6348d47adf6f6acd3a1030df9bd9419`, matches Odoo contract L2–4 |
| Environment | `B/metadata.json` L12–21, 236–248, U L70–77, `requirements-ml.lock.txt` L1–37. Python 3.12.2, sklearn 1.9.1, NumPy 2.5.5, pandas 3.1.1, joblib 1.6.0. |

**Replayed raw scores.** Used M L84–108, 154–164 semantics and loaded input order. Both classes arrays are [0,1]. The class-weighted `predict_proba` column 1 is a ranking score. `readmitted_30d=1` means `<30`. The 19,845 test rows comprise 2,298 positive and 17,547 negative. J L776–910 and the independently replayed full model agree. Classify with ≥ threshold.

| Threshold | TN | FP | FN | TP | Precision | Recall | F1 | Accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.50 | 11,646 | 5,901 | 956 | 1,342 | 0.185282 | 0.583986 | 0.281312 | 0.654472 |
| 0.55 | 13,741 | 3,806 | 1,242 | 1,056 | 0.217195 | 0.459530 | 0.294972 | 0.745629 |

Precision increases by 0.031912, recall decreases by 0.124456, F1 increases by 0.013660. There are 2,095 fewer false positives and 286 fewer true positives. V L40–44, 105–120, 223–235 selects 0.55 on raw development OOF scores across 0.30–0.70 in 0.05 steps by highest mean fold F1 rounded to four places, breaking ties toward 0.50 (0.283170 vs 0.275740). The artifact metadata retains 0.50. These operating points are unrelated to a calibrated probability cutoff.

**Calibration implementation.** V L52–100, 182–221 and M L172–181 regenerate five development out-of-fold (OOF) score partitions per fixed configuration. Each row is scored by a base learner trained on the other patients. Platt here is sklearn LogisticRegression(C=1e6, max_iter=1000) on the single raw positive-class score, not the margin or logit. Isotonic is clipped outside range. For each fold, fit the map on the other four folds' OOF score-label pairs, predict the excluded fold and pool. Same patient partition throughout. Choose the lower pooled development Brier among sigmoid and isotonic per variant, then fit the chosen sigmoid on **all** development OOF pairs and apply to frozen development-trained model scores on test. No test labels fit this map. The separate test regression on logit probabilities computes diagnostic intercept and slope only.

This is cross-fitting, **not fully nested**. Base models generating other folds' calibration inputs can have trained on the current assessment fold. Hyperparameters also used the same development folds. Development calibration is susceptible to dependence and selection optimism. `ml/tests/test_uci_validation.py` L30–73 covers direct fold-label exclusion and metrics, without demonstrating nested isolation.

| Pipeline | Dev raw Brier | Dev sigmoid | Dev isotonic | Test raw Brier | Test sigmoid | Test sigmoid slope / ECE |
|---|---:|---:|---:|---:|---:|---|
| Full | 0.22113445 | 0.09597782 | 0.09604838 | 0.21895963 | 0.09713345 | 1.07895 / 0.00650 |
| Platform | 0.22678274 | 0.09718334 | 0.09724812 | 0.22560277 | 0.09874550 | 1.04804 / 0.00606 |

J L116–445 and 446–774 supply calibration summaries and bin points. V L74–100 clips to [10⁻⁶,1−10⁻⁶], averages squared errors, uses prevalence × (1−prevalence) as reference and up to ten quantile bins for ECE. Reproduced raw test Brier in float64. Historical calibrated test means 0.112647/0.112853 vs observed 0.115797, skill 0.05132/0.03558 vs reference 0.102388. Both sigmoid reports pass internal skill >0, absolute mean error ≤0.01, slope 0.8–1.2 and ECE ≤0.02. No clinical reliability claim follows.

**MISSING EVIDENCE.** `F/calibration_curves.png`, `F/calibration_curves.pdf` and J exist. No serialized calibrator, fitted Platt coefficients or row-level OOF predictions found. Diagnostic intercept and slope are not Platt coefficients. Exact independent calibrated replay needs the original map or recovery of development OOF scores and a map refit. Without those files this requires five base refits per variant, in a separate future workspace. No such work was done. The service returns uncalibrated platform scores only (`ml/service/readmission_service.py` L49, 121–130, 169–176, A L20–23, `O/views/ehealth_encounter_readmission_views.xml` L23–40). Calibration remains experimental.

**Phase 3 plan.** Check hashes and versions. Load the primary CSV with M L84–87 missing-value rules. Keep `holdout == 'test'` in source order, align labels and features from the same frame, check class order and use unrounded full scores. Assert both matrices and AUC first. Compute sklearn `precision_recall_curve(y, scores, pos_label=1, drop_intermediate=False)` and `average_precision_score(y, scores, pos_label=1)`. Plot recall horizontally, precision vertically, mark 0.50 and 0.55 from direct counts, and show prevalence 11.58% as the reference. Report AP separately from trapezoidal area. Label cohort, model, score type and test N. Do not choose a new cutoff on test. No figure or AP generated here.


## R09 — End-to-end FHIR-to-Odoo validation · REQUIRES ADDITIONAL TESTING

**Requirement and actual comparison.** `scripts/check_ml_integration.py` L21–46, 50–74 queries existing ended IMP records in an Odoo shell as admin, checks eligibility, times a feature build, then separately calls the real encounter action. The action recomputes eligibility and inputs, calls FastAPI and writes fields (A L43–76). The script reads values within the transaction, checks an unavailable service and rolls back. It saves the first feature vector in a validation file. Odoo retains only a hash, not that vector. V L371–386 feeds those recorded vectors into `B/platform.joblib` and compares `round(direct,4)` with the stored field.

- `F/e2e_odoo.json` L2–1012, 1013–1044, 1045–1065 records 29 examined, 24 scored, 5 excluded for the acute/SNF criterion, **0/24** meeting every local UCI population check. The failed-service case left prior values unchanged. The search has no sample-file restriction. Do not identify these 29 with the R06 sample.
- `F/integration_check.json` L2–59, 60–1094 reports 26 keys each and maximum absolute difference at four decimals 0. Fresh direct inference reproduced all 24 recorded direct scores and all 24 rounded stored values. Canonical feature SHA-256 (R L111–113) matched all 24 inputs, and all recorded cutoff checks were true. The artifact hash matches R08. The historical HTTP response bodies were not saved separately. No new live HTTP, database commit or browser verification.
- `F/latency.json` L2–10 and V L345–368 give **18.201 ms median**, 33.8975 ms p95 for 100 sequential local /predict requests using one fixed constructed contract row and one excluded warm-up. The 24 action timings in `F/e2e_odoo.json` L3–1012 yield **39.15 ms median** from the recorded tenths (≈39 ms), mean 177.3, max 2,624.8. This includes eligibility, rebuilding, HTTP and ORM write after the first extraction. Neither series measures an entire browser workflow. Do not subtract their medians.
- T L44–65, 82–178, 271–298 supplies a separate hand-written expected vector from constructed ORM records with mocked HTTP for writes. `ml/tests/test_ml_service.py` L65–101 tests API contract, direct parity and numeric imputation independently. These do not establish a single raw-JSON-to-persisted-result chain. A shared extraction error could pass every score comparison.

**Minimum future test design.** In an isolated database with synthetic bundles only, freeze a reviewer-authored worksheet of all 26 literal values per case before running application code. Derive it by hand from fixture times, links, terminology and the agreed R05 policy. Do not use the importer, extractor, production helpers, stored integration vectors or generated expectations as the oracle.

1. Import the JSON using the production batch path. Verify counts, typed Patient/Encounter links, optional reason Condition, Medication coding and encounter ownership. Mix relative and fullUrl references. Repeat unchanged, then check a changed field. Malformed/mismatched references must fail atomically.
2. Assert inclusion status and all keys, types and exact expected values **before** scoring. Capture the actual request and response through a test-only observer with real local FastAPI. Require only the agreed 26 values.
3. Run the frozen platform pipeline independently on the hand-written vector in artifact order. Compare the unrounded API score within a declared numerical tolerance (suggested absolute 10⁻⁶), version and checksum. Verify Odoo score rounded to four decimals, basis, notes, feature hash computed independently, cutoff and calculation time. Read again from a fresh transaction in the disposable database to test persistence. For blocked inputs assert no HTTP and no score change.
4. Compare each baseline with its future-data variant. Require invariance for unavailable facts, plus a positive control where moving the same event to before cutoff changes the expected input. Archive aggregate pass/fail by stage only.

| Synthetic fixture | Independently specified expectation |
|---|---|
| Normal | Female age 64, finished IMP spanning two UTC calendar days (date difference 2), no reason, only confirmed type 2 diabetes recorded during stay, qualifying ED ending at admission and one earlier AMB, no earlier IMP. Two timely lab Observations (glucose 250 mg/dL, HbA1c 7.5%), one metformin code ordered twice. R04 rows 1–11 = [2,2,1,1,1,0,1,0,60,1,1], 12–18 = [emergency,emergency_room,diabetes,missing,missing,>200,>7], 19 = steady, 20–26 = no. Expect the local population check to pass. |
| Missing data | Remove labs, requests, ED and diagnoses. Expect zero related counts/flags, missing admission and diagnosis levels, both not_measured, eight no values and demonstration basis. Separately remove birth date or end and expect blocking. |
| Boundary | Shift each timestamp just before, exactly at and just after D0. Include late issue with early collection, early onset with late recording, absent recording, future order, UTC offsets, fractional seconds, 365-day and 24-hour edges. Freeze whether unknown release blocks or excludes before execution. |
| Overlap and transfer | Add a concurrent encounter with a separate lab, ED crossing A0 and D0, open vs future-ended ED, previous IMP spanning A0, SNF and contiguous transfer. Under proposed strict policy exclude unrelated labs, future ends and current-episode segments from completed prior visits. Test one genuinely earlier completed IMP as a positive control. |


## R10 — Synthea reconstruction · PARTIALLY VERIFIED

**Requirement and provenance.** Let RUN be `synthea-4.0.0_p1000_seed{n}_ref20261122_hist0_excl-Claim-ExplanationOfBenefit` with n in 42–46. Each row below references `../data/synthea_raw/RUN/generation.json` L2–19, its sole `metadata/` JSON L3–18 (exact names below), `../data/synthea_logs/RUN.log` at the indicated totals line, `data/processed/RUN/readmission_analysis.report.txt` L1–81, `data/processed/RUN/readmission_analysis.csv` and `data/processed/ml/RUN/readmission_features.csv`. CSV line ranges are L1 through acute+1 and eligible+1 respectively. Batch aggregation is X L166–229 and D L11–177.

| Population seed = clinician seed | Target living | Exported (dead) | Acute | Eligible (people) | All-cause | Initial positives | Threads / heap | D lines / log line |
|---|---:|---:|---:|---:|---:|---:|---|---|
|42|1,000|1,131 (131)|1,893|1,881 (654)|70|11|4 / 3g|12–44 / 1775|
|43|1,000|1,158 (158)|1,906|1,893 (660)|104|24|1 / 1200m|45–77 / 1834|
|44|1,000|1,164 (164)|2,120|2,105 (683)|208|12|1 / 1200m|78–110 / 1818|
|45|1,000|1,141 (141)|1,850|1,840 (676)|135|21|1 / 1200m|111–143 / 1794|
|46|1,000|1,145 (145)|2,005|1,991 (660)|140|14|1 / 1200m|144–176 / 1801|
|**Total**|**5,000**|**5,739 (739)**|**9,774**|**9,710 (3,333)**|**657**|**82**| |D 178–229|

Exact run-metadata filenames, in seed order under each RUN/metadata/ directory (run identifiers only).

- 42 `2026_11_23T14_22_05Z_1000_Massachusetts_0216879b_d242_4c73_83a5_c0a406015d99.json`
- 43 `2026_12_03T20_23_53Z_1000_Massachusetts_4c07b07b_a644_4698_9b7c_db3189284bb0.json`
- 44 `2026_12_03T20_51_02Z_1000_Massachusetts_6e63ff04_c1ee_40aa_a8ed_3ac764774e70.json`
- 45 `2026_12_03T21_06_47Z_1000_Massachusetts_4883b884_ea64_464a_bf9c_199eab9d4861.json`
- 46 `2026_12_03T21_20_57Z_1000_Massachusetts_97746566_4b59_4d8a_b977_30c7a6411702.json`

**Shared settings.** All five manifests use population and clinician seeds as above, reference and end 20261122, years_of_history 0 (full lifetime), Massachusetts, modules *, Java 21.0.13.1, FHIR transaction bundles with US Core 6.1.0 enabled, bulk and CSV false, hospital/practitioner and metadata exports true, Claim and ExplanationOfBenefit excluded. No other generation seed found. `scripts/generate_synthea.ps1` L63–84, 106–121 and `scripts/run_synthea_batches.ps1` L7–24, 43–72 confirm the scheme. Reused pilot 42 predates the December extension and has an older original output path in its manifest. Logs 43–46 L1–17 confirm SerialGC. The historical `synthea_ml_extended_evaluation` notes (L75–105, unavailable here) report G1 for the pilot. [Phase 4](thesis_phase4_synthea_validation.md#provenance-and-batch-reconstruction) records the flag as unverified. Avoid claiming demonstrated settings equivalence.

The project labels the JAR **4.0.0**. All run metadata and the currently referenced `../synthea/synthea-4.0.0/synthea-with-dependencies.jar` internal `version.txt` L1 and `META-INF/MANIFEST.MF` L4 report **v3.4.0-18-ga07a65555**. [Phase 4](thesis_phase4_synthea_validation.md#provenance-and-batch-reconstruction) records both identifiers, as did the historical `synthea_fhir_analysis` notes (L58–60, unavailable here). Both the pilot and subsequent JAR paths currently give SHA-256 `ed43c20ad40ba5c3bc724503a5af032715fe3c491620b766148e7c2361e6ecc1`. Historical manifests do not bind this binary by hash. Internal module paths below refer to this local JAR.

### Stages of inference

1. **Predefined eligibility.** H L95–109, 237–276, 312–360, 480–493 and R01 define valid patient-linked periods, acute episode merging and follow-up. Neither planned index type nor adult status is required. The reference and feature pipelines share label logic, so agreement checks consistency rather than independent clinical validity.
2. **Initial automatic classification.** H L342–391 and `ml/src/readmission_features.py` L115–130. Recounted positives from the five reference CSVs, verified all five feature hashes against D, and matched both labels for every eligible row by index encounter. No overlap of eligible patient sets across batches. The 82 positives correspond to 82 distinct subsequent encounters in 73 people, maximum three positives per person. In these positives the next unplanned and immediate next encounter coincided. Checked type and reason against raw `RUN/fhir/` encounter resources for all 82. No original labels changed.
3. **Local protocol checks.** `ml/results/synthea_extended/protocol.json` L2–28, 84–140, 269–274 records 2026-12-03 20:38:09 UTC, before D L10 (21:41:37 UTC), after the pilot and after seed 43 generation started (20:23:53 UTC). X L1153–1166 currently produces the same 15 substantive keys. Timestamp and source SHA-256 differ. The protocol supports a local analysis plan, without proving externally registered timing or an unchanged original source. The pilot was already known.
4. **Post-hoc exploration.** X L1075–1112 filters unclassified events, links the first returning encounter to procedures and conditions, and emits descriptive traces. The subsequent interpretation is distinct from both the initial target and the protocol gates.

**Feasibility.** X L111–123, 135–136, 295–305, 485–519, 631–659, D L929–1053, 1130–1186. Five shuffled sklearn StratifiedGroupKFold splits on the **pooled** data per repeat, stratifying on the primary target with `split_group` as patient. Recomputed counts on existing feature columns only, matching D L987–1024. These seeds index repeats independently of batch membership.

| Repeat random_state | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 |
|---|---:|---:|---:|---:|---:|
|42|17|17|16|16|16|
|43|17|17|16|16|16|
|44|17|16|16|16|17|
|45|16|17|17|16|16|
|46|16|17|17|16|16|

**16 is the actual minimum** over 25 counts, maximum 17, mean 82/5 = 16.4. A1 fails 82 <100, A2 passes 73 ≥50, A3 passes 3/82 = 3.66% ≤5%, A4 fails minimum 16 <20, A5 passes 9,710 vs 6,412 rows (55 implied events) for ten parameters. A5 code checks rows. B1 fails 48/82 = 58.54% >50%. B2 fails mean pooled grouped lookup AUC 0.830860 ≥0.80 using index planned category, type and reason. This is a diagnostic lookup. Tier A stops LR/RF/XGBoost training. The projected 164 at 10,000 met a stage trigger, but the projection is no experiment or guarantee of the minimum fold size. No second stage is needed for this audit.

### Accounting for all 82

**Protocol classes.** Reapplied X L90–108, 247–266 to the subsequent encounter type and reason. D L305–400 preserves the results. `ml/tests/test_synthea_extended.py` L46–59, 78–101 covers mechanism and grouping checks. The signatures identify plausible mechanisms, without recording the generator's random branch for each encounter.

| Seed | CABG ward | CHF | CABG work-up | Unclassified | Total |
|---|---:|---:|---:|---:|---:|
|42|7|3|1|0|11|
|43|11|4|1|8|24|
|44|9|0|0|3|12|
|45|14|3|0|4|21|
|46|5|0|0|9|14|
|**Total**|**46**|**10**|**2**|**24**|**82**|

- **46** admission-to-ward plus CABG-history signatures. `modules/heart/cabg/postop.json` L234–250, 358–366 has a constant 0.106 transition and 1–30 day delay. 10.6% is the branch probability, 46/82 = 56.1% is the observed share of initial positives.
- **10** chronic congestive heart failure reason matches. `modules/congestive_heart_failure.json` L167–181, 239–290, 376–389, 598–621 includes a 70% telemedicine branch, daily 1% potential flare there, 50% acute branch, conditional ICU routing or 84% inpatient branch. Reason alone does not establish a specific path. These are outside the fixed numerator.
- **2** abnormal cardiac imaging reason matches. Both raw encounters contain pre-surgery testing and scheduling. `modules/heart/cabg/cabg_referral.json` L63–74, 258–269 links the reason to immediate surgical admission and preoperative testing. Protocol class scheduled pathway, counted with 46 for B1. This is an inference about simulator structure, not independent adjudication of elective intent.
- **24** unclassified retained in the B1 denominator. Their index groups were 14 other unplanned, 7 planned, 2 CABG pathway and 1 CHF (D L391–398). Index groups overlap return mechanisms conceptually and cannot be added to them.

**Post-hoc ledger.** Rechecked all 24 traces against the associated raw Procedure and Condition displays, with 24 matches. `S/unclassified_trace.json` (line ranges below), the historical `synthea_ml_extended_evaluation` notes (L223–248, unavailable here) and the [module checks summarized in Phase 4](thesis_phase4_synthea_validation.md#post-hoc-review-confined-to-the-original-24) support the following mutually exclusive descriptive accounting. Raw encounter context was inspected without recording identifiers.

| Return evidence | Count | Trace lines | Defensible interpretation |
|---|---:|---|---|
| Aortic valve pathway | 7 | 29–47, 74–165, 215–235, 303–340 | Four explicit transcatheter implantations, one replacement with bypass, one surgical referral/planning and one pre-surgery assessment. Seven pathway cases do not equal seven confirmed operations. `modules/heart/avrr/sequence.json` L15–25 and `modules/heart/avrr/avrr_referral.json` L319–358 show inpatient follow-up and delayed surgery. |
| Dental inpatient coding | 9 | 48–73, 166–183, 249–274, 341–381, 395–408 | Dental procedure or dental-code patterns including preventive care and restorations. `modules/dental/dental_hospital.json` L7–18 uses inpatient class. |
| Sleep testing | 2 | 184–198, 288–302 | Assessment/monitoring matching `modules/sleep_apnea.json` L133–146 inpatient overnight test. |
| Tubal pregnancy treatment | 3 | 3–15, 236–248, 275–287 | Acute-looking coincident returns in the narrative. |
| Patellar tendon rupture care | 1 | 16–28 | Joint manipulation/postoperative care. Urgency and independence from index are inferred. |
| Breast lesion excision | 1 | 382–394 | Procedure evident, elective status inferred. |
| CABG-associated ICU transfer | 1 | 199–214 | ICU transfer with CABG history, distinct from the ward rule. Nearby bypass procedures within three days support association. A separate new elective operation is not established by the trace. |

**Reconciliation.** 46 + 10 + 2 + (7 + 9 + 2 + 3 + 1 + 1 + 1) = 82. Historical exploratory grouping puts 46 + 2 + 7 = 55 fixed/scheduled candidates, 9 + 2 = 11 coding artifacts, 10 CHF and 6 other returns. The six include four described as acute and two as elective. They are kept separate even when procedure-related. Do not add the two inferred elective cases again or report “only four true unplanned events”. Intent, relation and exact module attribution remain uncertain. `S/post_hoc_supplement.json` L1–15 reports 3,245 dental-signature **index** rows including five positive indices and 40/40 sampled dental-procedure matches. These are a different denominator from nine dental **returns**. No residual uncounted events, no independently validated replacement target.


## R11 — Final scientific claims · VERIFIED

**Requirement and results.** Each figure below belongs to UCI. M L285–309 and V L157–177, 223–246 separate the saved test evaluations from the development-only feature comparisons.

| Claim | Source value | Report as | Evidence |
|---|---:|---:|---|
| Full, 30 features, hold-out ROC-AUC | 0.6794242473 | 0.679 | U L1427–1438, J L864–891, replay |
| Odoo-compatible, 26 features, hold-out ROC-AUC | 0.6473759174 | 0.647 | U L1440–1451, J L892–898, replay |
| Full F1 at 0.55, hold-out | 0.2949720670 | 0.295 | J L878–891, replay |
| Platform mean CV ROC-AUC | 0.6443583529 | 0.6444 | U L1351–1425, J L1084–1106 |
| Platform + discharge disposition, 27 inputs, mean CV ROC-AUC | 0.6696183521 | 0.6696 | J L1151–1172 |
| Full mean CV ROC-AUC | 0.6695013936 | 0.6695 | U L1312–1340, J L1195–1216 |

The hold-out gap is 0.03204833. Reintroducing disposition alone adds 0.02526 in mean CV AUC. Adding change, procedures or specialty separately yields 0.64394417, 0.64501978 or 0.64629355 (J L1107–1150, 1173–1194). The slight 27-vs-30 reversal is descriptive. It neither identifies a causal effect nor validates disposition availability in Odoo. The full 0.55 result cannot be attributed to the deployed model. The majority baseline has 0.88420 accuracy and zero recall (J L899–905).

**Evidence boundaries.** The internal UCI split measures discrimination and operating points. The synthetic importer shows typed relationship handling. Replay shows score consistency for identical features. Independent extraction correctness is open, especially for availability at discharge. No evidence of clinical effectiveness, external validation, prospective performance, general FHIR compliance or improved decisions. The historical full AUC interval 0.66682–0.69203 is an analytic approximation (V L123–128, 237–239, J L906–910), without patient-cluster adjustment.