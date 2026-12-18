# Final mapping from UCI to the Odoo extraction policy

Rows follow the Phase 1 numbering. The first 26 are in actual platform input order. The four omitted inputs appear last. Full position gives the separate 30-column artifact order. There is one exact encoding conditional on accepted values, 25 approximate mappings and four exclusions. Exact encoding does not imply equivalent clinical recording.

## Reading the table

A and D are the individual index admission and discharge in UTC. Compare instants with the stored fractions (up to nine digits). All supplied source versions must be available by D. A later Patient or index version blocks scoring. Ignore later versions of other resources. Missing meta.lastUpdated leaves availability uncertain. The importer stores source_updated and time_fractions and takes the later supplied timestamp for a request and its referenced Medication. This snapshot cannot recover prior versions or true ingestion time.

Scoring requires a finished, non-SNF acute IMP with an end, known birth date, accepted male/female code and no recorded death by D. The diabetes diagnosis, 1–14 day stay, lab and medication checks distinguish local eligibility from demonstration-only use. Old imports need source reimport to recover previously discarded fields.

Stay ownership requires the same patient and the index encounter link. A missing link is allowed only if no competing visit covers the fact instant, including open visits. Ignore planned, cancelled, entered-in-error and detectably late competing visits. A link to another encounter always excludes the fact. Observation.effectiveDateTime supplies clinical time and Observation.issued supplies release time. Both are needed, even for counts. No issue time or a non-final status excludes a result. A1c ties use the later record ID. Glucose and A1c require the specified quantity units.

Accepted request intents are order, original-order, reflex-order, filler-order and instance-order. Status must be active, on-hold, completed or stopped. Match lowercased display substrings with combinations taking precedence, union across orders. Rare means the other 15 of the original 23 drug fields. No display match may coexist with a counted medication code. Up and down are UCI statuses unavailable from this method.

Prior visits use 365 elapsed days. For IMP, move the continuity boundary back from admission across earlier non-SNF inpatient segments with open ends or ends touching or crossing the boundary. Exclude connected segments. A completed ED ending at admission may count in both the emergency history and admission proxy. The Synthea 24-hour episode merger is separate.

For diagnosis history filter non-diagnosis display suffixes. Use the index reason first if present, then recorded during-stay diagnoses in increasing time and ID order, then earlier active diagnoses in reverse order. Deduplicate the ranks by code. Counts instead use system and code, including a qualifying primary reason. UCI groups ICD-9. Odoo uses ICD-10 prefixes or first matching display keywords, else other.

N means numeric or binary with training median for genuine nulls. Explicit zeros remain zeros. K means categorical with allowed named levels, one-hot encoding and rare grouping. No categorical imputation. Missing evidence can reflect incomplete capture. Missing required source fields can fail import before scoring. No excluded feature is sent as a placeholder.

Field abbreviations expand from Bundle.entry[].resource. PT = Patient / ehealth.patient, E = Encounter / ehealth.encounter, L = Observation / ehealth.observation, Cdx = Condition / ehealth.condition, Rx = MedicationRequest / ehealth.medication.request. Rx coding uses medicationCodeableConcept.coding or medicationReference to Medication.code.coding. For stay facts, subject.reference and encounter.reference determine identity and attribution. Code means the relevant coding including system, code and display where supplied.

Sources include the Phase 1 R04 table, Phase 2 lines 15–63, ml/src/uci_preprocessing.py lines 79–103 and 158–195, ml/models/uci_readmission_v1/metadata.json and the addon services fhir_mapping.py lines 164–419 and 651–685, fhir_importer.py, readmission_model_contract.json and readmission_risk.py. Extractor line numbers below refer to readmission_risk.py after Phase 2.

## Features and transformations

| Row | Full Position | Input | Uci Variable | Fidelity | Transformation | Missing |
|---|---|---|---|---|---|---|
| 1 | 1 | time_in_hospital | time_in_hospital | Approximate | UTC date difference, no rounding of elapsed hours or clamping | block / N |
| 2 | 2 | num_lab_procedures | num_lab_procedures | Approximate | Count laboratory Observation rows, no separate component or Procedure count | 0 / N |
| 3 | 4 | num_medications | num_medications | Approximate | Distinct code strings, irrespective of system, requests rather than administration | 0 / N |
| 4 | 5 | number_outpatient | number_outpatient | Approximate | Count AMB including wellness | 0 / N |
| 5 | 6 | number_emergency | number_emergency | Approximate | Count EMER, including an ED lead-in | 0 / N |
| 6 | 7 | number_inpatient | number_inpatient | Approximate | Count separate prior IMP visits except reason 25675004 and current continuity chain | 0 / N |
| 7 | 8 | number_diagnoses | number_diagnoses | Approximate | Distinct (system, code) plus qualifying primary reason | 0 / N |
| 8 | 9 | rare_diabetes_medications | 15 remaining columns | Approximate | Count distinct rare matches vs UCI sum of non-No | 0 / N |
| 9 | 10 | age_decade | age | Approximate | Completed years at UTC discharge, floor to decade, cap 90 vs UCI bracket start | block / N |
| 10 | 11 | gender_female | gender | Exact for accepted codes | female 1, male 0 | block / N |
| 11 | 13 | diabetes_medication | diabetesMed | Approximate | Any of 23 matches vs Yes/No | 0 / N |
| 12 | 14 | admission_type | admission_type_id | Approximate | ED → emergency, no elective or urgent inference | missing / K |
| 13 | 16 | admission_source | admission_source_id | Approximate | ED → emergency_room | missing / K |
| 14 | 17 | diag_1_group | diag_1 | Approximate | Group rank 1 | missing / K |
| 15 | 18 | diag_2_group | diag_2 | Approximate | Group rank 2 | missing / K |
| 16 | 19 | diag_3_group | diag_3 | Approximate | Group rank 3 | missing / K |
| 17 | 20 | max_glu_serum | max_glu_serum | Approximate | 2339-0 or 2345-7 quantity mg/dL, maximum >300, else >200, else norm | not_measured / K |
| 18 | 21 | a1c_result | A1Cresult | Approximate | 4548-4 quantity %, latest effective instant then ID, >8, else >7, else norm | not_measured / K |
| 19 | 22 | med_metformin | metformin | Approximate | metformin match → steady, else no | no / K |
| 20 | 23 | med_repaglinide | repaglinide | Approximate | repaglinide match → steady, else no | no / K |
| 21 | 24 | med_glimepiride | glimepiride | Approximate | glimepiride match → steady, else no | no / K |
| 22 | 25 | med_glipizide | glipizide | Approximate | glipizide match → steady, else no | no / K |
| 23 | 26 | med_glyburide | glyburide | Approximate | glyburide match → steady, else no | no / K |
| 24 | 27 | med_pioglitazone | pioglitazone | Approximate | pioglitazone match → steady, else no | no / K |
| 25 | 28 | med_rosiglitazone | rosiglitazone | Approximate | rosiglitazone match → steady, else no | no / K |
| 26 | 29 | med_insulin | insulin | Approximate | insulin match → steady, else no | no / K |
| 27 | 12 | diabetes_medication_change | change | Excluded | UCI Ch=1, No=0, no longitudinal dose comparison | omitted / full N |
| 28 | 3 | num_procedures | num_procedures | Excluded | UCI integer count | omitted / full N |
| 29 | 15 | discharge_disposition | discharge_disposition_id | Excluded | UCI ID dictionary, normalize label | omitted / full missing level K |
| 30 | 30 | medical_specialty | medical_specialty | Excluded | UCI specialty, ? → missing | omitted / full missing level K |

## Source fields

| Row | Input | Resource | Fhir | Odoo |
|---|---|---|---|---|
| 1 | time_in_hospital | Patient + index Encounter | E period.start/end | E period_start/end |
| 2 | num_lab_procedures | Observation | L category + effectiveDateTime, issued, status, encounter.reference | L category, effective_datetime, issued_datetime, status, encounter link |
| 3 | num_medications | MedicationRequest + optional Medication | Rx code + authoredOn, intent, status, encounter.reference | Rx medication_code, authored_on, intent, status, encounter link |
| 4 | number_outpatient | Encounter | E class.code, period.start, status, period.end | E encounter_class, period_start, status, period_end |
| 5 | number_emergency | Encounter | E class.code, period.start, status, period.end | E encounter_class, period_start, status, period_end |
| 6 | number_inpatient | Encounter | E class.code, period.start, reasonCode, status, period.end | E encounter_class, period_start, reason_code, status, period_end |
| 7 | number_diagnoses | Condition + index Encounter | Cdx code and dates + E reasonCode (onsetDateTime, recordedDate, abatementDateTime) | Cdx code_system, code, code_display and dates + E reason_code/display (onset_datetime, recorded_datetime, abatement_datetime) |
| 8 | rare_diabetes_medications | MedicationRequest + optional Medication | Rx display + authoredOn, intent, status, encounter.reference | Rx medication_display, authored_on, intent, status, encounter link |
| 9 | age_decade | Patient + index Encounter | PT birthDate + E period.end | PT birth_date + E period_end |
| 10 | gender_female | Patient + index Encounter | PT gender | PT gender |
| 11 | diabetes_medication | MedicationRequest + optional Medication | Rx display + authoredOn, intent, status, encounter.reference | Rx medication_display, authored_on, intent, status, encounter link |
| 12 | admission_type | Encounter | E class.code + period.start/end, status | E encounter_class, period_start/end, status |
| 13 | admission_source | Encounter | E class.code + period.start/end, status | E encounter_class, period_start/end, status |
| 14 | diag_1_group | Condition + index Encounter | E reasonCode + Cdx code and dates (onsetDateTime, recordedDate, abatementDateTime) | E reason_code/display + Cdx coding and dates (onset_datetime, recorded_datetime, abatement_datetime) |
| 15 | diag_2_group | Condition + index Encounter | Cdx code and dates + E reasonCode (onsetDateTime, recordedDate, abatementDateTime) | Cdx coding and dates + E reason_code/display (onset_datetime, recorded_datetime, abatement_datetime) |
| 16 | diag_3_group | Condition + index Encounter | Cdx code and dates + E reasonCode (onsetDateTime, recordedDate, abatementDateTime) | Cdx coding and dates + E reason_code/display (onset_datetime, recorded_datetime, abatement_datetime) |
| 17 | max_glu_serum | Observation | L code, effectiveDateTime, valueQuantity, issued, status, encounter.reference | L code, effective_datetime, value_type/quantity/unit, issued_datetime, status, encounter link |
| 18 | a1c_result | Observation | L code, effectiveDateTime, valueQuantity, issued, status, encounter.reference | L code, effective_datetime, value_type/quantity/unit, issued_datetime, status, encounter link |
| 19 | med_metformin | MedicationRequest + optional Medication | Rx display + authoredOn, intent, status, encounter.reference | Rx medication_display, authored_on, intent, status, encounter link |
| 20 | med_repaglinide | MedicationRequest + optional Medication | Rx display + authoredOn, intent, status, encounter.reference | Rx medication_display, authored_on, intent, status, encounter link |
| 21 | med_glimepiride | MedicationRequest + optional Medication | Rx display + authoredOn, intent, status, encounter.reference | Rx medication_display, authored_on, intent, status, encounter link |
| 22 | med_glipizide | MedicationRequest + optional Medication | Rx display + authoredOn, intent, status, encounter.reference | Rx medication_display, authored_on, intent, status, encounter link |
| 23 | med_glyburide | MedicationRequest + optional Medication | Rx display + authoredOn, intent, status, encounter.reference | Rx medication_display, authored_on, intent, status, encounter link |
| 24 | med_pioglitazone | MedicationRequest + optional Medication | Rx display + authoredOn, intent, status, encounter.reference | Rx medication_display, authored_on, intent, status, encounter link |
| 25 | med_rosiglitazone | MedicationRequest + optional Medication | Rx display + authoredOn, intent, status, encounter.reference | Rx medication_display, authored_on, intent, status, encounter link |
| 26 | med_insulin | MedicationRequest + optional Medication | Rx display + authoredOn, intent, status, encounter.reference | Rx medication_display, authored_on, intent, status, encounter link |
| 27 | diabetes_medication_change | No extraction | No path read for change | No mapped field |
| 28 | num_procedures | No extraction | Procedure not imported | No model/field |
| 29 | discharge_disposition | No extraction | E hospitalization.dischargeDisposition not read | No mapped field |
| 30 | medical_specialty | No extraction | No path read, no PractitionerRole import | No model/field |

## Availability and attribution

| Row | Input | Policy | Time Rule | Attribution | Limitation | Extractor Lines |
|---|---|---|---|---|---|---|
| 1 | time_in_hospital | Index | Discharge snapshot, UTC calendar dates for age and length | Index and its subject only | History of edits unavailable | 208-254,265-266,280-289 |
| 2 | num_lab_procedures | Lab | Effective in [A,D], final and issued by D | Stay ownership rule | Component counts and unissued results omitted | 133-160,237-238,280-281 |
| 3 | num_medications | Order | Authored in [A,D], accepted order intent and status, both versions checked | Stay ownership rule | Orders only, no administration or dose trend | 41-54,102-108,133-160,261-263,282-298 |
| 4 | number_outpatient | Prior | Start in [A minus 365 days,A), finished with end by A | Same patient, exclude index | Visit counts depend on capture and classification | 163-182,283-285 |
| 5 | number_emergency | Prior | Start in [A minus 365 days,A), finished with end by A | Same patient, exclude index | Visit counts depend on capture and classification | 163-182,283-285 |
| 6 | number_inpatient | Inpatient | Prior window, finished non-SNF IMP ending before index chain | Same patient, walk back through touching or overlapping IMP segments | Positive gaps stay separate | 163-182,285 |
| 7 | number_diagnoses | Dx | Onset AND recorded by D, abatement absent or at/after A, plus index reason | Patient history across visits | Heuristic coding, no validated crosswalk | 55-99,184-194,267-277,303-324 |
| 8 | rare_diabetes_medications | Order | Authored in [A,D], accepted order intent and status, both versions checked | Stay ownership rule | Orders only, no administration or dose trend. Missing display may mask exposure | 41-54,102-108,133-160,261-263,282-298 |
| 9 | age_decade | Index | Discharge snapshot, UTC calendar dates for age and length | Index and its subject only | History of edits unavailable | 208-254,265-266,280-289 |
| 10 | gender_female | Index | Discharge snapshot, UTC calendar dates for age and length | Index and its subject only | History of edits unavailable | 208-254,265-266,280-289 |
| 11 | diabetes_medication | Order | Authored in [A,D], accepted order intent and status, both versions checked | Stay ownership rule | Orders only, no administration or dose trend. Missing display may mask exposure | 41-54,102-108,133-160,261-263,282-298 |
| 12 | admission_type | ED | Finished EMER, start before A, known end in [A minus 24 h,D] | Same patient, overlap through admission allowed | Temporal association only | 196-204,291-292 |
| 13 | admission_source | ED | Finished EMER, start before A, known end in [A minus 24 h,D] | Same patient, overlap through admission allowed | Temporal association only | 196-204,291-292 |
| 14 | diag_1_group | Dx | Onset AND recorded by D, abatement absent or at/after A, plus index reason | Patient history across visits | Heuristic coding, no validated crosswalk | 55-99,184-194,267-277,303-324 |
| 15 | diag_2_group | Dx | Onset AND recorded by D, abatement absent or at/after A, plus index reason | Patient history across visits | Heuristic coding, no validated crosswalk | 55-99,184-194,267-277,303-324 |
| 16 | diag_3_group | Dx | Onset AND recorded by D, abatement absent or at/after A, plus index reason | Patient history across visits | Heuristic coding, no validated crosswalk | 55-99,184-194,267-277,303-324 |
| 17 | max_glu_serum | Band | Effective in [A,D], final and issued by D | Stay ownership rule | Code string and unit only, no system or category check | 133-160,271-274,294-297 |
| 18 | a1c_result | Band | Effective in [A,D], final and issued by D | Stay ownership rule | Code string and unit only, no system or category check | 133-160,271-274,294-297 |
| 19 | med_metformin | Order | Authored in [A,D], accepted order intent and status, both versions checked | Stay ownership rule | Orders only, no administration or dose trend. Missing display may mask exposure | 41-54,102-108,133-160,261-263,282-298 |
| 20 | med_repaglinide | Order | Authored in [A,D], accepted order intent and status, both versions checked | Stay ownership rule | Orders only, no administration or dose trend. Missing display may mask exposure | 41-54,102-108,133-160,261-263,282-298 |
| 21 | med_glimepiride | Order | Authored in [A,D], accepted order intent and status, both versions checked | Stay ownership rule | Orders only, no administration or dose trend. Missing display may mask exposure | 41-54,102-108,133-160,261-263,282-298 |
| 22 | med_glipizide | Order | Authored in [A,D], accepted order intent and status, both versions checked | Stay ownership rule | Orders only, no administration or dose trend. Missing display may mask exposure | 41-54,102-108,133-160,261-263,282-298 |
| 23 | med_glyburide | Order | Authored in [A,D], accepted order intent and status, both versions checked | Stay ownership rule | Orders only, no administration or dose trend. Missing display may mask exposure | 41-54,102-108,133-160,261-263,282-298 |
| 24 | med_pioglitazone | Order | Authored in [A,D], accepted order intent and status, both versions checked | Stay ownership rule | Orders only, no administration or dose trend. Missing display may mask exposure | 41-54,102-108,133-160,261-263,282-298 |
| 25 | med_rosiglitazone | Order | Authored in [A,D], accepted order intent and status, both versions checked | Stay ownership rule | Orders only, no administration or dose trend. Missing display may mask exposure | 41-54,102-108,133-160,261-263,282-298 |
| 26 | med_insulin | Order | Authored in [A,D], accepted order intent and status, both versions checked | Stay ownership rule | Orders only, no administration or dose trend. Missing display may mask exposure | 41-54,102-108,133-160,261-263,282-298 |
| 27 | diabetes_medication_change | Excluded | No Odoo window | None | Unavailable, omitted from platform payload | No extraction |
| 28 | num_procedures | Excluded | No Odoo window | None | Unavailable, omitted from platform payload | No extraction |
| 29 | discharge_disposition | Excluded | No Odoo window | None | Unavailable, omitted from platform payload | No extraction |
| 30 | medical_specialty | Excluded | No Odoo window | None | Unavailable, omitted from platform payload | No extraction |
