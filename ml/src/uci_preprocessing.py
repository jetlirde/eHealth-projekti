"""ML-ready UCI Diabetes 130-US dataset: target, cohort, fit-free transformations and patient-grouped splits.

Preserve the raw files and write each cohort under data/processed/ml/uci_diabetes/.
Fit imputation, scaling, rare-level grouping and encoding only within training
folds in uci_models.py. See docs/thesis_phase3_ml_validation.md for split and
medication selection limitations.
"""
import argparse
import csv
import hashlib
import io
import json
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

import uci_readmission_data as data

TARGET = 'readmitted_30d'
SEED = 42
TEST_SHARE = 0.2
CV_FOLDS = 5

# Use the UCI <30 category as the positive outcome (Strack et al., 2014, section 2.3).
TARGET_MAPPING = {'<30': 1, '>30': 0, 'NO': 0}

# Apply exclusions in order, independently of model performance.
EXCLUSIONS = (
    ('expired', 'discharge disposition "Expired" (11, 19, 20, 21): death makes readmission impossible, '
                'every such row is labelled NO, so keeping them would teach the outcome',
     lambda row: row['discharge_disposition_id'] in data.EXPIRED_DISPOSITIONS),
    ('hospice', 'discharge to hospice (13, 14): end-of-life care, excluded by the original study',
     lambda row: row['discharge_disposition_id'] in data.HOSPICE_DISPOSITIONS),
    ('not_discharged', 'disposition 9 "Admitted as an inpatient to this hospital" or 12 "Still patient": '
                       'no discharge, so no prediction point',
     lambda row: row['discharge_disposition_id'] in ('9', '12')),
    ('invalid_gender', 'gender "Unknown/Invalid" (invalid demographic value)',
     lambda row: row['gender'] == 'Unknown/Invalid'),
)

# Use Strack et al. (2014), Table 2 ICD-9 groups, pooling groups below 3.5% into "other".
def diagnosis_group(code):
    """Strack et al. (2014) Table 2 group of an ICD-9 code as stored in diag_1..3; 'missing' for '?'."""
    if code == data.MISSING or not code:
        return 'missing'
    if code[0] in 'EV':
        return 'other'                       # external causes and supplementary classification
    if code.startswith('250'):
        return 'diabetes'                    # 250.xx
    value = float(code)
    whole = int(value)
    if 390 <= whole <= 459 or whole == 785:
        return 'circulatory'
    if 460 <= whole <= 519 or whole == 786:
        return 'respiratory'
    if 520 <= whole <= 579 or whole == 787:
        return 'digestive'
    if 800 <= whole <= 999:
        return 'injury'
    if 710 <= whole <= 739:
        return 'musculoskeletal'
    if 580 <= whole <= 629 or whole == 788:
        return 'genitourinary'
    if 140 <= whole <= 239:
        return 'neoplasms'
    return 'other'


# The historical 1% rule kept eight drugs. Count the other 15 together (13 below 0.1%).
# The original screening denominator is unknown. See docs/thesis_phase3_ml_validation.md.
KEPT_MEDICATIONS = ('metformin', 'repaglinide', 'glimepiride', 'glipizide', 'glyburide', 'pioglitazone',
                    'rosiglitazone', 'insulin')
RARE_MEDICATIONS = tuple(m for m in data.MEDICATION_COLUMNS if m not in KEPT_MEDICATIONS)
NUMERIC = ('time_in_hospital', 'num_lab_procedures', 'num_procedures', 'num_medications', 'number_outpatient',
           'number_emergency', 'number_inpatient', 'number_diagnoses', 'rare_diabetes_medications')
ORDINAL = ('age_decade',)
BINARY = ('gender_female', 'diabetes_medication_change', 'diabetes_medication')
CATEGORICAL = ('admission_type', 'discharge_disposition', 'admission_source', 'diag_1_group', 'diag_2_group',
               'diag_3_group', 'max_glu_serum', 'a1c_result', *(f'med_{m}' for m in KEPT_MEDICATIONS))
HIGH_CARDINALITY = ('medical_specialty',)
PREDICTORS = NUMERIC + ORDINAL + BINARY + CATEGORICAL + HIGH_CARDINALITY

PREDICTOR_SOURCES = {
    **{c: (c,) for c in NUMERIC if c != 'rare_diabetes_medications'},
    'rare_diabetes_medications': RARE_MEDICATIONS,
    'age_decade': ('age',), 'gender_female': ('gender',), 'diabetes_medication_change': ('change',),
    'diabetes_medication': ('diabetesMed',), 'admission_type': ('admission_type_id',),
    'discharge_disposition': ('discharge_disposition_id',), 'admission_source': ('admission_source_id',),
    'diag_1_group': ('diag_1',), 'diag_2_group': ('diag_2',), 'diag_3_group': ('diag_3',),
    'max_glu_serum': ('max_glu_serum',), 'a1c_result': ('A1Cresult',),
    **{f'med_{m}': (m,) for m in KEPT_MEDICATIONS}, 'medical_specialty': ('medical_specialty',),
}

METADATA = ('encounter_id', 'patient_nbr', 'holdout', 'cv_fold')
AUDIT = ('readmitted_raw', 'race')          # Exclude both fields from predictors.
COLUMNS = METADATA + (TARGET,) + AUDIT + PREDICTORS

# Document exclusions from the predictor set.
EXCLUDED_COLUMNS = {
    'encounter_id': 'C identifier, kept as metadata (it also tracks time, so it would leak trends)',
    'patient_nbr': 'C grouping key for patient-grouped splits, never a predictor',
    'readmitted': 'D outcome; the source of the target, kept as audit column readmitted_raw',
    'weight': 'E 96.9% missing',
    'payer_code': 'E 39.6% missing, insurance/administrative, not available in the FHIR platform',
    'race': 'E kept only as audit column for subgroup/fairness analysis, not a predictor, not in the platform',
    **{m: 'E prescribed in < 1% of rows, summarised in rare_diabetes_medications' for m in RARE_MEDICATIONS},
}

# Preliminary Odoo/FHIR mapping. See ml/results/thesis_phase4/final_feature_mapping.md.
FEATURE_CONTRACT = {
    'age_decade': ('available', 'ehealth.patient.birth_date and the discharge time, banded to decades'),
    'gender_female': ('available', 'ehealth.patient.gender'),
    'time_in_hospital': ('available', 'ehealth.encounter period_end - period_start, whole days (UCI: 1-14)'),
    'number_inpatient': ('transformable', 'acute inpatient episodes in the 365 days before admission (prior_acute_admissions_365d)'),
    'number_emergency': ('transformable', 'EMER encounters in the 365 days before admission (prior_emergency_visits_365d)'),
    'number_outpatient': ('transformable', 'AMB encounters in the 365 days before admission (prior_ambulatory_visits_365d); Synthea AMB includes wellness visits'),
    'num_lab_procedures': ('transformable', 'laboratory ehealth.observation during the stay; UCI counts lab tests, Synthea panels differ'),
    'num_medications': ('transformable', 'distinct medication codes of ehealth.medication.request authored during the stay'),
    'number_diagnoses': ('transformable', 'distinct ehealth.condition codes recorded by discharge; UCI counts coded encounter diagnoses (max 16)'),
    'diag_1_group': ('transformable', 'Encounter.reasonCode / conditions (SNOMED CT) mapped to ICD-9 groups; needs a SNOMED->ICD map and handles ICD-9 vs ICD-10 era'),
    'diag_2_group': ('transformable', 'secondary conditions of the stay, same mapping caveat'),
    'diag_3_group': ('transformable', 'secondary conditions of the stay, same mapping caveat'),
    'a1c_result': ('transformable', 'HbA1c observation (LOINC 4548-4) during the stay, banded <7 / 7-8 / >8, else not_measured'),
    'max_glu_serum': ('transformable', 'serum glucose observation (LOINC 2339-0) during the stay, banded norm / >200 / >300, else not_measured'),
    'diabetes_medication': ('transformable', 'any diabetes drug among the medication requests of the stay (RxNorm ingredient list)'),
    **{f'med_{m}': ('transformable', f'{m} prescribed during the stay (RxNorm ingredient); Up/Down dose changes unavailable (no dosage stored)')
       for m in KEPT_MEDICATIONS},
    'rare_diabetes_medications': ('transformable', 'count of the rare diabetes drugs prescribed during the stay (RxNorm)'),
    'diabetes_medication_change': ('unavailable', 'dose or drug changes during the stay: no dosage in Synthea/Odoo'),
    'num_procedures': ('unavailable', 'Procedure resources are not imported into Odoo'),
    'admission_type': ('transformable', 'emergency vs. elective approximated by admitted_via_emergency (EMER encounter before the admission)'),
    'admission_source': ('transformable', 'only "emergency room" can be approximated (EMER before the admission)'),
    'discharge_disposition': ('unavailable', 'Encounter.hospitalization.dischargeDisposition: 0.3% coverage in Synthea, not stored'),
    'medical_specialty': ('unavailable', 'admitting practitioner specialty: Practitioner/PractitionerRole are not imported'),
}
assert set(FEATURE_CONTRACT) == set(PREDICTORS)


def readmitted_30d(value):
    """The binary target from the official readmitted field."""
    try:
        return TARGET_MAPPING[value]
    except KeyError:
        raise ValueError(f'unexpected readmitted value {value!r}') from None


def _id_category(column, code, mappings, empty_codes):
    if code in empty_codes[column]:
        return 'missing'
    return '_'.join(mappings[column][code].lower().replace('/', ' ').replace(',', ' ').replace('.', ' ').split())


def _lab_category(value):
    return {'None': 'not_measured', 'Norm': 'norm'}.get(value, value)


def transform(row, mappings, empty_codes):
    """Transform a raw encounter without fitting parameters."""
    if row['gender'] not in ('Female', 'Male'):
        raise ValueError(f'encounter {row["encounter_id"]}: gender {row["gender"]!r} must be excluded first')
    out = {
        'encounter_id': row['encounter_id'],
        'patient_nbr': row['patient_nbr'],
        TARGET: readmitted_30d(row['readmitted']),
        'readmitted_raw': row['readmitted'],
        'race': 'missing' if row['race'] == data.MISSING else row['race'],
    }
    for column in data.NUMERIC_COLUMNS:
        out[column] = int(row[column])
    out['rare_diabetes_medications'] = sum(row[m] != 'No' for m in RARE_MEDICATIONS)
    out['age_decade'] = int(row['age'][1:].split('-')[0])          # "[70-80)" -> 70
    out['gender_female'] = int(row['gender'] == 'Female')
    out['diabetes_medication_change'] = {'Ch': 1, 'No': 0}[row['change']]
    out['diabetes_medication'] = {'Yes': 1, 'No': 0}[row['diabetesMed']]
    out['admission_type'] = _id_category('admission_type_id', row['admission_type_id'], mappings, empty_codes)
    out['discharge_disposition'] = _id_category('discharge_disposition_id', row['discharge_disposition_id'], mappings, empty_codes)
    out['admission_source'] = _id_category('admission_source_id', row['admission_source_id'], mappings, empty_codes)
    for column in data.DIAGNOSIS_COLUMNS:
        out[f'{column}_group'] = diagnosis_group(row[column])
    out['max_glu_serum'] = _lab_category(row['max_glu_serum'])
    out['a1c_result'] = _lab_category(row['A1Cresult'])
    for medication in KEPT_MEDICATIONS:
        out[f'med_{medication}'] = row[medication].lower()
    out['medical_specialty'] = 'missing' if row['medical_specialty'] == data.MISSING else row['medical_specialty']
    return out


def apply_exclusions(rows):
    """Apply exclusions in order and return retained rows and an exclusion log."""
    removed_log = []
    for name, reason, matches in EXCLUSIONS:
        removed = [row for row in rows if matches(row)]
        rows = [row for row in rows if not matches(row)]
        removed_log.append((name, reason, removed))
    return rows, removed_log


def first_encounter_per_patient(rows):
    """Use each patient's lowest encounter_id as a first-visit proxy in the absence of dates."""
    first = {}
    for row in sorted(rows, key=lambda r: int(r['encounter_id'])):
        first.setdefault(row['patient_nbr'], row)
    return list(first.values())


def build_cohorts(raw_rows):
    """Build primary and first-encounter sensitivity cohorts with exclusion logs."""
    duplicates = [key for key, count in Counter(row['encounter_id'] for row in raw_rows).items() if count > 1]
    if duplicates:
        raise ValueError(f'duplicate encounter_id values: {duplicates[:5]}')
    primary = apply_exclusions(raw_rows)
    # Follow Strack et al. (2014) by selecting the first encounter before
    # excluding death and hospice. Also exclude invalid gender values (at most 3 rows).
    first = first_encounter_per_patient(raw_rows)
    strack_rules = [e for e in EXCLUSIONS if e[0] in ('expired', 'hospice', 'invalid_gender')]
    kept, log = first, []
    for name, reason, matches in strack_rules:
        log.append((name, reason, [row for row in kept if matches(row)]))
        kept = [row for row in kept if not matches(row)]
    return {'primary_all_encounters': primary, 'sensitivity_first_encounter': (kept, log)}


def _order(patient, seed):
    return hashlib.sha256(f'{seed}:{patient}'.encode()).hexdigest()


def patient_split(patient_has_positive, test_share=TEST_SHARE, folds=CV_FOLDS, seed=SEED):
    """Assign each patient to the hold-out or one development fold.

    Stratify by any positive encounter. Within each stratum, reserve the test share
    in seeded hash order and assign remaining patients to folds round-robin.
    """
    assignment = {}
    for stratum in (True, False):
        members = sorted((p for p, positive in patient_has_positive.items() if positive == stratum),
                         key=lambda p: _order(p, seed))
        n_test = round(len(members) * test_share)
        for i, patient in enumerate(members):
            assignment[patient] = ('test', None) if i < n_test else ('train', (i - n_test) % folds)
    return assignment


def assert_no_patient_overlap(train_patients, test_patients):
    """Raise if any patient is on both sides of a split."""
    overlap = set(train_patients) & set(test_patients)
    if overlap:
        raise AssertionError(f'{len(overlap)} patients in both train and test, e.g. {sorted(overlap)[:3]}')


def build_dataset(cohort_rows, mappings, assignment):
    empty_codes = data.no_information_codes(mappings)
    rows = []
    for raw in cohort_rows:
        row = transform(raw, mappings, empty_codes)
        holdout, fold = assignment[row['patient_nbr']]
        row['holdout'], row['cv_fold'] = holdout, fold
        rows.append(row)
    rows.sort(key=lambda r: int(r['encounter_id']))
    return rows


def to_csv(rows):
    buffer = io.StringIO(newline='')
    writer = csv.DictWriter(buffer, fieldnames=COLUMNS, lineterminator='\n')
    writer.writeheader()
    for row in rows:
        writer.writerow({c: '' if row[c] is None else row[c] for c in COLUMNS})
    return buffer.getvalue()


def column_roles():
    return {
        'metadata_not_predictors': list(METADATA),
        'group': 'patient_nbr',
        'target': TARGET,
        'audit_not_predictors': list(AUDIT),
        'predictors': list(PREDICTORS),
        'types': {'numeric': list(NUMERIC), 'ordinal': list(ORDINAL), 'binary': list(BINARY),
                  'categorical': list(CATEGORICAL), 'high_cardinality_categorical': list(HIGH_CARDINALITY)},
        'predictor_sources': {k: list(v) for k, v in PREDICTOR_SOURCES.items()},
        'excluded_original_columns': EXCLUDED_COLUMNS,
        'feature_contract_odoo_fhir': {k: {'status': s, 'source': src} for k, (s, src) in FEATURE_CONTRACT.items()},
    }


def _counts(rows, target_of):
    positives = sum(target_of(r) for r in rows)
    return {'rows': len(rows), 'positives': positives, 'negatives': len(rows) - positives,
            'positive_rate': round(positives / len(rows), 5) if rows else None}


def cohort_report(name, raw_rows, cohort_rows, log, dataset):
    raw_target = lambda r: readmitted_30d(r['readmitted'])       # noqa: E731
    per_patient = Counter(r['patient_nbr'] for r in dataset)
    positives_per_patient = Counter(r['patient_nbr'] for r in dataset if r[TARGET])
    partitions = defaultdict(list)
    for row in dataset:
        partitions['test' if row['holdout'] == 'test' else f'cv_fold_{row["cv_fold"]}'].append(row)
    split = {key: {**_counts(rows, lambda r: r[TARGET]), 'patients': len({r['patient_nbr'] for r in rows})}
             for key, rows in sorted(partitions.items())}
    train_patients = {r['patient_nbr'] for r in dataset if r['holdout'] == 'train'}
    test_patients = {r['patient_nbr'] for r in dataset if r['holdout'] == 'test'}
    assert_no_patient_overlap(train_patients, test_patients)
    categories = {c: dict(Counter(r[c] for r in dataset).most_common()) for c in CATEGORICAL + HIGH_CARDINALITY}
    return {
        'cohort': name,
        'raw': _counts(raw_rows, raw_target),
        'exclusions': [{'name': n, 'reason': reason, **_counts(removed, raw_target)} for n, reason, removed in log],
        'final': {**_counts(dataset, lambda r: r[TARGET]), 'unique_patients': len(per_patient),
                  'patients_with_a_positive': len(positives_per_patient),
                  'max_rows_per_patient': max(per_patient.values()),
                  'max_positives_per_patient': max(positives_per_patient.values(), default=0),
                  'rows_of_patients_with_more_than_one_row': sum(c for c in per_patient.values() if c > 1)},
        'readmitted_raw_values': dict(Counter(r['readmitted_raw'] for r in dataset)),
        'predictors': len(PREDICTORS),
        'predictor_types': {k: len(v) for k, v in column_roles()['types'].items()},
        'empty_predictor_values': sum(1 for r in dataset for c in PREDICTORS if r[c] in (None, '')),
        'explicit_missing_category_share': {c: round(categories[c].get('missing', 0) / len(dataset), 4)
                                            for c in CATEGORICAL + HIGH_CARDINALITY if categories[c].get('missing')},
        'category_levels': {c: len(v) for c, v in categories.items()},
        'one_hot_columns_before_rare_grouping': sum(len(v) for v in categories.values()),
        'numeric_summary': {c: {'min': min(r[c] for r in dataset), 'median': statistics.median(r[c] for r in dataset),
                                'max': max(r[c] for r in dataset)} for c in NUMERIC + ORDINAL},
        'holdout_and_cv_folds': split,
        'train_test_patient_overlap': 0,
        'csv_sha256': hashlib.sha256(to_csv(dataset).encode()).hexdigest(),
    }


def report_lines(report):
    r = report
    f = r['final']
    lines = [f'cohort {r["cohort"]}: raw {r["raw"]["rows"]:,} rows ({r["raw"]["positives"]:,} positive)']
    lines += [f'  - {e["name"]}: {e["rows"]:,} rows removed ({e["positives"]:,} positive, rate {e["positive_rate"]})'
              for e in r['exclusions']]
    lines += [f'final {f["rows"]:,} rows, {f["unique_patients"]:,} patients, {f["positives"]:,} positive / '
              f'{f["negatives"]:,} negative (rate {f["positive_rate"]:.2%}), positives from {f["patients_with_a_positive"]:,} '
              f'patients (max {f["max_positives_per_patient"]} per patient), max rows per patient {f["max_rows_per_patient"]}',
              f'predictors {r["predictors"]} {r["predictor_types"]}, empty predictor values {r["empty_predictor_values"]}, '
              f'one-hot columns before rare grouping {r["one_hot_columns_before_rare_grouping"]}',
              f'explicit "missing" category share: {r["explicit_missing_category_share"]}',
              'split: ' + '; '.join(f'{k} {v["rows"]:,} rows / {v["patients"]:,} patients / {v["positives"]:,} pos ({v["positive_rate"]:.2%})'
                                    for k, v in r['holdout_and_cv_folds'].items()),
              f'csv sha256 {r["csv_sha256"][:16]}…']
    return lines


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('command', choices=['build'])
    parser.add_argument('--out-dir', type=Path, default=data.OUT_DIR)
    args = parser.parse_args()
    if not data.verify_manifest():
        sys.exit('Raw files differ from MANIFEST.json (or are missing): run scripts/download_uci_diabetes.py.')
    raw_rows, mappings = data.load_raw(), data.load_id_mappings()
    # Share one raw patient assignment across cohorts to keep hold-out membership consistent.
    has_positive = defaultdict(bool)
    for row in raw_rows:
        has_positive[row['patient_nbr']] |= row['readmitted'] == '<30'
    assignment = patient_split(has_positive)
    for name, (cohort_rows, log) in build_cohorts(raw_rows).items():
        dataset = build_dataset(cohort_rows, mappings, assignment)
        out = args.out_dir / name
        out.mkdir(parents=True, exist_ok=True)
        (out / 'uci_readmission.csv').write_text(to_csv(dataset), encoding='utf-8', newline='')
        (out / 'uci_readmission.columns.json').write_text(json.dumps(column_roles(), indent=2) + '\n', encoding='utf-8')
        report = cohort_report(name, raw_rows, cohort_rows, log, dataset)
        (out / 'cohort_report.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
        lines = report_lines(report)
        (out / 'cohort_report.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')
        print('\n'.join(lines), '\n')
    return 0


if __name__ == '__main__':
    sys.exit(main())
