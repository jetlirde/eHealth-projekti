"""Leakage-safe feature matrix for 30-day readmission prediction: one row per eligible index discharge.

Prediction point: the discharge of an eligible index acute inpatient episode. The cohort, the episodes
and both labels come from the reference implementation, scripts/analyze_synthea_fhir.py
(build_episodes, label_episodes, analysis_window), which is called unchanged: there is one definition
of the cohort and the target. This module only adds predictors, and every predictor uses information
timestamped at or before the index discharge (prior utilisation: before the admission). The labels are
copied into the row after the features have been computed from the clinical record alone.

Input (clinical_records.py): Synthea FHIR bundles (mapped with the Odoo addon's mapper) or the Odoo
database. Both give the same rows (compare subcommand). Output, git-ignored:
data/processed/ml/<name>/readmission_features.csv (+ .columns.json, .report.json, .report.txt).

Usage (from the repository root):
    .venv\\Scripts\\python.exe ml\\src\\readmission_features.py fhir <run>\\fhir --workers 4 --reference <analysis CSV>
    .venv\\Scripts\\python.exe ml\\src\\readmission_features.py odoo --metadata-from <run>\\fhir
    .venv\\Scripts\\python.exe ml\\src\\readmission_features.py compare <a.csv> <b.csv>

No model is trained here. See docs/ml_feature_engineering.md.
"""
import argparse
import bisect
import csv
import functools
import hashlib
import io
import json
import math
import statistics
import sys
import time
from collections import Counter, defaultdict
from datetime import timedelta
from multiprocessing import Pool
from pathlib import Path

import charlson
import clinical_records

PROJECT_ROOT = clinical_records.PROJECT_ROOT
sys.path.insert(0, str(PROJECT_ROOT / 'scripts'))
import analyze_synthea_fhir as reference  # noqa: E402 - the reference cohort and label implementation

DEFAULT_OUT_DIR = PROJECT_ROOT / 'data' / 'processed' / 'ml'
OUTPUT_NAME = 'readmission_features'

# The reference script's defaults (--window-days 30, --transfer-hours 24), which produced the documented labels.
WINDOW = timedelta(days=30)
TRANSFER_GAP = timedelta(hours=24)

UTILISATION_WINDOWS = (30, 90, 365)           # days before the index admission
CLINICAL_LOOKBACK = timedelta(days=365)       # days before the index discharge
# An EMER encounter that overlaps the admission or ends at most this long before it (same threshold
# as the reference transfer rule) counts as "admitted via the emergency department".
ED_TO_ADMISSION = timedelta(hours=24)
ICU_ENCOUNTER_TYPES = {
    '305351004': 'Admission to intensive care unit (procedure)',
    '397821002': 'Patient transfer to intensive care unit (procedure)',
}
# Latest value within CLINICAL_LOOKBACK before discharge: feature -> (LOINC code, UCUM unit). Vital
# signs (~90% coverage) and the routine basic metabolic panel (47.8%) and blood count (37.2%), chosen
# without looking at the outcome. Haemoglobin and sodium are the lab items of the HOSPITAL score.
LATEST_VALUES = {
    'latest_bmi': ('39156-5', 'kg/m2'),
    'latest_systolic_bp': ('8480-6', 'mm[Hg]'),
    'latest_diastolic_bp': ('8462-4', 'mm[Hg]'),
    'latest_heart_rate': ('8867-4', '/min'),
    'latest_respiratory_rate': ('9279-1', '/min'),
    'latest_hemoglobin': ('718-7', 'g/dL'),
    'latest_leukocytes': ('6690-2', '10*3/uL'),
    'latest_sodium': ('2947-0', 'mmol/L'),
    'latest_potassium': ('6298-4', 'mmol/L'),
    'latest_creatinine': ('38483-4', 'mg/dL'),
    'latest_urea_nitrogen': ('6299-2', 'mg/dL'),
    'latest_glucose': ('2339-0', 'mg/dL'),
}
CHARLSON_FEATURES = [f'cci_{category}' for category in charlson.CATEGORIES if category in charlson.SNOMED_CODES]

# ---- column roles. Only FEATURE_COLUMNS may ever be used as predictors.
METADATA_COLUMNS = ['patient_fhir_id', 'split_group', 'index_encounter_fhir_id', 'index_episode_encounter_fhir_ids',
                    'admission_datetime', 'discharge_datetime']
TARGET = 'readmitted_30d_unplanned'
TARGET_COLUMNS = [TARGET, 'readmitted_30d_all_cause']
OUTCOME_COLUMNS = ['outcome_days_to_next_unplanned_admission', 'outcome_next_admission_planned_category',
                   'outcome_died_within_30d']
CATEGORICAL_FEATURES = ['index_type_code', 'index_reason_code', 'index_planned_category']
FEATURE_COLUMNS = [
    'age_at_discharge_years', 'gender_female',
    'length_of_stay_days', 'index_encounter_count', 'index_icu_stay', 'admitted_via_emergency', *CATEGORICAL_FEATURES,
    *[f'prior_{kind}_{days}d' for kind in ('acute_admissions', 'emergency_visits', 'ambulatory_visits')
      for days in UTILISATION_WINDOWS],
    'days_since_prior_acute_discharge',
    'active_conditions_at_discharge', 'active_disorders_at_discharge', 'conditions_recorded_during_stay',
    *CHARLSON_FEATURES, 'charlson_index',
    'lab_observations_365d', 'observations_during_stay', *LATEST_VALUES,
    'medication_requests_365d', 'distinct_medications_365d', 'medication_requests_during_stay',
]
# Empty means "no value in the data". These are never imputed here (imputation belongs inside the
# training folds of the model phase). All other features are always filled: counts and flags are 0 when
# nothing was recorded, which is correct because the pilot exports each patient's complete history.
MISSING_ALLOWED = ['days_since_prior_acute_discharge', *LATEST_VALUES]
COLUMNS = METADATA_COLUMNS + TARGET_COLUMNS + OUTCOME_COLUMNS + FEATURE_COLUMNS


# --------------------------------------------------------------------------- cohort

def reference_encounters(record):
    """The record's encounters as the reference script's Encounter objects (only those with an end, as there)."""
    patient_id = record.patient.fhir_id
    return [reference.Encounter(e.fhir_id, patient_id, e.encounter_class, None, e.type_code, e.type_display,
                                e.reason_code, e.reason_display, e.start, e.end)
            for e in record.encounters if e.end is not None]


def labelled_episodes(record, data_end, history_cutoff):
    """All acute episodes of a patient with the reference row (eligibility, labels) of each."""
    acute = [e for e in reference_encounters(record) if e.is_acute_inpatient]
    episodes = reference.build_episodes(acute, TRANSFER_GAP)
    return episodes, reference.label_episodes(record.patient.fhir_id, episodes, record.patient.deceased,
                                              history_cutoff, data_end, WINDOW)


def index_rows(record, data_end, history_cutoff, audit=None):
    """One row per eligible index episode of a patient: metadata, labels, outcome audit, features."""
    episodes, labelled = labelled_episodes(record, data_end, history_cutoff)
    timeline = Timeline(record)
    rows = []
    for ref_row, episode in labelled:
        if not ref_row['index_eligible']:
            continue
        row = {
            'patient_fhir_id': record.patient.fhir_id,
            'split_group': record.patient.fhir_id,
            'index_encounter_fhir_id': episode.first.id,
            'index_episode_encounter_fhir_ids': ';'.join(e.id for e in episode.encounters),
            'admission_datetime': reference.iso(episode.start),
            'discharge_datetime': reference.iso(episode.end),
        }
        # Features first, from the clinical record only: they never see the reference row.
        features = episode_features(record, timeline, episode, episodes, audit)
        row.update({
            'readmitted_30d_unplanned': ref_row['readmitted_30d_unplanned'],
            'readmitted_30d_all_cause': ref_row['readmitted_30d_all_cause'],
            'outcome_days_to_next_unplanned_admission': ref_row['days_to_next_unplanned_admission'],
            'outcome_next_admission_planned_category': ref_row['next_admission_planned'],
            'outcome_died_within_30d': ref_row['died_within_30d'],
        })
        row.update(features)
        rows.append(row)
    return rows


# --------------------------------------------------------------------------- features

class Timeline:
    """A patient's time-stamped facts, sorted for interval queries."""

    def __init__(self, record):
        self.observations = record.observations
        self.observation_times = [o.effective for o in record.observations]
        self.measurements = record.measurements
        self.measurement_times = [m.effective for m in record.measurements]
        self.medications = record.medication_requests
        self.medication_times = [m.authored_on for m in record.medication_requests]

    @staticmethod
    def between(items, times, start, end):
        """Items whose time t satisfies start <= t <= end."""
        return items[bisect.bisect_left(times, start):bisect.bisect_right(times, end)]


def days_between(start, end):
    return round((end - start).total_seconds() / 86400, 2)


def known_at(condition):
    """When a condition became known: recordedDate (equal to the onset in Synthea), else the onset."""
    return condition.recorded or condition.onset


def episode_features(record, timeline, episode, episodes, audit=None):
    """The predictors of one index episode. Uses only facts dated at or before its discharge."""
    admission, discharge = episode.start, episode.end
    patient = record.patient
    features = {}

    # Demographics
    features['age_at_discharge_years'] = (
        round((discharge.date() - patient.birth_date).days / 365.25, 2) if patient.birth_date else None)
    features['gender_female'] = {'female': 1, 'male': 0}.get(patient.gender)

    # Index admission (everything known by its discharge)
    first = episode.first
    features['length_of_stay_days'] = days_between(admission, discharge)
    features['index_encounter_count'] = len(episode.encounters)
    features['index_icu_stay'] = int(any(e.type_code in ICU_ENCOUNTER_TYPES for e in episode.encounters))
    before = [e for e in record.encounters if e.start < admission]
    features['admitted_via_emergency'] = int(any(
        e.encounter_class == 'EMER' and e.end is not None and e.end >= admission - ED_TO_ADMISSION for e in before))
    features['index_type_code'] = first.type_code or 'none'
    features['index_reason_code'] = first.reason_code or 'none'
    features['index_planned_category'] = first.planned_category or 'none'

    # Prior utilisation: encounters that started before the index admission. The index episode, the
    # readmission and anything later start at or after the admission and are never counted.
    prior_episodes = [other for other in episodes if other.start < admission]
    for kind, items in (('acute_admissions', [ep.start for ep in prior_episodes]),
                        ('emergency_visits', [e.start for e in before if e.encounter_class == 'EMER']),
                        ('ambulatory_visits', [e.start for e in before if e.encounter_class == 'AMB'])):
        for days in UTILISATION_WINDOWS:
            since = admission - timedelta(days=days)
            features[f'prior_{kind}_{days}d'] = sum(1 for start in items if start >= since)
    features['days_since_prior_acute_discharge'] = (
        days_between(max(ep.end for ep in prior_episodes), admission) if prior_episodes else None)

    # Conditions known by the discharge. "Active" is reconstructed as of the discharge from the
    # abatement time; the exported clinicalStatus (end of simulation) is never read.
    known = [c for c in record.conditions if known_at(c) <= discharge]
    active = [c for c in known if c.abatement is None or c.abatement > discharge]
    features['active_conditions_at_discharge'] = len({(c.code_system, c.code) for c in active})
    features['active_disorders_at_discharge'] = len(
        {(c.code_system, c.code) for c in active if (c.display or '').endswith('(disorder)')})
    features['conditions_recorded_during_stay'] = len(
        {(c.code_system, c.code) for c in known if known_at(c) >= admission})
    # Charlson counts comorbidities ever diagnosed (e.g. a past myocardial infarction), so abatement is
    # irrelevant here, but the diagnosis must be known by the discharge.
    categories = charlson.categories((c.code_system, c.code) for c in known)
    for name in CHARLSON_FEATURES:
        features[name] = int(name.removeprefix('cci_') in categories)
    features['charlson_index'] = charlson.index(categories)

    # Observations dated at or before the discharge
    lookback = discharge - CLINICAL_LOOKBACK
    features['lab_observations_365d'] = sum(
        1 for o in timeline.between(timeline.observations, timeline.observation_times, lookback, discharge)
        if o.category == 'laboratory')
    features['observations_during_stay'] = len(
        timeline.between(timeline.observations, timeline.observation_times, admission, discharge))
    wanted = {code: unit for code, unit in LATEST_VALUES.values()}
    latest = {}
    for measurement in timeline.between(timeline.measurements, timeline.measurement_times, lookback, discharge):
        if measurement.code in wanted:
            if measurement.unit == wanted[measurement.code]:
                latest[measurement.code] = measurement.value      # sorted by time: the last one wins
            elif audit is not None:
                audit[f'ignored value with unexpected unit: {measurement.code} [{measurement.unit}]'] += 1
    for name, (code, _unit) in LATEST_VALUES.items():
        features[name] = latest.get(code)

    # Medication requests authored at or before the discharge. Their exported status (end of
    # simulation) is never read, and Synthea has no end dates.
    recent = timeline.between(timeline.medications, timeline.medication_times, lookback, discharge)
    features['medication_requests_365d'] = len(recent)
    features['distinct_medications_365d'] = len({m.code for m in recent})
    features['medication_requests_during_stay'] = len(
        timeline.between(timeline.medications, timeline.medication_times, admission, discharge))
    return features


# --------------------------------------------------------------------------- running

def _rows_of_bundle(path, data_end, history_cutoff):
    record = clinical_records.read_fhir_bundle(path)
    if record is None:
        return None, [], Counter()
    audit = Counter()
    return record.patient.fhir_id, index_rows(record, data_end, history_cutoff, audit), audit


def build_from_fhir(fhir_dir, data_end, history_cutoff, workers=1):
    """(rows, patient ids, audit) for all patient bundles of a folder. The files are only read."""
    files = clinical_records.patient_bundle_files(fhir_dir)
    work = functools.partial(_rows_of_bundle, data_end=data_end, history_cutoff=history_cutoff)
    if workers > 1:
        with Pool(workers) as pool:
            results = list(pool.imap(work, files, chunksize=2))
    else:
        results = [work(path) for path in files]
    return _collect(results)


def build_from_records(records, data_end, history_cutoff):
    results = []
    for record in records:
        audit = Counter()
        results.append((record.patient.fhir_id, index_rows(record, data_end, history_cutoff, audit), audit))
    return _collect(results)


def _collect(results):
    rows, patients, audit = [], [], Counter()
    for patient_id, patient_rows, patient_audit in results:
        if patient_id is not None:
            patients.append(patient_id)
            rows.extend(patient_rows)
            audit.update(patient_audit)
    rows.sort(key=lambda row: (row['patient_fhir_id'], row['admission_datetime'], row['index_encounter_fhir_id']))
    return rows, sorted(patients), audit


def to_csv(rows):
    """The rows as CSV text: fixed column order, empty cell for a missing value."""
    buffer = io.StringIO(newline='')
    writer = csv.DictWriter(buffer, fieldnames=COLUMNS, lineterminator='\n')
    writer.writeheader()
    for row in rows:
        writer.writerow({name: '' if row[name] is None else row[name] for name in COLUMNS})
    return buffer.getvalue()


def column_roles():
    return {
        'metadata': METADATA_COLUMNS,
        'target': TARGET,
        'targets': TARGET_COLUMNS,
        'outcome_audit_never_a_predictor': OUTCOME_COLUMNS,
        'features': FEATURE_COLUMNS,
        'categorical_features': CATEGORICAL_FEATURES,
        'features_with_missing_values': MISSING_ALLOWED,
        'split_group': 'split_group',
        'latest_value_codes': {name: {'loinc': code, 'unit': unit} for name, (code, unit) in LATEST_VALUES.items()},
    }


# --------------------------------------------------------------------------- statistics

def auc(scores, labels):
    """ROC-AUC by the Mann-Whitney statistic (ties count one half). None without both classes."""
    positives = [s for s, y in zip(scores, labels) if y]
    negatives = [s for s, y in zip(scores, labels) if not y]
    if not positives or not negatives:
        return None
    wins = sum((p > n) + 0.5 * (p == n) for p in positives for n in negatives)
    return wins / (len(positives) * len(negatives))


def hanley_mcneil_se(area, n_positive, n_negative):
    """Standard error of an AUC estimate (Hanley & McNeil, 1982)."""
    q1, q2 = area / (2 - area), 2 * area ** 2 / (1 + area)
    variance = (area * (1 - area) + (n_positive - 1) * (q1 - area ** 2)
                + (n_negative - 1) * (q2 - area ** 2)) / (n_positive * n_negative)
    return math.sqrt(variance)


def patient_folds(rows, folds=5):
    """Deterministic patient-grouped folds: patients ordered by a hash of their id, dealt round robin."""
    patients = sorted({row['split_group'] for row in rows}, key=lambda p: hashlib.sha256(p.encode()).hexdigest())
    fold_of = {patient: i % folds for i, patient in enumerate(patients)}
    return [fold_of[row['split_group']] for row in rows]


def dataset_report(rows, patients, audit):
    """Cohort, target and feature statistics for the suitability decision. Model-free."""
    n = len(rows)
    target = [row[TARGET] for row in rows]
    positives = sum(target)
    all_cause = [row['readmitted_30d_all_cause'] for row in rows]
    rows_per_patient = Counter(row['patient_fhir_id'] for row in rows)
    positive_patients = Counter(row['patient_fhir_id'] for row in rows if row[TARGET])
    all_cause_patients = Counter(row['patient_fhir_id'] for row in rows if row['readmitted_30d_all_cause'])

    by_planned = defaultdict(lambda: [0, 0])
    for row in rows:
        by_planned[row['index_planned_category']][0] += 1
        by_planned[row['index_planned_category']][1] += row[TARGET]
    mechanism = Counter((row['index_planned_category'], row['index_type_code'], row['index_reason_code'])
                        for row in rows if row[TARGET])
    all_cause_composition = Counter(row['outcome_next_admission_planned_category'] or 'unplanned'
                                    for row in rows if row['readmitted_30d_all_cause'])

    # Diagnostic only (not a model): how well the index admission's category, type and reason alone
    # rank the target, in sample. Reproduces docs/synthea_pilot_1000.md §6.4.
    groups = defaultdict(list)
    for row in rows:
        groups[(row['index_planned_category'], row['index_type_code'], row['index_reason_code'])].append(row[TARGET])
    group_rate = {key: sum(values) / len(values) for key, values in groups.items()}
    index_type_auc = auc([group_rate[(r['index_planned_category'], r['index_type_code'], r['index_reason_code'])]
                          for r in rows], target)

    folds = patient_folds(rows)
    fold_stats = [{'fold': f, 'rows': sum(1 for x in folds if x == f),
                   'positives': sum(row[TARGET] for row, x in zip(rows, folds) if x == f)} for f in range(5)]
    test_positives = statistics.fmean(s['positives'] for s in fold_stats) if rows else 0
    test_negatives = statistics.fmean(s['rows'] - s['positives'] for s in fold_stats) if rows else 0

    missing = {name: sum(1 for row in rows if row[name] is None) for name in FEATURE_COLUMNS}
    complete_rows = sum(1 for row in rows if all(row[name] is not None for name in FEATURE_COLUMNS))
    numeric_summary = {}
    for name in FEATURE_COLUMNS:
        if name in CATEGORICAL_FEATURES:
            continue
        values = sorted(row[name] for row in rows if row[name] is not None)
        if values:
            numeric_summary[name] = {'min': values[0], 'median': statistics.median(values), 'max': values[-1],
                                     'mean': round(statistics.fmean(values), 3)}
    return {
        'patients_read': len(patients),
        'rows': n,
        'unique_patients': len(rows_per_patient),
        'rows_per_patient': {'max': max(rows_per_patient.values(), default=0),
                             'median': statistics.median(rows_per_patient.values()) if rows else 0,
                             'patients_with_1_row': sum(1 for v in rows_per_patient.values() if v == 1)},
        'target': TARGET,
        'positives': positives,
        'negatives': n - positives,
        'positive_rate': round(positives / n, 5) if n else None,
        'positive_patients': len(positive_patients),
        'max_positives_per_patient': max(positive_patients.values(), default=0),
        'all_cause_positives': sum(all_cause),
        'all_cause_positive_patients': len(all_cause_patients),
        'all_cause_composition_by_next_admission': dict(all_cause_composition),
        'index_rows_by_planned_category': {k: {'rows': v[0], 'unplanned_positives': v[1]} for k, v in sorted(by_planned.items())},
        'unplanned_index_rows_only': {'rows': by_planned['none'][0], 'positives': by_planned['none'][1]},
        'positives_by_index_category_type_reason': [{'planned': k[0], 'type': k[1], 'reason': k[2], 'positives': v}
                                                    for k, v in mechanism.most_common()],
        'died_within_30d': sum(row['outcome_died_within_30d'] for row in rows),
        'pediatric_rows_under_18': sum(1 for row in rows if row['age_at_discharge_years'] is not None
                                       and row['age_at_discharge_years'] < 18),
        'feature_count': len(FEATURE_COLUMNS),
        'events_per_feature_column': round(positives / len(FEATURE_COLUMNS), 3),
        'missing_values': {name: count for name, count in missing.items() if count},
        'missing_share': {name: round(count / n, 4) for name, count in missing.items() if count} if n else {},
        'rows_without_any_missing_feature': complete_rows,
        'usable_rows': n,
        'numeric_feature_summary': numeric_summary,
        'diagnostic_index_category_type_reason_in_sample_auc': round(index_type_auc, 4) if index_type_auc else None,
        'patient_grouped_5_folds': fold_stats,
        'auc_standard_error_at_0_75': {
            'whole_dataset': round(hanley_mcneil_se(0.75, positives, n - positives), 4) if 0 < positives < n else None,
            'one_test_fold': round(hanley_mcneil_se(0.75, test_positives, test_negatives), 4) if test_positives >= 1 else None,
            'mean_test_fold_positives': round(test_positives, 2),
        },
        'audit': dict(audit),
    }


def report_lines(report, source):
    r = report
    lines = [f'Readmission feature matrix: {source}',
             f'patients read {r["patients_read"]}, rows (eligible index discharges) {r["rows"]}, '
             f'unique patients {r["unique_patients"]}, max rows per patient {r["rows_per_patient"]["max"]}',
             f'{r["target"]}: {r["positives"]} positive / {r["negatives"]} negative '
             f'(rate {r["positive_rate"]}), from {r["positive_patients"]} patients, '
             f'max {r["max_positives_per_patient"]} per patient',
             f'readmitted_30d_all_cause: {r["all_cause_positives"]} from {r["all_cause_positive_patients"]} patients; '
             f'next admission: {r["all_cause_composition_by_next_admission"]}',
             f'index rows by planned category: {r["index_rows_by_planned_category"]}',
             f'positives by index (category, type, reason): '
             + '; '.join(f'{p["planned"]}/{p["type"]}/{p["reason"]}: {p["positives"]}'
                         for p in r['positives_by_index_category_type_reason']),
             f'features {r["feature_count"]}, events per feature column {r["events_per_feature_column"]}, '
             f'rows without missing values {r["rows_without_any_missing_feature"]}',
             'missing share: ' + ', '.join(f'{k} {v:.1%}' for k, v in r['missing_share'].items()),
             f'index category/type/reason lookup, in-sample AUC (diagnostic): '
             f'{r["diagnostic_index_category_type_reason_in_sample_auc"]}',
             f'patient-grouped 5 folds: {r["patient_grouped_5_folds"]}',
             f'AUC standard error at AUC 0.75: {r["auc_standard_error_at_0_75"]}',
             f'pediatric rows (<18 y): {r["pediatric_rows_under_18"]}, died within 30 d: {r["died_within_30d"]}',
             f'audit: {r["audit"] or "none"}']
    return lines


# --------------------------------------------------------------------------- reference agreement

def check_reference(rows, patients, reference_csv):
    """Compare cohort and labels with the reference analysis CSV, for the patients that were read."""
    read = set(patients)
    expected = {}
    with open(reference_csv, newline='', encoding='utf-8') as fh:
        for ref in csv.DictReader(fh):
            if ref['index_eligible'] == '1' and ref['patient_id'] in read:
                expected[(ref['patient_id'], ref['encounter_id'])] = (
                    ref['admission_date'], ref['discharge_date'], int(ref['readmitted_30d_all_cause']),
                    int(ref['readmitted_30d_unplanned']), int(ref['died_within_30d']),
                    ref['days_to_next_unplanned_admission'])
    actual = {(row['patient_fhir_id'], row['index_encounter_fhir_id']): (
        row['admission_datetime'], row['discharge_datetime'], row['readmitted_30d_all_cause'],
        row[TARGET], row['outcome_died_within_30d'],
        '' if row['outcome_days_to_next_unplanned_admission'] == '' else str(row['outcome_days_to_next_unplanned_admission']))
        for row in rows}
    mismatched = [key for key in expected.keys() & actual.keys() if expected[key] != actual[key]]
    return {'reference_rows': len(expected), 'pipeline_rows': len(actual),
            'missing_in_pipeline': len(expected.keys() - actual.keys()),
            'extra_in_pipeline': len(actual.keys() - expected.keys()), 'mismatched': len(mismatched),
            'agree': expected == actual}


def compare_csv(path_a, path_b):
    """Compare two feature CSVs row by row on the patients they share."""
    def load(path):
        with open(path, newline='', encoding='utf-8') as fh:
            return {(r['patient_fhir_id'], r['index_encounter_fhir_id']): r for r in csv.DictReader(fh)}
    a, b = load(path_a), load(path_b)
    patients_a = {key[0] for key in a}
    patients_b = {key[0] for key in b}
    common = patients_a & patients_b
    keys_a = {k for k in a if k[0] in common}
    keys_b = {k for k in b if k[0] in common}
    differing = Counter(column for key in keys_a & keys_b for column in COLUMNS if a[key][column] != b[key][column])
    return {'common_patients': len(common), 'rows_compared': len(keys_a & keys_b),
            'rows_only_in_a': len(keys_a - keys_b), 'rows_only_in_b': len(keys_b - keys_a),
            'patients_only_in_a': len(patients_a - patients_b), 'patients_only_in_b': len(patients_b - patients_a),
            'differing_columns': dict(differing),
            'identical': not differing and keys_a == keys_b}


# --------------------------------------------------------------------------- CLI

def run_metadata(fhir_dir):
    """Synthea run metadata of a fhir/ folder, or of the source run of a sample made by make_fhir_sample.py."""
    meta = reference.read_run_metadata(fhir_dir)
    if meta:
        return meta
    manifest = fhir_dir.with_name(fhir_dir.name + '.manifest.json')
    if manifest.exists():
        return reference.read_run_metadata(Path(json.loads(manifest.read_text(encoding='utf-8'))['source_fhir_dir'])) or {}
    return {}


def write_outputs(rows, patients, audit, out_dir, source, parameters, reference_check=None):
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f'{OUTPUT_NAME}.csv'
    text = to_csv(rows)
    csv_path.write_text(text, encoding='utf-8', newline='')
    (out_dir / f'{OUTPUT_NAME}.columns.json').write_text(json.dumps(column_roles(), indent=2) + '\n', encoding='utf-8')
    report = {'source': source, 'parameters': parameters, 'csv_sha256': hashlib.sha256(text.encode()).hexdigest(),
              **dataset_report(rows, patients, audit)}
    if reference_check is not None:
        report['reference_agreement'] = reference_check
    (out_dir / f'{OUTPUT_NAME}.report.json').write_text(json.dumps(report, indent=2, default=str) + '\n', encoding='utf-8')
    lines = report_lines(report, source)
    if reference_check is not None:
        lines.append(f'reference agreement: {reference_check}')
    lines.append(f'csv: {csv_path} (sha256 {report["csv_sha256"][:16]}…)')
    (out_dir / f'{OUTPUT_NAME}.report.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('\n'.join(lines))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    sub = parser.add_subparsers(dest='command', required=True)
    for name in ('fhir', 'odoo'):
        p = sub.add_parser(name)
        if name == 'fhir':
            p.add_argument('fhir_dir', type=Path, help='folder of Synthea patient bundles (a run fhir/ folder or a sample)')
            p.add_argument('--workers', type=int, default=1, help='parallel processes (default 1)')
        else:
            p.add_argument('--config', type=Path, default=clinical_records.DEFAULT_ODOO_CONFIG)
            p.add_argument('-d', '--database', default=None, help='default: db_name of the Odoo configuration')
            p.add_argument('--metadata-from', type=Path, help='fhir/ folder (or sample) whose run metadata gives the window')
        p.add_argument('--data-end', help='end of the simulated data, YYYY-MM-DD (default: run metadata)')
        p.add_argument('--history-years', type=int, help='Synthea exporter.years_of_history (default: run metadata)')
        p.add_argument('--name', help='output folder name under data/processed/ml/')
        p.add_argument('--out-dir', type=Path, default=DEFAULT_OUT_DIR)
        p.add_argument('--reference', type=Path, help="reference analysis CSV (analyze_synthea_fhir.py) to check cohort and labels against")
    p = sub.add_parser('compare')
    p.add_argument('csv_a', type=Path)
    p.add_argument('csv_b', type=Path)
    args = parser.parse_args()

    if args.command == 'compare':
        result = compare_csv(args.csv_a, args.csv_b)
        print(json.dumps(result, indent=2))
        return 0 if result['identical'] else 1

    meta = {}
    if args.command == 'fhir':
        meta = run_metadata(args.fhir_dir.resolve())
    elif args.metadata_from:
        meta = run_metadata(args.metadata_from.resolve())
    if not meta.get('endTime') and not args.data_end:
        sys.exit('No run metadata found: pass --data-end and --history-years (or --metadata-from for odoo).')
    data_end, history_years, history_cutoff = reference.analysis_window(meta, args.data_end, args.history_years)
    parameters = {'data_end': data_end.isoformat(), 'history_years': history_years,
                  'history_cutoff': history_cutoff.isoformat(), 'window_days': WINDOW.days,
                  'transfer_hours': TRANSFER_GAP.total_seconds() / 3600}

    start = time.perf_counter()
    if args.command == 'fhir':
        fhir_dir = args.fhir_dir.resolve()
        source = f'FHIR {fhir_dir}'
        name = args.name or (fhir_dir.parent.name if fhir_dir.name == 'fhir' else fhir_dir.name)
        rows, patients, audit = build_from_fhir(fhir_dir, data_end, history_cutoff, args.workers)
    else:
        connection = clinical_records.odoo_connection(args.config, args.database)
        try:
            database = connection.info.dbname
            source = f'Odoo database {database}'
            name = args.name or f'odoo_{database}'
            rows, patients, audit = build_from_records(clinical_records.iter_odoo_records(connection), data_end, history_cutoff)
        finally:
            connection.close()
    parameters['seconds'] = round(time.perf_counter() - start, 1)
    check = check_reference(rows, patients, args.reference) if args.reference else None
    write_outputs(rows, patients, audit, args.out_dir / name, source, parameters, check)
    return 0 if check is None or check['agree'] else 1


if __name__ == '__main__':
    sys.exit(main())
