"""Tests of the readmission feature pipeline (stdlib unittest, no database).

Run from the repository root:  .venv\\Scripts\\python.exe -m unittest discover -s ml\\tests -v

Most tests use one synthetic patient whose timeline is chosen so that every rule has a case on each
side of its boundary. The expected values were worked out by hand from the timeline below; they are
not computed with the code under test.

  2019-04-28  acute stay "prior-400"            (> 365 d before the index admission)
  2019-11-14  acute stay "prior-200"            (within 365 d)
  2020-03-01  ED visit "ed-old"                 (within 365 d, not 90 d)
  2020-05-01  AMB "amb-31d" 07:00               (31 d + 1 h before: within 90 d, not 30 d)
  2020-05-02  acute stay "prior-30" 08:00-05-04 (exactly 30 d before: inside the 30-day window)
  2020-05-03  AMB "amb-29d"
  2020-06-01  02:00-06:00 ED visit "ed-pre", 2 h before the admission
  2020-06-01  08:00 INDEX admission "idx-a" -> 06-03 08:00 ICU transfer "idx-b" -> discharge 06-05 20:00
  2020-06-02  AMB during the stay
  2020-06-05  20:00 SNF stay starts (not acute, never an index)
  2020-06-10  AMB after discharge, 2020-06-15 ED after discharge
  2020-06-20  08:00 unplanned readmission "readm" -> 06-22 08:00  (14.5 d after the index discharge)
"""
import csv
import json
import io
import random
import sys
import unittest
from collections import Counter
from dataclasses import replace
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

ML_SRC = Path(__file__).resolve().parents[1] / 'src'
sys.path.insert(0, str(ML_SRC))

import charlson  # noqa: E402
import clinical_records as cr  # noqa: E402
import readmission_features as rf  # noqa: E402

reference = rf.reference
FIXTURE_DIR = rf.PROJECT_ROOT / 'odoo' / 'custom_addons' / 'ehealth_core' / 'tests' / 'data'
DATA_END = datetime(2021, 1, 1, tzinfo=timezone.utc)
NO_CUTOFF = datetime.min.replace(tzinfo=timezone.utc)
FIXTURE_DATA_END = datetime(2026, 11, 22, tzinfo=timezone.utc)   # end of the runs the fixtures come from
SNOMED, ICD10 = charlson.SNOMED_SYSTEM, 'http://hl7.org/fhir/sid/icd-10'

INDEX_ADMISSION = datetime(2020, 6, 1, 8, tzinfo=timezone.utc)
INDEX_DISCHARGE = datetime(2020, 6, 5, 20, tzinfo=timezone.utc)


def t(*parts):
    return datetime(*parts, tzinfo=timezone.utc)


def encounter(fhir_id, cls, start, end, type_code='32485007', reason=None):
    return cr.Encounter(fhir_id, cls, type_code, 'type', reason, None, start, end)


def condition(fhir_id, code, display, recorded, abatement=None, status='active', system=SNOMED):
    return cr.Condition(fhir_id, system, code, display, recorded, recorded, abatement, status)


def lab(fhir_id, code, effective, value, unit, category='laboratory'):
    return (cr.Observation(fhir_id, category, code, effective), cr.Measurement(fhir_id, code, 'x', effective, value, unit))


def medication(fhir_id, code, authored, status='completed', category='community'):
    return cr.MedicationRequest(fhir_id, code, 'drug', category, status, authored)


def synthetic_record(death=None):
    record = cr.PatientRecord(cr.Patient('patient-1', 'female', date(1950, 6, 5), death))
    record.encounters = [
        encounter('prior-400', 'IMP', t(2019, 4, 28, 8), t(2019, 4, 30, 8)),
        encounter('prior-200', 'IMP', t(2019, 11, 14, 8), t(2019, 11, 16, 8)),
        encounter('ed-old', 'EMER', t(2020, 3, 1, 10), t(2020, 3, 1, 12)),
        encounter('amb-31d', 'AMB', t(2020, 5, 1, 7), t(2020, 5, 1, 8)),
        encounter('prior-30', 'IMP', t(2020, 5, 2, 8), t(2020, 5, 4, 8)),
        encounter('amb-29d', 'AMB', t(2020, 5, 3, 9), t(2020, 5, 3, 10)),
        encounter('ed-pre', 'EMER', t(2020, 6, 1, 2), t(2020, 6, 1, 6)),
        encounter('idx-a', 'IMP', INDEX_ADMISSION, t(2020, 6, 3, 8)),
        encounter('idx-b', 'IMP', t(2020, 6, 3, 8), INDEX_DISCHARGE, type_code='305351004'),
        encounter('amb-stay', 'AMB', t(2020, 6, 2, 9), t(2020, 6, 2, 10)),
        encounter('snf', 'IMP', INDEX_DISCHARGE, t(2020, 6, 12, 8), reason=reference.SNF_REASON),
        encounter('amb-after', 'AMB', t(2020, 6, 10, 9), t(2020, 6, 10, 10)),
        encounter('ed-post', 'EMER', t(2020, 6, 15, 9), t(2020, 6, 15, 11)),
        encounter('readm', 'IMP', t(2020, 6, 20, 8), t(2020, 6, 22, 8)),
    ]
    record.conditions = [
        condition('c-active', '59621000', 'Essential hypertension (disorder)', t(2015, 1, 1)),
        condition('c-resolved', '10509002', 'Acute bronchitis (disorder)', t(2020, 1, 1), t(2020, 1, 10), 'resolved'),
        # Exported as resolved, but the abatement is after the discharge: active at the discharge.
        condition('c-future-abatement', '88805009', 'Chronic congestive heart failure (disorder)', t(2019, 1, 1),
                  t(2020, 8, 1), 'resolved'),
        condition('c-mi-history', '22298006', 'Myocardial infarction (disorder)', t(2010, 1, 1), t(2010, 2, 1), 'resolved'),
        condition('c-stay', '73595000', 'Stress (finding)', t(2020, 6, 2, 12)),
        condition('c-after', '185086009', 'Chronic obstructive bronchitis (disorder)', t(2020, 6, 6)),
    ]
    facts = [
        lab('hb-old', '718-7', t(2019, 1, 1), 10.0, 'g/dL'),            # before the 365-day lookback
        lab('hb-feb', '718-7', t(2020, 2, 1), 12.0, 'g/dL'),
        lab('hb-discharge', '718-7', INDEX_DISCHARGE, 11.0, 'g/dL'),    # exactly at the discharge: included
        lab('hb-after', '718-7', INDEX_DISCHARGE + timedelta(seconds=1), 9.0, 'g/dL'),
        lab('na-bad-unit', '2947-0', t(2020, 5, 1), 140.0, 'mg/dL'),    # unexpected unit: ignored
        lab('bp', '8480-6', t(2020, 4, 1), 130.0, 'mm[Hg]', category='vital-signs'),
    ]
    record.observations = [obs for obs, _ in facts]
    record.measurements = [measurement for _, measurement in facts]
    record.medication_requests = [
        medication('m-old', 'A', t(2019, 1, 1)),
        medication('m-1', 'A', t(2020, 3, 1)),
        medication('m-2', 'A', t(2020, 6, 2, 9), status='active', category='inpatient'),
        medication('m-3', 'B', INDEX_DISCHARGE, category='inpatient'),
        medication('m-after', 'C', t(2020, 6, 6)),
    ]
    return record.sort()


def rows_of(record, audit=None):
    return {row['index_encounter_fhir_id']: row for row in rf.index_rows(record, DATA_END, NO_CUTOFF, audit)}


def features(row):
    return {name: row[name] for name in rf.FEATURE_COLUMNS}


class TestCohortAndLabels(unittest.TestCase):

    def test_one_row_per_eligible_index_episode(self):
        rows = rows_of(synthetic_record())
        self.assertEqual(sorted(rows), ['idx-a', 'prior-200', 'prior-30', 'prior-400', 'readm'])
        self.assertEqual(rows['idx-a']['index_episode_encounter_fhir_ids'], 'idx-a;idx-b', 'the ICU transfer is merged')
        self.assertNotIn('snf', rows, 'SNF stays are not acute and never an index')

    def test_labels_follow_the_reference_rules(self):
        rows = rows_of(synthetic_record())
        labels = {key: (row['readmitted_30d_unplanned'], row['readmitted_30d_all_cause'],
                        row['outcome_days_to_next_unplanned_admission']) for key, row in rows.items()}
        self.assertEqual(labels, {
            'prior-400': (0, 0, 198.0),       # 2019-04-30 08:00 -> 2019-11-14 08:00
            'prior-200': (0, 0, 168.0),       # 2019-11-16 08:00 -> 2020-05-02 08:00 (leap year)
            'prior-30': (1, 1, 28.0),         # 2020-05-04 08:00 -> index admission 2020-06-01 08:00
            'idx-a': (1, 1, 14.5),            # 2020-06-05 20:00 -> readmission 2020-06-20 08:00
            'readm': (0, 0, ''),              # no later acute episode
        })

    def test_planned_readmission_is_not_an_unplanned_positive(self):
        record = synthetic_record()
        record.encounters = [replace(e, type_code='56876005') if e.fhir_id == 'readm' else e for e in record.encounters]
        row = rows_of(record)['idx-a']
        self.assertEqual((row['readmitted_30d_unplanned'], row['readmitted_30d_all_cause']), (0, 1))
        self.assertEqual(row['outcome_next_admission_planned_category'], 'rehabilitation')

    def test_insufficient_follow_up_and_death_during_stay_are_not_index_rows(self):
        # Data ends 2020-07-10: the index (discharge 06-05) still has 30 days of follow-up, the readmission
        # (discharge 06-22) does not.
        ids = {r['index_encounter_fhir_id'] for r in rf.index_rows(synthetic_record(), t(2020, 7, 10), NO_CUTOFF)}
        self.assertIn('idx-a', ids)
        self.assertNotIn('readm', ids)
        died = synthetic_record(death=t(2020, 6, 4))      # during the index stay
        self.assertNotIn('idx-a', rows_of(died))

    def test_target_agrees_with_the_reference_script_on_fixture_bundles(self):
        # The reference parses FHIR with its own code (load_fhir_dir), the pipeline with the Odoo mapper.
        data = reference.load_fhir_dir(FIXTURE_DIR)
        expected = {}
        for patient_id in data.patients:
            acute = [e for e in data.encounters if e.patient_id == patient_id and e.start and e.end and e.is_acute_inpatient]
            episodes = reference.build_episodes(acute, rf.TRANSFER_GAP)
            for row, _ in reference.label_episodes(patient_id, episodes, data.patients[patient_id]['death'],
                                                   NO_CUTOFF, FIXTURE_DATA_END, rf.WINDOW):
                if row['index_eligible']:
                    expected[(row['patient_id'], row['encounter_id'])] = (
                        row['admission_date'], row['discharge_date'], row['readmitted_30d_unplanned'],
                        row['readmitted_30d_all_cause'])
        rows, patients, _ = rf.build_from_fhir(FIXTURE_DIR, FIXTURE_DATA_END, NO_CUTOFF)
        actual = {(r['patient_fhir_id'], r['index_encounter_fhir_id']): (
            r['admission_datetime'], r['discharge_datetime'], r['readmitted_30d_unplanned'], r['readmitted_30d_all_cause'])
            for r in rows}
        self.assertEqual(len(patients), 3)
        self.assertTrue(expected)
        self.assertEqual(actual, expected)


class TestFeatures(unittest.TestCase):

    def setUp(self):
        self.audit = Counter()
        self.rows = rows_of(synthetic_record(), self.audit)
        self.index = self.rows['idx-a']

    def test_demographics_and_index_stay(self):
        self.assertEqual(self.index['age_at_discharge_years'], 70.0)    # 25,568 days / 365.25
        self.assertEqual(self.index['gender_female'], 1)
        self.assertEqual(self.index['length_of_stay_days'], 4.5)       # 06-01 08:00 -> 06-05 20:00
        self.assertEqual(self.index['index_encounter_count'], 2)
        self.assertEqual(self.index['index_icu_stay'], 1)
        self.assertEqual(self.index['admitted_via_emergency'], 1)
        self.assertEqual((self.index['index_type_code'], self.index['index_reason_code'],
                          self.index['index_planned_category']), ('32485007', 'none', 'none'))

    def test_prior_utilisation_windows(self):
        counts = {name: self.index[name] for name in rf.FEATURE_COLUMNS if name.startswith('prior_')}
        self.assertEqual(counts, {
            'prior_acute_admissions_30d': 1, 'prior_acute_admissions_90d': 1, 'prior_acute_admissions_365d': 2,
            'prior_emergency_visits_30d': 1, 'prior_emergency_visits_90d': 1, 'prior_emergency_visits_365d': 2,
            'prior_ambulatory_visits_30d': 1, 'prior_ambulatory_visits_90d': 2, 'prior_ambulatory_visits_365d': 2,
        })
        self.assertEqual(self.index['days_since_prior_acute_discharge'], 28.0)
        self.assertIsNone(self.rows['prior-400']['days_since_prior_acute_discharge'])

    def test_the_index_episode_counts_as_prior_for_the_next_row_only(self):
        readmission = self.rows['readm']
        self.assertEqual((readmission['prior_acute_admissions_30d'], readmission['prior_acute_admissions_90d'],
                          readmission['prior_acute_admissions_365d']), (1, 2, 3))
        self.assertEqual(readmission['days_since_prior_acute_discharge'], 14.5)

    def test_emergency_admission_boundary(self):
        for end, expected in ((INDEX_ADMISSION - timedelta(hours=24), 1),
                              (INDEX_ADMISSION - timedelta(hours=24, seconds=1), 0)):
            record = synthetic_record()
            record.encounters = [replace(e, start=end - timedelta(hours=2), end=end) if e.fhir_id == 'ed-pre' else e
                                 for e in record.encounters]
            with self.subTest(end=end):
                self.assertEqual(rows_of(record.sort())['idx-a']['admitted_via_emergency'], expected)

    def test_observation_cutoff(self):
        self.assertEqual(self.index['latest_hemoglobin'], 11.0, 'the value at the discharge, not the one 1 s later')
        self.assertEqual(self.index['latest_systolic_bp'], 130.0)
        self.assertIsNone(self.index['latest_sodium'], 'a value with an unexpected unit is ignored, not converted')
        self.assertGreater(self.audit['ignored value with unexpected unit: 2947-0 [mg/dL]'], 0)
        self.assertIsNone(self.index['latest_glucose'], 'never measured: missing, not imputed')
        self.assertEqual(self.index['lab_observations_365d'], 3)        # hb-feb, hb-discharge, na-bad-unit
        self.assertEqual(self.index['observations_during_stay'], 1)     # hb-discharge
        self.assertEqual(self.rows['prior-30']['latest_hemoglobin'], 12.0)

    def test_condition_temporal_reconstruction(self):
        # Active at the discharge: hypertension, the CHF that abates only later, the stress finding.
        self.assertEqual(self.index['active_conditions_at_discharge'], 3)
        self.assertEqual(self.index['active_disorders_at_discharge'], 2)
        self.assertEqual(self.index['conditions_recorded_during_stay'], 1)
        self.assertEqual((self.index['cci_myocardial_infarction'], self.index['cci_congestive_heart_failure'],
                          self.index['cci_chronic_pulmonary_disease']), (1, 1, 0),
                         'a past MI counts, COPD recorded after the discharge does not')
        self.assertEqual(self.index['charlson_index'], 2)
        # The COPD recorded on 2020-06-06 is unknown at the index discharge (06-05) but known at the
        # readmission's discharge (06-22).
        self.assertEqual(self.rows['readm']['cci_chronic_pulmonary_disease'], 1)

    def test_exported_status_values_are_not_used(self):
        record = synthetic_record()
        record.conditions = [replace(c, clinical_status='active' if c.clinical_status == 'resolved' else 'resolved')
                             for c in record.conditions]
        record.medication_requests = [replace(m, status='stopped') for m in record.medication_requests]
        self.assertEqual(features(rows_of(record)['idx-a']), features(self.index))

    def test_medication_request_cutoff(self):
        self.assertEqual(self.index['medication_requests_365d'], 3)    # m-1, m-2, m-3 (at the discharge)
        self.assertEqual(self.index['distinct_medications_365d'], 2)
        self.assertEqual(self.index['medication_requests_during_stay'], 2)

    def test_no_future_information_changes_the_features(self):
        """Delete everything after the index discharge and add a later death: the features stay the same."""
        record = synthetic_record(death=t(2020, 6, 25))
        record.encounters = [e for e in record.encounters if e.start <= INDEX_DISCHARGE]
        record.conditions = [c for c in record.conditions if c.recorded <= INDEX_DISCHARGE]
        record.observations = [o for o in record.observations if o.effective <= INDEX_DISCHARGE]
        record.measurements = [m for m in record.measurements if m.effective <= INDEX_DISCHARGE]
        record.medication_requests = [m for m in record.medication_requests if m.authored_on <= INDEX_DISCHARGE]
        truncated = rows_of(record)['idx-a']
        self.assertEqual(features(truncated), features(self.index))
        self.assertEqual((truncated[rf.TARGET], self.index[rf.TARGET]), (0, 1), 'only the label sees the future')
        self.assertEqual(truncated['outcome_died_within_30d'], 1)

    def test_identifiers_and_outcomes_are_not_features(self):
        roles = [rf.METADATA_COLUMNS, rf.TARGET_COLUMNS, rf.OUTCOME_COLUMNS, rf.FEATURE_COLUMNS]
        self.assertEqual(sum(map(len, roles)), len(set().union(*roles)), 'column roles are disjoint')
        self.assertEqual(rf.COLUMNS, [c for role in roles for c in role])
        for name in rf.FEATURE_COLUMNS:
            self.assertFalse(name.endswith('_id') or 'fhir' in name or 'readmit' in name or name.startswith('outcome')
                             or name in ('split_group', 'admission_datetime', 'discharge_datetime'), name)
        self.assertEqual(set(rf.MISSING_ALLOWED) - set(rf.FEATURE_COLUMNS), set())

    def test_split_group_is_the_patient(self):
        other = synthetic_record()
        other.patient = replace(other.patient, fhir_id='patient-2')
        rows, _, _ = rf.build_from_records([synthetic_record(), other], DATA_END, NO_CUTOFF)
        self.assertTrue(all(row['split_group'] == row['patient_fhir_id'] for row in rows))
        folds = rf.patient_folds(rows)
        for patient in ('patient-1', 'patient-2'):
            self.assertEqual(len({fold for row, fold in zip(rows, folds) if row['patient_fhir_id'] == patient}), 1)

    def test_output_is_deterministic(self):
        first = rf.to_csv(rf.build_from_records([synthetic_record()], DATA_END, NO_CUTOFF)[0])
        shuffled = synthetic_record()
        for items in (shuffled.encounters, shuffled.conditions, shuffled.medication_requests):
            random.Random(7).shuffle(items)
        second = rf.to_csv(rf.build_from_records([shuffled.sort()], DATA_END, NO_CUTOFF)[0])
        self.assertEqual(first, second)
        header = next(csv.reader(io.StringIO(first)))
        self.assertEqual(header, rf.COLUMNS)
        self.assertIn(',,', first, 'missing values are empty cells')

    def test_compare_finds_identical_and_differing_files(self):
        rows = rf.build_from_records([synthetic_record()], DATA_END, NO_CUTOFF)[0]
        changed = [dict(row) for row in rows]
        changed[0]['latest_bmi'] = 25.0
        with self.subTest('identical'), _temp_csv(rf.to_csv(rows)) as a, _temp_csv(rf.to_csv(rows)) as b:
            self.assertTrue(rf.compare_csv(a, b)['identical'])
        with _temp_csv(rf.to_csv(rows)) as a, _temp_csv(rf.to_csv(changed)) as b:
            self.assertEqual(rf.compare_csv(a, b)['differing_columns'], {'latest_bmi': 1})


class TestCharlson(unittest.TestCase):

    def test_categories_and_index(self):
        found = charlson.categories([(SNOMED, '44054006'), (SNOMED, '127013003'), (SNOMED, '88805009'),
                                     (ICD10, 'C02.1'), (ICD10, 'C77.0'), (ICD10, 'C44.91'), (SNOMED, '714628002')])
        # Complicated diabetes supersedes uncomplicated, metastatic supersedes malignancy, C44 and
        # prediabetes are not mapped.
        self.assertEqual(found, {'diabetes_complicated', 'congestive_heart_failure', 'metastatic_solid_tumor'})
        self.assertEqual(charlson.index(found), 2 + 1 + 6)
        self.assertEqual(charlson.category(ICD10, 'C61'), 'malignancy')
        self.assertIsNone(charlson.category(SNOMED, '431855005'), 'CKD stage 1 is not moderate/severe renal disease')


class TestFhirReader(unittest.TestCase):

    def test_fixture_bundle_c(self):
        record = cr.read_fhir_bundle(FIXTURE_DIR / 'synthea_bundle_patient_c.json')
        self.assertEqual((len(record.encounters), len(record.conditions), len(record.observations),
                          len(record.medication_requests)), (5, 3, 7, 3))
        self.assertEqual(len([m for m in record.measurements if m.code in ('8480-6', '8462-4')]), 2,
                         'blood pressure components become measurements')
        medroxy = next(m for m in record.medication_requests if m.fhir_id == json.loads((FIXTURE_DIR / 'synthea_bundle_patient_c.json').read_bytes())['entry'][5]['resource']['id'])
        self.assertEqual(medroxy.code, '1000126', 'medicationReference resolved through the bundle')
        self.assertTrue(all(e.start.tzinfo is not None for e in record.encounters))


class _temp_csv:
    """A temporary CSV file with the given text (deleted on exit)."""

    def __init__(self, text):
        import tempfile  # noqa: PLC0415
        self.handle = tempfile.NamedTemporaryFile('w', suffix='.csv', delete=False, encoding='utf-8', newline='')
        self.handle.write(text)
        self.handle.close()

    def __enter__(self):
        return self.handle.name

    def __exit__(self, *exc):
        Path(self.handle.name).unlink()


if __name__ == '__main__':
    unittest.main()
