"""Tests of the UCI Diabetes 130-US data access and preprocessing (stdlib unittest).

Run from the repository root:  .venv\\Scripts\\python.exe -m unittest discover -s ml\\tests -v

The fixture rows below are synthetic: they use the official column layout and value conventions, but
no row of the real dataset is copied into the repository. One test checks the real download when it
is present (data/uci_diabetes/raw/, git-ignored).
"""
import csv
import io
import random
import sys
import tempfile
import unittest
from pathlib import Path

ML_SRC = Path(__file__).resolve().parents[1] / 'src'
sys.path.insert(0, str(ML_SRC))

import uci_preprocessing as prep  # noqa: E402
import uci_readmission_data as data  # noqa: E402

MAPPING_TEXT = """admission_type_id,description
1,Emergency
2,Urgent
3,Elective
5,Not Available
6,NULL
8,Not Mapped
,
discharge_disposition_id,description
1,Discharged to home
3,Discharged/transferred to SNF
9,Admitted as an inpatient to this hospital
11,Expired
12,Still patient or expected to return for outpatient services
13,Hospice / home
14,Hospice / medical facility
18,NULL
19,"Expired at home. Medicaid only, hospice."
,
admission_source_id,description
1, Physician Referral
7, Emergency Room
17,NULL
"""


def raw_row(encounter, patient, readmitted='NO', **values):
    """A synthetic raw row with every column set to a plausible default."""
    row = {column: 'No' for column in data.MEDICATION_COLUMNS}
    row.update({
        'encounter_id': str(encounter), 'patient_nbr': str(patient), 'race': 'Caucasian', 'gender': 'Female',
        'age': '[70-80)', 'weight': '?', 'admission_type_id': '1', 'discharge_disposition_id': '1',
        'admission_source_id': '7', 'time_in_hospital': '3', 'payer_code': '?', 'medical_specialty': 'Cardiology',
        'num_lab_procedures': '40', 'num_procedures': '1', 'num_medications': '12', 'number_outpatient': '0',
        'number_emergency': '0', 'number_inpatient': '1', 'diag_1': '428', 'diag_2': '250.01', 'diag_3': '401',
        'number_diagnoses': '7', 'max_glu_serum': 'None', 'A1Cresult': 'None', 'change': 'No', 'diabetesMed': 'Yes',
        'readmitted': readmitted,
    })
    row.update(values)
    return row


def fixture_rows():
    return [
        raw_row(10, 'p1', '<30'),
        raw_row(20, 'p1', '>30', number_inpatient='2'),
        raw_row(30, 'p1', 'NO', number_inpatient='3'),
        raw_row(40, 'p2', 'NO', race='?', medical_specialty='?', diag_3='?', A1Cresult='>8', admission_type_id='6'),
        raw_row(50, 'p3', 'NO', discharge_disposition_id='11'),                 # expired
        raw_row(60, 'p4', '<30', discharge_disposition_id='13'),                # hospice
        raw_row(70, 'p5', '<30', discharge_disposition_id='9'),                 # not discharged
        raw_row(80, 'p6', 'NO', gender='Unknown/Invalid'),
        raw_row(90, 'p7', '<30', insulin='Up', metformin='Steady', tolazamide='Steady', change='Ch'),
        raw_row(5, 'p8', 'NO', discharge_disposition_id='19'),                  # expired (hospice, Medicaid)
        raw_row(95, 'p8', '<30'),                                               # later encounter of p8
    ]


def write_csv(rows, path):
    with open(path, 'w', newline='', encoding='utf-8') as fh:
        writer = csv.DictWriter(fh, fieldnames=data.COLUMNS, lineterminator='\r\n')
        writer.writeheader()
        writer.writerows(rows)


class FixtureFiles(unittest.TestCase):

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        write_csv(fixture_rows(), self.dir / 'diabetic_data.csv')
        (self.dir / 'IDS_mapping.csv').write_text(MAPPING_TEXT, encoding='utf-8')
        self.rows = data.load_raw(self.dir / 'diabetic_data.csv')
        self.mappings = data.load_id_mappings(self.dir / 'IDS_mapping.csv')


class TestRawLoading(FixtureFiles):

    def test_rows_are_loaded_unchanged_as_strings(self):
        self.assertEqual(len(self.rows), 11)
        self.assertEqual(self.rows[0]['readmitted'], '<30')
        self.assertEqual(self.rows[3]['race'], '?', 'the loader does not reinterpret missing values')
        self.assertEqual(self.rows[0]['A1Cresult'], 'None', '"None" is kept, not turned into a null')

    def test_unexpected_header_is_refused(self):
        bad = self.dir / 'bad.csv'
        bad.write_text('encounter_id,patient_nbr,readmitted\n1,2,NO\n', encoding='utf-8')
        with self.assertRaises(ValueError):
            data.load_raw(bad)

    def test_id_mappings_and_no_information_codes(self):
        self.assertEqual(set(self.mappings), set(data.ID_CODE_COLUMNS))
        self.assertEqual(self.mappings['admission_source_id']['7'], 'Emergency Room', 'leading spaces are stripped')
        empty = data.no_information_codes(self.mappings)
        self.assertEqual(empty['admission_type_id'], {'5', '6', '8'})
        self.assertEqual(empty['discharge_disposition_id'], {'18'})


class TestTargetAndMissingValues(FixtureFiles):

    def test_target_mapping(self):
        self.assertEqual([prep.readmitted_30d(v) for v in ('<30', '>30', 'NO')], [1, 0, 0])
        for invalid in ('No', '', '30', None):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                prep.readmitted_30d(invalid)

    def test_missing_value_interpretation(self):
        empty = data.no_information_codes(self.mappings)
        row = prep.transform(self.rows[3], self.mappings, empty)
        self.assertEqual((row['race'], row['medical_specialty'], row['diag_3_group']), ('missing', 'missing', 'missing'))
        self.assertEqual(row['admission_type'], 'missing', 'admission type 6 = NULL')
        self.assertEqual(row['a1c_result'], '>8')
        self.assertEqual(prep.transform(self.rows[0], self.mappings, empty)['a1c_result'], 'not_measured',
                         '"None" means not measured, a category of its own, not a missing value')

    def test_transformations(self):
        empty = data.no_information_codes(self.mappings)
        row = prep.transform(self.rows[8], self.mappings, empty)
        self.assertEqual((row['age_decade'], row['gender_female'], row['diabetes_medication_change'],
                          row['diabetes_medication']), (70, 1, 1, 1))
        self.assertEqual((row['med_insulin'], row['med_metformin'], row['rare_diabetes_medications']), ('up', 'steady', 1))
        self.assertEqual((row['admission_type'], row['admission_source'], row['discharge_disposition']),
                         ('emergency', 'emergency_room', 'discharged_to_home'))

    def test_diagnosis_groups_of_strack_2014(self):
        expected = {'428': 'circulatory', '459': 'circulatory', '785': 'circulatory', '460': 'respiratory',
                    '786': 'respiratory', '250': 'diabetes', '250.83': 'diabetes', '820': 'injury', '999': 'injury',
                    '715': 'musculoskeletal', '599': 'genitourinary', '788': 'genitourinary', '153': 'neoplasms',
                    '520': 'digestive', '787': 'digestive', '276': 'other', 'V57': 'other', 'E909': 'other',
                    '?': 'missing'}
        self.assertEqual({code: prep.diagnosis_group(code) for code in expected}, expected)


class TestCohort(FixtureFiles):

    def test_duplicate_encounters_are_refused(self):
        with self.assertRaises(ValueError):
            prep.build_cohorts(self.rows + [dict(self.rows[0])])

    def test_exclusions_and_repeated_patients(self):
        cohorts = prep.build_cohorts(self.rows)
        primary, log = cohorts['primary_all_encounters']
        self.assertEqual({name: len(removed) for name, _, removed in log},
                         {'expired': 2, 'hospice': 1, 'not_discharged': 1, 'invalid_gender': 1})
        self.assertEqual(sorted(int(r['encounter_id']) for r in primary), [10, 20, 30, 40, 90, 95])
        self.assertEqual(sum(r['patient_nbr'] == 'p1' for r in primary), 3, 'repeated patients are kept')

    def test_sensitivity_cohort_keeps_the_first_encounter_per_patient(self):
        rows, _ = prep.build_cohorts(self.rows)['sensitivity_first_encounter']
        by_patient = {r['patient_nbr']: r['encounter_id'] for r in rows}
        self.assertEqual(by_patient['p1'], '10')
        self.assertNotIn('p8', by_patient, "p8's first encounter (5) is an expired discharge and is removed")
        self.assertEqual(len(by_patient), len(rows))


class TestPredictorsAndSplits(FixtureFiles):

    def dataset(self, rows=None):
        primary, _ = prep.build_cohorts(rows or self.rows)['primary_all_encounters']
        positives = {}
        for row in self.rows:
            positives[row['patient_nbr']] = positives.get(row['patient_nbr'], False) or row['readmitted'] == '<30'
        return prep.build_dataset(primary, self.mappings, prep.patient_split(positives))

    def test_identifiers_target_and_audit_columns_are_not_predictors(self):
        predictors = set(prep.PREDICTORS)
        for column in (*prep.METADATA, prep.TARGET, *prep.AUDIT, 'readmitted', 'race', 'payer_code', 'weight'):
            self.assertNotIn(column, predictors)
        self.assertEqual(len(prep.COLUMNS), len(set(prep.COLUMNS)))

    def test_every_original_column_has_a_decision(self):
        used = {source for sources in prep.PREDICTOR_SOURCES.values() for source in sources}
        self.assertEqual(set(prep.PREDICTOR_SOURCES), set(prep.PREDICTORS))
        self.assertEqual(used | set(prep.EXCLUDED_COLUMNS), set(data.COLUMNS))
        self.assertEqual(set(prep.FEATURE_CONTRACT), set(prep.PREDICTORS))

    def test_no_target_in_the_predictor_matrix(self):
        for row in self.dataset():
            matrix_row = {c: row[c] for c in prep.PREDICTORS}
            self.assertNotIn(prep.TARGET, matrix_row)
            self.assertNotIn('readmitted_raw', matrix_row)
            self.assertTrue(all(value not in (None, '') for value in matrix_row.values()))

    def test_patient_split_keeps_patients_together(self):
        rows = self.dataset()
        sides = {}
        for row in rows:
            sides.setdefault(row['patient_nbr'], set()).add((row['holdout'], row['cv_fold']))
        self.assertTrue(all(len(s) == 1 for s in sides.values()), 'all rows of a patient share one partition')
        train = {r['patient_nbr'] for r in rows if r['holdout'] == 'train'}
        test = {r['patient_nbr'] for r in rows if r['holdout'] == 'test'}
        prep.assert_no_patient_overlap(train, test)
        with self.assertRaises(AssertionError):
            prep.assert_no_patient_overlap(train | {'p1'}, test | {'p1'})

    def test_patient_split_is_stratified_and_deterministic(self):
        patients = {f'patient-{i}': i % 10 == 0 for i in range(1000)}
        first = prep.patient_split(patients)
        self.assertEqual(first, prep.patient_split(dict(reversed(list(patients.items())))))
        test = [p for p, (side, _) in first.items() if side == 'test']
        self.assertEqual(len(test), 200)
        self.assertEqual(sum(patients[p] for p in test), 20, '20% of the 100 positive patients')
        folds = {fold for side, fold in first.values() if side == 'train'}
        self.assertEqual(folds, set(range(prep.CV_FOLDS)))
        self.assertNotEqual(first, prep.patient_split(patients, seed=7), 'the seed changes the assignment')

    def test_preprocessing_is_reproducible(self):
        first = prep.to_csv(self.dataset())
        shuffled = list(self.rows)
        random.Random(3).shuffle(shuffled)
        self.assertEqual(first, prep.to_csv(self.dataset(shuffled)))
        self.assertEqual(next(csv.reader(io.StringIO(first))), list(prep.COLUMNS))


@unittest.skipUnless(data.MANIFEST_FILE.exists(), 'UCI dataset not downloaded (scripts/download_uci_diabetes.py)')
class TestRealDownload(unittest.TestCase):

    def test_official_files_are_unchanged(self):
        self.assertTrue(data.verify_manifest())
        rows = data.load_raw()
        self.assertEqual(len(rows), 101766)
        self.assertEqual(len({r['patient_nbr'] for r in rows}), 71518)
        self.assertEqual(sum(r['readmitted'] == '<30' for r in rows), 11357)


if __name__ == '__main__':
    unittest.main()
