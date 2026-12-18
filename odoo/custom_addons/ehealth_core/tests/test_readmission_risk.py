"""Readmission model integration: feature contract, cutoff/leakage, eligibility, ML client, storage, rights.

The ML service is never contacted: requests.post of the client module is mocked. The timeline of the
test patient (UTC, index stay 2020-06-01 08:00 -> 2020-06-05 20:00):

  2019-05-01  inpatient stay, more than 365 days before the admission   -> not counted
  2020-01-10  inpatient stay                                             -> number_inpatient 1
  2020-02-01, 2020-04-01  ambulatory visits                              -> number_outpatient 2
  2020-03-01  SNF stay (class IMP, reason 25675004)                       -> not an inpatient visit
  2020-05-31 22:00-2020-06-01 06:00  emergency visit                      -> number_emergency 1, admitted via ED
  2020-06-01..05  INDEX: labs (glucose 250/180, HbA1c 7.5 then 8.6, hemoglobin), metformin,
                  glyburide/metformin, acetaminophen, bronchitis diagnosed
  after the discharge: glucose 400 (+1 s), HbA1c 6.0, insulin, pneumonia, ambulatory visit,
                  emergency visit, readmission on 2020-06-20               -> never used
"""
from datetime import date, datetime, timedelta
from unittest.mock import MagicMock, patch

import requests

from odoo.exceptions import AccessError, UserError
from odoo.tests import TransactionCase, new_test_user

from odoo.addons.ehealth_core.services import ml_client
from odoo.addons.ehealth_core.services.readmission_risk import (
    CATEGORIES,
    CONTRACT,
    FEATURES,
    NUMERIC,
    ReadmissionFeatureBuilder,
    diagnosis_group,
    feature_hash,
    uci_drugs,
    validate_features,
)

SNOMED = 'http://snomed.info/sct'
LOINC = 'http://loinc.org'
RXNORM = 'http://www.nlm.nih.gov/research/umls/rxnorm'
ADMISSION = datetime(2020, 6, 1, 8, 0)
DISCHARGE = datetime(2020, 6, 5, 20, 0)
POST = 'odoo.addons.ehealth_core.services.ml_client.requests.post'

EXPECTED = {
    'time_in_hospital': 4,
    'num_lab_procedures': 5,
    'num_medications': 3,
    'number_outpatient': 2,
    'number_emergency': 1,
    'number_inpatient': 1,
    'number_diagnoses': 4,               # diabetes, CHF, hypertension, bronchitis (stress is a finding)
    'rare_diabetes_medications': 1,      # glyburide-metformin
    'age_decade': 70,                    # born 1950-03-10, 70 at discharge
    'gender_female': 1,
    'diabetes_medication': 1,
    'admission_type': 'emergency',
    'admission_source': 'emergency_room',
    'diag_1_group': 'circulatory',       # encounter reason: chronic congestive heart failure
    'diag_2_group': 'respiratory',       # bronchitis, diagnosed during the stay
    'diag_3_group': 'diabetes',          # most recently recorded other diagnosis: diabetes (2015)
    'max_glu_serum': '>200',             # max 250 during the stay (400 is after the discharge)
    'a1c_result': '>8',                  # latest during the stay: 8.6 (6.0 is after the discharge)
    'med_metformin': 'steady', 'med_repaglinide': 'no', 'med_glimepiride': 'no', 'med_glipizide': 'no',
    'med_glyburide': 'no', 'med_pioglitazone': 'no', 'med_rosiglitazone': 'no', 'med_insulin': 'no',
}


def answer(status=200, body=None, json_error=False):
    response = MagicMock(status_code=status)
    if json_error:
        response.json.side_effect = ValueError('not json')
    else:
        response.json.return_value = body if body is not None else {
            'model_version': CONTRACT['model_version'], 'model_artifact_sha256': CONTRACT['artifact_sha256'],
            'risk_score': 0.6342, 'score_type': 'uncalibrated', 'n_features': 26}
    return response


class ReadmissionCase(TransactionCase):

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.manager = new_test_user(cls.env, login='risk_manager', groups='ehealth_core.group_ehealth_manager')
        cls.internal = new_test_user(cls.env, login='risk_internal', groups='base.group_user')
        cls.portal = new_test_user(cls.env, login='risk_portal', groups='base.group_portal')
        cls.patient = cls.env['ehealth.patient'].create(
            {'fhir_id': 'risk-patient', 'family_name': 'Risk', 'gender': 'female', 'birth_date': date(1950, 3, 10)})
        cls.index = cls.encounter('index', 'IMP', ADMISSION, DISCHARGE,
                                  reason=('88805009', 'Chronic congestive heart failure (disorder)'))
        cls.encounter('imp-old', 'IMP', datetime(2019, 5, 1, 8), datetime(2019, 5, 3, 8))
        cls.encounter('imp-prior', 'IMP', datetime(2020, 1, 10, 8), datetime(2020, 1, 12, 8))
        cls.encounter('snf', 'IMP', datetime(2020, 3, 1, 8), datetime(2020, 3, 10, 8),
                      reason=('25675004', 'Patient transfer to skilled nursing facility (procedure)'))
        cls.encounter('amb-1', 'AMB', datetime(2020, 2, 1, 9), datetime(2020, 2, 1, 10))
        cls.encounter('amb-2', 'AMB', datetime(2020, 4, 1, 9), datetime(2020, 4, 1, 10))
        cls.encounter('ed', 'EMER', datetime(2020, 5, 31, 22), datetime(2020, 6, 1, 6))
        cls.encounter('amb-after', 'AMB', datetime(2020, 6, 10, 9), datetime(2020, 6, 10, 10))
        cls.encounter('ed-after', 'EMER', datetime(2020, 6, 12, 9), datetime(2020, 6, 12, 12))
        cls.encounter('readmission', 'IMP', datetime(2020, 6, 20, 8), datetime(2020, 6, 22, 8))

        cls.condition('diabetes', '44054006', 'Diabetes mellitus type 2 (disorder)', datetime(2015, 1, 1))
        cls.condition('chf', '88805009', 'Chronic congestive heart failure (disorder)', datetime(2018, 1, 1))
        cls.condition('hypertension', '59621000', 'Essential hypertension (disorder)', datetime(2010, 1, 1))
        cls.condition('bronchitis', '10509002', 'Acute bronchitis (disorder)', datetime(2020, 6, 2, 12))
        cls.condition('stress', '73595000', 'Stress (finding)', datetime(2019, 1, 1))
        cls.condition('pharyngitis', '195662009', 'Acute viral pharyngitis (disorder)', datetime(2019, 12, 1),
                      abatement=datetime(2020, 1, 1))
        cls.condition('pneumonia-after', '233604007', 'Pneumonia (disorder)', datetime(2020, 6, 6))

        cls.observation('glucose-1', '2339-0', datetime(2020, 6, 2, 9), 250, 'mg/dL')
        cls.observation('glucose-2', '2339-0', datetime(2020, 6, 3, 9), 180, 'mg/dL')
        cls.observation('a1c-1', '4548-4', datetime(2020, 6, 2, 9), 7.5, '%')
        cls.observation('a1c-2', '4548-4', datetime(2020, 6, 4, 9), 8.6, '%')
        cls.observation('hemoglobin', '718-7', datetime(2020, 6, 3, 9), 13.0, 'g/dL')
        cls.observation('bp', '8480-6', datetime(2020, 6, 2, 9), 130, 'mm[Hg]', category='vital-signs')
        cls.observation('lab-before', '718-7', datetime(2020, 5, 1, 9), 12.0, 'g/dL')
        cls.observation('glucose-after', '2339-0', DISCHARGE + timedelta(seconds=1), 400, 'mg/dL')
        cls.observation('a1c-after', '4548-4', datetime(2020, 6, 10, 9), 6.0, '%')

        cls.medication('metformin-1', '860975', '24 HR Metformin hydrochloride 500 MG Extended Release Oral Tablet',
                       datetime(2020, 6, 2, 10))
        cls.medication('metformin-2', '860975', '24 HR Metformin hydrochloride 500 MG Extended Release Oral Tablet',
                       datetime(2020, 6, 4, 10))
        cls.medication('combo', '861743', 'glyBURIDE 5 MG / metFORMIN hydrochloride 500 MG Oral Tablet',
                       datetime(2020, 6, 3, 10))
        cls.medication('acetaminophen', '313782', 'Acetaminophen 325 MG Oral Tablet', datetime(2020, 6, 2, 10))
        cls.medication('insulin-before', '106892', 'insulin isophane, human 70 UNT/ML Injectable Suspension',
                       datetime(2020, 5, 1, 10))
        cls.medication('insulin-after', '106892', 'insulin isophane, human 70 UNT/ML Injectable Suspension',
                       datetime(2020, 6, 6, 10))
        cls.builder = ReadmissionFeatureBuilder(cls.env)

    @classmethod
    def encounter(cls, key, cls_code, start, end, reason=(False, False), patient=None):
        return cls.env['ehealth.encounter'].create({
            'fhir_id': f'risk-{key}', 'patient_id': (patient or cls.patient).id, 'status': 'finished',
            'encounter_class': cls_code, 'period_start': start, 'period_end': end,
            'reason_code': reason[0], 'reason_display': reason[1]})

    @classmethod
    def condition(cls, key, code, display, recorded, abatement=False):
        return cls.env['ehealth.condition'].create({
            'fhir_id': f'risk-c-{key}', 'patient_id': cls.patient.id, 'code_system': SNOMED, 'code': code,
            'code_display': display, 'onset_datetime': recorded, 'recorded_datetime': recorded,
            'abatement_datetime': abatement})

    @classmethod
    def observation(cls, key, code, effective, value, unit, category='laboratory'):
        return cls.env['ehealth.observation'].create({
            'fhir_id': f'risk-o-{key}', 'patient_id': cls.patient.id, 'status': 'final', 'category': category,
            'code_system': LOINC, 'code': code, 'effective_datetime': effective, 'value_type': 'quantity',
            'value_quantity': value, 'value_unit': unit, 'issued_datetime': effective})

    @classmethod
    def medication(cls, key, code, display, authored):
        return cls.env['ehealth.medication.request'].create({
            'fhir_id': f'risk-m-{key}', 'patient_id': cls.patient.id, 'status': 'completed', 'intent': 'order',
            'medication_code_system': RXNORM, 'medication_code': code, 'medication_display': display,
            'authored_on': authored})


class TestReadmissionFeatures(ReadmissionCase):

    def test_features_follow_the_model_contract(self):
        features = self.builder.features(self.index)
        self.assertEqual(tuple(features), FEATURES, 'exactly the 26 contract names, in contract order')
        self.assertEqual(len(features), 26)
        self.assertEqual(validate_features(features), [])
        for name in NUMERIC:
            self.assertIsInstance(features[name], int, name)
        for name, allowed in CATEGORIES.items():
            self.assertIn(features[name], allowed, name)
        for identifier in ('patient_nbr', 'encounter_id', 'fhir_id', 'patient_id', 'name'):
            self.assertNotIn(identifier, features)

    def test_feature_values(self):
        self.assertEqual(self.builder.features(self.index), EXPECTED)

    def test_no_future_observation_leakage(self):
        self.observation('glucose-later', '2339-0', DISCHARGE + timedelta(minutes=5), 500, 'mg/dL')
        self.observation('a1c-later', '4548-4', DISCHARGE + timedelta(minutes=5), 5.0, '%')
        self.assertEqual(self.builder.features(self.index), EXPECTED)

    def test_observation_at_the_discharge_is_used(self):
        self.observation('glucose-at-discharge', '2339-0', DISCHARGE, 350, 'mg/dL')
        features = self.builder.features(self.index)
        self.assertEqual((features['max_glu_serum'], features['num_lab_procedures']), ('>300', 6))

    def test_no_future_condition_leakage(self):
        self.condition('cancer-later', '254637007', 'Non-small cell lung cancer (disorder)', DISCHARGE + timedelta(seconds=1))
        self.assertEqual(self.builder.features(self.index), EXPECTED)

    def test_future_abatement_does_not_hide_an_active_condition(self):
        self.env['ehealth.condition'].search([('fhir_id', '=', 'risk-c-hypertension')]).abatement_datetime = datetime(2021, 1, 1)
        self.assertEqual(self.builder.features(self.index)['number_diagnoses'], 4)

    def test_no_future_medication_request_leakage(self):
        self.medication('pioglitazone-later', '312440', 'pioglitazone 30 MG Oral Tablet', DISCHARGE + timedelta(seconds=1))
        self.assertEqual(self.builder.features(self.index), EXPECTED)

    def test_prior_encounter_windows(self):
        self.encounter('amb-365', 'AMB', ADMISSION - timedelta(days=365), ADMISSION - timedelta(days=365, hours=-1))
        self.encounter('amb-366', 'AMB', ADMISSION - timedelta(days=365, seconds=1), ADMISSION - timedelta(days=364))
        features = self.builder.features(self.index)
        self.assertEqual(features['number_outpatient'], 3, 'exactly 365 days before is inside, 1 s earlier is not')
        self.assertEqual((features['number_inpatient'], features['number_emergency']), (1, 1),
                         'the readmission, later visits and the SNF stay are never counted')

    def test_missing_values_use_the_training_representation(self):
        bare = self.encounter('bare', 'IMP', datetime(2010, 3, 1, 8), datetime(2010, 3, 3, 8))
        features = self.builder.features(bare)
        self.assertEqual(validate_features(features), [])
        self.assertEqual(features['max_glu_serum'], 'not_measured')
        self.assertEqual(features['a1c_result'], 'not_measured')
        self.assertEqual((features['admission_type'], features['admission_source']), ('missing', 'missing'))
        self.assertEqual(features['diag_1_group'], 'circulatory', 'no reason: the hypertension known at the time')
        self.assertTrue(all(features[f'med_{d}'] == 'no' for d in ('metformin', 'insulin', 'glipizide')))
        self.assertEqual((features['num_lab_procedures'], features['num_medications']), (0, 0))

    def test_diagnosis_groups_and_drugs(self):
        groups = {
            ('Chronic congestive heart failure (disorder)', 'circulatory'), ('Disorder of kidney due to diabetes mellitus (disorder)', 'diabetes'),
            ('Non-small cell lung cancer (disorder)', 'neoplasms'), ('Acute pulmonary embolism (disorder)', 'circulatory'),
            ('Fracture of forearm (disorder)', 'injury'), ('Appendicitis (disorder)', 'digestive'),
            ('Chronic kidney disease stage 3 (disorder)', 'genitourinary'), ('Osteoarthritis of knee (disorder)', 'musculoskeletal'),
            ('Pulmonary emphysema (disorder)', 'respiratory'), ('Prediabetes (finding)', 'other'),
            ('History of coronary artery bypass grafting (situation)', 'other'), ('Sepsis (disorder)', 'other'),
        }
        self.assertEqual({(display, diagnosis_group(SNOMED, 'x', display)) for display, _ in groups}, groups)
        self.assertEqual(diagnosis_group('http://hl7.org/fhir/sid/icd-10', 'K02.9', 'Dental caries'), 'digestive')
        self.assertEqual(uci_drugs('glyBURIDE 5 MG / metFORMIN hydrochloride 500 MG Oral Tablet'), {'glyburide-metformin'})
        self.assertEqual(uci_drugs('Humulin insulin isophane'), {'insulin'})
        self.assertEqual(uci_drugs('Acetaminophen 325 MG'), set())


class TestEligibility(ReadmissionCase):

    def test_eligible_index_encounter(self):
        self.assertEqual(self.index._check_readmission_prediction_eligibility(),
                         {'scorable': True, 'eligible': True, 'reasons': []})

    def test_not_scorable(self):
        cases = {
            'ambulatory': self.encounter('amb-x', 'AMB', datetime(2020, 7, 1, 8), datetime(2020, 7, 1, 9)),
            'snf': self.env['ehealth.encounter'].search([('fhir_id', '=', 'risk-snf')]),
            'open': self.encounter('open', 'IMP', datetime(2020, 8, 1, 8), False),
        }
        for name, encounter in cases.items():
            with self.subTest(name):
                check = encounter._check_readmission_prediction_eligibility()
                self.assertFalse(check['scorable'])
                self.assertTrue(check['reasons'])
        self.patient.deceased_datetime = datetime(2020, 6, 4)
        self.assertFalse(self.index._check_readmission_prediction_eligibility()['scorable'], 'died during the stay')

    def test_outside_the_uci_population(self):
        long_stay = self.encounter('long', 'IMP', datetime(2019, 9, 1, 8), datetime(2019, 9, 25, 8))
        check = long_stay._check_readmission_prediction_eligibility()
        self.assertTrue(check['scorable'])
        self.assertFalse(check['eligible'])
        self.assertEqual([r.split('(UCI criterion ')[1][0] for r in check['reasons']], ['3', '4', '5'])
        self.env['ehealth.condition'].search([('fhir_id', '=', 'risk-c-diabetes')]).unlink()
        reasons = self.index._check_readmission_prediction_eligibility()['reasons']
        self.assertEqual(len(reasons), 1)
        self.assertIn('UCI criterion 2', reasons[0])


class TestScoring(ReadmissionCase):

    def calculate(self, response=None, side_effect=None, encounter=None):
        encounter = (encounter or self.index).with_user(self.manager)
        with patch(POST, return_value=response, side_effect=side_effect) as post:
            encounter.action_calculate_readmission_risk()
        return post

    def test_score_is_stored_with_model_metadata(self):
        post = self.calculate(answer())
        payload = post.call_args.kwargs['json']
        self.assertEqual(set(payload), {'features'}, 'nothing but the features is sent')
        self.assertEqual(tuple(payload['features']), FEATURES)
        self.assertEqual(post.call_args.args[0], 'http://127.0.0.1:8091/predict')
        self.assertRecordValues(self.index, [{
            'readmission_risk_score': 0.6342,
            'readmission_score_basis': 'uci_population',
            'readmission_score_note': False,
            'readmission_model_version': CONTRACT['model_version'],
            'readmission_model_artifact': CONTRACT['artifact_sha256'],
            'readmission_feature_cutoff': DISCHARGE,
            'readmission_feature_hash': feature_hash(EXPECTED),
        }])
        self.assertTrue(self.index.readmission_scored_at)

    def test_outside_population_is_marked_demonstration_only(self):
        self.env['ehealth.condition'].search([('fhir_id', '=', 'risk-c-diabetes')]).unlink()
        self.calculate(answer())
        self.assertEqual(self.index.readmission_score_basis, 'demonstration_only')
        self.assertIn('UCI criterion 2', self.index.readmission_score_note)

    def test_service_failures_store_nothing(self):
        failures = {
            'unavailable': {'side_effect': requests.ConnectionError('refused')},
            'timeout': {'side_effect': requests.Timeout('slow')},
            'http error': {'response': answer(500)},
            'schema rejected': {'response': answer(422, {'errors': [{'loc': ['features', 'age_decade'], 'type': 'missing'}]})},
            'not json': {'response': answer(json_error=True)},
            'no score': {'response': answer(body={'model_version': CONTRACT['model_version']})},
            'score not a number': {'response': answer(body={**answer().json(), 'risk_score': 'high'})},
            'score out of range': {'response': answer(body={**answer().json(), 'risk_score': 1.5})},
            'other model': {'response': answer(body={**answer().json(), 'model_version': 'uci_readmission_v2'})},
        }
        for name, kwargs in failures.items():
            with self.subTest(name), self.assertRaises(ml_client.MlServiceError):
                self.calculate(**kwargs)
            self.assertFalse(self.index.readmission_scored_at)
            self.assertFalse(self.index.readmission_risk_score)

    def test_rejected_schema_names_the_fields(self):
        with self.assertRaisesRegex(ml_client.MlServiceError, 'features.age_decade'):
            self.calculate(answer(422, {'errors': [{'loc': ['features', 'age_decade'], 'type': 'missing'}]}))

    def test_only_local_service_urls_are_called(self):
        self.env['ir.config_parameter'].set_param(ml_client.URL_PARAMETER, 'https://ml.example.com')
        with self.assertRaisesRegex(ml_client.MlServiceError, 'not a local address'):
            post = self.calculate(answer())
        self.env['ir.config_parameter'].set_param(ml_client.URL_PARAMETER, 'http://localhost:9000/')
        self.env['ir.config_parameter'].set_param(ml_client.TIMEOUT_PARAMETER, '2')
        post = self.calculate(answer())
        self.assertEqual((post.call_args.args[0], post.call_args.kwargs['timeout']), ('http://localhost:9000/predict', 2.0))

    def test_unscorable_encounter_is_refused_before_any_call(self):
        open_stay = self.encounter('open-2', 'IMP', datetime(2020, 9, 1, 8), False)
        with self.assertRaisesRegex(UserError, 'no prediction point'):
            post = self.calculate(answer(), encounter=open_stay)
        with patch(POST) as post:
            with self.assertRaises(UserError):
                open_stay.with_user(self.manager).action_calculate_readmission_risk()
        post.assert_not_called()


class TestReadmissionRights(ReadmissionCase):

    def test_internal_user_reads_but_cannot_calculate(self):
        self.calculate_as_manager()
        encounter = self.index.with_user(self.internal)
        self.assertEqual(encounter.readmission_risk_score, 0.6342)
        with patch(POST) as post, self.assertRaises(AccessError):
            encounter.action_calculate_readmission_risk()
        post.assert_not_called()

    def test_portal_user_has_no_access(self):
        with self.assertRaises(AccessError):
            self.index.with_user(self.portal).read(['readmission_risk_score'])
        with patch(POST) as post, self.assertRaises(AccessError):
            self.index.with_user(self.portal).action_calculate_readmission_risk()
        post.assert_not_called()

    def calculate_as_manager(self):
        with patch(POST, return_value=answer()):
            self.index.with_user(self.manager).action_calculate_readmission_risk()
