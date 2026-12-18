from datetime import datetime

from psycopg2 import IntegrityError

from odoo.exceptions import ValidationError
from odoo.fields import Command
from odoo.tests import TransactionCase
from odoo.tools import mute_logger

LOINC = 'http://loinc.org'
SNOMED = 'http://snomed.info/sct'
RXNORM = 'http://www.nlm.nih.gov/research/umls/rxnorm'


class TestClinicalModels(TransactionCase):

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.Observation = cls.env['ehealth.observation']
        cls.Component = cls.env['ehealth.observation.component']
        cls.Condition = cls.env['ehealth.condition']
        cls.MedicationRequest = cls.env['ehealth.medication.request']
        cls.patient, cls.other_patient = cls.env['ehealth.patient'].create([
            {'fhir_id': 'test-patient-1', 'given_name': 'Gamma', 'family_name': 'FamilyC'},
            {'fhir_id': 'test-patient-2', 'family_name': 'Other'},
        ])
        encounter = {'status': 'finished', 'encounter_class': 'AMB',
                     'period_start': datetime(2026, 8, 16, 3, 37, 49), 'period_end': datetime(2026, 8, 16, 4, 25, 49)}
        cls.encounter, cls.other_encounter = cls.env['ehealth.encounter'].create([
            {'fhir_id': 'test-encounter-1', 'patient_id': cls.patient.id, **encounter},
            {'fhir_id': 'test-encounter-2', 'patient_id': cls.other_patient.id, **encounter},
        ])

    def _observation(self, **values):
        return self.Observation.create({
            'fhir_id': 'test-observation-1',
            'patient_id': self.patient.id,
            'encounter_id': self.encounter.id,
            'status': 'final',
            'category': 'vital-signs',
            'code_system': LOINC,
            'code': '29463-7',
            'code_display': 'Body Weight',
            'effective_datetime': datetime(2026, 8, 16, 3, 37, 49),
            'value_type': 'quantity',
            'value_quantity': 78.9,
            'value_unit': 'kg',
            **values,
        })

    def _condition(self, **values):
        return self.Condition.create({
            'fhir_id': 'test-condition-1',
            'patient_id': self.patient.id,
            'encounter_id': self.encounter.id,
            'clinical_status': 'resolved',
            'verification_status': 'confirmed',
            'code_system': SNOMED,
            'code': '307426000',
            'code_display': 'Acute infective cystitis (disorder)',
            'onset_datetime': datetime(2022, 11, 16, 3, 37, 49),
            'recorded_datetime': datetime(2022, 11, 16, 3, 37, 49),
            'abatement_datetime': datetime(2022, 11, 18, 13, 2, 2),
            **values,
        })

    def _medication_request(self, **values):
        return self.MedicationRequest.create({
            'fhir_id': 'test-medication-request-1',
            'patient_id': self.patient.id,
            'encounter_id': self.encounter.id,
            'status': 'completed',
            'intent': 'order',
            'category': 'community',
            'medication_code_system': RXNORM,
            'medication_code': '197511',
            'medication_display': 'ciprofloxacin 250 MG Oral Tablet',
            'authored_on': datetime(2022, 11, 16, 5, 7, 37),
            **values,
        })

    def _blood_pressure_components(self):
        def component(sequence, code, display, value):
            return Command.create({'sequence': sequence, 'code_system': LOINC, 'code': code, 'code_display': display,
                                   'value_type': 'quantity', 'value_quantity': value, 'value_unit': 'mm[Hg]'})
        return [component(1, '8480-6', 'Systolic Blood Pressure', 118),
                component(0, '8462-4', 'Diastolic Blood Pressure', 88)]

    def test_observation_creation_linked_to_patient_and_encounter(self):
        observation = self._observation()
        self.assertEqual(self.patient.observation_ids, observation)
        self.assertEqual(self.encounter.observation_ids, observation)
        self.assertEqual(observation.value_summary, '78.9 kg')
        self.assertEqual(observation.with_context(tz='UTC').display_name, 'Body Weight · 2026-08-16')
        self.assertIn(observation, self.Observation.search([('display_name', 'ilike', 'body weight')]))

    def test_blood_pressure_panel_components(self):
        panel = self._observation(code='85354-9', code_display='Blood pressure panel with all children optional',
                                  value_type=False, value_quantity=False, value_unit=False,
                                  component_ids=self._blood_pressure_components())
        panel.invalidate_recordset(['component_ids'])     # re-read in _order, i.e. by FHIR position
        self.assertEqual(panel.component_ids.mapped('code'), ['8462-4', '8480-6'])
        self.assertEqual(panel.value_summary,
                         'Diastolic Blood Pressure: 88 mm[Hg]; Systolic Blood Pressure: 118 mm[Hg]')
        components = panel.component_ids
        panel.unlink()
        self.assertFalse(components.exists())

    def test_value_type_tells_zero_from_missing(self):
        """Odoo stores an empty Float as 0.0; value_type says whether 0 was measured."""
        pain = self._observation(fhir_id='pain', code='72514-3', value_quantity=0, value_unit='{score}')
        smoking = self._observation(fhir_id='smoking', category='social-history', code='72166-2',
                                    value_type='codeable_concept', value_quantity=False, value_unit=False,
                                    value_code_system=SNOMED, value_code='266919005',
                                    value_display='Never smoked tobacco (finding)')
        self.assertEqual((pain.value_quantity, smoking.value_quantity), (0.0, 0.0))
        self.assertEqual(pain.value_summary, '0 {score}')
        self.assertEqual(smoking.value_summary, 'Never smoked tobacco (finding)')

    def test_condition_creation_and_timeline(self):
        condition = self._condition()
        active = self._condition(fhir_id='test-condition-2', clinical_status='active', abatement_datetime=False)
        self.assertEqual(self.patient.condition_ids, condition | active)
        self.assertEqual(self.encounter.condition_ids, condition | active)
        self.assertFalse(active.abatement_datetime)
        self.assertEqual(condition.with_context(tz='UTC').display_name,
                         'Acute infective cystitis (disorder) · 2022-11-16')

    def test_condition_cannot_abate_before_onset(self):
        with self.assertRaises(IntegrityError), mute_logger('odoo.sql_db'):
            self._condition(abatement_datetime=datetime(2022, 11, 15))

    def test_medication_request_with_reason_condition(self):
        condition = self._condition()
        request = self._medication_request(reason_condition_id=condition.id)
        self.assertEqual(self.patient.medication_request_ids, request)
        self.assertEqual(self.encounter.medication_request_ids, request)
        self.assertEqual(condition.medication_request_ids, request)
        self.assertEqual(request.with_context(tz='UTC').display_name, 'ciprofloxacin 250 MG Oral Tablet · 2022-11-16')

    def test_encounter_must_belong_to_the_patient(self):
        for create in (self._observation, self._condition, self._medication_request):
            with self.subTest(create.__name__), self.assertRaisesRegex(ValidationError, 'belongs to another patient'):
                create(encounter_id=self.other_encounter.id)

    def test_encounter_is_optional(self):
        """FHIR makes the encounter optional; Synthea always sets it."""
        observation = self._observation(encounter_id=False)
        self.assertEqual((observation.patient_id, observation.encounter_id), (self.patient, self.env['ehealth.encounter']))

    def test_reason_condition_must_belong_to_the_patient(self):
        condition = self._condition(patient_id=self.other_patient.id, encounter_id=self.other_encounter.id)
        with self.assertRaisesRegex(ValidationError, 'reason condition .* belongs to another patient'):
            self._medication_request(reason_condition_id=condition.id)

    def test_fhir_id_is_unique_per_clinical_model(self):
        for create in (self._observation, self._condition, self._medication_request):
            create(fhir_id='shared-id')     # FHIR ids are unique per resource type only
            with self.subTest(create.__name__), self.assertRaises(IntegrityError), mute_logger('odoo.sql_db'):
                create(fhir_id='shared-id')

    def test_clinical_records_block_deletion(self):
        """Deleting a patient, encounter or reason condition with dependent records is refused."""
        condition = self._condition()
        self._medication_request(reason_condition_id=condition.id)
        for record in (self.patient, self.encounter, condition):
            with self.subTest(record._name), self.assertRaises(IntegrityError), mute_logger('odoo.sql_db'):
                record.unlink()
