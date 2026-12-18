from datetime import date, datetime

from psycopg2 import IntegrityError

from odoo.exceptions import ValidationError
from odoo.tests import TransactionCase
from odoo.tools import mute_logger


class TestEhealthModels(TransactionCase):

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.Patient = cls.env['ehealth.patient']
        cls.Encounter = cls.env['ehealth.encounter']
        cls.patient = cls.Patient.create({
            'fhir_id': 'test-patient-1',
            'given_name': 'Test Alpha',
            'family_name': 'FamilyA',
            'gender': 'female',
            'birth_date': date(1987, 2, 7),
        })

    def _encounter(self, **values):
        return self.Encounter.create({
            'fhir_id': 'test-encounter-1',
            'patient_id': self.patient.id,
            'status': 'finished',
            'encounter_class': 'IMP',
            'type_code': '32485007',
            'type_display': 'Hospital admission (procedure)',
            'period_start': datetime(2014, 7, 26, 0, 57, 21),
            'period_end': datetime(2014, 7, 27, 0, 57, 21),
            **values,
        })

    def test_patient_creation(self):
        self.assertEqual(self.patient.name, 'Test Alpha FamilyA')
        self.assertEqual(self.patient.gender, 'female')
        self.assertFalse(self.patient.deceased_datetime)
        self.assertEqual(self.Patient.search([('fhir_id', '=', 'test-patient-1')]), self.patient)

    def test_patient_name_falls_back_to_fhir_id(self):
        self.assertEqual(self.Patient.create({'fhir_id': 'no-name'}).name, 'no-name')

    def test_patient_search_by_name_or_fhir_id(self):
        self.assertIn(self.patient, self.Patient.search([('display_name', 'ilike', 'FamilyA')]))
        self.assertIn(self.patient, self.Patient.search([('display_name', 'ilike', 'test-patient-1')]))

    def test_encounter_creation_linked_to_patient(self):
        encounter = self._encounter()
        self.assertEqual(encounter.patient_id, self.patient)
        self.assertEqual(self.patient.encounter_ids, encounter)
        self.assertEqual(encounter.duration_hours, 24.0)

    def test_encounter_display_name_uses_user_timezone(self):
        encounter = self._encounter(period_start=datetime(1995, 2, 10, 23, 59, 4), period_end=False)
        self.assertEqual(encounter.with_context(tz='UTC').display_name,
                         'IMP · Hospital admission (procedure) · 1995-02-10')
        self.assertEqual(encounter.with_context(tz='Europe/Berlin').display_name,
                         'IMP · Hospital admission (procedure) · 1995-02-11')

    def test_open_encounter_has_no_end(self):
        encounter = self._encounter(period_end=False)
        self.assertFalse(encounter.period_end)

    def test_fhir_id_is_unique_per_model(self):
        with self.assertRaises(IntegrityError), mute_logger('odoo.sql_db'):
            self.Patient.create({'fhir_id': 'test-patient-1'})
        self._encounter()
        with self.assertRaises(IntegrityError), mute_logger('odoo.sql_db'):
            self._encounter()

    def test_same_fhir_id_in_different_resource_types(self):
        """FHIR ids are unique per resource type only."""
        self._encounter(fhir_id='test-patient-1')

    def test_fhir_id_must_be_a_fhir_id(self):
        with self.assertRaises(ValidationError):
            self.Patient.create({'fhir_id': 'not a FHIR id'})

    def test_encounter_cannot_end_before_start(self):
        with self.assertRaises(IntegrityError), mute_logger('odoo.sql_db'):
            self._encounter(period_end=datetime(2014, 7, 25))

    def test_patient_with_encounters_cannot_be_deleted(self):
        self._encounter()
        with self.assertRaises(IntegrityError), mute_logger('odoo.sql_db'):
            self.patient.unlink()
