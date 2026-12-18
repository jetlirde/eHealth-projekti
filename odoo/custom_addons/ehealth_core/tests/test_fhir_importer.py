from datetime import date, datetime

from odoo.addons.ehealth_core.services.fhir_importer import FhirImporter
from odoo.addons.ehealth_core.services.fhir_mapping import FhirMappingError

from .common import (
    PATIENT_A,
    PATIENT_A_EMER,
    PATIENT_A_IMP,
    PATIENT_A_OBSERVATION,
    PATIENT_B,
    PATIENT_B_HH,
    EhealthImportCase,
    fixture_resource,
    load_bundle,
)


class TestFhirImporter(EhealthImportCase):

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.importer = FhirImporter(cls.env)
        cls.Patient = cls.env['ehealth.patient']
        cls.Encounter = cls.env['ehealth.encounter']

    def _patient(self, fhir_id):
        return self.Patient.search([('fhir_id', '=', fhir_id)])

    def _encounter(self, fhir_id):
        return self.Encounter.search([('fhir_id', '=', fhir_id)])

    def test_import_patient(self):
        patient, outcome = self.importer.import_patient(fixture_resource(PATIENT_B))
        self.assertEqual(outcome, 'created')
        self.assertRecordValues(patient, [{
            'fhir_id': PATIENT_B,
            'given_name': 'Test Beta',
            'family_name': 'FamilyB',
            'gender': 'female',
            'birth_date': date(1925, 11, 7),
            'deceased_datetime': datetime(1994, 3, 12, 1, 40, 18),
        }])

    def test_import_patient_twice_is_idempotent(self):
        first, _outcome = self.importer.import_patient(fixture_resource(PATIENT_A))
        second, outcome = self.importer.import_patient(fixture_resource(PATIENT_A))
        self.assertEqual(outcome, 'unchanged')
        self.assertEqual(second, first)
        self.assertEqual(len(self._patient(PATIENT_A)), 1)

    def test_reimport_updates_changed_fields_only(self):
        patient, _outcome = self.importer.import_patient(fixture_resource(PATIENT_A))
        resource = fixture_resource(PATIENT_A)
        resource['name'][0]['family'] = 'Keeling99'
        updated, outcome = self.importer.import_patient(resource)
        self.assertEqual((updated, outcome), (patient, 'updated'))
        self.assertEqual(patient.family_name, 'Keeling99')
        self.assertEqual(len(self._patient(PATIENT_A)), 1)

    def test_import_bundle(self):
        stats = self.importer.import_bundle(load_bundle('a'))
        self.assertEqual(stats, {'Patient created': 1, 'Encounter created': 3, 'Observation created': 1})
        imp = self._encounter(PATIENT_A_IMP)
        self.assertRecordValues(imp, [{
            'patient_id': self._patient(PATIENT_A).id,
            'status': 'finished',
            'encounter_class': 'IMP',
            'type_code': '32485007',
            'type_display': 'Hospital admission (procedure)',
            'reason_code': False,
            'period_start': datetime(2014, 7, 26, 0, 57, 21),
            'period_end': datetime(2014, 7, 27, 0, 57, 21),
            'duration_hours': 24.0,
        }])
        self.assertEqual(self._encounter(PATIENT_A_EMER).reason_code, '307426000')
        # Until Observation was supported this entry was counted as skipped.
        observation = self.env['ehealth.observation'].search([('fhir_id', '=', PATIENT_A_OBSERVATION)])
        self.assertEqual((observation.patient_id, observation.encounter_id),
                         (self._patient(PATIENT_A), self._encounter(PATIENT_A_EMER)))

    def test_import_bundle_twice_is_idempotent(self):
        self.importer.import_bundle(load_bundle('a'))
        stats = self.importer.import_bundle(load_bundle('a'))
        self.assertEqual(stats, {'Patient unchanged': 1, 'Encounter unchanged': 3, 'Observation unchanged': 1})
        self.assertEqual(len(self._patient(PATIENT_A)), 1)
        self.assertEqual(len(self._patient(PATIENT_A).encounter_ids), 3)

    def test_subject_resolves_to_the_right_patient(self):
        self.importer.import_bundle(load_bundle('a'))
        self.importer.import_bundle(load_bundle('b'))
        patient_a, patient_b = self._patient(PATIENT_A), self._patient(PATIENT_B)
        self.assertEqual(len(patient_a.encounter_ids), 3)
        self.assertEqual(len(patient_b.encounter_ids), 3)
        self.assertEqual(self._encounter(PATIENT_A_IMP).patient_id, patient_a)
        hospice = self._encounter(PATIENT_B_HH)
        self.assertEqual(hospice.patient_id, patient_b)
        self.assertEqual((hospice.encounter_class, hospice.duration_hours), ('HH', 240.25))

    def test_encounter_with_relative_reference(self):
        self.importer.import_patient(fixture_resource(PATIENT_A))
        resource = fixture_resource(PATIENT_A_IMP)
        resource['subject']['reference'] = f'Patient/{PATIENT_A}'
        encounter, outcome = self.importer.import_encounter(resource)
        self.assertEqual((outcome, encounter.patient_id), ('created', self._patient(PATIENT_A)))

    def test_encounter_of_unknown_patient_fails(self):
        resource = fixture_resource(PATIENT_A_IMP)
        resource['subject']['reference'] = 'Patient/not-imported'
        with self.assertRaisesRegex(FhirMappingError, 'subject Patient/not-imported has not been imported'):
            self.importer.import_encounter(resource)
        self.assertFalse(self._encounter(PATIENT_A_IMP))

    def test_urn_uuid_outside_its_bundle_fails(self):
        self.importer.import_patient(fixture_resource(PATIENT_A))
        with self.assertRaisesRegex(FhirMappingError, f'^Encounter/{PATIENT_A_IMP}: subject: .*cannot be resolved'):
            self.importer.import_encounter(fixture_resource(PATIENT_A_IMP))

    def test_invalid_encounter_in_bundle_fails(self):
        bundle = load_bundle('a')
        encounter = next(e['resource'] for e in bundle['entry'] if e['resource']['id'] == PATIENT_A_IMP)
        del encounter['period']['start']
        with self.assertRaisesRegex(FhirMappingError, rf'^Encounter/{PATIENT_A_IMP}: period.start \(admission\) is missing'):
            self.importer.import_bundle(bundle)
