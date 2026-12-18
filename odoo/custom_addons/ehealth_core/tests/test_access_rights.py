from datetime import datetime

from odoo.exceptions import AccessError
from odoo.tests import new_test_user

from odoo.addons.ehealth_core.services.fhir_importer import FhirImporter

from .common import PATIENT_A, PATIENT_C, PATIENT_C_BLOOD_PRESSURE, EhealthImportCase, load_bundle

CLINICAL_MODELS = ('ehealth.condition', 'ehealth.observation', 'ehealth.observation.component',
                   'ehealth.medication.request')


class TestAccessRights(EhealthImportCase):

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.internal_user = new_test_user(cls.env, login='ehealth_internal', groups='base.group_user')
        cls.manager = new_test_user(cls.env, login='ehealth_manager', groups='ehealth_core.group_ehealth_manager')
        cls.portal_user = new_test_user(cls.env, login='ehealth_portal', groups='base.group_portal')
        cls.patient = cls.env['ehealth.patient'].create({'fhir_id': 'acl-patient', 'family_name': 'Test'})
        cls.encounter = cls.env['ehealth.encounter'].create({
            'fhir_id': 'acl-encounter',
            'patient_id': cls.patient.id,
            'status': 'finished',
            'encounter_class': 'AMB',
            'period_start': datetime(2020, 1, 1, 8, 0),
        })

    def test_internal_user_can_read(self):
        self.assertEqual(self.patient.with_user(self.internal_user).name, 'Test')
        self.assertEqual(self.encounter.with_user(self.internal_user).patient_id, self.patient)

    def test_internal_user_cannot_modify(self):
        patients = self.env['ehealth.patient'].with_user(self.internal_user)
        encounters = self.env['ehealth.encounter'].with_user(self.internal_user)
        with self.assertRaises(AccessError):
            patients.create({'fhir_id': 'acl-new'})
        with self.assertRaises(AccessError):
            self.patient.with_user(self.internal_user).write({'family_name': 'Changed'})
        with self.assertRaises(AccessError):
            self.encounter.with_user(self.internal_user).unlink()
        with self.assertRaises(AccessError):
            encounters.create({'fhir_id': 'acl-new', 'patient_id': self.patient.id, 'status': 'finished',
                               'encounter_class': 'AMB', 'period_start': datetime(2020, 1, 2)})

    def test_internal_user_cannot_import(self):
        with self.assertRaises(AccessError):
            FhirImporter(self.env(user=self.internal_user)).import_bundle(load_bundle('a'))

    def test_manager_can_import_and_edit(self):
        FhirImporter(self.env(user=self.manager)).import_bundle(load_bundle('a'))
        patient = self.env['ehealth.patient'].with_user(self.manager).search([('fhir_id', '=', PATIENT_A)])
        self.assertEqual(len(patient.encounter_ids), 3)
        patient.family_name = 'Edited'
        self.encounter.with_user(self.manager).unlink()

    def test_portal_user_has_no_access(self):
        with self.assertRaises(AccessError):
            self.env['ehealth.patient'].with_user(self.portal_user).search([])
        with self.assertRaises(AccessError):
            self.encounter.with_user(self.portal_user).read(['fhir_id'])

    def test_admin_is_ehealth_manager(self):
        self.assertTrue(self.env.ref('base.user_admin').has_group('ehealth_core.group_ehealth_manager'))


class TestClinicalAccessRights(EhealthImportCase):
    """Same rules for Condition, Observation (and its components) and MedicationRequest."""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.internal_user = new_test_user(cls.env, login='ehealth_internal', groups='base.group_user')
        cls.manager = new_test_user(cls.env, login='ehealth_manager', groups='ehealth_core.group_ehealth_manager')
        cls.portal_user = new_test_user(cls.env, login='ehealth_portal', groups='base.group_portal')
        FhirImporter(cls.env).import_bundle(load_bundle('c'))
        cls.records = {model: cls.env[model].search([]) for model in CLINICAL_MODELS}

    def test_internal_user_can_read(self):
        patient = self.env['ehealth.patient'].with_user(self.internal_user).search([('fhir_id', '=', PATIENT_C)])
        self.assertEqual((len(patient.condition_ids), len(patient.observation_ids), len(patient.medication_request_ids)),
                         (3, 7, 3))
        self.assertIn('Diastolic Blood Pressure: 88 mm[Hg]; Systolic Blood Pressure: 118 mm[Hg]',
                      patient.observation_ids.mapped('value_summary'))
        for model, records in self.records.items():
            with self.subTest(model):
                records.with_user(self.internal_user).read(['display_name'])

    def test_internal_user_cannot_modify(self):
        for model, records in self.records.items():
            record = records[:1].with_user(self.internal_user)
            with self.subTest(model):
                with self.assertRaises(AccessError):
                    record.write({'code' if 'code' in record._fields else 'medication_code': 'changed'})
                with self.assertRaises(AccessError):
                    self.env[model].with_user(self.internal_user).create({})    # the ACL is checked first
                with self.assertRaises(AccessError):
                    record.unlink()

    def test_internal_user_cannot_import(self):
        importer = FhirImporter(self.env(user=self.internal_user))
        # Re-importing unchanged data only reads, so it is allowed and writes nothing.
        self.assertEqual(importer.import_bundle(load_bundle('c'))['Observation unchanged'], 7)
        bundle = load_bundle('c')
        panel = next(e['resource'] for e in bundle['entry'] if e['resource']['id'] == PATIENT_C_BLOOD_PRESSURE)
        panel['component'][1]['valueQuantity']['value'] = 121
        with self.assertRaises(AccessError):
            importer.import_bundle(bundle)

    def test_manager_can_delete_and_reimport(self):
        env = self.env(user=self.manager)
        for model in ('ehealth.medication.request', 'ehealth.observation', 'ehealth.condition'):
            env[model].search([]).unlink()
        self.assertFalse(env['ehealth.observation.component'].search([]), 'components are deleted with their observation')
        stats = FhirImporter(env).import_bundle(load_bundle('c'))
        self.assertEqual((stats['Condition created'], stats['Observation created'], stats['MedicationRequest created']),
                         (3, 7, 3))
        env['ehealth.condition'].search([], limit=1).code_display = 'Edited'

    def test_portal_user_has_no_access(self):
        for model, records in self.records.items():
            with self.subTest(model):
                with self.assertRaises(AccessError):
                    self.env[model].with_user(self.portal_user).search([])
                with self.assertRaises(AccessError):
                    records[:1].with_user(self.portal_user).read(['display_name'])
