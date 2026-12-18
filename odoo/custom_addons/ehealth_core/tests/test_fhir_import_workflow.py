import base64
import hashlib
import json
import shutil
import tempfile
from pathlib import Path
from unittest.mock import patch

from odoo.exceptions import AccessError, UserError
from odoo.tests import new_test_user

from odoo.addons.ehealth_core.services import fhir_batch_import
from odoo.addons.ehealth_core.services.fhir_batch_import import FhirBatchImport

from .common import DATA_DIR, EHEALTH_MODELS, PATIENT_A, PATIENT_B, PATIENT_C, PATIENT_C_WEIGHT, EhealthImportCase, load_bundle

FIXTURE_FILES = ('synthea_bundle_patient_a.json', 'synthea_bundle_patient_b.json', 'synthea_bundle_patient_c.json')
# Records of fixture bundles A, B and C together (see common.py).
FIXTURE_TOTALS = {'Patient': 3, 'Encounter': 11, 'Condition': 3, 'Observation': 8, 'MedicationRequest': 3}


def encoded(bundle):
    return json.dumps(bundle).encode()


class TestFhirImportWorkflow(EhealthImportCase):
    """The controlled import workflow: wizard eHealth → Import FHIR and the FhirBatchImport service."""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.manager = new_test_user(cls.env, login='ehealth_import_manager', groups='ehealth_core.group_ehealth_manager')
        cls.internal_user = new_test_user(cls.env, login='ehealth_import_internal', groups='base.group_user')
        cls.portal_user = new_test_user(cls.env, login='ehealth_import_portal', groups='base.group_portal')
        cls.public_user = cls.env.ref('base.public_user')

        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.import_dir = Path(tmp.name)
        cls.sample = cls.import_dir / 'sample'
        cls.sample.mkdir()
        for name in FIXTURE_FILES:
            shutil.copyfile(DATA_DIR / name, cls.sample / name)
        cls.env['ir.config_parameter'].set_param('ehealth_core.fhir_import_dir', str(cls.import_dir))
        cls.Wizard = cls.env['ehealth.fhir.import.wizard'].with_user(cls.manager)

    def _batch(self, user=None):
        return FhirBatchImport(self.env(user=user or self.manager))

    def _counts(self):
        return {model: self.env[model].search_count([]) for model in EHEALTH_MODELS}

    def _patient(self, fhir_id):
        return self.env['ehealth.patient'].search([('fhir_id', '=', fhir_id)])

    def _folder(self, name, files):
        folder = self.import_dir / name
        folder.mkdir()
        for filename, data in files.items():
            (folder / filename).write_bytes(data)
        return folder

    def _import_folder(self, folder):
        wizard = self.Wizard.create({'source': 'folder', 'folder': folder})
        wizard.action_import()
        return wizard

    def test_manager_imports_one_bundle_file(self):
        wizard = self.Wizard.create({
            'source': 'file',
            'bundle_file': base64.b64encode((self.sample / FIXTURE_FILES[2]).read_bytes()),
            'bundle_filename': FIXTURE_FILES[2],
        })
        action = wizard.action_import()
        self.assertEqual((action['res_model'], action['res_id'], action['target']), (wizard._name, wizard.id, 'new'))
        self.assertEqual((wizard.state, wizard.failed_count, wizard.bundle_file), ('done', 0, False))
        self.assertRecordValues(wizard.line_ids, [{
            'filename': FIXTURE_FILES[2],
            'state': 'imported',
            'entries': 21,
            'patient': '1 / 0 / 0',
            'encounter': '5 / 0 / 0',
            'condition': '3 / 0 / 0',
            'observation': '7 / 0 / 0',
            'medication_request': '3 / 0 / 0',
            'skipped': 1,     # the MedicationAdministration; the Medication is resolved, not skipped
            'error': False,
        }])
        self.assertEqual(len(self._patient(PATIENT_C).observation_ids), 7)

    def test_sample_folder_imports_every_bundle_and_reads_only(self):
        before = {path.name: (path.read_bytes(), path.stat().st_mtime_ns) for path in self.sample.iterdir()}
        wizard = self._import_folder('sample')
        self.assertEqual(wizard.line_ids.mapped('filename'), list(FIXTURE_FILES))
        self.assertEqual(set(wizard.line_ids.mapped('state')), {'imported'})
        self.assertEqual(wizard.line_ids.mapped('patient'), ['1 / 0 / 0'] * 3)
        self.assertTrue(wizard.summary.startswith('Bundles: 3 (3 imported, 0 failed)'))
        self.assertEqual(self._counts(), {
            'ehealth.medication.request': 3, 'ehealth.observation': 8, 'ehealth.condition': 3,
            'ehealth.encounter': 11, 'ehealth.patient': 3})
        after = {path.name: (path.read_bytes(), path.stat().st_mtime_ns) for path in self.sample.iterdir()}
        self.assertEqual(after, before, 'the import must not modify its input files')
        self.assertEqual(wizard.line_ids.mapped('sha256'),
                         [hashlib.sha256(before[name][0]).hexdigest() for name in FIXTURE_FILES])

    def test_second_import_is_idempotent(self):
        files = sorted(self.sample.iterdir())
        first = self._batch().import_files(files)
        counts = self._counts()
        second = self._batch().import_files(files)
        self.assertEqual(self._counts(), counts)
        for rtype, total in FIXTURE_TOTALS.items():
            with self.subTest(rtype):
                self.assertEqual(first.as_dict()['totals']['outcomes'][rtype], {'created': total, 'updated': 0, 'unchanged': 0})
                self.assertEqual(second.as_dict()['totals']['outcomes'][rtype], {'created': 0, 'updated': 0, 'unchanged': total})
        self.assertEqual((second.failed, second.resources), (0, sum(FIXTURE_TOTALS.values())))

    def test_failing_bundle_is_rolled_back_and_reported(self):
        broken = load_bundle('c')
        weight = next(e['resource'] for e in broken['entry'] if e['resource']['id'] == PATIENT_C_WEIGHT)
        del weight['effectiveDateTime']
        self._folder('mixed', {
            '1_a.json': (self.sample / FIXTURE_FILES[0]).read_bytes(),
            '2_c_broken.json': encoded(broken),
            '3_b.json': (self.sample / FIXTURE_FILES[1]).read_bytes(),
        })
        wizard = self._import_folder('mixed')
        self.assertEqual(wizard.line_ids.mapped('state'), ['imported', 'failed', 'imported'])
        failed = wizard.line_ids[1]
        self.assertEqual(failed.error, f'Observation/{PATIENT_C_WEIGHT}: effectiveDateTime is missing')
        self.assertFalse(failed.patient, 'a failed bundle reports no outcomes')
        self.assertEqual(wizard.failed_count, 1)
        self.assertTrue(wizard.summary.startswith('Bundles: 3 (2 imported, 1 failed)'))
        # Patient C, its encounters and conditions were written before the failing Observation: all rolled back.
        self.assertFalse(self._patient(PATIENT_C))
        self.assertEqual(self.env['ehealth.condition'].search_count([]), 0)
        self.assertTrue(self._patient(PATIENT_A) and self._patient(PATIENT_B))

    def test_invalid_json(self):
        for data in (b'{"resourceType": "Bundle", "entry": [', b'', b'\x80not text'):
            with self.subTest(data=data):
                report = self._batch().import_data('broken.json', data)
                self.assertEqual(report.failed, 1)
                self.assertTrue(report.bundles[0].error.startswith('Invalid JSON: '), report.bundles[0].error)
        self.assertFalse(any(self._counts().values()))

    def test_invalid_fhir_bundle(self):
        patient = next(e['resource'] for e in load_bundle('a')['entry'] if e['resource']['resourceType'] == 'Patient')
        cases = {
            'expected a FHIR Bundle': patient,
            'Bundle.entry must be a list': {'resourceType': 'Bundle', 'type': 'transaction', 'entry': {'resource': patient}},
            r'Bundle.entry\[0\] has no resource with a resourceType': {
                'resourceType': 'Bundle', 'type': 'transaction', 'entry': [{'fullUrl': 'urn:uuid:x'}]},
        }
        for message, bundle in cases.items():
            with self.subTest(message):
                result = self._batch().import_data('invalid.json', encoded(bundle)).bundles[0]
                self.assertFalse(result.ok)
                self.assertRegex(result.error, message)
        self.assertFalse(any(self._counts().values()))

    def test_folder_must_be_inside_the_import_directory(self):
        outside = tempfile.TemporaryDirectory()
        self.addCleanup(outside.cleanup)
        shutil.copyfile(self.sample / FIXTURE_FILES[0], Path(outside.name) / FIXTURE_FILES[0])
        self._folder('empty', {})
        for folder, message in (('', 'Choose a subfolder'), ('.', 'Choose a subfolder'), ('..', 'Choose a subfolder'),
                                ('sample/../..', 'Choose a subfolder'), (outside.name, 'Choose a subfolder'),
                                ('missing', 'is not a folder'), ('empty', 'contains no .json files')):
            with self.subTest(folder=folder), self.assertRaisesRegex(UserError, message):
                self._import_folder(folder)
        self.assertFalse(any(self._counts().values()))

    def test_run_size_is_limited(self):
        with patch.object(fhir_batch_import, 'MAX_BUNDLES', 2), self.assertRaisesRegex(UserError, 'at most 2'):
            self._import_folder('sample')
        self.assertFalse(any(self._counts().values()), 'nothing is imported when the run is too large')

    def test_report_measurements(self):
        files = sorted(self.sample.iterdir())
        report = self._batch().import_files(files)
        totals = json.loads(json.dumps(report.as_dict()))['totals']    # JSON-serialisable for the script
        self.assertEqual(totals['size_bytes'], sum(path.stat().st_size for path in files))
        self.assertEqual(totals['entries'], sum(len(json.loads(path.read_bytes())['entry']) for path in files))
        self.assertEqual(totals['resources'], sum(FIXTURE_TOTALS.values()))
        self.assertEqual(totals['medications_resolved'], 1)
        self.assertEqual(totals['skipped'], {'MedicationAdministration': 1})
        self.assertGreater(report.seconds, 0)
        self.assertAlmostEqual(totals['bundles_per_second'], 3 / report.seconds, places=2)
        self.assertGreaterEqual(report.seconds, sum(result.seconds for result in report.bundles))
        text = '\n'.join(report.text_lines())
        for name in FIXTURE_FILES:
            self.assertIn(name, text)

    def test_internal_user_cannot_import(self):
        self._batch().import_files(sorted(self.sample.iterdir()))
        # A re-import would change nothing (FhirImporter alone would allow it, it only reads): still refused.
        with self.assertRaises(AccessError):
            FhirBatchImport(self.env(user=self.internal_user))
        with self.assertRaises(AccessError):
            self.env['ehealth.fhir.import.wizard'].with_user(self.internal_user).create({'source': 'folder', 'folder': 'sample'})
        manager_group = self.env.ref('ehealth_core.group_ehealth_manager')
        self.assertEqual(self.env.ref('ehealth_core.ehealth_menu_fhir_import').group_ids, manager_group)
        self.assertNotIn(manager_group, self.internal_user.all_group_ids)
        self.assertEqual(self.env['ehealth.patient'].with_user(self.internal_user).search_count([]), 3, 'reading stays allowed')

    def test_portal_and_public_users_cannot_import(self):
        for user in (self.portal_user, self.public_user):
            with self.subTest(user.login):
                with self.assertRaises(AccessError):
                    FhirBatchImport(self.env(user=user))
                with self.assertRaises(AccessError):
                    self.env['ehealth.fhir.import.wizard'].with_user(user).create({'source': 'file'})
                with self.assertRaises(AccessError):
                    self.env['ehealth.patient'].with_user(user).search([])
