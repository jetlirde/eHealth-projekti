"""Exercise each independently specified vector through the production importer."""
import json

from ..services.fhir_importer import FhirImporter, MODELS
from .common import EhealthImportCase
from .phase2_cases import BASE, HALF, OFFSET, bundle, cases, normal


class TestPhase2(EhealthImportCase):
    def test_reimport_replaces_issue_and_precision(self):
        rows = normal()
        importer = FhirImporter(self.env)
        rows['glucose'].update(issued=HALF, meta={'lastUpdated': HALF})
        importer.import_bundle(bundle(rows))
        index = self.env['ehealth.encounter'].search([('fhir_id', '=', 'index')])
        glucose = self.env['ehealth.observation'].search([('fhir_id', '=', 'glucose')])
        self.assertEqual(glucose.time_fractions, {'source_updated': 500000000, 'issued_datetime': 500000000})
        self.assertEqual(index._readmission_features()['max_glu_serum'], 'not_measured')
        rows['glucose']['issued'] = OFFSET
        del rows['glucose']['meta']
        self.assertEqual(importer.import_bundle(bundle(rows))['Observation updated'], 1)
        self.env.invalidate_all()
        self.assertFalse(glucose.time_fractions)
        self.assertFalse(glucose.source_updated)
        self.assertEqual(index._readmission_features(), BASE)
        del rows['glucose']['issued']
        self.assertEqual(importer.import_bundle(bundle(rows))['Observation updated'], 1)
        self.assertFalse(glucose.issued_datetime)
        self.assertEqual(index._readmission_features()['num_lab_procedures'], 1)
        self.assertEqual(importer.import_bundle(bundle(rows))['Observation unchanged'], 2)

    def test_future_death_in_same_second_does_not_block(self):
        rows = normal()
        importer = FhirImporter(self.env)
        rows['person']['deceasedDateTime'] = HALF
        importer.import_bundle(bundle(rows))
        index = self.env['ehealth.encounter'].search([('fhir_id', '=', 'index')])
        self.assertTrue(index._check_readmission_prediction_eligibility()['scorable'])
        rows['person']['deceasedDateTime'] = OFFSET
        importer.import_bundle(bundle(rows))
        self.assertFalse(index._check_readmission_prediction_eligibility()['scorable'])

    def test_changed_resources(self):
        rows = normal()
        importer = FhirImporter(self.env)
        importer.import_bundle(bundle(rows))

        def snapshot():
            return {kind: self.env[model].search([], order='id').ids for kind, model in MODELS.items()}

        before = snapshot()
        for key, field, value, column, expected in (
                ('person', 'gender', 'male', 'gender', 'male'),
                ('index', 'status', 'arrived', 'status', 'arrived'),
                ('glucose', 'valueQuantity', {'value': 289, 'unit': 'mg/dL'}, 'value_quantity', 289),
                ('dx', 'code', {'coding': [dict(rows['dx']['code']['coding'][0], display='Changed')]},
                 'code_display', 'Changed'),
                ('rx', 'status', 'completed', 'status', 'completed')):
            kind = rows[key]['resourceType']
            with self.subTest(kind=kind):
                rows[key][field] = value
                stats = importer.import_bundle(bundle(rows))
                self.assertEqual(stats[kind + ' updated'], 1)
                self.assertEqual(sum(n for k, n in stats.items() if k.endswith(' updated')), 1)
                self.assertEqual(snapshot(), before)
                record = self.env[MODELS[kind]].search([('fhir_id', '=', key)])
                self.assertEqual(record[column], expected)
                again = importer.import_bundle(bundle(rows))
                self.assertEqual(snapshot(), before)
                for name, ids in before.items():
                    self.assertEqual(again[name + ' unchanged'], len(ids))
                self.env.invalidate_all()
                for name, model in MODELS.items():
                    for item in self.env[model].search([]):
                        if name != 'Patient':
                            self.assertEqual(item.patient_id.fhir_id, 'person')
                        if name in ('Condition', 'MedicationRequest', 'Observation'):
                            self.assertEqual(item.encounter_id.fhir_id, 'amb' if name == 'Condition' else 'index')
                        if name == 'MedicationRequest':
                            self.assertEqual(item.reason_condition_id.fhir_id, 'dx')
                            self.assertEqual(item.medication_fhir_id, 'drug')


def make_test(data, expected, eligible):
    def check(self):
        FhirImporter(self.env).import_bundle(json.loads(json.dumps(data)))
        self.env.invalidate_all()
        index = self.env['ehealth.encounter'].search([('fhir_id', '=', 'index')])
        self.assertEqual(len(index), 1)
        result = index._check_readmission_prediction_eligibility()
        self.assertEqual(result['scorable'], expected is not None)
        if expected is not None:
            features = index._readmission_features()
            self.assertEqual(list(features), list(expected))
            self.assertEqual(features, expected)
            self.assertEqual(result['eligible'], eligible)
    return check


for label, data, expected, eligible in cases():
    setattr(TestPhase2, 'test_case_' + label, make_test(data, expected, eligible))
