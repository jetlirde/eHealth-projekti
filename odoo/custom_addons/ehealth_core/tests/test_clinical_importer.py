from datetime import datetime

from odoo.addons.ehealth_core.services.fhir_importer import FhirImporter
from odoo.addons.ehealth_core.services.fhir_mapping import FhirMappingError, bundle_resources

from .common import (
    PATIENT_A,
    PATIENT_A_EMER,
    PATIENT_C,
    PATIENT_C_ASTHMA,
    PATIENT_C_BLOOD_PRESSURE,
    PATIENT_C_CIPRO,
    PATIENT_C_CYSTITIS,
    PATIENT_C_ENC_2026,
    PATIENT_C_ENC_MEDROXY,
    PATIENT_C_ENC_SEPT,
    PATIENT_C_ENC_UTI,
    PATIENT_C_FLUTICASONE,
    PATIENT_C_GAD7,
    PATIENT_C_MEDROXY,
    PATIENT_C_MEDROXY_MEDICATION,
    PATIENT_C_SMOKING,
    PATIENT_C_TBI,
    PATIENT_C_URINE_CULTURE,
    PATIENT_C_WEIGHT,
    EhealthImportCase,
    fixture_resource,
    load_bundle,
)

BUNDLE_C_CREATED = {
    'Patient created': 1,
    'Encounter created': 5,
    'Condition created': 3,
    'Observation created': 7,
    'MedicationRequest created': 3,
    'Medication resolved': 1,
    'MedicationAdministration skipped': 1,
}


def relative(resource, **references):
    """The resource with its references replaced by relative ones, e.g. subject='Patient/<id>'."""
    for element, reference in references.items():
        if element == 'reasonReference':
            resource[element] = [{'reference': reference}]
        else:
            resource[element] = {'reference': reference}
    return resource


def entry(bundle, resource_id):
    return next(e['resource'] for e in bundle['entry'] if e['resource']['id'] == resource_id)


class TestClinicalImporter(EhealthImportCase):

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.importer = FhirImporter(cls.env)

    def _record(self, model, fhir_id):
        return self.env[model].search([('fhir_id', '=', fhir_id)])

    def _counts(self):
        return {model: self.env[model].search_count([]) for model in (
            'ehealth.patient', 'ehealth.encounter', 'ehealth.condition', 'ehealth.observation',
            'ehealth.observation.component', 'ehealth.medication.request')}

    def test_import_bundle(self):
        self.assertEqual(self.importer.import_bundle(load_bundle('c')), BUNDLE_C_CREATED)
        patient = self._record('ehealth.patient', PATIENT_C)
        self.assertEqual((len(patient.encounter_ids), len(patient.condition_ids), len(patient.observation_ids),
                          len(patient.medication_request_ids)), (5, 3, 7, 3))
        self.assertEqual(len(patient.observation_ids.component_ids), 2)
        encounter = self._record('ehealth.encounter', PATIENT_C_ENC_2026)
        self.assertEqual((len(encounter.observation_ids), len(encounter.condition_ids),
                          len(encounter.medication_request_ids)), (4, 1, 1))

    def test_import_bundle_twice_is_idempotent(self):
        self.importer.import_bundle(load_bundle('c'))
        counts = self._counts()
        components = self._record('ehealth.observation', PATIENT_C_BLOOD_PRESSURE).component_ids
        stats = self.importer.import_bundle(load_bundle('c'))
        self.assertEqual(stats, {key.replace('created', 'unchanged'): n for key, n in BUNDLE_C_CREATED.items()})
        self.assertEqual(self._counts(), counts)
        self.assertEqual(self._record('ehealth.observation', PATIENT_C_BLOOD_PRESSURE).component_ids, components)

    def test_bundle_order_does_not_matter(self):
        """Resources are imported by type in dependency order, not in bundle order."""
        bundle = load_bundle('c')
        bundle['entry'].reverse()       # MedicationRequests first, Patient last
        self.assertEqual(self.importer.import_bundle(bundle), BUNDLE_C_CREATED)
        self.assertEqual(self._record('ehealth.medication.request', PATIENT_C_CIPRO).reason_condition_id,
                         self._record('ehealth.condition', PATIENT_C_CYSTITIS))

    def test_observation_values(self):
        self.importer.import_bundle(load_bundle('c'))
        patient = self._record('ehealth.patient', PATIENT_C)
        visit = self._record('ehealth.encounter', PATIENT_C_ENC_2026)
        self.assertRecordValues(self._record('ehealth.observation', PATIENT_C_WEIGHT), [{
            'patient_id': patient.id,
            'encounter_id': visit.id,
            'status': 'final',
            'category': 'vital-signs',
            'code_system': 'http://loinc.org',
            'code': '29463-7',
            'effective_datetime': datetime(2026, 8, 16, 3, 37, 49),
            'value_type': 'quantity',
            'value_quantity': 78.9,
            'value_unit': 'kg',
            'value_summary': '78.9 kg',
        }])
        self.assertRecordValues(self._record('ehealth.observation', PATIENT_C_SMOKING), [{
            'value_type': 'codeable_concept', 'value_code': '266919005', 'value_display': 'Never smoked tobacco (finding)',
        }])
        self.assertRecordValues(self._record('ehealth.observation', PATIENT_C_URINE_CULTURE), [{
            'value_type': 'string',
            'value_string': 'Greater than 100,000 colony forming units per mL Escherichia coli',
            'encounter_id': self._record('ehealth.encounter', PATIENT_C_ENC_UTI).id,
        }])
        panel = self._record('ehealth.observation', PATIENT_C_BLOOD_PRESSURE)
        self.assertFalse(panel.value_type)
        self.assertRecordValues(panel.component_ids, [
            {'sequence': 0, 'code': '8462-4', 'value_type': 'quantity', 'value_quantity': 88.0, 'value_unit': 'mm[Hg]'},
            {'sequence': 1, 'code': '8480-6', 'value_type': 'quantity', 'value_quantity': 118.0, 'value_unit': 'mm[Hg]'},
        ])
        # The GAD-7 score is dated after its encounter ended (06:44 vs 06:25 +02:00): the link is kept,
        # and the observation keeps its own time.
        gad7 = self._record('ehealth.observation', PATIENT_C_GAD7)
        self.assertEqual(gad7.encounter_id, visit)
        self.assertEqual(gad7.effective_datetime, datetime(2026, 8, 16, 4, 44, 39))
        self.assertGreater(gad7.effective_datetime, visit.period_end)

    def test_condition_values(self):
        self.importer.import_bundle(load_bundle('c'))
        cystitis = self._record('ehealth.condition', PATIENT_C_CYSTITIS)
        self.assertRecordValues(cystitis, [{
            'patient_id': self._record('ehealth.patient', PATIENT_C).id,
            'encounter_id': self._record('ehealth.encounter', PATIENT_C_ENC_SEPT).id,
            'clinical_status': 'resolved',
            'verification_status': 'confirmed',
            'code_system': 'http://snomed.info/sct',
            'code': '307426000',
            'onset_datetime': datetime(2022, 11, 16, 3, 37, 49),
            'recorded_datetime': datetime(2022, 11, 16, 3, 37, 49),
            'abatement_datetime': datetime(2022, 11, 18, 13, 2, 2),
        }])
        # As exported by Synthea: the encounter of this diagnosis ended two months before its onset.
        self.assertLess(cystitis.encounter_id.period_end, cystitis.onset_datetime)
        self.assertRecordValues(self._record('ehealth.condition', PATIENT_C_TBI), [{
            'clinical_status': 'active', 'abatement_datetime': False,
        }])

    def test_medication_request_values(self):
        self.importer.import_bundle(load_bundle('c'))
        self.assertRecordValues(self._record('ehealth.medication.request', PATIENT_C_MEDROXY), [{
            'encounter_id': self._record('ehealth.encounter', PATIENT_C_ENC_MEDROXY).id,
            'status': 'completed',
            'intent': 'order',
            'category': 'outpatient',
            'medication_fhir_id': PATIENT_C_MEDROXY_MEDICATION,
            'medication_code_system': 'http://www.nlm.nih.gov/research/umls/rxnorm',
            'medication_code': '1000126',
            'medication_display': '1 ML medroxyPROGESTERone acetate 150 MG/ML Injection',
            'authored_on': datetime(2022, 6, 11, 3, 37, 49),
            'reason_condition_id': False,
        }])
        cipro = self._record('ehealth.medication.request', PATIENT_C_CIPRO)
        self.assertEqual((cipro.medication_code, cipro.medication_fhir_id), ('197511', False))
        self.assertEqual(cipro.reason_condition_id, self._record('ehealth.condition', PATIENT_C_CYSTITIS))
        fluticasone = self._record('ehealth.medication.request', PATIENT_C_FLUTICASONE)
        asthma = self._record('ehealth.condition', PATIENT_C_ASTHMA)
        self.assertEqual((fluticasone.status, fluticasone.reason_condition_id), ('active', asthma))
        self.assertEqual(asthma.medication_request_ids, fluticasone)

    def test_reimport_replaces_changed_components(self):
        self.importer.import_bundle(load_bundle('c'))
        bundle = load_bundle('c')
        entry(bundle, PATIENT_C_BLOOD_PRESSURE)['component'][1]['valueQuantity']['value'] = 121
        stats = self.importer.import_bundle(bundle)
        self.assertEqual((stats['Observation updated'], stats['Observation unchanged']), (1, 6))
        panel = self._record('ehealth.observation', PATIENT_C_BLOOD_PRESSURE)
        self.assertEqual(panel.component_ids.mapped('value_quantity'), [88.0, 121.0])
        self.assertEqual(self.env['ehealth.observation.component'].search_count([]), 2, 'old lines must be deleted')

    def test_reimport_updates_changed_fields_only(self):
        self.importer.import_bundle(load_bundle('c'))
        resource = fixture_resource(PATIENT_C_CYSTITIS)
        del resource['abatementDateTime']
        resource['clinicalStatus']['coding'][0]['code'] = 'active'
        condition, outcome = self.importer.import_condition(resource, self._bundle_index())
        self.assertEqual(outcome, 'updated')
        self.assertEqual((condition.clinical_status, condition.abatement_datetime), ('active', False))
        self.assertEqual(len(self._record('ehealth.condition', PATIENT_C_CYSTITIS)), 1)

    def _bundle_index(self):
        return bundle_resources(load_bundle('c'))[1]

    def test_duplicate_entry_in_bundle_imports_once(self):
        bundle = load_bundle('c')
        bundle['entry'].append(next(e for e in bundle['entry'] if e['resource']['id'] == PATIENT_C_WEIGHT))
        stats = self.importer.import_bundle(bundle)
        self.assertEqual((stats['Observation created'], stats['Observation unchanged']), (7, 1))
        self.assertEqual(len(self._record('ehealth.observation', PATIENT_C_WEIGHT)), 1)

    def test_relative_references_resolve_without_bundle(self):
        self.importer.import_patient(fixture_resource(PATIENT_C))
        for encounter_id in (PATIENT_C_ENC_SEPT, PATIENT_C_ENC_UTI):
            self.importer.import_encounter(relative(fixture_resource(encounter_id), subject=f'Patient/{PATIENT_C}'))
        condition, _outcome = self.importer.import_condition(relative(
            fixture_resource(PATIENT_C_CYSTITIS), subject=f'Patient/{PATIENT_C}', encounter=f'Encounter/{PATIENT_C_ENC_SEPT}'))
        request, outcome = self.importer.import_medication_request(relative(
            fixture_resource(PATIENT_C_CIPRO), subject=f'Patient/{PATIENT_C}', encounter=f'Encounter/{PATIENT_C_ENC_UTI}',
            reasonReference=f'Condition/{PATIENT_C_CYSTITIS}'))
        self.assertEqual((outcome, request.reason_condition_id), ('created', condition))
        observation, outcome = self.importer.import_observation(relative(
            fixture_resource(PATIENT_C_URINE_CULTURE), subject=f'Patient/{PATIENT_C}',
            encounter=f'Encounter/{PATIENT_C_ENC_UTI}'))
        self.assertEqual((outcome, observation.encounter_id.fhir_id), ('created', PATIENT_C_ENC_UTI))

    def test_unimported_references_fail(self):
        weight = relative(fixture_resource(PATIENT_C_WEIGHT), subject=f'Patient/{PATIENT_C}',
                          encounter=f'Encounter/{PATIENT_C_ENC_2026}')
        with self.assertRaisesRegex(FhirMappingError, f'^Observation/{PATIENT_C_WEIGHT}: subject Patient/{PATIENT_C} '
                                                      'has not been imported'):
            self.importer.import_observation(weight)
        self.importer.import_patient(fixture_resource(PATIENT_C))
        with self.assertRaisesRegex(FhirMappingError, f'encounter Encounter/{PATIENT_C_ENC_2026} has not been imported'):
            self.importer.import_observation(weight)
        with self.assertRaisesRegex(FhirMappingError, '^Condition/.*: subject: .*cannot be resolved'):
            self.importer.import_condition(fixture_resource(PATIENT_C_TBI))    # urn:uuid outside its bundle
        self.assertFalse(self._record('ehealth.observation', PATIENT_C_WEIGHT))

    def test_references_to_another_patient_fail(self):
        self.importer.import_bundle(load_bundle('a'))
        self.importer.import_bundle(load_bundle('c'))
        weight = relative(fixture_resource(PATIENT_C_WEIGHT), subject=f'Patient/{PATIENT_C}',
                          encounter=f'Encounter/{PATIENT_A_EMER}')
        weight['id'] = 'new-observation'
        with self.assertRaisesRegex(FhirMappingError, f'encounter Encounter/{PATIENT_A_EMER} belongs to another patient'):
            self.importer.import_observation(weight)
        other_condition = self.env['ehealth.condition'].create({
            'fhir_id': 'condition-of-a', 'patient_id': self._record('ehealth.patient', PATIENT_A).id,
            'code_system': 'http://snomed.info/sct', 'code': '307426000', 'onset_datetime': datetime(2022, 1, 1)})
        cipro = relative(fixture_resource(PATIENT_C_CIPRO), subject=f'Patient/{PATIENT_C}',
                         encounter=f'Encounter/{PATIENT_C_ENC_UTI}', reasonReference=f'Condition/{other_condition.fhir_id}')
        with self.assertRaisesRegex(FhirMappingError, 'reasonReference Condition/condition-of-a belongs to another patient'):
            self.importer.import_medication_request(cipro)
        cipro['reasonReference'] = [{'reference': 'Condition/not-imported'}]
        with self.assertRaisesRegex(FhirMappingError, 'reasonReference Condition/not-imported has not been imported'):
            self.importer.import_medication_request(cipro)

    def test_medication_reference_needs_its_bundle(self):
        self.importer.import_bundle(load_bundle('c'))
        index = self._bundle_index()
        resource = fixture_resource(PATIENT_C_MEDROXY)
        resource['id'] = 'new-request'
        with self.assertRaisesRegex(FhirMappingError, f'^MedicationRequest/new-request: medicationReference '
                                                      f'Medication/{PATIENT_C_MEDROXY_MEDICATION} is not in the bundle'):
            self.importer.import_medication_request(resource, index)
        # Subject and encounter resolve without the bundle, the urn:uuid of the Medication does not.
        relative(resource, subject=f'Patient/{PATIENT_C}', encounter=f'Encounter/{PATIENT_C_ENC_MEDROXY}')
        with self.assertRaisesRegex(FhirMappingError, '^MedicationRequest/new-request: medicationReference: '
                                                      '.*cannot be resolved to a Medication'):
            self.importer.import_medication_request(resource)

    def test_invalid_resource_aborts_bundle(self):
        bundle = load_bundle('c')
        del entry(bundle, PATIENT_C_GAD7)['effectiveDateTime']
        with self.assertRaisesRegex(FhirMappingError, f'^Observation/{PATIENT_C_GAD7}: effectiveDateTime is missing'):
            self.importer.import_bundle(bundle)

    def test_bundles_of_several_patients(self):
        for name in ('a', 'b', 'c'):
            self.importer.import_bundle(load_bundle(name))
        patients = {p.fhir_id: p for p in self.env['ehealth.patient'].search([])}
        self.assertEqual(len(patients[PATIENT_A].observation_ids), 1)
        self.assertEqual(len(patients[PATIENT_C].observation_ids), 7)
        for patient in patients.values():
            for records in (patient.observation_ids, patient.condition_ids, patient.medication_request_ids):
                self.assertEqual(records.patient_id or patient, patient)
                self.assertLessEqual(records.encounter_id, patient.encounter_ids)
