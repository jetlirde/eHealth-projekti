"""FHIR R4 Condition, Observation, MedicationRequest and Medication JSON -> field values (no database)."""
from datetime import datetime

from odoo.tests import BaseCase

from odoo.addons.ehealth_core.services.fhir_mapping import (
    LOINC,
    OBSERVATION_CATEGORY_SYSTEM,
    RXNORM,
    SNOMED,
    FhirMappingError,
    parse_condition,
    parse_medication,
    parse_medication_request,
    parse_observation,
)

from .common import (
    PATIENT_A_OBSERVATION,
    PATIENT_C,
    PATIENT_C_ASTHMA,
    PATIENT_C_BLOOD_PRESSURE,
    PATIENT_C_CIPRO,
    PATIENT_C_CYSTITIS,
    PATIENT_C_ENC_2026,
    PATIENT_C_ENC_SEPT,
    PATIENT_C_ENC_UTI,
    PATIENT_C_FLUTICASONE,
    PATIENT_C_MEDROXY,
    PATIENT_C_MEDROXY_MEDICATION,
    PATIENT_C_SMOKING,
    PATIENT_C_TBI,
    PATIENT_C_URINE_CULTURE,
    PATIENT_C_WEIGHT,
    fixture_resource,
)

NO_VALUE = dict.fromkeys(('value_type', 'value_quantity', 'value_unit', 'value_code_system', 'value_code',
                          'value_display', 'value_string'))


def drop(key):
    return lambda resource: resource.pop(key)


def put(key, value):
    return lambda resource: resource.__setitem__(key, value)


def swap(old, key, value):
    """Replace element old by key=value, e.g. another form of the same choice element."""
    def change(resource):
        resource.pop(old)
        resource[key] = value
    return change


class InvalidCasesMixin:

    def assertInvalid(self, resource_id, parser, cases):
        """Each case changes a fresh copy of the fixture resource; parsing must fail with the message."""
        for label, (change, message) in cases.items():
            with self.subTest(label):
                resource = fixture_resource(resource_id)
                change(resource)
                resource_type = resource['resourceType']
                with self.assertRaisesRegex(FhirMappingError, f'^{resource_type}/{resource_id}: .*{message}'):
                    parser(resource)


class TestObservationMapping(InvalidCasesMixin, BaseCase):

    def test_synthea_quantity_observation(self):
        self.assertEqual(parse_observation(fixture_resource(PATIENT_C_WEIGHT)), {
            'fhir_id': PATIENT_C_WEIGHT,
            'patient_reference': f'urn:uuid:{PATIENT_C}',
            'encounter_reference': f'urn:uuid:{PATIENT_C_ENC_2026}',
            'status': 'final',
            'category': 'vital-signs',
            'code_system': LOINC,
            'code': '29463-7',
            'code_display': 'Body Weight',
            # effectiveDateTime 2026-08-16T05:37:49+02:00
            'effective_datetime': datetime(2026, 8, 16, 3, 37, 49),
            'issued_datetime': datetime(2026, 8, 16, 3, 37, 49),
            **NO_VALUE,
            'value_type': 'quantity',
            'value_quantity': 78.9,
            'value_unit': 'kg',
            'component_ids': [],
        })

    def test_coded_and_text_values(self):
        smoking = parse_observation(fixture_resource(PATIENT_C_SMOKING))
        self.assertEqual((smoking['category'], smoking['code']), ('social-history', '72166-2'))
        self.assertEqual({k: smoking[k] for k in NO_VALUE}, {
            **NO_VALUE,
            'value_type': 'codeable_concept',
            'value_code_system': SNOMED,
            'value_code': '266919005',
            'value_display': 'Never smoked tobacco (finding)',
        })
        culture = parse_observation(fixture_resource(PATIENT_C_URINE_CULTURE))
        self.assertEqual({k: culture[k] for k in NO_VALUE}, {
            **NO_VALUE,
            'value_type': 'string',
            'value_string': 'Greater than 100,000 colony forming units per mL Escherichia coli',
        })
        # 2022-11-16T05:57:37+01:00
        self.assertEqual(culture['effective_datetime'], datetime(2022, 11, 16, 4, 57, 37))

    def test_blood_pressure_components(self):
        """Systolic and diastolic values exist only as components of the panel, which has no value."""
        values = parse_observation(fixture_resource(PATIENT_C_BLOOD_PRESSURE))
        self.assertEqual((values['code'], values['value_type']), ('85354-9', None))
        self.assertEqual(values['component_ids'], [
            {'sequence': 0, 'code_system': LOINC, 'code': '8462-4', 'code_display': 'Diastolic Blood Pressure',
             **NO_VALUE, 'value_type': 'quantity', 'value_quantity': 88.0, 'value_unit': 'mm[Hg]'},
            {'sequence': 1, 'code_system': LOINC, 'code': '8480-6', 'code_display': 'Systolic Blood Pressure',
             **NO_VALUE, 'value_type': 'quantity', 'value_quantity': 118.0, 'value_unit': 'mm[Hg]'},
        ])

    def test_loinc_coding_is_preferred(self):
        """Body temperature carries two LOINC codings (8310-5, 8331-1); the first LOINC one is used."""
        resource = fixture_resource(PATIENT_A_OBSERVATION)
        self.assertEqual(parse_observation(resource)['code'], '8310-5')
        # Synthea also exports SNOMED CT + LOINC pairs (e.g. visual acuity); LOINC still wins.
        resource['code']['coding'].insert(
            0, {'system': SNOMED, 'code': '386725007', 'display': 'Body temperature (observable entity)'})
        self.assertEqual(parse_observation(resource)['code_system'], LOINC)

    def test_missing_unit_stays_empty(self):
        """Synthea exports a few quantities with value and system only (e.g. Cobb angle). No unit is invented."""
        resource = fixture_resource(PATIENT_C_WEIGHT)
        del resource['valueQuantity']['unit'], resource['valueQuantity']['code']
        values = parse_observation(resource)
        self.assertEqual((values['value_quantity'], values['value_unit']), (78.9, None))

    def test_invalid_observations_fail_clearly(self):
        quantity = {'value': 78.9, 'unit': 'kg', 'system': 'http://unitsofmeasure.org', 'code': 'kg'}
        bp_code = {'coding': [{'system': LOINC, 'code': '8480-6'}]}

        def replace_value(name, value):
            return swap('valueQuantity', name, value)

        self.assertInvalid(PATIENT_C_WEIGHT, parse_observation, {
            'no status': (drop('status'), 'status is missing'),
            'bad status': (put('status', 'done'), 'not an ObservationStatus code'),
            'no code': (drop('code'), 'code is missing'),
            'text-only code': (put('code', {'text': 'Body Weight'}), 'code has no coding'),
            'coding without system': (put('code', {'coding': [{'code': '29463-7'}]}),
                                      'code has a coding without system or code'),
            'no subject': (drop('subject'), 'subject is missing'),
            'encounter without reference': (put('encounter', {'display': 'x'}), 'encounter.reference is missing'),
            'no effective': (drop('effectiveDateTime'), 'effectiveDateTime is missing'),
            'zoneless issue': (put('issued', '2026-08-16T05:37:49'), 'not a dateTime with time and timezone'),
            'effectivePeriod': (swap('effectiveDateTime', 'effectivePeriod', {'start': '2026-08-16T05:37:49+02:00'}),
                                r'effectivePeriod is not supported \(only effectiveDateTime\)'),
            'date-only effective': (put('effectiveDateTime', '2026-08-16'), 'not a dateTime with time and timezone'),
            'two values': (put('valueString', '78.9 kg'), r'value\[x\] has more than one form'),
            'valueBoolean': (replace_value('valueBoolean', True), 'valueBoolean is not supported'),
            'valueInteger': (replace_value('valueInteger', 79), 'valueInteger is not supported'),
            'quantity without value': (put('valueQuantity', {'unit': 'kg'}), 'valueQuantity.value must be a number'),
            'quantity value as text': (put('valueQuantity', {**quantity, 'value': '78.9'}), 'must be a number'),
            'comparator': (put('valueQuantity', {**quantity, 'comparator': '<'}), 'comparator is not supported'),
            'empty valueString': (replace_value('valueString', ''), 'valueString must be a non-empty string'),
            'uncoded valueCodeableConcept': (replace_value('valueCodeableConcept', {'text': 'Never smoked'}),
                                             'valueCodeableConcept has no coding'),
            'bad category': (put('category', [{'coding': [{'system': OBSERVATION_CATEGORY_SYSTEM, 'code': 'vitals'}]}]),
                             "category code 'vitals' is not in"),
            'component not a list': (put('component', {}), 'component must be a list'),
            'component without code': (put('component', [{'valueQuantity': quantity}]), r'component\[0\].code is missing'),
            'component valueBoolean': (put('component', [{'code': bp_code, 'valueBoolean': True}]),
                                       r'component\[0\].valueBoolean is not supported'),
        })


class TestConditionMapping(InvalidCasesMixin, BaseCase):

    def test_synthea_resolved_condition(self):
        self.assertEqual(parse_condition(fixture_resource(PATIENT_C_CYSTITIS)), {
            'fhir_id': PATIENT_C_CYSTITIS,
            'patient_reference': f'urn:uuid:{PATIENT_C}',
            # Synthea links this diagnosis to an encounter two months before its onset.
            'encounter_reference': f'urn:uuid:{PATIENT_C_ENC_SEPT}',
            'clinical_status': 'resolved',
            'verification_status': 'confirmed',
            'code_system': SNOMED,
            'code': '307426000',
            'code_display': 'Acute infective cystitis (disorder)',
            # onset/recorded 2022-11-16T04:37:49+01:00, abatement 2022-11-18T14:02:02+01:00
            'onset_datetime': datetime(2022, 11, 16, 3, 37, 49),
            'recorded_datetime': datetime(2022, 11, 16, 3, 37, 49),
            'abatement_datetime': datetime(2022, 11, 18, 13, 2, 2),
        })

    def test_active_condition_has_no_abatement(self):
        values = parse_condition(fixture_resource(PATIENT_C_TBI))
        self.assertEqual((values['clinical_status'], values['abatement_datetime']), ('active', None))
        # 2026-08-16T05:37:49+02:00
        self.assertEqual(values['onset_datetime'], datetime(2026, 8, 16, 3, 37, 49))

    def test_snomed_preferred_else_first_coding(self):
        """Synthea codes most conditions in SNOMED CT and some dental and oral ones in ICD-10 only."""
        resource = fixture_resource(PATIENT_C_CYSTITIS)
        icd10 = {'system': 'http://hl7.org/fhir/sid/icd-10', 'code': 'K02.9', 'display': 'Dental caries, unspecified'}
        resource['code']['coding'].insert(0, icd10)
        self.assertEqual(parse_condition(resource)['code'], '307426000')
        resource['code']['coding'] = [icd10]
        self.assertEqual(parse_condition(resource)['code_system'], 'http://hl7.org/fhir/sid/icd-10')

    def test_missing_optional_elements_stay_empty(self):
        resource = fixture_resource(PATIENT_C_TBI)
        for key in ('clinicalStatus', 'verificationStatus', 'recordedDate', 'encounter'):
            del resource[key]
        values = parse_condition(resource)
        self.assertEqual([values[k] for k in ('clinical_status', 'verification_status', 'recorded_datetime',
                                              'encounter_reference')], [None] * 4)

    def test_invalid_conditions_fail_clearly(self):
        status = {'coding': [{'system': 'http://terminology.hl7.org/CodeSystem/condition-clinical', 'code': 'cured'}]}
        self.assertInvalid(PATIENT_C_CYSTITIS, parse_condition, {
            'no code': (drop('code'), 'code is missing'),
            'no subject': (drop('subject'), 'subject is missing'),
            'no onset': (drop('onsetDateTime'), 'onsetDateTime is missing'),
            'onsetPeriod': (swap('onsetDateTime', 'onsetPeriod', {'start': '2022-11-16'}), 'onsetPeriod is not supported'),
            'onsetString': (put('onsetString', 'childhood'), r'onset\[x\] has more than one form'),
            'date-only onset': (put('onsetDateTime', '2022-11-16'), 'not a dateTime with time and timezone'),
            'abatement before onset': (put('abatementDateTime', '2022-11-15T00:00:00+01:00'),
                                       'abatementDateTime .* is before onsetDateTime'),
            'abatementBoolean': (swap('abatementDateTime', 'abatementBoolean', True), 'abatementBoolean is not supported'),
            'unknown clinical status': (put('clinicalStatus', status), "clinicalStatus code 'cured' is not in"),
            'clinical status of another system': (put('clinicalStatus', {'coding': [{'system': SNOMED, 'code': '1'}]}),
                                                  'clinicalStatus has no .*condition-clinical coding'),
            'STU3 clinicalStatus code': (put('clinicalStatus', 'resolved'), 'clinicalStatus must be a CodeableConcept'),
        })


class TestMedicationRequestMapping(InvalidCasesMixin, BaseCase):

    def test_synthea_inline_medication_request(self):
        self.assertEqual(parse_medication_request(fixture_resource(PATIENT_C_CIPRO)), {
            'fhir_id': PATIENT_C_CIPRO,
            'patient_reference': f'urn:uuid:{PATIENT_C}',
            'encounter_reference': f'urn:uuid:{PATIENT_C_ENC_UTI}',
            'medication_reference': None,
            'reason_condition_reference': f'urn:uuid:{PATIENT_C_CYSTITIS}',
            'status': 'completed',
            'intent': 'order',
            'category': 'community',
            'medication_fhir_id': None,
            'medication_code_system': RXNORM,
            'medication_code': '197511',
            'medication_display': 'ciprofloxacin 250 MG Oral Tablet',
            # authoredOn 2022-11-16T06:07:37+01:00
            'authored_on': datetime(2022, 11, 16, 5, 7, 37),
            'reason_code': None,
            'reason_display': None,
        })

    def test_medication_reference_is_left_to_the_importer(self):
        values = parse_medication_request(fixture_resource(PATIENT_C_MEDROXY))
        self.assertEqual(values['medication_reference'], f'urn:uuid:{PATIENT_C_MEDROXY_MEDICATION}')
        self.assertEqual([values[k] for k in ('medication_fhir_id', 'medication_code', 'reason_condition_reference')],
                         [None, None, None])
        self.assertEqual(values['category'], 'outpatient')
        self.assertEqual(parse_medication(fixture_resource(PATIENT_C_MEDROXY_MEDICATION)), {
            'medication_fhir_id': PATIENT_C_MEDROXY_MEDICATION,
            'medication_code_system': RXNORM,
            'medication_code': '1000126',
            'medication_display': '1 ML medroxyPROGESTERone acetate 150 MG/ML Injection',
        })

    def test_reason_code(self):
        """Synthea gives a reasonCode instead of a reasonReference on some requests (never both)."""
        resource = fixture_resource(PATIENT_C_FLUTICASONE)
        self.assertEqual(parse_medication_request(resource)['reason_condition_reference'], f'urn:uuid:{PATIENT_C_ASTHMA}')
        del resource['reasonReference']
        resource['reasonCode'] = [{'coding': [{'system': SNOMED, 'code': '233678006',
                                               'display': 'Childhood asthma (disorder)'}],
                                   'text': 'Childhood asthma (disorder)'}]
        values = parse_medication_request(resource)
        self.assertEqual((values['status'], values['reason_condition_reference'], values['reason_code'],
                          values['reason_display']), ('active', None, '233678006', 'Childhood asthma (disorder)'))

    def test_invalid_medication_requests_fail_clearly(self):
        condition = {'reference': f'urn:uuid:{PATIENT_C_CYSTITIS}'}
        self.assertInvalid(PATIENT_C_CIPRO, parse_medication_request, {
            'no status': (drop('status'), 'status is missing'),
            'bad status': (put('status', 'finished'), 'not a medicationrequest-status code'),
            'no intent': (drop('intent'), 'intent is missing'),
            'bad intent': (put('intent', 'prescription'), 'not a medicationrequest-intent code'),
            'no medication': (drop('medicationCodeableConcept'), r'medication\[x\] is missing'),
            'both medication forms': (put('medicationReference', {'reference': 'urn:uuid:x'}),
                                      r'medication\[x\] has more than one form'),
            'text-only medication': (put('medicationCodeableConcept', {'text': 'ciprofloxacin'}),
                                     'medicationCodeableConcept has no coding'),
            'medicationReference without reference': (
                swap('medicationCodeableConcept', 'medicationReference', {'display': 'x'}),
                'medicationReference.reference is missing'),
            'no authoredOn': (drop('authoredOn'), 'authoredOn is missing'),
            'date-only authoredOn': (put('authoredOn', '2022-11-16'), 'not a dateTime with time and timezone'),
            'two reasons': (put('reasonReference', [condition, condition]), 'more than one reasonReference'),
            'reason without reference': (put('reasonReference', [{'display': 'cystitis'}]),
                                         'reasonReference.reference is missing'),
            'bad category': (put('category', [{'coding': [{
                'system': 'http://terminology.hl7.org/CodeSystem/medicationrequest-category', 'code': 'home'}]}]),
                "category code 'home' is not in"),
            'no subject': (drop('subject'), 'subject is missing'),
        })

    def test_invalid_medication_fails_clearly(self):
        self.assertInvalid(PATIENT_C_MEDROXY_MEDICATION, parse_medication, {
            'no code': (drop('code'), 'code is missing'),
            'text-only code': (put('code', {'text': 'medroxyprogesterone'}), 'code has no coding'),
        })
        with self.assertRaisesRegex(FhirMappingError, "expected resourceType 'Medication'"):
            parse_medication(fixture_resource(PATIENT_C_MEDROXY))
