"""FHIR R4 JSON -> field values. Pure mapping rules, no database needed (BaseCase)."""
from datetime import date, datetime

from odoo.tests import BaseCase

from odoo.addons.ehealth_core.services.fhir_mapping import (
    FhirMappingError,
    bundle_resources,
    parse_encounter,
    parse_patient,
    resolve_reference,
)

from .common import (
    PATIENT_A,
    PATIENT_A_AMB,
    PATIENT_A_EMER,
    PATIENT_A_IMP,
    PATIENT_B,
    fixture_resource,
    load_bundle,
)


class TestPatientMapping(BaseCase):

    def test_synthea_patient(self):
        self.assertEqual(parse_patient(fixture_resource(PATIENT_A)), {
            'fhir_id': PATIENT_A,
            'given_name': 'Test Alpha',
            'family_name': 'FamilyA',      # official name, not the maiden name other
            'gender': 'female',
            'birth_date': date(1987, 2, 7),
            'deceased_datetime': None,
        })

    def test_deceased_patient_is_converted_to_utc(self):
        values = parse_patient(fixture_resource(PATIENT_B))
        # deceasedDateTime 1994-03-12T02:40:18+01:00
        self.assertEqual(values['deceased_datetime'], datetime(1994, 3, 12, 1, 40, 18))

    def test_official_name_wins_regardless_of_order(self):
        resource = fixture_resource(PATIENT_A)
        resource['name'].reverse()      # maiden name first
        self.assertEqual(parse_patient(resource)['family_name'], 'FamilyA')

    def test_missing_optional_elements_stay_empty(self):
        """Nothing is invented: absent demographics map to None."""
        self.assertEqual(parse_patient({'resourceType': 'Patient', 'id': 'p1'}), {
            'fhir_id': 'p1', 'given_name': None, 'family_name': None, 'gender': None,
            'birth_date': None, 'deceased_datetime': None,
        })

    def test_invalid_patients_fail_clearly(self):
        # Each case overrides elements of a minimal valid Patient.
        cases = {
            'not a Patient': ({'resourceType': 'Encounter'}, "expected resourceType 'Patient'"),
            'no id': ({'id': None}, 'id is missing'),
            'bad id': ({'id': 'has spaces'}, 'not a valid FHIR id'),
            'bad gender': ({'gender': 'F'}, 'not an AdministrativeGender code'),
            'partial birthDate': ({'birthDate': '1987-02'}, 'not a full date'),
            'impossible birthDate': ({'birthDate': '1987-02-30'}, 'not a valid date'),
            'deceased date only': ({'deceasedDateTime': '1994-03-12'}, 'not a dateTime with time and timezone'),
            'deceased no zone': ({'deceasedDateTime': '1994-03-12T02:40:18'}, 'not a dateTime with time and timezone'),
            'deceasedBoolean true': ({'deceasedBoolean': True}, 'deceasedDateTime is required'),
            'name not a list': ({'name': {'family': 'X'}}, 'name must be a list'),
            'given not a list': ({'name': [{'given': 'Agnes'}]}, 'name.given must be a list'),
        }
        for label, (change, message) in cases.items():
            with self.subTest(label), self.assertRaisesRegex(FhirMappingError, message):
                parse_patient({'resourceType': 'Patient', 'id': PATIENT_A, **change})

    def test_error_names_the_resource(self):
        with self.assertRaisesRegex(FhirMappingError, f'^Patient/{PATIENT_A}: gender'):
            parse_patient({'resourceType': 'Patient', 'id': PATIENT_A, 'gender': 'F'})


class TestEncounterMapping(BaseCase):

    def test_synthea_inpatient_encounter(self):
        self.assertEqual(parse_encounter(fixture_resource(PATIENT_A_IMP)), {
            'fhir_id': PATIENT_A_IMP,
            'patient_reference': f'urn:uuid:{PATIENT_A}',
            'status': 'finished',
            'encounter_class': 'IMP',
            'type_code': '32485007',
            'type_display': 'Hospital admission (procedure)',
            'reason_code': None,
            'reason_display': None,
            # period 2014-07-26T02:57:21+02:00 -> 2014-07-27T02:57:21+02:00
            'period_start': datetime(2014, 7, 26, 0, 57, 21),
            'period_end': datetime(2014, 7, 27, 0, 57, 21),
        })

    def test_reason_and_utc_date_change(self):
        values = parse_encounter(fixture_resource(PATIENT_A_AMB))
        self.assertEqual((values['reason_code'], values['reason_display']),
                         ('103697008', 'Patient referral for dental care (procedure)'))
        # 1995-02-11T00:59:04+01:00 is still 10 February in UTC.
        self.assertEqual(values['period_start'], datetime(1995, 2, 10, 23, 59, 4))

    def test_snomed_coding_is_preferred(self):
        """Like the analysis script, the first SNOMED CT coding is used, not simply the first one."""
        resource = fixture_resource(PATIENT_A_EMER)
        resource['reasonCode'][0]['coding'].insert(
            0, {'system': 'http://hl7.org/fhir/sid/icd-10-cm', 'code': 'N30.00'})
        self.assertEqual(parse_encounter(resource)['reason_code'], '307426000')

    def test_orm_datetime_uses_whole_seconds(self):
        resource = fixture_resource(PATIENT_A_IMP)
        resource['period'] = {'start': '2014-07-26T00:57:21.123456789Z'}
        values = parse_encounter(resource)
        self.assertEqual(values['period_start'], datetime(2014, 7, 26, 0, 57, 21))
        self.assertIsNone(values['period_end'])

    def test_invalid_encounters_fail_clearly(self):
        def drop(key):
            return lambda r: r.pop(key)

        def put(key, value):
            return lambda r: r.__setitem__(key, value)

        cases = {
            'no subject': (drop('subject'), 'subject is missing'),
            'subject without reference': (put('subject', {'display': 'Agnes'}), 'subject.reference is missing'),
            'no period': (drop('period'), 'period is missing'),
            'no start': (put('period', {'end': '2014-07-27T02:57:21+02:00'}), r'period.start \(admission\) is missing'),
            'date-only start': (put('period', {'start': '2014-07-26'}), 'not a dateTime with time and timezone'),
            'start without zone': (put('period', {'start': '2014-07-26T02:57:21'}), 'not a dateTime with time and timezone'),
            'end before start': (put('period', {'start': '2014-07-27T00:00:00Z', 'end': '2014-07-26T00:00:00Z'}),
                                 'is before period.start'),
            'subsecond reversal': (put('period', {'start': '2014-07-27T00:00:00.2Z',
                                                  'end': '2014-07-27T00:00:00.1Z'}), 'is before period.start'),
            'no class': (drop('class'), 'class is missing'),
            'R5 class list': (put('class', [{'coding': [{'code': 'IMP'}]}]), r'single Coding \(FHIR R4\)'),
            'class without system': (put('class', {'code': 'IMP'}), 'class.system must be'),
            'unsupported class': (put('class', {'system': 'http://terminology.hl7.org/CodeSystem/v3-ActCode',
                                                'code': 'FLD'}), 'not a supported encounter class'),
            'no status': (drop('status'), 'status is missing'),
            'bad status': (put('status', 'done'), 'not an EncounterStatus code'),
            'type not a list': (put('type', {'coding': []}), 'type must be a list'),
        }
        for label, (change, message) in cases.items():
            with self.subTest(label):
                resource = fixture_resource(PATIENT_A_IMP)
                change(resource)
                with self.assertRaisesRegex(FhirMappingError, f'^Encounter/{PATIENT_A_IMP}: .*{message}'):
                    parse_encounter(resource)


class TestReferences(BaseCase):

    def test_bundle_index_resolves_urn_uuid(self):
        resources, index = bundle_resources(load_bundle('a'))
        self.assertEqual([r['resourceType'] for r in resources],
                         ['Patient', 'Encounter', 'Encounter', 'Encounter', 'Observation'])
        self.assertEqual(resolve_reference(f'urn:uuid:{PATIENT_A}', 'Patient', index), PATIENT_A)

    def test_relative_reference_resolves_without_bundle(self):
        self.assertEqual(resolve_reference(f'Patient/{PATIENT_B}', 'Patient'), PATIENT_B)

    def test_unresolvable_references_fail(self):
        _resources, index = bundle_resources(load_bundle('a'))
        cases = {
            'urn:uuid outside its bundle': (f'urn:uuid:{PATIENT_A}', None, 'cannot be resolved'),
            'urn:uuid of another bundle': (f'urn:uuid:{PATIENT_B}', index, 'cannot be resolved'),
            'points to an Encounter': (f'urn:uuid:{PATIENT_A_IMP}', index, f'resolves to Encounter/{PATIENT_A_IMP}'),
            'conditional reference': ('Patient?identifier=x|1', None, 'cannot be resolved'),
            'wrong type': (f'Encounter/{PATIENT_A_IMP}', None, 'cannot be resolved'),
        }
        for label, (reference, idx, message) in cases.items():
            with self.subTest(label), self.assertRaisesRegex(FhirMappingError, message):
                resolve_reference(reference, 'Patient', idx)

    def test_invalid_bundles_fail(self):
        with self.assertRaisesRegex(FhirMappingError, 'expected a FHIR Bundle'):
            bundle_resources(fixture_resource(PATIENT_A))
        with self.assertRaisesRegex(FhirMappingError, r'entry\[0\] has no resource'):
            bundle_resources({'resourceType': 'Bundle', 'entry': [{'fullUrl': 'urn:uuid:x'}]})
