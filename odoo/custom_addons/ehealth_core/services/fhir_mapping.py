"""Map supported Synthea FHIR R4 elements to Odoo values without database access.

Absent optional elements map to None. Missing required data, malformed values
and unsupported choices raise FhirMappingError. See fhir_importer.py
for persistence and docs/thesis_phase2_odoo_validation.md for timing rules.
"""
import re
from datetime import date, datetime, timezone

SNOMED = 'http://snomed.info/sct'
LOINC = 'http://loinc.org'
RXNORM = 'http://www.nlm.nih.gov/research/umls/rxnorm'
V3_ACT_CODE = 'http://terminology.hl7.org/CodeSystem/v3-ActCode'
OBSERVATION_CATEGORY_SYSTEM = 'http://terminology.hl7.org/CodeSystem/observation-category'
CONDITION_CLINICAL_SYSTEM = 'http://terminology.hl7.org/CodeSystem/condition-clinical'
CONDITION_VERIFICATION_SYSTEM = 'http://terminology.hl7.org/CodeSystem/condition-ver-status'
MEDICATION_REQUEST_CATEGORY_SYSTEM = 'http://terminology.hl7.org/CodeSystem/medicationrequest-category'

# FHIR R4 "id" datatype (https://hl7.org/fhir/R4/datatypes.html#id). Synthea uses UUIDs.
FHIR_ID_RE = re.compile(r'[A-Za-z0-9\-.]{1,64}')
# Reject partial dates because Odoo Date requires a complete calendar date.
FHIR_DATE_RE = re.compile(r'\d{4}-\d{2}-\d{2}')
# Require a time and zone to compare admission and discharge instants unambiguously.
FHIR_INSTANT_RE = re.compile(r'\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d{1,9})?(Z|[+-]\d{2}:\d{2})')

# Share value sets with Odoo selections to keep validation consistent.
# Patient.gender, required binding AdministrativeGender. Synthea only uses male/female.
ADMINISTRATIVE_GENDER = {
    'male': 'Male',
    'female': 'Female',
    'other': 'Other',
    'unknown': 'Unknown',
}
# Encounter.status, required binding EncounterStatus. Synthea always exports "finished".
ENCOUNTER_STATUS = {
    'planned': 'Planned',
    'arrived': 'Arrived',
    'triaged': 'Triaged',
    'in-progress': 'In Progress',
    'onleave': 'On Leave',
    'finished': 'Finished',
    'cancelled': 'Cancelled',
    'entered-in-error': 'Entered in Error',
    'unknown': 'Unknown',
}
# Synthea uses v3-ActCode IMP for both acute and skilled nursing stays.
ENCOUNTER_CLASS = {
    'AMB': 'Ambulatory (AMB)',
    'EMER': 'Emergency (EMER)',
    'IMP': 'Inpatient (IMP)',
    'VR': 'Virtual (VR)',
    'HH': 'Home health (HH)',
}
# Observation.status, required binding ObservationStatus. Synthea always exports "final".
OBSERVATION_STATUS = {
    'registered': 'Registered',
    'preliminary': 'Preliminary',
    'final': 'Final',
    'amended': 'Amended',
    'corrected': 'Corrected',
    'cancelled': 'Cancelled',
    'entered-in-error': 'Entered in Error',
    'unknown': 'Unknown',
}
# Observation.category, CodeSystem observation-category. Synthea uses every code except "activity".
OBSERVATION_CATEGORY = {
    'social-history': 'Social History',
    'vital-signs': 'Vital Signs',
    'imaging': 'Imaging',
    'laboratory': 'Laboratory',
    'procedure': 'Procedure',
    'survey': 'Survey',
    'exam': 'Exam',
    'therapy': 'Therapy',
    'activity': 'Activity',
}
# Accept only the Observation.value[x] variants exported by Synthea.
OBSERVATION_VALUE_TYPE = {
    'quantity': 'Quantity',
    'codeable_concept': 'Coded',
    'string': 'Text',
}
_OBSERVATION_VALUE_ELEMENTS = {
    'valueQuantity': 'quantity',
    'valueCodeableConcept': 'codeable_concept',
    'valueString': 'string',
}
# Condition.clinicalStatus, required binding condition-clinical. Synthea: active, resolved.
CONDITION_CLINICAL_STATUS = {
    'active': 'Active',
    'recurrence': 'Recurrence',
    'relapse': 'Relapse',
    'inactive': 'Inactive',
    'remission': 'Remission',
    'resolved': 'Resolved',
}
# Condition.verificationStatus, required binding condition-ver-status. Synthea always exports "confirmed".
CONDITION_VERIFICATION_STATUS = {
    'unconfirmed': 'Unconfirmed',
    'provisional': 'Provisional',
    'differential': 'Differential',
    'confirmed': 'Confirmed',
    'refuted': 'Refuted',
    'entered-in-error': 'Entered in Error',
}
# MedicationRequest.status, required binding medicationrequest-status. Synthea: completed, active.
MEDICATION_REQUEST_STATUS = {
    'active': 'Active',
    'on-hold': 'On Hold',
    'cancelled': 'Cancelled',
    'completed': 'Completed',
    'entered-in-error': 'Entered in Error',
    'stopped': 'Stopped',
    'draft': 'Draft',
    'unknown': 'Unknown',
}
# MedicationRequest.intent, required binding medicationrequest-intent. Synthea always exports "order".
MEDICATION_REQUEST_INTENT = {
    'proposal': 'Proposal',
    'plan': 'Plan',
    'order': 'Order',
    'original-order': 'Original Order',
    'reflex-order': 'Reflex Order',
    'filler-order': 'Filler Order',
    'instance-order': 'Instance Order',
    'option': 'Option',
}
# MedicationRequest.category, CodeSystem medicationrequest-category. Synthea: community, outpatient, inpatient.
MEDICATION_REQUEST_CATEGORY = {
    'inpatient': 'Inpatient',
    'outpatient': 'Outpatient',
    'community': 'Community',
    'discharge': 'Discharge',
}


class FhirMappingError(ValueError):
    """A FHIR resource cannot be mapped: a needed element is missing, malformed or unresolvable."""

    def __init__(self, message, resource_type=None, resource_id=None):
        self.resource_type = resource_type
        self.resource_id = resource_id
        if resource_type:
            message = f'{resource_type}/{resource_id or "<no id>"}: {message}'
        super().__init__(message)


def parse_patient(resource):
    """Return ehealth.patient values for a FHIR R4 Patient resource."""
    fhir_id = _check_resource(resource, 'Patient')
    fail = _failer('Patient', fhir_id)

    given_name, family_name = _official_name(resource, fail)

    gender = resource.get('gender')
    if gender is not None and gender not in ADMINISTRATIVE_GENDER:
        fail(f'gender {gender!r} is not an AdministrativeGender code')

    # deceasedBoolean alone cannot supply the required time of death.
    if resource.get('deceasedBoolean') is True:
        fail('deceasedBoolean=true without a date is not supported, deceasedDateTime is required')
    if resource.get('deceasedBoolean') not in (None, False):
        fail('deceasedBoolean must be a boolean')

    return {
        'fhir_id': fhir_id,
        'given_name': given_name,
        'family_name': family_name,
        'gender': gender,
        'birth_date': _parse_date(resource.get('birthDate'), 'birthDate', fail),
        'deceased_datetime': _parse_instant(resource.get('deceasedDateTime'), 'deceasedDateTime', fail),
    }


def parse_encounter(resource):
    """Map an encounter and leave patient_reference for the importer to resolve."""
    fhir_id = _check_resource(resource, 'Encounter')
    fail = _failer('Encounter', fhir_id)

    status = resource.get('status')
    if status is None:
        fail('status is missing')
    if status not in ENCOUNTER_STATUS:
        fail(f'status {status!r} is not an EncounterStatus code')

    cls = resource.get('class')
    if cls is None:
        fail('class is missing')
    if not isinstance(cls, dict):
        # R5 changed class to a list of CodeableConcepts; this mapper reads R4 only.
        fail('class must be a single Coding (FHIR R4)')
    if cls.get('system') != V3_ACT_CODE:
        fail(f'class.system must be {V3_ACT_CODE}, got {cls.get("system")!r}')
    if cls.get('code') not in ENCOUNTER_CLASS:
        fail(f'class.code {cls.get("code")!r} is not a supported encounter class '
             f'({", ".join(ENCOUNTER_CLASS)})')

    subject = resource.get('subject')
    if subject is None:
        fail('subject is missing')
    if not isinstance(subject, dict) or not isinstance(subject.get('reference'), str) or not subject['reference']:
        fail('subject.reference is missing')

    period = resource.get('period')
    if period is None:
        fail('period is missing')
    if not isinstance(period, dict):
        fail('period must be an object')
    if period.get('start') is None:
        fail('period.start (admission) is missing')
    start = _parse_instant(period['start'], 'period.start', fail)
    end = _parse_instant(period.get('end'), 'period.end', fail)
    if end is not None and (end, _fraction(period['end'])) < (start, _fraction(period['start'])):
        fail(f'period.end {period["end"]} is before period.start {period["start"]}')

    type_code, type_display = _first_snomed_coding(resource.get('type'), 'type', fail)
    reason_code, reason_display = _first_snomed_coding(resource.get('reasonCode'), 'reasonCode', fail)

    return {
        'fhir_id': fhir_id,
        'patient_reference': subject['reference'],
        'status': status,
        'encounter_class': cls['code'],
        'type_code': type_code,
        'type_display': type_display,
        'reason_code': reason_code,
        'reason_display': reason_display,
        'period_start': start,
        'period_end': end,
    }


def parse_condition(resource):
    """Map a condition and leave patient and encounter references unresolved.

    Synthea exports clinicalStatus and abatementDateTime at simulation end.
    """
    fhir_id = _check_resource(resource, 'Condition')
    fail = _failer('Condition', fhir_id)

    code_system, code, code_display = _preferred_coding(resource.get('code'), SNOMED, 'code', fail)

    if _choice(resource, 'onset', ('onsetDateTime',), fail) is None:
        fail('onsetDateTime is missing')
    onset = _parse_instant(resource['onsetDateTime'], 'onsetDateTime', fail)
    abatement = None
    if _choice(resource, 'abatement', ('abatementDateTime',), fail):
        abatement = _parse_instant(resource['abatementDateTime'], 'abatementDateTime', fail)
        if (abatement, _fraction(resource['abatementDateTime'])) < (onset, _fraction(resource['onsetDateTime'])):
            fail(f'abatementDateTime {resource["abatementDateTime"]} is before onsetDateTime '
                 f'{resource["onsetDateTime"]}')

    return {
        'fhir_id': fhir_id,
        'patient_reference': _reference(resource, 'subject', fail, required=True),
        'encounter_reference': _reference(resource, 'encounter', fail),
        'clinical_status': _status_concept(resource.get('clinicalStatus'), CONDITION_CLINICAL_SYSTEM,
                                           CONDITION_CLINICAL_STATUS, 'clinicalStatus', fail),
        'verification_status': _status_concept(resource.get('verificationStatus'), CONDITION_VERIFICATION_SYSTEM,
                                               CONDITION_VERIFICATION_STATUS, 'verificationStatus', fail),
        'code_system': code_system,
        'code': code,
        'code_display': code_display,
        'onset_datetime': onset,
        'recorded_datetime': _parse_instant(resource.get('recordedDate'), 'recordedDate', fail),
        'abatement_datetime': abatement,
    }


def parse_observation(resource):
    """Map an observation, preserving component order and unresolved references."""
    fhir_id = _check_resource(resource, 'Observation')
    fail = _failer('Observation', fhir_id)

    status = _required_code(resource, 'status', OBSERVATION_STATUS, 'an ObservationStatus code', fail)
    code_system, code, code_display = _preferred_coding(resource.get('code'), LOINC, 'code', fail)

    # Effective time places the event. The separate issue time establishes availability.
    if _choice(resource, 'effective', ('effectiveDateTime',), fail) is None:
        fail('effectiveDateTime is missing')

    components = resource.get('component')
    if components is not None and (
            not isinstance(components, list) or not all(isinstance(c, dict) for c in components)):
        fail('component must be a list of objects')
    component_values = []
    for position, component in enumerate(components or []):
        path = f'component[{position}].'
        c_system, c_code, c_display = _preferred_coding(component.get('code'), LOINC, f'{path}code', fail)
        component_values.append({
            'sequence': position,
            'code_system': c_system,
            'code': c_code,
            'code_display': c_display,
            **_observation_value(component, path, fail),
        })

    return {
        'fhir_id': fhir_id,
        'patient_reference': _reference(resource, 'subject', fail, required=True),
        'encounter_reference': _reference(resource, 'encounter', fail),
        'status': status,
        'category': _system_code(resource.get('category'), OBSERVATION_CATEGORY_SYSTEM, OBSERVATION_CATEGORY,
                                 'category', fail),
        'code_system': code_system,
        'code': code,
        'code_display': code_display,
        'effective_datetime': _parse_instant(resource['effectiveDateTime'], 'effectiveDateTime', fail),
        'issued_datetime': _parse_instant(resource.get('issued'), 'issued', fail),
        **_observation_value(resource, '', fail),
        'component_ids': component_values,
    }


def parse_medication_request(resource):
    """Map a medication order, preserving subject, encounter and reason references.

    Read inline codes directly. The importer resolves medicationReference against
    the bundle. Synthea supplies neither an end date nor a dispense period.
    """
    fhir_id = _check_resource(resource, 'MedicationRequest')
    fail = _failer('MedicationRequest', fhir_id)

    status = _required_code(resource, 'status', MEDICATION_REQUEST_STATUS, 'a medicationrequest-status code', fail)
    intent = _required_code(resource, 'intent', MEDICATION_REQUEST_INTENT, 'a medicationrequest-intent code', fail)

    medication = {'medication_fhir_id': None, 'medication_code_system': None, 'medication_code': None,
                  'medication_display': None}
    medication_reference = None
    element = _choice(resource, 'medication', ('medicationCodeableConcept', 'medicationReference'), fail)
    if element is None:
        fail('medication[x] is missing')
    if element == 'medicationCodeableConcept':
        system, code, display = _preferred_coding(resource[element], RXNORM, element, fail)
        medication.update(medication_code_system=system, medication_code=code, medication_display=display)
    else:
        medication_reference = _reference(resource, element, fail, required=True)

    # Only authoredOn places the order relative to discharge in Synthea.
    if resource.get('authoredOn') is None:
        fail('authoredOn is missing')

    reasons = resource.get('reasonReference')
    if reasons is not None and (not isinstance(reasons, list) or not all(isinstance(r, dict) for r in reasons)):
        fail('reasonReference must be a list of References')
    if reasons and len(reasons) > 1:
        fail('more than one reasonReference is not supported (Synthea exports at most one)')
    reason_reference = None
    if reasons:
        reason_reference = reasons[0].get('reference')
        if not isinstance(reason_reference, str) or not reason_reference:
            fail('reasonReference.reference is missing')
    reason_code, reason_display = _first_snomed_coding(resource.get('reasonCode'), 'reasonCode', fail)

    return {
        'fhir_id': fhir_id,
        'patient_reference': _reference(resource, 'subject', fail, required=True),
        'encounter_reference': _reference(resource, 'encounter', fail),
        'medication_reference': medication_reference,
        'reason_condition_reference': reason_reference,
        'status': status,
        'intent': intent,
        'category': _system_code(resource.get('category'), MEDICATION_REQUEST_CATEGORY_SYSTEM,
                                 MEDICATION_REQUEST_CATEGORY, 'category', fail),
        **medication,
        'authored_on': _parse_instant(resource['authoredOn'], 'authoredOn', fail),
        'reason_code': reason_code,
        'reason_display': reason_display,
    }


def parse_medication(resource):
    """Map the referenced Medication's RxNorm code onto its order.

    The importer stores no separate Medication record.
    """
    fhir_id = _check_resource(resource, 'Medication')
    fail = _failer('Medication', fhir_id)
    system, code, display = _preferred_coding(resource.get('code'), RXNORM, 'code', fail)
    return {
        'medication_fhir_id': fhir_id,
        'medication_code_system': system,
        'medication_code': code,
        'medication_display': display,
    }


def bundle_resources(bundle):
    """Return bundle resources and index (type, ID) pairs by fullUrl and relative Type/id."""
    if not isinstance(bundle, dict) or bundle.get('resourceType') != 'Bundle':
        raise FhirMappingError('expected a FHIR Bundle')
    entries = bundle.get('entry') or []
    if not isinstance(entries, list):
        raise FhirMappingError('Bundle.entry must be a list')
    resources, index = [], {}
    for position, entry in enumerate(entries):
        resource = entry.get('resource') if isinstance(entry, dict) else None
        if not isinstance(resource, dict) or not resource.get('resourceType'):
            raise FhirMappingError(f'Bundle.entry[{position}] has no resource with a resourceType')
        resources.append(resource)
        rtype, rid = resource['resourceType'], resource.get('id')
        if not rid:
            continue  # The resource parser checks required IDs.
        if entry.get('fullUrl'):
            index[entry['fullUrl']] = (rtype, rid)
        index[f'{rtype}/{rid}'] = (rtype, rid)
    return resources, index


def resolve_reference(reference, expected_type, index=None):
    """Resolve a reference to an ID of the expected type.

    Outside the bundle index, accept only relative Type/id references.
    """
    if index and reference in index:
        rtype, rid = index[reference]
        if rtype != expected_type:
            raise FhirMappingError(f'reference {reference!r} resolves to {rtype}/{rid}, expected a {expected_type}')
        return rid
    match = re.fullmatch(rf'{expected_type}/({FHIR_ID_RE.pattern})', reference or '')
    if match:
        return match.group(1)
    raise FhirMappingError(f'reference {reference!r} cannot be resolved to a {expected_type}')


def _check_resource(resource, expected_type):
    if not isinstance(resource, dict):
        raise FhirMappingError(f'expected a FHIR {expected_type} resource (JSON object)')
    if resource.get('resourceType') != expected_type:
        raise FhirMappingError(f'expected resourceType {expected_type!r}, got {resource.get("resourceType")!r}')
    fhir_id = resource.get('id')
    if not fhir_id:
        raise FhirMappingError('id is missing', expected_type)
    if not isinstance(fhir_id, str) or not FHIR_ID_RE.fullmatch(fhir_id):
        raise FhirMappingError(f'id {fhir_id!r} is not a valid FHIR id', expected_type)
    return fhir_id


def _failer(resource_type, resource_id):
    def fail(message):
        raise FhirMappingError(message, resource_type, resource_id)
    return fail


def _official_name(resource, fail):
    """Return given and family names from the official name or the first name available."""
    names = resource.get('name')
    if names is None:
        return None, None
    if not isinstance(names, list) or not all(isinstance(name, dict) for name in names):
        fail('name must be a list of HumanName objects')
    name = next((n for n in names if n.get('use') == 'official'), names[0] if names else None)
    if name is None:
        return None, None
    given = name.get('given') or []
    if not isinstance(given, list) or not all(isinstance(part, str) for part in given):
        fail('name.given must be a list of strings')
    family = name.get('family')
    if family is not None and not isinstance(family, str):
        fail('name.family must be a string')
    return ' '.join(given) or None, family or None


def _first_snomed_coding(concepts, path, fail):
    """Use the first SNOMED CT code and display, as in scripts/analyze_synthea_fhir.py."""
    if concepts is None:
        return None, None
    if not isinstance(concepts, list) or not all(isinstance(c, dict) for c in concepts):
        fail(f'{path} must be a list of CodeableConcepts')
    for concept in concepts:
        for coding in concept.get('coding') or []:
            if isinstance(coding, dict) and coding.get('system') == SNOMED:
                if not coding.get('code'):
                    fail(f'{path} has a SNOMED CT coding without a code')
                return coding['code'], coding.get('display')
    return None, None


def _preferred_coding(concept, preferred_system, path, fail):
    """Return the first preferred coding or fall back to the first coding.

    Require a system and code for every entry to support comparisons across records.
    """
    if concept is None:
        fail(f'{path} is missing')
    if not isinstance(concept, dict):
        fail(f'{path} must be a CodeableConcept')
    codings = concept.get('coding')
    if not isinstance(codings, list) or not codings:
        fail(f'{path} has no coding')
    for coding in codings:
        if not isinstance(coding, dict) or not coding.get('system') or not coding.get('code'):
            fail(f'{path} has a coding without system or code')
    coding = next((c for c in codings if c['system'] == preferred_system), codings[0])
    return coding['system'], coding['code'], coding.get('display')


def _system_code(concepts, system, value_set, path, fail):
    """Code of the first coding from system in a list of CodeableConcepts (e.g. category), else None."""
    if concepts is None:
        return None
    if not isinstance(concepts, list) or not all(isinstance(c, dict) for c in concepts):
        fail(f'{path} must be a list of CodeableConcepts')
    for concept in concepts:
        for coding in concept.get('coding') or []:
            if isinstance(coding, dict) and coding.get('system') == system:
                if coding.get('code') not in value_set:
                    fail(f'{path} code {coding.get("code")!r} is not in {system}')
                return coding['code']
    return None


def _status_concept(concept, system, value_set, path, fail):
    """Code of a CodeableConcept with a required binding (Condition.clinicalStatus), or None if absent."""
    if concept is None:
        return None
    if not isinstance(concept, dict):
        fail(f'{path} must be a CodeableConcept')
    code = _system_code([concept], system, value_set, path, fail)
    if code is None:
        fail(f'{path} has no {system} coding')
    return code


def _required_code(resource, element, value_set, label, fail):
    value = resource.get(element)
    if value is None:
        fail(f'{element} is missing')
    if value not in value_set:
        fail(f'{element} {value!r} is not {label}')
    return value


def _reference(resource, element, fail, required=False):
    """The literal reference string of a Reference element, or None if it is absent and optional."""
    value = resource.get(element)
    if value is None:
        if required:
            fail(f'{element} is missing')
        return None
    if not isinstance(value, dict) or not isinstance(value.get('reference'), str) or not value['reference']:
        fail(f'{element}.reference is missing')
    return value['reference']


def _choice(element, prefix, supported, fail, path=''):
    """Return the single supported choice key or None. Reject unsupported variants."""
    names = [name for name, value in element.items()
             if value is not None and name.startswith(prefix) and name[len(prefix):][:1].isupper()]
    if len(names) > 1:
        fail(f'{path}{prefix}[x] has more than one form: {", ".join(names)}')
    if names and names[0] not in supported:
        fail(f'{path}{names[0]} is not supported (only {", ".join(supported)})')
    return names[0] if names else None


def _observation_value(element, path, fail):
    """value_* values of an Observation or of one of its components. All None if it has no value[x]."""
    values = dict.fromkeys(('value_type', 'value_quantity', 'value_unit', 'value_code_system', 'value_code',
                            'value_display', 'value_string'))
    name = _choice(element, 'value', tuple(_OBSERVATION_VALUE_ELEMENTS), fail, path)
    if name is None:
        return values
    value = element[name]
    values['value_type'] = _OBSERVATION_VALUE_ELEMENTS[name]
    if name == 'valueQuantity':
        if not isinstance(value, dict):
            fail(f'{path}valueQuantity must be an object')
        number = value.get('value')
        if isinstance(number, bool) or not isinstance(number, (int, float)):
            fail(f'{path}valueQuantity.value must be a number')
        if value.get('comparator') is not None:
            # "<5" stored as 5 would be a different result.
            fail(f'{path}valueQuantity.comparator is not supported')
        unit = value.get('unit')
        if unit is not None and not isinstance(unit, str):
            fail(f'{path}valueQuantity.unit must be a string')
        values.update(value_quantity=float(number), value_unit=unit)
    elif name == 'valueCodeableConcept':
        system, code, display = _preferred_coding(value, None, f'{path}valueCodeableConcept', fail)
        values.update(value_code_system=system, value_code=code, value_display=display)
    else:
        if not isinstance(value, str) or not value:
            fail(f'{path}valueString must be a non-empty string')
        values['value_string'] = value
    return values


def _parse_date(value, path, fail):
    if value is None:
        return None
    if not isinstance(value, str) or not FHIR_DATE_RE.fullmatch(value):
        fail(f'{path} {value!r} is not a full date (YYYY-MM-DD)')
    try:
        return date.fromisoformat(value)
    except ValueError:
        fail(f'{path} {value!r} is not a valid date')


def _fraction(value):
    """Integer nanoseconds within the second, including precision beyond Python datetime."""
    digits = FHIR_INSTANT_RE.fullmatch(value).group(1) if value else None
    return int(digits[1:].ljust(9, '0')) if digits else 0


_TIMESTAMP_KEYS = {
    'Patient': {'deceased_datetime': 'deceasedDateTime'},
    'Encounter': {'period_start': 'start', 'period_end': 'end'},
    'Condition': {'onset_datetime': 'onsetDateTime', 'recorded_datetime': 'recordedDate',
                  'abatement_datetime': 'abatementDateTime'},
    'Observation': {'effective_datetime': 'effectiveDateTime', 'issued_datetime': 'issued'},
    'MedicationRequest': {'authored_on': 'authoredOn'},
}


def source_timing(resource, medication=None):
    """Companion fields for validated timestamps. Clear old precision and version on reimport."""
    kind = resource['resourceType']
    data = resource['period'] if kind == 'Encounter' else resource
    versions = []
    for source in (resource, medication):
        if source is None:
            continue
        fail = _failer(source['resourceType'], source['id'])
        meta = source.get('meta', {})
        if not isinstance(meta, dict):
            fail('meta must be an object')
        stamp = meta.get('lastUpdated')
        if stamp is not None:
            versions.append((_parse_instant(stamp, 'meta.lastUpdated', fail), _fraction(stamp)))
    updated, ns = max(versions, default=(None, 0))
    fractions = {field: _fraction(data.get(key)) for field, key in _TIMESTAMP_KEYS[kind].items()}
    fractions['source_updated'] = ns
    return {'source_updated': updated, 'time_fractions': {k: v for k, v in fractions.items() if v} or None}


def _parse_instant(value, path, fail):
    """Normalize a zoned FHIR dateTime to naive UTC for Odoo.

    source_timing preserves subsecond precision for discharge cutoffs.
    """
    if value is None:
        return None
    if not isinstance(value, str) or not FHIR_INSTANT_RE.fullmatch(value):
        fail(f'{path} {value!r} is not a dateTime with time and timezone')
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        fail(f'{path} {value!r} is not a valid dateTime')
    return parsed.astimezone(timezone.utc).replace(tzinfo=None, microsecond=0)
