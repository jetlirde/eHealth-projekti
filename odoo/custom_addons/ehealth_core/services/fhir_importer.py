"""Import FHIR R4 resources idempotently by resource type and FHIR ID.

fhir_mapping parses the resources. The importer resolves references and writes
with the caller's permissions, leaving commit and rollback to the caller.
"""
from collections import Counter

from odoo.fields import Command

from .fhir_mapping import (
    FhirMappingError,
    bundle_resources,
    parse_condition,
    parse_encounter,
    parse_medication,
    parse_medication_request,
    parse_observation,
    parse_patient,
    resolve_reference,
    source_timing,
)

# Import patients before encounters and conditions before orders that reference them.
# Referenced Medication resources come directly from the same bundle.
SUPPORTED_TYPES = ('Patient', 'Encounter', 'Condition', 'Observation', 'MedicationRequest')

MODELS = {
    'Patient': 'ehealth.patient',
    'Encounter': 'ehealth.encounter',
    'Condition': 'ehealth.condition',
    'Observation': 'ehealth.observation',
    'MedicationRequest': 'ehealth.medication.request',
}


class FhirImporter:

    def __init__(self, env):
        self.env = env

    def import_patient(self, resource):
        """Create or update a patient and return (record, outcome)."""
        return self._upsert('ehealth.patient', parse_patient(resource), resource)

    def import_encounter(self, resource, index=None):
        """Link the encounter to an imported patient and return (record, outcome).

        Use the bundle index to resolve urn:uuid references.
        """
        values = parse_encounter(resource)
        source = ('Encounter', values['fhir_id'])
        values['patient_id'] = self._find(source, 'subject', values.pop('patient_reference'), 'Patient', index).id
        return self._upsert('ehealth.encounter', values, resource)

    def import_condition(self, resource, index=None):
        """Link the condition to existing records and return (record, outcome)."""
        values = parse_condition(resource)
        self._link_subject_and_encounter('Condition', values, index)
        return self._upsert('ehealth.condition', values, resource)

    def import_observation(self, resource, index=None):
        """Import the observation and its components and return (record, outcome)."""
        values = parse_observation(resource)
        self._link_subject_and_encounter('Observation', values, index)
        return self._upsert('ehealth.observation', values, resource)

    def import_medication_request(self, resource, index=None, medications=None):
        """Import a medication order and return (record, outcome).

        Resolve the patient, encounter and reason condition against imported records.
        Resolve medicationReference only within the enclosing bundle.
        """
        values = parse_medication_request(resource)
        source = ('MedicationRequest', values['fhir_id'])
        patient = self._link_subject_and_encounter('MedicationRequest', values, index)

        reference = values.pop('medication_reference')
        medication = None
        if reference:
            try:
                medication_id = resolve_reference(reference, 'Medication', index)
            except FhirMappingError as exc:
                raise FhirMappingError(f'medicationReference: {exc}', *source) from None
            medication = (medications or {}).get(medication_id)
            if medication is None:
                raise FhirMappingError(
                    f'medicationReference Medication/{medication_id} is not in the bundle', *source)
            values.update(parse_medication(medication))

        reason = values.pop('reason_condition_reference')
        values['reason_condition_id'] = reason and self._find(
            source, 'reasonReference', reason, 'Condition', index, patient).id
        return self._upsert('ehealth.medication.request', values, resource, medication)

    def import_bundle(self, bundle):
        """Import supported resources in dependency order and count outcomes by type.

        Count a Medication as resolved when a request stores its code.
        Count remaining unsupported entries as skipped.
        """
        resources, index = bundle_resources(bundle)
        medications = {r.get('id'): r for r in resources if r['resourceType'] == 'Medication'}
        importers = {
            'Patient': self.import_patient,
            'Encounter': lambda resource: self.import_encounter(resource, index),
            'Condition': lambda resource: self.import_condition(resource, index),
            'Observation': lambda resource: self.import_observation(resource, index),
            'MedicationRequest': lambda resource: self.import_medication_request(resource, index, medications),
        }
        stats = Counter()
        resolved_medications = set()
        for resource_type in SUPPORTED_TYPES:
            for resource in resources:
                if resource['resourceType'] == resource_type:
                    record, outcome = importers[resource_type](resource)
                    stats[f'{resource_type} {outcome}'] += 1
                    if resource_type == 'MedicationRequest' and record.medication_fhir_id:
                        resolved_medications.add(record.medication_fhir_id)
        for resource in resources:
            if resource['resourceType'] == 'Medication' and resource.get('id') in resolved_medications:
                stats['Medication resolved'] += 1
            elif resource['resourceType'] not in SUPPORTED_TYPES:
                stats[f'{resource["resourceType"]} skipped'] += 1
        return stats

    def _link_subject_and_encounter(self, resource_type, values, index):
        """Replace clinical references with record IDs and return the patient."""
        source = (resource_type, values['fhir_id'])
        patient = self._find(source, 'subject', values.pop('patient_reference'), 'Patient', index)
        values['patient_id'] = patient.id
        reference = values.pop('encounter_reference')
        values['encounter_id'] = reference and self._find(source, 'encounter', reference, 'Encounter', index, patient).id
        return patient

    def _find(self, source, element, reference, target_type, index, patient=None):
        """Resolve a reference and verify patient ownership when a patient is supplied."""
        try:
            target_id = resolve_reference(reference, target_type, index)
        except FhirMappingError as exc:
            raise FhirMappingError(f'{element}: {exc}', *source) from None
        record = self.env[MODELS[target_type]].search([('fhir_id', '=', target_id)], limit=1)
        if not record:
            raise FhirMappingError(f'{element} {target_type}/{target_id} has not been imported', *source)
        if patient is not None and record.patient_id != patient:
            raise FhirMappingError(f'{element} {target_type}/{target_id} belongs to another patient', *source)
        return record

    def _upsert(self, model_name, values, resource, medication=None):
        """Create the resource or update changed fields by FHIR ID.

        Replace changed one2many lines as a set because they lack independent FHIR IDs.
        """
        model = self.env[model_name]
        values.update(source_timing(resource, medication))
        values = {name: _field_value(value) for name, value in values.items()}
        record = model.search([('fhir_id', '=', values['fhir_id'])], limit=1)
        if not record:
            return model.create(_commands(model, values)), 'created'
        changes = {name: value for name, value in values.items() if _differs(record, name, value)}
        if not changes:
            return record, 'unchanged'
        record.write(_commands(model, changes))
        return record, 'updated'


def _field_value(value):
    """Convert None to False for the ORM, including nested one2many values."""
    if isinstance(value, list):
        return [{name: _field_value(v) for name, v in line.items()} for line in value]
    return False if value is None else value


def _differs(record, name, value):
    field = record._fields[name]
    if field.type == 'many2one':
        return record[name].id != value
    if field.type == 'one2many':
        lines = record[name]
        return len(lines) != len(value) or any(
            line[key] != new for line, line_values in zip(lines, value) for key, new in line_values.items())
    return record[name] != value


def _commands(model, values):
    """Convert one2many lists to ORM commands that replace existing lines."""
    return {
        name: [Command.clear(), *map(Command.create, value)] if model._fields[name].type == 'one2many' else value
        for name, value in values.items()
    }
