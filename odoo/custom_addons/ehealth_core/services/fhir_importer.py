"""Create or update eHealth records from FHIR R4 JSON.

Parsing is delegated to fhir_mapping; this module only resolves references against the database
and writes records. Imports are idempotent: a resource is matched to its record by FHIR resource
id, so importing it again updates that record (or leaves it untouched) instead of creating a
duplicate. The importer runs with the caller's access rights, and it does not commit: a failing
resource raises and leaves the transaction to the caller.

This is not a FHIR server. Bundles are read for the entries of SUPPORTED_TYPES, and for the
Medication entries that their MedicationRequests reference. All other entries are counted as skipped.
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

# Also the bundle import order: each type only references types listed before it.
#   Encounter.subject                          -> Patient
#   Condition, Observation .subject/.encounter -> Patient, Encounter
#   MedicationRequest .reasonReference         -> Condition (plus .subject, .encounter)
#   MedicationRequest .medicationReference     -> Medication, read from the same bundle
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
        """Create or update the ehealth.patient of a FHIR Patient. Return (record, outcome)."""
        return self._upsert('ehealth.patient', parse_patient(resource), resource)

    def import_encounter(self, resource, index=None):
        """Create or update the ehealth.encounter of a FHIR Encounter. Return (record, outcome).

        Encounter.subject must point to a Patient that is already imported. index is the reference
        index of the enclosing bundle (fhir_mapping.bundle_resources), needed for urn:uuid
        references.
        """
        values = parse_encounter(resource)
        source = ('Encounter', values['fhir_id'])
        values['patient_id'] = self._find(source, 'subject', values.pop('patient_reference'), 'Patient', index).id
        return self._upsert('ehealth.encounter', values, resource)

    def import_condition(self, resource, index=None):
        """Create or update the ehealth.condition of a FHIR Condition. Return (record, outcome).

        Its subject (and encounter, if given) must already be imported; see import_encounter for index.
        """
        values = parse_condition(resource)
        self._link_subject_and_encounter('Condition', values, index)
        return self._upsert('ehealth.condition', values, resource)

    def import_observation(self, resource, index=None):
        """Create or update the ehealth.observation of a FHIR Observation, with its components.

        Return (record, outcome). Its subject (and encounter, if given) must already be imported.
        """
        values = parse_observation(resource)
        self._link_subject_and_encounter('Observation', values, index)
        return self._upsert('ehealth.observation', values, resource)

    def import_medication_request(self, resource, index=None, medications=None):
        """Create or update the ehealth.medication.request of a FHIR MedicationRequest.

        Return (record, outcome). Its subject, encounter and reasonReference Condition must already be
        imported. medications maps ids to the Medication resources of the enclosing bundle: a
        medicationReference is resolved against it, so such a request can only be imported with its
        bundle.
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
        """Import the supported entries of a bundle in the order of SUPPORTED_TYPES, whatever their order in the bundle.

        Return a Counter of outcomes, e.g. {'Patient created': 1, 'Observation unchanged': 12,
        'Medication resolved': 1, 'MedicationAdministration skipped': 1}. A Medication is "resolved"
        when its code was stored on the MedicationRequest that references it.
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
        """Replace the subject and encounter references in values by record ids. Return the patient."""
        source = (resource_type, values['fhir_id'])
        patient = self._find(source, 'subject', values.pop('patient_reference'), 'Patient', index)
        values['patient_id'] = patient.id
        reference = values.pop('encounter_reference')
        values['encounter_id'] = reference and self._find(source, 'encounter', reference, 'Encounter', index, patient).id
        return patient

    def _find(self, source, element, reference, target_type, index, patient=None):
        """The imported record that reference, in element of the resource source = (type, id), points to.

        With patient given, the record must also belong to that patient.
        """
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
        """Create the record of values['fhir_id'], or write the fields that differ from it.

        One2many values are lists of line values. Lines have no FHIR id of their own, so if any line
        differs, all lines are replaced.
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
    """Mapper value -> ORM value: None becomes False, also inside one2many line values."""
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
    """values, with each one2many list turned into commands that replace the current lines."""
    return {
        name: [Command.clear(), *map(Command.create, value)] if model._fields[name].type == 'one2many' else value
        for name, value in values.items()
    }
