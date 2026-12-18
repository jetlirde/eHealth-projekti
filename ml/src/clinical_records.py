"""Read FHIR bundles or Odoo tables into the same UTC PatientRecord format.

The FHIR reader reuses the addon's mapper. The Odoo reader uses a read-only
psycopg2 connection. Both supply the episode and label rules in scripts/analyze_synthea_fhir.py.
"""
import configparser
import importlib.util
import json
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
FHIR_MAPPING_PATH = PROJECT_ROOT / 'odoo' / 'custom_addons' / 'ehealth_core' / 'services' / 'fhir_mapping.py'
DEFAULT_ODOO_CONFIG = PROJECT_ROOT / 'config' / 'odoo.conf'


def _load_fhir_mapping():
    """Load the standalone FHIR mapper without importing Odoo."""
    spec = importlib.util.spec_from_file_location('ehealth_fhir_mapping', FHIR_MAPPING_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


fhir_mapping = _load_fhir_mapping()


@dataclass(frozen=True)
class Patient:
    fhir_id: str
    gender: str | None
    birth_date: date | None
    deceased: datetime | None


@dataclass(frozen=True)
class Encounter:
    fhir_id: str
    encounter_class: str
    type_code: str | None
    type_display: str | None
    reason_code: str | None
    reason_display: str | None
    start: datetime
    end: datetime | None


@dataclass(frozen=True)
class Condition:
    fhir_id: str
    code_system: str
    code: str
    display: str | None
    onset: datetime
    recorded: datetime | None
    abatement: datetime | None
    clinical_status: str | None   # simulation-end status for audits only


@dataclass(frozen=True)
class Observation:
    fhir_id: str
    category: str | None
    code: str
    effective: datetime


@dataclass(frozen=True)
class Measurement:
    """A numeric value (valueQuantity) of an Observation or of one of its components."""
    observation_fhir_id: str
    code: str                     # LOINC code of the observation, or of the component
    display: str | None
    effective: datetime           # components inherit the observation time
    value: float
    unit: str | None


@dataclass(frozen=True)
class MedicationRequest:
    fhir_id: str
    code: str
    display: str | None
    category: str | None
    status: str | None            # simulation-end status for audits only
    authored_on: datetime


@dataclass
class PatientRecord:
    patient: Patient
    encounters: list = field(default_factory=list)
    conditions: list = field(default_factory=list)
    observations: list = field(default_factory=list)
    measurements: list = field(default_factory=list)
    medication_requests: list = field(default_factory=list)

    def sort(self):
        """Keep ordering deterministic across sources."""
        self.encounters.sort(key=lambda e: (e.start, e.fhir_id))
        self.conditions.sort(key=lambda c: (c.onset, c.fhir_id))
        self.observations.sort(key=lambda o: (o.effective, o.fhir_id))
        self.measurements.sort(key=lambda m: (m.effective, m.observation_fhir_id, m.code))
        self.medication_requests.sort(key=lambda m: (m.authored_on, m.fhir_id))
        return self


def utc(value):
    """Attach UTC to naive timestamps and preserve None."""
    return value.replace(tzinfo=timezone.utc) if value is not None else None


def read_fhir_bundle(path):
    """Read one Synthea bundle, returning None for bundles without a patient."""
    bundle = json.loads(Path(path).read_bytes())
    resources, index = fhir_mapping.bundle_resources(bundle)
    by_type = defaultdict(list)
    for resource in resources:
        by_type[resource['resourceType']].append(resource)
    if not by_type['Patient']:
        return None
    if len(by_type['Patient']) > 1:
        raise ValueError(f'{path}: a patient bundle must contain exactly one Patient')

    values = fhir_mapping.parse_patient(by_type['Patient'][0])
    record = PatientRecord(Patient(values['fhir_id'], values['gender'], values['birth_date'],
                                   utc(values['deceased_datetime'])))

    def check_subject(values, resource_type):
        if fhir_mapping.resolve_reference(values['patient_reference'], 'Patient', index) != record.patient.fhir_id:
            raise ValueError(f'{path}: {resource_type}/{values["fhir_id"]} belongs to another patient')

    for resource in by_type['Encounter']:
        values = fhir_mapping.parse_encounter(resource)
        check_subject(values, 'Encounter')
        record.encounters.append(Encounter(
            values['fhir_id'], values['encounter_class'], values['type_code'], values['type_display'],
            values['reason_code'], values['reason_display'], utc(values['period_start']), utc(values['period_end'])))
    for resource in by_type['Condition']:
        values = fhir_mapping.parse_condition(resource)
        check_subject(values, 'Condition')
        record.conditions.append(Condition(
            values['fhir_id'], values['code_system'], values['code'], values['code_display'], utc(values['onset_datetime']),
            utc(values['recorded_datetime']), utc(values['abatement_datetime']), values['clinical_status']))
    for resource in by_type['Observation']:
        values = fhir_mapping.parse_observation(resource)
        check_subject(values, 'Observation')
        effective = utc(values['effective_datetime'])
        record.observations.append(Observation(values['fhir_id'], values['category'], values['code'], effective))
        for item in [values, *values['component_ids']]:
            if item['value_type'] == 'quantity':
                record.measurements.append(Measurement(
                    values['fhir_id'], item['code'], item['code_display'], effective, item['value_quantity'],
                    item['value_unit']))
    medications = {resource['id']: resource for resource in by_type['Medication']}
    for resource in by_type['MedicationRequest']:
        values = fhir_mapping.parse_medication_request(resource)
        check_subject(values, 'MedicationRequest')
        if values['medication_reference']:
            medication_id = fhir_mapping.resolve_reference(values['medication_reference'], 'Medication', index)
            values.update(fhir_mapping.parse_medication(medications[medication_id]))
        record.medication_requests.append(MedicationRequest(
            values['fhir_id'], values['medication_code'], values['medication_display'], values['category'],
            values['status'], utc(values['authored_on'])))
    return record.sort()


def patient_bundle_files(fhir_dir):
    """List JSON bundles by name, including non-patient bundles."""
    return sorted(path for path in Path(fhir_dir).glob('*.json') if path.is_file())


def odoo_connection(config_path=DEFAULT_ODOO_CONFIG, database=None):
    """Open a read-only psycopg2 connection using the Odoo configuration."""
    import psycopg2  # noqa: PLC0415 - only needed for the Odoo reader

    parser = configparser.ConfigParser()
    if not parser.read(config_path):
        raise FileNotFoundError(config_path)
    options = parser['options']
    connection = psycopg2.connect(
        host=options.get('db_host') or None, port=options.get('db_port') or None, user=options.get('db_user'),
        password=options.get('db_password') or None, dbname=database or options.get('db_name'))
    connection.set_session(readonly=True)
    return connection


def iter_odoo_records(connection, patient_fhir_ids=None):
    """Yield patient records from Odoo in FHIR ID order."""
    with connection.cursor() as cr:
        cr.execute('SELECT id, fhir_id, gender, birth_date, deceased_datetime FROM ehealth_patient ORDER BY fhir_id')
        records = {}
        for patient_id, fhir_id, gender, birth_date, deceased in cr.fetchall():
            if patient_fhir_ids is None or fhir_id in patient_fhir_ids:
                records[patient_id] = PatientRecord(Patient(fhir_id, gender or None, birth_date, utc(deceased)))

        cr.execute('SELECT patient_id, fhir_id, encounter_class, type_code, type_display, reason_code, reason_display,'
                   ' period_start, period_end FROM ehealth_encounter')
        for row in cr.fetchall():
            if row[0] in records:
                records[row[0]].encounters.append(Encounter(*(value or None for value in row[1:7]), utc(row[7]), utc(row[8])))
        cr.execute('SELECT patient_id, fhir_id, code_system, code, code_display, onset_datetime, recorded_datetime,'
                   ' abatement_datetime, clinical_status FROM ehealth_condition')
        for row in cr.fetchall():
            if row[0] in records:
                records[row[0]].conditions.append(Condition(
                    row[1], row[2], row[3], row[4] or None, utc(row[5]), utc(row[6]), utc(row[7]), row[8] or None))
        cr.execute('SELECT id, patient_id, fhir_id, category, code, code_display, effective_datetime, value_type,'
                   ' value_quantity, value_unit FROM ehealth_observation')
        observations = {}
        for obs_id, patient_id, fhir_id, category, code, display, effective, value_type, value, unit in cr.fetchall():
            if patient_id in records:
                observations[obs_id] = (patient_id, fhir_id, utc(effective))
                records[patient_id].observations.append(Observation(fhir_id, category or None, code, utc(effective)))
                if value_type == 'quantity':
                    records[patient_id].measurements.append(Measurement(
                        fhir_id, code, display or None, utc(effective), float(value), unit or None))
        cr.execute("SELECT observation_id, code, code_display, value_quantity, value_unit"
                   " FROM ehealth_observation_component WHERE value_type = 'quantity'")
        for obs_id, code, display, value, unit in cr.fetchall():
            if obs_id in observations:
                patient_id, fhir_id, effective = observations[obs_id]
                records[patient_id].measurements.append(Measurement(
                    fhir_id, code, display or None, effective, float(value), unit or None))
        cr.execute('SELECT patient_id, fhir_id, medication_code, medication_display, category, status, authored_on'
                   ' FROM ehealth_medication_request')
        for row in cr.fetchall():
            if row[0] in records:
                records[row[0]].medication_requests.append(MedicationRequest(
                    row[1], row[2], row[3] or None, row[4] or None, row[5] or None, utc(row[6])))
    yield from sorted((record.sort() for record in records.values()), key=lambda r: r.patient.fhir_id)
