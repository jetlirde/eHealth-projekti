"""Read-only exploratory analysis of Synthea FHIR R4 bundles for 30-day readmission labelling.

Reads the per-patient transaction bundles written by Synthea, profiles encounters and data
quality, groups acute inpatient encounters into hospital episodes and derives two *potential*
labels for every eligible index admission: readmitted_30d_all_cause and readmitted_30d_unplanned.
The FHIR input is never modified; the only files written are the inspection CSV and a copy of the
printed report next to it. No feature engineering or ML happens here.

Usage (from the repository root):
    .venv\\Scripts\\python.exe scripts\\analyze_synthea_fhir.py                      # latest run
    .venv\\Scripts\\python.exe scripts\\analyze_synthea_fhir.py --fhir-dir <raw>\\<run>\\fhir

Raw runs are looked up in --raw-dir, else in the folder named by the environment variable
EHEALTH_SYNTHEA_RAW_DIR, else in data/synthea/raw/. Output defaults to
data/processed/<run>/readmission_analysis.csv (+ readmission_analysis.report.txt).

Label definition (see docs/synthea_fhir_analysis.md for the rationale):
  * qualifying hospitalization = Encounter.class IMP that is not a skilled-nursing-facility stay;
  * acute encounters that overlap or start within --transfer-hours of the previous discharge are
    one episode (intra-hospital transfers such as ward -> ICU -> ward, not readmissions);
  * index admission = an episode admitted inside Synthea's complete history window, with the
    patient alive at discharge and a full follow-up window before the end of the data;
  * readmitted_30d_all_cause = 1 if the next episode starts within --window-days of the index
    discharge; readmitted_30d_unplanned = 1 if the next episode that is not a planned category
    (chemotherapy cycle, transplant, rehabilitation) starts within that window.
"""
import argparse
import contextlib
import csv
import json
import os
import statistics
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR_ENV = 'EHEALTH_SYNTHEA_RAW_DIR'
DEFAULT_RAW_DIR = PROJECT_ROOT / 'data' / 'synthea' / 'raw'
DEFAULT_PROCESSED_DIR = PROJECT_ROOT / 'data' / 'processed'
OUTPUT_NAME = 'readmission_analysis.csv'

SNOMED = 'http://snomed.info/sct'
INPATIENT_CLASS = 'IMP'
EMERGENCY_CLASS = 'EMER'
# Synthea exports skilled-nursing-facility stays with class IMP (EncounterType.SNF -> "IMP").
# Its SNF submodule always sets this reason, the only marker that separates them from acute stays.
SNF_REASON = '25675004'            # Patient transfer to skilled nursing facility (procedure)
DEATH_CERTIFICATION = '308646001'  # post-mortem administrative encounter
# CMS "always planned" categories (transplant, maintenance chemotherapy, rehabilitation) mapped
# to the inpatient encounters that Synthea 4.0.0 modules define for them.
PLANNED_TYPES = {
    '305432006': 'transplant',      # Admission to surgical transplant department
    '308251003': 'transplant',      # Admission to clinical oncology department (bone marrow transplant)
    '56876005': 'rehabilitation',   # Drug rehabilitation and detoxification (opioid_addiction)
}
CHEMO_ENCOUNTER_TYPE = '185347001'  # Encounter for problem
CHEMO_REASONS = {
    # lung_cancer.json: NSCLC / SCLC treatment cycles, reason = staged lung cancer condition
    '424132000', '425048006', '422968005', '423121009',
    '67811000119102', '67821000119109', '67831000119107', '67841000119103',
    # acute_myeloid_leukemia.json: Chemotherapy_Inpatient_Encounter
    '91861009',
}
# Resources whose subject/encounter references are checked for resolvability.
REFERENCE_CHECKED = ('Condition', 'Observation', 'MedicationRequest', 'MedicationAdministration')

CSV_FIELDS = [
    'patient_id', 'encounter_id', 'episode_encounter_count', 'admission_date', 'discharge_date',
    'length_of_stay_days', 'admission_type', 'admission_reason', 'admission_planned',
    'index_eligible', 'exclusion_reason', 'next_encounter_id', 'next_admission_date',
    'days_to_next_admission', 'next_admission_type', 'next_admission_reason', 'next_admission_planned',
    'next_unplanned_encounter_id', 'days_to_next_unplanned_admission', 'next_unplanned_admission_type',
    'next_unplanned_admission_reason',
    'readmitted_30d_all_cause', 'readmitted_30d_unplanned', 'died_within_30d',
]
LABELS = ('readmitted_30d_all_cause', 'readmitted_30d_unplanned')


@dataclass
class Encounter:
    id: str
    patient_id: str | None
    cls: str | None
    status: str | None
    type_code: str | None
    type_display: str | None
    reason_code: str | None
    reason_display: str | None
    start: datetime | None
    end: datetime | None

    @property
    def is_snf(self):
        return self.cls == INPATIENT_CLASS and self.reason_code == SNF_REASON

    @property
    def is_acute_inpatient(self):
        return self.cls == INPATIENT_CLASS and not self.is_snf

    @property
    def planned_category(self):
        if self.type_code in PLANNED_TYPES:
            return PLANNED_TYPES[self.type_code]
        if self.type_code == CHEMO_ENCOUNTER_TYPE and self.reason_code in CHEMO_REASONS:
            return 'chemotherapy'
        return None


@dataclass
class Episode:
    start: datetime
    end: datetime
    encounters: list = field(default_factory=list)

    @property
    def first(self):
        return self.encounters[0]


@dataclass
class Dataset:
    bundles: int = 0
    patient_bundles: int = 0
    resource_counts: Counter = field(default_factory=Counter)
    patients: dict = field(default_factory=dict)          # id -> {'birth', 'death', 'gender'}
    encounters: list = field(default_factory=list)
    issues: Counter = field(default_factory=Counter)
    issue_examples: dict = field(default_factory=lambda: defaultdict(list))
    profiles: Counter = field(default_factory=Counter)
    r4_markers: Counter = field(default_factory=Counter)
    conditional_refs: Counter = field(default_factory=Counter)

    def issue(self, kind, example=None):
        self.issues[kind] += 1
        if example and len(self.issue_examples[kind]) < 3:
            self.issue_examples[kind].append(example)


# --------------------------------------------------------------------------- parsing helpers

def parse_instant(value):
    """Return (UTC datetime, None) or (None, problem) for a FHIR dateTime that needs time + zone."""
    if not value:
        return None, 'missing'
    if 'T' not in value:
        return None, 'no time component'
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return None, 'unparseable'
    if parsed.tzinfo is None:
        return None, 'no timezone'
    return parsed.astimezone(timezone.utc), None


def snomed_coding(codeable_concepts):
    """First SNOMED coding of a list of CodeableConcepts as (code, display)."""
    for concept in codeable_concepts or []:
        for coding in concept.get('coding', []):
            if coding.get('system') == SNOMED:
                return coding.get('code'), coding.get('display')
    return None, None


def resolve(index, reference, expected_type):
    """Resolve a bundle-internal reference (urn:uuid or Type/id) to the target id."""
    target = index.get(reference or '')
    if target and target[0] == expected_type:
        return target[1]
    return None


# --------------------------------------------------------------------------- loading

def load_fhir_dir(fhir_dir):
    data = Dataset()
    seen_encounters = set()
    for path in sorted(fhir_dir.glob('*.json')):
        data.bundles += 1
        try:
            bundle = json.loads(path.read_text(encoding='utf-8'))
        except (OSError, json.JSONDecodeError) as exc:
            data.issue('unreadable JSON file', f'{path.name}: {exc}')
            continue
        if bundle.get('resourceType') != 'Bundle':
            data.issue('file is not a FHIR Bundle', path.name)
            continue

        entries = bundle.get('entry') or []
        index = {}
        for entry in entries:
            res = entry.get('resource') or {}
            rtype, rid = res.get('resourceType'), res.get('id')
            if not rtype or not rid:
                continue
            if entry.get('fullUrl'):
                index[entry['fullUrl']] = (rtype, rid)
            index[f'{rtype}/{rid}'] = (rtype, rid)
        if any(t == 'Patient' for t, _ in index.values()):
            data.patient_bundles += 1

        for entry in entries:
            res = entry.get('resource') or {}
            rtype = res.get('resourceType')
            if not rtype or not res.get('id'):
                data.issue('bundle entry without resourceType/id', path.name)
                continue
            data.resource_counts[rtype] += 1
            for profile in (res.get('meta') or {}).get('profile', []):
                data.profiles[profile] += 1
            if rtype == 'Patient':
                load_patient(data, res)
            elif rtype == 'Encounter':
                load_encounter(data, res, index, seen_encounters)
            elif rtype in REFERENCE_CHECKED:
                check_references(data, res, index)
    return data


def load_patient(data, res):
    birth = None
    try:
        birth = date.fromisoformat(res.get('birthDate', ''))
    except ValueError:
        data.issue('Patient.birthDate missing/invalid', res['id'])
    death = None
    if res.get('deceasedDateTime'):
        death, problem = parse_instant(res['deceasedDateTime'])
        if problem:
            data.issue(f'Patient.deceasedDateTime {problem}', res['id'])
    data.patients[res['id']] = {'birth': birth, 'death': death, 'gender': res.get('gender')}


def load_encounter(data, res, index, seen):
    rid = res['id']
    if rid in seen:
        data.issue('duplicate Encounter.id', rid)
    seen.add(rid)

    cls = res.get('class')
    if isinstance(cls, dict):
        data.r4_markers['Encounter.class is a Coding'] += 1
    if 'period' in res:
        data.r4_markers['Encounter.period present'] += 1

    subject_ref = (res.get('subject') or {}).get('reference')
    patient_id = resolve(index, subject_ref, 'Patient')
    if patient_id is None:
        data.issue('Encounter.subject does not resolve to a Patient in the bundle', f'{rid}: {subject_ref}')
    external_refs = [('serviceProvider', (res.get('serviceProvider') or {}).get('reference', ''))]
    external_refs += [('location', loc['location'].get('reference', '')) for loc in res.get('location', [])]
    external_refs += [('participant', p['individual'].get('reference', '')) for p in res.get('participant', [])]
    for key, ref in external_refs:
        if '?' in ref:
            data.conditional_refs[f'Encounter.{key} -> {ref.split("?")[0]}'] += 1

    period = res.get('period') or {}
    start, start_problem = parse_instant(period.get('start'))
    end, end_problem = parse_instant(period.get('end'))
    if start_problem:
        data.issue(f'Encounter.period.start {start_problem}', rid)
    if end_problem:
        data.issue(f'Encounter.period.end {end_problem}', rid)
    if start and end and end < start:
        data.issue('Encounter.period.end before start', rid)
        end = None

    type_code, type_display = snomed_coding(res.get('type'))
    reason_code, reason_display = snomed_coding(res.get('reasonCode'))
    data.encounters.append(Encounter(
        id=rid, patient_id=patient_id, cls=(cls or {}).get('code') if isinstance(cls, dict) else cls,
        status=res.get('status'), type_code=type_code, type_display=type_display,
        reason_code=reason_code, reason_display=reason_display, start=start, end=end))


def check_references(data, res, index):
    rtype = res['resourceType']
    if 'clinicalStatus' in res and isinstance(res['clinicalStatus'], dict):
        data.r4_markers[f'{rtype}.clinicalStatus is a CodeableConcept'] += 1
    if resolve(index, (res.get('subject') or {}).get('reference'), 'Patient') is None:
        data.issue(f'{rtype}.subject does not resolve to a Patient in the bundle', res['id'])
    encounter_ref = (res.get('encounter') or res.get('context') or {}).get('reference')
    if encounter_ref and resolve(index, encounter_ref, 'Encounter') is None:
        data.issue(f'{rtype} encounter reference does not resolve in the bundle', res['id'])
    medication_ref = (res.get('medicationReference') or {}).get('reference')
    if medication_ref and resolve(index, medication_ref, 'Medication') is None:
        data.issue(f'{rtype}.medicationReference does not resolve in the bundle', res['id'])


def read_run_metadata(fhir_dir):
    """Synthea writes <baseDirectory>/metadata/*.json next to the fhir folder."""
    files = sorted((fhir_dir.parent / 'metadata').glob('*.json'))
    if not files:
        return None
    return json.loads(files[-1].read_text(encoding='utf-8'))


def read_generation_manifest(fhir_dir):
    """generation.json written by scripts/generate_synthea.ps1 (export filters, JVM settings)."""
    path = fhir_dir.parent / 'generation.json'
    if not path.exists():
        return {}
    # PowerShell 5.1 writes UTF-8 with a BOM.
    return json.loads(path.read_text(encoding='utf-8-sig'))


# --------------------------------------------------------------------------- analysis

def analysis_window(meta, data_end=None, history_years=None, encounters=()):
    """(data_end, history_years, history_cutoff) of a run: the end of the simulated data and the start
    of its complete history. Explicit values win, then the run metadata. Also used by the ML feature
    pipeline (ml/src/readmission_features.py), so both apply the same cohort window."""
    if data_end:
        data_end = datetime.fromisoformat(data_end).replace(tzinfo=timezone.utc)
    elif meta.get('endTime'):
        data_end = datetime.strptime(meta['endTime'], '%Y%m%d').replace(tzinfo=timezone.utc)
    else:
        data_end = max(e.end for e in encounters if e.end)
        print('WARNING: no run metadata, using the latest encounter end as end of data.')
    if history_years is None:
        history_years = int(meta.get('exporter.years_of_history', 10))
    # Synthea computes the cutoff as endTime - (long) 365.25 * years days, i.e. 365 days per year.
    history_cutoff = data_end - timedelta(days=365 * history_years) if history_years else datetime.min.replace(tzinfo=timezone.utc)
    return data_end, history_years, history_cutoff


def build_episodes(encounters, transfer_gap):
    """Merge a patient's acute inpatient encounters that overlap or follow within transfer_gap."""
    episodes = []
    for enc in sorted(encounters, key=lambda e: e.start):
        if episodes and enc.start - episodes[-1].end <= transfer_gap:
            episodes[-1].encounters.append(enc)
            episodes[-1].end = max(episodes[-1].end, enc.end)
        else:
            episodes.append(Episode(start=enc.start, end=enc.end, encounters=[enc]))
    return episodes


def label_episodes(patient_id, episodes, death, history_cutoff, data_end, window):
    rows = []
    for i, ep in enumerate(episodes):
        later = episodes[i + 1:]
        nxt = later[0] if later else None
        gap = nxt.start - ep.end if nxt else None
        # Episodes are sorted, so the first unplanned one decides the unplanned label.
        nxt_unpl = next((e for e in later if e.first.planned_category is None), None)
        gap_unpl = nxt_unpl.start - ep.end if nxt_unpl else None

        if ep.start < history_cutoff:
            exclusion = 'admitted_before_complete_history_window'
        elif death is not None and death <= ep.end:
            exclusion = 'died_during_stay'
        elif ep.end + window > data_end:
            exclusion = 'insufficient_followup'
        else:
            exclusion = ''
        eligible = not exclusion

        row = {
            'patient_id': patient_id,
            'encounter_id': ep.first.id,
            'episode_encounter_count': len(ep.encounters),
            'admission_date': iso(ep.start),
            'discharge_date': iso(ep.end),
            'length_of_stay_days': round((ep.end - ep.start).total_seconds() / 86400, 2),
            'admission_type': ep.first.type_display,
            'admission_reason': ep.first.reason_display,
            'admission_planned': ep.first.planned_category or '',
            'index_eligible': int(eligible),
            'exclusion_reason': exclusion,
            'next_encounter_id': nxt.first.id if nxt else '',
            'next_admission_date': iso(nxt.start) if nxt else '',
            'days_to_next_admission': days(gap) if nxt else '',
            'next_admission_type': nxt.first.type_display if nxt else '',
            'next_admission_reason': nxt.first.reason_display if nxt else '',
            'next_admission_planned': (nxt.first.planned_category or '') if nxt else '',
            'next_unplanned_encounter_id': nxt_unpl.first.id if nxt_unpl else '',
            'days_to_next_unplanned_admission': days(gap_unpl) if nxt_unpl else '',
            'next_unplanned_admission_type': nxt_unpl.first.type_display if nxt_unpl else '',
            'next_unplanned_admission_reason': nxt_unpl.first.reason_display if nxt_unpl else '',
            'readmitted_30d_all_cause': '',
            'readmitted_30d_unplanned': '',
            'died_within_30d': int(death is not None and ep.end < death <= ep.end + window),
        }
        if eligible:
            row['readmitted_30d_all_cause'] = int(gap is not None and gap <= window)
            row['readmitted_30d_unplanned'] = int(gap_unpl is not None and gap_unpl <= window)
        rows.append((row, ep))
    return rows


def days(delta):
    return round(delta.total_seconds() / 86400, 2)


def iso(dt):
    return dt.strftime('%Y-%m-%dT%H:%M:%SZ')


def describe(values, unit=''):
    if not values:
        return 'n=0'
    v = sorted(values)
    if len(v) > 1:
        q = statistics.quantiles(v, n=20, method='inclusive')
        p25, median, p75, p90 = q[4], q[9], q[14], q[17]
    else:
        p25 = median = p75 = p90 = v[0]
    return (f'n={len(v)} min={v[0]:.2f} p25={p25:.2f} median={median:.2f} p75={p75:.2f} '
            f'p90={p90:.2f} max={v[-1]:.2f} mean={statistics.fmean(v):.2f}{unit}')


def pct(part, whole):
    return f'{100 * part / whole:.1f}%' if whole else 'n/a'


def default_fhir_dir(raw_dir):
    runs = sorted((p for p in raw_dir.glob('*/fhir') if p.is_dir()), key=lambda p: p.stat().st_mtime)
    if not runs:
        sys.exit(f'No Synthea run found under {raw_dir} - pass --fhir-dir or --raw-dir.')
    return runs[-1]


class Tee:
    """Write the printed report to the console and to a file."""

    def __init__(self, *streams):
        self.streams = streams

    def write(self, text):
        for stream in self.streams:
            stream.write(text)

    def flush(self):
        for stream in self.streams:
            stream.flush()


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--fhir-dir', type=Path, help='Synthea fhir/ folder (default: latest run in --raw-dir)')
    parser.add_argument('--raw-dir', type=Path, default=Path(os.environ.get(RAW_DIR_ENV) or DEFAULT_RAW_DIR),
                        help=f'folder holding the raw Synthea runs (default: ${RAW_DIR_ENV}, else data/synthea/raw)')
    parser.add_argument('--output', type=Path,
                        help=f'inspection CSV to write (default: data/processed/<run>/{OUTPUT_NAME})')
    parser.add_argument('--window-days', type=int, default=30, help='readmission window (days)')
    parser.add_argument('--transfer-hours', type=float, default=24,
                        help='acute encounters starting within this many hours of a discharge are one episode')
    parser.add_argument('--data-end', help='end of the simulated data (YYYY-MM-DD, UTC); default from run metadata')
    parser.add_argument('--history-years', type=int, help='Synthea exporter.years_of_history; default from run metadata')
    args = parser.parse_args()

    fhir_dir = (args.fhir_dir or default_fhir_dir(args.raw_dir)).resolve()
    # One output folder per run, so analysing a new run never overwrites an earlier result.
    output = (args.output or DEFAULT_PROCESSED_DIR / fhir_dir.parent.name / OUTPUT_NAME).resolve()
    if fhir_dir.parent in output.parents or fhir_dir.parent == output.parent:
        sys.exit('Refusing to write inside the raw Synthea run folder (input is read-only).')
    window = timedelta(days=args.window_days)
    transfer_gap = timedelta(hours=args.transfer_hours)

    meta = read_run_metadata(fhir_dir) or {}
    manifest = read_generation_manifest(fhir_dir)
    data = load_fhir_dir(fhir_dir)
    data_end, history_years, history_cutoff = analysis_window(meta, args.data_end, args.history_years, data.encounters)

    # ---- data-quality checks that need the patient table / end of data
    for enc in data.encounters:
        patient = data.patients.get(enc.patient_id)
        if enc.end and enc.end > data_end:
            data.issue('Encounter ends after end of data', enc.id)
        if patient and patient['death'] and enc.start and enc.start > patient['death']:
            if enc.type_code == DEATH_CERTIFICATION:
                data.issues['(info) Death Certification encounter after death - expected'] += 1
            else:
                data.issue('Encounter starts after patient death', enc.id)

    valid = [e for e in data.encounters if e.patient_id and e.start and e.end]
    by_patient = defaultdict(list)
    for enc in valid:
        by_patient[enc.patient_id].append(enc)

    # ---- episodes and labels
    rows = []
    merges = 0
    for patient_id in sorted(by_patient):
        acute = [e for e in by_patient[patient_id] if e.is_acute_inpatient]
        episodes = build_episodes(acute, transfer_gap)
        merges += sum(len(ep.encounters) - 1 for ep in episodes)
        death = data.patients.get(patient_id, {}).get('death')
        rows.extend(label_episodes(patient_id, episodes, death, history_cutoff, data_end, window))

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('w', newline='', encoding='utf-8') as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(row for row, _ in rows)

    report_path = output.with_suffix('.report.txt')
    with report_path.open('w', encoding='utf-8') as fh, contextlib.redirect_stdout(Tee(sys.stdout, fh)):
        report(data, meta, manifest, fhir_dir, output, rows, by_patient, merges, data_end, history_cutoff,
               history_years, window, transfer_gap)
        print(f'Report copied to {report_path}')


# --------------------------------------------------------------------------- report

def report(data, meta, manifest, fhir_dir, output, rows, by_patient, merges, data_end, history_cutoff,
           history_years, window, transfer_gap):
    encs = data.encounters
    alive = sum(1 for p in data.patients.values() if p['death'] is None)
    print('=' * 78)
    print('SYNTHEA FHIR ANALYSIS (read-only)')
    print('=' * 78)
    print(f'FHIR folder        : {fhir_dir}')
    print(f'Synthea build      : {(meta.get("version") or "unknown").strip()}  seed={meta.get("seed")} '
          f'clinicianSeed={meta.get("clinicianSeed")} state={meta.get("state")} '
          f'run time={meta.get("runTimeInSeconds")} s')
    if manifest:
        print(f'Export filter      : excluded resources = {", ".join(manifest.get("excluded_resources") or []) or "none"}'
              f'   thread_pool_size={manifest.get("thread_pool_size")}')
    history = f'complete history from {history_cutoff:%Y-%m-%d}' if history_years else 'full lifetime exported'
    print(f'End of data (UTC)  : {data_end:%Y-%m-%d %H:%M}   years_of_history={history_years}   {history}')
    print('FHIR version       : R4 structure markers: ' +
          ', '.join(f'{k} ({v})' for k, v in sorted(data.r4_markers.items())))
    us_core = sorted({p.rsplit('/', 1)[-1] for p in data.profiles if '/us/core/' in p})
    print(f'US Core profiles   : {len(us_core)} distinct, e.g. {", ".join(us_core[:6])}')

    print('\n-- Volume')
    print(f'Bundles            : {data.bundles} files, {data.patient_bundles} patient bundles')
    print(f'Patients           : {len(data.patients)} ({alive} alive, {len(data.patients) - alive} deceased)')
    print(f'Encounters         : {len(encs)}')
    for rtype in ('Observation', 'Condition', 'MedicationRequest', 'Medication', 'MedicationAdministration',
                  'Procedure', 'Claim', 'ExplanationOfBenefit'):
        print(f'  {rtype:25s}: {data.resource_counts[rtype]}')
    per_patient = [len(by_patient.get(pid, [])) for pid in data.patients]
    print(f'Encounters/patient : {describe(per_patient)}')
    print('Encounter.class    : ' + ', '.join(f'{c}={n}' for c, n in Counter(e.cls for e in encs).most_common()))
    print('Encounter.status   : ' + ', '.join(f'{s}={n}' for s, n in Counter(e.status for e in encs).most_common()))

    print('\n-- Encounter duration (hours) by class')
    for cls in sorted({e.cls for e in encs if e.cls}):
        hours = [(e.end - e.start).total_seconds() / 3600 for e in encs if e.cls == cls and e.start and e.end]
        print(f'  {cls:5s} {describe(hours)}')

    imp = [e for e in encs if e.cls == INPATIENT_CLASS]
    snf = [e for e in imp if e.is_snf]
    acute = [e for e in imp if e.is_acute_inpatient]
    episodes = [ep for _, ep in rows]
    pts_with = Counter(r['patient_id'] for r, _ in rows)
    print('\n-- Inpatient / hospital encounters')
    print(f'IMP encounters     : {len(imp)}  (SNF stays: {len(snf)}, acute inpatient: {len(acute)})')
    print(f'Acute episodes     : {len(episodes)} after merging {merges} transfer/continuation encounters '
          f'(overlap or start <= {transfer_gap.total_seconds() / 3600:g} h after previous discharge)')
    print(f'Patients           : {len(pts_with)} with >=1 acute episode, '
          f'{sum(1 for n in pts_with.values() if n > 1)} with >1 (repeated hospitalizations)')
    print(f'Episodes/patient   : {describe(list(pts_with.values()))}')
    print(f'Episode LOS (days) : {describe([(ep.end - ep.start).total_seconds() / 86400 for ep in episodes])}')
    print('Acute admission types: ' + '; '.join(
        f'{t}={n}' for t, n in Counter(ep.first.type_display for ep in episodes).most_common()))
    print('Planned category of acute episodes: ' + ', '.join(
        f'{c or "none"}={n}' for c, n in Counter(ep.first.planned_category for ep in episodes).most_common()))

    print('Acute admission reasons (top 25): ' + '; '.join(
        f'{t or "none"}={n}' for t, n in Counter(ep.first.reason_display for ep in episodes).most_common(25)))

    eligible = [(r, ep) for r, ep in rows if r['index_eligible']]
    index = [r for r, _ in eligible]
    excluded = Counter(r['exclusion_reason'] for r, _ in rows if not r['index_eligible'])
    pos = [r for r in index if r['readmitted_30d_all_cause'] == 1]
    print(f'\n-- {window.days}-day readmission labels')
    print(f'Candidate episodes : {len(rows)}')
    print(f'Excluded           : {sum(excluded.values())} -> ' + ', '.join(f'{k}={v}' for k, v in excluded.most_common()))
    print(f'Index admissions   : {len(index)} (from {len({r["patient_id"] for r in index})} patients)')
    for label in LABELS:
        print(label_summary(label, index))
    print('  all-cause positives by next admission planned category: ' + ', '.join(
        f'{c or "unplanned"}={k}' for c, k in Counter(r['next_admission_planned'] for r in pos).most_common()))
    print(f'  days_to_next (all-cause positives): {describe([r["days_to_next_admission"] for r in pos])}')
    print(f'  index with no later acute episode: {sum(1 for r in index if r["next_encounter_id"] == "")}')
    print(f'  died within {window.days} d of discharge without all-cause readmission (label 0): '
          f'{sum(1 for r in index if r["died_within_30d"] and r["readmitted_30d_all_cause"] == 0)}')

    # sensitivity: emergency visits / SNF stays after discharge (not counted as readmissions)
    emer_after = snf_after = 0
    for r, ep in eligible:
        later = by_patient[r['patient_id']]
        if any(e.cls == EMERGENCY_CLASS and timedelta(0) < e.start - ep.end <= window for e in later):
            emer_after += 1
        if any(e.is_snf and timedelta(0) <= e.start - ep.end <= window for e in later):
            snf_after += 1
    print(f'  (not counted) index followed by an EMER visit within {window.days} d: {emer_after}; '
          f'by a SNF stay: {snf_after}')

    unplanned_report(index)

    print('\n-- Data quality (malformed / missing dates or references)')
    problems = {k: v for k, v in data.issues.items() if not k.startswith('(info)')}
    if not problems:
        print('No malformed or missing dates/references found.')
    for kind, count in sorted(data.issues.items()):
        examples = ', '.join(data.issue_examples.get(kind, []))
        print(f'  {kind}: {count}' + (f'  e.g. {examples}' if examples else ''))
    print('  conditional references (resolved by a FHIR server on import): ' +
          ', '.join(f'{k}={v}' for k, v in data.conditional_refs.items()))

    print(f'\nWrote {len(rows)} rows to {output}')


def label_summary(label, index):
    """Class balance of one label plus how concentrated its positives are on single patients."""
    n = len(index)
    pos = [r for r in index if r[label] == 1]
    line = f'{label:26s}: positive={len(pos)} ({pct(len(pos), n)}), negative={n - len(pos)} ({pct(n - len(pos), n)})'
    by_pt = Counter(r['patient_id'] for r in pos)
    if by_pt:
        top_pt, top_n = by_pt.most_common(1)[0]
        line += (f'\n  {"":24s}positives come from {len(by_pt)} patients; largest single-patient share = '
                 f'{top_n}/{len(pos)} ({pct(top_n, len(pos))}, patient {top_pt[:8]})')
    return line


def top(counter, k=10):
    return '; '.join(f'{v or "none"}={n}' for v, n in counter.most_common(k))


def unplanned_report(index):
    """What produces the unplanned positives: patients, clinical reasons, timing, cohort variants."""
    pos = [r for r in index if r['readmitted_30d_unplanned'] == 1]
    print('\n-- Unplanned readmissions (potential ML target: readmitted_30d_unplanned)')
    if not pos:
        print('No unplanned positives.')
        return
    per_pt = Counter(r['patient_id'] for r in pos)
    buckets = Counter('1' if k == 1 else '2-4' if k <= 4 else '5-9' if k <= 9 else '>=10' for k in per_pt.values())
    print(f'Patients with a positive: {len(per_pt)}; positives per patient: ' +
          ', '.join(f'{b}: {buckets[b]} patients' for b in ('1', '2-4', '5-9', '>=10')))
    top5 = per_pt.most_common(5)
    print('  top 5 patients: ' + ', '.join(f'{p[:8]}={k}' for p, k in top5) +
          f' ({pct(sum(k for _, k in top5), len(pos))} of positives)')
    gaps = [r['days_to_next_unplanned_admission'] for r in pos]
    print(f'Days to unplanned readmission: {describe(gaps)}')
    print('  most frequent gaps (days): ' + ', '.join(f'{g:.2f} x{k}' for g, k in Counter(gaps).most_common(10)))
    print('By index planned category : ' + top(Counter(r['admission_planned'] for r in pos)))
    print('By index admission type   : ' + top(Counter(r['admission_type'] for r in pos)))
    print('By index admission reason : ' + top(Counter(r['admission_reason'] for r in pos)))
    print('By readmission type       : ' + top(Counter(r['next_unplanned_admission_type'] for r in pos)))
    print('By readmission reason     : ' + top(Counter(r['next_unplanned_admission_reason'] for r in pos)))
    same = sum(1 for r in pos if r['admission_reason'] and r['admission_reason'] == r['next_unplanned_admission_reason'])
    print(f'Same reason at index and readmission: {same}/{len(pos)} ({pct(same, len(pos))})')

    # CMS-style cohort: planned admissions (chemotherapy, transplant, rehabilitation) are not index admissions.
    unpl_index = [r for r in index if not r['admission_planned']]
    print('Cohort variant "unplanned index admissions only": '
          f'index={len(unpl_index)} (from {len({r["patient_id"] for r in unpl_index})} patients)')
    print(label_summary('readmitted_30d_unplanned', unpl_index))

    print('Index admissions / unplanned positives by decade of admission:')
    decades = defaultdict(lambda: [0, 0])
    for r in index:
        decade = decades[r['admission_date'][:3] + '0s']
        decade[0] += 1
        decade[1] += r['readmitted_30d_unplanned']
    print('  ' + ', '.join(f'{d}: {n}/{k}' for d, (n, k) in sorted(decades.items())))


if __name__ == '__main__':
    main()
