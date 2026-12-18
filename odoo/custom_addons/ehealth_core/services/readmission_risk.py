"""Raw inputs of the 30-day readmission model, computed from the Odoo/FHIR records of one encounter.

The model (ml/models/uci_readmission_v1/platform.joblib, served by ml/service/readmission_service.py)
was trained on UCI Diabetes 130-US. Its exact inputs are in readmission_model_contract.json, which is
exported from the artifact itself. This module only produces the RAW values of that contract:
encoding, scaling and imputation stay in the saved pipeline. The mapping from the platform's records to
each UCI predictor is documented in docs/odoo_ml_integration.md §4.

Prediction point: discharge. Apply event and availability bounds at source precision after the
whole-second ORM queries. An imported snapshot cannot establish an unrecorded change history.
"""
import hashlib
import json
from datetime import timedelta
from pathlib import Path

CONTRACT = json.loads((Path(__file__).parent / 'readmission_model_contract.json').read_text(encoding='utf-8'))
FEATURES = tuple(f['name'] for f in CONTRACT['features'])
NUMERIC = tuple(f['name'] for f in CONTRACT['features'] if f['type'] == 'numeric')
CATEGORIES = {f['name']: tuple(f['categories']) for f in CONTRACT['features'] if f['type'] == 'categorical'}
MODEL_VERSION = CONTRACT['model_version']

SNF_REASON = '25675004'                 # SNF stays share class IMP (docs/synthea_fhir_analysis.md §5)
YEAR = timedelta(days=365)              # UCI: visits "in the year preceding the encounter"
ED_TO_ADMISSION = timedelta(hours=24)   # admission proxy only
NON_VISITS = ('planned', 'cancelled', 'entered-in-error')
GLUCOSE_CODES = ('2339-0', '2345-7')    # glucose in blood / in serum or plasma, mg/dL
A1C_CODE = '4548-4'                     # hemoglobin A1c, %
# SNOMED CT diabetes diagnoses that occur in the Synthea data (prediabetes and hyperglycemia are not diabetes).
DIABETES_CODES = {
    '44054006',          # Diabetes mellitus type 2
    '46635009',          # Diabetes mellitus type 1
    '127013003',         # Disorder of kidney due to diabetes mellitus
    '90781000119102',    # Microalbuminuria due to type 2 diabetes mellitus
    '157141000119108',   # Proteinuria due to type 2 diabetes mellitus
    '368581000119106',   # Neuropathy due to type 2 diabetes mellitus
    '1551000119108',     # Nonproliferative diabetic retinopathy due to type II diabetes mellitus
    '1501000119109',     # Proliferative diabetic retinopathy due to type II diabetes mellitus
    '97331000119101',    # Macular edema and retinopathy due to type 2 diabetes mellitus
}
# The 23 diabetes drugs of the UCI dataset -> their ingredients (matched in the RxNorm display text).
UCI_DRUGS = {
    'metformin': ('metformin',), 'repaglinide': ('repaglinide',), 'nateglinide': ('nateglinide',),
    'chlorpropamide': ('chlorpropamide',), 'glimepiride': ('glimepiride',), 'acetohexamide': ('acetohexamide',),
    'glipizide': ('glipizide',), 'glyburide': ('glyburide',), 'tolbutamide': ('tolbutamide',),
    'pioglitazone': ('pioglitazone',), 'rosiglitazone': ('rosiglitazone',), 'acarbose': ('acarbose',),
    'miglitol': ('miglitol',), 'troglitazone': ('troglitazone',), 'tolazamide': ('tolazamide',),
    'examide': ('examide',), 'citoglipton': ('citoglipton',), 'insulin': ('insulin',),
    'glyburide-metformin': ('glyburide', 'metformin'), 'glipizide-metformin': ('glipizide', 'metformin'),
    'glimepiride-pioglitazone': ('glimepiride', 'pioglitazone'),
    'metformin-rosiglitazone': ('metformin', 'rosiglitazone'), 'metformin-pioglitazone': ('metformin', 'pioglitazone'),
}
KEPT_DRUGS = tuple(name.removeprefix('med_') for name in FEATURES if name.startswith('med_'))
RARE_DRUGS = tuple(d for d in UCI_DRUGS if d not in KEPT_DRUGS)
# SNOMED CT semantic tags that are not diagnoses (social findings, situations such as "History of ...").
NON_DIAGNOSIS_TAGS = ('(finding)', '(situation)', '(person)', '(procedure)', '(regime/therapy)',
                      '(observable entity)', '(event)')

# ICD-9 groups of Strack et al. (2014) Table 2, reached from SNOMED CT display text through the ICD-9
# chapter a condition belongs to. First match wins. Not an official terminology map (§4 of the docs).
DIAGNOSIS_RULES = (
    ('diabetes', ('diabetes', 'diabetic')),                                                    # 250.xx
    ('neoplasms', ('neoplasm', 'carcinoma', 'cancer', 'malignant', 'leukemia', 'lymphoma', 'myeloma',
                   'tumor', 'polyp')),                                                         # 140-239
    ('injury', ('fracture', 'injury', 'laceration', 'burn', 'sprain', 'wound', 'concussion', 'dislocation',
                'overdose', 'poisoning', 'contusion', 'whiplash', 'tear of')),                  # 800-999
    ('circulatory', ('heart', 'cardiac', 'myocardial', 'coronary', 'hypertension', 'cerebrovascular', 'stroke',
                     'atrial', 'valve', 'aortic', 'mitral', 'thrombosis', 'embolism', 'ischemic', 'infarction',
                     'angina')),                                                              # 390-459
    ('respiratory', ('pneumonia', 'bronch', 'asthma', 'sinusitis', 'pharyngitis', 'rhinitis', 'emphysema',
                     'respiratory', 'pulmonary', 'lung')),                                    # 460-519
    ('digestive', ('appendicitis', 'appendix', 'cholecystitis', 'gallbladder', 'gastro', 'gingiv', 'periodont',
                   'dental', 'tooth', 'teeth', 'caries', 'pulpitis', 'esophag', 'colitis', 'liver', 'anus')),  # 520-579
    ('genitourinary', ('kidney', 'renal', 'cystitis', 'urinary', 'pyelonephritis', 'nephr', 'bladder',
                       'prostat')),                                                           # 580-629
    ('musculoskeletal', ('osteoarthritis', 'arthritis', 'osteoporosis', 'fibromyalgia', 'scoliosis', 'gout',
                         'spondyl', 'tendon', 'joint')),                                      # 710-739
)
ICD10_GROUPS = (('C', 'neoplasms'), ('D0', 'neoplasms'), ('D1', 'neoplasms'), ('D2', 'neoplasms'), ('D3', 'neoplasms'),
                ('D4', 'neoplasms'), ('K0', 'digestive'), ('K1', 'digestive'), ('K', 'digestive'), ('S', 'injury'),
                ('T', 'injury'), ('M', 'musculoskeletal'), ('I', 'circulatory'), ('J', 'respiratory'),
                ('N', 'genitourinary'), ('E1', 'diabetes'))


def is_diagnosis(display):
    return not (display or '').endswith(NON_DIAGNOSIS_TAGS)


def diagnosis_group(code_system, code, display):
    """Strack et al. (2014) group of one coded diagnosis (see DIAGNOSIS_RULES)."""
    if code_system and 'icd-10' in code_system and code:
        return next((group for prefix, group in ICD10_GROUPS if code.startswith(prefix)), 'other')
    if not is_diagnosis(display):
        return 'other'               # ICD-9 V codes and symptoms (780-799) belong to "other"
    text = (display or '').lower()
    for group, words in DIAGNOSIS_RULES:
        if any(word in text for word in words):
            return group
    return 'other'


def uci_drugs(display):
    """The UCI drug columns that one RxNorm medication display text corresponds to."""
    text = (display or '').lower()
    combos = [d for d, parts in UCI_DRUGS.items() if len(parts) > 1 and all(p in text for p in parts)]
    if combos:
        return set(combos)
    return {d for d, parts in UCI_DRUGS.items() if len(parts) == 1 and parts[0] in text}


def feature_hash(features):
    """SHA-256 of the canonical JSON of a feature row: identifies the input without storing it."""
    return hashlib.sha256(json.dumps(features, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def _moment(record, field):
    """Comparable UTC second and original nanoseconds, without floating-point conversion."""
    return record[field], (record.time_fractions or {}).get(field, 0)


def _available(record, cutoff):
    return not record.source_updated or _moment(record, 'source_updated') <= cutoff


class ReadmissionFeatureBuilder:
    """Eligibility and the 26 model inputs of an encounter, with its discharge as the cutoff."""

    def __init__(self, env):
        self.env = env

    # ------------------------------------------------------------------ queries (all bounded by the cutoff)

    def _stay(self, model, field, encounter):
        start, end = _moment(encounter, 'period_start'), _moment(encounter, 'period_end')
        candidates = self.env[model].search([
            ('patient_id', '=', encounter.patient_id.id),
            (field, '>=', start[0]), (field, '<=', end[0]),
            ('encounter_id', 'in', [False, encounter.id])])
        competing = self.env['ehealth.encounter']
        if any(not row.encounter_id for row in candidates):
            competing = competing.search([
                ('patient_id', '=', encounter.patient_id.id), ('id', '!=', encounter.id),
                ('status', 'not in', NON_VISITS),
                ('period_start', '<=', end[0]), '|', ('period_end', '=', False),
                ('period_end', '>=', start[0])]).filtered(lambda visit: _available(visit, end))

        def attributable(row):
            instant = _moment(row, field)
            if not start <= instant <= end or not _available(row, end):
                return False
            if not row.encounter_id and any(
                    _moment(visit, 'period_start') <= instant and
                    (not visit.period_end or _moment(visit, 'period_end') >= instant) for visit in competing):
                return False
            if model == 'ehealth.observation':
                return bool(row.status == 'final' and row.issued_datetime
                            and _moment(row, 'issued_datetime') <= end)
            return (row.intent in ('order', 'original-order', 'reflex-order', 'filler-order', 'instance-order')
                    and row.status in ('active', 'on-hold', 'completed', 'stopped'))

        return candidates.filtered(attributable)

    def _prior_encounters(self, encounter):
        """Completed prior visits. Connected IMP intervals belong to the current stay."""
        start, end = _moment(encounter, 'period_start'), _moment(encounter, 'period_end')
        lower = (start[0] - YEAR, start[1])
        visits = self.env['ehealth.encounter'].search([
            ('patient_id', '=', encounter.patient_id.id), ('id', '!=', encounter.id),
            ('status', 'not in', NON_VISITS),
            ('period_start', '>=', lower[0]), ('period_start', '<=', start[0])])
        visits = visits.filtered(lambda v: lower <= _moment(v, 'period_start') < start and _available(v, end))
        # Walk backwards through continuous inpatient care, treating an end after discharge
        # like an unknown end. Do not use an arbitrary time gap to infer a transfer.
        boundary = start
        for visit in visits.sorted(lambda v: _moment(v, 'period_start'), reverse=True):
            if visit.encounter_class != 'IMP' or visit.reason_code == SNF_REASON:
                continue
            if not visit.period_end or _moment(visit, 'period_end') >= boundary:
                boundary = _moment(visit, 'period_start')
        return visits.filtered(lambda v: v.status == 'finished' and v.period_end and (
            _moment(v, 'period_end') < boundary if v.encounter_class == 'IMP'
            else _moment(v, 'period_end') <= start))

    def _diagnoses_of_stay(self, encounter):
        """Longitudinal history requires evidence of both onset and recording."""
        start, end = _moment(encounter, 'period_start'), _moment(encounter, 'period_end')
        conditions = self.env['ehealth.condition'].search([
            ('patient_id', '=', encounter.patient_id.id),
            ('recorded_datetime', '<=', end[0]), ('onset_datetime', '<=', end[0])])
        return conditions.filtered(lambda c: _available(c, end)
                                   and _moment(c, 'recorded_datetime') <= end
                                   and _moment(c, 'onset_datetime') <= end
                                   and (not c.abatement_datetime or _moment(c, 'abatement_datetime') >= start)
                                   and is_diagnosis(c.code_display))

    def _admitted_via_emergency(self, encounter):
        start, end = _moment(encounter, 'period_start'), _moment(encounter, 'period_end')
        lower = (start[0] - ED_TO_ADMISSION, start[1])
        visits = self.env['ehealth.encounter'].search([
            ('patient_id', '=', encounter.patient_id.id), ('encounter_class', '=', 'EMER'),
            ('status', '=', 'finished'), ('period_start', '<=', start[0]),
            ('period_end', '>=', lower[0]), ('period_end', '<=', end[0])])
        return any(_available(v, end) and _moment(v, 'period_start') < start
                   and lower <= _moment(v, 'period_end') <= end for v in visits)

    # ------------------------------------------------------------------ eligibility

    def eligibility(self, encounter):
        """{'scorable', 'eligible', 'reasons'} from the UCI inclusion criteria and cohort exclusions
        (docs/uci_readmission_dataset.md §2 and §7). scorable=False: no prediction point or required input.
        eligible=False with scorable=True: outside the UCI study population, a score is demonstration only."""
        blocking, population = [], []
        patient = encounter.patient_id
        if encounter.encounter_class != 'IMP' or encounter.reason_code == SNF_REASON:
            blocking.append('Not an acute inpatient encounter (UCI criterion 1: hospital admission; '
                            'skilled-nursing-facility stays are not admissions).')
        if encounter.status != 'finished' or not encounter.period_end:
            blocking.append('Not discharged: the encounter has no end, so there is no prediction point.')
        if not patient.birth_date:
            blocking.append('Birth date unknown: age is a model input.')
        if patient.gender not in ('male', 'female'):
            blocking.append('Gender is not male or female (invalid gender was excluded from the UCI cohort).')
        if encounter.period_end:
            cutoff = _moment(encounter, 'period_end')
            if not _available(patient, cutoff) or not _available(encounter, cutoff):
                blocking.append('Patient or encounter version postdates discharge.')
            if patient.deceased_datetime and _moment(patient, 'deceased_datetime') <= cutoff:
                blocking.append('The patient died during the stay (expired discharges were excluded from the UCI cohort).')
        if blocking:
            return {'scorable': False, 'eligible': False, 'reasons': blocking}

        if not self._diagnoses_of_stay(encounter).filtered(lambda c: c.code in DIABETES_CODES):
            population.append('No diabetes diagnosis known during the stay (UCI criterion 2: diabetic encounter).')
        days = self._length_of_stay_days(encounter)
        if not 1 <= days <= 14:
            population.append(f'Length of stay {days} days is outside 1-14 days (UCI criterion 3).')
        if not self._stay('ehealth.observation', 'effective_datetime', encounter).filtered(
                lambda o: o.category == 'laboratory'):
            population.append('No qualifying laboratory result available by discharge (UCI criterion 4).')
        if not self._stay('ehealth.medication.request', 'authored_on', encounter):
            population.append('No qualifying medication order during the stay (UCI criterion 5).')
        return {'scorable': True, 'eligible': not population, 'reasons': population}

    @staticmethod
    def _length_of_stay_days(encounter):
        """UCI time_in_hospital: whole days between the admission date and the discharge date (UTC dates)."""
        return (encounter.period_end.date() - encounter.period_start.date()).days

    # ------------------------------------------------------------------ features

    def features(self, encounter):
        """The 26 raw inputs, in contract order. Requires eligibility(encounter)['scorable']."""
        patient = encounter.patient_id
        discharge = encounter.period_end.date()
        observations = self._stay('ehealth.observation', 'effective_datetime', encounter)
        medications = self._stay('ehealth.medication.request', 'authored_on', encounter)
        prior = self._prior_encounters(encounter)
        diagnoses = self._diagnoses_of_stay(encounter)
        via_emergency = self._admitted_via_emergency(encounter)

        drugs = set()
        for request in medications:
            drugs |= uci_drugs(request.medication_display)

        age = discharge.year - patient.birth_date.year - ((discharge.month, discharge.day) <
                                                           (patient.birth_date.month, patient.birth_date.day))
        primary, secondary = self._ranked_diagnoses(encounter, diagnoses)
        groups = [diagnosis_group(*d) for d in [primary, *secondary][:3]] if primary else []
        groups += ['missing'] * (3 - len(groups))

        glucose = [o.value_quantity for o in observations
                   if o.code in GLUCOSE_CODES and o.value_type == 'quantity' and o.value_unit == 'mg/dL']
        a1c = [o for o in observations.sorted(lambda o: (_moment(o, 'effective_datetime'), o.id))
               if o.code == A1C_CODE and o.value_type == 'quantity' and o.value_unit == '%']
        codes = {(c.code_system, c.code) for c in diagnoses}
        if primary and is_diagnosis(primary[2]):
            codes.add(primary[:2])

        values = {
            'time_in_hospital': self._length_of_stay_days(encounter),
            'num_lab_procedures': len(observations.filtered(lambda o: o.category == 'laboratory')),
            'num_medications': len(set(medications.mapped('medication_code'))),
            'number_outpatient': len(prior.filtered(lambda e: e.encounter_class == 'AMB')),
            'number_emergency': len(prior.filtered(lambda e: e.encounter_class == 'EMER')),
            'number_inpatient': len(prior.filtered(lambda e: e.encounter_class == 'IMP' and e.reason_code != SNF_REASON)),
            'number_diagnoses': len(codes),
            'rare_diabetes_medications': len(drugs & set(RARE_DRUGS)),
            'age_decade': min(age // 10 * 10, 90),
            'gender_female': int(patient.gender == 'female'),
            'diabetes_medication': int(bool(drugs)),
            'admission_type': 'emergency' if via_emergency else 'missing',
            'admission_source': 'emergency_room' if via_emergency else 'missing',
            'diag_1_group': groups[0], 'diag_2_group': groups[1], 'diag_3_group': groups[2],
            'max_glu_serum': ('not_measured' if not glucose else '>300' if max(glucose) > 300
                              else '>200' if max(glucose) > 200 else 'norm'),
            'a1c_result': ('not_measured' if not a1c else '>8' if a1c[-1].value_quantity > 8
                           else '>7' if a1c[-1].value_quantity > 7 else 'norm'),
            **{f'med_{drug}': 'steady' if drug in drugs else 'no' for drug in KEPT_DRUGS},
        }
        return {name: values[name] for name in FEATURES}

    @staticmethod
    def _ranked_diagnoses(encounter, diagnoses):
        """(primary, [secondary...]) as (code_system, code, display). Primary: the encounter's reason, else
        the first diagnosis recorded during the stay, else the most recently recorded active diagnosis.
        Secondary: diagnoses recorded during the stay, then the most recently recorded other ones."""
        def recorded(c):
            return _moment(c, 'recorded_datetime')
        start = _moment(encounter, 'period_start')
        during = diagnoses.filtered(lambda c: recorded(c) >= start).sorted(lambda c: (recorded(c), c.id))
        before = (diagnoses - during).sorted(lambda c: (recorded(c), c.id), reverse=True)
        ranked = [(c.code_system, c.code, c.code_display) for c in during + before]
        if encounter.reason_code:
            primary = ('http://snomed.info/sct', encounter.reason_code, encounter.reason_display)
        elif ranked:
            primary = ranked[0]
        else:
            return None, []
        secondary, seen = [], {primary[1]}
        for item in ranked:
            if item[1] not in seen:
                seen.add(item[1])
                secondary.append(item)
        return primary, secondary


def validate_features(features):
    """Problems of a feature row against the contract (names, order, types, category values). Empty = valid."""
    problems = []
    if tuple(features) != FEATURES:
        problems.append(f'feature names/order differ: missing {sorted(set(FEATURES) - set(features))}, '
                        f'unexpected {sorted(set(features) - set(FEATURES))}')
    for name, value in features.items():
        if name in NUMERIC and not (value is None or (isinstance(value, (int, float)) and not isinstance(value, bool))):
            problems.append(f'{name}: {value!r} is not a number')
        elif name in CATEGORIES and value not in CATEGORIES[name]:
            problems.append(f'{name}: {value!r} is not one of the trained categories')
    return problems
