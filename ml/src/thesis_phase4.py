"""Read-only Phase 4 evidence checks. Only aggregate tables and an optional local ZIP are written."""
import argparse
from collections import Counter
import csv
from datetime import datetime, timedelta
import hashlib
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
import synthea_extended as sx

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT.parent / 'data/synthea_raw'
RESULTS = ROOT / 'ml/results'
HIST = RESULTS / 'synthea_extended'
STAGE = HIST / 'stage1_5000'
OUT = RESULTS / 'thesis_phase4'
DOCS = ROOT / 'docs'
REPORTS = ['feature_mapping_source.md', 'thesis_phase2_odoo_validation.md',
           'thesis_phase3_ml_validation.md', 'thesis_phase4_synthea_validation.md',
           'historical_results.md']
SEEDS = range(42, 47)
Y, ALL = sx.TARGET, sx.ALL_CAUSE
OLD = ['post_cabg_ward_readmission', 'chf_flare', 'staged_cabg_workup', 'unclassified']
NEW = ['valve', 'dental', 'sleep', 'tubal', 'patellar', 'breast', 'icu']
BUILD = 'v3.4.0-18-ga07a65555'
JAR_HASH = 'ed43c20ad40ba5c3bc724503a5af032715fe3c491620b766148e7c2361e6ecc1'


def check(ok, what):
    if not ok:
        raise ValueError(what)


def read(path):
    return path.read_text(encoding='utf-8-sig')


def obj(path):
    return json.loads(read(path))


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def inventory():
    """Hash the historical experiment outputs, reports, models and tabular inputs."""
    files = [DOCS / name for name in REPORTS[:3]]
    for folder in [HIST, RESULTS / 'final_validation', RESULTS / 'uci_model_comparison',
                   RESULTS / 'thesis_phase3', ROOT / 'ml/models']:
        files.extend(p for p in folder.rglob('*') if p.is_file())
    for seed in SEEDS:
        name = sx.run_name(seed)
        files.extend([RAW / name / 'generation.json', RAW.parent / 'synthea_logs' / (name + '.log')])
        files.extend((RAW / name / 'metadata').glob('*.json'))
        for base in ('data/processed', 'data/processed/ml'):
            files.extend(p for p in (ROOT / base / name).glob('readmission*') if p.is_file())
    return {p: digest(p) for p in files}


def exploratory(trace):
    """Retrospective descriptive grouping. Reject ambiguous or new patterns."""
    label = trace['readmission'].lower()
    care = ' '.join(trace['readmission_procedures'] + trace['readmission_conditions']).lower()
    matches = [
        'aortic valve' in label and any(s in care for s in ('aortic valve', 'cardiac surgery', 'pre-surgery testing')),
        any(s in care for s in ('dental caries', 'caries risk', 'alveoloplasty', 'd9221')),
        'sleep apnea assessment' in care and 'sleep apnea monitoring' in care,
        'tubal pregnancy' in label and 'methotrexate' in care,
        'patellar tendon' in label and 'joint of knee' in care,
        'excision of lesion of breast' in care,
        'transfer to intensive care' in label and 'history of coronary artery bypass' in label,
    ]
    check(sum(matches) == 1, 'Ambiguous exploratory category')
    return NEW[matches.index(True)]


def verify_returns(events, paths, traces, seed):
    primary, detail = Counter(), Counter()
    for event in events.itertuples():
        check(event.next_encounter_id == event.next_unplanned_encounter_id, 'Different immediate return')
        resources = [entry['resource'] for entry in obj(paths[event.patient_id])['entry']]
        key = event.next_unplanned_encounter_id
        encounter, = [r for r in resources if r['resourceType'] == 'Encounter' and r['id'] == key]
        typ, reason = [(sx.reference.snomed_coding(encounter.get(k))[1] or '') for k in ('type', 'reasonCode')]
        check((typ, reason) == (event.next_unplanned_admission_type, event.next_unplanned_admission_reason),
              'Raw return mismatch')
        category = sx.mechanism(typ, reason)
        primary[category] += 1
        if category not in ('unclassified', 'staged_cabg_workup'):
            continue
        def displays(kind):
            return sorted({r['code']['coding'][0]['display'] for r in resources if r['resourceType'] == kind
                           and (r.get('encounter') or {}).get('reference') == 'urn:uuid:' + key})
        procedures = displays('Procedure')
        if category == 'staged_cabg_workup':
            check({'Pre-surgery testing (procedure)', 'Scheduling (procedure)'} <= set(procedures), 'Work-up')
            continue
        trace = traces.pop(0)  # original reference CSV order within each seed
        check(trace['seed'] == seed and trace['patient'] == event.patient_id[:8]
              and trace['readmission'] == f"{typ} | {reason or 'no reason'}"
              and trace['days_to_readmission'] == float(event.days_to_next_unplanned_admission)
              and trace['readmission_procedures'] == procedures
              and trace['readmission_conditions'] == displays('Condition'), 'Exploratory trace mismatch')
        detail[exploratory(trace)] += 1
    check(sum(detail.values()) == primary['unclassified'], 'Unclassified denominator')
    return {k: primary[k] for k in OLD} | {k: detail[k] for k in NEW}


def batches_and_events(batches, history):
    traces = obj(STAGE / 'unclassified_trace.json')
    output, ledger, returns, jars = [], [], set(), set()
    for i, batch in enumerate(batches):
        facts = batch['facts']
        seed, run = facts['seed'], facts['run']
        check(facts == history['batches'][i] and seed == i + 42, 'Batch facts')
        folder = RAW / run
        manifest = obj(folder / 'generation.json')
        metadata, = (folder / 'metadata').glob('*.json')
        meta = obj(metadata)
        jar = Path(manifest['synthea_jar'])
        if jar not in jars:
            check(digest(jar) == JAR_HASH and '4.0.0' in str(jar), 'Current JAR hash')
            with ZipFile(jar) as z:
                check(z.read('version.txt').decode().strip() == BUILD and
                      BUILD in z.read('META-INF/MANIFEST.MF').decode(), 'Current JAR build')
            jars.add(jar)
        check(manifest['seed'] == manifest['clinician_seed'] == meta['seed'] == meta['clinicianSeed'] == seed
              and meta['version'].strip() == BUILD and meta['javaVersion'] == '21.0.13.1'
              and manifest['reference_date'] == manifest['end_date'] == meta['referenceTime'] == meta['endTime'] == '20261122'
              and manifest['years_of_history'] == int(meta['exporter.years_of_history']) == 0
              and meta['state'] == 'Massachusetts' and meta['modules'] == '*'
              and meta['generatorThreads'] == facts['thread_pool_size'] == (1 if i else 4)
              and facts['java_max_heap'] == ('1200m' if i else '3g'), 'Run configuration')
        for flag in ('fhir.export true', 'fhir.use_us_core_ig true', 'fhir.us_core_version 6.1.0',
                     'fhir.transaction_bundle true', 'fhir.bulk_data false', 'csv.export false',
                     'fhir.excluded_resources Claim,ExplanationOfBenefit', 'metadata.export true',
                     'practitioner.fhir.export true', 'hospital.fhir.export true'):
            check('--exporter.' + flag in manifest['command'], 'Exporter setting')
        log = read(RAW.parent / 'synthea_logs' / (run + '.log'))
        totals, = re.findall(r'Records: total=(\d+), alive=(\d+), dead=(\d+)', log)
        exported, living, dead = map(int, totals)
        check(exported == living + dead == facts['patients_exported'] == meta['patientCount'] == len(batch['patients'])
              and living == facts['patients_alive'] == manifest['population'] == 1000
              and dead == facts['patients_deceased'] and (not i or 'UseSerialGC' in log), 'Generation log')
        proc = ROOT / 'data/processed'
        report = read(proc / run / 'readmission_analysis.report.txt')
        imp, snf, acute = map(int, re.search(r'IMP encounters\s+: (\d+)\s+\(SNF stays: (\d+), acute inpatient: (\d+)', report).groups())
        check(digest(proc / 'ml' / run / 'readmission_features.csv') == facts['feature_csv_sha256'], 'Features hash')
        ref = pd.read_csv(proc / run / 'readmission_analysis.csv', dtype=str, keep_default_na=False)
        check(imp - snf == acute == ref.episode_encounter_count.astype(int).sum(), 'Episode components')
        included = ref[ref.index_eligible == '1']
        rows = batch['rows']
        a = included.set_index(['patient_id', 'encounter_id'])[[Y, ALL]].astype(int).sort_index()
        b = rows.set_index(['patient_fhir_id', 'index_encounter_fhir_id'])[[Y, ALL]].sort_index()
        check(a.index.is_unique and a.index.equals(b.index) and np.array_equal(a.values, b.values)
              and rows.split_group.equals(rows.patient_fhir_id) and (rows[Y] <= rows[ALL]).all(), 'Labels and keys')
        for row in included.itertuples():
            end = datetime.fromisoformat(row.discharge_date)
            check(end + timedelta(days=30) <= datetime.fromisoformat('2026-11-22T00:00:00Z'), 'Follow-up')
            if row.next_admission_date:
                check(datetime.fromisoformat(row.next_admission_date) - end > timedelta(hours=24), 'Episode gap')
        deaths, followup = [facts['excluded_episodes'][k] for k in ('died_during_stay', 'insufficient_followup')]
        check(len(ref) - deaths - followup == len(rows), 'Exclusions')
        pos = included[included[Y] == '1']
        returns.update(pos.next_unplanned_encounter_id)
        ledger.append(verify_returns(pos, sx.bundle_index(folder / 'fhir'), traces, seed))
        output.append(dict(batch=i+1, project_version='4.0.0', internal_build=BUILD, population_seed=seed,
            clinician_seed=meta['clinicianSeed'], reference_date='2026-11-22', end_date='2026-11-22',
            target_living=manifest['population'], living=living, exported=exported, deceased=dead,
            acute_patients=facts['patients_with_acute_episode'], eligible_patients=facts['index_patients'],
            inpatient_encounters=imp, snf=snf, acute_encounters=acute, merged_components=acute-len(ref),
            initial_episodes=len(ref), death_exclusions=deaths, short_followup=followup,
            eligible_episodes=len(rows), initial_positives=len(pos), negatives=len(rows)-len(pos),
            all_cause=int(rows[ALL].sum()), history='0 (full lifetime)', state=meta['state'], modules=meta['modules'],
            java=meta['javaVersion'], threads=meta['generatorThreads'], heap=facts['java_max_heap'],
            gc='SerialGC in log' if i else 'G1 reported only, flag unverified',
            started_utc=meta['runStartTime'], runtime_s=meta['runTimeInSeconds'],
            export='FHIR R4 transaction, US Core 6.1.0, no Claim/EOB, no bulk or CSV',
            limitation='Extension, reduced resources, equivalence untested' if i else 'Reused pilot, earlier paths and execution settings'))
    check(len(returns) == 82 and not traces and [b['initial_positives'] for b in output] == [11,24,12,21,14],
          'Return accounting')
    return output, ledger


def flow_table(batches, vol):
    def total(k):
        return sum(row[k] for row in batches)
    n, people, acute = total('eligible_episodes'), total('eligible_patients'), total('initial_episodes')
    pos, all_pos = vol['unplanned'], vol['all_cause']
    flow = [
        ('Living target achieved', 'patients', total('living'), total('exported')),
        ('Deceased exported', 'patients', total('deceased'), total('exported')),
        ('All exported', 'patients', total('exported'), total('exported')),
        ('With acute episode', 'patients', total('acute_patients'), total('exported')),
        ('With eligible index', 'patients', people, total('acute_patients')),
        ('Inpatient class', 'encounters', total('inpatient_encounters'), total('inpatient_encounters')),
        ('Skilled nursing removed', 'encounters', total('snf'), total('inpatient_encounters')),
        ('Acute before merging', 'encounters', total('acute_encounters'), total('inpatient_encounters')),
        ('Additional components merged', 'encounters', total('merged_components'), total('acute_encounters')),
        ('Initial acute episodes', 'episodes', acute, acute),
        ('Death by discharge', 'episodes', total('death_exclusions'), acute),
        ('Inadequate follow-up', 'episodes', total('short_followup'), acute),
        ('Eligible index episodes', 'episodes', n, acute),
        ('Initial unplanned positives', 'episodes', pos['events'], n),
        ('Initial negatives', 'episodes', total('negatives'), n),
        ('With initial positive', 'patients', pos['patients_with_event'], people),
        ('All-cause positives', 'episodes', all_pos['events'], n),
        ('All-cause negatives', 'episodes', n - all_pos['events'], n),
        ('With all-cause positive', 'patients', all_pos['patients_with_event'], people),
        ('Death within 30 days after discharge', 'episodes', vol['died_within_30d_competing'], n)]
    check([r[2] for r in flow] == [5000,739,5739,3347,3333,13504,3145,10359,585,9774,37,27,9710,
                                   82,9628,73,657,9053,123,97], 'Cohort totals')
    check(all_pos['by_next_admission_category'] == dict(unplanned=82, chemotherapy=568, rehabilitation=4,
                                                        transplant=3), 'Immediate admissions')
    return [dict(measure=k, unit=u, count=v, denominator=d, percent=round(100*v/d, 8)) for k,u,v,d in flow]


CATEGORIES = [
    ('CABG ward signature', 'Ward admission and CABG history', 'Strong signature, branch unobserved', 'No proof of repeat surgery', 'D 305-400, heart/cabg/postop.json'),
    ('CHF reason', 'Chronic congestive heart failure reason', 'Direct reason, weak path attribution', 'Flare and routing uncertain', 'D 305-400, congestive_heart_failure.json'),
    ('CABG work-up', 'Abnormal cardiac imaging prefix, testing and scheduling corroborate', 'Supported pathway inference', 'Elective intent unconfirmed', 'D 305-400, heart/cabg/cabg_referral.json'),
    ('Initially unclassified', 'No protocol signature', 'Exact residual', 'Parent subtotal replaced by seven children in final sum', 'D 305-400'),
    ('Aortic valve pathway', 'Valve reason and procedure, referral or work-up', 'Five interventions, two planning signals', 'Seven operations cannot be inferred', 'T 29-47,74-165,215-235,303-340'),
    ('Dental inpatient coding', 'Caries, dental procedures or D9221', 'Strong coding evidence', 'Admission necessity unknown', 'T 48-73,166-183,249-274,341-381,395-408'),
    ('Sleep testing', 'Apnea assessment and monitoring', 'Direct test evidence', 'Planning inferred', 'T 184-198,288-302'),
    ('Tubal pregnancy treatment', 'Tubal pregnancy and methotrexate', 'Direct treatment evidence', 'Urgency and relation unknown', 'T 3-15,236-248,275-287'),
    ('Patellar tendon rupture care', 'Tendon rupture and knee manipulation', 'Direct reason and procedure', 'Urgency unclear given non-urgent admission type', 'T 16-28'),
    ('Breast lesion excision', 'Recorded lesion excision', 'Direct procedure', 'Elective status inferred', 'T 382-394'),
    ('CABG-associated ICU transfer', 'ICU transfer with CABG history', 'Direct transfer, indirect association', 'No proof of new surgery or intent', 'T 199-214')]


def event_table(ledger):
    out = []
    for i, (key, info) in enumerate(zip(OLD + NEW, CATEGORIES, strict=True)):
        name, method, strength, limit, evidence = info
        counts = {f'seed_{s}': item[key] for s, item in zip(SEEDS, ledger)}
        count = sum(counts.values())
        out.append(dict(stage='Local protocol' if i < 4 else 'Post hoc within 24', category=name,
            events=count, percent_of_82=round(100*count/82, 8), include_in_expanded_sum=i != 3,
            **counts, method=method, evidence_strength=strength, limitation=limit,
            source=evidence.replace('D ', 'dataset.json lines ').replace('T ', 'unclassified_trace.json lines ')))
    check([r['events'] for r in out] == [46,10,2,24,7,9,2,3,1,1,1], 'Event breakdown')
    check(sum(r['events'] for r in out if r['include_in_expanded_sum']) == sum(r['events'] for r in out[:4]) == 82,
          'Double counting')
    return out


def folds_and_criteria(df, hist, vol, mechanisms):
    protocol = obj(HIST / 'protocol.json')
    today = json.loads(json.dumps(sx.protocol()))
    for key in ['created_utc', 'source_sha256']:
        protocol.pop(key)
        today.pop(key)
    check(protocol == today, 'Changed protocol')
    stats = hist['statistical_suitability']
    areas, records = [], []
    for repeat, seed in enumerate(sx.REPEAT_SEEDS, 1):
        fold_ids = sx.cv_folds(df, seed)
        scores = np.full(len(df), np.nan)
        for fold in range(5):
            test = fold_ids == fold
            sub, train = df[test], df[~test]
            check(set(sub.split_group).isdisjoint(train.split_group), 'Patient overlap')
            # Empirical training rates only. No prediction model is fitted.
            rates = train.groupby(sx.LOOKUP_KEY)[Y].mean()
            scores[test] = rates.reindex(pd.MultiIndex.from_frame(sub[sx.LOOKUP_KEY])).fillna(train[Y].mean())
            pos = int(sub[Y].sum())
            check(pos == stats['events_per_test_fold'][str(seed)][fold], 'Original fold positives')
            records.append(dict(repeat=repeat, random_state=seed, fold=fold, patients=sub.split_group.nunique(),
                eligible_episodes=len(sub), positive=pos, negative=len(sub)-pos, prevalence=pos/len(sub),
                percent=round(100*pos/len(sub), 8)))
        check([sum(row[k] for row in records[-5:]) for k in ('patients','eligible_episodes','positive','negative')]
              == [3333,9710,82,9628], 'Repeat totals')
        areas.append(float(roc_auc_score(df[Y], scores)))
    lookup = hist['index_lookup_baseline']['category_type_reason']
    mean = float(np.mean(areas))
    check(np.allclose(areas, lookup['cv_pooled_auc_per_repeat'], rtol=0, atol=1e-12)
          and abs(mean-lookup['cv_pooled_auc_mean']) < 1e-12, 'Lookup ROC-AUC')
    minimum = min(r['positive'] for r in records)
    check(minimum == 16 and max(r['positive'] for r in records) == 17, 'Fold range')
    size = sx.riley_minimum(vol['unplanned']['rate'], 10)
    check(size == stats['riley']['10'] and size['rows'] == 6412, 'Minimum sample size')
    result = sx.evaluate_criteria(vol, mechanisms, dict(rows=len(df), events=int(df[Y].sum()),
        prevalence=float(df[Y].mean()), min_events_per_test_fold=minimum),
        {'category_type_reason': {'cv_pooled_auc_mean': mean}})
    check(result == hist['criteria'] and not result['tier_a_pass'] and not result['tier_b_pass'], 'Decision')
    descriptions = [
        ('Initial positives','Sum of primary labels','82'),
        ('Positive patients','Distinct patients with a positive','73'),
        ('Maximum concentration','Largest patient event count / primary events','3/82 = 3.65853659%'),
        ('Minimum test events','Minimum over five folds in each of five repeats','16'),
        ('Ten-parameter minimum','Ceiling of largest Riley row estimate at observed prevalence. Gate checks rows','9710 rows, 82 events'),
        ('Fixed or scheduled share','Protocol ward and work-up signatures / primary events','48/82 = 58.53658537%'),
        ('Index lookup ROC-AUC','Mean of five pooled out-of-fold AUCs, training prevalence for unseen keys',str(mean))]
    criteria = []
    for (key, gate), (name, calc, value) in zip((result['tier_a'] | result['tier_b']).items(), descriptions, strict=True):
        criteria.append(dict(criterion=key, definition=name, requirement=gate['threshold'], observed=value,
            result='Pass' if gate['pass'] else 'Fail', calculation=calc, origin='Local protocol before pooled report',
            evidence='protocol.json, dataset.json criteria, synthea_extended.py 281-313, 485-519, 631-659'))
    print('Lookup by repeat', areas, 'Mean', mean)
    return records, criteria


# Phase 1 names/transformations, revised using Phase 2 and the current extractor.
POLICIES = {
    'Index': ('Patient + index Encounter', 'Discharge snapshot, UTC calendar dates for age and length',
              'Index and its subject only', 'History of edits unavailable', '208-254,265-266,280-289'),
    'Lab': ('Observation', 'Effective in [A,D], final and issued by D',
            'Stay ownership rule', 'Component counts and unissued results omitted', '133-160,237-238,280-281'),
    'Band': ('Observation', 'Effective in [A,D], final and issued by D',
             'Stay ownership rule', 'Code string and unit only, no system or category check', '133-160,271-274,294-297'),
    'Order': ('MedicationRequest + optional Medication', 'Authored in [A,D], accepted order intent and status, both versions checked',
              'Stay ownership rule', 'Orders only, no administration or dose trend', '41-54,102-108,133-160,261-263,282-298'),
    'Prior': ('Encounter', 'Start in [A minus 365 days,A), finished with end by A',
              'Same patient, exclude index', 'Visit counts depend on capture and classification', '163-182,283-285'),
    'Inpatient': ('Encounter', 'Prior window, finished non-SNF IMP ending before index chain',
                  'Same patient, walk back through touching or overlapping IMP segments', 'Positive gaps stay separate', '163-182,285'),
    'Dx': ('Condition + index Encounter', 'Onset AND recorded by D, abatement absent or at/after A, plus index reason',
           'Patient history across visits', 'Heuristic coding, no validated crosswalk', '55-99,184-194,267-277,303-324'),
    'ED': ('Encounter', 'Finished EMER, start before A, known end in [A minus 24 h,D]',
           'Same patient, overlap through admission allowed', 'Temporal association only', '196-204,291-292'),
    'Excluded': ('No extraction', 'No Odoo window', 'None', 'Unavailable, omitted from platform payload', 'No extraction')
}
RULES = ['Index','Lab','Order','Prior','Prior','Inpatient','Dx','Order','Index','Index','Order','ED','ED',
         'Dx','Dx','Dx','Band','Band'] + ['Order']*8 + ['Excluded']*4
NOTES = """# Final mapping from UCI to the Odoo extraction policy

Rows follow the Phase 1 numbering. The first 26 are in actual platform input order. The four omitted inputs appear last. Full position gives the separate 30-column artifact order. There is one exact encoding conditional on accepted values, 25 approximate mappings and four exclusions. Exact encoding does not imply equivalent clinical recording.

## Reading the table

A and D are the individual index admission and discharge in UTC. Compare instants with the stored fractions (up to nine digits). All supplied source versions must be available by D. A later Patient or index version blocks scoring. Ignore later versions of other resources. Missing meta.lastUpdated leaves availability uncertain. The importer stores source_updated and time_fractions and takes the later supplied timestamp for a request and its referenced Medication. This snapshot cannot recover prior versions or true ingestion time.

Scoring requires a finished, non-SNF acute IMP with an end, known birth date, accepted male/female code and no recorded death by D. The diabetes diagnosis, 1–14 day stay, lab and medication checks distinguish local eligibility from demonstration-only use. Old imports need source reimport to recover previously discarded fields.

Stay ownership requires the same patient and the index encounter link. A missing link is allowed only if no competing visit covers the fact instant, including open visits. Ignore planned, cancelled, entered-in-error and detectably late competing visits. A link to another encounter always excludes the fact. Observation.effectiveDateTime supplies clinical time and Observation.issued supplies release time. Both are needed, even for counts. No issue time or a non-final status excludes a result. A1c ties use the later record ID. Glucose and A1c require the specified quantity units.

Accepted request intents are order, original-order, reflex-order, filler-order and instance-order. Status must be active, on-hold, completed or stopped. Match lowercased display substrings with combinations taking precedence, union across orders. Rare means the other 15 of the original 23 drug fields. No display match may coexist with a counted medication code. Up and down are UCI statuses unavailable from this method.

Prior visits use 365 elapsed days. For IMP, move the continuity boundary back from admission across earlier non-SNF inpatient segments with open ends or ends touching or crossing the boundary. Exclude connected segments. A completed ED ending at admission may count in both the emergency history and admission proxy. The Synthea 24-hour episode merger is separate.

For diagnosis history filter non-diagnosis display suffixes. Use the index reason first if present, then recorded during-stay diagnoses in increasing time and ID order, then earlier active diagnoses in reverse order. Deduplicate the ranks by code. Counts instead use system and code, including a qualifying primary reason. UCI groups ICD-9. Odoo uses ICD-10 prefixes or first matching display keywords, else other.

N means numeric or binary with training median for genuine nulls. Explicit zeros remain zeros. K means categorical with allowed named levels, one-hot encoding and rare grouping. No categorical imputation. Missing evidence can reflect incomplete capture. Missing required source fields can fail import before scoring. No excluded feature is sent as a placeholder.

Field abbreviations expand from Bundle.entry[].resource. PT = Patient / ehealth.patient, E = Encounter / ehealth.encounter, L = Observation / ehealth.observation, Cdx = Condition / ehealth.condition, Rx = MedicationRequest / ehealth.medication.request. Rx coding uses medicationCodeableConcept.coding or medicationReference to Medication.code.coding. For stay facts, subject.reference and encounter.reference determine identity and attribution. Code means the relevant coding including system, code and display where supplied.

Sources include the Phase 1 R04 table, Phase 2 lines 15–63, ml/src/uci_preprocessing.py lines 79–103 and 158–195, ml/models/uci_readmission_v1/metadata.json and the addon services fhir_mapping.py lines 164–419 and 651–685, fhir_importer.py, readmission_model_contract.json and readmission_risk.py. Extractor line numbers below refer to readmission_risk.py after Phase 2.
"""


def mapping():
    audit = read(DOCS / REPORTS[0]).split('## R04 ')[1].split('## R05 ')[0]
    rows = [line.strip('|').split('|') for line in audit.splitlines() if re.match(r'^\|\d+\|', line)]
    meta = obj(ROOT / 'ml/models/uci_readmission_v1/metadata.json')['artifacts']
    full = meta['full.joblib']['input_features']
    platform = meta['platform.joblib']['input_features']
    contract = obj(ROOT / 'odoo/custom_addons/ehealth_core/services/readmission_model_contract.json')
    check(platform == [f['name'] for f in contract['features']], 'Platform contract')
    out = []
    for cols, policy in zip(rows, RULES, strict=True):
        num, key, meaning, uci, fhir, odoo, transform, _, absence, _, _ = cols
        key = key.strip(chr(96))
        idx = int(num)
        resource, timing, attribution, limitation, source = POLICIES[policy]
        if policy in ('Lab', 'Band'):
            fhir += ', issued, status, encounter.reference'
            odoo += ', issued_datetime, status, encounter link'
        elif policy == 'Order':
            fhir += ', intent, status, encounter.reference'
            odoo += ', intent, status, encounter link'
            if idx != 3:
                limitation += '. Missing display may mask exposure'
        elif policy in ('Prior','Inpatient','ED'):
            fhir += ', status' + (', period.end' if idx <= 6 else '')
            odoo += ', status' + (', period_end' if idx <= 6 else '')
        elif policy == 'Dx':
            fhir += ' (onsetDateTime, recordedDate, abatementDateTime)'
            odoo += ' (onset_datetime, recorded_datetime, abatement_datetime)'
        if idx == 6:
            transform = 'Count separate prior IMP visits except reason 25675004 and current continuity chain'
        if idx == 18:
            transform = '4548-4 quantity %, latest effective instant then ID, >8, else >7, else norm'
        out.append(dict(row=idx, full_position=full.index(key)+1, input=key, meaning=meaning,
            uci_variable=uci, supported=idx <= 26, fidelity='Excluded' if idx>26 else 'Exact for accepted codes'
            if idx == 10 else 'Approximate', resource=resource, fhir=fhir, odoo=odoo, transformation=transform,
            policy=policy, time_rule=timing, attribution=attribution, missing=absence, limitation=limitation,
            extractor_lines=source, availability='Latest supplied version by D, absent timestamp unknown'
            if idx<=26 else 'Unavailable'))
    check([r['input'] for r in out[:26]] == platform and sorted(r['input'] for r in out) == sorted(full)
          and len(full) == 30 and [r['row'] for r in out] == list(range(1,31)), 'Mapping and order')
    return out


def mapping_md(rows):
    sections = [NOTES]
    for title, fields in [
            ('Features and transformations', 'row full_position input uci_variable fidelity transformation missing'),
            ('Source fields', 'row input resource fhir odoo'),
            ('Availability and attribution', 'row input policy time_rule attribution limitation extractor_lines')]:
        keys = fields.split()
        sections.extend(['## ' + title, '', '| ' + ' | '.join(k.replace('_',' ').title() for k in keys) + ' |',
                         '|' + '---|' * len(keys)])
        for row in rows:
            sections.append('| ' + ' | '.join(str(row[k]) for k in keys) + ' |')
        sections.append('')
    return '\n'.join(sections)


def export():
    before = inventory()
    hist = obj(STAGE / 'dataset.json')
    df, batches = sx.load_stage(SEEDS, RAW)
    vol = sx.volume_and_labels(df, batches)
    mechanisms = sx.mechanisms(df)
    check(vol == hist['volume_and_labels'] and mechanisms == hist['mechanisms'], 'Historical aggregates')
    check(sx.univariate_screen(df)['flagged'] == hist['leakage_audit']['univariate_screen']['flagged'],
          'Historical univariate flag')
    features = mapping()
    folds, criteria = folds_and_criteria(df, hist, vol, mechanisms)
    runs, ledger = batches_and_events(batches, hist)
    tables = dict(synthea_batches=runs, synthea_cohort_flow=flow_table(runs, vol),
                  synthea_fold_distribution=folds, synthea_event_accounting=event_table(ledger),
                  synthea_protocol_criteria=criteria, final_feature_mapping=features)
    OUT.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=OUT) as temp:
        folder = Path(temp)
        for name, rows in tables.items():
            path = folder / (name + '.csv')
            with path.open('w', encoding='utf-8', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            with path.open(encoding='utf-8', newline='') as stream:
                check(list(csv.DictReader(stream)) == [{k: str(v) for k,v in r.items()} for r in rows], name)
        (folder / 'final_feature_mapping.md').write_text(mapping_md(features), encoding='utf-8')
        check(before == inventory(), 'Historical inputs changed')
        for path in folder.iterdir():
            path.replace(OUT / path.name)
    check(before == inventory(), 'Integrity after export')
    print('Verified row counts', {name: len(rows) for name, rows in tables.items()})
    print('Unchanged historical file hashes', len(before))


def package():
    phase3 = RESULTS / 'thesis_phase3'
    files = [DOCS / name for name in REPORTS]
    files += [phase3 / name for name in ('precision_recall_curve.png', 'precision_recall_curve.pdf',
        'precision_recall_curve.svg', 'cross_validation_metrics.md', 'cross_validation_metrics.csv',
        'threshold_metrics.csv', 'evaluation_summary.json')]
    files += [OUT / name for name in ('synthea_batches.csv', 'synthea_cohort_flow.csv',
        'synthea_fold_distribution.csv', 'synthea_event_accounting.csv', 'synthea_protocol_criteria.csv',
        'final_feature_mapping.csv', 'final_feature_mapping.md')]
    members = {p.relative_to(ROOT).as_posix(): p for p in files}
    check(len(members) == 19 and all(p.resolve() == p for p in files), 'Unexpected package path')
    # The Phase 1 citations contain the five generation run filenames, never subject UUIDs.
    allowed = {obj(next((RAW / sx.run_name(s) / 'metadata').glob('*.json')))['runID'].replace('-', '_')
               for s in SEEDS}
    identifiers = re.compile(r'[0-9a-f]{8}[-_][0-9a-f]{4}[-_][0-9a-f]{4}[-_][0-9a-f]{4}[-_][0-9a-f]{12}\b', re.I)
    secrets = re.compile(r'(?i)-----BEGIN .*PRIVATE KEY|(?:api[_-]?key|password|access_token)\s*[:=]\s*\S+')
    for path in files:
        if path.suffix not in ('.pdf', '.png'):
            content = read(path)
            check(not secrets.search(content) and not (set(identifiers.findall(content)) - allowed),
                  'Unexpected identifier or secret in package')
    output = ROOT / 'thesis_final_evidence_package.zip'
    with TemporaryDirectory(dir=OUT) as temp:
        archive = Path(temp) / output.name
        with ZipFile(archive, 'w', compression=ZIP_DEFLATED, compresslevel=9) as z:
            for name, path in members.items():
                z.write(path, name)
        with ZipFile(archive) as z:
            check(z.namelist() == list(members) and z.testzip() is None, 'ZIP inventory or CRC')
            for name, path in members.items():
                check(z.read(name) == path.read_bytes(), 'ZIP content')
                print(name)
        archive.replace(output)
    print(output, output.stat().st_size, 'bytes', digest(output))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--package', action='store_true', help='Package the reviewed reports and tables only')
    if parser.parse_args().package:
        package()
    else:
        export()
