"""Census of Synthea exports. Only aggregate output. No database access."""
import argparse
import csv
import gc
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import timedelta

import analyze_synthea_fhir as ref

ROOT = ref.PROJECT_ROOT
OUT = ROOT / 'ml/results/thesis_phase5'
MAIN = [f'main_{n}' for n in range(42, 47)]
SCOPES = ['all', 'IMP', 'acute', 'eligible_components', 'eligible_first', 'eligible_terminal']


def discover():
    sibling = ROOT.parent / 'data'
    sources = {}
    for prefix, base in [('main', sibling / 'synthea_raw'), ('check', sibling / 'synthea_checks'),
                         ('superseded', sibling / 'synthea_superseded'), ('pilot', ROOT / 'data/synthea/raw')]:
        for folder in sorted(base.glob('*/fhir')):
            meta = ref.read_run_metadata(folder)
            name = prefix + '_' + (folder.parent.name if prefix == 'check' else str(meta['seed']))
            if name in sources:
                raise ValueError('Duplicate dataset name')
            sources[name] = (folder, meta)
    sample = ROOT / 'data/synthea/fhir/p1000_seed42_n15'
    if sample.exists():
        sources['sample_15'] = sample, sources['main_42'][1]
    if not set(MAIN) <= sources.keys():
        raise ValueError('Expected all five Phase 4 runs')
    return sources


def measure(stats, codes, res, bundle_time):
    hosp = res.get('hospitalization') or {}
    dd = hosp.get('dischargeDisposition') or {}
    end = ref.parse_instant((res.get('period') or {}).get('end'))[0]
    stats['n'] += 1
    stats['finished'] += res.get('status') == 'finished'
    stats['end'] += end is not None
    stats['field'] += 'dischargeDisposition' in hosp
    values = {(v.get('system') or '', v.get('code'), v.get('display') or '')
              for v in dd.get('coding', []) if v.get('code')}
    stats['coded'] += bool(values)
    stats['text_only'] += bool(dd.get('text') and not values)
    stats['uncoded'] += not values
    codes.update(values)
    for field, value in [('updated', res.get('meta', {}).get('lastUpdated')), ('bundle', bundle_time)]:
        instant = ref.parse_instant(value)[0]
        if instant and end:
            stats[field + '_timed'] += 1
            if values:
                stats[field + ('_by_end' if instant <= end else '_later')] += 1
    if values:
        stats['dd_extension'] += bool(dd.get('extension'))
        stats['status_history'] += bool(res.get('statusHistory'))
        stats['version_id'] += bool(res.get('meta', {}).get('versionId'))


def inspect(item):
    name, (folder, meta) = item
    data_end, years, cutoff = ref.analysis_window(meta)
    stats = {s: Counter() for s in SCOPES}
    codes = {s: Counter() for s in SCOPES}
    seen, people, eligible = set(), set(), set()
    paths = sorted(folder.glob('*.json'))
    for path in paths:
        # The exporter writes one patient with their entire history per transaction.
        bundle = json.loads(path.read_bytes())
        if bundle['resourceType'] != 'Bundle':
            raise ValueError('Unexpected FHIR format')
        entries = bundle['entry']
        index, enc, data = {}, {}, ref.Dataset()
        for entry in entries:
            r = entry['resource']
            if r['resourceType'] == 'Patient':
                ref.load_patient(data, r)
                index[entry['fullUrl']] = index['Patient/' + r['id']] = ('Patient', r['id'])
            if r['resourceType'] == 'Encounter':
                ref_id = r['id']
                if ref_id in enc or ref_id in seen:
                    raise ValueError('Duplicate encounter')
                enc[ref_id] = r
        if not data.patients and not enc:
            continue
        if len(data.patients) != 1 or people.intersection(data.patients):
            raise ValueError('Expected unique patient bundle')
        people.update(data.patients)
        patient, = data.patients

        def record(scope, r):
            measure(stats[scope], codes[scope], r, bundle.get('timestamp'))

        acute = []
        for r in enc.values():
            record('all', r)
            if r['class']['code'] != 'IMP':
                continue
            record('IMP', r)
            ref.load_encounter(data, r, index, seen)
            e = data.encounters[-1]
            if e.patient_id != patient or not e.start or not e.end:
                raise ValueError('Incomplete inpatient')
            if e.is_acute_inpatient:
                record('acute', r)
                acute.append(e)
        episodes = ref.build_episodes(acute, timedelta(hours=24))
        for row, ep in ref.label_episodes(patient, episodes, data.patients[patient]['death'],
                                          cutoff, data_end, timedelta(days=30)):
            if row['index_eligible']:
                eligible.add((patient, ep.first.id))
                for e in ep.encounters:
                    record('eligible_components', enc[e.id])
                record('eligible_first', enc[ep.first.id])
                terminal = [e for e in ep.encounters if e.end == ep.end]
                record('eligible_terminal', enc[terminal[-1].id])
                stats['eligible_terminal']['end_ties'] += len(terminal) > 1
    if name != 'sample_15' and len(people) != meta['patientCount']:
        raise ValueError('Patient count mismatch')
    checked = False
    saved = ROOT / 'data/processed' / folder.parent.name / 'readmission_analysis.csv'
    if name in MAIN and saved.exists():
        with saved.open(encoding='utf-8-sig') as f:
            original = {(r['patient_id'], r['encounter_id']) for r in csv.DictReader(f) if r['index_eligible'] == '1'}
        if original != eligible:
            raise ValueError('Phase 4 index mismatch')
        checked = True
    info = dict(dataset=name, files=len(paths), patients=len(people), seed=meta['seed'],
                clinician_seed=meta['clinicianSeed'], reference=meta['referenceTime'], end=meta['endTime'],
                history=years, threads=meta['generatorThreads'], saved_keys_checked=checked)
    print(name, len(eligible), stats['eligible_terminal'], codes['all'], flush=True)
    return info, stats, codes


def save(name, rows):
    with (OUT / (name + '.csv')).open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers', type=int, default=3)
    args = parser.parse_args()
    if args.workers == 1:
        results = list(map(inspect, discover().items()))
    else:
        with ProcessPoolExecutor(args.workers, initializer=gc.disable) as pool:
            results = list(pool.map(inspect, discover().items()))
    primary = [r for r in results if r[0]['dataset'] in MAIN]
    totals = [{s: sum((r[i][s] for r in primary), Counter()) for s in SCOPES} for i in [1, 2]]
    if totals[0]['eligible_terminal']['n'] != 9710:
        raise ValueError('Historical cohort size differs')
    inputs = [item[0] for item in results]
    coverage, values = [], []
    keys = ('n finished end field coded text_only uncoded updated_timed updated_by_end updated_later '
            'bundle_timed bundle_by_end bundle_later dd_extension status_history version_id end_ties').split()
    for info, stats, codes in results + [({'dataset': 'main_total'}, *totals)]:
        for s in SCOPES:
            a = stats[s]
            coverage.append(dict(dataset=info['dataset'], scope=s, **{k: a[k] for k in keys},
                                 percent=100*a['coded']/a['n'] if a['n'] else None))
            for (system, code, display), n in sorted(codes[s].items()):
                values.append(dict(dataset=info['dataset'], scope=s, system=system, code=code, display=display, n=n))
    OUT.mkdir(exist_ok=True, parents=True)
    tables = dict(fhir_inputs=inputs, fhir_coverage=coverage, fhir_codes=values)
    for name, rows in tables.items():
        save(name, rows)
    (OUT / 'fhir.json').write_text(json.dumps(tables, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
