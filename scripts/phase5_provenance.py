"""Check Provenance.recorded for coded inpatient discharges using explicit target links only."""
from collections import Counter
from datetime import timedelta
import gc
import json

from phase5_disposition import discover, MAIN, OUT, ref, save


def timing(bundle, meta):
    resources = [entry['resource'] for entry in bundle['entry']]
    patients = [r for r in resources if r['resourceType'] == 'Patient']
    if not patients:
        return []
    patient, = patients
    encounters = [r for r in resources if r['resourceType'] == 'Encounter' and r['class']['code'] == 'IMP']
    coded = {r['id'] for r in encounters if any(c.get('code') for c in
             r.get('hospitalization', {}).get('dischargeDisposition', {}).get('coding', []))}
    if not coded:
        return []
    # Independently find eligible terminal encounters, using only the history of this patient.
    end, _, cutoff = ref.analysis_window(meta)
    death = ref.parse_instant(patient.get('deceasedDateTime'))[0]
    intervals = []
    for r in encounters:
        if ref.snomed_coding(r.get('reasonCode'))[0] != ref.SNF_REASON:
            intervals.append((ref.parse_instant(r['period']['start'])[0],
                              ref.parse_instant(r['period']['end'])[0], r['id']))
    stays = []
    for start, stop, key in sorted(intervals, key=lambda v: v[0]):
        if not stays or start > stays[-1][1] + timedelta(days=1):
            stays.append([start, stop, key])
        elif stop >= stays[-1][1]:
            stays[-1][1:] = [stop, key]
    eligible = {key for start, stop, key in stays if start >= cutoff and
                (not death or death > stop) and stop + timedelta(days=30) <= end}
    targets = {}
    for r in resources:
        if r['resourceType'] == 'Provenance':
            recorded = ref.parse_instant(r.get('recorded'))[0]
            if recorded:
                for target in r.get('target', []):
                    url = target.get('reference')
                    targets[url] = min(targets.get(url, recorded), recorded)
    result = []
    for entry in bundle['entry']:
        r = entry['resource']
        if r['resourceType'] == 'Encounter' and r['id'] in coded:
            stop = ref.parse_instant(r['period']['end'])[0]
            stamps = [targets[k] for k in (entry['fullUrl'], 'Encounter/' + r['id']) if k in targets]
            when = 'unknown' if not stamps else 'by_end' if min(stamps) <= stop else 'after_end'
            result.append(('IMP', when))
            if r['id'] in eligible:
                result.append(('eligible_terminal', when))
    return result


def main():
    gc.disable()
    counts = {}
    for name, (folder, meta) in discover().items():
        stats = Counter()
        for path in sorted(folder.glob('*.json')):
            buf = path.read_bytes()
            if b'dischargeDisposition' in buf:
                stats.update(timing(json.loads(buf), meta))
        print(name, stats, flush=True)
        counts[name] = stats
    counts['main_total'] = sum((counts[k] for k in MAIN), Counter())
    rows = []
    for name, stats in counts.items():
        for scope in ['IMP', 'eligible_terminal']:
            vals = {k: stats[scope,k] for k in ['by_end', 'after_end', 'unknown']}
            rows.append(dict(dataset=name, scope=scope, coded=sum(vals.values()), **vals))
    OUT.mkdir(parents=True, exist_ok=True)
    save('provenance', rows)
    (OUT / 'provenance.json').write_text(json.dumps(rows, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
