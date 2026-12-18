"""Phase 2 local validation. Only run on a newly initialized disposable eh_phase2 database.

Install ehealth_core first. Use --mode sample on an empty database, then --mode replay on
that same database with --baseline-builder pointing to the preserved original readmission_risk.py
and its adjacent contract. Use --mode fixtures on a separate empty database with a loopback API.
All outputs are aggregate. See docs/thesis_phase2_odoo_validation.md.
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
ADDON = ROOT / 'odoo/custom_addons/ehealth_core'
MODEL = ROOT / 'ml/models/uci_readmission_v1/platform.joblib'
SAMPLE = ROOT / 'data/synthea/fhir/p1000_seed42_n15'
MODELS = {'Patient': 'ehealth.patient', 'Encounter': 'ehealth.encounter',
          'Condition': 'ehealth.condition', 'Observation': 'ehealth.observation',
          'MedicationRequest': 'ehealth.medication.request'}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def sample_graph():
    manifest = read(SAMPLE.with_suffix('.manifest.json'))
    files = sorted(SAMPLE.glob('*.json'))
    assert len(files) == len(manifest['files']) == 15
    original = [read(ROOT / f'data/processed/fhir_import/p1000_seed42_n15_run{i}.json') for i in (1, 2)]
    graph = []
    for path, item in zip(files, manifest['files']):
        digest = sha(path.read_bytes())
        assert path.name == item['filename'] and digest == item['sha256']
        assert all(any(b['filename'] == path.name and b['sha256'] == digest for b in run['bundles'])
                   for run in original)
        graph.append(read(path))
    assert sum(len(b['entry']) for b in graph) == 28911
    return files, graph


def verify_graph(env, bundles):
    """Resolve raw links independent of the mapper and compare every persisted edge."""
    edges = Counter()
    identities = {}
    sources = {kind: {} for kind in MODELS}
    for data in bundles:
        index = {}
        for entry in data['entry']:
            raw = entry['resource']
            kind, key = raw['resourceType'], raw['id']
            index[entry['fullUrl']] = index[kind + '/' + key] = raw
            if kind in MODELS:
                assert key not in sources[kind]
                sources[kind][key] = (raw, index)
    for kind, model in MODELS.items():
        records = env[model].search([])
        assert len(records) == len(sources[kind])
        for record in records:
            key = record.fhir_id
            raw, index = sources[kind][key]
            assert (kind, key) not in identities
            identities[kind, key] = record.id
            if kind == 'Patient':
                continue
            specs = [('subject', 'Patient', 'patient_id')]
            if kind != 'Encounter':
                specs.append(('encounter', 'Encounter', 'encounter_id'))
            if kind == 'MedicationRequest':
                specs.extend([('reasonReference', 'Condition', 'reason_condition_id'),
                              ('medicationReference', 'Medication', 'medication_fhir_id')])
            for name, target, field in specs:
                source = raw.get(name)
                if not source:
                    assert not record[field]
                    continue
                if name == 'reasonReference':
                    assert len(source) == 1
                    source = source[0]
                linked = index.get(source['reference'])
                assert linked and linked['resourceType'] == target
                if target == 'Medication':
                    assert record[field] == linked['id']
                    assert any(code['code'] == record.medication_code and code['system'] == record.medication_code_system
                               for code in linked['code']['coding'])
                else:
                    assert record[field].fhir_id == linked['id']
                    if target != 'Patient':
                        assert record[field].patient_id == record.patient_id
                edges[kind + '.' + name] += 1
            if kind == 'Observation':
                assert bool(record.issued_datetime) == bool(raw.get('issued'))
                if raw.get('issued'):
                    stamp = datetime.fromisoformat(raw['issued']).astimezone(timezone.utc)
                    assert record.issued_datetime == stamp.replace(tzinfo=None, microsecond=0)
                    digits = re.search(r'\.(\d+)', raw['issued'])
                    ns = int(digits[1].ljust(9, '0')) if digits else 0
                    assert (record.time_fractions or {}).get('issued_datetime', 0) == ns
    return identities, edges


def sample(registry):
    from odoo.addons.ehealth_core.services.fhir_batch_import import FhirBatchImport
    files, graph = sample_graph()
    print('verified files', len(files), 'manifest SHA256', sha(SAMPLE.with_suffix('.manifest.json').read_bytes()))
    previous = None
    for outcome in ('created', 'unchanged', 'wizard'):
        with registry.cursor() as cr:
            env = admin(cr)
            if previous is None:
                assert all(not env[model].search_count([]) for model in MODELS.values())
            if outcome == 'wizard':
                wizard = env['ehealth.fhir.import.wizard'].create({'source': 'folder', 'folder': SAMPLE.name})
                start = time.perf_counter()
                wizard.action_import()
                elapsed = time.perf_counter() - start
                assert not wizard.failed_count and len(wizard.line_ids) == 15
                assert all(line.state == 'imported' for line in wizard.line_ids)
                print('wizard action seconds', round(elapsed, 3), wizard.summary)
                env.invalidate_all()
                assert verify_graph(env, graph)[0] == previous
                cr.rollback()
            else:
                report = FhirBatchImport(env).import_files(files)
                totals = report.as_dict()['totals']
                assert not report.failed and totals['entries'] == 28911 and totals['resources'] == 16485
                assert sum(v[outcome] for v in totals['outcomes'].values()) == 16485
                print(outcome, totals)
                cr.commit()
        with registry.cursor() as cr:
            env = admin(cr)
            ids, links = verify_graph(env, graph)
            assert len(ids) == 16485 and sum(links.values()) == 31215
            if previous is not None:
                assert previous == ids
            previous = ids
            print('fresh read', len(ids), 'edges', sum(links.values()), dict(links),
                  'components', env['ehealth.observation.component'].search_count([]))


ML_PYTHON = ROOT / '.venv-ml/Scripts/python.exe'
DIGEST = '936d5992cd97bfe9cd811ff82622eef6a6348d47adf6f6acd3a1030df9bd9419'
VERSION = 'uci_readmission_v1'
TOLERANCE = 1e-6


def direct(rows):
    """Run in the isolated ML interpreter, without using the service's score helper."""
    assert sha(MODEL.read_bytes()) == DIGEST
    program = """
import json, joblib, sys, pandas as pd
model = joblib.load(sys.argv[1])
rows = json.load(sys.stdin)
assert list(model.classes_) == [0, 1]
columns = list(model.named_steps['preprocess'].feature_names_in_)
assert all(list(row) == columns for row in rows)
print(json.dumps(model.predict_proba(pd.DataFrame(rows, columns=columns))[:, 1].tolist()))
"""
    result = subprocess.run([ML_PYTHON, '-B', '-c', program, MODEL], input=json.dumps(rows),
                            stdout=subprocess.PIPE, text=True, check=True, timeout=240)
    return json.loads(result.stdout)


def replay(registry, old_path):
    """Historical comparison requires the exact pre-change builder and its contract."""
    from odoo.addons.ehealth_core.services.fhir_importer import FhirImporter
    import importlib.util
    assert sha(old_path.read_bytes()) == '169f1d5e9cfed3f7fe13b8ea508f53a96f67403d9e78edbd35b32e30ca7e8303'
    assert (old_path.parent / 'readmission_model_contract.json').read_bytes() == (
        ADDON / 'services/readmission_model_contract.json').read_bytes()
    spec = importlib.util.spec_from_file_location('phase1_builder', old_path)
    old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    history = read(ROOT / 'ml/results/final_validation/e2e_odoo.json')
    archived = history['scored']
    with registry.cursor() as cr:
        env = admin(cr)
        files, graph = sample_graph()
        previous, links = verify_graph(env, graph)
        assert len(previous) == 16485 and sum(links.values()) == 31215
        from odoo.addons.ehealth_core.services.fhir_batch_import import FhirBatchImport
        batch = FhirBatchImport(env).import_files(files)
        assert not batch.failed and sum(v['unchanged'] for v in batch.as_dict()['totals']['outcomes'].values()) == 16485
        print('pre-replay unchanged verification', batch.resources, 'seconds', round(batch.seconds, 3))
        # Hypothesis about the composition of the old database, verified by full vector matching.
        for suffix in 'abc':
            FhirImporter(env).import_bundle(read(ADDON / f'tests/data/synthea_bundle_patient_{suffix}.json'))
        visits = env['ehealth.encounter'].search([('encounter_class', '=', 'IMP'), ('period_end', '!=', False)],
                                                  order='period_start')
        old_builder = old.ReadmissionFeatureBuilder(env)
        before, after = [], []
        for visit in visits:
            prior = old_builder.eligibility(visit)
            current = visit._check_readmission_prediction_eligibility()
            assert prior['scorable'] == current['scorable']
            if prior['scorable']:
                before.append(old_builder.features(visit))
                after.append(visit._readmission_features())
        print('replay examined, scorable', len(visits), len(before))
        assert len(visits) == history['encounters_checked'] and len(before) == len(archived)
        overlap = Counter(old.feature_hash(row) for row in before) & Counter(item['input_hash'] for item in archived)
        print('matching historical vector hashes with multiplicity', sum(overlap.values()))
        assert sum(overlap.values()) == len(archived)
        scores = direct(before + after)
        n = len(before)
        assert Counter((old.feature_hash(row), round(s, 4)) for row, s in zip(before, scores[:n])) == Counter(
            (item['input_hash'], item['stored_score']) for item in archived)
        changed = Counter(k for a, b in zip(before, after) for k in a if a[k] != b[k])
        print('changed vectors', sum(a != b for a, b in zip(before, after)), 'fields', dict(changed))
        print('aggregate feature deltas', {k: sum(b[k] - a[k] for a, b in zip(before, after))
                                          for k in changed if isinstance(before[0][k], int)})
        print('changed raw / rounded scores', sum(a != b for a, b in zip(scores, scores[n:])),
              sum(round(a, 4) != round(b, 4) for a, b in zip(scores, scores[n:])),
              'max absolute delta', max(abs(a - b) for a, b in zip(scores, scores[n:])))
        print('locally eligible after', sum(v._check_readmission_prediction_eligibility()['eligible'] for v in visits))
        cr.rollback()


def fixture_sets():
    """Namespace the JSON only. Leave hand-specified expectations independent of import and extraction."""
    sys.path.insert(0, str(ADDON / 'tests'))
    from phase2_cases import cases
    for i, (label, data, expected, eligible) in enumerate(cases()):
        prefix = f'case{i}-'
        data = json.loads(json.dumps(data))  # break shared references
        for entry in data['entry']:
            raw = entry['resource']
            raw['id'] = prefix + raw['id']
            path = raw['resourceType'] + '/' + raw['id']
            entry['request']['url'] = path
            entry['fullUrl'] = 'https://example.invalid/fhir/' + path
            for ref in [raw.get('subject'), raw.get('encounter'), raw.get('medicationReference'),
                        *raw.get('reasonReference', [])]:
                if ref:
                    kind, key = ref['reference'].split('/')
                    ref['reference'] = kind + '/' + prefix + key
        yield label, prefix + 'index', data, expected, eligible


def fixtures(registry, port):
    import requests
    from odoo.addons.ehealth_core.services.fhir_batch_import import FhirBatchImport
    from odoo.exceptions import UserError
    checks = list(fixture_sets())
    wanted = [row for _, _, _, row, _ in checks if row is not None]
    predictions = iter(direct(wanted))
    url = f'http://127.0.0.1:{port}'
    health = requests.get(url + '/health', timeout=10).json()
    assert health['model_version'] == VERSION and health['n_features'] == 26
    assert health['artifact_sha256'] == DIGEST
    # Observe the actual HTTP exchange, forwarding every request to the original transport.
    send = requests.Session.send
    calls = []

    def observe(session, request, **kwargs):
        assert request.url == url + '/predict' and request.method == 'POST'
        response = send(session, request, **kwargs)
        calls.append((json.loads(request.body), response.json()))
        return response

    with registry.cursor() as cr:
        env = admin(cr)
        assert all(not env[model].search_count([]) for model in MODELS.values())
        env['ir.config_parameter'].sudo().set_param('ehealth_core.ml_service_url', url)
        batch = FhirBatchImport(env)
        for label, _, data, _, _ in checks:
            assert not batch.import_data(label + '.json', json.dumps(data).encode()).failed
        cr.commit()

    persisted = {}
    differences = []
    scores = {}
    with registry.cursor() as cr:
        env = admin(cr)
        ids, edges = verify_graph(env, [data for _, _, data, _, _ in checks])
        print('fixture graph', len(ids), 'records', sum(edges.values()), 'scoped edges')
        requests.Session.send = observe
        try:
            for label, key, _, row, eligible in checks:
                visit = env['ehealth.encounter'].browse(ids['Encounter', key])
                check = visit._check_readmission_prediction_eligibility()
                assert check['scorable'] == (row is not None) and check['eligible'] == eligible, label
                count = len(calls)
                if row is None:
                    before = state(visit)
                    try:
                        visit.action_calculate_readmission_risk()
                    except UserError:
                        pass
                    else:
                        raise AssertionError(label)
                    assert len(calls) == count and state(visit) == before, label
                    persisted[visit.id] = before
                    continue
                vector = visit._readmission_features()
                assert list(vector) == list(row) and len(row) == 26 and vector == row, label
                assert all(type(vector[k]) is type(row[k]) for k in row), label
                score = next(predictions)
                visit.action_calculate_readmission_risk()
                assert len(calls) == count + 1
                payload, response = calls[-1]
                assert payload == {'features': row} and list(payload['features']) == list(row)
                assert response['model_version'] == VERSION and response['model_artifact_sha256'] == DIGEST
                assert response['n_features'] == 26
                differences.append(abs(response['risk_score'] - score))
                assert differences[-1] <= TOLERANCE, label
                scores[label] = response['risk_score']
                assert visit.readmission_risk_score == round(score, 4), label
                assert visit.readmission_model_artifact == DIGEST and visit.readmission_model_version == VERSION
                assert visit.readmission_feature_hash == sha(json.dumps(row, sort_keys=True, separators=(',', ':')).encode())
                assert visit.readmission_feature_cutoff == datetime(2025, 1, 5)
                assert visit.readmission_cutoff_ns == (500000000 if label.startswith('nano_') else 0)
                assert visit.readmission_scored_at and bool(visit.readmission_score_note) != eligible
                assert visit.readmission_score_basis == ('uci_population' if eligible else 'demonstration_only')
                persisted[visit.id] = state(visit)
        finally:
            requests.Session.send = send
        cr.commit()
    with registry.cursor() as cr:
        env = admin(cr)
        for record_id, expected in persisted.items():
            assert state(env['ehealth.encounter'].browse(record_id)) == expected
    print('cases, scored, eligible, blocked, feature checks, HTTP calls, fresh reads, max delta',
          len(checks), len(wanted), sum(item[-1] for item in checks), len(checks) - len(wanted),
          26 * len(wanted), len(calls), len(persisted), max(differences))
    for group in [('lab_absent', 'lab_late', 'lab_half', 'lab_early'),
                  ('ed_absent', 'ed_open', 'ed_future', 'ed_half', 'ed_24h'),
                  ('rx_absent', 'rx_late', 'rx_half', 'rx_early'),
                  ('dx_absent', 'dx_onset', 'dx_recorded', 'dx_early'),
                  ('normal', 'imp_open', 'imp_future', 'imp_gap24'),
                  ('extra_absent', 'extra_late', 'extra_timely'),
                  ('normal', 'outpatient_overlap', 'outpatient_future', 'outpatient_before')]:
        assert all(scores[key] == scores[group[0]] for key in group[:-1])
        print(group[0], 'baseline and variants', scores[group[0]], 'control', scores[group[-1]])


def state(visit):
    return tuple(visit[field] for field in sorted(visit._fields) if field.startswith('readmission_'))


def admin(cr):
    from odoo import api, SUPERUSER_ID
    env = api.Environment(cr, SUPERUSER_ID, {})
    return env(user=env.ref('base.user_admin').id)


def main():
    if not __debug__:
        raise RuntimeError('Validation requires Python assertions')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--database', required=True)
    parser.add_argument('--mode', choices=['sample', 'fixtures', 'replay'], required=True)
    parser.add_argument('--port', type=int, default=18091)
    parser.add_argument('--baseline-builder', type=Path)
    args = parser.parse_args()
    if args.mode == 'replay' and args.baseline_builder is None:
        parser.error('Replay requires the original --baseline-builder')
    if not re.fullmatch(r'eh_phase2_(?:unit|sample)_[0-9a-f]{10}', args.database):
        parser.error('Only disposable Phase 2 database names allowed')
    sys.path.insert(0, str(ROOT.parent / 'odoo19ce'))
    from odoo.modules.registry import Registry
    from odoo.tools import config
    from odoo import release
    config.parse_config(['-c', str(ROOT / 'config/odoo.conf'), '-d', args.database,
                         '--db-filter=^' + args.database + '$', '--no-http', '--max-cron-threads=0',
                         '--data-dir', str(Path(tempfile.gettempdir()) / args.database),
                         '--log-level=critical'], setup_logging=True)
    assert config['db_host'] in ('localhost', '127.0.0.1', '::1')
    threading.current_thread().dbname = args.database
    registry = Registry(args.database)
    with registry.cursor() as cr:
        cr.execute('SELECT current_database(), current_setting(\'server_version\')')
        db, version = cr.fetchone()
        assert db == args.database
        print('Environment', sys.version.split()[0], release.version, version)
    if args.mode == 'sample':
        sample(registry)
    elif args.mode == 'replay':
        replay(registry, args.baseline_builder)
    else:
        fixtures(registry, args.port)


if __name__ == '__main__':
    main()
