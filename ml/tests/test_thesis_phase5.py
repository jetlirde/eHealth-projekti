"""In-memory checks of resampling, time ordering, and aggregate export integrity."""
import csv
import json
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'ml/src'), str(ROOT/'scripts')]
import thesis_phase5 as p
import phase5_disposition as d
from phase5_provenance import timing


class TestExperiment(unittest.TestCase):
    def test_schema(self):
        from uci_validation import feature_sets
        num, cat = p.um.feature_columns(True)
        n, c = p.columns()
        self.assertEqual((n,c), feature_sets()['platform + discharge_disposition'])
        self.assertEqual(n, num)
        self.assertEqual([v for v in c if v != p.FIELD], cat)
        self.assertFalse(set(n+c) & set(p.um.NOT_PREDICTORS))
        self.assertEqual(len(n+c), 27)

    def test_paired_vs_explicit_repetition_including_ties(self):
        # Every cluster has both outcomes, with unequal cluster sizes and mixed score ties.
        patients = np.array(list('babacbccca'))
        y = np.array([0, 1, 1, 0, 1, 1, 0, 1, 1, 1])
        s = np.array([.1, .7, .3, .5, .5, .9, .6, .3, .7, .2])
        scores = [s, 1-s, s.copy()]
        a = p.paired(y, scores, patients, 30)
        rng = np.random.default_rng(42)
        for i in range(len(a)):
            cluster = rng.choice(np.unique(patients), size=3, replace=True)
            rows = np.concatenate([np.flatnonzero(patients == key) for key in cluster])
            expected = np.array([p.summarize(y[rows], prob[rows])[0] for prob in scores])
            np.testing.assert_allclose(a[i,:3], expected, atol=1e-14, rtol=0)
            np.testing.assert_array_equal(a[i,3], 0)
            np.testing.assert_allclose(a[i,4], expected[1]-expected[0], atol=1e-14, rtol=0)

    def test_single_class_fails(self):
        with self.assertRaisesRegex(ValueError, 'Single-class'):
            p.paired(np.zeros(4), [np.ones(4)]*3, ['a']*4, 1)

    def test_uci_exports(self):
        r = json.loads((p.OUT/'uci.json').read_bytes())
        self.assertEqual(r['bootstrap']['valid'], 5000)
        self.assertEqual(r['bootstrap']['seed'], 42)
        self.assertEqual(r['holdout'], dict(rows=19845, patients=13996, positives=2298, negatives=17547))
        for path, digest in r['inputs'].items():
            if not path.startswith('data/'):
                self.assertEqual(p.sha(ROOT/path), digest)
        for key in ['intervals', 'confusion', 'uci_disposition']:
            self.assertEqual(self.read(key), [{k:str(v) for k,v in row.items()} for row in r[key]])
        auc = {x['model']:x for x in r['intervals'] if x['metric']=='roc_auc'}
        self.assertEqual([round(auc[k]['estimate'],6) for k in p.NAMES[:3]], [.647376,.675416,.679424])
        for name in p.NAMES[3:]:
            self.assertEqual(auc[name]['estimate'], auc[name[:2]]['estimate'] - auc['26']['estimate'])
            self.assertGreater(auc[name]['lower'], 0)
        for row in r['confusion']:
            self.assertEqual(row['tn']+row['fp'], 17547)
            self.assertEqual(row['fn']+row['tp'], 2298)
        for col,n in [('raw',101766),('development',79471),('holdout',19845)]:
            self.assertEqual(sum(x[col] for x in r['uci_disposition']),n)

    def read(self, name):
        with (p.OUT/(name+'.csv')).open(encoding='utf-8') as f:
            return list(csv.DictReader(f))

    def test_provenance_target_and_time(self):
        patient = dict(resourceType='Patient', id='p')
        enc = {'resourceType':'Encounter', 'id':'e', 'class':{'code':'IMP'},
               'period':dict(start='2020-01-01T00:00:00Z',end='2020-01-02T00:00:00Z'),
               'hospitalization':{'dischargeDisposition':{'coding':[{'code':'01'}]}}}
        meta = dict(endTime='20201001')
        prov = dict(resourceType='Provenance', recorded='2020-01-02T01:00:00+01:00')
        bundle = dict(entry=[dict(resource=patient), dict(resource=enc, fullUrl='urn:uuid:e'), dict(resource=prov)])
        self.assertIn(('eligible_terminal','unknown'), timing(bundle, meta))
        prov['target'] = [dict(reference='urn:uuid:e')]
        self.assertIn(('eligible_terminal','by_end'), timing(bundle, meta))
        prov['recorded'] = '2020-01-02T01:00:01+01:00'
        self.assertIn(('eligible_terminal','after_end'), timing(bundle, meta))

    def test_fhir_exports(self):
        tables = json.loads((p.OUT/'fhir.json').read_bytes())
        for key, rows in tables.items():
            self.assertEqual(self.read(key), [{k:'' if v is None else str(v) for k,v in row.items()} for row in rows])
        cov = {(r['dataset'],r['scope']):r for r in tables['fhir_coverage']}
        self.assertEqual(cov['main_total','eligible_terminal']['n'],9710)
        for scope in d.SCOPES:
            for key in ('n','field','coded','uncoded'):
                self.assertEqual(sum(cov[run,scope][key] for run in d.MAIN),cov['main_total',scope][key])
        for row in tables['fhir_coverage']:
            self.assertEqual(row['n'],row['coded']+row['uncoded'])
            self.assertEqual(row['coded'],sum(r['n'] for r in tables['fhir_codes']
                             if (r['dataset'],r['scope']) == (row['dataset'],row['scope'])))
        provenance = json.loads((p.OUT/'provenance.json').read_bytes())
        self.assertEqual(self.read('provenance'), [{k:str(v) for k,v in row.items()} for row in provenance])
        self.assertEqual(len(provenance), 2*len(cov)//len(d.SCOPES))
        for row in provenance:
            self.assertEqual(int(row['coded']),cov[row['dataset'],row['scope']]['coded'])
            self.assertEqual(int(row['coded']),sum(int(row[k]) for k in ('by_end','after_end','unknown')))


if __name__ == '__main__':
    unittest.main()
