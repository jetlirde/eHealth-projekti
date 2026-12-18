"""Independent checks of the Phase 3 exports. Does not call any training entry point."""
import csv
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import thesis_phase3 as analysis


class TestPhase3(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.before = analysis.fingerprint()
        cls.scores = {}
        infer = analysis.predict

        def capture(name, test, metadata, contract):
            cls.y = test['readmitted_30d'].to_numpy()
            cls.scores[name] = infer(name, test, metadata, contract)
            return cls.scores[name]

        with patch.object(analysis, 'predict', side_effect=capture):
            cls.summary, cls.curves = analysis.evaluate()
        cls.out = analysis.OUT
        cls.saved = json.loads((cls.out / 'evaluation_summary.json').read_bytes())

    def test_input_integrity(self):
        self.assertEqual(self.before, analysis.fingerprint())
        self.assertEqual(self.saved['sha256'], {p.relative_to(analysis.ROOT).as_posix(): h
                                                for p, h in analysis.FILES.items()})

    def test_population(self):
        pop = self.summary['population']
        self.assertEqual([(r['rows'], r['patients']) for r in pop.values()],
                         [(99316, 69977), (79471, 55981), (19845, 13996)])
        self.assertEqual(self.summary['patient_overlap'], 0)
        self.assertEqual([f['patient_overlap'] for f in self.summary['validation_folds']], [0] * 5)

    def test_labels_and_baseline(self):
        self.assertEqual(np.bincount(self.y).tolist(), [17547, 2298])
        self.assertEqual(self.saved['baseline'], 2298 / 19845)
        self.assertEqual(self.saved['positive_class'], 1)

    def test_medication_selection(self):
        retained = ['metformin', 'repaglinide', 'glimepiride', 'glipizide', 'glyburide',
                    'pioglitazone', 'rosiglitazone', 'insulin']
        frequencies = self.saved['medications_post_hoc']
        self.assertEqual(len(frequencies), 8)
        for group in frequencies.values():
            self.assertEqual(len(group['counts']), 23)
            self.assertEqual([k for k, n in group['counts'].items() if n / group['rows'] >= 0.01], retained)
            self.assertEqual(group['selected'], retained)

    def test_cv_pairs(self):
        with (self.out / 'cross_validation_metrics.csv').open(encoding='utf-8') as stream:
            data = list(csv.DictReader(stream))
        self.assertEqual(data, self.summary['cv_roc_auc'])
        delta = [float(row['xgboost']) - float(row['random_forest']) for row in data[:5]]
        np.testing.assert_allclose(delta, [float(row[analysis.DELTA]) for row in data[:5]], rtol=0, atol=1e-15)
        self.assertAlmostEqual(np.mean(delta), 0.00019456227188088, places=15)
        for column in (*analysis.NAMES, analysis.DELTA):
            values = [float(row[column]) for row in data[:5]]
            np.testing.assert_allclose([np.mean(values), np.std(values, ddof=0), min(values), max(values)],
                                       [float(row[column]) for row in data[5:]], rtol=0, atol=1e-15)
        self.assertIn(data[5][analysis.DELTA], (self.out / 'cross_validation_metrics.md').read_text('utf-8'))

    def test_schema_and_order(self):
        metadata = json.loads(analysis.META.read_bytes())
        full, platform = [metadata['artifacts'][k + '.joblib']['input_features'] for k in ('full', 'platform')]
        self.assertEqual((len(full), len(platform)), (30, 26))
        self.assertEqual(platform, [v['name'] for v in json.loads(analysis.CONTRACT.read_bytes())['features']])
        self.assertEqual([k for k in full if k in platform], platform)
        self.assertEqual(set(full) - set(platform), {'num_procedures', 'medical_specialty',
                                                   'diabetes_medication_change', 'discharge_disposition'})
        self.assertEqual(self.summary['version'], 'uci_readmission_v1')

    def test_scores_and_auc(self):
        for name, expected in [('full', 0.6794242472895001), ('platform', 0.6473759173609228)]:
            scores = self.scores[name]
            self.assertEqual(scores.shape, self.y.shape)
            self.assertTrue(np.isfinite(scores).all() and np.all((scores >= 0) & (scores <= 1)))
            self.assertAlmostEqual(self.saved['inference'][name]['roc_auc'], expected, places=12)

    def test_operating_points(self):
        with (self.out / 'threshold_metrics.csv').open(encoding='utf-8') as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual([(r['model'], r['threshold']) for r in rows],
                         [('full', '0.50'), ('full', '0.55'), ('platform', '0.50')])
        for row, expected in zip(rows, [(11646, 5901, 956, 1342), (13741, 3806, 1242, 1056),
                                        (11524, 6023, 1043, 1255)]):
            positive = self.scores[row['model']] >= float(row['threshold'])
            cells = np.bincount(2 * self.y + positive)
            self.assertEqual(tuple(cells), expected)
            self.assertEqual(tuple(int(row[k]) for k in ('tn', 'fp', 'fn', 'tp')), expected)
            tn, fp, fn, tp = expected
            for k, metric in dict(precision=tp/(tp+fp), recall=tp/(tp+fn), specificity=tn/(tn+fp),
                                  accuracy=(tp+tn)/len(self.y), f1=2*tp/(2*tp+fp+fn)).items():
                self.assertAlmostEqual(float(row[k]), metric, places=14)
        self.assertEqual(self.saved['full_change_055_minus_050']['fn'], 286)
        self.assertEqual(self.saved['full_change_055_minus_050']['fp'], -2095)

    def test_pr_and_average_precision_by_tied_rank(self):
        for name, scores in self.scores.items():
            # Count whole groups of identical scores in descending order, independently of sklearn.
            ordered = np.argsort(-scores, kind='stable')
            ends = np.r_[np.flatnonzero(np.diff(scores[ordered])), len(scores)-1]
            hits = np.cumsum(self.y[ordered])[ends]
            p, r = hits/(ends+1), hits/hits[-1]
            observed_p, observed_r = self.curves[name]
            np.testing.assert_array_equal(observed_p, np.r_[p[::-1], 1.0])
            np.testing.assert_array_equal(observed_r, np.r_[r[::-1], 0.0])
            ap = np.sum(p * np.diff(np.r_[0, hits])) / hits[-1]
            self.assertAlmostEqual(ap, self.saved['inference'][name]['average_precision'], places=14)

    def test_brier_sources(self):
        archive = json.loads(analysis.VALIDATION.read_bytes())['calibration']
        for name, scores in self.scores.items():
            raw = np.average((self.y - np.clip(scores, 1e-6, 1 - 1e-6))**2)
            self.assertAlmostEqual(raw, archive[name]['test']['uncalibrated']['brier'], places=12)
            self.assertEqual(self.saved['calibration_historical'][name]['test_sigmoid']['brier'],
                             archive[name]['test']['sigmoid']['brier'])

    def test_publication_formats(self):
        with Image.open(self.out / 'precision_recall_curve.png') as image:
            self.assertTrue(min(image.info['dpi']) >= 300)
            self.assertEqual(image.getpixel((0, 0))[:3], (255, 255, 255))
        svg = (self.out / 'precision_recall_curve.svg').read_text(encoding='utf-8')
        self.assertFalse(ET.fromstring(svg).findall('.//{*}image'))
        for label in ('Ndjeshmëria (Recall)', 'Precizioni (Precision)', 'Pragu 0,50', 'Pragu 0,55',
                      'AP = 0,2340', 'AP = 0,2087', '11,58%'):
            self.assertIn(label, svg)
        pdf = (self.out / 'precision_recall_curve.pdf').read_bytes()
        self.assertTrue(pdf.startswith(b'%PDF-') and b'/Subtype /Image' not in pdf)

    def test_report_agrees_with_exports(self):
        report = (analysis.ROOT / 'docs/thesis_phase3_ml_validation.md').read_text(encoding='utf-8')
        for line in (self.out / 'cross_validation_metrics.md').read_text(encoding='utf-8').splitlines():
            if line.startswith('|'):
                self.assertIn(line, report)
        for name, raw in self.saved['inference'].items():
            historical = self.saved['calibration_historical'][name]['test_sigmoid']
            for value in (raw['roc_auc'], raw['average_precision'], raw['brier'], historical['brier']):
                self.assertIn(f'{value:.12f}', report)
        for row in self.saved['thresholds']:
            prefix = f"| {row['model'].capitalize()} | {row['threshold']} | "
            cells = ' | '.join(f'{row[k]:,}' for k in ('tn', 'fp', 'fn', 'tp'))
            metrics = ' | '.join(f'{row[k]:.12f}' for k in ('accuracy', 'precision', 'recall', 'f1', 'specificity'))
            self.assertIn(prefix + cells + ' |', report)
            self.assertIn(prefix + metrics + ' |', report)

    def test_exports_aggregate_only(self):
        self.assertEqual(self.summary, self.saved)
        self.assertEqual(set(self.saved), {'version', 'environment', 'absolute_tolerance', 'sha256', 'population',
                                          'patient_overlap', 'validation_folds', 'medications_post_hoc',
                                          'selection_historical', 'configurations', 'cv_roc_auc', 'positive_class',
                                          'score_column', 'baseline', 'inference', 'calibration_historical',
                                          'thresholds', 'full_change_055_minus_050'})
        for path in [*self.out.iterdir(), analysis.ROOT / 'docs/thesis_phase3_ml_validation.md']:
            if path.suffix in {'.md', '.csv', '.json', '.svg', '.pdf', '.png'}:
                data = path.read_bytes()
                for token in (b'patient_nbr', b'encounter_id', b'patient_id', b'readmitted_raw', b'feature_hash'):
                    self.assertNotIn(token, data, path.name)


if __name__ == '__main__':
    unittest.main()
