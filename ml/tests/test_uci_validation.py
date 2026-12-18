"""Tests of the final-validation helpers (ml/src/uci_validation.py; needs .venv-ml).

Only the logic that decides reported numbers is tested: cross-fitted calibration must not use a fold's
own labels, the calibration metrics must be right on known cases, the threshold rule, the subgroup
minimum sizes, and the feature sets of the ablation.
"""
import importlib.util
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
AVAILABLE = all(importlib.util.find_spec(m) for m in ('sklearn', 'xgboost', 'pandas'))
if AVAILABLE:
    import numpy as np

    import uci_models as um
    import uci_validation as uv


@unittest.skipUnless(AVAILABLE, 'needs the ML environment (.venv-ml)')
class TestCalibration(unittest.TestCase):

    def setUp(self):
        rng = np.random.default_rng(0)
        self.probability = rng.uniform(0.02, 0.4, 5000)
        self.y = (rng.random(5000) < self.probability).astype(int)
        self.folds = np.arange(5000) % 5

    def test_metrics_on_known_cases(self):
        calibrated = uv.calibration_metrics(self.y, self.probability)
        self.assertAlmostEqual(calibrated['calibration_slope'], 1.0, delta=0.15)
        self.assertLess(abs(calibrated['calibration_in_the_large']), 0.01)
        self.assertLess(calibrated['ece'], 0.02)
        self.assertAlmostEqual(calibrated['brier'], float(np.mean((self.probability - self.y) ** 2)))
        self.assertTrue(uv.is_reliable(calibrated))
        shifted = uv.calibration_metrics(self.y, np.clip(self.probability + 0.3, 0, 1))   # like class-weighted scores
        self.assertGreater(shifted['calibration_in_the_large'], 0.25)
        self.assertLess(shifted['brier_skill_score'], 0)
        self.assertFalse(uv.is_reliable(shifted))

    def test_cross_fitting_never_uses_the_labels_of_the_scored_fold(self):
        scores = np.clip(self.probability + 0.3, 0, 1)
        for method in uv.CALIBRATION_METHODS:
            with self.subTest(method):
                first = uv.cross_fitted(method, scores, self.y, self.folds)
                flipped = self.y.copy()
                flipped[self.folds == 0] = 1 - flipped[self.folds == 0]          # change fold 0's labels only
                second = uv.cross_fitted(method, scores, flipped, self.folds)
                np.testing.assert_array_equal(first[self.folds == 0], second[self.folds == 0])
                self.assertFalse(np.array_equal(first[self.folds == 1], second[self.folds == 1]))

    def test_calibrators_bring_shifted_scores_back(self):
        scores = np.clip(self.probability + 0.3, 0, 1)
        for method in uv.CALIBRATION_METHODS:
            with self.subTest(method):
                metrics = uv.calibration_metrics(self.y, uv.cross_fitted(method, scores, self.y, self.folds))
                self.assertLess(abs(metrics['calibration_in_the_large']), 0.01)


@unittest.skipUnless(AVAILABLE, 'needs the ML environment (.venv-ml)')
class TestThresholdAndSubgroups(unittest.TestCase):

    def test_threshold_table_and_choice(self):
        rng = np.random.default_rng(1)
        y = rng.integers(0, 2, 1000)
        scores = np.clip(0.5 + (y - 0.5) * 0.2 + rng.normal(0, 0.15, 1000), 0, 1)
        table = uv.threshold_table(y, scores, np.arange(1000) % 5)
        self.assertEqual([row['threshold'] for row in table], list(uv.THRESHOLDS))
        self.assertEqual(uv.choose_threshold(table), max(table, key=lambda r: r['f1'])['threshold'])
        tied = [{'threshold': t, 'f1': 0.3} for t in (0.4, 0.55, 0.6)]
        self.assertEqual(uv.choose_threshold(tied), 0.55, 'a tie goes to the threshold closest to 0.5')

    def test_subgroup_auc_needs_enough_cases(self):
        small = uv.subgroup_row('small', [1] * 10 + [0] * 100, np.linspace(0, 1, 110), 0.5)
        self.assertIsNone(small['roc_auc'])
        self.assertIn('not reported', small['note'])
        rng = np.random.default_rng(2)
        y = np.array([1] * 40 + [0] * 100)
        large = uv.subgroup_row('large', y, np.clip(0.4 + 0.2 * y + rng.normal(0, 0.2, 140), 0, 1), 0.5)
        self.assertIsNotNone(large['roc_auc'])
        self.assertLess(large['roc_auc_ci95'][0], large['roc_auc'])
        self.assertLess(large['roc_auc'], large['roc_auc_ci95'][1])

    def test_ablation_feature_sets(self):
        sets = uv.feature_sets()
        platform = set(sum(sets['platform (26)'], []))
        self.assertEqual(len(platform), 26)
        for missing in um.PLATFORM_UNAVAILABLE:
            added = set(sum(sets[f'platform + {missing}'], []))
            self.assertEqual(added - platform, {missing})
        self.assertEqual(len(set(sum(sets['full (30)'], []))), 30)
        for columns in sets.values():
            self.assertEqual(set(sum(columns, [])) & set(um.NOT_PREDICTORS), set())


if __name__ == '__main__':
    unittest.main()
