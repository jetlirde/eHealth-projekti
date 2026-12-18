"""Tests of the extended Synthea evaluation (ml/src/synthea_extended.py; needs .venv-ml).

Only the logic that decides reported numbers is tested: the sample-size formula (against the values
published in docs/synthea_pilot_1000.md), the mechanism and index-group rules, the in-fold lookup baseline,
the patient-grouped folds, and the record truncation used by the empirical leakage test (on the hand-built
patient of test_readmission_features.py).
"""
import importlib.util
import sys
import unittest
from datetime import timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
sys.path.insert(0, str(Path(__file__).resolve().parent))
AVAILABLE = all(importlib.util.find_spec(m) for m in ('sklearn', 'xgboost', 'pandas', 'scipy'))
if AVAILABLE:
    import numpy as np
    import pandas as pd

    import synthea_extended as se
    from test_readmission_features import INDEX_DISCHARGE, NO_CUTOFF, DATA_END, rf, synthetic_record


@unittest.skipUnless(AVAILABLE, 'needs the ML environment (.venv-ml)')
class TestStatistics(unittest.TestCase):

    def test_riley_reproduces_the_pilot_document(self):
        # synthea_pilot_1000.md section 7: 8,600 rows / 51 events for 10 parameters, 17,200 / 101 for 20
        prevalence = 11 / 1881
        self.assertEqual((se.riley_minimum(prevalence, 10)['rows'], se.riley_minimum(prevalence, 10)['events']), (8611, 51))
        self.assertEqual((se.riley_minimum(prevalence, 20)['rows'], se.riley_minimum(prevalence, 20)['events']), (17221, 101))

    def test_clopper_pearson(self):
        low, high = se.clopper_pearson(0, 10)
        self.assertEqual(low, 0.0)
        self.assertAlmostEqual(high, 0.3085, places=4)
        low, high = se.clopper_pearson(5, 10)
        self.assertAlmostEqual(low, 0.1871, places=4)
        self.assertAlmostEqual(high, 0.8129, places=4)


@unittest.skipUnless(AVAILABLE, 'needs the ML environment (.venv-ml)')
class TestRules(unittest.TestCase):

    def test_mechanisms_from_the_readmission_episode(self):
        self.assertEqual(se.mechanism('Admission to ward (procedure)', se.CABG_HISTORY), 'post_cabg_ward_readmission')
        self.assertEqual(se.mechanism('Admission to intensive care unit (procedure)',
                                      'Chronic congestive heart failure (disorder)'), 'chf_flare')
        self.assertEqual(se.mechanism('Hospital admission (procedure)',
                                      'Abnormal findings diagnostic imaging heart+coronary circulat (finding)'),
                         'staged_cabg_workup')
        # A CABG-history reason on another encounter type is not the post-CABG ward readmission
        self.assertEqual(se.mechanism('Patient transfer to intensive care unit (procedure)', se.CABG_HISTORY), 'unclassified')
        self.assertEqual(se.mechanism('Hospital admission (procedure)', 'Sepsis (disorder)'), 'unclassified')
        self.assertEqual({m['class'] for m in se.MECHANISMS.values()} & set(se.FIXED_CLASSES),
                         {'fixed_probability', 'scheduled_pathway'})

    def test_index_groups(self):
        self.assertEqual(se.index_group('none', '399261000'), 'cabg_pathway')
        self.assertEqual(se.index_group('none', '274531002'), 'cabg_pathway')
        self.assertEqual(se.index_group('none', '88805009'), 'chf')
        self.assertEqual(se.index_group('none', '401314000'), 'mi')
        self.assertEqual(se.index_group('none', 'none'), 'other_unplanned')
        self.assertEqual(se.index_group('chemotherapy', '88805009'), 'planned')    # planned wins


@unittest.skipUnless(AVAILABLE, 'needs the ML environment (.venv-ml)')
class TestFoldsAndLookup(unittest.TestCase):

    def setUp(self):
        rng = np.random.default_rng(1)
        patients = np.repeat(np.arange(400), rng.integers(1, 5, 400))
        self.df = pd.DataFrame({'split_group': [f'p{p}' for p in patients],
                                se.TARGET: (rng.random(len(patients)) < 0.1).astype(int),
                                'lookup_key': rng.choice(['a', 'b', 'c'], len(patients))})

    def test_folds_are_patient_grouped_and_complete(self):
        folds = se.cv_folds(self.df, 42)
        self.assertTrue((folds >= 0).all())
        for fold in range(se.FOLDS):
            inside = set(self.df.loc[folds == fold, 'split_group'])
            self.assertFalse(inside & set(self.df.loc[folds != fold, 'split_group']))
            self.assertGreater(self.df.loc[folds == fold, se.TARGET].sum(), 0)
        self.assertTrue((se.cv_folds(self.df, 42) == folds).all())          # deterministic

    def test_lookup_uses_training_labels_only(self):
        train, test = self.df.iloc[:600].copy(), self.df.iloc[600:].copy()
        test.loc[test.index[0], 'lookup_key'] = 'unseen'
        scores = se.lookup_scores(train, test)
        self.assertAlmostEqual(scores[0], train[se.TARGET].mean())        # unseen key -> training prevalence
        expected = train.groupby('lookup_key')[se.TARGET].mean()
        self.assertAlmostEqual(scores[1], expected[test['lookup_key'].iloc[1]])
        flipped = test.assign(**{se.TARGET: 1 - test[se.TARGET]})
        self.assertTrue(np.array_equal(se.lookup_scores(train, flipped), scores))


@unittest.skipUnless(AVAILABLE, 'needs the ML environment (.venv-ml)')
class TestTruncation(unittest.TestCase):

    def test_truncated_record_contains_only_what_was_known_at_discharge(self):
        record = synthetic_record(death=INDEX_DISCHARGE + timedelta(days=40))
        known = se.truncated_record(record, INDEX_DISCHARGE)
        ids = {e.fhir_id for e in known.encounters}
        self.assertNotIn('readm', ids)
        self.assertNotIn('amb-after', ids)
        self.assertIn('snf', ids)                                           # starts exactly at the discharge
        self.assertEqual(next(e for e in known.encounters if e.fhir_id == 'snf').end, INDEX_DISCHARGE)
        conditions = {c.fhir_id: c for c in known.conditions}
        self.assertNotIn('c-after', conditions)
        self.assertIsNone(conditions['c-future-abatement'].abatement)       # abatement after t is unknown at t
        self.assertIsNotNone(conditions['c-resolved'].abatement)
        self.assertNotIn('hb-after', {o.fhir_id for o in known.observations})
        self.assertNotIn('m-after', {m.fhir_id for m in known.medication_requests})
        self.assertIsNone(known.patient.deceased)

    def test_features_do_not_change_when_the_future_is_removed(self):
        record = synthetic_record()
        row = next(r for r in rf.index_rows(record, DATA_END, NO_CUTOFF) if r['index_encounter_fhir_id'] == 'idx-a')
        known = se.truncation_features(record, 'idx-a', INDEX_DISCHARGE)
        self.assertEqual({c: se.cell(known[c]) for c in se.FEATURES}, {c: se.cell(row[c]) for c in se.FEATURES})


@unittest.skipUnless(AVAILABLE, 'needs the ML environment (.venv-ml)')
class TestModels(unittest.TestCase):

    def test_pipelines_fit_with_missing_values_and_unseen_levels(self):
        rng = np.random.default_rng(3)
        n = 300
        frame = pd.DataFrame({c: rng.integers(0, 5, n).astype(float) for c in se.FEATURES if c not in se.CATEGORICAL})
        for c in se.CATEGORICAL:
            frame[c] = rng.choice(['x', 'y', 'z'], n)
        frame.loc[::7, 'latest_sodium'] = np.nan
        y = (rng.random(n) < 0.2).astype(int)
        test = frame.iloc[:10].copy()
        test['index_reason_code'] = 'never-seen'
        for algorithm in se.ALGORITHMS:
            for columns in se.FEATURE_SETS.values():
                scores = se.build_model(algorithm, columns, y).fit(frame[columns], y).predict_proba(test[columns])[:, 1]
                self.assertEqual(len(scores), 10)
                self.assertTrue(np.isfinite(scores).all())

    def test_patient_history_set_has_no_index_episode_descriptor(self):
        history = set(se.FEATURE_SETS['patient_history_only'])
        self.assertFalse(history & set(se.INDEX_EPISODE_FEATURES))
        self.assertFalse(history & set(se.CATEGORICAL))
        self.assertEqual(len(se.FEATURE_SETS['full']), 54)
        self.assertEqual(len(history), 44)


if __name__ == '__main__':
    unittest.main()
