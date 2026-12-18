"""Tests of the UCI model-comparison pipeline (needs the ML environment: .venv-ml).

Run from the repository root:  .venv-ml\\Scripts\\python.exe -m unittest discover -s ml\\tests -v

Pipeline tests use a small synthetic frame with the real predictor columns. The split tests use the
real ML-ready dataset when it has been built (git-ignored, data/processed/ml/uci_diabetes/).
"""
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

ML_SRC = Path(__file__).resolve().parents[1] / 'src'
sys.path.insert(0, str(ML_SRC))

HAVE_ML_STACK = all(importlib.util.find_spec(m) for m in ('sklearn', 'xgboost', 'pandas', 'joblib'))

if HAVE_ML_STACK:
    import joblib
    import numpy as np
    import pandas as pd

    import uci_models as models
    import uci_preprocessing as prep
    import uci_readmission_data as data


def synthetic_frame(rows=400, seed=0):
    """Rows with every predictor column, ids, splits and a target that depends on number_inpatient."""
    rng = np.random.default_rng(seed)
    frame = {c: rng.integers(0, 5, rows) for c in models.NUMERIC}
    for column in models.CATEGORICAL:
        frame[column] = rng.choice(['a', 'b', 'c', 'missing'], rows)
    frame['encounter_id'] = [str(i) for i in range(rows)]
    frame['patient_nbr'] = [f'p{i // 2}' for i in range(rows)]
    frame[models.TARGET] = (rng.random(rows) < 0.08 + 0.08 * frame['number_inpatient']).astype(int)
    frame = pd.DataFrame(frame)
    positive = frame.groupby('patient_nbr')[models.TARGET].max().astype(bool).to_dict()
    assignment = prep.patient_split(positive)
    frame['holdout'] = [assignment[p][0] for p in frame['patient_nbr']]
    frame['cv_fold'] = [assignment[p][1] if assignment[p][1] is not None else np.nan for p in frame['patient_nbr']]
    return frame


SMALL = {'logistic_regression': {'C': 0.1}, 'random_forest': {'n_estimators': 20, 'max_depth': 5, 'min_samples_leaf': 5},
         'xgboost': {'n_estimators': 20, 'max_depth': 3, 'learning_rate': 0.1}, 'majority': {}}


@unittest.skipUnless(HAVE_ML_STACK, 'needs the ML environment (.venv-ml)')
class TestPredictors(unittest.TestCase):

    def test_identifiers_target_and_audit_columns_are_not_predictors(self):
        for platform_compatible in (False, True):
            numeric, categorical = models.feature_columns(platform_compatible)
            predictors = set(numeric) | set(categorical)
            for column in ('encounter_id', 'patient_nbr', 'holdout', 'cv_fold', models.TARGET, 'readmitted_raw', 'race'):
                self.assertNotIn(column, predictors)
            self.assertEqual(predictors & set(models.NOT_PREDICTORS), set())
        self.assertEqual(set(models.NUMERIC) | set(models.CATEGORICAL), set(prep.PREDICTORS))

    def test_platform_variant_drops_exactly_the_unavailable_predictors(self):
        full, platform = models.feature_columns(), models.feature_columns(True)
        dropped = (set(full[0]) | set(full[1])) - (set(platform[0]) | set(platform[1]))
        self.assertEqual(dropped, {'diabetes_medication_change', 'num_procedures', 'discharge_disposition',
                                   'medical_specialty'})

    def test_fitted_pipeline_reads_only_predictors(self):
        frame = synthetic_frame()
        pipeline = models.fit_pipeline('logistic_regression', SMALL['logistic_regression'], frame)
        inputs = set(pipeline.named_steps['preprocess'].feature_names_in_)
        self.assertEqual(inputs, set(prep.PREDICTORS))
        self.assertNotIn(models.TARGET, inputs)


@unittest.skipUnless(HAVE_ML_STACK, 'needs the ML environment (.venv-ml)')
class TestPipelines(unittest.TestCase):

    def setUp(self):
        self.frame = synthetic_frame()
        self.train = self.frame[self.frame['holdout'] == 'train']
        self.test = self.frame[self.frame['holdout'] == 'test']

    def test_every_algorithm_fits_and_predicts(self):
        unseen = self.test.copy()
        unseen['medical_specialty'] = 'never_seen_in_training'
        for algorithm, params in SMALL.items():
            with self.subTest(algorithm):
                pipeline = models.fit_pipeline(algorithm, params, self.train)
                probability = models.predict_positive(pipeline, unseen)
                self.assertEqual(len(probability), len(unseen))
                self.assertTrue(((probability >= 0) & (probability <= 1)).all())

    def test_saved_pipeline_reloads_with_identical_predictions(self):
        pipeline = models.fit_pipeline('xgboost', SMALL['xgboost'], self.train)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'model.joblib'
            joblib.dump(pipeline, path)
            reloaded = joblib.load(path)
        self.assertTrue(np.array_equal(models.predict_positive(pipeline, self.test),
                                       models.predict_positive(reloaded, self.test)))

    def test_preprocessing_is_learned_from_the_training_data_only(self):
        train = self.train
        pipeline = models.fit_pipeline('logistic_regression', SMALL['logistic_regression'], train)
        scaler = pipeline.named_steps['preprocess'].named_transformers_['numeric'].named_steps['scale']
        others = [c for c in models.NUMERIC if c not in models.LOG_COUNTS]
        self.assertTrue(np.allclose(scaler.mean_, train[others].mean().to_numpy()))
        self.assertFalse(np.allclose(scaler.mean_, self.frame[others].mean().to_numpy()))

    def test_class_weight_for_xgboost_comes_from_training_labels(self):
        self.assertEqual(models.positive_weight([0, 0, 0, 1]), 3.0)
        pipeline = models.fit_pipeline('xgboost', SMALL['xgboost'], self.train)
        expected = (self.train[models.TARGET] == 0).sum() / self.train[models.TARGET].sum()
        self.assertAlmostEqual(pipeline.named_steps['model'].get_params()['scale_pos_weight'], expected)


@unittest.skipUnless(HAVE_ML_STACK, 'needs the ML environment (.venv-ml)')
class TestEvaluationRules(unittest.TestCase):

    def test_majority_baseline_scores(self):
        y = np.array([0] * 9 + [1])
        result = models.scores(y, np.zeros(10))
        self.assertEqual((result['accuracy'], result['precision'], result['recall'], result['f1'], result['roc_auc']),
                         (0.9, 0.0, 0.0, 0.0, 0.5))

    def test_selection_rule(self):
        def summary(auc, f1):
            return {'roc_auc': {'mean': auc}, 'f1': {'mean': f1}}
        close = {'logistic_regression': summary(0.664, 0.276), 'random_forest': summary(0.668, 0.280),
                 'xgboost': summary(0.660, 0.270)}
        self.assertEqual(models.select_model(close)[0], 'logistic_regression')
        clear = dict(close, xgboost=summary(0.690, 0.300))
        self.assertEqual(models.select_model(clear)[0], 'xgboost')
        worse_f1 = dict(close, random_forest=summary(0.668, 0.300))
        self.assertEqual(models.select_model(worse_f1)[0], 'random_forest')

    def test_platform_loss_categories(self):
        self.assertEqual([models.loss_category(d) for d in (0.0, 0.0099, 0.01, 0.03, 0.031)],
                         ['small', 'small', 'moderate', 'moderate', 'large'])


@unittest.skipUnless(HAVE_ML_STACK and models.DATA_FILE.exists() if HAVE_ML_STACK else False,
                     'needs .venv-ml and the ML-ready dataset (uci_preprocessing.py build)')
class TestRealSplits(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.frame = models.load_dataset()
        cls.dev, cls.test = models.split(cls.frame)

    def test_no_patient_in_both_development_and_test(self):
        self.assertEqual(set(self.dev['patient_nbr']) & set(self.test['patient_nbr']), set())
        self.assertEqual((len(self.dev), len(self.test)), (79471, 19845))

    def test_cv_folds_are_patient_disjoint_and_cover_development_only(self):
        self.assertTrue(self.test['cv_fold'].isna().all())
        self.assertFalse(self.dev['cv_fold'].isna().any())
        folds = [set(self.dev.loc[self.dev['cv_fold'] == f, 'patient_nbr']) for f in range(prep.CV_FOLDS)]
        for i in range(len(folds)):
            for j in range(i + 1, len(folds)):
                self.assertEqual(folds[i] & folds[j], set())
        self.assertEqual(len(list(models.cv_splits(self.dev))), prep.CV_FOLDS)

    @unittest.skipUnless(data.MANIFEST_FILE.exists() if HAVE_ML_STACK else False, 'raw UCI data not downloaded')
    def test_split_is_reproduced_from_the_fixed_seed(self):
        positive = {}
        for row in data.load_raw():
            positive[row['patient_nbr']] = positive.get(row['patient_nbr'], False) or row['readmitted'] == '<30'
        assignment = prep.patient_split(positive, seed=models.SEED)
        expected = [assignment[p] for p in self.frame['patient_nbr']]
        actual = [(h, None if pd.isna(f) else int(f)) for h, f in zip(self.frame['holdout'], self.frame['cv_fold'])]
        self.assertEqual(actual, expected)
        self.assertNotEqual(prep.patient_split(positive, seed=7), assignment, 'another seed gives another split')


if __name__ == '__main__':
    unittest.main()
