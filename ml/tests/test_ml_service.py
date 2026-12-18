"""Tests of the local readmission-model service (ml/service/readmission_service.py; needs .venv-ml).

Run from the repository root:  .venv-ml\\Scripts\\python.exe -m unittest discover -s ml\\tests -v

Uses FastAPI's in-process TestClient, so no server has to run. Needs the saved model
ml/models/uci_readmission_v1/ (git-ignored, created by ml/src/uci_models.py).
"""
import hashlib
import importlib.util
import json
import logging
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'ml' / 'service'), str(ROOT / 'ml' / 'src')]
MODEL_DIR = ROOT / 'ml' / 'models' / 'uci_readmission_v1'
ODOO_CONTRACT = ROOT / 'odoo' / 'custom_addons' / 'ehealth_core' / 'services' / 'readmission_model_contract.json'
UCI_DATASET = ROOT / 'data' / 'processed' / 'ml' / 'uci_diabetes' / 'primary_all_encounters' / 'uci_readmission.csv'

AVAILABLE = all(importlib.util.find_spec(m) for m in ('fastapi', 'httpx', 'sklearn', 'xgboost')) \
    and (MODEL_DIR / 'platform.joblib').exists()
if AVAILABLE:
    import numpy as np
    import pandas as pd
    from fastapi.testclient import TestClient

    import readmission_service as service

# The feature row of the Odoo test patient (ehealth_core/tests/test_readmission_risk.py, EXPECTED).
ODOO_ROW = {
    'time_in_hospital': 4, 'num_lab_procedures': 5, 'num_medications': 3, 'number_outpatient': 2,
    'number_emergency': 1, 'number_inpatient': 1, 'number_diagnoses': 4, 'rare_diabetes_medications': 1,
    'age_decade': 70, 'gender_female': 1, 'diabetes_medication': 1, 'admission_type': 'emergency',
    'admission_source': 'emergency_room', 'diag_1_group': 'circulatory', 'diag_2_group': 'respiratory',
    'diag_3_group': 'diabetes', 'max_glu_serum': '>200', 'a1c_result': '>8', 'med_metformin': 'steady',
    'med_repaglinide': 'no', 'med_glimepiride': 'no', 'med_glipizide': 'no', 'med_glyburide': 'no',
    'med_pioglitazone': 'no', 'med_rosiglitazone': 'no', 'med_insulin': 'no',
}


@unittest.skipUnless(AVAILABLE, 'needs .venv-ml and ml/models/uci_readmission_v1 (ml/src/uci_models.py run)')
class TestReadmissionService(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.app = service.create_app(MODEL_DIR)
        cls.client = TestClient(cls.app)
        cls.client.__enter__()
        cls.bundle = cls.app.state.bundle

    @classmethod
    def tearDownClass(cls):
        cls.client.__exit__(None, None, None)

    def predict(self, features, client=None):
        return (client or self.client).post('/predict', json={'features': features})

    def direct(self, features):
        frame = pd.DataFrame([{k: np.nan if v is None else v for k, v in features.items()}], columns=list(self.bundle.features))
        return float(self.bundle.pipeline.predict_proba(frame)[0, 1])

    def test_health(self):
        response = self.client.get('/health')
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual((body['status'], body['model_loaded'], body['model_version'], body['n_features']),
                         ('ok', True, 'uci_readmission_v1', 26))
        self.assertEqual(body['artifact_sha256'], hashlib.sha256((MODEL_DIR / 'platform.joblib').read_bytes()).hexdigest())

    def test_odoo_contract_file_matches_the_loaded_model(self):
        self.assertEqual(self.client.get('/schema').json(), json.loads(ODOO_CONTRACT.read_text(encoding='utf-8')),
                         'regenerate with: readmission_service.py --write-contract ' + str(ODOO_CONTRACT))
        self.assertEqual(list(self.bundle.features), list(self.bundle.pipeline.named_steps['preprocess'].feature_names_in_))
        self.assertEqual(len(self.bundle.features), 26)

    def test_prediction_equals_direct_pipeline_inference(self):
        response = self.predict(ODOO_ROW)
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(set(body), {'model_version', 'model_artifact_sha256', 'risk_score', 'score_type', 'n_features'})
        self.assertNotIn('probability', json.dumps(body).replace('not a probability', ''))
        self.assertAlmostEqual(body['risk_score'], self.direct(ODOO_ROW), places=12)
        self.assertTrue(0 <= body['risk_score'] <= 1)

    @unittest.skipUnless(UCI_DATASET.exists() if AVAILABLE else False, 'ML-ready UCI dataset not built')
    def test_real_test_set_rows_score_identically(self):
        frame = pd.read_csv(UCI_DATASET, keep_default_na=False, na_values=[''], nrows=2000)
        rows = frame[frame['holdout'] == 'test'].head(5)
        for _, row in rows.iterrows():
            features = {name: (int(row[name]) if name in self.bundle.numeric else str(row[name])) for name in self.bundle.features}
            with self.subTest(encounter=row['encounter_id']):
                self.assertAlmostEqual(self.predict(features).json()['risk_score'], self.direct(features), places=12)

    def test_missing_numeric_value_is_imputed_like_in_training(self):
        features = dict(ODOO_ROW, num_lab_procedures=None)
        self.assertAlmostEqual(self.predict(features).json()['risk_score'], self.direct(features), places=12)

    def test_invalid_schemas_are_rejected(self):
        missing = dict(ODOO_ROW)
        del missing['age_decade']
        cases = {
            'missing feature': (missing, 'age_decade'),
            'extra predictor': (dict(ODOO_ROW, patient_id='p-1'), 'patient_id'),
            'number as text': (dict(ODOO_ROW, age_decade='70'), 'age_decade'),
            'boolean': (dict(ODOO_ROW, gender_female=True), 'gender_female'),
            'unknown category': (dict(ODOO_ROW, diag_1_group='cardiology'), 'diag_1_group'),
        }
        for name, (features, field) in cases.items():
            with self.subTest(name):
                response = self.predict(features)
                self.assertEqual(response.status_code, 422)
                self.assertIn(field, {e['loc'][-1] for e in response.json()['errors']})
        self.assertEqual(self.client.post('/predict', json=ODOO_ROW).status_code, 422, 'features must be wrapped')

    def test_prediction_is_deterministic_and_survives_a_restart(self):
        first = self.predict(ODOO_ROW).json()['risk_score']
        self.assertEqual(self.predict(ODOO_ROW).json()['risk_score'], first)
        with TestClient(service.create_app(MODEL_DIR)) as restarted:
            self.assertEqual(self.predict(ODOO_ROW, restarted).json()['risk_score'], first)

    def test_model_is_loaded_once_per_service_start(self):
        with patch.object(service.joblib, 'load', wraps=service.joblib.load) as load:
            with TestClient(service.create_app(MODEL_DIR)) as client:
                for _ in range(3):
                    self.predict(ODOO_ROW, client)
        self.assertEqual(load.call_count, 1)

    def test_logs_contain_no_feature_values(self):
        with self.assertLogs('ehealth.ml_service', level=logging.INFO) as logs:
            self.predict(ODOO_ROW)
            self.predict(dict(ODOO_ROW, diag_1_group='cardiology'))
        text = '\n'.join(logs.output)
        self.assertIn('predict ok', text)
        self.assertIn('rejected', text)
        for value in ('circulatory', 'emergency_room', 'cardiology', 'steady'):
            self.assertNotIn(value, text)

    def test_service_binds_to_loopback_only(self):
        self.assertEqual(service.HOST, '127.0.0.1')


if __name__ == '__main__':
    unittest.main()
