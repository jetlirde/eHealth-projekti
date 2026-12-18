"""Local inference service for the 30-day readmission model (thesis prototype, not a clinical system).

Loads the platform-compatible pipeline ml/models/uci_readmission_v1/platform.joblib (preprocessing +
XGBoost, trained on UCI Diabetes 130-US, docs/ml_model_comparison.md) ONCE at startup and serves:

    GET  /health    service status, model version, artifact checksum, number of inputs
    GET  /schema    the input contract: the 26 feature names, types and allowed category values
    POST /predict   {"features": {<exactly the 26 features>}} -> {"risk_score": ..., "model_version": ...}

The request schema is derived from the loaded artifact itself: exactly the pipeline's input columns,
numbers (or null, which the pipeline's median imputer fills as in training) for numeric inputs, and
only the category values seen in training for categorical inputs. Anything else is rejected with 422.

risk_score is the model's output for the positive class. The model was trained with class weighting,
so it is an uncalibrated score for ranking, NOT a probability of readmission.

Privacy: the service binds to 127.0.0.1 only, receives no identifiers, and never logs feature values.

Usage (ML environment .venv-ml):
    .venv-ml\\Scripts\\python.exe ml\\service\\readmission_service.py                 # serve on 127.0.0.1:8091
    .venv-ml\\Scripts\\python.exe ml\\service\\readmission_service.py --write-contract <file.json>
"""
import argparse
import hashlib
import json
import logging
import math
import os
import sys
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Literal, Optional, Union

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import ConfigDict, Field, StrictInt, create_model

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_DIR = PROJECT_ROOT / 'ml' / 'models' / 'uci_readmission_v1'
ARTIFACT = 'platform.joblib'
HOST = '127.0.0.1'                     # loopback only: never exposed to the network
DEFAULT_PORT = 8091
SCORE_TYPE = 'uncalibrated model score for ranking (class-weighted training); not a probability'
# Missing-value representation of the training data (docs/uci_readmission_dataset.md §8-9).
MISSING_VALUE = {'not_measured': ('max_glu_serum', 'a1c_result')}

logger = logging.getLogger('ehealth.ml_service')


@dataclass(frozen=True)
class ModelBundle:
    version: str
    pipeline: object
    algorithm: str
    features: tuple
    numeric: tuple
    categorical: tuple
    categories: dict
    artifact_sha256: str


def load_model(model_dir=DEFAULT_MODEL_DIR):
    """Load the artifact and its metadata, and check that they describe the same inputs."""
    model_dir = Path(model_dir)
    path = model_dir / ARTIFACT
    metadata = json.loads((model_dir / 'metadata.json').read_text(encoding='utf-8'))
    declared = metadata['artifacts'][ARTIFACT]
    pipeline = joblib.load(path)
    preprocess = pipeline.named_steps['preprocess']
    features = tuple(preprocess.feature_names_in_)
    if list(features) != declared['input_features']:
        raise RuntimeError(f'{path}: pipeline inputs differ from metadata.json')
    encoder = preprocess.named_transformers_['categorical']
    categories = {name: tuple(str(level) for level in levels)
                  for name, levels in zip(encoder.feature_names_in_, encoder.categories_)}
    return ModelBundle(
        version=model_dir.name, pipeline=pipeline, algorithm=metadata['algorithm'], features=features,
        numeric=tuple(declared['numeric']), categorical=tuple(declared['categorical']), categories=categories,
        artifact_sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def contract(bundle):
    """The input contract of the loaded model, for /schema and for the Odoo feature builder."""
    def missing(name):
        if name in bundle.numeric:
            return None                                     # JSON null -> median imputation in the pipeline
        for value, names in MISSING_VALUE.items():
            if name in names:
                return value
        # Medication columns have no missing state: "no" means "not prescribed", a real value.
        return 'missing' if 'missing' in bundle.categories[name] else None
    return {
        'model_version': bundle.version,
        'artifact': ARTIFACT,
        'artifact_sha256': bundle.artifact_sha256,
        'algorithm': bundle.algorithm,
        'score': {'name': 'risk_score', 'meaning': SCORE_TYPE},
        'features': [
            {'name': name, 'type': 'numeric', 'missing_value': None} if name in bundle.numeric else
            {'name': name, 'type': 'categorical', 'categories': list(bundle.categories[name]),
             'missing_value': missing(name)}
            for name in bundle.features],
    }


def request_model(bundle):
    """Pydantic model of the /predict body: exactly the model's inputs, strict types, no extras."""
    number = Optional[Union[StrictInt, Annotated[float, Field(strict=True, allow_inf_nan=False)]]]
    fields = {name: (number, ...) if name in bundle.numeric else (Literal[bundle.categories[name]], ...)
              for name in bundle.features}
    features = create_model('Features', __config__=ConfigDict(extra='forbid'), **fields)
    return create_model('PredictRequest', __config__=ConfigDict(extra='forbid'), features=(features, ...))


def score(bundle, features):
    """risk_score of one validated feature mapping (direct pipeline call, also used by the tests)."""
    row = {name: [np.nan if features[name] is None and name in bundle.numeric else features[name]]
           for name in bundle.features}
    frame = pd.DataFrame(row, columns=list(bundle.features))
    frame[list(bundle.numeric)] = frame[list(bundle.numeric)].astype(float)
    value = float(bundle.pipeline.predict_proba(frame)[0, 1])
    if not math.isfinite(value):
        raise RuntimeError('the model returned a non-finite score')
    return value


def create_app(model_dir=DEFAULT_MODEL_DIR):
    bundle = load_model(model_dir)                         # once per process, not per request
    Request_ = request_model(bundle)

    @asynccontextmanager
    async def lifespan(app):
        logger.info('model %s loaded (%s, %d inputs, sha256 %s)', bundle.version, bundle.algorithm,
                    len(bundle.features), bundle.artifact_sha256[:12])
        yield

    app = FastAPI(title='eHealth readmission model service (prototype)', version=bundle.version, lifespan=lifespan,
                  docs_url=None, redoc_url=None)
    app.state.bundle = bundle

    @app.exception_handler(RequestValidationError)
    async def rejected(request: Request, exc: RequestValidationError):
        # Report which fields are wrong, never the submitted values. One entry per field: a numeric
        # field fails both members of its int|float union, and the location is cut before the union tag.
        by_field = {}
        for error in exc.errors():
            loc = tuple(str(part) for part in error['loc'][1:3])          # ('features', <feature name>)
            by_field.setdefault(loc, {'loc': list(loc), 'type': error['type'], 'msg': error['msg']})
        errors = list(by_field.values())
        logger.warning('%s rejected: %d schema error(s)', request.url.path, len(errors))
        return JSONResponse(status_code=422, content={'detail': 'input does not match the model contract',
                                                      'model_version': bundle.version, 'errors': errors})

    @app.get('/health')
    def health():
        return {'status': 'ok', 'model_loaded': True, 'model_version': bundle.version, 'algorithm': bundle.algorithm,
                'artifact_sha256': bundle.artifact_sha256, 'n_features': len(bundle.features)}

    @app.get('/schema')
    def schema():
        return contract(bundle)

    @app.post('/predict')
    def predict(body: Request_):
        started = time.perf_counter()
        value = score(bundle, body.features.model_dump())
        logger.info('predict ok: model %s, %d features, %.1f ms', bundle.version, len(bundle.features),
                    (time.perf_counter() - started) * 1000)
        return {'model_version': bundle.version, 'model_artifact_sha256': bundle.artifact_sha256,
                'risk_score': value, 'score_type': SCORE_TYPE, 'n_features': len(bundle.features)}

    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--model-dir', type=Path, default=Path(os.environ.get('EHEALTH_ML_MODEL_DIR') or DEFAULT_MODEL_DIR))
    parser.add_argument('--port', type=int, default=int(os.environ.get('EHEALTH_ML_PORT') or DEFAULT_PORT))
    parser.add_argument('--write-contract', type=Path, help='write the input contract as JSON and exit')
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(name)s: %(message)s')
    if args.write_contract:
        args.write_contract.write_text(json.dumps(contract(load_model(args.model_dir)), indent=2) + '\n', encoding='utf-8')
        print(f'contract written to {args.write_contract}')
        return 0
    import uvicorn  # noqa: PLC0415
    uvicorn.run(create_app(args.model_dir), host=HOST, port=args.port, log_level='info')
    return 0


if __name__ == '__main__':
    sys.exit(main())
