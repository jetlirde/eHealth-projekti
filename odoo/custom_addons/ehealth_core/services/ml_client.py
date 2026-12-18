"""HTTP client of the local readmission-model service (ml/service/readmission_service.py).

Odoo itself has no ML dependencies: it sends the 26 raw feature values to the service and receives a
risk_score. Only the features are sent, no patient or encounter identifiers. The URL and timeout are
system parameters (Settings > Technical > System Parameters):

    ehealth_core.ml_service_url       default http://127.0.0.1:8091 (loopback hosts only)
    ehealth_core.ml_service_timeout   default 5 (seconds)

Every failure (service down, timeout, HTTP error, rejected input, malformed answer, another model than
the one the feature contract was exported from) raises MlServiceError, a UserError: the user sees a
message and nothing is stored. No other Odoo function depends on the service.
"""
import logging
import math
from urllib.parse import urlsplit

import requests

from odoo.exceptions import UserError

from .readmission_risk import CONTRACT

_logger = logging.getLogger(__name__)

URL_PARAMETER = 'ehealth_core.ml_service_url'
TIMEOUT_PARAMETER = 'ehealth_core.ml_service_timeout'
DEFAULT_URL = 'http://127.0.0.1:8091'
DEFAULT_TIMEOUT = 5.0
LOOPBACK_HOSTS = ('127.0.0.1', 'localhost', '::1')


class MlServiceError(UserError):
    """The readmission model service could not provide a valid score."""


def service_settings(env):
    """(base URL, timeout) from the system parameters. Only loopback URLs are accepted (prototype policy)."""
    parameters = env['ir.config_parameter'].sudo()
    url = (parameters.get_param(URL_PARAMETER) or DEFAULT_URL).rstrip('/')
    if urlsplit(url).hostname not in LOOPBACK_HOSTS:
        raise MlServiceError(env._('The ML service URL %s is not a local address. This prototype only calls a '
                                   'service on 127.0.0.1.', url))
    try:
        timeout = float(parameters.get_param(TIMEOUT_PARAMETER) or DEFAULT_TIMEOUT)
    except ValueError:
        timeout = DEFAULT_TIMEOUT
    return url, timeout


def request_score(env, features):
    """POST the feature row to /predict and return the validated answer as a dict."""
    url, timeout = service_settings(env)
    try:
        response = requests.post(f'{url}/predict', json={'features': features}, timeout=timeout)
    except requests.Timeout:
        raise MlServiceError(env._('The ML service at %(url)s did not answer within %(timeout)s seconds.',
                                   url=url, timeout=timeout)) from None
    except requests.RequestException:
        raise MlServiceError(env._('The ML service at %s is not available. Start it with scripts\\run_ml_service.ps1.',
                                   url)) from None

    if response.status_code == 422:
        try:
            fields = sorted({'.'.join(map(str, e.get('loc', []))) for e in response.json().get('errors', [])})
        except (ValueError, AttributeError, TypeError):
            fields = []
        raise MlServiceError(env._('The ML service rejected the input: it does not match the model contract '
                                   '(fields: %s).', ', '.join(fields) or 'unknown'))
    if response.status_code != 200:
        raise MlServiceError(env._('The ML service answered with HTTP status %s.', response.status_code))
    try:
        answer = response.json()
    except ValueError:
        raise MlServiceError(env._('The ML service returned a response that is not JSON.')) from None

    score = answer.get('risk_score') if isinstance(answer, dict) else None
    if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(score) or not 0 <= score <= 1:
        raise MlServiceError(env._('The ML service returned no valid risk_score.'))
    if answer.get('model_version') != CONTRACT['model_version'] \
            or answer.get('model_artifact_sha256') != CONTRACT['artifact_sha256']:
        raise MlServiceError(env._(
            'The ML service runs model %(served)s, but the Odoo feature contract belongs to %(expected)s. Export '
            'the contract of the served model before scoring.',
            served=answer.get('model_version'), expected=CONTRACT['model_version']))
    _logger.info('readmission risk scored by model %s (%d features sent)', answer['model_version'], len(features))
    return {'risk_score': float(score), 'model_version': answer['model_version'],
            'model_artifact_sha256': answer['model_artifact_sha256']}
