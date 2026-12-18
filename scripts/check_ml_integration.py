"""Technical end-to-end check of the Odoo <-> ML-service integration. Runs inside an Odoo shell, commits nothing.

Usage (PowerShell, repository root, with the ML service running: scripts\\run_ml_service.ps1):
    Get-Content scripts\\check_ml_integration.py | .\\.venv\\Scripts\\python.exe ..\\odoo19ce\\odoo-bin shell `
        -c config\\odoo.conf -d ehealth_thesis --no-http --log-level=warn
then compare the stored scores with direct model inference (ML environment):
    .\\.venv-ml\\Scripts\\python.exe ml\\src\\uci_validation.py integration

For every scorable inpatient encounter (as the admin user, an eHealth Manager): eligibility, time to build
the 26 inputs, time of the button's server method action_calculate_readmission_risk (eligibility +
features + HTTP call + storage), and the stored score, model version, artifact checksum and input hash.
Then the same action once against an unreachable service URL. Everything is rolled back at the end. The
result is written to ml/results/final_validation/e2e_odoo.json (git-ignored).
"""
import json
import time
from pathlib import Path

import odoo.addons.ehealth_core as ehealth_core
from odoo.addons.ehealth_core.services.ml_client import URL_PARAMETER, MlServiceError

OUTPUT = Path(ehealth_core.__file__).resolve().parents[3] / 'ml' / 'results' / 'final_validation' / 'e2e_odoo.json'
UNREACHABLE_URL = 'http://127.0.0.1:8099'

admin_env = env(user=env.ref('base.user_admin').id)  # noqa: F821 - provided by the Odoo shell
encounters = admin_env['ehealth.encounter'].search([('encounter_class', '=', 'IMP'), ('period_end', '!=', False)],
                                                   order='period_start')
result = {'encounters_checked': len(encounters), 'scored': [], 'not_scorable': []}
for encounter in encounters:
    check = encounter._check_readmission_prediction_eligibility()
    if not check['scorable']:
        result['not_scorable'].append({'encounter': encounter.id, 'reasons': check['reasons']})
        continue
    start = time.perf_counter()
    features = encounter._readmission_features()
    feature_ms = (time.perf_counter() - start) * 1000
    start = time.perf_counter()
    encounter.action_calculate_readmission_risk()
    action_ms = (time.perf_counter() - start) * 1000
    result['scored'].append({
        'encounter': encounter.id, 'type': encounter.type_display, 'eligible_uci_population': check['eligible'],
        'features': features, 'n_features': len(features), 'feature_build_ms': round(feature_ms, 1),
        'action_total_ms': round(action_ms, 1), 'stored_score': encounter.readmission_risk_score,
        'basis': encounter.readmission_score_basis, 'model_version': encounter.readmission_model_version,
        'model_artifact': encounter.readmission_model_artifact, 'input_hash': encounter.readmission_feature_hash,
        'cutoff_equals_discharge': encounter.readmission_feature_cutoff == encounter.period_end})

# Service unavailable: an unused local port, same transaction.
admin_env['ir.config_parameter'].sudo().set_param(URL_PARAMETER, UNREACHABLE_URL)
target = encounters.filtered(lambda e: e.id in {s['encounter'] for s in result['scored']})[:1]
before = target.read(['readmission_risk_score', 'readmission_scored_at'])[0]
start = time.perf_counter()
try:
    target.action_calculate_readmission_risk()
    outcome = 'UNEXPECTED: scored'
except MlServiceError as error:
    outcome = f'MlServiceError: {error}'
result['service_unavailable'] = {'url': UNREACHABLE_URL, 'outcome': outcome,
                                 'ms_until_message': round((time.perf_counter() - start) * 1000, 1),
                                 'stored_values_unchanged': target.read(['readmission_risk_score', 'readmission_scored_at'])[0] == before}
env.cr.rollback()  # noqa: F821 - nothing of this check is kept

scored = result['scored']
result['summary'] = {
    'scored': len(scored), 'not_scorable': len(result['not_scorable']),
    'inside_uci_population': sum(s['eligible_uci_population'] for s in scored),
    'feature_build_ms_mean': round(sum(s['feature_build_ms'] for s in scored) / len(scored), 1) if scored else None,
    'action_total_ms_mean': round(sum(s['action_total_ms'] for s in scored) / len(scored), 1) if scored else None,
    'action_total_ms_max': max((s['action_total_ms'] for s in scored), default=None),
    'model_versions': sorted({s['model_version'] for s in scored}),
    'model_artifacts': sorted({s['model_artifact'] for s in scored}),
}
OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(json.dumps(result, indent=2, default=str) + '\n', encoding='utf-8')
print(json.dumps({k: v for k, v in result.items() if k != 'scored'}, indent=2, default=str))
