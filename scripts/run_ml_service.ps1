# Starts the local readmission-model inference service (ml/service/readmission_service.py) with the
# separate ML environment .venv-ml. It always binds to 127.0.0.1 (loopback only).
#   .\scripts\run_ml_service.ps1                 # port 8091, model ml\models\uci_readmission_v1
#   .\scripts\run_ml_service.ps1 -Port 8092
# Environment overrides: EHEALTH_ML_PORT, EHEALTH_ML_MODEL_DIR. Odoo reads the URL from the system
# parameter ehealth_core.ml_service_url (default http://127.0.0.1:8091).
param(
    [int]$Port = $(if ($env:EHEALTH_ML_PORT) { [int]$env:EHEALTH_ML_PORT } else { 8091 }),
    [string]$ModelDir = $env:EHEALTH_ML_MODEL_DIR
)

$ErrorActionPreference = 'Stop'

$ProjectRoot = Split-Path -Parent $PSScriptRoot
$Python      = Join-Path $ProjectRoot '.venv-ml\Scripts\python.exe'
$Service     = Join-Path $ProjectRoot 'ml\service\readmission_service.py'
if (-not $ModelDir) { $ModelDir = Join-Path $ProjectRoot 'ml\models\uci_readmission_v1' }

if (-not (Test-Path $Python)) {
    throw "Missing $Python - create the ML environment (docs/ml_model_comparison.md section 11)."
}
if (-not (Test-Path (Join-Path $ModelDir 'platform.joblib'))) {
    throw "Missing $ModelDir\platform.joblib - run ml\src\uci_models.py first."
}

& $Python $Service --port $Port --model-dir $ModelDir
exit $LASTEXITCODE
