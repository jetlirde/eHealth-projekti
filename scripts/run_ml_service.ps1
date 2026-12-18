# Run the loopback-only inference service in .venv-ml.
# Match ehealth_core.ml_service_url to the selected port (default 8091).
# See README.md sections 2 and 3 for setup and inference.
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
    throw "Missing $Python - create the ML environment (README.md section 2)."
}
if (-not (Test-Path (Join-Path $ModelDir 'platform.joblib'))) {
    throw "Missing $ModelDir\platform.joblib - run ml\src\uci_models.py first."
}

& $Python $Service --port $Port --model-dir $ModelDir
exit $LASTEXITCODE
