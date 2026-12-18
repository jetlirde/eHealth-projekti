# Starts Odoo 19 CE (external checkout in ..\odoo19ce) with the eHealth project config.
# Any extra arguments are passed straight to odoo-bin, e.g.:
#   .\scripts\run_odoo.ps1
#   .\scripts\run_odoo.ps1 -i ehealth_core --stop-after-init
#   .\scripts\run_odoo.ps1 -u ehealth_core --dev=xml

$ErrorActionPreference = 'Stop'

$ProjectRoot = Split-Path -Parent $PSScriptRoot
$OdooRoot    = Join-Path (Split-Path -Parent $ProjectRoot) 'odoo19ce'
$Python      = Join-Path $ProjectRoot '.venv\Scripts\python.exe'
$Config      = Join-Path $ProjectRoot 'config\odoo.conf'

if (-not (Test-Path $Config)) {
    throw "Missing $Config - copy config\odoo.conf.example to config\odoo.conf and adjust it."
}

& $Python (Join-Path $OdooRoot 'odoo-bin') -c $Config @args
exit $LASTEXITCODE
