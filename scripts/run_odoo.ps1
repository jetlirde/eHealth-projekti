# Run Odoo 19 CE from ..\odoo19ce with the project configuration.
# Forward extra arguments to odoo-bin. See README.md section 5 for setup.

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
