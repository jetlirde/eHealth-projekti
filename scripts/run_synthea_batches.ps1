# Staged Synthea generation for the extended evaluation (docs/synthea_ml_extended_evaluation.md).
# Each batch is an independent 1,000-living-patient run with its own seed. For every seed it runs the
# existing, unchanged tools in order, and skips a step whose output already exists (nothing is overwritten):
#   1. scripts\generate_synthea.ps1      raw FHIR run           <raw>\<run>\
#   2. scripts\analyze_synthea_fhir.py   reference cohort/labels data\processed\<run>\readmission_analysis.csv
#   3. ml\src\readmission_features.py    leakage-safe features  data\processed\ml\<run>\readmission_features.csv
# Batch seed 42 is the existing 1,000-patient pilot, which is reused as it is.
#
# Low-memory settings: this 7.8 GB machine has little free commit, and a 4-thread / 3 GB heap run failed
# with a JVM commit error. One generator thread, a 1.2 GB heap and the serial collector (JAVA_TOOL_OPTIONS)
# change only memory use, not the simulated content (synthea_pilot_1000.md section 2).
#
# Usage:
#   .\scripts\run_synthea_batches.ps1 -Seeds 43,44,45,46          # stage 1: with seed 42, 5,000 patients
#   .\scripts\run_synthea_batches.ps1 -Seeds 47,48,49,50,51       # stage 2: 10,000 patients

param(
    [Parameter(Mandatory = $true)][int[]]$Seeds,
    [int]$Population = 1000,
    [string]$RawRoot = (Join-Path (Split-Path -Parent (Split-Path -Parent $PSScriptRoot)) 'data\synthea_raw'),
    [string]$LogRoot = (Join-Path (Split-Path -Parent (Split-Path -Parent $PSScriptRoot)) 'data\synthea_logs'),
    [int]$Threads = 1,
    [string]$JavaMaxHeap = '1200m',
    [string]$JavaToolOptions = '-XX:+UseSerialGC'
)

$ErrorActionPreference = 'Stop'
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$Python = Join-Path $ProjectRoot '.venv\Scripts\python.exe'
$env:PYTHONIOENCODING = 'utf-8'
$env:EHEALTH_SYNTHEA_RAW_DIR = $RawRoot

function Invoke-Logged([string]$Log, [scriptblock]$Step) {
    # Judge native tools by their exit code only (see generate_synthea.ps1 for the PowerShell 5.1 stderr issue).
    $ErrorActionPreference = 'Continue'
    & $Step *>&1 | Out-File -FilePath $Log -Encoding utf8 -Append
    $code = $LASTEXITCODE
    $ErrorActionPreference = 'Stop'
    return $code
}

foreach ($Seed in $Seeds) {
    $Run = "synthea-4.0.0_p${Population}_seed${Seed}_ref20261122_hist0_excl-Claim-ExplanationOfBenefit"
    $Fhir = Join-Path $RawRoot "$Run\fhir"
    $Analysis = Join-Path $ProjectRoot "data\processed\$Run\readmission_analysis.csv"
    $Features = Join-Path $ProjectRoot "data\processed\ml\$Run\readmission_features.csv"
    $Log = Join-Path $LogRoot "$Run.log"

    if (-not (Test-Path (Join-Path $RawRoot "$Run\generation.json"))) {
        if (Test-Path (Join-Path $RawRoot $Run)) { throw "$Run exists without generation.json (incomplete run): inspect it first." }
        Write-Host "[$(Get-Date -Format s)] seed $Seed : generating"
        "JAVA_TOOL_OPTIONS=$JavaToolOptions" | Out-File -FilePath $Log -Encoding utf8
        $env:JAVA_TOOL_OPTIONS = $JavaToolOptions
        $code = Invoke-Logged $Log {
            & (Join-Path $PSScriptRoot 'generate_synthea.ps1') -Population $Population -Seed $Seed -ReferenceDate 20261122 `
                -EndDate 20261122 -YearsOfHistory 0 -ExcludedResources Claim,ExplanationOfBenefit -Threads $Threads `
                -JavaMaxHeap $JavaMaxHeap -OutputRoot $RawRoot
        }
        Remove-Item Env:\JAVA_TOOL_OPTIONS
        if (-not (Test-Path (Join-Path $RawRoot "$Run\generation.json"))) { throw "seed $Seed : generation failed, see $Log" }
    }
    if (-not (Test-Path $Analysis)) {
        Write-Host "[$(Get-Date -Format s)] seed $Seed : reference analysis"
        $code = Invoke-Logged "$Log.analysis.txt" { & $Python (Join-Path $ProjectRoot 'scripts\analyze_synthea_fhir.py') --fhir-dir $Fhir }
        if ($code -ne 0) { throw "seed $Seed : analysis failed ($code)" }
    }
    if (-not (Test-Path $Features)) {
        Write-Host "[$(Get-Date -Format s)] seed $Seed : features"
        $code = Invoke-Logged "$Log.features.txt" {
            & $Python (Join-Path $ProjectRoot 'ml\src\readmission_features.py') fhir $Fhir --workers 1 --reference $Analysis
        }
        if ($code -ne 0) { throw "seed $Seed : feature extraction failed or disagrees with the reference ($code)" }
    }
    Write-Host "[$(Get-Date -Format s)] seed $Seed : done"
}
