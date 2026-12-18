# Generate, label and extract features per seed, reusing completed steps.
# Seeds 42-46 include the original seed-42 pilot. Low-memory defaults address
# JVM allocation failures. Equivalence with the pilot settings was never established.
# See docs/thesis_phase4_synthea_validation.md and README.md section 6.2.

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
    # Use exit codes because PowerShell 5.1 can treat redirected stderr as errors.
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
