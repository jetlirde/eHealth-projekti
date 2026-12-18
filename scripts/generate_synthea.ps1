# Generates a reproducible Synthea FHIR R4 dataset into <OutputRoot>\<RunName>\.
# Synthea and its Java runtime live OUTSIDE this repository (default: ..\synthea):
#   ..\synthea\synthea-4.0.0\synthea-with-dependencies.jar
#   ..\synthea\jre\<temurin-jre>\bin\java.exe
# Raw runs are immutable: an existing run folder is never overwritten.
#
# Raw output location (large: ~3-10 MB per patient), first match wins:
#   1. -OutputRoot <dir>
#   2. environment variable EHEALTH_SYNTHEA_RAW_DIR
#   3. data\synthea\raw\ inside this repository
#
# Usage:
#   .\scripts\generate_synthea.ps1                       # 100 patients, seed 42 (development run)
#   .\scripts\generate_synthea.ps1 -Population 1000 -YearsOfHistory 0 `
#       -ExcludedResources Claim,ExplanationOfBenefit -OutputRoot ..\data\synthea_raw

param(
    [int]$Population = 100,
    [int]$Seed = 42,
    # Synthea has two dates (YYYYMMDD). -r is the reference date that population ages refer to;
    # -e is the end of the simulation. Without -e, Synthea ends at the wall-clock time of the run,
    # which makes the output depend on the day it is generated.
    [string]$ReferenceDate = '20261122',
    [string]$EndDate = '',                 # default: same as -ReferenceDate (fixed, reproducible)
    [int]$YearsOfHistory = 10,             # Synthea default; 0 exports the full lifetime
    # FHIR resource types left out of the export (Patient and Encounter are always exported).
    # Export-only filter: the simulation itself is unchanged.
    [string[]]$ExcludedResources = @(),
    [string]$OutputRoot = '',
    [string]$RunName = '',
    [string]$SyntheaHome = '',
    [int]$Threads = -1,                    # generate.thread_pool_size; -1 = one per CPU (Synthea default)
    [string]$JavaMaxHeap = ''              # e.g. '3g' -> -Xmx3g; empty = JVM default (1/4 of RAM)
)

$ErrorActionPreference = 'Stop'

$ProjectRoot = Split-Path -Parent $PSScriptRoot
if (-not $SyntheaHome) { $SyntheaHome = Join-Path (Split-Path -Parent $ProjectRoot) 'synthea' }
if (-not $EndDate) { $EndDate = $ReferenceDate }
if (-not $OutputRoot) { $OutputRoot = $env:EHEALTH_SYNTHEA_RAW_DIR }
if (-not $OutputRoot) { $OutputRoot = Join-Path $ProjectRoot 'data\synthea\raw' }
# Accept both -ExcludedResources A,B (array) and "A,B" (single string, e.g. via powershell -File).
$Excluded = @($ExcludedResources | ForEach-Object { $_ -split ',' } | ForEach-Object { $_.Trim() } | Where-Object { $_ })

$Jar = Join-Path $SyntheaHome 'synthea-4.0.0\synthea-with-dependencies.jar'
$Java = Get-ChildItem -Path (Join-Path $SyntheaHome 'jre') -Filter java.exe -Recurse -ErrorAction SilentlyContinue |
    Select-Object -First 1 -ExpandProperty FullName
if (-not $Java) { throw "No Java runtime found under $SyntheaHome\jre (Synthea 4 needs JDK 17+)." }
if (-not (Test-Path $Jar)) { throw "Synthea jar not found: $Jar" }

if (-not $RunName) {
    $RunName = "synthea-4.0.0_p${Population}_seed${Seed}_ref${ReferenceDate}"
    if ($EndDate -ne $ReferenceDate) { $RunName += "_end${EndDate}" }
    if ($YearsOfHistory -ne 10) { $RunName += "_hist${YearsOfHistory}" }
    if ($Excluded) { $RunName += '_excl-' + (($Excluded | Sort-Object) -join '-') }
}
$OutDir = Join-Path $OutputRoot $RunName
if (Test-Path $OutDir) { throw "$OutDir already exists - raw runs are immutable, choose another -RunName." }

$JavaArgs = @()
if ($JavaMaxHeap) { $JavaArgs += "-Xmx$JavaMaxHeap" }
$SyntheaArgs = $JavaArgs + @(
    '-jar', $Jar,
    '-p', $Population,
    '-s', $Seed,
    '-cs', $Seed,
    '-r', $ReferenceDate,
    '-e', $EndDate,
    # No trailing backslash: PowerShell 5.1 would escape the closing quote of a path with spaces.
    '--exporter.baseDirectory', $OutDir,
    '--exporter.years_of_history', $YearsOfHistory,
    '--exporter.fhir.export', 'true',
    '--exporter.fhir.use_us_core_ig', 'true',
    '--exporter.fhir.us_core_version', '6.1.0',
    '--exporter.fhir.transaction_bundle', 'true',
    '--exporter.fhir.bulk_data', 'false',
    '--exporter.hospital.fhir.export', 'true',
    '--exporter.practitioner.fhir.export', 'true',
    '--exporter.metadata.export', 'true',
    '--exporter.csv.export', 'false'
)
if ($Excluded) { $SyntheaArgs += @('--exporter.fhir.excluded_resources', ($Excluded -join ',')) }
if ($Threads -ne -1) { $SyntheaArgs += @('--generate.thread_pool_size', $Threads) }

Write-Host "Java   : $Java"
Write-Host "Synthea: $Jar"
Write-Host "Output : $OutDir"
Write-Host "Command: java $($SyntheaArgs -join ' ')"

# Run from the Synthea folder so Synthea never writes stray files into the repository.
$Started = Get-Date
Push-Location $SyntheaHome
try {
    # Judge Java by its exit code only: when this script's output is redirected (e.g. *> run.log),
    # PowerShell 5.1 turns Java's stderr lines (SLF4J warnings) into errors that 'Stop' would abort on.
    $ErrorActionPreference = 'Continue'
    & $Java @SyntheaArgs
    if ($LASTEXITCODE -ne 0) { throw "Synthea exited with code $LASTEXITCODE" }
} finally {
    $ErrorActionPreference = 'Stop'
    Pop-Location
}

# Synthea's own metadata/*.json does not record export filters or JVM settings: keep them with the run.
[ordered]@{
    run_name           = $RunName
    population         = $Population
    seed               = $Seed
    clinician_seed     = $Seed
    reference_date     = $ReferenceDate
    end_date           = $EndDate
    years_of_history   = $YearsOfHistory
    excluded_resources = $Excluded
    thread_pool_size   = $Threads
    java_max_heap      = $JavaMaxHeap
    java               = $Java
    synthea_jar        = $Jar
    started            = $Started.ToString('o')
    finished           = (Get-Date).ToString('o')
    command            = "java $($SyntheaArgs -join ' ')"
} | ConvertTo-Json | Set-Content -Path (Join-Path $OutDir 'generation.json') -Encoding UTF8

$Meta = Get-ChildItem (Join-Path $OutDir 'metadata') -Filter *.json | Select-Object -First 1 | Get-Content -Raw | ConvertFrom-Json
if ($Meta.endTime -ne $EndDate -or $Meta.referenceTime -ne $ReferenceDate) {
    Write-Warning "Synthea metadata reports referenceTime=$($Meta.referenceTime) endTime=$($Meta.endTime), expected $ReferenceDate / $EndDate."
}
