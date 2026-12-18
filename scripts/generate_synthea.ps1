# Generate a new Synthea FHIR R4 run without overwriting earlier runs.
# Output precedence is -OutputRoot, EHEALTH_SYNTHEA_RAW_DIR, then data\synthea\raw.
# See README.md section 6.2 for the external JAR, Java runtime and reproduction commands.

param(
    [int]$Population = 100,
    [int]$Seed = 42,
    # Use YYYYMMDD for both dates. -r anchors ages and -e fixes the simulation
    # end, which otherwise depends on the run date.
    [string]$ReferenceDate = '20261122',
    [string]$EndDate = '',                 # defaults to the reference date
    [int]$YearsOfHistory = 10,             # 0 exports the full lifetime
    # Filter exports without changing the simulation.
    [string[]]$ExcludedResources = @(),
    [string]$OutputRoot = '',
    [string]$RunName = '',
    [string]$SyntheaHome = '',
    [int]$Threads = -1,                    # -1 uses the Synthea default thread count
    [string]$JavaMaxHeap = ''              # empty uses the JVM default heap limit
)

$ErrorActionPreference = 'Stop'

$ProjectRoot = Split-Path -Parent $PSScriptRoot
if (-not $SyntheaHome) { $SyntheaHome = Join-Path (Split-Path -Parent $ProjectRoot) 'synthea' }
if (-not $EndDate) { $EndDate = $ReferenceDate }
if (-not $OutputRoot) { $OutputRoot = $env:EHEALTH_SYNTHEA_RAW_DIR }
if (-not $OutputRoot) { $OutputRoot = Join-Path $ProjectRoot 'data\synthea\raw' }
# Accept arrays and comma-separated strings passed via powershell -File.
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

# Keep Synthea working files outside the repository.
$Started = Get-Date
Push-Location $SyntheaHome
try {
    # Use the exit code because PowerShell 5.1 can treat redirected Java warnings as errors.
    $ErrorActionPreference = 'Continue'
    & $Java @SyntheaArgs
    if ($LASTEXITCODE -ne 0) { throw "Synthea exited with code $LASTEXITCODE" }
} finally {
    $ErrorActionPreference = 'Stop'
    Pop-Location
}

# Record export filters and JVM settings missing from Synthea metadata.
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
