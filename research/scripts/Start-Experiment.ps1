[CmdletBinding()]
param(
    [ValidateSet('A','B','C','D','E','F','G')][string]$Group = 'C',
    [ValidateSet(42,43,44)][int]$Seed = 42,
    [string]$Username = 'asapacsin',
    [switch]$Smoke,
    [switch]$Launch,
    [double]$ApprovedMaxUsd = 0
)
$ErrorActionPreference = 'Stop'
$repoRoot = Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
$pythonExe = Join-Path $repoRoot '.venv\Scripts\python.exe'
$cliArgs = @((Join-Path $PSScriptRoot 'launch.py'), 'group', '--group', $Group, '--seed', "$Seed", '--username', $Username)
if ($Smoke) { $cliArgs += '--smoke' }
if ($Launch) { $cliArgs += @('--launch', '--approved-max-usd', $ApprovedMaxUsd.ToString([Globalization.CultureInfo]::InvariantCulture)) }
& $pythonExe @cliArgs
if ($LASTEXITCODE -ne 0) { throw "Experiment command failed ($LASTEXITCODE)" }
