[CmdletBinding()]
param(
    [string]$Username = 'asapacsin',
    [switch]$Launch,
    [double]$ApprovedMaxUsd = 0
)
$ErrorActionPreference = 'Stop'
$repoRoot = Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
$cliArgs = @((Join-Path $PSScriptRoot 'launch.py'), 'collect-rollouts', '--username', $Username)
if ($Launch) { $cliArgs += @('--launch', '--approved-max-usd', $ApprovedMaxUsd.ToString([Globalization.CultureInfo]::InvariantCulture)) }
& (Join-Path $repoRoot '.venv\Scripts\python.exe') @cliArgs
if ($LASTEXITCODE -ne 0) { throw "Rollout collection command failed ($LASTEXITCODE)" }
