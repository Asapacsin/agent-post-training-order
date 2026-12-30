[CmdletBinding()]
param(
    [ValidateSet('A','B','C','D','E','F','G')][string[]]$Groups = @('C'),
    [ValidateSet(42,43,44)][int]$Seed = 42,
    [string]$Username = 'asapacsin',
    [switch]$Launch,
    [double]$ApprovedMaxUsd = 0
)
$ErrorActionPreference = 'Stop'
$repoRoot = Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
$cliArgs = @((Join-Path $PSScriptRoot 'launch.py'), 'evaluate', '--seed', "$Seed", '--username', $Username, '--groups') + $Groups
if ($Launch) { $cliArgs += @('--launch', '--approved-max-usd', $ApprovedMaxUsd.ToString([Globalization.CultureInfo]::InvariantCulture)) }
& (Join-Path $repoRoot '.venv\Scripts\python.exe') @cliArgs
if ($LASTEXITCODE -ne 0) { throw "Evaluation command failed ($LASTEXITCODE)" }
