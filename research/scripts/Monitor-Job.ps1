[CmdletBinding()]
param([string]$JobId, [switch]$Follow)
$ErrorActionPreference = 'Stop'
$repoRoot = Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
$cliArgs = @((Join-Path $PSScriptRoot 'launch.py'), 'monitor')
if ($JobId) { $cliArgs += @('--job-id', $JobId) }
if ($Follow) { $cliArgs += '--follow' }
& (Join-Path $repoRoot '.venv\Scripts\python.exe') @cliArgs
if ($LASTEXITCODE -ne 0) { throw "Monitoring command failed ($LASTEXITCODE)" }
