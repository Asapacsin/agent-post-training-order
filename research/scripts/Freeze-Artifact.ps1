[CmdletBinding()]
param(
    [Parameter(Mandatory=$true)][ValidateSet('B','C','D','E','F','G','raw','prepared','filtered')][string]$Artifact,
    [ValidateSet(42)][int]$Seed = 42,
    [string]$Username = 'asapacsin'
)
$ErrorActionPreference = 'Stop'
$repoRoot = Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
& (Join-Path $repoRoot '.venv\Scripts\python.exe') (Join-Path $PSScriptRoot 'launch.py') freeze --artifact $Artifact --seed $Seed --username $Username
if ($LASTEXITCODE -ne 0) { throw "Checkpoint freezing failed ($LASTEXITCODE)" }
