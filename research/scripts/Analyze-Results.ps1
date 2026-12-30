[CmdletBinding()]
param(
    [Parameter(Mandatory=$true)][string]$Manifest,
    [string]$Output = 'research/analysis/generated'
)
$ErrorActionPreference = 'Stop'
$repoRoot = Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
& (Join-Path $repoRoot '.venv\Scripts\python.exe') (Join-Path $repoRoot 'research\analysis\analyze.py') --manifest $Manifest --output $Output
if ($LASTEXITCODE -ne 0) { throw "Analysis failed ($LASTEXITCODE)" }
