[CmdletBinding()]
param([switch]$SkipAuth)
$ErrorActionPreference = 'Stop'
$repoRoot = Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
$pythonExe = Join-Path $repoRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $pythonExe)) { throw 'Run research\scripts\Bootstrap.ps1 first.' }
git --version
& $pythonExe --version
& (Join-Path $repoRoot '.venv\Scripts\uv.exe') --version
& (Join-Path $repoRoot '.venv\Scripts\hf.exe') --version
if (-not $SkipAuth) {
    & (Join-Path $repoRoot '.venv\Scripts\hf.exe') auth whoami
    if ($LASTEXITCODE -ne 0) { throw 'Sign in locally with .\.venv\Scripts\hf.exe auth login; do not put your token in a file or chat.' }
}
Push-Location $repoRoot
try {
    & $pythonExe -m unittest discover -s research/tests -v
    if ($LASTEXITCODE -ne 0) { throw 'Research checks failed' }
} finally { Pop-Location }
