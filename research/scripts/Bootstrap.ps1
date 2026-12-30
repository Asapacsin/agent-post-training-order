[CmdletBinding()]
param()
$ErrorActionPreference = 'Stop'
$repoRoot = Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
$pythonExe = Join-Path $repoRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $pythonExe)) {
    python -m venv (Join-Path $repoRoot '.venv')
    if ($LASTEXITCODE -ne 0) { throw 'Python 3.12+ is required' }
}
& $pythonExe -m pip install -r (Join-Path $repoRoot 'research\requirements-local.txt')
if ($LASTEXITCODE -ne 0) { throw 'Tool installation failed' }
Write-Output 'Local tooling installed. GPU packages are resolved only inside remote Jobs.'
