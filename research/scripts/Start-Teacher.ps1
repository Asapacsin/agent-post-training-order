[CmdletBinding()]
param(
    [switch]$Pilot,
    [switch]$TeacherApproved,
    [string]$Username = 'asapacsin',
    [switch]$Launch,
    [double]$ApprovedMaxUsd = 0
)
$ErrorActionPreference = 'Stop'
$repoRoot = Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
$action = if ($Pilot) { 'teacher-pilot' } else { 'teacher' }
$cliArgs = @((Join-Path $PSScriptRoot 'launch.py'), $action, '--username', $Username)
if ($TeacherApproved) { $cliArgs += '--teacher-approved' }
if ($Launch) { $cliArgs += @('--launch', '--approved-max-usd', $ApprovedMaxUsd.ToString([Globalization.CultureInfo]::InvariantCulture)) }
& (Join-Path $repoRoot '.venv\Scripts\python.exe') @cliArgs
if ($LASTEXITCODE -ne 0) { throw "Teacher command failed ($LASTEXITCODE)" }
