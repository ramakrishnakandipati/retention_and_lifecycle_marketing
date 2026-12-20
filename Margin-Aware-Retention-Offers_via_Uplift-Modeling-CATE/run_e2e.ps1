# Windows wrapper: runs run_e2e.sh through Git Bash.  Usage: .\run_e2e.ps1 [-Fast]
param([switch]$Fast)
$bash = (Get-Command bash -ErrorAction SilentlyContinue).Source
if (-not $bash) { $bash = "C:\Program Files\Git\bin\bash.exe" }
if ($Fast) { $env:FAST = "1" }
Set-Location $PSScriptRoot
& $bash ./run_e2e.sh
exit $LASTEXITCODE
