[Console]::InputEncoding  = [Text.UTF8Encoding]::new($false)
[Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)
chcp 65001 > $null

$ErrorActionPreference = "Stop"

Set-Location (Split-Path $MyInvocation.MyCommand.Path -Parent)
Set-Location ..\..

$RepoRoot = (Get-Location).Path
$ModalScript = Join-Path $RepoRoot "mc-emerald-trainer\\modal_smoke_test.py"

Write-Host "== MC Emerald Trainer: Modal smoke test (Windows) ==" -ForegroundColor Cyan

if (-not (Get-Command modal -ErrorAction SilentlyContinue)) {
  Write-Host "Missing modal CLI. Run: pip install modal && modal setup" -ForegroundColor Yellow
  exit 2
}

if (-not $env:PYTHONUTF8) { $env:PYTHONUTF8 = "1" }
if (-not $env:PYTHONIOENCODING) { $env:PYTHONIOENCODING = "utf-8" }
if (-not $env:MODAL_LOGLEVEL) { $env:MODAL_LOGLEVEL = "INFO" }

if (-not $env:MC_EMERALD_MODAL_GPU) { $env:MC_EMERALD_MODAL_GPU = "any" }
$runName = $env:RUN_NAME
if (-not $runName) { $runName = "modal_smoke_street" }

Write-Host ("GPU: " + $env:MC_EMERALD_MODAL_GPU) -ForegroundColor Cyan
Write-Host ("RUN_NAME: " + $runName) -ForegroundColor Cyan
Write-Host ("TEST_DIR: " + (Join-Path $RepoRoot "test")) -ForegroundColor Cyan

modal run $ModalScript --run-name $runName
