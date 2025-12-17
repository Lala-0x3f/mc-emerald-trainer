[Console]::InputEncoding  = [Text.UTF8Encoding]::new($false)
[Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)
chcp 65001 > $null

$ErrorActionPreference = "Stop"

Set-Location (Split-Path $MyInvocation.MyCommand.Path -Parent)
Set-Location ..\..

$RepoRoot = (Get-Location).Path
$ModalScript = Join-Path $RepoRoot "mc-emerald-trainer\\modal_train.py"
$DatasetDir = Join-Path $RepoRoot "building-dataset"

Write-Host "== MC Emerald Trainer: Modal train (Windows) ==" -ForegroundColor Cyan

if (-not (Get-Command modal -ErrorAction SilentlyContinue)) {
  Write-Host "Missing modal CLI. Run: pip install modal && modal setup" -ForegroundColor Yellow
  exit 2
}

if (-not $env:PYTHONUTF8) { $env:PYTHONUTF8 = "1" }
if (-not $env:PYTHONIOENCODING) { $env:PYTHONIOENCODING = "utf-8" }
if (-not $env:MODAL_LOGLEVEL) { $env:MODAL_LOGLEVEL = "INFO" }

New-Item -ItemType Directory -Force $DatasetDir | Out-Null

if (-not $env:MC_EMERALD_MODAL_GPU) { $env:MC_EMERALD_MODAL_GPU = "A10G" }
$runName = $env:RUN_NAME
if (-not $runName) { $runName = "modal_run1" }

Write-Host ("GPU: " + $env:MC_EMERALD_MODAL_GPU) -ForegroundColor Cyan
Write-Host ("RUN_NAME: " + $runName) -ForegroundColor Cyan
Write-Host ("DATA: " + $DatasetDir) -ForegroundColor Cyan

modal run $ModalScript --run-name $runName
