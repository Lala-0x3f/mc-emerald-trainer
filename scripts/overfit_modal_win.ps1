[Console]::InputEncoding  = [Text.UTF8Encoding]::new($false)
[Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)
chcp 65001 > $null

$ErrorActionPreference = "Stop"

Set-Location (Split-Path $MyInvocation.MyCommand.Path -Parent)
Set-Location ..\..

$RepoRoot = (Get-Location).Path
$ModalScript = Join-Path $RepoRoot "mc-emerald-trainer\\modal_overfit_test.py"

Write-Host "== MC Emerald Trainer: Modal overfit test (Windows) ==" -ForegroundColor Cyan

if (-not (Get-Command modal -ErrorAction SilentlyContinue)) {
  Write-Host "Missing modal CLI. Run: pip install modal && modal setup" -ForegroundColor Yellow
  exit 2
}

if (-not $env:PYTHONUTF8) { $env:PYTHONUTF8 = "1" }
if (-not $env:PYTHONIOENCODING) { $env:PYTHONIOENCODING = "utf-8" }
if (-not $env:MODAL_LOGLEVEL) { $env:MODAL_LOGLEVEL = "INFO" }

if (-not $env:MC_EMERALD_MODAL_GPU) { $env:MC_EMERALD_MODAL_GPU = "any" }
$runName = $env:RUN_NAME
if (-not $runName) { $runName = "modal_overfit_street" }

Write-Host ("GPU: " + $env:MC_EMERALD_MODAL_GPU) -ForegroundColor Cyan
Write-Host ("RUN_NAME: " + $runName) -ForegroundColor Cyan

# Optional overrides:
#   $env:OVERFIT_EPOCHS = "2000"
#   $env:OVERFIT_LR = "0.005"
#   $env:OVERFIT_TARGET_LOSS = "0.05"
#   $env:OVERFIT_SAMPLE_SIZE = "9"

$epochs = $env:OVERFIT_EPOCHS; if (-not $epochs) { $epochs = "2000" }
$lr = $env:OVERFIT_LR; if (-not $lr) { $lr = "0.005" }
$targetLoss = $env:OVERFIT_TARGET_LOSS; if (-not $targetLoss) { $targetLoss = "0.05" }
$sampleSize = $env:OVERFIT_SAMPLE_SIZE; if (-not $sampleSize) { $sampleSize = "9" }

modal run $ModalScript --run-name $runName --max-epochs $epochs --learning-rate $lr --target-loss $targetLoss --sample-size $sampleSize

