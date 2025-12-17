[Console]::InputEncoding  = [Text.UTF8Encoding]::new($false)
[Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)
chcp 65001 > $null

$ErrorActionPreference = "Stop"

Set-Location (Split-Path $MyInvocation.MyCommand.Path -Parent)
Set-Location ..\..

$RepoRoot = (Get-Location).Path
$ProjectDir = Join-Path $RepoRoot "mc-emerald-trainer"
$DatasetDir = Join-Path $RepoRoot "building-dataset"

Write-Host "== MC Emerald Trainer: Local train (Windows / building-dataset) ==" -ForegroundColor Cyan

New-Item -ItemType Directory -Force $DatasetDir | Out-Null

Set-Location $ProjectDir

if (-not (Test-Path ".\\.venv\\Scripts\\python.exe")) {
  python -m venv .venv
}

& .\\.venv\\Scripts\\pip.exe install -U pip | Out-Null

Write-Host "[1/5] Install deps (first run may be slow)" -ForegroundColor Cyan
# If you already installed deps, you can comment out the next line.
& .\\.venv\\Scripts\\pip.exe install ".[all]" | Out-Host

$modelId = $env:MODEL_ID
if (-not $modelId) { $modelId = "mmmfrieddough/minecraft-schematic-generator-diamond" }
$modelRevision = $env:MODEL_REVISION
$destModelsDir = $env:DEST_MODELS_DIR
if (-not $destModelsDir) { $destModelsDir = ".\\models" }

Write-Host "[2/5] Download base model (diamond)" -ForegroundColor Cyan
if ($modelRevision) {
  & .\\.venv\\Scripts\\met.exe download-model --model-id $modelId --revision $modelRevision --dest $destModelsDir | Out-Host
} else {
  & .\\.venv\\Scripts\\met.exe download-model --model-id $modelId --dest $destModelsDir | Out-Host
}

$modelDir = Join-Path $destModelsDir ($modelId -replace "/", "__")
$outBase = $env:OUT_BASE
if (-not $outBase) { $outBase = ".\\models\\emerald_s_base" }

Write-Host "[3/5] Expand diamond -> emerald_s_base" -ForegroundColor Cyan
& .\\.venv\\Scripts\\met.exe expand-emerald-s `
  --diamond-model-dir $modelDir `
  --output-dir $outBase `
  --init-strategy copy_last | Out-Host

$datasetName = $env:DATASET_NAME
if (-not $datasetName) { $datasetName = "custom" }
$defaultDataVersion = $env:DEFAULT_DATA_VERSION
if (-not $defaultDataVersion) { $defaultDataVersion = "3700" }
$sampleSize = $env:SAMPLE_SIZE
if (-not $sampleSize) { $sampleSize = "15" }
$samplesPerFile = $env:SAMPLES_PER_FILE
if (-not $samplesPerFile) { $samplesPerFile = "32" }
$minNonAir = $env:MIN_NON_AIR
if (-not $minNonAir) { $minNonAir = "30" }

New-Item -ItemType Directory -Force .\\data | Out-Null
New-Item -ItemType Directory -Force .\\runs | Out-Null

$h5FromDir = Get-ChildItem $DatasetDir -File -Filter "*.h5" -ErrorAction SilentlyContinue | Select-Object -First 1
$h5Out = $env:H5_OUT
if (-not $h5Out) { $h5Out = ".\\data\\dataset.h5" }

Write-Host "[4/5] Prepare dataset" -ForegroundColor Cyan
if ($h5FromDir) {
  Write-Host ("Found HDF5: " + $h5FromDir.FullName + " (use directly)") -ForegroundColor Yellow
  $h5 = $h5FromDir.FullName
} else {
  $hasData = Get-ChildItem -Path $DatasetDir -Recurse -File -ErrorAction SilentlyContinue |
    Where-Object { $_.Extension -in @(".schem", ".bp") } | Select-Object -First 1
  if ($null -eq $hasData) {
    Write-Host ("No dataset found. Put *.h5 or *.schem/*.bp under: " + $DatasetDir) -ForegroundColor Yellow
    exit 2
  }

  Remove-Item -Force $h5Out -ErrorAction SilentlyContinue
  & .\\.venv\\Scripts\\met.exe build-dataset `
    --model-dir $modelDir `
    --input-dir $DatasetDir `
    --output $h5Out `
    --dataset-name $datasetName `
    --default-data-version $defaultDataVersion `
    --sample-size $sampleSize `
    --samples-per-file $samplesPerFile `
    --min-non-air $minNonAir | Out-Host
  $h5 = $h5Out
}

$runName = $env:RUN_NAME
if (-not $runName) { $runName = "emerald_s_local_run1" }
$outRun = $env:OUT_RUN
if (-not $outRun) { $outRun = (".\\runs\\" + $runName) }

$device = $env:DEVICE
if (-not $device) { $device = "auto" }
$precision = $env:PRECISION
if (-not $precision) { $precision = "auto" }
$epochs = $env:EPOCHS
if (-not $epochs) { $epochs = "1" }
$batchSize = $env:BATCH_SIZE
if (-not $batchSize) { $batchSize = "32" }
$gradAccum = $env:GRAD_ACCUM
if (-not $gradAccum) { $gradAccum = "1" }
$numWorkers = $env:NUM_WORKERS
if (-not $numWorkers) { $numWorkers = "0" }
$lr = $env:LR
if (-not $lr) { $lr = "1e-5" }
$weightDecay = $env:WEIGHT_DECAY
if (-not $weightDecay) { $weightDecay = "0.01" }

$paletteLossWeight = $env:PALETTE_LOSS_WEIGHT
if (-not $paletteLossWeight) { $paletteLossWeight = "0.0" }
$palettePairsPerStep = $env:PALETTE_PAIRS_PER_STEP
if (-not $palettePairsPerStep) { $palettePairsPerStep = "128" }

# palette loss：只有在仓库存在 ItemSwapper palettes 时才默认开启，避免报错
$itemswapperV2 = Join-Path $RepoRoot "ItemSwapper\\src\\main\\resources\\resourcepacks\\default\\assets\\itemswapper\\itemgroups\\v2"
if ((Test-Path $itemswapperV2) -and ($paletteLossWeight -eq "0.0")) {
  $paletteLossWeight = "0.01"
}

Write-Host "[5/5] Train" -ForegroundColor Cyan
& .\\.venv\\Scripts\\met.exe train `
  --base-model-dir $outBase `
  --dataset-hdf5 $h5 `
  --dataset-name $datasetName `
  --output-dir $outRun `
  --device $device `
  --precision $precision `
  --epochs $epochs `
  --batch-size $batchSize `
  --grad-accum $gradAccum `
  --num-workers $numWorkers `
  --lr $lr `
  --weight-decay $weightDecay `
  --rare-protect-n 3 `
  --major-topk 3 `
  --palette-loss-weight $paletteLossWeight `
  --palette-pairs-per-step $palettePairsPerStep | Out-Host

Write-Host ("Done. Exported model: " + (Join-Path $outRun "exported_model")) -ForegroundColor Green
