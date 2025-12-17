[Console]::InputEncoding  = [Text.UTF8Encoding]::new($false)
[Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)
chcp 65001 > $null

$ErrorActionPreference = "Stop"

# Fast end-to-end smoke test:
# - Build a tiny dataset from `..\test\*.schem` (sample-size=7, samples-per-file=1, no rotations)
# - Generate a tiny model (max_structure_size=7, small dim/layers) so CPU can finish quickly
# - Exercise the new multi-mask training path (layer/major/roof) + optional ItemSwapper palette loss

$ProjectDir = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path  # mc-emerald-trainer
$RepoRoot = (Resolve-Path (Join-Path $ProjectDir "..")).Path
$TestDir = Join-Path $RepoRoot "test"
$TestSchem = Get-ChildItem $TestDir -File -Filter "*.schem" | Sort-Object Length -Descending | Select-Object -First 1
if (-not $TestSchem) { throw "No .schem found under: $TestDir" }
Write-Host "Using schem:" $TestSchem.FullName

Push-Location $ProjectDir
try {
  $PyPath = (Resolve-Path (Join-Path $ProjectDir "src")).Path
  $env:PYTHONPATH = $PyPath

  $SmokeSchems = Join-Path $ProjectDir "schems_smoke"
  New-Item -ItemType Directory -Force -Path $SmokeSchems | Out-Null
  Copy-Item -Force $TestSchem.FullName (Join-Path $SmokeSchems "street_a.schem")
  Copy-Item -Force $TestSchem.FullName (Join-Path $SmokeSchems "street_b.schem")
  Copy-Item -Force $TestSchem.FullName (Join-Path $SmokeSchems "street_c.schem")

  $OutRun = Join-Path $ProjectDir "runs\smoke_win"
  New-Item -ItemType Directory -Force -Path $OutRun | Out-Null
  $OutRun = (Resolve-Path $OutRun).Path
  Write-Host "OutRun:" $OutRun

  $TinyModelDir = Join-Path $ProjectDir "models\smoke_tiny_model"
  New-Item -ItemType Directory -Force -Path $TinyModelDir | Out-Null
  $TinyModelDir = (Resolve-Path $TinyModelDir).Path

  # Generate a tiny model directory (no Lightning needed).
  $pyLines = @(
    'from pathlib import Path',
    'from mc_emerald_trainer.model.transformer_model import TransformerMinecraftStructureGenerator',
    '',
    ('out = Path(r"' + $TinyModelDir + '")'),
    'mapping = {',
    '  "universal_minecraft:__reserved_mask__": 0,',
    '  "universal_minecraft:air": 1,',
    '  "universal_minecraft:oak_log": 2,',
    '  "universal_minecraft:oak_planks": 3,',
    '  "universal_minecraft:oak_stairs": 4,',
    '  "universal_minecraft:oak_slab": 5,',
    '  "universal_minecraft:cobblestone": 6,',
    '}',
    'model = TransformerMinecraftStructureGenerator(',
    '  num_classes=128,',
    '  block_str_mapping=mapping,',
    '  max_structure_size=7,',
    '  embedding_dropout=0.1,',
    '  model_dim=64,',
    '  num_heads=4,',
    '  num_layers=2,',
    '  decoder_dropout=0.1,',
    '  embedding_dim=64,',
    ')',
    'model.save_pretrained(out)',
    'print(str(out))'
  )
  $pyLines | Set-Content -Encoding utf8 -Path (Join-Path -Path $OutRun -ChildPath "gen_tiny_model.py")

  python (Join-Path -Path $OutRun -ChildPath "gen_tiny_model.py")
  if ($LASTEXITCODE -ne 0) { throw "Tiny model generation failed (exit=$LASTEXITCODE)" }

  $DatasetH5 = Join-Path $ProjectDir "data\smoke_dataset.h5"
  if (Test-Path $DatasetH5) { Remove-Item -Force $DatasetH5 }

  # Build a tiny dataset (sample-size=7 greatly reduces attention sequence length).
  $buildArgs = @(
    "-c", "from mc_emerald_trainer.cli import app; app()",
    "build-dataset",
    "--model-dir", $TinyModelDir,
    "--input-dir", $SmokeSchems,
    "--output", $DatasetH5,
    "--dataset-name", "smoke",
    "--default-data-version", "3700",
    "--samples-per-file", "1",
    "--sample-size", "7",
    "--min-non-air", "10",
    "--no-augment-rotations"
  )
  python @buildArgs
  if ($LASTEXITCODE -ne 0) { throw "build-dataset failed (exit=$LASTEXITCODE)" }

  # Minimal training: CPU + 1 epoch + batch=1 + workers=0.
  $trainArgs = @(
    "-c", "from mc_emerald_trainer.cli import app; app()",
    "train",
    "--base-model-dir", $TinyModelDir,
    "--dataset-hdf5", $DatasetH5,
    "--dataset-name", "smoke",
    "--output-dir", $OutRun,
    "--device", "cpu",
    "--precision", "32",
    "--epochs", "1",
    "--batch-size", "1",
    "--num-workers", "0",
    "--grad-accum", "1",
    "--lr", "1e-4",
    "--weight-decay", "0.0",
    "--palette-loss-weight", "0.01",
    "--palette-pairs-per-step", "32"
  )
  python @trainArgs
  if ($LASTEXITCODE -ne 0) { throw "train failed (exit=$LASTEXITCODE)" }

  Write-Host "Done. Exported model:" (Join-Path $OutRun "exported_model")
} finally {
  Pop-Location
}
