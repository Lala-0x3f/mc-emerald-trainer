[Console]::InputEncoding  = [Text.UTF8Encoding]::new($false)
[Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)
chcp 65001 > $null

$ErrorActionPreference = "Stop"

Write-Host "== build-dataset 冒烟测试 ==" -ForegroundColor Cyan

# 你可以按需修改这些路径
$modelDir = "e:\pr-建筑补全\mc-finetune-studio\models\mmmfrieddough__minecraft-schematic-generator-diamond"
$inputDir = "D:\git\schemFixer\data"
$outH5 = "e:\pr-建筑补全\mc-emerald-trainer\data\build_test.h5"

if (-not (Test-Path $modelDir)) { throw "模型目录不存在: $modelDir" }
if (-not (Test-Path $inputDir)) { throw "输入目录不存在: $inputDir" }

New-Item -ItemType Directory -Force (Split-Path $outH5) | Out-Null
Remove-Item -Force $outH5 -ErrorAction SilentlyContinue

met build-dataset `
  --model-dir $modelDir `
  --input-dir $inputDir `
  --output $outH5 `
  --dataset-name smoke `
  --default-data-version 3700 `
  --samples-per-file 2 `
  --min-non-air 40 `
  --seed 0

Write-Host "完成: $outH5" -ForegroundColor Green

