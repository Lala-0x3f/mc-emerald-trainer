[Console]::InputEncoding  = [Text.UTF8Encoding]::new($false)
[Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)
chcp 65001 > $null

$ErrorActionPreference = "Stop"

Set-Location (Split-Path $MyInvocation.MyCommand.Path -Parent)
Set-Location ..

Write-Host "== MC Emerald Trainer: 一键启动（Windows）==" -ForegroundColor Cyan

if (-not (Test-Path ".\\.venv\\Scripts\\python.exe")) {
  python -m venv .venv
}

Write-Host "[1/6] 安装 CUDA 版 PyTorch（示例：cu124；按你的环境调整）" -ForegroundColor Cyan
& .\\.venv\\Scripts\\pip.exe install -U pip | Out-Null
& .\\.venv\\Scripts\\pip.exe uninstall -y torch | Out-Null
& .\\.venv\\Scripts\\pip.exe install --index-url https://download.pytorch.org/whl/cu124 torch | Out-Host

Write-Host "[2/6] 安装本项目依赖" -ForegroundColor Cyan
& .\\.venv\\Scripts\\pip.exe install ".[all]" | Out-Host

Write-Host "[3/6] 下载官方 diamond 模型" -ForegroundColor Cyan
& .\\.venv\\Scripts\\met.exe download-model --model-id mmmfrieddough/minecraft-schematic-generator-diamond --dest .\\models | Out-Host

$modelDir = ".\\models\\mmmfrieddough__minecraft-schematic-generator-diamond"
$inputDir = ".\\schems"
$h5 = ".\\data\\dataset.h5"
$name = "custom"

New-Item -ItemType Directory -Force $inputDir | Out-Null
New-Item -ItemType Directory -Force .\\data | Out-Null
New-Item -ItemType Directory -Force .\\runs | Out-Null

$hasData = Get-ChildItem -Path $inputDir -Recurse -File -ErrorAction SilentlyContinue | Where-Object { $_.Extension -in @(".schem",".bp") } | Select-Object -First 1
if ($null -eq $hasData) {
  Write-Host "未检测到数据文件：请把 .schem/.bp 放到 $inputDir（支持子目录）后重新运行。" -ForegroundColor Yellow
  exit 2
}

Write-Host "[4/6] 构建 HDF5 数据集（默认扫描 ./schems/ 及子目录）" -ForegroundColor Cyan
Remove-Item -Force $h5 -ErrorAction SilentlyContinue
& .\\.venv\\Scripts\\met.exe build-dataset `
  --model-dir $modelDir `
  --output $h5 `
  --dataset-name $name `
  --default-data-version 3700 | Out-Host

Write-Host "[5/6] 扩容 diamond -> emerald_s_base（8->12 层）" -ForegroundColor Cyan
& .\\.venv\\Scripts\\met.exe expand-emerald-s `
  --diamond-model-dir $modelDir `
  --output-dir .\\models\\emerald_s_base `
  --init-strategy copy_last | Out-Host

Write-Host "[6/6] 开始训练（Windows 示例参数；A100 请在 Linux 上跑 bf16）" -ForegroundColor Cyan
& .\\.venv\\Scripts\\met.exe train `
  --base-model-dir .\\models\\emerald_s_base `
  --dataset-hdf5 $h5 `
  --dataset-name $name `
  --output-dir .\\runs\\emerald_s_run1 `
  --device cuda `
  --precision 16-mixed `
  --epochs 1 `
  --batch-size 1 `
  --grad-accum 1 `
  --num-workers 0 | Out-Host

Write-Host "完成。导出模型目录：.\\runs\\emerald_s_run1\\exported_model" -ForegroundColor Green
