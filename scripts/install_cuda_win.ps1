[Console]::InputEncoding  = [Text.UTF8Encoding]::new($false)
[Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)
chcp 65001 > $null

$ErrorActionPreference = "Stop"

Write-Host "== MC Emerald Trainer: Windows CUDA 安装脚本 ==" -ForegroundColor Cyan

if (-not (Test-Path ".\\.venv\\Scripts\\python.exe")) {
  throw "未找到 .\\.venv\\Scripts\\python.exe，请先：python -m venv .venv"
}

Write-Host "[1/3] 检测 NVIDIA-SMI..." -ForegroundColor Cyan
$nvsmi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
if ($null -eq $nvsmi) {
  Write-Warning "未找到 nvidia-smi。请确认已安装 NVIDIA 驱动。"
} else {
  nvidia-smi
}

Write-Host "[2/3] 安装 CUDA 版 PyTorch（cu124）..." -ForegroundColor Cyan
& .\\.venv\\Scripts\\pip.exe uninstall -y torch | Out-Host
& .\\.venv\\Scripts\\pip.exe install --index-url https://download.pytorch.org/whl/cu124 torch | Out-Host

Write-Host "[3/3] 安装本项目依赖..." -ForegroundColor Cyan
& .\\.venv\\Scripts\\pip.exe install -e ".[all]" | Out-Host

met system-info --json | Select-Object -First 80

