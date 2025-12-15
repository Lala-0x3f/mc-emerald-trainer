#!/usr/bin/env bash
set -euo pipefail

echo "== MC Emerald Trainer: Linux CUDA 安装脚本 =="

if [[ ! -f ".venv/bin/python" ]]; then
  echo "未找到 .venv/bin/python，请先：python -m venv .venv" >&2
  exit 1
fi

source .venv/bin/activate
python -m pip install -U pip

echo "[1/3] 安装 CUDA 版 PyTorch（默认 cu124，可按需修改）"
pip install --index-url https://download.pytorch.org/whl/cu124 torch

echo "[2/3] 安装本项目依赖"
pip install -e ".[all]"

echo "[3/3] 验证"
met system-info --json | head -n 60

