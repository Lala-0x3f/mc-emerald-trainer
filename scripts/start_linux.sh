#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

echo "== MC Emerald Trainer: 一键启动（Linux）=="

if [[ ! -d ".venv" ]]; then
  python -m venv .venv
fi

source .venv/bin/activate
python -m pip install -U pip

echo "[1/6] 安装 CUDA 版 PyTorch（示例：cu124；按你的集群环境调整）"
python -m pip install --index-url https://download.pytorch.org/whl/cu124 torch

echo "[2/6] 安装本项目依赖"
python -m pip install ".[all]"

echo "[3/6] 下载官方 diamond 模型（如已存在会复用缓存）"
met download-model --model-id mmmfrieddough/minecraft-schematic-generator-diamond --dest ./models

MODEL_DIR="./models/mmmfrieddough__minecraft-schematic-generator-diamond"
INPUT_DIR="./schems"
H5="./data/dataset.h5"
NAME="custom"

mkdir -p "$INPUT_DIR" ./data ./runs ./models

if [[ -z "$(find "$INPUT_DIR" -type f \( -name '*.schem' -o -name '*.bp' \) 2>/dev/null | head -n 1)" ]]; then
  echo "未检测到数据文件：请把 .schem/.bp 放到 $INPUT_DIR（支持子目录）后重新运行。"
  exit 2
fi

echo "[4/6] 构建 HDF5 数据集（默认扫描 ./schems/ 及子目录）"
met build-dataset \
  --model-dir "$MODEL_DIR" \
  --output "$H5" \
  --dataset-name "$NAME" \
  --default-data-version 3700

echo "[5/6] 扩容 diamond -> emerald_s_base（8->12 层）"
met expand-emerald-s \
  --diamond-model-dir "$MODEL_DIR" \
  --output-dir ./models/emerald_s_base \
  --init-strategy copy_last

echo "[6/6] 开始训练（A100 推荐 bf16；这里默认 bf16）"
met train \
  --base-model-dir ./models/emerald_s_base \
  --dataset-hdf5 "$H5" \
  --dataset-name "$NAME" \
  --output-dir ./runs/emerald_s_run1 \
  --device cuda \
  --precision bf16 \
  --epochs 1 \
  --batch-size 64 \
  --grad-accum 1 \
  --num-workers 8

echo "完成。导出模型目录：./runs/emerald_s_run1/exported_model"
