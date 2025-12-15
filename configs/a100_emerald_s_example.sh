#!/usr/bin/env bash
set -euo pipefail

# Emerald-S（方案1）A100 80GB 训练示例（单机单卡）
# 说明：
# - 你需要先准备好 HDF5 数据集（可用 mc-finetune-studio 构建）
# - 先 expand 生成 emerald_s_base，再 train
# - batch_size/grad_accum 需要按你的数据与显存实际微调

DIAMOND_DIR="/path/to/diamond_model_dir"
DATASET_H5="/path/to/dataset.h5"
DATASET_NAME="custom"

OUT_BASE="./models/emerald_s_base"
OUT_RUN="./runs/emerald_s_run1"

met expand-emerald-s \
  --diamond-model-dir "${DIAMOND_DIR}" \
  --output-dir "${OUT_BASE}" \
  --init-strategy copy_last

met train \
  --base-model-dir "${OUT_BASE}" \
  --dataset-hdf5 "${DATASET_H5}" \
  --dataset-name "${DATASET_NAME}" \
  --output-dir "${OUT_RUN}" \
  --device cuda \
  --precision bf16 \
  --epochs 1 \
  --batch-size 64 \
  --grad-accum 1 \
  --num-workers 8 \
  --lr 1e-5 \
  --weight-decay 0.01

echo "完成。导出目录：${OUT_RUN}/exported_model"

