#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."
REPO_ROOT="$(pwd)"

echo "== MC Emerald Trainer: Modal 训练启动（Linux）=="

if ! command -v modal >/dev/null 2>&1; then
  echo "未检测到 modal CLI：请先执行 pip install modal 并完成 modal setup"
  exit 2
fi

export MC_EMERALD_MODAL_GPU="${MC_EMERALD_MODAL_GPU:-A10G}"
RUN_NAME="${RUN_NAME:-modal_run1}"

if [[ ! -d "$REPO_ROOT/building-dataset" ]]; then
  mkdir -p "$REPO_ROOT/building-dataset"
fi

echo "GPU: $MC_EMERALD_MODAL_GPU"
echo "RUN_NAME: $RUN_NAME"
echo "DATA: $REPO_ROOT/building-dataset"

modal run "$REPO_ROOT/mc-emerald-trainer/modal_train.py" --run-name "$RUN_NAME"

