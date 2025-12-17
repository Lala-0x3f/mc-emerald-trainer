#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../.."

echo "== MC Emerald Trainer: Modal overfit test (Linux) =="

if ! command -v modal >/dev/null 2>&1; then
  echo "Missing modal CLI. Run: pip install modal && modal setup" >&2
  exit 2
fi

export PYTHONUTF8="${PYTHONUTF8:-1}"
export PYTHONIOENCODING="${PYTHONIOENCODING:-utf-8}"
export MODAL_LOGLEVEL="${MODAL_LOGLEVEL:-INFO}"
export MC_EMERALD_MODAL_GPU="${MC_EMERALD_MODAL_GPU:-any}"

RUN_NAME="${RUN_NAME:-modal_overfit_street}"
EPOCHS="${OVERFIT_EPOCHS:-2000}"
LR="${OVERFIT_LR:-0.005}"
TARGET_LOSS="${OVERFIT_TARGET_LOSS:-0.05}"
SAMPLE_SIZE="${OVERFIT_SAMPLE_SIZE:-9}"

echo "GPU: ${MC_EMERALD_MODAL_GPU}"
echo "RUN_NAME: ${RUN_NAME}"

modal run mc-emerald-trainer/modal_overfit_test.py \
  --run-name "${RUN_NAME}" \
  --max-epochs "${EPOCHS}" \
  --learning-rate "${LR}" \
  --target-loss "${TARGET_LOSS}" \
  --sample-size "${SAMPLE_SIZE}"

