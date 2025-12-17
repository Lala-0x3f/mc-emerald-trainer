#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."
REPO_ROOT="$(pwd)"

echo "== MC Emerald Trainer: Modal smoke test (Linux) =="

if ! command -v modal >/dev/null 2>&1; then
  echo "Missing modal CLI. Run: pip install modal && modal setup"
  exit 2
fi

export MC_EMERALD_MODAL_GPU="${MC_EMERALD_MODAL_GPU:-any}"
RUN_NAME="${RUN_NAME:-modal_smoke_street}"

echo "GPU: $MC_EMERALD_MODAL_GPU"
echo "RUN_NAME: $RUN_NAME"
echo "TEST_DIR: $REPO_ROOT/test"

modal run "$REPO_ROOT/mc-emerald-trainer/modal_smoke_test.py" --run-name "$RUN_NAME"

