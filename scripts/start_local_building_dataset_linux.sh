#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."

REPO_ROOT="$(pwd)"
PROJECT_DIR="$REPO_ROOT/mc-emerald-trainer"
DATASET_DIR="$REPO_ROOT/building-dataset"

echo "== MC Emerald Trainer: 本地训练启动（Linux / building-dataset）=="

if [[ ! -d "$DATASET_DIR" ]]; then
  mkdir -p "$DATASET_DIR"
fi

cd "$PROJECT_DIR"

if [[ ! -d ".venv" ]]; then
  python -m venv .venv
fi

source .venv/bin/activate
python -m pip install -U pip

echo "[1/5] 安装依赖（首次运行会比较慢）"
# 说明：这里按 README 约定安装；如你已自己装好，可注释掉下一行
python -m pip install ".[all]"

MODEL_ID="${MODEL_ID:-mmmfrieddough/minecraft-schematic-generator-diamond}"
MODEL_REVISION="${MODEL_REVISION:-}"
DEST_MODELS_DIR="${DEST_MODELS_DIR:-./models}"

echo "[2/5] 下载基础模型（diamond）"
if [[ -n "$MODEL_REVISION" ]]; then
  met download-model --model-id "$MODEL_ID" --revision "$MODEL_REVISION" --dest "$DEST_MODELS_DIR"
else
  met download-model --model-id "$MODEL_ID" --dest "$DEST_MODELS_DIR"
fi

MODEL_DIR="$DEST_MODELS_DIR/$(echo "$MODEL_ID" | tr '/' '__')"
OUT_BASE="${OUT_BASE:-./models/emerald_s_base}"

echo "[3/5] 扩容 diamond -> emerald_s_base"
met expand-emerald-s \
  --diamond-model-dir "$MODEL_DIR" \
  --output-dir "$OUT_BASE" \
  --init-strategy copy_last

DATASET_NAME="${DATASET_NAME:-custom}"
DEFAULT_DATA_VERSION="${DEFAULT_DATA_VERSION:-3700}"
SAMPLE_SIZE="${SAMPLE_SIZE:-15}"
SAMPLES_PER_FILE="${SAMPLES_PER_FILE:-32}"
MIN_NON_AIR="${MIN_NON_AIR:-30}"

mkdir -p ./data ./runs

H5_FROM_DIR="$(ls "$DATASET_DIR"/*.h5 2>/dev/null | head -n 1 || true)"
H5_OUT="${H5_OUT:-./data/dataset.h5}"

echo "[4/5] 准备训练数据"
if [[ -n "$H5_FROM_DIR" ]]; then
  echo "检测到 HDF5：$H5_FROM_DIR（直接用于训练）"
  H5="$H5_FROM_DIR"
else
  if [[ -z "$(find "$DATASET_DIR" -type f \( -name '*.schem' -o -name '*.bp' \) 2>/dev/null | head -n 1)" ]]; then
    echo "未检测到数据文件：请把 *.h5 或 *.schem/*.bp 放到 $DATASET_DIR（支持子目录）"
    exit 2
  fi

  rm -f "$H5_OUT"
  met build-dataset \
    --model-dir "$MODEL_DIR" \
    --input-dir "$DATASET_DIR" \
    --output "$H5_OUT" \
    --dataset-name "$DATASET_NAME" \
    --default-data-version "$DEFAULT_DATA_VERSION" \
    --sample-size "$SAMPLE_SIZE" \
    --samples-per-file "$SAMPLES_PER_FILE" \
    --min-non-air "$MIN_NON_AIR"
  H5="$H5_OUT"
fi

RUN_NAME="${RUN_NAME:-emerald_s_local_run1}"
OUT_RUN="${OUT_RUN:-./runs/$RUN_NAME}"

DEVICE="${DEVICE:-auto}"
PRECISION="${PRECISION:-auto}"
EPOCHS="${EPOCHS:-1}"
BATCH_SIZE="${BATCH_SIZE:-32}"
GRAD_ACCUM="${GRAD_ACCUM:-1}"
NUM_WORKERS="${NUM_WORKERS:-4}"
LR="${LR:-1e-5}"
WEIGHT_DECAY="${WEIGHT_DECAY:-0.01}"

# palette loss：只有在仓库存在 ItemSwapper palettes 时才默认开启，避免报错
PALETTE_LOSS_WEIGHT="${PALETTE_LOSS_WEIGHT:-0.0}"
PALETTE_PAIRS_PER_STEP="${PALETTE_PAIRS_PER_STEP:-128}"
ITEMSWAPPER_V2_DIR="$REPO_ROOT/ItemSwapper/src/main/resources/resourcepacks/default/assets/itemswapper/itemgroups/v2"
if [[ -d "$ITEMSWAPPER_V2_DIR" && "$PALETTE_LOSS_WEIGHT" == "0.0" ]]; then
  PALETTE_LOSS_WEIGHT="0.01"
fi

echo "[5/5] 开始训练"
met train \
  --base-model-dir "$OUT_BASE" \
  --dataset-hdf5 "$H5" \
  --dataset-name "$DATASET_NAME" \
  --output-dir "$OUT_RUN" \
  --device "$DEVICE" \
  --precision "$PRECISION" \
  --epochs "$EPOCHS" \
  --batch-size "$BATCH_SIZE" \
  --grad-accum "$GRAD_ACCUM" \
  --num-workers "$NUM_WORKERS" \
  --lr "$LR" \
  --weight-decay "$WEIGHT_DECAY" \
  --rare-protect-n 3 \
  --major-topk 3 \
  --palette-loss-weight "$PALETTE_LOSS_WEIGHT" \
  --palette-pairs-per-step "$PALETTE_PAIRS_PER_STEP"

echo "完成。导出模型目录：$OUT_RUN/exported_model"

