from __future__ import annotations

"""
Modal 测试2：快速过拟合（验证训练逻辑正确性）。

目标：
- 使用 `./test/*.schem` 中最大文件（通常是 普通街道.schem）构建 1 个训练样本；
- 采用极端“容易拟合”的训练设置（只 mask 1 个非空气方块），尽快把 train_loss 压到很低；
- 若在足够步数下仍无法明显下降，则说明训练/数据/目标可能存在逻辑问题，需要继续排查。

运行（仓库根目录）：
  PYTHONUTF8=1 PYTHONIOENCODING=utf-8 MC_EMERALD_MODAL_GPU=any ^
    modal run mc-emerald-trainer/modal_overfit_test.py --run-name modal_overfit_street
"""

import json
import os
import time
from pathlib import Path

import modal

REPO_ROOT = Path(__file__).resolve().parents[1]
LOCAL_SRC_DIR = REPO_ROOT / "mc-emerald-trainer" / "src"
LOCAL_TEST_DIR = REPO_ROOT / "test"

MODELS_VOL_NAME = "mc-emerald-models"
RUNS_VOL_NAME = "mc-emerald-runs"

MODELS_MOUNT = "/models"
RUNS_MOUNT = "/runs"
SRC_MOUNT = "/root/src"
TEST_MOUNT = "/test"


def _gpu_spec():
    raw = (os.environ.get("MC_EMERALD_MODAL_GPU") or "any").strip()
    if "," in raw:
        parts = [p.strip() for p in raw.split(",") if p.strip()]
        return parts or "any"
    return raw


def _build_image() -> modal.Image:
    if modal.is_local():
        if not LOCAL_SRC_DIR.exists():
            raise RuntimeError(f"Missing local source dir: {LOCAL_SRC_DIR}")
        if not LOCAL_TEST_DIR.exists():
            raise RuntimeError(f"Missing local test dir: {LOCAL_TEST_DIR}")

    return (
        modal.Image.from_registry(
            "nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04",
            add_python="3.10",
        )
        .run_commands(
            "apt-get update && apt-get install -y --no-install-recommends git clang build-essential zlib1g-dev && rm -rf /var/lib/apt/lists/*",
            "python -m pip install -U pip",
            "python -m pip install --index-url https://download.pytorch.org/whl/cu124 torch==2.5.1",
            "python -m pip install 'numpy<2' h5py schempy amulet-core amulet-nbt PyMCTranslate lightning tensorboard",
            "python -m pip install pydantic safetensors huggingface-hub tqdm",
        )
        .env(
            {
                "PYTHONPATH": SRC_MOUNT,
                "HF_HUB_CACHE": f"{MODELS_MOUNT}/hf_cache",
            }
        )
        .add_local_dir(str(LOCAL_SRC_DIR), remote_path=SRC_MOUNT)
        .add_local_dir(str(LOCAL_TEST_DIR), remote_path=TEST_MOUNT)
    )


app = modal.App("mc-emerald-trainer-overfit")
models_vol = modal.Volume.from_name(MODELS_VOL_NAME, create_if_missing=True)
runs_vol = modal.Volume.from_name(RUNS_VOL_NAME, create_if_missing=True)


@app.function(
    image=_build_image(),
    gpu=_gpu_spec(),
    timeout=60 * 60,
    volumes={
        MODELS_MOUNT: models_vol,
        RUNS_MOUNT: runs_vol,
    },
)
def overfit_remote(
    *,
    run_name: str,
    max_epochs: int = 2000,
    target_loss: float = 0.05,
    learning_rate: float = 5e-3,
    sample_size: int = 9,
) -> str:
    import lightning as L
    import torch

    from mc_emerald_trainer.dataset.builder import BuildOptions, build_hdf5_dataset
    from mc_emerald_trainer.model.transformer_model import TransformerMinecraftStructureGenerator
    from mc_emerald_trainer.system_info import get_system_info
    from mc_emerald_trainer.train.lightning_module import TrainOptions
    from mc_emerald_trainer.train.masker import MaskOptions
    from mc_emerald_trainer.train.run import run_train

    class LossHistoryCallback(L.Callback):
        def __init__(self, out_path: Path, monitor: str, threshold: float):
            super().__init__()
            self._out_path = out_path
            self._monitor = monitor
            self._threshold = float(threshold)
            self.best: float | None = None

        def on_train_batch_end(self, trainer: L.Trainer, pl_module: L.LightningModule, outputs, batch, batch_idx: int) -> None:  # noqa: ANN001
            v = trainer.callback_metrics.get(self._monitor)
            if v is None:
                return
            try:
                if hasattr(v, "detach"):
                    v = v.detach()
                if hasattr(v, "item"):
                    v = float(v.item())
            except Exception:
                return
            self.best = v if self.best is None else min(self.best, v)
            payload = {"global_step": int(trainer.global_step), "epoch": int(trainer.current_epoch), self._monitor: v}
            with self._out_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(payload, ensure_ascii=False) + "\n")
            if int(trainer.global_step) >= 10 and v <= self._threshold:
                trainer.should_stop = True

    MODELS_DIR = Path(MODELS_MOUNT)
    RUNS_DIR = Path(RUNS_MOUNT)
    TEST_DIR = Path(TEST_MOUNT)

    t0 = time.perf_counter()
    run_dir = RUNS_DIR / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    report: dict = {
        "run_name": run_name,
        "timing_sec": {},
        "system": get_system_info(),
        "config": {},
        "artifacts": {},
        "result": {},
        "notes": [],
    }

    schems = sorted(TEST_DIR.rglob("*.schem"), key=lambda p: p.stat().st_size, reverse=True)
    if not schems:
        raise RuntimeError(f"No *.schem found under: {TEST_DIR}")
    schem_path = schems[0]

    # 1) 模型：dropout=0，容量略增（但保持足够快）
    model_dir = run_dir / "overfit_model"
    model_dir.mkdir(parents=True, exist_ok=True)
    mapping = {
        "universal_minecraft:__reserved_mask__": 0,
        "universal_minecraft:air": 1,
        "universal_minecraft:stone": 2,
        "universal_minecraft:oak_planks": 3,
        "universal_minecraft:oak_log": 4,
        "universal_minecraft:cobblestone": 5,
    }
    model = TransformerMinecraftStructureGenerator(
        num_classes=128,
        block_str_mapping=mapping,
        max_structure_size=int(sample_size),
        embedding_dropout=0.0,
        model_dim=128,
        num_heads=8,
        num_layers=4,
        decoder_dropout=0.0,
        embedding_dim=128,
    )
    model.save_pretrained(model_dir)
    report["artifacts"]["model_dir"] = str(model_dir)

    t_model = time.perf_counter()
    report["timing_sec"]["prepare_model"] = round(t_model - t0, 3)

    # 2) 数据集：只取 1 个 cube，确保“可过拟合”的极端验证
    dataset_h5 = run_dir / "dataset.h5"
    dataset_name = "overfit"
    report["config"].update(
        {
            "input_schem": str(schem_path),
            "dataset_h5": str(dataset_h5),
            "dataset_name": dataset_name,
            "sample_size": int(sample_size),
            "samples_per_file": 1,
            "min_non_air": 10,
            "augment_rotations": False,
            "split_ratios": [1.0, 0.0, 0.0],
            "max_attempts_per_sample": 200,
        }
    )

    build_hdf5_dataset(
        input_paths=[schem_path],
        output_hdf5=dataset_h5,
        model_dir=model_dir,
        dataset_name=dataset_name,
        default_data_version=3700,
        options=BuildOptions(
            sample_size=int(sample_size),
            samples_per_file=1,
            min_non_air_blocks=10,
            max_attempts_per_sample=200,
            split_ratios=(1.0, 0.0, 0.0),
            seed=0,
            augment_rotations=False,
            rotation_oov_policy="unused_or_air",
        ),
        on_progress=lambda p: print(f"[build-dataset] {p.processed_files}/{p.total_files} {p.current_file or ''}"),
    )
    runs_vol.commit()

    t_ds = time.perf_counter()
    report["timing_sec"]["build_dataset"] = round(t_ds - t_model, 3)

    # 3) 训练：只 mask 1 个非空气方块，loss 应快速下降
    loss_hist_path = run_dir / "loss_history.jsonl"
    cb = LossHistoryCallback(out_path=loss_hist_path, monitor="train_loss", threshold=float(target_loss))

    exported = run_train(
        base_model_dir=model_dir,
        dataset_hdf5=dataset_h5,
        dataset_name=dataset_name,
        output_dir=run_dir,
        options=TrainOptions(
            learning_rate=float(learning_rate),
            weight_decay=0.0,
            warmup_steps=0,
            seed=0,
            itemswapper_palettes_dir=None,
            palette_loss_weight=0.0,
            palette_pairs_per_step=0,
            mask=MaskOptions(
                enable_layer_masks=False,
                enable_major_mask=False,
                enable_roof_mask=False,
                legacy_min_masked_blocks=1,
                legacy_max_masked_blocks=1,
                legacy_mask_only_non_air=True,
            ),
        ),
        max_epochs=int(max_epochs),
        batch_size=1,
        num_workers=0,
        grad_accum=1,
        device="cuda" if report["system"].get("torch", {}).get("cuda_available") else "cpu",
        precision="32" if report["system"].get("torch", {}).get("cuda_available") else "32",
        log_every_n_steps=1,
        gradient_clip_val=None,
        extra_callbacks=[cb],
    )
    runs_vol.commit()

    t_train = time.perf_counter()
    report["timing_sec"]["train_and_export"] = round(t_train - t_ds, 3)
    report["timing_sec"]["total"] = round(t_train - t0, 3)

    report["artifacts"]["exported_model_dir"] = str(exported)
    report["artifacts"]["progress_json"] = str(run_dir / "progress.json")
    report["artifacts"]["train_options_json"] = str(run_dir / "train_options.json")
    report["artifacts"]["loss_history_jsonl"] = str(loss_hist_path)

    # 4) 汇总：读取 progress.json 最终 metrics
    try:
        progress = json.loads((run_dir / "progress.json").read_text(encoding="utf-8"))
        report["result"]["progress"] = progress
        report["result"]["final_train_loss"] = (progress.get("metrics") or {}).get("train_loss")
    except Exception as e:  # noqa: BLE001
        report["notes"].append(f"read_progress_failed: {e}")

    report["result"]["best_train_loss_seen"] = cb.best
    (run_dir / "overfit_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    runs_vol.commit()
    return str(exported)


@app.local_entrypoint()
def main(
    run_name: str = "modal_overfit_test",
    max_epochs: int = 2000,
    target_loss: float = 0.05,
    learning_rate: float = 5e-3,
    sample_size: int = 9,
) -> None:
    exported = overfit_remote.remote(
        run_name=run_name,
        max_epochs=max_epochs,
        target_loss=target_loss,
        learning_rate=learning_rate,
        sample_size=sample_size,
    )
    print("OK exported:", exported)
