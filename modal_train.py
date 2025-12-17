from __future__ import annotations

"""
在 Modal 上训练 mc-emerald-trainer 的脚本（支持从本地 `./building-dataset/` 读数据）。

使用方式（在仓库根目录执行）：

1) 安装并登录 Modal：
   - pip install modal
   - modal setup

2) 把你的数据放到：`./building-dataset/`
   - 支持：`*.h5`（直接训练）或 `*.schem/*.bp`（远端构建 HDF5 后再训练）

3) 运行（示例：A10G）：
   - MC_EMERALD_MODAL_GPU=A10G modal run mc-emerald-trainer/modal_train.py --run-name run1
   - （可选）例如使用 A100-80GB：MC_EMERALD_MODAL_GPU=A100-80GB modal run mc-emerald-trainer/modal_train.py --run-name run1

输出与缓存：
 - 模型/缓存写入 Modal Volume：`mc-emerald-models`
 - 训练输出写入 Modal Volume：`mc-emerald-runs`
"""

import os
from pathlib import Path

import modal

REPO_ROOT = Path(__file__).resolve().parents[1]
LOCAL_DATASET_DIR = REPO_ROOT / "building-dataset"
LOCAL_SRC_DIR = REPO_ROOT / "mc-emerald-trainer" / "src"

# ItemSwapper palettes（可选）：存在则挂载，供 palette loss 使用
LOCAL_ITEMSWAPPER_V2_DIR = (
    REPO_ROOT
    / "ItemSwapper"
    / "src"
    / "main"
    / "resources"
    / "resourcepacks"
    / "default"
    / "assets"
    / "itemswapper"
    / "itemgroups"
    / "v2"
)

MODELS_VOL_NAME = "mc-emerald-models"
RUNS_VOL_NAME = "mc-emerald-runs"

# 注意：本文件会先在本机（Windows）被 modal CLI import。
# 因此容器内路径必须用 POSIX 字符串，而不是 `Path("/x")`（Windows 下会变成 `\\x`，导致 Modal 报错）。
MODELS_MOUNT = "/models"
RUNS_MOUNT = "/runs"
DATA_MOUNT = "/data"
SRC_MOUNT = "/root/src"
ITEMSWAPPER_V2_MOUNT = "/itemswapper_v2"

GPU_TYPE = os.environ.get("MC_EMERALD_MODAL_GPU", "A10G")


def _build_image() -> modal.Image:
    """
    说明：
    - 使用 CUDA runtime base image + cu124 torch wheel，确保 GPU 可用
    - 将源码与本地数据目录挂载到容器（默认 runtime mount，不 copy 入镜像层）
    """

    if not LOCAL_SRC_DIR.exists():
        raise RuntimeError(f"本地缺少源码目录: {LOCAL_SRC_DIR}")
    if not LOCAL_DATASET_DIR.exists():
        # 目录不存在时自动创建，避免用户首次运行卡在挂载阶段
        LOCAL_DATASET_DIR.mkdir(parents=True, exist_ok=True)

    image = modal.Image.from_registry(
        "nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04",
        add_python="3.10",
    ).run_commands(
        # 系统依赖（尽量最小化）
        "apt-get update && apt-get install -y --no-install-recommends git clang build-essential zlib1g-dev && rm -rf /var/lib/apt/lists/*",
        "python -m pip install -U pip",
        # GPU 版 PyTorch（cu124）
        "python -m pip install --index-url https://download.pytorch.org/whl/cu124 torch==2.5.1",
        # 训练/数据依赖（与 mc-emerald-trainer 的 optional deps 对齐）
        "python -m pip install 'numpy<2' h5py schempy amulet-core amulet-nbt PyMCTranslate lightning tensorboard",
        "python -m pip install pydantic safetensors huggingface-hub tqdm",
    ).env(
        {
            "PYTHONPATH": SRC_MOUNT,
            # 把 HF cache 放进 models volume，避免每次冷启动重复下载
            "HF_HUB_CACHE": f"{MODELS_MOUNT}/hf_cache",
        }
    ).add_local_dir(
        str(LOCAL_SRC_DIR),
        remote_path=SRC_MOUNT,
    ).add_local_dir(
        str(LOCAL_DATASET_DIR),
        remote_path=DATA_MOUNT,
    )

    if LOCAL_ITEMSWAPPER_V2_DIR.exists():
        image = image.add_local_dir(str(LOCAL_ITEMSWAPPER_V2_DIR), remote_path=ITEMSWAPPER_V2_MOUNT)
    return image


app = modal.App("mc-emerald-trainer-train")

models_vol = modal.Volume.from_name(MODELS_VOL_NAME, create_if_missing=True)
runs_vol = modal.Volume.from_name(RUNS_VOL_NAME, create_if_missing=True)


@app.function(
    image=_build_image(),
    gpu=GPU_TYPE,
    timeout=60 * 60 * 24,
    volumes={
        MODELS_MOUNT: models_vol,
        RUNS_MOUNT: runs_vol,
    },
)
def train_remote(
    *,
    run_name: str,
    gpu: str,
    diamond_model_id: str,
    diamond_revision: str | None,
    init_strategy: str,
    dataset_name: str,
    default_data_version: int,
    sample_size: int,
    samples_per_file: int,
    min_non_air: int,
    augment_rotations: bool,
    epochs: int,
    batch_size: int,
    grad_accum: int,
    lr: float,
    weight_decay: float,
    precision: str,
    seed: int,
    palette_loss_weight: float,
    palette_pairs_per_step: int,
) -> str:
    """
    远端入口：自动准备模型目录 → 准备 HDF5（若没有现成 .h5 则由 schem/bp 构建）→ 训练 → 导出模型。
    """

    # 延迟导入（减小 modal 本地解析负担）
    from mc_emerald_trainer.dataset.builder import BuildOptions, build_hdf5_dataset
    from mc_emerald_trainer.expand_emerald import expand_diamond_to_emerald_s
    from mc_emerald_trainer.hf_download import download_hf_model_snapshot
    from mc_emerald_trainer.train.lightning_module import TrainOptions
    from mc_emerald_trainer.train.masker import MaskOptions
    from mc_emerald_trainer.train.run import run_train

    MODELS_DIR = Path(MODELS_MOUNT)
    RUNS_DIR = Path(RUNS_MOUNT)
    DATA_DIR = Path(DATA_MOUNT)
    ITEMSWAPPER_V2_DIR = Path(ITEMSWAPPER_V2_MOUNT)

    # 1) 准备 diamond 模型（缓存到 models volume）
    diamond_dir = MODELS_DIR / diamond_model_id.replace("/", "__")
    if not diamond_dir.exists():
        print(f"[models] 下载 diamond: {diamond_model_id} -> {diamond_dir}")
        download_hf_model_snapshot(
            model_id=diamond_model_id,
            revision=diamond_revision,
            dest_dir=diamond_dir,
            on_progress=lambda p: print(f"[{p.downloaded_files}/{p.total_files}] {p.model_id} {p.current_file or ''}"),
        )
        models_vol.commit()

    # 2) expand → emerald_s_base（缓存到 models volume）
    emerald_dir = MODELS_DIR / "emerald_s_base"
    if not emerald_dir.exists():
        print(f"[models] expand emerald_s_base: {diamond_dir} -> {emerald_dir}")
        expand_diamond_to_emerald_s(
            diamond_model_dir=diamond_dir,
            output_dir=emerald_dir,
            init_strategy=init_strategy,
        )
        models_vol.commit()

    # 3) 准备训练数据：优先使用 /data 下的 *.h5，否则用 schem/bp 构建到 runs volume
    h5_files = sorted(DATA_DIR.rglob("*.h5"))
    if h5_files:
        dataset_h5 = h5_files[0]
        print(f"[data] 使用现有 HDF5: {dataset_h5}")
    else:
        inputs = [p for p in DATA_DIR.rglob("*") if p.suffix.lower() in {".schem", ".bp"}]
        inputs = sorted(inputs)
        if not inputs:
            raise RuntimeError(f"未在 {DATA_DIR} 中找到 *.h5 或 *.schem/*.bp")
        dataset_h5 = RUNS_DIR / run_name / "dataset.h5"
        dataset_h5.parent.mkdir(parents=True, exist_ok=True)
        print(f"[data] 构建 HDF5: inputs={len(inputs)} -> {dataset_h5}")
        build_hdf5_dataset(
            input_paths=inputs,
            output_hdf5=dataset_h5,
            model_dir=emerald_dir,
            dataset_name=dataset_name,
            default_data_version=int(default_data_version),
            options=BuildOptions(
                sample_size=int(sample_size),
                samples_per_file=int(samples_per_file),
                min_non_air_blocks=int(min_non_air),
                augment_rotations=bool(augment_rotations),
                seed=int(seed),
            ),
            on_progress=lambda p: print(f"[data] [{p.processed_files}/{p.total_files}] {p.current_file or ''}"),
        )
        runs_vol.commit()

    # 4) 训练（输出到 runs volume）
    out_dir = RUNS_DIR / run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    itemswapper_dir = None
    if float(palette_loss_weight) > 0:
        if ITEMSWAPPER_V2_DIR.exists():
            itemswapper_dir = str(ITEMSWAPPER_V2_DIR)
        else:
            raise RuntimeError("palette_loss_weight>0 但未挂载 ItemSwapper v2 palettes 目录")

    print(f"[train] run_name={run_name} gpu={gpu} out_dir={out_dir}")
    exported = run_train(
        base_model_dir=emerald_dir,
        dataset_hdf5=dataset_h5,
        dataset_name=dataset_name,
        output_dir=out_dir,
        options=TrainOptions(
            learning_rate=float(lr),
            weight_decay=float(weight_decay),
            seed=int(seed),
            itemswapper_palettes_dir=itemswapper_dir,
            palette_loss_weight=float(palette_loss_weight),
            palette_pairs_per_step=int(palette_pairs_per_step),
            mask=MaskOptions(
                # 默认打开三类新 mask；可在本地通过 CLI 配置后再迁移到这里
                enable_layer_masks=True,
                enable_major_mask=True,
                enable_roof_mask=True,
            ),
        ),
        max_epochs=int(epochs),
        batch_size=int(batch_size),
        num_workers=4,
        grad_accum=int(grad_accum),
        device="cuda",
        precision=str(precision),
    )
    runs_vol.commit()
    return str(exported)


@app.local_entrypoint()
def main(
    run_name: str = "modal_run1",
    diamond_model_id: str = "mmmfrieddough/minecraft-schematic-generator-diamond",
    diamond_revision: str | None = None,
    init_strategy: str = "copy_last",
    dataset_name: str = "custom",
    default_data_version: int = 3700,
    sample_size: int = 15,
    samples_per_file: int = 32,
    min_non_air: int = 30,
    augment_rotations: bool = True,
    epochs: int = 1,
    batch_size: int = 16,
    grad_accum: int = 1,
    lr: float = 1e-5,
    weight_decay: float = 0.01,
    precision: str = "bf16",
    seed: int = 0,
    palette_loss_weight: float = 0.0,
    palette_pairs_per_step: int = 128,
):
    exported = train_remote.remote(
        run_name=run_name,
        gpu=GPU_TYPE,
        diamond_model_id=diamond_model_id,
        diamond_revision=diamond_revision,
        init_strategy=init_strategy,
        dataset_name=dataset_name,
        default_data_version=default_data_version,
        sample_size=sample_size,
        samples_per_file=samples_per_file,
        min_non_air=min_non_air,
        augment_rotations=augment_rotations,
        epochs=epochs,
        batch_size=batch_size,
        grad_accum=grad_accum,
        lr=lr,
        weight_decay=weight_decay,
        precision=precision,
        seed=seed,
        palette_loss_weight=palette_loss_weight,
        palette_pairs_per_step=palette_pairs_per_step,
    )
    print("导出完成：", exported)
