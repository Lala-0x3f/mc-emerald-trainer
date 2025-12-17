from __future__ import annotations

"""
Modal smoke test for mc-emerald-trainer.

Goal:
  - Use repo `./test/*.schem` (e.g. 普通街道.schem) to run the full pipeline on Modal:
    build-dataset -> train -> export
  - Fastest settings, not model quality.
  - Produce detailed artifacts under the runs volume for debugging.

Run (from repo root):
  - pip install modal
  - modal setup
  - MC_EMERALD_MODAL_GPU=any modal run mc-emerald-trainer/modal_smoke_test.py --run-name modal_smoke_street

Artifacts (Modal Volume `mc-emerald-runs`):
  - /runs/<run_name>/dataset.h5
  - /runs/<run_name>/exported_model/
  - /runs/<run_name>/progress.json
  - /runs/<run_name>/train_options.json
  - /runs/<run_name>/smoke_report.json / smoke_report.md
"""

import json
import os
import time
from pathlib import Path

import modal

REPO_ROOT = Path(__file__).resolve().parents[1]
LOCAL_SRC_DIR = REPO_ROOT / "mc-emerald-trainer" / "src"
LOCAL_TEST_DIR = REPO_ROOT / "test"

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
SRC_MOUNT = "/root/src"
TEST_MOUNT = "/test"
ITEMSWAPPER_V2_MOUNT = "/itemswapper_v2"


def _gpu_spec():
    """
    Modal supports gpu="A10G" or gpu=["h100","a100","any"].
    Here we default to "any" to minimize queue time for a smoke test.
    """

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

    image = (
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

    if LOCAL_ITEMSWAPPER_V2_DIR.exists():
        image = image.add_local_dir(str(LOCAL_ITEMSWAPPER_V2_DIR), remote_path=ITEMSWAPPER_V2_MOUNT)
    return image


app = modal.App("mc-emerald-trainer-smoke")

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
def smoke_remote(*, run_name: str) -> str:
    from mc_emerald_trainer.dataset.builder import BuildOptions, build_hdf5_dataset
    from mc_emerald_trainer.model.transformer_model import TransformerMinecraftStructureGenerator
    from mc_emerald_trainer.system_info import get_system_info
    from mc_emerald_trainer.train.lightning_module import TrainOptions
    from mc_emerald_trainer.train.masker import MaskOptions
    from mc_emerald_trainer.train.run import run_train

    MODELS_DIR = Path(MODELS_MOUNT)
    RUNS_DIR = Path(RUNS_MOUNT)
    TEST_DIR = Path(TEST_MOUNT)
    ITEMSWAPPER_V2_DIR = Path(ITEMSWAPPER_V2_MOUNT)

    t0 = time.perf_counter()
    run_dir = RUNS_DIR / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    report: dict = {
        "run_name": run_name,
        "gpu_env": os.environ.get("MC_EMERALD_MODAL_GPU"),
        "paths": {
            "run_dir": str(run_dir),
            "test_dir": str(TEST_DIR),
            "itemswapper_v2_dir": str(ITEMSWAPPER_V2_DIR),
        },
        "timing_sec": {},
        "system": get_system_info(),
        "config": {},
        "artifacts": {},
        "notes": [],
    }

    # 1) Pick the largest .schem under /test (avoid hardcoding a unicode filename)
    schems = sorted(TEST_DIR.rglob("*.schem"), key=lambda p: p.stat().st_size, reverse=True)
    if not schems:
        raise RuntimeError(f"No *.schem found under: {TEST_DIR}")
    schem_path = schems[0]
    report["config"]["input_schem"] = str(schem_path)

    # 2) Create a tiny model (avoid HF download + expand)
    tiny_model_dir = run_dir / "tiny_model"
    tiny_model_dir.mkdir(parents=True, exist_ok=True)
    mapping = {
        "universal_minecraft:__reserved_mask__": 0,
        "universal_minecraft:air": 1,
        "universal_minecraft:oak_log": 2,
        "universal_minecraft:oak_planks": 3,
        "universal_minecraft:oak_stairs": 4,
        "universal_minecraft:oak_slab": 5,
        "universal_minecraft:cobblestone": 6,
    }
    model = TransformerMinecraftStructureGenerator(
        num_classes=128,
        block_str_mapping=mapping,
        max_structure_size=7,
        embedding_dropout=0.1,
        model_dim=64,
        num_heads=4,
        num_layers=2,
        decoder_dropout=0.1,
        embedding_dim=64,
    )
    model.save_pretrained(tiny_model_dir)
    report["artifacts"]["tiny_model_dir"] = str(tiny_model_dir)

    t_model = time.perf_counter()
    report["timing_sec"]["prepare_tiny_model"] = round(t_model - t0, 3)

    # 3) Build the smallest possible dataset
    dataset_h5 = run_dir / "dataset.h5"
    dataset_name = "smoke"
    report["config"].update(
        {
            "dataset_h5": str(dataset_h5),
            "dataset_name": dataset_name,
            "sample_size": 7,
            "samples_per_file": 1,
            "min_non_air": 10,
            "augment_rotations": False,
            "split_ratios": [1.0, 0.0, 0.0],
            "max_attempts_per_sample": 50,
            "default_data_version": 3700,
        }
    )

    build_hdf5_dataset(
        input_paths=[schem_path],
        output_hdf5=dataset_h5,
        model_dir=tiny_model_dir,
        dataset_name=dataset_name,
        default_data_version=3700,
        options=BuildOptions(
            sample_size=7,
            samples_per_file=1,
            min_non_air_blocks=10,
            max_attempts_per_sample=50,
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

    # Dataset stats (optional)
    try:
        import h5py

        with h5py.File(dataset_h5, "r") as h5:
            n_train = int(h5["train"][dataset_name]["structures"].shape[0])
            n_val = int(h5["validation"][dataset_name]["structures"].shape[0])
            n_test = int(h5["test"][dataset_name]["structures"].shape[0])
        report["config"]["dataset_counts"] = {"train": n_train, "validation": n_val, "test": n_test}
    except Exception as e:  # noqa: BLE001
        report["notes"].append(f"h5_stats_failed: {e}")

    # 4) Train with fastest params
    itemswapper_dir = None
    if ITEMSWAPPER_V2_DIR.exists():
        itemswapper_dir = str(ITEMSWAPPER_V2_DIR)

    exported = run_train(
        base_model_dir=tiny_model_dir,
        dataset_hdf5=dataset_h5,
        dataset_name=dataset_name,
        output_dir=run_dir,
        options=TrainOptions(
            learning_rate=1e-4,
            weight_decay=0.0,
            seed=0,
            itemswapper_palettes_dir=itemswapper_dir,
            palette_loss_weight=0.01 if itemswapper_dir else 0.0,
            palette_pairs_per_step=32,
            mask=MaskOptions(
                enable_layer_masks=True,
                enable_major_mask=True,
                enable_roof_mask=True,
                rare_protect_min_count=3,
                major_topk=3,
                major_min_masked_blocks=10,
                major_max_masked_blocks=50,
                roof_min_masked_blocks=10,
                roof_max_masked_blocks=50,
            ),
        ),
        max_epochs=1,
        batch_size=1,
        num_workers=0,
        grad_accum=1,
        device="cuda" if report["system"].get("torch", {}).get("cuda_available") else "cpu",
        precision="16-mixed" if report["system"].get("torch", {}).get("cuda_available") else "32-true",
    )
    runs_vol.commit()

    t_train = time.perf_counter()
    report["timing_sec"]["train_and_export"] = round(t_train - t_ds, 3)
    report["timing_sec"]["total"] = round(t_train - t0, 3)
    report["artifacts"]["exported_model_dir"] = str(exported)
    report["artifacts"]["progress_json"] = str(run_dir / "progress.json")
    report["artifacts"]["train_options_json"] = str(run_dir / "train_options.json")

    # 5) Write report files to the volume
    (run_dir / "smoke_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    md = [
        "# Modal Smoke Report",
        "",
        f"- run_name: `{run_name}`",
        f"- input_schem: `{schem_path}`",
        f"- run_dir: `{run_dir}`",
        "",
        "## Timing (sec)",
        "```json",
        json.dumps(report["timing_sec"], ensure_ascii=False, indent=2),
        "```",
        "",
        "## System",
        "```json",
        json.dumps(report["system"], ensure_ascii=False, indent=2),
        "```",
        "",
        "## Config",
        "```json",
        json.dumps(report["config"], ensure_ascii=False, indent=2),
        "```",
        "",
        "## Artifacts",
        "```json",
        json.dumps(report["artifacts"], ensure_ascii=False, indent=2),
        "```",
        "",
        "## How to fetch artifacts",
        f"- List: `modal volume ls {RUNS_VOL_NAME} /{run_name}`",
        f"- Download: `modal volume get {RUNS_VOL_NAME} /{run_name}/smoke_report.json -`",
    ]
    (run_dir / "smoke_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    runs_vol.commit()
    return str(exported)


@app.local_entrypoint()
def main(run_name: str = "modal_smoke_test") -> None:
    exported = smoke_remote.remote(run_name=run_name)
    print("OK exported:", exported)
