from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import lightning as L
import torch
from lightning.pytorch.callbacks import LearningRateMonitor, ModelCheckpoint
from lightning.pytorch.loggers import TensorBoardLogger
from torch.utils.data import DataLoader

from mc_emerald_trainer.model.transformer_model import TransformerMinecraftStructureGenerator

from .hdf5_dataset import Hdf5Split, Hdf5StructuresDataset
from .lightning_module import TrainLightningModule, TrainOptions
from .progress_callback import JsonProgressCallback


def _resolve_device(device: str) -> str:
    d = (device or "auto").strip().lower()
    if d in {"auto", "default"}:
        return "cuda" if torch.cuda.is_available() else "cpu"
    if d == "cpu":
        return "cpu"
    if d in {"cuda", "gpu"}:
        if not torch.cuda.is_available():
            raise RuntimeError("未检测到 CUDA：torch.cuda.is_available()=False")
        return "cuda"
    raise ValueError(f"不支持的 device: {device}（可选: auto/cpu/cuda）")


def _resolve_precision(device: str, precision: str) -> str:
    p = (precision or "auto").strip().lower()
    if p in {"auto", "default"}:
        return "bf16-mixed" if device == "cuda" else "32-true"
    if p in {"bf16", "bf16-mixed"}:
        return "bf16-mixed"
    if p in {"16", "16-mixed", "fp16"}:
        return "16-mixed"
    if p in {"32", "32-true", "fp32"}:
        return "32-true"
    raise ValueError(f"不支持的 precision: {precision}（可选: auto/bf16/16-mixed/32）")


def run_train(
    *,
    base_model_dir: Path,
    dataset_hdf5: Path,
    dataset_name: str,
    output_dir: Path,
    options: TrainOptions,
    max_epochs: int,
    batch_size: int,
    num_workers: int,
    grad_accum: int,
    device: str,
    precision: str,
    log_every_n_steps: int = 10,
    gradient_clip_val: float | None = None,
    extra_callbacks: list[L.Callback] | None = None,
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)

    resolved_device = _resolve_device(device)
    resolved_precision = _resolve_precision(resolved_device, precision)

    model = TransformerMinecraftStructureGenerator.from_pretrained(base_model_dir, map_location="cpu")
    # from_pretrained() 默认返回 eval 模式；训练时显式切回 train，避免 Lightning 报警并确保 Dropout 等行为正确。
    model.train()
    module = TrainLightningModule(model, options=options)

    train_ds = Hdf5StructuresDataset(Hdf5Split(file_path=dataset_hdf5, split="train", dataset_name=dataset_name))
    val_ds = Hdf5StructuresDataset(
        Hdf5Split(file_path=dataset_hdf5, split="validation", dataset_name=dataset_name)
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        persistent_workers=bool(num_workers),
        pin_memory=(resolved_device == "cuda"),
    )
    val_loader = None
    if len(val_ds) > 0:
        val_loader = DataLoader(
            val_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            persistent_workers=bool(num_workers),
            pin_memory=(resolved_device == "cuda"),
        )

    logger = TensorBoardLogger(save_dir=str(output_dir / "tb"), name="train")
    ckpt = ModelCheckpoint(dirpath=str(output_dir / "checkpoints"), save_last=True, save_top_k=1, monitor="train_loss")
    lr_mon = LearningRateMonitor(logging_interval="step")

    prog = JsonProgressCallback(
        output_dir / "progress.json",
        static_info={
            "requested_device": str(device),
            "resolved_device": resolved_device,
            "precision": str(resolved_precision),
            "torch_version": getattr(torch, "__version__", None),
            "torch_cuda": getattr(torch.version, "cuda", None),
            "cuda_device_name": torch.cuda.get_device_name(0) if resolved_device == "cuda" else None,
        },
    )

    callbacks: list[L.Callback] = [ckpt, lr_mon, prog]
    if extra_callbacks:
        callbacks.extend(extra_callbacks)

    trainer = L.Trainer(
        max_epochs=max_epochs,
        logger=logger,
        callbacks=callbacks,
        log_every_n_steps=max(int(log_every_n_steps), 1),
        accelerator="gpu" if resolved_device == "cuda" else "cpu",
        devices=1,
        precision=resolved_precision,
        accumulate_grad_batches=max(int(grad_accum), 1),
        gradient_clip_val=(None if gradient_clip_val is None or float(gradient_clip_val) <= 0 else float(gradient_clip_val)),
        enable_progress_bar=False,
        enable_model_summary=False,
    )
    trainer.fit(module, train_dataloaders=train_loader, val_dataloaders=val_loader)

    exported = output_dir / "exported_model"
    module.model.save_pretrained(exported)
    (output_dir / "train_options.json").write_text(
        json.dumps(dataclasses.asdict(options), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return exported
