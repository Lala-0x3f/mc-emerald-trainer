from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import lightning as L


@dataclass(frozen=True)
class ProgressSnapshot:
    stage: str
    epoch: int
    global_step: int
    estimated_total_steps: int | None


class JsonProgressCallback(L.Callback):
    def __init__(self, output_path: Path, static_info: dict[str, Any] | None = None):
        super().__init__()
        self._output_path = output_path
        self._output_path.parent.mkdir(parents=True, exist_ok=True)
        self._static_info = static_info or {}

    def _serialize_metrics(self, metrics: dict[str, Any]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k, v in (metrics or {}).items():
            try:
                if hasattr(v, "detach"):
                    v = v.detach()
                if hasattr(v, "cpu"):
                    v = v.cpu()
                if hasattr(v, "item"):
                    v = v.item()
            except Exception:
                pass
            if isinstance(v, (int, float, str, bool)) or v is None:
                out[str(k)] = v
        return out

    def _write(self, snapshot: ProgressSnapshot, extra: dict[str, Any] | None = None) -> None:
        payload: dict[str, Any] = {
            "stage": snapshot.stage,
            "epoch": snapshot.epoch,
            "global_step": snapshot.global_step,
            "estimated_total_steps": snapshot.estimated_total_steps,
        }
        if self._static_info:
            payload["static"] = self._static_info
        if extra:
            payload.update(extra)
        self._output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    def on_fit_start(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        root_device = None
        try:
            root_device = str(getattr(trainer.strategy, "root_device", None))
        except Exception:
            root_device = None
        self._write(
            ProgressSnapshot(
                stage="fit_start",
                epoch=int(trainer.current_epoch),
                global_step=int(trainer.global_step),
                estimated_total_steps=int(getattr(trainer, "estimated_stepping_batches", 0)) or None,
            ),
            extra={
                "accelerator": trainer.accelerator.__class__.__name__,
                "strategy": trainer.strategy.__class__.__name__,
                "root_device": root_device,
            },
        )

    def on_train_batch_end(self, trainer: L.Trainer, pl_module: L.LightningModule, outputs, batch, batch_idx: int) -> None:
        if trainer.global_step % max(int(trainer.log_every_n_steps), 1) != 0:
            return
        self._write(
            ProgressSnapshot(
                stage="train",
                epoch=int(trainer.current_epoch),
                global_step=int(trainer.global_step),
                estimated_total_steps=int(getattr(trainer, "estimated_stepping_batches", 0)) or None,
            ),
            extra={"metrics": self._serialize_metrics(getattr(trainer, "callback_metrics", {}) or {})},
        )

    def on_fit_end(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        self._write(
            ProgressSnapshot(
                stage="fit_end",
                epoch=int(trainer.current_epoch),
                global_step=int(trainer.global_step),
                estimated_total_steps=int(getattr(trainer, "estimated_stepping_batches", 0)) or None,
            ),
            extra={"metrics": self._serialize_metrics(getattr(trainer, "callback_metrics", {}) or {})},
        )
