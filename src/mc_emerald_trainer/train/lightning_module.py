from __future__ import annotations

import dataclasses
import random

import lightning as L
import torch
from torch.nn import functional as F

from mc_emerald_trainer.model.transformer_model import MASK_BLOCK_ID, TransformerMinecraftStructureGenerator

from mc_emerald_trainer.palette.itemswapper import load_itemswapper_token_palettes, palette_embedding_pull_loss

from .masker import MaskOptions, generate_training_masks


@dataclasses.dataclass(frozen=True)
class TrainOptions:
    learning_rate: float = 1e-5
    weight_decay: float = 0.01
    warmup_steps: int = 0
    mask: MaskOptions = MaskOptions()
    seed: int = 0
    itemswapper_palettes_dir: str | None = None
    palette_loss_weight: float = 0.0
    palette_pairs_per_step: int = 128


class TrainLightningModule(L.LightningModule):
    def __init__(self, model: TransformerMinecraftStructureGenerator, *, options: TrainOptions):
        super().__init__()
        self.model = model
        self.options = options
        self._rng = random.Random(options.seed)
        self._itemswapper_palettes: list[list[int]] = []
        if float(options.palette_loss_weight) > 0:
            if not options.itemswapper_palettes_dir:
                raise ValueError("palette_loss_weight>0 时必须提供 itemswapper_palettes_dir")
            self._itemswapper_palettes = load_itemswapper_token_palettes(
                itemswapper_v2_dir=options.itemswapper_palettes_dir,
                block_str_mapping=model.block_str_mapping,
            )
        self.save_hyperparameters(
            {
                "learning_rate": options.learning_rate,
                "weight_decay": options.weight_decay,
                "mask": dataclasses.asdict(options.mask),
                "seed": options.seed,
                "itemswapper_palettes_dir": options.itemswapper_palettes_dir,
                "palette_loss_weight": float(options.palette_loss_weight),
                "palette_pairs_per_step": int(options.palette_pairs_per_step),
            }
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)

    def _step(self, batch: torch.Tensor, stage: str) -> torch.Tensor:
        full = batch.long()

        kind_to_masked: dict[str, list[torch.Tensor]] = {}
        kind_to_mask: dict[str, list[torch.Tensor]] = {}
        kind_to_target: dict[str, list[torch.Tensor]] = {}

        step = int(getattr(self, "global_step", 0))
        for i in range(full.size(0)):
            # mask 生成放在 CPU 上，避免占用显存；forward 再搬到 GPU
            results = generate_training_masks(
                full[i].cpu(),
                rng=self._rng,
                options=self.options.mask,
                step=step,
                sample_index=i,
            )
            for r in results:
                kind_to_masked.setdefault(r.kind, []).append(r.masked)
                kind_to_mask.setdefault(r.kind, []).append(r.mask)
                kind_to_target.setdefault(r.kind, []).append(r.target)

        kind_losses: list[torch.Tensor] = []
        for kind in sorted(kind_to_masked.keys()):
            masked = torch.stack(kind_to_masked[kind], dim=0).to(self.device)
            mask = torch.stack(kind_to_mask[kind], dim=0).to(self.device)
            targets = torch.stack(kind_to_target[kind], dim=0).to(self.device).clone()
            targets[mask == 0] = MASK_BLOCK_ID

            logits = self(masked)
            loss_k = F.cross_entropy(logits, targets, ignore_index=MASK_BLOCK_ID)
            kind_losses.append(loss_k)
            self.log(f"{stage}_loss_{kind}", loss_k, prog_bar=False)

        if not kind_losses:
            # 极端情况：全部 mask 都为空
            return torch.zeros((), device=self.device, dtype=torch.float32)

        loss = torch.stack(kind_losses).mean()

        # ItemSwapper palette 先验：用 embedding 拉近同 palette token，写入潜空间
        if float(self.options.palette_loss_weight) > 0 and self._itemswapper_palettes:
            pal_loss = palette_embedding_pull_loss(
                embedding_weight=self.model.embedding.weight,
                palettes=self._itemswapper_palettes,
                rng=self._rng,
                pairs=int(self.options.palette_pairs_per_step),
            )
            self.log(f"{stage}_loss_palette_pull", pal_loss, prog_bar=False)
            loss = loss + float(self.options.palette_loss_weight) * pal_loss

        perplexity = torch.exp(loss)
        self.log(f"{stage}_loss", loss, prog_bar=True)
        self.log(f"{stage}_perplexity", perplexity, prog_bar=False)
        return loss

    def training_step(self, batch: torch.Tensor, batch_idx: int) -> torch.Tensor:
        return self._step(batch, "train")

    def validation_step(self, batch: torch.Tensor, batch_idx: int) -> None:
        _ = self._step(batch, "val")

    def configure_optimizers(self):
        opt = torch.optim.AdamW(
            self.parameters(),
            lr=self.options.learning_rate,
            weight_decay=self.options.weight_decay,
        )
        warmup = int(self.options.warmup_steps)
        if warmup <= 0:
            return opt
        from torch.optim.lr_scheduler import LambdaLR

        def _lr_lambda(step: int) -> float:
            if step < warmup:
                return float(step + 1) / float(warmup)
            return 1.0

        sched = LambdaLR(opt, lr_lambda=_lr_lambda)
        return {
            "optimizer": opt,
            "lr_scheduler": {
                "scheduler": sched,
                "interval": "step",
            },
        }
