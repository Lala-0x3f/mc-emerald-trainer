from __future__ import annotations

import dataclasses
import random

import lightning as L
import torch
from torch.nn import functional as F

from mc_emerald_trainer.model.transformer_model import MASK_BLOCK_ID, TransformerMinecraftStructureGenerator

from .masker import MaskOptions, mask_structure


@dataclasses.dataclass(frozen=True)
class TrainOptions:
    learning_rate: float = 1e-5
    weight_decay: float = 0.01
    mask: MaskOptions = MaskOptions()
    seed: int = 0


class TrainLightningModule(L.LightningModule):
    def __init__(self, model: TransformerMinecraftStructureGenerator, *, options: TrainOptions):
        super().__init__()
        self.model = model
        self.options = options
        self._rng = random.Random(options.seed)
        self.save_hyperparameters(
            {
                "learning_rate": options.learning_rate,
                "weight_decay": options.weight_decay,
                "mask": dataclasses.asdict(options.mask),
                "seed": options.seed,
            }
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)

    def _step(self, batch: torch.Tensor, stage: str) -> torch.Tensor:
        full = batch.long()

        masked_list = []
        mask_list = []
        for i in range(full.size(0)):
            masked_i, mask_i = mask_structure(full[i].cpu(), rng=self._rng, options=self.options.mask)
            masked_list.append(masked_i)
            mask_list.append(mask_i)
        masked = torch.stack(masked_list, dim=0).to(self.device)
        mask = torch.stack(mask_list, dim=0).to(self.device)

        logits = self(masked)

        targets = full.to(self.device).clone()
        targets[mask == 0] = MASK_BLOCK_ID

        loss = F.cross_entropy(logits, targets, ignore_index=MASK_BLOCK_ID)
        perplexity = torch.exp(loss)

        self.log(f"{stage}_loss", loss, prog_bar=True)
        self.log(f"{stage}_perplexity", perplexity, prog_bar=False)
        return loss

    def training_step(self, batch: torch.Tensor, batch_idx: int) -> torch.Tensor:
        return self._step(batch, "train")

    def validation_step(self, batch: torch.Tensor, batch_idx: int) -> None:
        _ = self._step(batch, "val")

    def configure_optimizers(self):
        return torch.optim.AdamW(
            self.parameters(),
            lr=self.options.learning_rate,
            weight_decay=self.options.weight_decay,
        )

