from __future__ import annotations

import dataclasses
import random
from collections import deque

import torch

from mc_emerald_trainer.model.transformer_model import AIR_BLOCK_ID, MASK_BLOCK_ID


@dataclasses.dataclass(frozen=True)
class MaskOptions:
    min_masked_blocks: int = 8
    max_masked_blocks: int = 64
    mask_only_non_air: bool = True


def mask_structure(
    structure: torch.Tensor,
    *,
    rng: random.Random,
    options: MaskOptions,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    对一个 3D token 结构生成 (masked_structure, mask)：

    - mask: 0/1 张量，1 表示该位置参与 loss（目标为原始 token）
    - masked_structure: 将 mask==1 的位置替换为 MASK_BLOCK_ID(0)
    """

    if structure.dim() != 3:
        raise ValueError("structure 必须是 3D")

    z, y, x = structure.shape
    if options.mask_only_non_air:
        candidates = (structure != AIR_BLOCK_ID).nonzero(as_tuple=False)
    else:
        candidates = torch.ones_like(structure, dtype=torch.bool).nonzero(as_tuple=False)
    if candidates.numel() == 0:
        masked = structure.clone()
        mask = torch.zeros_like(structure, dtype=torch.long)
        return masked, mask

    target = int(rng.randint(options.min_masked_blocks, options.max_masked_blocks))
    start_idx = int(rng.randrange(0, candidates.size(0)))
    start_pos = candidates[start_idx].tolist()

    visited = set()
    q: deque[tuple[int, int, int]] = deque()
    q.append(tuple(start_pos))
    visited.add(tuple(start_pos))

    chosen: list[tuple[int, int, int]] = []

    def _neighbors(p: tuple[int, int, int]):
        zz, yy, xx = p
        for dz, dy, dx in (
            (1, 0, 0),
            (-1, 0, 0),
            (0, 1, 0),
            (0, -1, 0),
            (0, 0, 1),
            (0, 0, -1),
        ):
            nz, ny, nx = zz + dz, yy + dy, xx + dx
            if 0 <= nz < z and 0 <= ny < y and 0 <= nx < x:
                yield (nz, ny, nx)

    while q and len(chosen) < target:
        p = q.popleft()
        if options.mask_only_non_air and int(structure[p[0], p[1], p[2]].item()) == AIR_BLOCK_ID:
            continue
        chosen.append(p)
        for n in _neighbors(p):
            if n in visited:
                continue
            visited.add(n)
            if rng.random() < 0.8:
                q.append(n)

    mask = torch.zeros_like(structure, dtype=torch.long)
    for p in chosen:
        mask[p[0], p[1], p[2]] = 1
    masked = structure.clone()
    masked[mask == 1] = MASK_BLOCK_ID
    return masked, mask

