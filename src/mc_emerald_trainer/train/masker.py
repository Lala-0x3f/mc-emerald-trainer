from __future__ import annotations

import dataclasses
import random
from collections import deque

import torch

from mc_emerald_trainer.model.transformer_model import AIR_BLOCK_ID, MASK_BLOCK_ID


@dataclasses.dataclass(frozen=True)
class MaskOptions:
    # 逐层（阶段式）mask：按轴遍历 cut，mask 掉“未建完”的部分
    # 约束：
    # - 剩余非空气占比 ∈ [layer_min_remaining_non_air_ratio, layer_max_remaining_non_air_ratio]
    # - cube 内出现次数 < rare_protect_min_count 的 token 绝不参与 mask
    layer_min_remaining_non_air_ratio: float = 0.15
    layer_max_remaining_non_air_ratio: float = 0.90
    rare_protect_min_count: int = 3

    # “主要方块”随机 mask：仅允许 mask 掉非空气中占比前 K 的 token
    major_topk: int = 3
    major_min_masked_blocks: int = 32
    major_max_masked_blocks: int = 256

    # Roof mask：仅允许 mask 掉上方是空气（或越界视为空气）的方块
    roof_min_masked_blocks: int = 32
    roof_max_masked_blocks: int = 256

    # 兼容旧行为：连通块 mask（用于对照实验或回退）
    legacy_min_masked_blocks: int = 8
    legacy_max_masked_blocks: int = 64
    legacy_mask_only_non_air: bool = True

    # 开关：默认同时生成三类 mask
    enable_layer_masks: bool = True
    enable_major_mask: bool = True
    enable_roof_mask: bool = True


@dataclasses.dataclass(frozen=True)
class MaskResult:
    kind: str
    target: torch.Tensor
    masked: torch.Tensor
    mask: torch.Tensor


def generate_training_masks(
    structure: torch.Tensor,
    *,
    rng: random.Random,
    options: MaskOptions,
    step: int,
    sample_index: int,
) -> list[MaskResult]:
    """
    同时生成多种 mask（用于“多任务”训练）：

    1) layer masks：X/Y/Z 三个轴的逐层（阶段式）mask（遍历而非随机）
    2) major mask：仅剔除除空气外占比前三的方块（连通块）
    3) roof mask：仅剔除上方是空气的方块（连通块）
    """

    if structure.dim() != 3:
        raise ValueError("structure 必须是 3D")

    # axis 约定：tensor shape 为 [z, y, x]
    z_size, y_size, x_size = structure.shape
    if not (z_size == y_size == x_size):
        raise ValueError("当前实现要求 cube 为等边（z==y==x）")
    size = int(x_size)

    if size < 2:
        # 太小的 cube 没法做“阶段式”mask
        return [_legacy_connected_mask(structure, rng=rng, options=options)]

    token_counts = _token_counts(structure)
    protected_tokens = _protected_token_ids(token_counts, min_count=int(options.rare_protect_min_count))

    # 通过 step + sample_index 做确定性遍历（避免随机 cut）
    # 这里使用偏移确保同一步里三个轴不会永远取到相同的 cut。
    base = int(step) * 1024 + int(sample_index)
    cut_x = base % size
    cut_y = (base + 5) % size
    cut_z = (base + 10) % size

    out: list[MaskResult] = []
    if bool(options.enable_layer_masks):
        out.extend(
            _layer_axis_masks(
                structure,
                protected_tokens=protected_tokens,
                min_remaining=float(options.layer_min_remaining_non_air_ratio),
                max_remaining=float(options.layer_max_remaining_non_air_ratio),
                preferred_cuts={"x": cut_x, "y": cut_y, "z": cut_z},
            )
        )
    if bool(options.enable_major_mask):
        out.append(
            _major_block_mask(
                structure,
                rng=rng,
                topk=int(options.major_topk),
                min_masked=int(options.major_min_masked_blocks),
                max_masked=int(options.major_max_masked_blocks),
            )
        )
    if bool(options.enable_roof_mask):
        out.append(
            _roof_mask(
                structure,
                rng=rng,
                min_masked=int(options.roof_min_masked_blocks),
                max_masked=int(options.roof_max_masked_blocks),
            )
        )

    # 如果某些 mask 在严格约束下变成空 mask，保留它们会导致“无梯度样本”增加。
    # 这里做一个轻量过滤：只返回至少 mask 了 1 个位置的结果。
    filtered = [r for r in out if int(r.mask.sum().item()) > 0]
    if filtered:
        return filtered

    # 全部失败时回退到 legacy（尽量保证训练不断）
    return [_legacy_connected_mask(structure, rng=rng, options=options)]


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

    # legacy：保持旧版随机连通块 mask，用于对照与回退
    legacy_opts = MaskOptions(
        legacy_min_masked_blocks=int(options.legacy_min_masked_blocks),
        legacy_max_masked_blocks=int(options.legacy_max_masked_blocks),
        legacy_mask_only_non_air=bool(options.legacy_mask_only_non_air),
        layer_min_remaining_non_air_ratio=float(options.layer_min_remaining_non_air_ratio),
        layer_max_remaining_non_air_ratio=float(options.layer_max_remaining_non_air_ratio),
        rare_protect_min_count=int(options.rare_protect_min_count),
        major_topk=int(options.major_topk),
        major_min_masked_blocks=int(options.major_min_masked_blocks),
        major_max_masked_blocks=int(options.major_max_masked_blocks),
        roof_min_masked_blocks=int(options.roof_min_masked_blocks),
        roof_max_masked_blocks=int(options.roof_max_masked_blocks),
        enable_layer_masks=bool(options.enable_layer_masks),
        enable_major_mask=bool(options.enable_major_mask),
        enable_roof_mask=bool(options.enable_roof_mask),
    )
    r = _legacy_connected_mask(structure, rng=rng, options=legacy_opts)
    return r.masked, r.mask


def _legacy_connected_mask(structure: torch.Tensor, *, rng: random.Random, options: MaskOptions) -> MaskResult:
    if structure.dim() != 3:
        raise ValueError("structure 必须是 3D")

    z, y, x = structure.shape
    if bool(options.legacy_mask_only_non_air):
        candidates = (structure != AIR_BLOCK_ID).nonzero(as_tuple=False)
    else:
        candidates = torch.ones_like(structure, dtype=torch.bool).nonzero(as_tuple=False)
    if candidates.numel() == 0:
        masked = structure.clone()
        mask = torch.zeros_like(structure, dtype=torch.long)
        return MaskResult(kind="legacy_connected", target=structure, masked=masked, mask=mask)

    target = int(rng.randint(int(options.legacy_min_masked_blocks), int(options.legacy_max_masked_blocks)))
    start_idx = int(rng.randrange(0, candidates.size(0)))
    start_pos = candidates[start_idx].tolist()

    chosen = _bfs_choose_connected(
        structure=structure,
        rng=rng,
        start_pos=tuple(int(v) for v in start_pos),
        can_choose=lambda p: (not bool(options.legacy_mask_only_non_air))
        or int(structure[p[0], p[1], p[2]].item()) != AIR_BLOCK_ID,
        target=target,
    )
    mask = torch.zeros_like(structure, dtype=torch.long)
    for p in chosen:
        mask[p[0], p[1], p[2]] = 1
    masked = structure.clone()
    masked[mask == 1] = MASK_BLOCK_ID
    return MaskResult(kind="legacy_connected", target=structure, masked=masked, mask=mask)


def _neighbors_of(p: tuple[int, int, int], *, z: int, y: int, x: int):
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


def _bfs_choose_connected(
    *,
    structure: torch.Tensor,
    rng: random.Random,
    start_pos: tuple[int, int, int],
    can_choose: callable,
    target: int,
    expand_prob: float = 0.8,
) -> list[tuple[int, int, int]]:
    z, y, x = structure.shape
    visited = set()
    q: deque[tuple[int, int, int]] = deque()
    q.append(start_pos)
    visited.add(start_pos)

    chosen: list[tuple[int, int, int]] = []
    while q and len(chosen) < int(target):
        p = q.popleft()
        if not bool(can_choose(p)):
            continue
        chosen.append(p)
        for n in _neighbors_of(p, z=z, y=y, x=x):
            if n in visited:
                continue
            visited.add(n)
            if rng.random() < float(expand_prob):
                q.append(n)
    return chosen


def _token_counts(structure: torch.Tensor) -> dict[int, int]:
    flat = structure.reshape(-1).to(torch.long)
    uniq, counts = torch.unique(flat, return_counts=True)
    out: dict[int, int] = {}
    for u, c in zip(uniq.tolist(), counts.tolist(), strict=False):
        out[int(u)] = int(c)
    return out


def _protected_token_ids(counts: dict[int, int], *, min_count: int) -> set[int]:
    n = int(min_count)
    if n <= 1:
        return set()
    return {int(t) for t, c in counts.items() if int(t) != AIR_BLOCK_ID and int(c) < n}


def _layer_axis_masks(
    structure: torch.Tensor,
    *,
    protected_tokens: set[int],
    min_remaining: float,
    max_remaining: float,
    preferred_cuts: dict[str, int],
) -> list[MaskResult]:
    # shape=[z,y,x]；这里按照用户“X/Y/Z”命名：
    # - X 轴对应 tensor 的 axis=2
    # - Y 轴对应 axis=1
    # - Z 轴对应 axis=0
    axis_map = {"x": 2, "y": 1, "z": 0}
    results: list[MaskResult] = []
    for axis_name, axis in axis_map.items():
        preferred = int(preferred_cuts[axis_name])
        r = _layer_progress_mask(
            structure,
            axis=axis,
            axis_name=axis_name,
            protected_tokens=protected_tokens,
            preferred_cut=preferred,
            min_remaining=min_remaining,
            max_remaining=max_remaining,
        )
        results.append(r)
    return results


def _layer_progress_mask(
    structure: torch.Tensor,
    *,
    axis: int,
    axis_name: str,
    protected_tokens: set[int],
    preferred_cut: int,
    min_remaining: float,
    max_remaining: float,
) -> MaskResult:
    if structure.dim() != 3:
        raise ValueError("structure 必须是 3D")

    size = int(structure.shape[axis])
    non_air = (structure != AIR_BLOCK_ID)
    total_non_air = int(non_air.sum().item())
    if total_non_air == 0:
        masked = structure.clone()
        mask = torch.zeros_like(structure, dtype=torch.long)
        return MaskResult(kind=f"layer_{axis_name}", target=structure, masked=masked, mask=mask)

    # 预构建 protected mask（True 表示该位置的 token 不能被 mask）
    protected_pos = torch.zeros_like(structure, dtype=torch.bool)
    for tid in protected_tokens:
        protected_pos |= (structure == int(tid))

    # 在所有 cut 中选择一个最靠近 preferred_cut 且满足剩余占比约束的 cut
    # 定义：保留 axis <= cut 的部分，mask 掉 axis > cut 的“未建完区域”
    def _candidate_mask_for_cut(cut: int) -> torch.Tensor:
        # region: axis > cut
        idx = torch.arange(size, dtype=torch.long)
        region_1d = (idx > int(cut))
        view = [1, 1, 1]
        view[axis] = size
        region = region_1d.view(*view).expand_as(structure)
        cand = region & non_air & (~protected_pos)
        return cand

    valid: list[int] = []
    for cut in range(-1, size - 1):
        cand = _candidate_mask_for_cut(cut)
        masked_non_air = int(cand.sum().item())
        if masked_non_air <= 0:
            continue
        remaining = total_non_air - masked_non_air
        rem_ratio = float(remaining) / float(total_non_air)
        if float(min_remaining) <= rem_ratio <= float(max_remaining):
            valid.append(int(cut))

    if not valid:
        # 严格约束下找不到可行 cut：返回空 mask（交由上层过滤或回退）
        masked = structure.clone()
        mask = torch.zeros_like(structure, dtype=torch.long)
        return MaskResult(kind=f"layer_{axis_name}", target=structure, masked=masked, mask=mask)

    chosen_cut = min(valid, key=lambda c: abs(int(c) - int(preferred_cut)))
    cand = _candidate_mask_for_cut(chosen_cut)
    mask = cand.to(torch.long)
    masked = structure.clone()
    masked[mask == 1] = MASK_BLOCK_ID
    return MaskResult(kind=f"layer_{axis_name}", target=structure, masked=masked, mask=mask)


def _major_block_mask(
    structure: torch.Tensor,
    *,
    rng: random.Random,
    topk: int,
    min_masked: int,
    max_masked: int,
) -> MaskResult:
    # 仅允许剔除除空气外“占比前 topk”的 token，并尽量形成大面积同材质连通块
    counts = _token_counts(structure)
    del counts[AIR_BLOCK_ID]
    if not counts:
        masked = structure.clone()
        mask = torch.zeros_like(structure, dtype=torch.long)
        return MaskResult(kind="major_topk", target=structure, masked=masked, mask=mask)

    topk = max(int(topk), 1)
    sorted_tokens = sorted(counts.items(), key=lambda kv: (-int(kv[1]), int(kv[0])))
    top_tokens = [int(t) for (t, _) in sorted_tokens[:topk]]
    weights = [max(int(counts[t]), 1) for t in top_tokens]
    chosen_token = int(rng.choices(top_tokens, weights=weights, k=1)[0])

    candidates = (structure == chosen_token).nonzero(as_tuple=False)
    if candidates.numel() == 0:
        masked = structure.clone()
        mask = torch.zeros_like(structure, dtype=torch.long)
        return MaskResult(kind="major_topk", target=structure, masked=masked, mask=mask)

    start_idx = int(rng.randrange(0, candidates.size(0)))
    start = tuple(int(v) for v in candidates[start_idx].tolist())
    target = int(rng.randint(int(min_masked), int(max_masked)))

    chosen = _bfs_choose_connected(
        structure=structure,
        rng=rng,
        start_pos=start,
        can_choose=lambda p: int(structure[p[0], p[1], p[2]].item()) == chosen_token,
        target=min(target, int(candidates.size(0))),
        expand_prob=0.9,
    )
    mask = torch.zeros_like(structure, dtype=torch.long)
    for p in chosen:
        mask[p[0], p[1], p[2]] = 1
    masked = structure.clone()
    masked[mask == 1] = MASK_BLOCK_ID
    return MaskResult(kind="major_topk", target=structure, masked=masked, mask=mask)


def _roof_mask(
    structure: torch.Tensor,
    *,
    rng: random.Random,
    min_masked: int,
    max_masked: int,
) -> MaskResult:
    # roof：仅剔除“上方是空气”的方块；越界（最顶层）视为上方是空气
    z, y, x = structure.shape
    non_air = (structure != AIR_BLOCK_ID)

    above_is_air = torch.zeros_like(structure, dtype=torch.bool)
    if y > 1:
        above_is_air[:, 0 : y - 1, :] = (structure[:, 1:y, :] == AIR_BLOCK_ID)
    above_is_air[:, y - 1, :] = True

    roof_candidates_mask = non_air & above_is_air
    candidates = roof_candidates_mask.nonzero(as_tuple=False)
    if candidates.numel() == 0:
        masked = structure.clone()
        mask = torch.zeros_like(structure, dtype=torch.long)
        return MaskResult(kind="roof", target=structure, masked=masked, mask=mask)

    start_idx = int(rng.randrange(0, candidates.size(0)))
    start = tuple(int(v) for v in candidates[start_idx].tolist())
    target = int(rng.randint(int(min_masked), int(max_masked)))

    chosen = _bfs_choose_connected(
        structure=structure,
        rng=rng,
        start_pos=start,
        can_choose=lambda p: bool(roof_candidates_mask[p[0], p[1], p[2]].item()),
        target=min(target, int(candidates.size(0))),
        expand_prob=0.9,
    )
    mask = torch.zeros_like(structure, dtype=torch.long)
    for p in chosen:
        mask[p[0], p[1], p[2]] = 1
    masked = structure.clone()
    masked[mask == 1] = MASK_BLOCK_ID
    return MaskResult(kind="roof", target=structure, masked=masked, mask=mask)
