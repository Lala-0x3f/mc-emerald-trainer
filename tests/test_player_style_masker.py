import random

import torch

from mc_emerald_trainer.model.transformer_model import AIR_BLOCK_ID
from mc_emerald_trainer.train.masker import MaskOptions, generate_training_masks


def _remaining_non_air_ratio(target: torch.Tensor, mask: torch.Tensor) -> float:
    non_air = (target != AIR_BLOCK_ID)
    total = int(non_air.sum().item())
    if total == 0:
        return 1.0
    masked_non_air = int((non_air & (mask == 1)).sum().item())
    return float(total - masked_non_air) / float(total)


def test_layer_masks_do_not_mask_rare_tokens():
    # shape=[z,y,x]，构造一个 cube：大部分是 token=2，放 2 个“稀有 token=9”
    size = 5
    cube = torch.full((size, size, size), 2, dtype=torch.long)
    cube[4, 4, 4] = 9
    cube[4, 4, 3] = 9

    opts = MaskOptions(
        enable_layer_masks=True,
        enable_major_mask=False,
        enable_roof_mask=False,
        rare_protect_min_count=3,  # token=9 出现 2 次，应被保护
        layer_min_remaining_non_air_ratio=0.15,
        layer_max_remaining_non_air_ratio=0.90,
    )
    rng = random.Random(0)
    masks = generate_training_masks(cube, rng=rng, options=opts, step=0, sample_index=0)

    # 只看 layer_* mask
    layer = [m for m in masks if m.kind.startswith("layer_")]
    assert layer, "未生成 layer masks"
    for m in layer:
        assert int(m.mask[4, 4, 4].item()) == 0
        assert int(m.mask[4, 4, 3].item()) == 0


def test_layer_masks_respect_remaining_ratio_constraints_when_possible():
    # 让非空气集中在一半空间，确保存在满足 [0.15,0.90] 的 cut
    size = 6
    cube = torch.full((size, size, size), AIR_BLOCK_ID, dtype=torch.long)
    cube[:, :, :3] = 2  # 半边填满非空气

    opts = MaskOptions(
        enable_layer_masks=True,
        enable_major_mask=False,
        enable_roof_mask=False,
        rare_protect_min_count=3,
        layer_min_remaining_non_air_ratio=0.15,
        layer_max_remaining_non_air_ratio=0.90,
    )
    rng = random.Random(0)
    masks = generate_training_masks(cube, rng=rng, options=opts, step=1, sample_index=0)
    layer = [m for m in masks if m.kind.startswith("layer_")]
    assert layer
    for m in layer:
        r = _remaining_non_air_ratio(m.target, m.mask)
        assert 0.15 <= r <= 0.90


def test_major_mask_only_masks_topk_non_air_tokens():
    size = 5
    cube = torch.full((size, size, size), AIR_BLOCK_ID, dtype=torch.long)
    # token=2 最多，token=3 次多，token=4 第三，token=5 较少（不应被 mask）
    cube.reshape(-1)[:60] = 2
    cube.reshape(-1)[60:90] = 3
    cube.reshape(-1)[90:100] = 4
    cube.reshape(-1)[100:105] = 5

    opts = MaskOptions(
        enable_layer_masks=False,
        enable_major_mask=True,
        enable_roof_mask=False,
        major_topk=3,
        major_min_masked_blocks=10,
        major_max_masked_blocks=20,
    )
    rng = random.Random(0)
    masks = generate_training_masks(cube, rng=rng, options=opts, step=0, sample_index=0)
    major = [m for m in masks if m.kind == "major_topk"]
    assert major
    m = major[0]
    masked_positions = (m.mask == 1).nonzero(as_tuple=False)
    assert masked_positions.numel() > 0
    masked_tokens = {int(m.target[tuple(p.tolist())].item()) for p in masked_positions}
    assert 5 not in masked_tokens
    assert masked_tokens.issubset({2, 3, 4})


def test_roof_mask_only_masks_blocks_with_air_above():
    size = 5
    cube = torch.full((size, size, size), AIR_BLOCK_ID, dtype=torch.long)
    # 在 y=0..2 放一块“台阶”，y=3 留空；roof 候选应是 y=2 的那层
    cube[:, 0:3, :] = 2

    opts = MaskOptions(
        enable_layer_masks=False,
        enable_major_mask=False,
        enable_roof_mask=True,
        roof_min_masked_blocks=5,
        roof_max_masked_blocks=20,
    )
    rng = random.Random(0)
    masks = generate_training_masks(cube, rng=rng, options=opts, step=0, sample_index=0)
    roof = [m for m in masks if m.kind == "roof"]
    assert roof
    m = roof[0]
    for z, y, x in (m.mask == 1).nonzero(as_tuple=False).tolist():
        # y==size-1 也视为上方空气；本例不会到顶层
        assert y == size - 1 or int(m.target[z, y + 1, x].item()) == AIR_BLOCK_ID

