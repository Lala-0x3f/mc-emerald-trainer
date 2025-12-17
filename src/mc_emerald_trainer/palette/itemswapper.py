from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import torch
from torch.nn import functional as F


@dataclass(frozen=True)
class ItemSwapperPaletteLoadStats:
    total_json_files: int
    total_palettes: int
    total_items: int
    mapped_token_count: int


def load_itemswapper_token_palettes(
    *,
    itemswapper_v2_dir: str | Path,
    block_str_mapping: dict[str, int],
) -> list[list[int]]:
    """
    从 ItemSwapper 的 palettes（`itemgroups/v2/**/*.json`）读取“玩家快捷切换分组”，并映射为 token id 列表。

    映射规则（兼容 blockstate）：
    - JSON items 形如 `minecraft:oak_stairs`
    - 模型 mapping key 多为 `universal_minecraft:oak_stairs[...]`
    - 因此对每个 item 构造前缀 `universal_minecraft:<name>`，把 mapping 中：
      - key == prefix
      - 或 key 以 `prefix + '['` 开头
      的 token 全加入该 palette。
    - 找不到 mapping 的 item（如 snowball、锻造模板等“非方块”）自动忽略。
    """

    base_to_token_ids = _build_base_to_token_ids(block_str_mapping)

    root = Path(itemswapper_v2_dir)
    if not root.exists() or not root.is_dir():
        raise FileNotFoundError(f"ItemSwapper v2 目录不存在或不是目录: {root}")

    palettes: list[list[int]] = []
    for p in sorted(root.rglob("*.json")):
        try:
            obj = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(obj, dict) or obj.get("type") != "palette":
            continue
        items = obj.get("items")
        if not isinstance(items, list):
            continue

        token_ids: set[int] = set()
        for it in items:
            if not isinstance(it, str):
                continue
            base = _itemswapper_item_to_universal_base(it)
            for tid in base_to_token_ids.get(base, ()):
                token_ids.add(int(tid))

        if len(token_ids) >= 2:
            palettes.append(sorted(token_ids))

    return palettes


def palette_embedding_pull_loss(
    *,
    embedding_weight: torch.Tensor,
    palettes: list[list[int]],
    rng,
    pairs: int,
) -> torch.Tensor:
    """
    快捷“写入潜空间”的方式：拉近同 palette token 的 embedding。

    - 不改变模型结构与导出格式（只增加一个训练期正则项）
    - 由于输出层与 embedding 共享权重（weight tying），该正则会同时影响 logits 与注意力输入表示
    """

    pairs = int(pairs)
    if pairs <= 0 or not palettes:
        return torch.zeros((), device=embedding_weight.device, dtype=embedding_weight.dtype)

    # 仅使用可采样的 palette（>=2 个 token）
    pool = [p for p in palettes if len(p) >= 2]
    if not pool:
        return torch.zeros((), device=embedding_weight.device, dtype=embedding_weight.dtype)

    losses: list[torch.Tensor] = []
    for _ in range(pairs):
        g = pool[int(rng.randrange(0, len(pool)))]
        a, b = rng.sample(g, 2)
        va = embedding_weight[int(a)]
        vb = embedding_weight[int(b)]
        losses.append(F.mse_loss(va, vb, reduction="mean"))
    return torch.stack(losses).mean()


def _build_base_to_token_ids(block_str_mapping: dict[str, int]) -> dict[str, list[int]]:
    out: dict[str, list[int]] = {}
    for k, v in block_str_mapping.items():
        if not isinstance(k, str) or not isinstance(v, int):
            continue
        base = k.split("[", 1)[0]
        out.setdefault(base, []).append(int(v))
    return out


def _itemswapper_item_to_universal_base(item_id: str) -> str:
    # item_id 形如 minecraft:oak_stairs
    # 模型 mapping 的 base 形如 universal_minecraft:oak_stairs
    if ":" not in item_id:
        return f"universal_minecraft:{item_id}"
    _, name = item_id.split(":", 1)
    return f"universal_minecraft:{name}"

