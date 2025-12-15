from __future__ import annotations

import dataclasses
from pathlib import Path

import torch

from mc_emerald_trainer.model.transformer_model import TransformerMinecraftStructureGenerator


@dataclasses.dataclass(frozen=True)
class EmeraldSConfig:
    """
    Emerald-S：基于 diamond 的“加深”为主的扩容配置。

    约束：
    - model_dim 与 heads 与 diamond 保持一致，降低迁移风险
    - 增加层数：8 -> 12
    """

    model_dim: int = 1024
    num_heads: int = 16
    num_layers: int = 12
    embedding_dim: int = 256


class ExpandError(RuntimeError):
    pass


def _copy_layer_state(src: dict[str, torch.Tensor], dst: dict[str, torch.Tensor], src_idx: int, dst_idx: int) -> None:
    prefix_src = f"decoder.layers.{src_idx}."
    prefix_dst = f"decoder.layers.{dst_idx}."
    for k, v in src.items():
        if not k.startswith(prefix_src):
            continue
        dst[prefix_dst + k[len(prefix_src) :]] = v


def expand_diamond_to_emerald_s(
    *,
    diamond_model_dir: Path,
    output_dir: Path,
    init_strategy: str = "copy_last",
) -> Path:
    """
    从 diamond 模型目录（HF 结构：config.json + model.safetensors）扩容到 Emerald-S。

    init_strategy:
    - copy_last：新增层复制 diamond 最后一层（更稳）
    - copy_first：新增层复制 diamond 第一层
    - random：新增层保持随机初始化
    """

    diamond = TransformerMinecraftStructureGenerator.from_pretrained(diamond_model_dir, map_location="cpu")

    # 读取 diamond config（保留 mapping/num_classes/max_structure_size/dropout 等）
    cfg_path = Path(diamond_model_dir) / "config.json"
    import json

    base = json.loads(cfg_path.read_text(encoding="utf-8"))

    emerald_cfg = EmeraldSConfig()

    if int(base.get("model_dim")) != emerald_cfg.model_dim:
        raise ExpandError(f"diamond model_dim={base.get('model_dim')} 与 Emerald-S 期望不一致")
    if int(base.get("num_heads")) != emerald_cfg.num_heads:
        raise ExpandError(f"diamond num_heads={base.get('num_heads')} 与 Emerald-S 期望不一致")
    if int(base.get("embedding_dim", emerald_cfg.embedding_dim)) != emerald_cfg.embedding_dim:
        raise ExpandError(f"diamond embedding_dim={base.get('embedding_dim')} 与 Emerald-S 期望不一致")
    if int(base.get("num_layers")) > emerald_cfg.num_layers:
        raise ExpandError("diamond 层数比 Emerald-S 还多，拒绝扩容")

    emerald = TransformerMinecraftStructureGenerator(
        num_classes=int(base["num_classes"]),
        block_str_mapping=base["block_str_mapping"],
        max_structure_size=int(base["max_structure_size"]),
        embedding_dropout=float(base["embedding_dropout"]),
        model_dim=emerald_cfg.model_dim,
        num_heads=emerald_cfg.num_heads,
        num_layers=emerald_cfg.num_layers,
        decoder_dropout=float(base["decoder_dropout"]),
        embedding_dim=int(base.get("embedding_dim", emerald_cfg.embedding_dim)),
        feed_forward_dim=base.get("feed_forward_dim"),
    )

    # 迁移权重：embedding/positional/projection/output 等直接拷贝
    src_state = diamond.state_dict()
    dst_state = emerald.state_dict()

    # 先复制非 decoder 层参数（包含 embedding/output/positions/positional_embedding 等）
    for k, v in src_state.items():
        if k.startswith("decoder.layers."):
            continue
        if k not in dst_state:
            continue
        dst_state[k] = v

    diamond_layers = int(base["num_layers"])
    target_layers = emerald_cfg.num_layers
    # 复制已有层
    for i in range(diamond_layers):
        _copy_layer_state(src_state, dst_state, i, i)

    # 初始化新增层
    if target_layers > diamond_layers:
        if init_strategy == "copy_last":
            src = diamond_layers - 1
            for j in range(diamond_layers, target_layers):
                _copy_layer_state(src_state, dst_state, src, j)
        elif init_strategy == "copy_first":
            for j in range(diamond_layers, target_layers):
                _copy_layer_state(src_state, dst_state, 0, j)
        elif init_strategy == "random":
            # 保持 emerald 的随机初始化（dst_state 已经是随机）
            pass
        else:
            raise ExpandError(f"未知 init_strategy: {init_strategy}")

    # 共享权重兼容：确保 output_layer.weight 与 embedding.weight 对齐
    if "embedding.weight" in dst_state:
        dst_state["output_layer.weight"] = dst_state["embedding.weight"]

    emerald.load_state_dict(dst_state, strict=False)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    emerald.save_pretrained(output_dir)
    return output_dir
