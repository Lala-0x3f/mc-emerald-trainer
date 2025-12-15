from __future__ import annotations

import json
from pathlib import Path

import torch

from mc_emerald_trainer.expand_emerald import expand_diamond_to_emerald_s
from mc_emerald_trainer.model.transformer_model import TransformerMinecraftStructureGenerator


def _write_model(dir_path: Path, *, num_layers: int) -> None:
    model = TransformerMinecraftStructureGenerator(
        num_classes=128,
        block_str_mapping={"universal_minecraft:air": 1},
        max_structure_size=15,
        embedding_dropout=0.1,
        model_dim=1024,
        num_heads=16,
        num_layers=num_layers,
        decoder_dropout=0.1,
        embedding_dim=256,
    )
    model.save_pretrained(dir_path)


def test_expand_emerald_s_layers(tmp_path: Path) -> None:
    diamond_dir = tmp_path / "diamond"
    emerald_dir = tmp_path / "emerald_s"
    diamond_dir.mkdir(parents=True, exist_ok=True)

    _write_model(diamond_dir, num_layers=8)
    out = expand_diamond_to_emerald_s(diamond_model_dir=diamond_dir, output_dir=emerald_dir)
    assert out == emerald_dir

    cfg = json.loads((emerald_dir / "config.json").read_text(encoding="utf-8"))
    assert int(cfg["num_layers"]) == 12
    assert int(cfg["model_dim"]) == 1024
    assert int(cfg["num_heads"]) == 16
    assert int(cfg["embedding_dim"]) == 256

    emerald = TransformerMinecraftStructureGenerator.from_pretrained(emerald_dir, map_location="cpu")
    assert len(emerald.decoder.layers) == 12


def test_expand_emerald_s_copies_existing_layers(tmp_path: Path) -> None:
    diamond_dir = tmp_path / "diamond"
    emerald_dir = tmp_path / "emerald_s"
    diamond_dir.mkdir(parents=True, exist_ok=True)

    _write_model(diamond_dir, num_layers=8)
    diamond = TransformerMinecraftStructureGenerator.from_pretrained(diamond_dir, map_location="cpu")
    out = expand_diamond_to_emerald_s(
        diamond_model_dir=diamond_dir,
        output_dir=emerald_dir,
        init_strategy="copy_last",
    )
    assert out == emerald_dir
    emerald = TransformerMinecraftStructureGenerator.from_pretrained(emerald_dir, map_location="cpu")

    sd_src = diamond.state_dict()
    sd_dst = emerald.state_dict()
    # 取一个确定的权重张量比对：第 0 层 self_attn.in_proj_weight
    k = "decoder.layers.0.self_attn.in_proj_weight"
    assert torch.allclose(sd_src[k], sd_dst[k])

