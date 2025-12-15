from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file as load_safetensors
from safetensors.torch import save_file as save_safetensors
from torch import nn
from torch.nn import functional as F

from mc_emerald_trainer.model.self_attention_decoder import (
    SelfAttentionDecoder,
    SelfAttentionDecoderLayer,
)

AIR_BLOCK_ID: int = 1
MASK_BLOCK_ID: int = 0


class ModelIOError(RuntimeError):
    pass


class TransformerMinecraftStructureGenerator(nn.Module):
    """
    保持与 `minecraft-schematic-generator` 一致的结构，保证导出模型可被服务端直接加载。
    """

    def __init__(
        self,
        num_classes: int,
        block_str_mapping: dict[str, int],
        max_structure_size: int,
        embedding_dropout: float,
        model_dim: int,
        num_heads: int,
        num_layers: int,
        decoder_dropout: float,
        embedding_dim: int | None = None,
        feed_forward_dim: int | None = None,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.block_str_mapping = block_str_mapping
        self.max_structure_size = max_structure_size
        self.max_sequence_length = max_structure_size**3
        self.model_dim = model_dim
        self.embedding_dim = embedding_dim or model_dim

        feed_forward_dim = feed_forward_dim or model_dim * 4

        self.embedding = nn.Embedding(num_classes, self.embedding_dim)
        if self.embedding_dim != model_dim:
            self.embedding_projection = nn.Linear(self.embedding_dim, model_dim)
        self.register_buffer("positions", torch.arange(self.max_sequence_length))
        self.positional_embedding = nn.Embedding(self.max_sequence_length, model_dim)
        self.embedding_dropout = nn.Dropout(embedding_dropout)

        decoder_layer = SelfAttentionDecoderLayer(
            model_dim,
            num_heads,
            dim_feedforward=feed_forward_dim,
            dropout=decoder_dropout,
            batch_first=True,
        )
        self.decoder = SelfAttentionDecoder(decoder_layer, num_layers)

        if self.embedding_dim != model_dim:
            self.output_projection = nn.Linear(model_dim, self.embedding_dim)
        self.output_layer = nn.Linear(self.embedding_dim, num_classes)
        self.output_layer.weight = self.embedding.weight

        self._init_weights()
        self._flattening_orders = self._create_flattening_orders()

    def _init_weights(self) -> None:
        nn.init.xavier_uniform_(self.embedding.weight)
        nn.init.xavier_uniform_(self.positional_embedding.weight)

        if self.embedding_dim != self.model_dim:
            nn.init.xavier_uniform_(self.embedding_projection.weight)
            nn.init.zeros_(self.embedding_projection.bias)
            nn.init.xavier_uniform_(self.output_projection.weight)
            nn.init.zeros_(self.output_projection.bias)

        for layer in self.decoder.layers:
            nn.init.xavier_uniform_(layer.self_attn.in_proj_weight)
            nn.init.xavier_uniform_(layer.self_attn.out_proj.weight)
            nn.init.xavier_uniform_(layer.linear1.weight)
            nn.init.xavier_uniform_(layer.linear2.weight)
            nn.init.zeros_(layer.self_attn.in_proj_bias)
            nn.init.zeros_(layer.self_attn.out_proj.bias)
            nn.init.zeros_(layer.linear1.bias)
            nn.init.zeros_(layer.linear2.bias)
            nn.init.ones_(layer.norm1.weight)
            nn.init.zeros_(layer.norm1.bias)
            nn.init.ones_(layer.norm2.weight)
            nn.init.zeros_(layer.norm2.bias)

    def _create_flattening_order(self, size: int) -> torch.Tensor:
        """
        生成“中心向外”的 flatten index（shape=[size^3]）。
        与上游权重/数据约定保持一致，用于将 3D 体素展平成序列。
        """

        c = size // 2
        coords = []
        for x in range(size):
            for y in range(size):
                for z in range(size):
                    d = max(abs(x - c), abs(y - c), abs(z - c))
                    coords.append((d, x, y, z))
        coords.sort()
        flatten_idx = [(x * (size * size)) + (y * size) + z for (_, x, y, z) in coords]
        return torch.tensor(flatten_idx, dtype=torch.long)

    def _create_flattening_orders(self) -> dict[int, torch.Tensor]:
        orders: dict[int, torch.Tensor] = {}
        for size in range(3, self.max_structure_size + 1, 2):
            flatten_idx = self._create_flattening_order(size)
            self.register_buffer(f"flatten_idx_{size}", flatten_idx)
            orders[size] = flatten_idx
        return orders

    def _flatten_structure(self, structure: torch.Tensor) -> torch.Tensor:
        batch = structure.size(0)
        size = structure.size(-1)
        flatten_idx = getattr(self, f"flatten_idx_{size}")
        structure_1d = structure.view(batch, -1)
        flatten_idx_batched = flatten_idx.unsqueeze(0).expand(batch, -1)
        return structure_1d.gather(1, flatten_idx_batched)

    def _unflatten_structure(self, structure_flat: torch.Tensor) -> torch.Tensor:
        batch, channels, length = structure_flat.size()
        size = round(length ** (1 / 3))
        flatten_idx = getattr(self, f"flatten_idx_{size}")
        flatten_idx_batched = flatten_idx.view(1, 1, -1).expand(batch, channels, -1)
        out_2d = structure_flat.new_zeros(batch, channels, size**3)
        out_2d.scatter_(dim=2, index=flatten_idx_batched, src=structure_flat)
        return out_2d.view(batch, channels, size, size, size)

    def forward(self, structure: torch.Tensor) -> torch.Tensor:
        # Flatten the structure
        if structure.dim() == 3:
            structure = structure.unsqueeze(0)
        seq = self._flatten_structure(structure)

        out = self.embedding(seq)
        if self.embedding_dim != self.model_dim:
            out = self.embedding_projection(out)
        out = out + self.positional_embedding(self.positions[: seq.size(1)])
        out = self.embedding_dropout(out)
        out = self.decoder(tgt=out)
        if self.embedding_dim != self.model_dim:
            out = self.output_projection(out)
        out = self.output_layer(out)
        out = out.transpose(1, 2)  # [B,C,seq]
        return self._unflatten_structure(out)

    @classmethod
    def from_pretrained(
        cls,
        model_dir: str | Path,
        *,
        map_location: str | torch.device = "cpu",
    ) -> "TransformerMinecraftStructureGenerator":
        model_dir = Path(model_dir)
        cfg = _read_config(model_dir)
        model = cls(
            num_classes=cfg["num_classes"],
            block_str_mapping=cfg["block_str_mapping"],
            max_structure_size=cfg["max_structure_size"],
            embedding_dropout=cfg["embedding_dropout"],
            model_dim=cfg["model_dim"],
            num_heads=cfg["num_heads"],
            num_layers=cfg["num_layers"],
            decoder_dropout=cfg["decoder_dropout"],
            embedding_dim=cfg.get("embedding_dim"),
            feed_forward_dim=cfg.get("feed_forward_dim"),
        )
        weights_path = _find_weights_file(model_dir)
        state = _load_weights(weights_path)
        if "output_layer.weight" not in state and "embedding.weight" in state:
            state["output_layer.weight"] = state["embedding.weight"]
        missing, unexpected = model.load_state_dict(state, strict=False)
        allowed_missing = {"output_layer.weight"}
        if set(missing) - allowed_missing:
            raise ModelIOError(f"加载权重缺少关键参数: {sorted(set(missing))}")
        if set(unexpected):
            raise ModelIOError(f"加载权重出现未知参数: {sorted(set(unexpected))}")
        model.to(map_location)
        model.eval()
        return model

    def save_pretrained(self, output_dir: str | Path) -> None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        cfg: dict[str, Any] = {
            "architectures": ["TransformerMinecraftStructureGenerator"],
            "num_classes": self.num_classes,
            "block_str_mapping": self.block_str_mapping,
            "max_structure_size": self.max_structure_size,
            "embedding_dropout": float(self.embedding_dropout.p),
            "model_dim": self.model_dim,
            "num_heads": self.decoder.layers[0].self_attn.num_heads,
            "num_layers": len(self.decoder.layers),
            "decoder_dropout": float(self.decoder.layers[0].dropout1.p),
            "embedding_dim": self.embedding.embedding_dim,
        }
        (output_dir / "config.json").write_text(
            json.dumps(cfg, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        tensors = {k: v.detach().cpu() for k, v in self.state_dict().items()}
        if "output_layer.weight" in tensors and "embedding.weight" in tensors:
            del tensors["output_layer.weight"]
        save_safetensors(tensors, str(output_dir / "model.safetensors"))


def _read_config(model_dir: Path) -> dict[str, Any]:
    config_path = model_dir / "config.json"
    if not config_path.exists():
        raise ModelIOError(f"缺少 config.json: {config_path}")
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    required = [
        "num_classes",
        "block_str_mapping",
        "max_structure_size",
        "embedding_dropout",
        "model_dim",
        "num_heads",
        "num_layers",
        "decoder_dropout",
    ]
    for k in required:
        if k not in cfg:
            raise ModelIOError(f"config.json 缺少字段: {k}")
    return cfg


def _find_weights_file(model_dir: Path) -> Path:
    for name in ("model.safetensors", "pytorch_model.bin"):
        p = model_dir / name
        if p.exists():
            return p
    for p in model_dir.glob("*.safetensors"):
        return p
    raise ModelIOError(f"未找到权重文件: {model_dir}")


def _load_weights(path: Path) -> dict[str, torch.Tensor]:
    if path.suffix == ".safetensors":
        return load_safetensors(str(path))
    obj = torch.load(str(path), map_location="cpu")
    if isinstance(obj, dict) and "state_dict" in obj:
        obj = obj["state_dict"]
    if not isinstance(obj, dict):
        raise ModelIOError(f"不支持的权重对象类型: {type(obj)}")
    return obj
