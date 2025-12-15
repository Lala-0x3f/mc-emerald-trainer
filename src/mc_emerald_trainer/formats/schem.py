from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np


class SchemError(RuntimeError):
    pass


@dataclasses.dataclass(frozen=True)
class SchemVolume:
    """
    `.schem` 解析结果。

    blocks: [z,y,x] palette index 数组（int）
    palette: index -> 版本化 blockstate string（例如 minecraft:stone[facing=north]）
    """

    blocks: np.ndarray
    palette: dict[int, str]
    data_version: int | None = None


def load_schem(path: str | Path) -> SchemVolume:
    """
    读取 Sponge `.schem` 文件。

    依赖 `schempy`。
    """
    try:
        from schempy import Schematic
    except Exception as e:  # noqa: BLE001
        raise SchemError("缺少 schempy 依赖，请安装: pip install -e \".[data]\"") from e

    path = Path(path)
    try:
        schematic = Schematic.from_file(path)
    except Exception as e:  # noqa: BLE001
        raise SchemError(f"读取 schem 失败: {path}: {e}") from e

    raw_block_data = schematic.get_raw_block_data()
    blocks = np.swapaxes(np.array(raw_block_data), 0, 1)  # [z,y,x]

    palette: dict[int, str] = {}
    for block, index in schematic.get_block_palette().items():
        palette[int(index)] = str(block)

    data_version = _try_read_data_version_from_nbt(path)
    return SchemVolume(blocks=blocks, palette=palette, data_version=data_version)


def _try_read_data_version_from_nbt(path: Path) -> int | None:
    try:
        import gzip
        import io

        from mc_emerald_trainer.nbt import read_nbt_root

        data = path.read_bytes()
        with gzip.GzipFile(fileobj=io.BytesIO(data)) as gf:
            root = read_nbt_root(gf)
        dv = root.value.get("DataVersion")
        return int(dv) if isinstance(dv, int) else None
    except Exception:  # noqa: BLE001
        return None

