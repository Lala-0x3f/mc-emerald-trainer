from __future__ import annotations

import dataclasses
import io
import struct
from pathlib import Path
from typing import Any

import numpy as np

from mc_emerald_trainer.nbt import NbtError, read_nbt_root


class BlueprintError(RuntimeError):
    pass


AXIOM_BP_MAGIC = 182_827_830


@dataclasses.dataclass(frozen=True)
class BlueprintHeader:
    name: str
    author: str
    tags: list[str]
    block_count: int
    contains_air: bool


@dataclasses.dataclass(frozen=True)
class BlueprintVolume:
    """
    `.bp` 解析结果（只关注方块体素）。

    blocks: dtype=object(str)，shape=[z,y,x]
    """

    blocks: np.ndarray
    data_version: int | None
    header: BlueprintHeader | None = None


def load_axiom_bp(path: str | Path) -> BlueprintVolume:
    path = Path(path)
    with path.open("rb") as f:
        return _load_from_stream(f)


def _load_from_stream(f: io.BufferedIOBase) -> BlueprintVolume:
    magic = _read_i32(f)
    if magic != AXIOM_BP_MAGIC:
        raise BlueprintError(f"不是有效的 Axiom Blueprint（magic={magic}）")

    header_len = _read_i32(f)
    header_bytes = _read_exact(f, header_len)
    try:
        header_nbt = _read_bp_nbt(header_bytes).value
    except NbtError as e:
        raise BlueprintError(f"解析 header NBT 失败: {e}") from e

    thumb_len = _read_i32(f)
    _ = _read_exact(f, thumb_len)

    data_len = _read_i32(f)
    data_bytes = _read_exact(f, data_len)
    try:
        blueprint_nbt = _read_bp_nbt(data_bytes).value
    except NbtError as e:
        raise BlueprintError(f"解析 blueprint NBT 失败: {e}") from e

    header = _parse_header(header_nbt)
    data_version = blueprint_nbt.get("DataVersion")
    if data_version is not None and not isinstance(data_version, int):
        data_version = None

    block_region = blueprint_nbt.get("BlockRegion")
    if not isinstance(block_region, list):
        raise BlueprintError("blueprint NBT 缺少 BlockRegion（或类型不正确）")

    return BlueprintVolume(
        blocks=_decode_block_region(block_region),
        data_version=data_version,
        header=header,
    )


def _read_bp_nbt(data: bytes):
    try:
        return read_nbt_root(io.BytesIO(data))
    except NbtError:
        import gzip

        with gzip.GzipFile(fileobj=io.BytesIO(data)) as gf:
            return read_nbt_root(gf)


def _parse_header(nbt: dict[str, Any]) -> BlueprintHeader | None:
    if not isinstance(nbt, dict):
        return None
    name = nbt.get("Name") if isinstance(nbt.get("Name"), str) else ""
    author = nbt.get("Author") if isinstance(nbt.get("Author"), str) else ""
    tags = [t for t in (nbt.get("Tags") or []) if isinstance(t, str)]
    block_count = nbt.get("BlockCount") if isinstance(nbt.get("BlockCount"), int) else 0
    contains_air = bool(nbt.get("ContainsAir")) if isinstance(nbt.get("ContainsAir"), (bool, int)) else False
    return BlueprintHeader(
        name=name,
        author=author,
        tags=tags,
        block_count=block_count,
        contains_air=contains_air,
    )


def _decode_block_region(block_region: list[Any]) -> np.ndarray:
    sections: list[tuple[int, int, int, dict[str, Any]]] = []
    max_x = max_y = max_z = -1
    for item in block_region:
        if not isinstance(item, dict):
            continue
        sx = item.get("X", 0)
        sy = item.get("Y", 0)
        sz = item.get("Z", 0)
        states = item.get("BlockStates")
        if not (isinstance(sx, int) and isinstance(sy, int) and isinstance(sz, int)):
            continue
        if not isinstance(states, dict):
            continue
        sections.append((sx, sy, sz, states))
        max_x = max(max_x, sx)
        max_y = max(max_y, sy)
        max_z = max(max_z, sz)

    if not sections:
        return np.zeros((0, 0, 0), dtype=object)

    x_size = (max_x + 1) * 16
    y_size = (max_y + 1) * 16
    z_size = (max_z + 1) * 16
    blocks = np.full((z_size, y_size, x_size), "minecraft:air", dtype=object)

    for sx, sy, sz, states in sections:
        palette = _decode_palette(states)
        indices = _decode_paletted_container_indices(states, palette_len=len(palette))
        for local_y in range(16):
            for local_z in range(16):
                base = (local_y << 8) | (local_z << 4)
                for local_x in range(16):
                    idx = indices[base | local_x]
                    block_str = palette[idx]
                    if block_str != "minecraft:air":
                        gx = sx * 16 + local_x
                        gy = sy * 16 + local_y
                        gz = sz * 16 + local_z
                        blocks[gz, gy, gx] = block_str

    return blocks


def _decode_palette(states: dict[str, Any]) -> list[str]:
    palette = states.get("palette") or states.get("Palette")
    if not isinstance(palette, list) or not palette:
        return ["minecraft:air"]
    return [_blockstate_from_palette_entry(e) for e in palette]


def _blockstate_from_palette_entry(entry: Any) -> str:
    if isinstance(entry, str):
        return entry
    if not isinstance(entry, dict):
        return "minecraft:air"

    name = entry.get("Name") if isinstance(entry.get("Name"), str) else None
    if not name:
        name = entry.get("name") if isinstance(entry.get("name"), str) else None
    if not name:
        return "minecraft:air"

    props = entry.get("Properties") if isinstance(entry.get("Properties"), dict) else None
    if not props:
        return name

    items = []
    for k in sorted(props.keys()):
        v = props.get(k)
        if isinstance(k, str) and isinstance(v, str):
            items.append(f"{k}={v}")
    if not items:
        return name
    return f"{name}[{','.join(items)}]"


def _decode_paletted_container_indices(states: dict[str, Any], *, palette_len: int) -> list[int]:
    data = states.get("data") or states.get("Data")
    if data is None:
        return [0] * 4096
    if not isinstance(data, list) or not all(isinstance(x, int) for x in data):
        raise BlueprintError("BlockStates.data 类型不正确（期望 LongArray -> list[int]）")
    if palette_len <= 1:
        return [0] * 4096

    bits = max(4, (palette_len - 1).bit_length())
    expected_len = (4096 * bits + 63) // 64
    if expected_len != len(data):
        total_bits = len(data) * 64
        inferred = max(1, total_bits // 4096)
        bits = int(inferred)
        expected_len = (4096 * bits + 63) // 64
        if expected_len != len(data):
            raise BlueprintError(
                f"无法解码 BlockStates.data：palette_len={palette_len}, bits={bits}, data_len={len(data)}"
            )

    mask = (1 << bits) - 1
    out = [0] * 4096
    data_u = [x & ((1 << 64) - 1) for x in data]
    for i in range(4096):
        bit_index = i * bits
        long_index = bit_index >> 6
        start = bit_index & 63
        value = (data_u[long_index] >> start) & mask
        end = start + bits
        if end > 64:
            value |= (data_u[long_index + 1] & ((1 << (end - 64)) - 1)) << (64 - start)
        out[i] = int(value)

    for i, v in enumerate(out):
        if v < 0 or v >= palette_len:
            out[i] = 0
    return out


def _read_i32(f: io.BufferedIOBase) -> int:
    return struct.unpack(">i", _read_exact(f, 4))[0]


def _read_exact(f: io.BufferedIOBase, n: int) -> bytes:
    data = f.read(n)
    if data is None or len(data) != n:
        raise BlueprintError(f"读取失败：需要 {n} 字节，实际 {0 if data is None else len(data)} 字节")
    return data

