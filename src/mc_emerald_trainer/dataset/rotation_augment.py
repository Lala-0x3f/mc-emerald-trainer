from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from mc_emerald_trainer.tokenizer.block_token_mapper import DictBlockTokenMapper, MappingError


class RotationAugmentError(RuntimeError):
    pass


def _rotate_direction(direction: str, k: int) -> str:
    directions = ["north", "east", "south", "west"]
    if direction not in directions:
        return direction
    idx = directions.index(direction)
    return directions[(idx - (k % 4)) % 4]


def _rotate_axis(axis: str, k: int) -> str:
    kk = k % 4
    if axis == "y":
        return "y"
    if axis == "x":
        return "z" if kk % 2 == 1 else "x"
    if axis == "z":
        return "x" if kk % 2 == 1 else "z"
    return axis


def _rotate_rail_shape(shape: str, k: int) -> str:
    kk = k % 4
    straight_shapes = ["north_south", "east_west"]
    if shape in straight_shapes:
        idx = straight_shapes.index(shape)
        return straight_shapes[(idx + kk) % 2]

    ascending_shapes = ["ascending_north", "ascending_east", "ascending_south", "ascending_west"]
    if shape in ascending_shapes:
        idx = ascending_shapes.index(shape)
        return ascending_shapes[(idx - kk) % 4]

    curved_shapes = ["north_west", "north_east", "south_east", "south_west"]
    if shape in curved_shapes:
        idx = curved_shapes.index(shape)
        return curved_shapes[(idx - kk) % 4]

    return shape


def _parse_universal_blockstate(blockstate: str) -> tuple[str, dict[str, str]]:
    s = (blockstate or "").strip()
    if not s:
        raise RotationAugmentError("空 blockstate 字符串")
    if "[" not in s:
        return s, {}
    if not s.endswith("]"):
        raise RotationAugmentError(f"非法 blockstate（缺少 ]）: {blockstate}")
    block_id, raw = s.split("[", 1)
    raw = raw[:-1].strip()
    props: dict[str, str] = {}
    if raw:
        for part in raw.split(","):
            part = part.strip()
            if not part:
                continue
            if "=" not in part:
                raise RotationAugmentError(f"非法属性片段（缺少 =）: {blockstate} -> {part}")
            k, v = part.split("=", 1)
            props[k.strip()] = v.strip()
    return block_id.strip(), props


def _format_universal_blockstate(block_id: str, props: dict[str, str]) -> str:
    block_id = (block_id or "").strip()
    if not block_id:
        raise RotationAugmentError("空 block_id")
    if not props:
        return block_id
    items = [f"{k}={props[k]}" for k in sorted(props.keys())]
    return f"{block_id}[{','.join(items)}]"


def rotate_universal_blockstate_str(blockstate: str, *, k: int) -> str:
    kk = k % 4
    if kk == 0:
        return blockstate

    block_id, props = _parse_universal_blockstate(blockstate)
    base_name = block_id.split(":", 1)[-1]

    if "facing" in props:
        props["facing"] = _rotate_direction(props["facing"], kk)
    if "axis" in props:
        props["axis"] = _rotate_axis(props["axis"], kk)
    if "shape" in props and "rail" in base_name:
        props["shape"] = _rotate_rail_shape(props["shape"], kk)
    if "rotation" in props:
        try:
            rotation_value = int(str(props["rotation"]))
        except Exception as e:  # noqa: BLE001
            raise RotationAugmentError(f"非法 rotation 值: {blockstate}") from e
        props["rotation"] = str((rotation_value - 4 * kk) % 16)

    side_keys = ["north", "east", "south", "west"]
    moved: dict[str, str] = {}
    for key in side_keys:
        if key in props:
            moved[_rotate_direction(key, kk)] = props.pop(key)
    props.update(moved)

    return _format_universal_blockstate(block_id, props)


@dataclass(frozen=True)
class RotationLuts:
    lut_90: np.ndarray
    lut_180: np.ndarray
    lut_270: np.ndarray

    def lut(self, k: int) -> np.ndarray:
        kk = k % 4
        if kk == 0:
            raise ValueError("k=0 不需要 LUT")
        if kk == 1:
            return self.lut_90
        if kk == 2:
            return self.lut_180
        return self.lut_270


def build_rotation_luts(
    mapper: DictBlockTokenMapper,
    *,
    oov_policy: str = "error",
) -> RotationLuts:
    used = set(int(x) for x in mapper.block_str_to_token.values())
    if not used:
        raise RotationAugmentError("mapping 为空，无法构建旋转 LUT")

    upper = mapper.num_classes if mapper.num_classes is not None else (max(used) + 1 + 1024)
    upper = int(upper)
    lut90 = np.arange(upper, dtype=np.int32)
    lut180 = np.arange(upper, dtype=np.int32)
    lut270 = np.arange(upper, dtype=np.int32)

    for block_str, token in mapper.block_str_to_token.items():
        t = int(token)
        if t < 0 or t >= upper:
            continue
        for kk, lut in [(1, lut90), (2, lut180), (3, lut270)]:
            rotated_str = rotate_universal_blockstate_str(block_str, k=kk)
            if rotated_str == block_str:
                lut[t] = t
                continue
            try:
                lut[t] = int(mapper.get_token(rotated_str))
            except MappingError:
                if oov_policy == "error":
                    raise RotationAugmentError(
                        "旋转增强失败：旋转后的方块状态不在基础模型词表中。\n"
                        f"- 原: {block_str} (token={t})\n"
                        f"- 旋转k={kk}: {rotated_str}\n"
                        "可选处理：\n"
                        "- 在 build-dataset 时设置 rotation_oov_policy=air/keep/unused_or_air\n"
                        "- 或换用包含该状态的基础模型 mapping"
                    )
                if oov_policy == "keep":
                    lut[t] = t
                elif oov_policy == "air":
                    lut[t] = 1
                elif oov_policy == "unused_or_air":
                    unused = mapper.find_unused_token()
                    lut[t] = int(unused) if unused is not None and int(unused) > 1 else 1
                else:
                    raise RotationAugmentError(f"未知 oov_policy: {oov_policy}")

    return RotationLuts(lut_90=lut90, lut_180=lut180, lut_270=lut270)


def rotate_structure_tokens_y(
    tokens_zyx: np.ndarray,
    *,
    k: int,
    luts: RotationLuts,
) -> np.ndarray:
    kk = k % 4
    if kk == 0:
        return np.asarray(tokens_zyx, dtype=np.int32).copy()
    rotated = np.rot90(tokens_zyx, k=kk, axes=(2, 0))
    lut = luts.lut(kk)
    return lut[np.asarray(rotated, dtype=np.int64)]


def augment_all_y_rotations(tokens_zyx: np.ndarray, *, luts: RotationLuts) -> list[np.ndarray]:
    base = np.asarray(tokens_zyx, dtype=np.int32).copy()
    return [
        base,
        rotate_structure_tokens_y(base, k=1, luts=luts),
        rotate_structure_tokens_y(base, k=2, luts=luts),
        rotate_structure_tokens_y(base, k=3, luts=luts),
    ]
