from __future__ import annotations

import dataclasses
import hashlib
import json
import random
from pathlib import Path
from typing import Literal

import h5py
import numpy as np

from mc_emerald_trainer.formats.axiom_bp import BlueprintVolume, load_axiom_bp
from mc_emerald_trainer.formats.schem import SchemVolume, load_schem
from mc_emerald_trainer.tokenizer.block_token_converter import BlockTokenConverter
from mc_emerald_trainer.tokenizer.block_token_mapper import DictBlockTokenMapper
from mc_emerald_trainer.translate import get_version_translator


class DatasetBuildError(RuntimeError):
    pass


SplitName = Literal["train", "validation", "test"]


@dataclasses.dataclass(frozen=True)
class BuildOptions:
    sample_size: int = 15
    samples_per_file: int = 32
    min_non_air_blocks: int = 30
    max_attempts_per_sample: int = 200
    split_ratios: tuple[float, float, float] = (0.9, 0.05, 0.05)
    seed: int = 0
    augment_rotations: bool = True
    rotation_oov_policy: str = "error"


@dataclasses.dataclass(frozen=True)
class BuildProgress:
    total_files: int
    processed_files: int
    current_file: str | None = None


def build_hdf5_dataset(
    *,
    input_paths: list[Path],
    output_hdf5: Path,
    model_dir: Path,
    dataset_name: str = "custom",
    options: BuildOptions | None = None,
    default_data_version: int | None = None,
    on_progress: callable | None = None,
) -> Path:
    """
    将 `.schem` / `.bp` 文件采样为 15³ 训练样本并写入 HDF5。

    约束：为了能对官方模型（diamond/emerald）训练，必须复用其 `block_str_mapping`，
    因此这里从 `model_dir/config.json` 读取 mapping 并写入到 HDF5 的 `mapping/block_to_token`。

    旋转增强：当 `options.augment_rotations=True` 时，每个采样到的 15³ cube 会生成
    y 轴 0/90/180/270° 四个朝向版本（会将写入样本数量×4），并同步修正带朝向/状态的 token。
    """
    options = options or BuildOptions()
    rng = random.Random(options.seed)

    config = _read_model_config(model_dir)
    block_str_mapping = _extract_block_str_mapping(config)
    num_classes = config.get("num_classes") if isinstance(config.get("num_classes"), int) else None

    _validate_mapping(block_str_mapping)
    mapper = DictBlockTokenMapper(block_str_mapping, num_classes=num_classes)

    rotation_luts = None
    if bool(options.augment_rotations):
        from mc_emerald_trainer.dataset.rotation_augment import build_rotation_luts

        rotation_luts = build_rotation_luts(mapper, oov_policy=str(options.rotation_oov_policy))

    output_hdf5.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(output_hdf5, "a") as h5:
        _write_mapping(h5, block_str_mapping)
        _ensure_dataset_groups(h5, dataset_name, options.sample_size)

        total_files = len(input_paths)
        processed = 0
        if on_progress:
            on_progress(BuildProgress(total_files=total_files, processed_files=processed))

        for path in input_paths:
            if on_progress:
                on_progress(
                    BuildProgress(
                        total_files=total_files,
                        processed_files=processed,
                        current_file=str(path),
                    )
                )
            samples, data_version = _sample_file_to_token_cubes(
                rng=rng,
                path=path,
                mapper=mapper,
                default_data_version=default_data_version,
                sample_size=options.sample_size,
                samples_per_file=options.samples_per_file,
                min_non_air=options.min_non_air_blocks,
                max_attempts=options.max_attempts_per_sample,
                augment_rotations=bool(options.augment_rotations),
                rotation_luts=rotation_luts,
            )
            if not samples:
                processed += 1
                if on_progress:
                    on_progress(BuildProgress(total_files=total_files, processed_files=processed))
                continue

            split = _assign_split(path, options.split_ratios)
            _append_samples(
                h5=h5,
                split=split,
                dataset_name=dataset_name,
                file_path=path,
                samples=samples,
                data_version=data_version,
            )
            processed += 1
            if on_progress:
                on_progress(BuildProgress(total_files=total_files, processed_files=processed))

    return output_hdf5


def _read_model_config(model_dir: Path) -> dict:
    model_dir = Path(model_dir)
    p = model_dir / "config.json"
    if not p.exists():
        raise DatasetBuildError(f"模型目录缺少 config.json: {p}")
    return json.loads(p.read_text(encoding="utf-8"))


def _extract_block_str_mapping(config: dict) -> dict[str, int]:
    raw = config.get("block_str_mapping")
    if not isinstance(raw, dict):
        raise DatasetBuildError("config.json 缺少 block_str_mapping（或类型不正确）")
    out: dict[str, int] = {}
    for k, v in raw.items():
        if isinstance(k, str) and isinstance(v, int):
            out[k] = int(v)
    if not out:
        raise DatasetBuildError("block_str_mapping 为空")
    return out


def _validate_mapping(mapping: dict[str, int]) -> None:
    air_key = "universal_minecraft:air"
    if air_key not in mapping:
        raise DatasetBuildError("基础模型 mapping 中缺少 universal_minecraft:air")
    if int(mapping[air_key]) != 1:
        raise DatasetBuildError(f"基础模型 mapping 中 air token 不为 1（实际={mapping[air_key]}）")


def _write_mapping(h5: h5py.File, mapping: dict[str, int]) -> None:
    if "mapping" in h5:
        return
    group = h5.create_group("mapping")
    mapping_json = json.dumps(mapping, ensure_ascii=False)
    group.create_dataset("block_to_token", data=mapping_json)


def _ensure_dataset_groups(h5: h5py.File, dataset_name: str, sample_size: int) -> None:
    for split in ("train", "validation", "test"):
        if split not in h5:
            h5.create_group(split)
        grp = h5[split]
        if dataset_name not in grp:
            ds = grp.create_group(dataset_name)
            ds.create_dataset(
                "structures",
                shape=(0, sample_size, sample_size, sample_size),
                maxshape=(None, sample_size, sample_size, sample_size),
                dtype="i4",
                chunks=True,
            )
            ds.create_dataset("file_ids", shape=(0,), maxshape=(None,), dtype=h5py.string_dtype())
            ds.create_dataset("data_versions", shape=(0,), maxshape=(None,), dtype="i4")


def _append_samples(
    *,
    h5: h5py.File,
    split: SplitName,
    dataset_name: str,
    file_path: Path,
    samples: list[np.ndarray],
    data_version: int,
) -> None:
    ds = h5[split][dataset_name]
    structs = ds["structures"]
    file_ids = ds["file_ids"]
    dvs = ds["data_versions"]

    file_id = _file_id(file_path)

    n_old = int(structs.shape[0])
    n_new = n_old + len(samples)
    structs.resize((n_new,) + structs.shape[1:])
    file_ids.resize((n_new,))
    dvs.resize((n_new,))

    for i, s in enumerate(samples):
        structs[n_old + i] = s
        file_ids[n_old + i] = file_id
        dvs[n_old + i] = int(data_version)


def _file_id(path: Path) -> str:
    h = hashlib.sha256(str(path).encode("utf-8", errors="ignore")).hexdigest()
    return h[:16]


def _assign_split(path: Path, ratios: tuple[float, float, float]) -> SplitName:
    train_r, val_r, test_r = ratios
    if train_r + val_r + test_r <= 0:
        return "train"
    h = int(hashlib.sha256(str(path).encode("utf-8", errors="ignore")).hexdigest()[:8], 16)
    r = (h % 10_000) / 10_000.0
    if r < train_r:
        return "train"
    if r < train_r + val_r:
        return "validation"
    return "test"


def _sample_file_to_token_cubes(
    *,
    rng: random.Random,
    path: Path,
    mapper: DictBlockTokenMapper,
    default_data_version: int | None,
    sample_size: int,
    samples_per_file: int,
    min_non_air: int,
    max_attempts: int,
    platform: str = "java",
    oov_policy: str = "unused_or_air",
    augment_rotations: bool = False,
    rotation_luts=None,
) -> tuple[list[np.ndarray], int]:
    ext = path.suffix.lower()

    if ext == ".schem":
        vol: SchemVolume = load_schem(path)
        data_version = vol.data_version if vol.data_version is not None else default_data_version
        if data_version is None:
            raise DatasetBuildError(f"{path} 缺少 DataVersion，且未提供 default_data_version")

        translator = get_version_translator(platform=platform, data_version=int(data_version))
        converter = BlockTokenConverter(mapper, translator)

        max_id = int(max(vol.palette.keys())) if vol.palette else 0
        lookup = np.ones((max_id + 1,), dtype=np.int32)  # 默认 air=1
        for pid, block_str in vol.palette.items():
            result = converter.versioned_str_to_token(block_str, oov_policy=oov_policy)
            token = int(result.token)
            if token <= 0:
                token = 1
            lookup[int(pid)] = token

        samples = _sample_cubes_lazy(
            rng=rng,
            shape=vol.blocks.shape,
            sample_size=sample_size,
            samples_per_file=samples_per_file,
            min_non_air=min_non_air,
            max_attempts=max_attempts,
            cube_fetcher=lambda z0, y0, x0: lookup[
                vol.blocks[z0 : z0 + sample_size, y0 : y0 + sample_size, x0 : x0 + sample_size]
            ],
        )
        if augment_rotations:
            samples = _augment_samples_with_rotations(samples, rotation_luts=rotation_luts)
        return samples, int(data_version)

    if ext == ".bp":
        bp: BlueprintVolume = load_axiom_bp(path)
        data_version = bp.data_version if bp.data_version is not None else default_data_version
        if data_version is None:
            raise DatasetBuildError(f"{path} 缺少 DataVersion，且未提供 default_data_version")

        translator = get_version_translator(platform=platform, data_version=int(data_version))
        converter = BlockTokenConverter(mapper, translator)

        uniq = np.unique(bp.blocks)
        mapping: dict[str, int] = {}
        for s in uniq.tolist():
            if not isinstance(s, str):
                s = "minecraft:air"
            result = converter.versioned_str_to_token(s, oov_policy=oov_policy)
            token = int(result.token)
            if token <= 0:
                token = 1
            mapping[s] = token
        tokens = np.vectorize(lambda x: mapping.get(x, 1), otypes=[np.int32])(bp.blocks)
        samples = _sample_cubes(
            rng=rng,
            tokens=tokens.astype(np.int32, copy=False),
            sample_size=sample_size,
            samples_per_file=samples_per_file,
            min_non_air=min_non_air,
            max_attempts=max_attempts,
        )
        if augment_rotations:
            samples = _augment_samples_with_rotations(samples, rotation_luts=rotation_luts)
        return samples, int(data_version)

    raise DatasetBuildError(f"不支持的输入格式: {path}")


def _sample_cubes(
    *,
    rng: random.Random,
    tokens: np.ndarray,
    sample_size: int,
    samples_per_file: int,
    min_non_air: int,
    max_attempts: int,
) -> list[np.ndarray]:
    if tokens.ndim != 3:
        raise DatasetBuildError("输入体素必须为 3D")
    z_size, y_size, x_size = tokens.shape
    if z_size < sample_size or y_size < sample_size or x_size < sample_size:
        return []

    non_air = tokens != 1
    out: list[np.ndarray] = []
    for _ in range(samples_per_file):
        found = False
        for _attempt in range(max_attempts):
            z0 = rng.randint(0, z_size - sample_size)
            y0 = rng.randint(0, y_size - sample_size)
            x0 = rng.randint(0, x_size - sample_size)

            cube_non_air = int(non_air[z0 : z0 + sample_size, y0 : y0 + sample_size, x0 : x0 + sample_size].sum())
            if cube_non_air < min_non_air:
                continue
            cube = tokens[z0 : z0 + sample_size, y0 : y0 + sample_size, x0 : x0 + sample_size]
            out.append(np.array(cube, copy=True))
            found = True
            break
        if not found:
            break
    return out


def _sample_cubes_lazy(
    *,
    rng: random.Random,
    shape: tuple[int, int, int],
    sample_size: int,
    samples_per_file: int,
    min_non_air: int,
    max_attempts: int,
    cube_fetcher,
) -> list[np.ndarray]:
    z_size, y_size, x_size = shape
    if z_size < sample_size or y_size < sample_size or x_size < sample_size:
        return []

    out: list[np.ndarray] = []
    for _ in range(samples_per_file):
        found = False
        for _attempt in range(max_attempts):
            z0 = rng.randint(0, z_size - sample_size)
            y0 = rng.randint(0, y_size - sample_size)
            x0 = rng.randint(0, x_size - sample_size)

            cube = cube_fetcher(z0, y0, x0)
            cube_non_air = int((cube != 1).sum())
            if cube_non_air < min_non_air:
                continue
            out.append(np.array(cube, copy=True, dtype=np.int32))
            found = True
            break
        if not found:
            break
    return out


def _augment_samples_with_rotations(*, samples: list[np.ndarray], rotation_luts) -> list[np.ndarray]:
    """
    对每个样本生成 4 个 y 轴朝向版本，并保证 token 与方块状态同步旋转。
    """
    if not samples:
        return samples
    if rotation_luts is None:
        raise DatasetBuildError("启用了旋转增强，但 rotation_luts 为空（内部错误）")

    from mc_emerald_trainer.dataset.rotation_augment import augment_all_y_rotations

    out: list[np.ndarray] = []
    for s in samples:
        out.extend(augment_all_y_rotations(s, luts=rotation_luts))
    return out
