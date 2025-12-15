from __future__ import annotations

import numpy as np

from mc_emerald_trainer.dataset.rotation_augment import (
    build_rotation_luts,
    rotate_structure_tokens_y,
    rotate_universal_blockstate_str,
)
from mc_emerald_trainer.tokenizer.block_token_mapper import DictBlockTokenMapper


def test_rotate_universal_blockstate_str_basic_properties():
    assert (
        rotate_universal_blockstate_str(
            "universal_minecraft:oak_stairs[facing=north,half=bottom,shape=straight,waterlogged=false]",
            k=1,
        )
        == "universal_minecraft:oak_stairs[facing=west,half=bottom,shape=straight,waterlogged=false]"
    )
    assert (
        rotate_universal_blockstate_str("universal_minecraft:oak_log[axis=x]", k=1)
        == "universal_minecraft:oak_log[axis=z]"
    )


def test_rotate_universal_blockstate_str_rail_shape_and_rotation_and_sides():
    assert (
        rotate_universal_blockstate_str("universal_minecraft:rail[shape=ascending_north]", k=1)
        == "universal_minecraft:rail[shape=ascending_west]"
    )
    assert (
        rotate_universal_blockstate_str("universal_minecraft:stone[rotation=0]", k=1)
        == "universal_minecraft:stone[rotation=12]"
    )
    assert (
        rotate_universal_blockstate_str(
            "universal_minecraft:fence[east=false,north=true,south=false,west=true]",
            k=1,
        )
        == "universal_minecraft:fence[east=false,north=false,south=true,west=true]"
    )


def test_rotation_lut_and_structure_rotation_consistent_with_geometry():
    mapping = {
        "universal_minecraft:air": 1,
        "universal_minecraft:oak_stairs[facing=north,half=bottom,shape=straight,waterlogged=false]": 5,
        "universal_minecraft:oak_stairs[facing=west,half=bottom,shape=straight,waterlogged=false]": 6,
        "universal_minecraft:oak_stairs[facing=south,half=bottom,shape=straight,waterlogged=false]": 7,
        "universal_minecraft:oak_stairs[facing=east,half=bottom,shape=straight,waterlogged=false]": 8,
    }
    mapper = DictBlockTokenMapper(mapping, num_classes=64)
    luts = build_rotation_luts(mapper, oov_policy="error")

    marker = np.array([[[0, 1]], [[2, 3]]], dtype=np.int32)
    geo = np.rot90(marker, k=1, axes=(2, 0))
    pos0 = tuple(int(x) for x in np.argwhere(geo == 0)[0])
    assert pos0 == (0, 0, 1)

    cube = np.ones((2, 1, 2), dtype=np.int32)
    cube[0, 0, 0] = 5
    rotated = rotate_structure_tokens_y(cube, k=1, luts=luts)
    nz = np.argwhere(rotated != 1)
    assert nz.shape[0] == 1
    z, y, x = (int(v) for v in nz[0])
    assert rotated[z, y, x] == 6

