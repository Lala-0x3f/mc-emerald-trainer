from __future__ import annotations

from dataclasses import dataclass


class TokenizeError(RuntimeError):
    pass


@dataclass(frozen=True)
class TokenizeResult:
    token: int
    universal_block_str: str


class BlockTokenConverter:
    """
    将版本化方块状态字符串转换为 universal token。
    """

    BLOCK_PROPERTIES_TO_REMOVE = {
        "sugar_cane": ["age"],
        "cactus": ["age"],
        "chorus_flower": ["age"],
        "kelp": ["age"],
        "kelp_plant": ["age"],
        "cave_vines": ["age"],
        "twisting_vines": ["age"],
        "twisting_vines_plant": ["age"],
        "weeping_vines": ["age"],
        "weeping_vines_plant": ["age"],
        "bamboo": ["stage"],
        "bamboo_sapling": ["stage"],
        "sapling": ["stage"],
        "mangrove_propagule": ["stage"],
        "leaves": ["check_decay", "distance", "persistent"],
        "flower_pot": ["update"],
        "door": ["powered"],
        "trapdoor": ["powered"],
        "fence_gate": ["powered"],
        "button": ["powered"],
        "observer": ["powered"],
        "lectern": ["powered"],
        "tripwire": ["powered"],
        "tripwire_hook": ["powered"],
        "lightning_rod": ["powered"],
        "waxed_copper_bulb": ["powered"],
        "waxed_exposed_copper_bulb": ["powered"],
        "waxed_weathered_copper_bulb": ["powered"],
        "waxed_oxidized_copper_bulb": ["powered"],
        "note_block": ["instrument", "note", "powered"],
        "bell": ["powered", "toggle"],
        "head": ["powered", "no_drop"],
        "wall_head": ["powered", "no_drop"],
        "pressure_plate": ["powered"],
        "light_weighted_pressure_plate": ["power"],
        "heavy_weighted_pressure_plate": ["power"],
        "daylight_detector": ["power"],
        "target": ["power"],
        "sculk_sensor": ["power", "sculk_sensor_phase"],
        "calibrated_sculk_sensor": ["power", "sculk_sensor_phase"],
        "dispenser": ["triggered"],
        "dropper": ["triggered"],
        "hopper": ["enabled"],
        "fire": ["age"],
        "soul_fire": ["age"],
        "barrel": ["open"],
        "tnt": ["unstable", "underwater"],
        "scaffolding": ["bottom", "distance", "stability_checked"],
        "jukebox": ["has_record"],
        "bed": ["occupied"],
    }

    def __init__(self, mapper, version_translator):
        self._mapper = mapper
        self._version_translator = version_translator
        import logging

        logging.getLogger("PyMCTranslate").setLevel(logging.WARNING)
        from amulet import Block  # noqa: F401
        from amulet_nbt import StringTag  # noqa: F401

        self._Block = Block
        self._StringTag = StringTag

    def _clean_block(self, universal_block):
        base_name = universal_block.base_name
        props = dict(universal_block.properties or {})
        for suffix, keys in self.BLOCK_PROPERTIES_TO_REMOVE.items():
            if base_name.endswith(suffix) or base_name == suffix:
                for k in keys:
                    props.pop(k, None)
        if props != (universal_block.properties or {}):
            return self._Block(universal_block.namespace, universal_block.base_name, props)
        return universal_block

    def versioned_str_to_universal_str(self, versioned_block_str: str) -> str:
        versioned = self._Block.from_string_blockstate(versioned_block_str)
        universal, _, _ = self._version_translator.block.to_universal(versioned)
        universal = self._clean_block(universal)
        return universal.blockstate

    def versioned_str_to_token(
        self,
        versioned_block_str: str,
        *,
        oov_policy: str = "unused_or_air",
    ) -> TokenizeResult:
        universal_str = self.versioned_str_to_universal_str(versioned_block_str)
        try:
            token = self._mapper.get_token(universal_str)
            return TokenizeResult(token=int(token), universal_block_str=universal_str)
        except Exception:
            if oov_policy == "error":
                raise TokenizeError(f"词表外方块: {versioned_block_str} -> {universal_str}")
            if oov_policy == "air":
                return TokenizeResult(token=1, universal_block_str="universal_minecraft:air")
            if oov_policy == "unused_or_air":
                unused = self._mapper.find_unused_token()
                if unused is not None and unused > 1:
                    return TokenizeResult(token=int(unused), universal_block_str=universal_str)
                return TokenizeResult(token=1, universal_block_str="universal_minecraft:air")
            raise TokenizeError(f"未知 oov_policy: {oov_policy}")

