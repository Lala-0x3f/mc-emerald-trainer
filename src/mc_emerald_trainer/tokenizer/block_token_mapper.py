from __future__ import annotations

from dataclasses import dataclass


class MappingError(KeyError):
    pass


@dataclass(frozen=True)
class DictBlockTokenMapper:
    """
    只读 token 映射器（复用官方模型 mapping）。
    """

    block_str_to_token: dict[str, int]
    num_classes: int | None = None

    def __post_init__(self) -> None:
        reverse: dict[int, str] = {}
        for k, v in self.block_str_to_token.items():
            reverse[int(v)] = k
        object.__setattr__(self, "_token_to_block_str", reverse)

    def get_token(self, universal_block_str: str) -> int:
        if universal_block_str not in self.block_str_to_token:
            raise MappingError(universal_block_str)
        return int(self.block_str_to_token[universal_block_str])

    def token_to_block_str(self, token: int) -> str:
        if int(token) not in self._token_to_block_str:
            raise MappingError(str(token))
        return self._token_to_block_str[int(token)]

    def find_unused_token(self) -> int | None:
        used = set(int(x) for x in self.block_str_to_token.values())
        upper = self.num_classes if self.num_classes is not None else (max(used) + 1 + 1024)
        for t in range(0, int(upper)):
            if t not in used:
                return t
        return None

