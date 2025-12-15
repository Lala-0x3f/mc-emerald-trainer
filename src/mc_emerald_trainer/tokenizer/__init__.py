"""
方块字符串 <-> token 的转换。
"""

from .block_token_converter import BlockTokenConverter, TokenizeResult
from .block_token_mapper import DictBlockTokenMapper, MappingError

__all__ = [
    "BlockTokenConverter",
    "DictBlockTokenMapper",
    "MappingError",
    "TokenizeResult",
]

