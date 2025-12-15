from __future__ import annotations

import dataclasses
import io
import struct
from typing import Any


class NbtError(ValueError):
    pass


class _Reader:
    def __init__(self, buf: io.BufferedIOBase):
        self._buf = buf

    def read_exact(self, n: int) -> bytes:
        data = self._buf.read(n)
        if data is None or len(data) != n:
            raise NbtError(f"读取失败：需要 {n} 字节，实际 {0 if data is None else len(data)} 字节")
        return data

    def read_u8(self) -> int:
        return self.read_exact(1)[0]

    def read_i8(self) -> int:
        return struct.unpack(">b", self.read_exact(1))[0]

    def read_i16(self) -> int:
        return struct.unpack(">h", self.read_exact(2))[0]

    def read_i32(self) -> int:
        return struct.unpack(">i", self.read_exact(4))[0]

    def read_i64(self) -> int:
        return struct.unpack(">q", self.read_exact(8))[0]

    def read_f32(self) -> float:
        return struct.unpack(">f", self.read_exact(4))[0]

    def read_f64(self) -> float:
        return struct.unpack(">d", self.read_exact(8))[0]

    def read_string(self) -> str:
        n = self.read_i16()
        if n < 0:
            raise NbtError("字符串长度为负数")
        return self.read_exact(n).decode("utf-8")


TAG_END = 0
TAG_BYTE = 1
TAG_SHORT = 2
TAG_INT = 3
TAG_LONG = 4
TAG_FLOAT = 5
TAG_DOUBLE = 6
TAG_BYTE_ARRAY = 7
TAG_STRING = 8
TAG_LIST = 9
TAG_COMPOUND = 10
TAG_INT_ARRAY = 11
TAG_LONG_ARRAY = 12


@dataclasses.dataclass(frozen=True)
class NbtRoot:
    name: str
    value: dict[str, Any]


def read_nbt_root_from_bytes(data: bytes) -> NbtRoot:
    return read_nbt_root(io.BytesIO(data))


def read_nbt_root(buf: io.BufferedIOBase) -> NbtRoot:
    reader = _Reader(buf)
    tag_type = reader.read_u8()
    if tag_type != TAG_COMPOUND:
        raise NbtError(f"不支持的根 tag 类型: {tag_type}（期望 compound=10）")
    name = reader.read_string()
    value = _read_compound_payload(reader)
    return NbtRoot(name=name, value=value)


def _read_payload(reader: _Reader, tag_type: int) -> Any:
    if tag_type == TAG_END:
        return None
    if tag_type == TAG_BYTE:
        return reader.read_i8()
    if tag_type == TAG_SHORT:
        return reader.read_i16()
    if tag_type == TAG_INT:
        return reader.read_i32()
    if tag_type == TAG_LONG:
        return reader.read_i64()
    if tag_type == TAG_FLOAT:
        return reader.read_f32()
    if tag_type == TAG_DOUBLE:
        return reader.read_f64()
    if tag_type == TAG_BYTE_ARRAY:
        length = reader.read_i32()
        if length < 0:
            raise NbtError("ByteArray 长度为负数")
        return reader.read_exact(length)
    if tag_type == TAG_STRING:
        return reader.read_string()
    if tag_type == TAG_LIST:
        child_type = reader.read_u8()
        length = reader.read_i32()
        if length < 0:
            raise NbtError("List 长度为负数")
        return [_read_payload(reader, child_type) for _ in range(length)]
    if tag_type == TAG_COMPOUND:
        return _read_compound_payload(reader)
    if tag_type == TAG_INT_ARRAY:
        length = reader.read_i32()
        if length < 0:
            raise NbtError("IntArray 长度为负数")
        return [reader.read_i32() for _ in range(length)]
    if tag_type == TAG_LONG_ARRAY:
        length = reader.read_i32()
        if length < 0:
            raise NbtError("LongArray 长度为负数")
        return [reader.read_i64() for _ in range(length)]
    raise NbtError(f"不支持的 tag 类型: {tag_type}")


def _read_compound_payload(reader: _Reader) -> dict[str, Any]:
    out: dict[str, Any] = {}
    while True:
        tag_type = reader.read_u8()
        if tag_type == TAG_END:
            break
        name = reader.read_string()
        out[name] = _read_payload(reader, tag_type)
    return out

