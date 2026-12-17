# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""NFIX v1: the canonical binary fixture format shared by Python and Node.

One record per fixture, little-endian, self-describing and columnar:

    magic       4 bytes  b"NFIX"
    version     u16      1
    endianness  u8       1 = little-endian (the only value written today)
    reserved    u8       0
    input_count u16
    output_count u16
    op_id       u32      index into OPS
    params_len  u32
    params      UTF-8 JSON object (op names, windows, bools - never values)

then ``input_count + output_count`` columns, each:

    name        u16 length + UTF-8
    dtype       u8 code (DTYPE_CODES)
    rows        u32
    has_valid   u8, then ``rows`` bytes (0/1) when 1
    payload     rows * width little-endian bytes (width by dtype)
    text only:  u32 dictionary entries, each u16 length + UTF-8

Values are exact: int64 is eight bytes, every float is its IEEE bit
pattern. NULL lives in the validity sidecar, never as a NaN sentinel.

This module is the Python side. ``nfix-reader.mjs`` is the Node side and
reads the same bytes; the manifest ``nfix/manifest.json`` describes each
file. Regeneration is explicit (`python gen_nfix.py`), never automatic.
"""
import json
import struct
from pathlib import Path

MAGIC = b"NFIX"
VERSION = 1
ENDIAN_LITTLE = 1

DTYPE_CODES = {
    "int32": 0,
    "int64": 1,
    "float32": 2,
    "float64": 3,
    "bool": 4,
    "text": 5,
    "timestamp": 6,
}
CODE_DTYPES = {v: k for k, v in DTYPE_CODES.items()}

#: value width in bytes (text payload is int32 dictionary codes)
WIDTH = {"int32": 4, "int64": 8, "float32": 4, "float64": 8, "bool": 1,
         "text": 4, "timestamp": 8}

OPS = [
    "identity",
    "map_scalar",
    "map_array",
    "compare_scalar",
    "compare_array",
    "mask",
    "where",
    "filter",
    "gather",
    "sort",
    "cumsum",
    "shift",
    "slice",
    "reduce",
    "group",
    "join",
    "lookup",
    "rolling",
    "text",
    "unique",
    "isin",
    "is_null",
    "cast",
    "datetime",
]


class Column:
    """One logical column: values, validity sidecar, optional dictionary."""

    def __init__(self, name, dtype, values, validity=None, dictionary=None):
        if dtype not in DTYPE_CODES:
            raise ValueError(f"NFIX: unknown dtype {dtype!r}")
        self.name = name
        self.dtype = dtype
        self.values = list(values)
        self.validity = None if validity is None else [1 if v else 0 for v in validity]
        self.dictionary = None if dictionary is None else list(dictionary)
        if self.validity is not None and len(self.validity) != len(self.values):
            raise ValueError(f"NFIX: {name}: validity length mismatch")
        if dtype == "text" and self.dictionary is None:
            raise ValueError(f"NFIX: text column {name} needs a dictionary")

    @property
    def rows(self):
        return len(self.values)

    def __eq__(self, other):
        return (isinstance(other, Column) and self.name == other.name
                and self.dtype == other.dtype
                and _same_values(self.dtype, self.values, other.values)
                and self.validity == other.validity
                and self.dictionary == other.dictionary)


def _same_values(dtype, a, b):
    if len(a) != len(b):
        return False
    for x, y in zip(a, b):
        if dtype in ("float32", "float64"):
            if x != x and y != y:  # both NaN
                continue
            if x == 0.0 and y == 0.0:
                if struct.pack("<d", x) != struct.pack("<d", y):
                    return False
                continue
            if x != y:
                return False
        elif x != y:
            return False
    return True


def _pack_payload(col):
    d = col.dtype
    vals = col.values
    if d == "int32" or d == "text":
        return struct.pack(f"<{len(vals)}i", *vals)
    if d == "int64" or d == "timestamp":
        return struct.pack(f"<{len(vals)}q", *vals)
    if d == "float32":
        return struct.pack(f"<{len(vals)}f", *vals)
    if d == "float64":
        return struct.pack(f"<{len(vals)}d", *vals)
    return bytes(1 if v else 0 for v in vals)  # bool


def _unpack_payload(dtype, rows, raw):
    if dtype in ("int32", "text"):
        return list(struct.unpack(f"<{rows}i", raw))
    if dtype == "int64" or dtype == "timestamp":
        return list(struct.unpack(f"<{rows}q", raw))
    if dtype == "float32":
        return list(struct.unpack(f"<{rows}f", raw))
    if dtype == "float64":
        return list(struct.unpack(f"<{rows}d", raw))
    return [bool(b) for b in raw]


def _u8(buf, at):
    return buf[at], at + 1


def _u16(buf, at):
    (v,) = struct.unpack_from("<H", buf, at)
    return v, at + 2


def _u32(buf, at):
    (v,) = struct.unpack_from("<I", buf, at)
    return v, at + 4


def _str16(buf, at):
    n, at = _u16(buf, at)
    return buf[at:at + n].decode("utf-8"), at + n


#: JSON has no int64: integers beyond 2^53-1 are carried as {"i64": "..."}.
SAFE_INT = 2 ** 53 - 1


def encode_params(params):
    """Params -> JSON-safe, exact: big integers become {"i64": "<digits>"}."""
    def enc(v):
        if isinstance(v, bool):
            return v
        if isinstance(v, int) and abs(v) > SAFE_INT:
            return {"i64": str(v)}
        if isinstance(v, list):
            return [enc(x) for x in v]
        if isinstance(v, dict):
            return {k: enc(x) for k, x in v.items()}
        return v
    return enc(params)


def decode_params(params):
    """Inverse of encode_params: {"i64": "..."} back to an exact Python int."""
    def dec(v):
        if isinstance(v, list):
            return [dec(x) for x in v]
        if isinstance(v, dict):
            if set(v) == {"i64"}:
                return int(v["i64"])
            return {k: dec(x) for k, x in v.items()}
        return v
    return dec(params)


def write_record(path, op_id, params, inputs, outputs):
    """Serialize one fixture. `inputs`/`outputs` are lists of Column."""
    if not (0 <= op_id < len(OPS)):
        raise ValueError(f"NFIX: op id {op_id} out of range")
    out = bytearray()
    out += MAGIC
    out += struct.pack("<HBBHHI", VERSION, ENDIAN_LITTLE, 0,
                       len(inputs), len(outputs), op_id)
    pjson = json.dumps(encode_params(params), sort_keys=True,
                       separators=(",", ":")).encode()
    out += struct.pack("<I", len(pjson)) + pjson
    for col in list(inputs) + list(outputs):
        name = col.name.encode()
        out += struct.pack("<H", len(name)) + name
        out += struct.pack("<B I", DTYPE_CODES[col.dtype], col.rows)
        if col.validity is None:
            out += b"\x00"
        else:
            out += b"\x01" + bytes(col.validity)
        out += _pack_payload(col)
        if col.dtype == "text":
            out += struct.pack("<I", len(col.dictionary))
            for entry in col.dictionary:
                e = entry.encode()
                out += struct.pack("<H", len(e)) + e
    Path(path).write_bytes(bytes(out))


def read_record(path):
    """Parse one fixture -> {op, params, inputs, outputs} (Columns)."""
    buf = Path(path).read_bytes()
    if buf[:4] != MAGIC:
        raise ValueError(f"NFIX: bad magic in {path}")
    at = 4
    version, at = _u16(buf, at)
    if version != VERSION:
        raise ValueError(f"NFIX: unsupported version {version}")
    endian, at = _u8(buf, at)
    if endian != ENDIAN_LITTLE:
        raise ValueError("NFIX: only little-endian is defined")
    _reserved, at = _u8(buf, at)
    n_in, at = _u16(buf, at)
    n_out, at = _u16(buf, at)
    op_id, at = _u32(buf, at)
    plen, at = _u32(buf, at)
    params = decode_params(json.loads(buf[at:at + plen].decode()))
    at += plen

    def column():
        nonlocal at
        name, at = _str16(buf, at)
        code, at = _u8(buf, at)
        dtype = CODE_DTYPES[code]
        rows, at = _u32(buf, at)
        has_valid, at = _u8(buf, at)
        validity = None
        if has_valid:
            validity = list(buf[at:at + rows])
            at += rows
        width = WIDTH[dtype]
        values = _unpack_payload(dtype, rows, buf[at:at + rows * width])
        at += rows * width
        dictionary = None
        if dtype == "text":
            n, at = _u32(buf, at)
            dictionary = []
            for _ in range(n):
                entry, at = _str16(buf, at)
                dictionary.append(entry)
        return Column(name, dtype, values, validity, dictionary)

    inputs = [column() for _ in range(n_in)]
    outputs = [column() for _ in range(n_out)]
    if at != len(buf):
        raise ValueError(f"NFIX: {len(buf) - at} trailing bytes in {path}")
    return {"op": OPS[op_id], "params": params, "inputs": inputs,
            "outputs": outputs}
