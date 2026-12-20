# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""Explicit logical and physical types of NFS v1 (a closed, named registry).

Two levels are kept apart on purpose:

* **physical** -- the bytes on disk: fixed-width little-endian integers,
  IEEE-754 floats, a validity/boolean bitmap, UTF-8 offsets+bytes, or a
  dictionary of codes plus values.
* **logical** -- what the bytes mean to NumFast: ``int32``, ``float64``,
  ``text`` (dictionary codes + UTF-8 sidecar), ``timestamp`` (int64 plus an
  exact unit and timezone), ``tensor`` (a dense array plus its shape).

A file never stores a pointer, a native ``npy`` header, a Python object or a
Rust/Python layout -- only these names and plain buffers. Unknown names are
kept opaque at open time so a newer writer's unread columns do not stop an
older reader from selecting the columns it does understand.
"""

import sys
from collections.abc import Mapping

import numpy as np

from .format import fail

#: Fixed-width physical types and their little-endian storage dtype.
FIXED_TYPES = {
    "int8": np.dtype("i1"),
    "int16": np.dtype("<i2"),
    "int32": np.dtype("<i4"),
    "int64": np.dtype("<i8"),
    "uint8": np.dtype("u1"),
    "uint16": np.dtype("<u2"),
    "uint32": np.dtype("<u4"),
    "uint64": np.dtype("<u8"),
    "float16": np.dtype("<f2"),
    "float32": np.dtype("<f4"),
    "float64": np.dtype("<f8"),
}

#: Variable-length physical types (offsets page + bytes page).
VAR_TYPES = ("utf8", "binary")

#: Types whose data page is a bitmap rather than a fixed-width buffer.
BITMAP_TYPES = ("bool",)

#: Composite/semantic physical kinds.
SPECIAL_TYPES = ("null", "dictionary", "timestamp", "date32", "time64",
                 "tensor")

KNOWN_TYPES = (tuple(FIXED_TYPES) + VAR_TYPES + BITMAP_TYPES
               + SPECIAL_TYPES)

LOGICAL_TYPES = ("int8", "int16", "int32", "int64", "uint8", "uint16",
                 "uint32", "uint64", "float16", "float32", "float64", "bool",
                 "text", "binary", "timestamp", "date32", "time64", "tensor",
                 "null")

TIME_UNITS = ("s", "ms", "us", "ns")
#: Exact multiplier from a unit to nanoseconds (only for conversion checks).
_UNIT_NS = {"s": 1_000_000_000, "ms": 1_000_000, "us": 1_000, "ns": 1}


def is_known_type(name):
    return name in KNOWN_TYPES


def storage_dtype(physical):
    """Little-endian storage dtype for a fixed-width physical type."""
    try:
        return FIXED_TYPES[physical]
    except KeyError:
        raise fail(f"nfs: '{physical}' is not a fixed-width physical type",
                   fix=f"use one of {sorted(FIXED_TYPES)}") from None


def native_dtype(physical):
    """Native-endian dtype for the host (no byteswap cost on little-endian)."""
    return np.dtype(storage_dtype(physical).str).newbyteorder("=")


def itemsize(physical):
    return int(storage_dtype(physical).itemsize)


def to_native(arr, physical):
    """Little-endian storage array -> native array (a view on x86).

    On a big-endian host numpy byteswaps into a new array; on every host the
    interpretation is the same, which is the point of the explicit dtype.
    """
    arr = np.asarray(arr)
    dt = storage_dtype(physical)
    if arr.dtype == dt:
        if sys.byteorder == "little":
            return arr
        return arr.astype(native_dtype(physical))
    if arr.dtype == native_dtype(physical):
        if sys.byteorder == "little":
            return arr
        return arr.astype(dt).astype(native_dtype(physical))
    raise fail(f"nfs: array dtype {arr.dtype} does not match physical "
               f"'{physical}' ({dt})")


def le_view(arr, physical):
    """C-contiguous little-endian view/bytes of a native array.

    Zero-copy on little-endian hosts when the input is already contiguous;
    a byteswap copy only where the host differs from the file.
    """
    a = np.ascontiguousarray(arr)
    dt = storage_dtype(physical)
    if a.dtype == dt:
        return memoryview(a)
    if a.dtype == native_dtype(physical):
        if sys.byteorder == "little":
            return memoryview(a)
        return memoryview(np.ascontiguousarray(a.astype(dt)))
    raise fail(f"nfs: cannot store dtype {a.dtype} as physical '{physical}'")


def normalize_column(col, strict=True):
    """Validate one schema entry and fill the documented defaults.

    ``strict=False`` keeps an unknown type opaque (forward compatibility at
    open time); reading that column later raises a named error instead.
    """
    if not isinstance(col, dict):
        raise fail(f"nfs: schema column must be an object, got "
                   f"{type(col).__name__}")
    name = col.get("name")
    if not isinstance(name, str) or not name:
        raise fail("nfs: schema column needs a non-empty string name")
    logical = col.get("logical")
    if not isinstance(logical, str) or not logical:
        raise fail(f"nfs: column '{name}' needs a logical type")
    out = dict(col)
    out["name"] = name
    out["logical"] = logical
    out.setdefault("nullable", True)
    md = out.setdefault("metadata", {})
    if md is None:
        md = out["metadata"] = {}
    if not isinstance(md, Mapping):
        raise fail(f"nfs: column '{name}' metadata must be an object, got "
                   f"{type(md).__name__}")
    physical = col.get("physical")
    if logical in FIXED_TYPES or logical in BITMAP_TYPES:
        physical = physical or logical
        if physical != logical:
            raise fail(f"nfs: column '{name}' logical {logical} needs "
                       f"physical {logical}, got {physical}")
    elif logical == "text":
        physical = physical or "dictionary"
        if physical not in ("dictionary", "utf8"):
            raise fail(f"nfs: text column '{name}' physical must be "
                       f"dictionary or utf8, got {physical}")
        if physical == "dictionary":
            out.setdefault("value_type", "utf8")
            out.setdefault("code_type", "int32")
            if out["value_type"] not in ("utf8", "binary", "int64"):
                raise fail(f"nfs: text column '{name}' value_type "
                           f"{out['value_type']!r} is not supported")
            if out["code_type"] not in ("int32", "int64"):
                raise fail(f"nfs: text column '{name}' code_type must be "
                           f"int32 or int64")
        else:
            out.setdefault("offset_width", 4)
            if out["offset_width"] not in (4, 8):
                raise fail(f"nfs: text column '{name}' offset_width must "
                           f"be 4 or 8")
    elif logical == "binary":
        physical = physical or "binary"
        if physical != "binary":
            raise fail(f"nfs: binary column '{name}' needs physical binary")
        out.setdefault("offset_width", 4)
        if out["offset_width"] not in (4, 8):
            raise fail(f"nfs: binary column '{name}' offset_width must be "
                       f"4 or 8, got {out['offset_width']!r}")
    elif logical == "timestamp":
        physical = physical or "int64"
        if physical != "int64":
            raise fail(f"nfs: timestamp column '{name}' needs int64")
        unit = out.setdefault("unit", "us")
        if unit not in TIME_UNITS:
            raise fail(f"nfs: timestamp column '{name}' unit {unit!r} is "
                       f"not one of {TIME_UNITS}")
        out.setdefault("timezone", None)
        if out["timezone"] is not None and not isinstance(out["timezone"], str):
            raise fail(f"nfs: timestamp column '{name}' timezone must be a "
                       f"string or null")
    elif logical in ("date32", "time64"):
        physical = physical or ("int32" if logical == "date32" else "int64")
        if physical not in FIXED_TYPES:
            raise fail(f"nfs: {logical} column '{name}' needs an integer "
                       f"physical type")
        if logical == "time64":
            unit = out.setdefault("unit", "us")
            if unit not in TIME_UNITS:
                raise fail(f"nfs: time64 column '{name}' unit {unit!r} is "
                           f"not one of {TIME_UNITS}")
    elif logical == "tensor":
        physical = physical or col.get("value_type")
        if physical is None:
            raise fail(f"nfs: tensor column '{name}' needs a physical type")
        shape = out.get("shape")
        if (not isinstance(shape, list)
                or any(not isinstance(d, int) or isinstance(d, bool) or d < 0
                       for d in shape)):
            raise fail(f"nfs: tensor column '{name}' needs shape as a list "
                       f"of non-negative ints, got {shape!r}")
    elif logical == "null":
        physical = physical or "null"
        if physical != "null":
            raise fail(f"nfs: null column '{name}' needs physical null")
    else:
        if strict:
            raise fail(f"nfs: column '{name}' has unknown logical type "
                       f"{logical!r}",
                       fix=f"known logical types: {', '.join(LOGICAL_TYPES)}")
        physical = physical or logical
    out["physical"] = physical
    if physical not in KNOWN_TYPES and strict:
        raise fail(f"nfs: column '{name}' has unknown physical type "
                   f"{physical!r}",
                   fix=f"known physical types: {', '.join(KNOWN_TYPES)}")
    return out


def column_value_dtype(col):
    """numpy dtype the reader returns for a column's values (None for text)."""
    logical = col["logical"]
    if logical == "text":
        if col.get("physical") == "dictionary":
            return native_dtype(col.get("code_type", "int32"))
        return None  # a list of str is returned
    if logical == "binary":
        return None
    if logical == "timestamp":
        return np.dtype("int64")
    if logical == "bool":
        return np.dtype("bool")
    if logical == "tensor":
        return native_dtype(col["physical"])
    if logical in FIXED_TYPES:
        return native_dtype(logical)
    return None


def describe(col):
    """Short human-readable type, used in errors and metadata."""
    if col["logical"] == "text":
        return f"text[{col.get('physical')}]"
    if col["logical"] == "timestamp":
        return f"timestamp[{col.get('unit')}]"
    if col["logical"] == "tensor":
        return f"tensor[{col.get('physical')}{col.get('shape')}]"
    return str(col["logical"])
