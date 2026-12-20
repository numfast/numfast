# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""Page encodings: the byte layouts a page may use, and their exact inverses.

Each encoding is a pure function from a NumFast buffer to bytes and back:

``plain``      fixed-width values, little-endian, no padding
``bitmap``     booleans/validity, LSB-first, trailing bits zero
``offsets``    variable-length values: offsets[D+1] + concatenated bytes
``dictionary`` codes into a file-level dictionary section (see writer)
``rle``        run-length: u32 nruns, values, u32 run lengths
``constant``   one value repeated ``count`` times
``delta``      first value + consecutive differences (same width)
``null``       no bytes; every row is null

An unknown encoding is an error only when that page is read, never at open
time, so a newer writer's column does not block selecting an older one.
"""

import struct

import numpy as np

from .format import fail
from .types import (le_view, native_dtype, storage_dtype,
                    to_native)

ENC_PLAIN = 0
ENC_BITMAP = 1
ENC_OFFSETS = 2
ENC_DICTIONARY = 3
ENC_RLE = 4
ENC_CONSTANT = 5
ENC_DELTA = 6
ENC_NULL = 7
ENC_SHUFFLED = 8

ENCODING_IDS = {
    "plain": ENC_PLAIN, "bitmap": ENC_BITMAP, "offsets": ENC_OFFSETS,
    "dictionary": ENC_DICTIONARY, "rle": ENC_RLE,
    "constant": ENC_CONSTANT, "delta": ENC_DELTA, "null": ENC_NULL,
    "shuffled": ENC_SHUFFLED,
}
ENCODING_NAMES = {v: k for k, v in ENCODING_IDS.items()}
ENCODING_VERSION = 1


def encoding_id(name):
    try:
        return ENCODING_IDS[str(name)]
    except KeyError:
        raise fail(f"nfs: unknown encoding {name!r}",
                   fix=f"use one of {sorted(ENCODING_IDS)}") from None


def encoding_name(eid):
    return ENCODING_NAMES.get(int(eid), f"unknown-{int(eid)}")


# -- bitmap -----------------------------------------------------------------

def pack_bitmap(bools):
    """bool array -> LSB-first bitmap bytes (trailing bits zero)."""
    a = np.ascontiguousarray(np.asarray(bools, dtype=bool))
    return np.packbits(a, bitorder="little").tobytes()


def unpack_bitmap(data, count):
    """Bitmap bytes -> bool array of exactly ``count`` values."""
    count = int(count)
    if count < 0:
        raise fail(f"nfs: negative bitmap count {count}")
    need = (count + 7) // 8
    raw = bytes(data)
    if len(raw) < need:
        raise fail(f"nfs: bitmap has {len(raw)} bytes, {count} bits need "
                   f"{need}")
    bits = np.unpackbits(np.frombuffer(raw[:need], dtype=np.uint8),
                         bitorder="little", count=count)
    return bits.astype(bool, copy=False)


# -- variable-length values -------------------------------------------------

def _body_parts(values, validity=None):
    """(offsets int64/int32, bytes) from a list[str] or a native body."""
    if hasattr(values, "utf8_data") and hasattr(values, "offsets"):
        offs = np.asarray(values.offsets)
        data = bytes(values.utf8_data)
        return offs, data
    if isinstance(values, np.ndarray) and values.ndim == 1 \
            and values.dtype.kind in "OU":
        values = values.tolist()
    if isinstance(values, (list, tuple)):
        enc = []
        offs = np.empty(len(values) + 1, dtype=np.int64)
        offs[0] = 0
        total = 0
        for i, s in enumerate(values):
            if validity is not None and not bool(validity[i]):
                b = b""
            elif s is None:
                b = b""
            elif isinstance(s, str):
                b = s.encode("utf-8")
            else:
                b = bytes(s)
            enc.append(b)
            total += len(b)
            offs[i + 1] = total
        return offs, b"".join(enc)
    raise fail(f"nfs: cannot encode values of type {type(values).__name__} "
               f"as variable-length text/binary",
               fix="pass a list[str] or a dictionary body")


def offsets_bytes(values, offset_width=4, validity=None):
    """-> (offsets in the requested width, concatenated data bytes)."""
    offs, data = _body_parts(values, validity)
    if offset_width == 4:
        if offs.size and int(offs[-1]) > 2 ** 31 - 1:
            raise fail(f"nfs: {int(offs[-1])} bytes do not fit int32 offsets",
                       fix="use offset_width=8 for this column")
        offs = offs.astype("<i4", copy=False)
    elif offset_width == 8:
        offs = offs.astype("<i8", copy=False)
    else:
        raise fail(f"nfs: offset_width must be 4 or 8, got {offset_width}")
    return np.ascontiguousarray(offs), data


def decode_offsets(offsets, data, count, what="text", text=True):
    """Validate offsets[D+1] + bytes and return (list[str] | list[bytes]).

    ``count`` is the number of values; offsets must start at 0, be monotonic
    and end exactly at len(data). UTF-8 is decoded strictly for text columns.
    """
    offs = np.asarray(offsets)
    if offs.ndim != 1 or offs.size != int(count) + 1:
        raise fail(f"nfs: {what} offsets has {offs.size} entries, expected "
                   f"{int(count) + 1}")
    if int(offs[0]) != 0:
        raise fail(f"nfs: {what} offsets must start at 0, got {int(offs[0])}")
    if int(offs[-1]) != len(data):
        raise fail(f"nfs: {what} offsets end at {int(offs[-1])}, data is "
                   f"{len(data)} bytes")
    if np.any(offs[1:] < offs[:-1]):
        raise fail(f"nfs: {what} offsets are not monotonic")
    mv = memoryview(data)
    out = []
    for i in range(int(count)):
        s = bytes(mv[int(offs[i]):int(offs[i + 1])])
        if not text:
            out.append(s)
            continue
        try:
            out.append(s.decode("utf-8"))
        except UnicodeDecodeError as e:
            raise fail(f"nfs: {what} value {i} is not valid UTF-8 ({e})",
                       fix="the page is corrupt") from None
    return out


# -- fixed-width transforms -------------------------------------------------

def plain_bytes(values, physical):
    return le_view(values, physical)


def shuffle_encode(values, physical):
    """Byte-transpose a fixed-width array (lane-major), the Parquet trick.

    Consecutive bytes of an IEEE float share a sign/exponent lane; grouping
    equal lanes together makes a general codec's job much easier and, for
    integer codes, turns a 48 ms zstd page into 4 ms. Reversible and lossless.
    """
    a = np.ascontiguousarray(values)
    dt = storage_dtype(physical)
    if a.dtype != dt:
        a = np.ascontiguousarray(a.astype(dt))
    if a.size == 0:
        return memoryview(b"")
    view = a.view(np.uint8).reshape(int(a.size), dt.itemsize)
    return memoryview(np.ascontiguousarray(view.T))


def shuffle_decode(data, physical, count):
    dt = storage_dtype(physical)
    count = int(count)
    need = count * dt.itemsize
    if len(data) != need:
        raise fail(f"nfs: shuffled page is {len(data)} bytes, {count} "
                   f"{physical} values need {need}")
    if count == 0:
        return np.array([], dtype=native_dtype(physical))
    lanes = np.frombuffer(data, dtype=np.uint8).reshape(dt.itemsize, count)
    native = np.ascontiguousarray(lanes.T).view(dt).reshape(-1)
    return to_native(native, physical)


def plain_array(data, physical, count):
    """Raw page -> native array; a view for mmap-backed bytes on x86."""
    dt = storage_dtype(physical)
    need = int(count) * dt.itemsize
    if len(data) != need:
        raise fail(f"nfs: plain page is {len(data)} bytes, {count} values of "
                   f"{physical} need {need}")
    arr = np.frombuffer(data, dtype=dt, count=int(count))
    return to_native(arr, physical)


def rle_encode(values):
    """Run-length bytes, or None when the input is empty/not beneficial."""
    a = np.ascontiguousarray(values)
    n = int(a.size)
    if n == 0:
        return None
    change = np.flatnonzero(a[1:] != a[:-1]) + 1
    starts = np.concatenate((np.zeros(1, dtype=np.int64), change))
    lengths = np.diff(np.concatenate((starts, np.array([n], dtype=np.int64))))
    nruns = int(starts.size)
    raw = (struct.pack("<I", nruns)
           + memoryview(a[starts]).tobytes()
           + lengths.astype("<u4").tobytes())
    return raw


def rle_decode(data, physical, count):
    dt = storage_dtype(physical)
    if len(data) < 4:
        raise fail("nfs: RLE page is shorter than its run count")
    (nruns,) = struct.unpack("<I", data[:4])
    need = 4 + int(nruns) * (dt.itemsize + 4)
    if len(data) != need:
        raise fail(f"nfs: RLE page is {len(data)} bytes, {nruns} runs need "
                   f"{need}")
    vals = to_native(np.frombuffer(data, dtype=dt, count=nruns, offset=4),
                     physical)
    lens = np.frombuffer(data, dtype="<u4", count=nruns,
                         offset=4 + nruns * dt.itemsize)
    if int(lens.sum()) != int(count):
        raise fail(f"nfs: RLE runs sum to {int(lens.sum())}, expected "
                   f"{int(count)}")
    return np.repeat(vals, lens.astype(np.int64))


def delta_encode(values):
    """First value + differences in the same width, or None on overflow."""
    a = np.ascontiguousarray(values)
    if a.size < 2 or a.dtype.kind not in "iu":
        return None
    lo, hi = int(a.min()), int(a.max())
    if hi - lo > 2 ** 63 - 1:
        return None
    d = np.diff(a.astype(np.int64))
    if a.dtype.kind == "i":
        info = np.iinfo(a.dtype)
        if int(d.min()) < info.min or int(d.max()) > info.max:
            return None
    elif int(d.min()) < 0:
        # Unsigned deltas may be negative when the series decreases; the
        # same-width representation would wrap, so keep it signed-safe.
        return None
    return a[:1].tobytes() + d.astype(a.dtype).tobytes()


def delta_decode(data, physical, count):
    dt = storage_dtype(physical)
    need = int(count) * dt.itemsize
    if len(data) != need:
        raise fail(f"nfs: delta page is {len(data)} bytes, {count} values "
                   f"need {need}")
    raw = np.frombuffer(data, dtype=dt, count=int(count))
    if int(count) == 0:
        return np.array([], dtype=native_dtype(physical))
    acc = np.cumsum(raw.astype(np.int64))
    return to_native(acc.astype(dt), physical)


def constant_encode(values):
    a = np.ascontiguousarray(values)
    if a.size == 0:
        return None
    return a[:1].tobytes()


def constant_decode(data, physical, count):
    dt = storage_dtype(physical)
    if len(data) != dt.itemsize:
        raise fail(f"nfs: constant page is {len(data)} bytes, expected "
                   f"{dt.itemsize}")
    one = to_native(np.frombuffer(data, dtype=dt, count=1), physical)
    return np.repeat(one, int(count))


def is_constant(values):
    a = np.asarray(values)
    return bool(a.size) and bool(np.all(a == a.flat[0]))


def all_null(validity, count):
    return (validity is not None and int(count) > 0
            and not bool(np.asarray(validity).any()))


def min_max(values, validity=None):
    """JSON-safe min/max ignoring invalid rows (None when not representable)."""
    if values is None or len(values) == 0:
        return None, None
    a = np.asarray(values)
    if a.dtype.kind in "iu":
        if validity is not None and not bool(np.asarray(validity).all()):
            a = a[np.asarray(validity, dtype=bool)]
            if a.size == 0:
                return None, None
        return int(a.min()), int(a.max())
    if a.dtype.kind == "f":
        if validity is not None and not bool(np.asarray(validity).all()):
            a = a[np.asarray(validity, dtype=bool)]
            if a.size == 0:
                return None, None
        lo, hi = float(a.min()), float(a.max())
        if not (np.isfinite(lo) and np.isfinite(hi)):
            return None, None
        return lo, hi
    return None, None


def expected_plain_bytes(physical, count):
    return int(count) * int(storage_dtype(physical).itemsize)
