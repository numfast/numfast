# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""PyArrow adapter: pa.Table <-> Table, Array/ChunkedArray <-> Series.

Optional dependency: without pyarrow every entry raises a controlled
ImportError (pip install numfast[arrow]); the NumPy CPU path never needs it.
Arrow nulls -> validity sidecar; int64 narrows via check_int32_range (exact
int64 probe, never float64 round-trip); int64 logical stays int64 via
ir_series(dtype='int64') for int64-capable ops.
Timestamps/dates/null-type have no Series mapping yet -> explicit reject.
"""

import numpy as np

try:
    import pyarrow as pa
    import pyarrow.compute as pc
    _PA_ERR = None
except ImportError as e:
    pa = pc = None
    _PA_ERR = e

from .._lib.series import Series
from .._lib.table import Table
from .numpy import _text_series, _timestamp_series

# Slice-8 remap observability (diagnostics only, no public contract):
# counts ordered-dictionary remap hits vs legacy fallbacks in-process.
REMTRACE = {"remap_ok": 0, "remap_fallback": 0}


def _require_pa():
    if pa is None:
        raise ImportError(
            "from_arrow/to_arrow needs pyarrow: pip install numfast[arrow]. "
            "Without it the NumPy CPU path keeps working. "
            f"Import failed: {_PA_ERR}"
        ) from None


def _unpack_validity(buf, n):
    """Arrow validity bitmap → bool array (True=valid). Zero-copy where possible."""
    if buf is None:
        return np.ones(n, dtype=bool)
    raw = np.frombuffer(buf, dtype=np.uint8)
    bits = np.unpackbits(raw, bitorder='little')
    return np.ascontiguousarray(bits[:n].astype(bool))


def _zero_copy_data(combined):
    """Arrow combined Array → numpy data array with nulls zero-filled.

    Zero-copy buffer access for int32/int64/float32/float64/bool.
    Null positions are filled with 0 (semantic contract).
    """
    bufs = combined.buffers()
    n = len(combined)
    t = combined.type
    data_buf = bufs[1]
    if pa.types.is_int32(t):
        data = np.ascontiguousarray(np.frombuffer(data_buf, dtype=np.int32))
    elif pa.types.is_int64(t):
        raw = np.frombuffer(data_buf, dtype=np.int64)
        data = np.ascontiguousarray(raw.astype(np.int32))
    elif pa.types.is_float32(t):
        data = np.ascontiguousarray(np.frombuffer(data_buf, dtype=np.float32))
    elif pa.types.is_float64(t):
        data = np.ascontiguousarray(np.frombuffer(data_buf, dtype=np.float64))
    elif pa.types.is_boolean(t):
        raw = np.frombuffer(data_buf, dtype=np.uint8)
        data = np.ascontiguousarray(
            np.unpackbits(raw, bitorder='little')[:n].astype(bool))
    else:
        raise ValueError(f"_zero_copy_data: unsupported type {t}")
    # Zero-fill null positions (Arrow stores garbage there)
    valid = _unpack_validity(bufs[0], n)
    if not valid.all():
        data = data.copy()
        data[~valid] = 0
    return data


def _dict_remap_series(kernel, name, combined, validity):
    """Ordered string DictionaryArray -> text Series by code remap.

    Only called for dictionaries already in sorted order
    (``type.ordered``): the sort is then free and remapping codes is
    strictly cheaper than casting all rows to plain strings and
    re-deduplicating. Duplicate entries share a rank via the adjacent
    compaction below; rows pointing at a NULL dictionary entry become
    invalid. Result codes+sidecar are identical to the legacy
    cast+encode route (which compacts to referenced entries only).
    """
    dic = combined.dictionary
    n = len(combined)
    if len(dic) == 0:
        enc = {"codes": np.zeros(n, dtype=np.int32), "values": []}
        return _text_series(kernel, name, enc, n, validity=validity)
    if pa.types.is_large_string(dic.type):
        dic = dic.cast(pa.string())
    # Adjacent compaction over the already-sorted dictionary, vectorized:
    # duplicates are adjacent, NULLs (if any) sort to the end. (This was a
    # Python loop over dic.to_pylist(); the C++ adjacent-equal + cumsum
    # below is bit-identical and ~20x cheaper at D=2.6M.)
    dict_valid = ~dic.is_null().to_numpy(zero_copy_only=False)
    if len(dic) > 1:
        prev_eq = np.asarray(
            pc.equal(dic[1:], dic[:-1]).fill_null(False).to_numpy(
                zero_copy_only=False), dtype=bool)
        is_new = np.concatenate(([True], ~prev_eq)) & dict_valid
    else:
        is_new = dict_valid.copy()
    entry_rank = (np.cumsum(is_new, dtype=np.int64) - 1).astype(np.int32)
    entry_rank[~dict_valid] = -1
    # fill_null(0): a NULL index must not surface as NaN/object here;
    # validity masking below assigns those rows NULL.
    indices = np.asarray(
        combined.indices.fill_null(0).to_numpy(zero_copy_only=False),
        dtype=np.int64)
    clipped = np.clip(indices, 0, len(dic) - 1)
    codes = entry_rank[clipped].astype(np.int32)
    row_dict_valid = dict_valid[clipped]
    if validity is None:
        final_valid = np.ascontiguousarray(row_dict_valid)
    else:
        final_valid = np.ascontiguousarray(
            np.asarray(validity, dtype=bool) & row_dict_valid)
    codes[~final_valid] = 0
    n_uniq = int(is_new.sum())
    if n_uniq == 0:
        enc = {"codes": np.zeros(n, dtype=np.int32), "values": []}
        return _text_series(
            kernel, name, enc, n,
            validity=None if bool(final_valid.all()) else final_valid)
    # Compact to entries actually referenced by valid rows: the legacy
    # cast+encode route builds its dictionary from row values only, so
    # unused dictionary entries must not occupy ranks (bit-identical
    # codes+sidecar either way, placeholder code 0 preserved). Presence
    # via bincount over valid-row ranks (all in [0, n_uniq)).
    if bool(final_valid.any()):
        present = np.flatnonzero(
            np.bincount(codes[final_valid], minlength=n_uniq) > 0).astype(np.int32)
    else:
        present = np.empty(0, dtype=np.int32)
    compact_rank = np.zeros(n_uniq, dtype=np.int32)
    compact_rank[present] = np.arange(len(present), dtype=np.int32)
    codes = np.where(final_valid, compact_rank[codes], 0).astype(np.int32)
    # Body carrier from the compacted sorted-unique take (proven sorted
    # by construction above -- the assume_sorted_unique precondition).
    first_pos = np.flatnonzero(is_new)
    compacted = dic.take(pa.array(first_pos[present], type=pa.int32()))
    body = kernel.alias["dict_encode_arrow"](
        compacted, order="sorted", materialize_values=False,
        assume_sorted_unique=True)["dictionary"]
    enc = {"codes": np.ascontiguousarray(codes),
           "values": body, "dictionary": body}
    return _text_series(
        kernel, name, enc, n,
        validity=None if bool(final_valid.all()) else final_valid)


def _ingest_column(kernel, col, name):
    """pa ChunkedArray/Array -> Series (nulls -> validity, never sentinels)."""
    _require_pa()
    a = kernel.alias
    if isinstance(col, pa.Array):
        col = pa.chunked_array([col])
    if not isinstance(col, pa.ChunkedArray):
        raise ValueError(
            f"from_arrow: column '{name}' is {type(col).__name__}, not "
            "Array/ChunkedArray. Fix: pass pa.table/pa.array columns."
        )
    t = col.type
    # Combine chunks for zero-copy buffer access
    combined = col.combine_chunks()
    if pa.types.is_dictionary(t) and pa.types.is_int64(t.value_type):
        # V1 decode for numeric dictionaries (slice 9b, owner-approved):
        # take the values into a plain int64 column instead of casting
        # every row to string and re-encoding as text. NULL indices and
        # NULL dictionary entries both decode to NULL values (take
        # semantics), matching the cast route's row semantics; the
        # result then flows through the plain int64 branch below
        # (int32 narrowing when in range, int64 logical when not).
        combined = pc.take(combined.dictionary, combined.indices)
        t = combined.type
    # --- validity (shared: numeric + text paths) ---
    valid = _unpack_validity(combined.buffers()[0], len(combined))
    has_nulls = not valid.all()
    validity = None if not has_nulls else valid
    # --- timestamp path (S14 Block 3) ---
    if pa.types.is_timestamp(t):
        if t.tz is not None:
            raise ValueError(
                f"from_arrow: column '{name}' is tz-aware (timestamp with "
                f"tz={t.tz!r}). v1 has no timezone model: dropping the offset "
                "would change the instant. Fix: convert to naive UTC first.")
        raw = np.frombuffer(combined.buffers()[1], dtype=np.int64).copy()
        if has_nulls:
            raw[~valid] = 0  # Arrow stores garbage under nulls
        arr = raw.view(f"datetime64[{t.unit}]")
        return _timestamp_series(kernel, arr, name, validity=validity)
    if (pa.types.is_date(t) or pa.types.is_time(t)
            or pa.types.is_duration(t)):
        raise ValueError(
            f"from_arrow: column '{name}' type {t} is not a timestamp "
            "(date/time/duration have no instant). Fix: convert it to "
            "timestamp with pa.compute or read it outside NumFast.")
    # --- numeric zero-copy path ---
    if pa.types.is_int32(t):
        data = _zero_copy_data(combined)
        return Series(kernel, name, data, "int32", validity=validity)
    if pa.types.is_int64(t):
        # Invariant #1: the range check must see the PRE-narrow int64 array.
        # _zero_copy_data narrows int64->int32 unconditionally, and
        # check_int32_range short-circuits on int32 (Core/_lib/dtypes.py), so
        # checking after the astype is a guaranteed no-op -- read the same
        # zero-copy int64 buffer and check it first, then narrow.
        raw = np.frombuffer(combined.buffers()[1], dtype=np.int64)
        query = raw[valid] if has_nulls else raw
        try:
            a["check_int32_range"](query, f"from_arrow column '{name}'")
        except OverflowError:
            # Out of int32 range: keep the column as int64 logical instead
            # of refusing (Wave-1 slice 9). The buffer stays zero-copy
            # (shared with Arrow); NULL positions are zero-filled exactly
            # like _zero_copy_data does for the narrowed path. Values that
            # fit int32 keep the historical narrowed representation.
            data = np.ascontiguousarray(raw)
            if has_nulls:
                data = data.copy()
                data[~valid] = 0
            return Series(kernel, name, data, "int64", validity=validity)
        data = _zero_copy_data(combined)
        return Series(kernel, name, data, "int32", validity=validity)
    for check, logical in (
            (pa.types.is_float32, "float32"),
            (pa.types.is_float64, "float64")):
        if check(t):
            data = _zero_copy_data(combined)
            return Series(kernel, name, data, logical, validity=validity)
    if pa.types.is_boolean(t):
        data = _zero_copy_data(combined)
        return Series(kernel, name, data, "bool", validity=validity)
    # --- text path: Arrow-native encode (skip to_pylist + obj array) ---
    if (pa.types.is_string(t) or pa.types.is_large_string(t)
            or pa.types.is_dictionary(t)):
        if pa.types.is_dictionary(t) and getattr(t, "ordered", False) and (
                pa.types.is_string(t.value_type)
                or pa.types.is_large_string(t.value_type)):
            # Ordered string dictionary input: remap codes directly
            # (slice 8). Unordered dictionaries keep the cast route --
            # measured: remapping them still pays the full dictionary
            # sort, so it does not beat cast+encode.
            # Numeric dictionaries keep the legacy cast route below --
            # their current code order is the string-sort order of the
            # decimal forms, which a numeric remap would change.
            try:
                out = _dict_remap_series(kernel, name, combined, validity)
                REMTRACE["remap_ok"] += 1
                return out
            except Exception:  # noqa: BLE001 -- legacy cast path below
                REMTRACE["remap_fallback"] += 1
        if pa.types.is_dictionary(t):
            arr_col = col.cast(pa.string()).combine_chunks()
        else:
            arr_col = combined
        # Arrow buffers are already in hand, so go straight to the Arrow C++
        # dense encode: dedup, sorted rank and body are all C++ calls, no row
        # reaches Python. Same sorted-unique envelope as dictionary_encode
        # (verified bit-identical: codes, values, body, validity, metadata).
        enc = a["dict_encode_arrow"](arr_col, materialize_values=False)
        return _text_series(kernel, name, enc, len(col), validity=validity)
    raise ValueError(
        f"from_arrow: column '{name}' type {t} has no Series mapping "
        "(timestamps/dates/null/binary/nested unsupported). "
        "Fix: cast to int32/float32/float64/bool/string first."
    )


def from_arrow(kernel, table, names=None):
    """pa.Table -> Table, pa Array/ChunkedArray -> Series."""
    _require_pa()
    if isinstance(table, (pa.Array, pa.ChunkedArray)):
        return _ingest_column(kernel, table, "v" if names is None else names)
    if not isinstance(table, pa.Table):
        raise ValueError(
            f"from_arrow: {type(table).__name__} is not pa.Table/Array. "
            "Fix: pass pa.table(...) or pa.array(...)."
        )
    want = list(table.schema.names if names is None else names)
    if len(want) != table.num_columns:
        raise ValueError(
            f"from_arrow: {table.num_columns} columns but {len(want)} names. "
            "Fix: pass one name per column."
        )
    if len(set(want)) != len(want):
        raise ValueError(
            f"from_arrow: duplicate column names {want}. "
            "Fix: rename to unique names first."
        )
    cols = {}
    for src, name in zip(table.schema.names, want):
        cols[name] = _ingest_column(kernel, table.column(src), name)
    return Table(kernel, cols)


def _text_dictionary_take_pa(s):
    """Text Series -> plain pa.StringArray via one dictionary take.

    Contract preserved exactly: the result is a plain (non-dictionary)
    string array with the same values/nulls as the decode route -- only
    the path changes (no per-row Python decode, no [str]*N transcode).
    The dictionary is the zero-copy Arrow view over the native body's
    own buffers (or a one-shot pa.array for a legacy list carrier);
    ``take`` over the masked codes gathers the output in C++. Returns
    None on any doubt -- the caller then owns the verbatim legacy path.
    """
    sidecar = getattr(s, "_sidecar", None)
    carrier = sidecar.get("values") if isinstance(sidecar, dict) else None
    if carrier is None:
        return None
    codes = getattr(s, "_values", None)
    if codes is None or np.asarray(codes).dtype != np.dtype("int32"):
        return None
    valid = s._valid_view()
    try:
        if isinstance(carrier, list):
            if not carrier:
                return pa.nulls(len(s), pa.string()) if len(s) == 0 else None
            # Build the string dictionary from raw UTF-8 buffers. pa.array on
            # a Python list goes through pyarrow's pandas compatibility layer
            # and lazily imports pandas on the first call (cold ~0.45 s).
            utf8_parts = []
            offsets = np.zeros(len(carrier) + 1, dtype=np.int32)
            pos = 0
            for i, item in enumerate(carrier):
                if not isinstance(item, str):
                    raise TypeError("string dictionary carrier needs str")
                b = item.encode("utf-8")
                utf8_parts.append(b)
                pos += len(b)
                offsets[i + 1] = pos
            utf8 = b"".join(utf8_parts)
            dictionary = pa.Array.from_buffers(
                pa.string(), len(carrier),
                [None, pa.py_buffer(offsets), pa.py_buffer(utf8)])
        elif hasattr(carrier, "utf8_data") and hasattr(carrier, "offsets") \
                and hasattr(carrier, "d"):
            if int(carrier.d) == 0:
                # D=0 arises only from an all-NULL (or empty) column:
                # every row is invalid by the encode contract.
                if len(s) == 0 or (valid is not None
                                   and not bool(np.asarray(valid).any())):
                    return pa.nulls(len(s), pa.string())
                return None
            dictionary = pa.Array.from_buffers(
                pa.string(), int(carrier.d),
                [None, pa.py_buffer(np.ascontiguousarray(carrier.offsets)),
                 pa.py_buffer(np.frombuffer(carrier.utf8_data,
                                             dtype=np.uint8))])
        else:
            return None
        code_buf = np.ascontiguousarray(np.asarray(codes, dtype=np.int32))
        if valid is None:
            idx = pa.Array.from_buffers(
                pa.int32(), len(s), [None, pa.py_buffer(code_buf)])
        else:
            vb = np.asarray(valid, dtype=bool)
            packed = np.packbits(vb, bitorder="little")
            idx = pa.Array.from_buffers(
                pa.int32(), len(s),
                [pa.py_buffer(packed), pa.py_buffer(code_buf)],
                null_count=int((~vb).sum()))
        return dictionary.take(idx)
    except Exception:  # noqa: BLE001 -- legacy decode route owns semantics
        return None


def _to_array_pa(s):
    if s.dtype == "text":
        fast = _text_dictionary_take_pa(s)
        if fast is not None:
            return fast
    vals, valid = s.to_numpy(), s._valid_view()
    mask = None if valid is None else ~valid
    if s.dtype == "timestamp":
        return pa.array(vals, type=pa.timestamp("us"), mask=mask)
    if s.dtype == "text":
        return pa.array(vals.tolist(), type=pa.string(), mask=mask)
    types = {"int32": pa.int32(), "int64": pa.int64(), "float32": pa.float32(),
             "float64": pa.float64(), "bool": pa.bool_()}
    try:
        typ = types[s.dtype]
    except KeyError:
        raise ValueError(
            f"to_arrow: Series dtype {s.dtype!r} unsupported."
        ) from None
    if s.dtype == "float32":
        vals = np.ascontiguousarray(vals, dtype=np.float32)
    return pa.array(vals, type=typ, mask=mask)


def to_arrow(obj):
    """Series -> pa.Array, Table -> pa.Table (names/order preserved)."""
    _require_pa()
    if isinstance(obj, Series):
        return _to_array_pa(obj)
    if isinstance(obj, Table):
        return pa.table({n: _to_array_pa(obj.column(n)) for n in obj.names})
    raise ValueError(
        f"to_arrow: {type(obj).__name__} is not Series/Table. "
        "Fix: pass nf.from_arrow output."
    )


__all__ = ["from_arrow", "to_arrow"]
