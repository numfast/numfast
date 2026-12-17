# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""Read-only Parquet column reader -> NumFast logical lanes.

Contract (read_parquet):
  * Column projection: `columns=None` reads every column the FILE declares, in
    file order. `columns=[...]` reads a subset; a name the file does not
    declare is REFUSED (guards.check_columns), because "absent" and
    "present-but-null" must stay distinguishable.
  * The FILE declares the schema; the reader never guesses a type. Arrow types
    map onto the Series lanes exactly:
        int8/16/32, uint8/16        -> int32 (widened, exact)
        int64, uint32, uint64      -> int32 when every value fits, else int64
                                      (never narrowed, never wrapped)
        bool                       -> bool
        float / double             -> float32 / float64
        string / large_string /
          dictionary<string>       -> text (dictionary lane)
        timestamp(unit, tz=None)   -> timestamp (exact microseconds; a tz is
                                      refused by name, a unit finer than us is
                                      refused when a value is not a whole us)
        null (all-null column)     -> int32, every row invalid
    decimal, binary, date/time/duration and nested types are REFUSED by name
    with a Fix line.
  * Nulls NEVER become a value. A null cell becomes `validity[i] == False`
    with `values[i] == 0` (0.0 / False / code 0 for text). The validity array
    is ALWAYS present and exact, so a null is never mistaken for a genuine 0.
  * Chunked reading: one row group is in flight at a time; numeric outputs are
    preallocated once from the footer's row count (bounded peak memory). Text
    columns keep the arrow chunks (compact, no per-row Python objects).
  * Provenance: whole-file SHA-256, path, row count, source dtype, logical
    dtype, null count, and the EXACT row-groups (index + row range) each column
    was read from.
  * Ownership: every returned NumPy array is freshly allocated; no output
    aliases a pyarrow buffer or another output.
  * Read-only: the file is opened, never created, truncated or mutated.
"""
from __future__ import annotations

import numpy as np

try:
    import pyarrow as pa
    import pyarrow.parquet as pq
    _PA_ERR = None
except ImportError as e:  # optional dependency: import stays clean
    pa = pq = None
    _PA_ERR = e

from .guards import (INT32_MAX, INT32_MIN, INT64_MAX, INT64_MIN,
                     check_columns, check_path, require_pyarrow)
from .provenance import (column_provenance, file_sha256, row_group_slice,
                         table_provenance)

#: Arrow integer types read exactly into an integer lane.
_INT_TYPES = () if pa is None else (pa.int8(), pa.int16(), pa.int32(),
                                    pa.int64(), pa.uint8(), pa.uint16(),
                                    pa.uint32(), pa.uint64())


def _string_like(t) -> bool:
    if pa.types.is_string(t) or pa.types.is_large_string(t):
        return True
    return hasattr(pa.types, "is_string_view") and pa.types.is_string_view(t)


def _classify(name: str, arrow_type, path: str) -> str:
    """Map one arrow type to a Series lane, or refuse it by name.

    Returns one of "int", "bool", "float32", "float64", "text", "timestamp",
    "null".
    """
    t = arrow_type
    if pa.types.is_dictionary(t):
        if _string_like(t.value_type):
            return "text"
        # A numeric dictionary is just an encoding: classify its value type.
        return _classify(name, t.value_type, path)
    if t in _INT_TYPES:
        return "int"
    if t == pa.bool_():
        return "bool"
    if t == pa.float32():
        return "float32"
    if t == pa.float64():
        return "float64"
    if _string_like(t):
        return "text"
    if pa.types.is_null(t):
        return "null"
    if pa.types.is_timestamp(t):
        if t.tz is not None:
            raise ValueError(
                f"ColumnarIO: column '{name}' in {path} (parquet) is a "
                f"tz-aware timestamp ({t}). Cause: v1 has no timezone model, "
                f"and dropping the offset would change the instant. "
                f"Fix: rewrite the column as a naive timestamp (UTC) first."
            )
        return "timestamp"
    if (pa.types.is_date(t) or pa.types.is_time(t)
            or pa.types.is_duration(t)):
        cause = ("date/time/duration have no instant; only a timestamp does")
    elif pa.types.is_floating(t):
        cause = "floating types map only as float32/float64 exactly"
    elif pa.types.is_decimal(t):
        cause = ("decimal carries a scale; reading it as a float would lose "
                 "the exact decimal value")
    elif (pa.types.is_binary(t) or pa.types.is_large_binary(t)
          or pa.types.is_fixed_size_binary(t)):
        cause = "binary is not a text lane; no Series carrier exists for it"
    else:
        cause = "nested and specialised types have no column representation"
    raise ValueError(
        f"ColumnarIO: column '{name}' in {path} (parquet) has arrow type "
        f"{arrow_type} ({type(arrow_type).__name__}), which has no Series "
        f"mapping. Cause: {cause}. "
        f"Fix: store the column as int32/int64/float32/float64/bool/string "
        f"in the Parquet file, or read it outside ColumnarIO."
    )


def _validity(arr) -> np.ndarray:
    """Arrow validity -> fresh bool array (True=present)."""
    return np.array(arr.is_valid().to_numpy(zero_copy_only=False), dtype=bool)


def _fill(raw, arrow_type):
    """The null fill for a lane: 0, 0.0, or False. Never a sentinel."""
    if arrow_type == pa.bool_():
        return False
    return 0


def read_parquet(path, columns=None) -> dict:
    """Read a Parquet file into NumFast logical columns + validity + provenance."""
    require_pyarrow(_PA_ERR)
    p = check_path(path)
    sha = file_sha256(p)
    try:
        pf = pq.ParquetFile(p)
    except Exception as exc:  # noqa: BLE001 - shaped, not a raw pyarrow error
        raise ValueError(
            f"ColumnarIO: {p} could not be opened as Parquet ({type(exc).__name__}: "
            f"{exc}). Cause: the reader declares the format from the file's own "
            f"magic/footer and refuses anything it cannot parse; it will not "
            f"fall back to another reader. "
            f"Fix: pass a file written by a Parquet writer (pyarrow)."
        ) from None
    arrow_schema = pf.schema_arrow
    available = list(arrow_schema.names)
    names, available = check_columns(columns, available, path=p, fmt="parquet")
    row_count = int(pf.metadata.num_rows)
    lanes = {name: _classify(name, arrow_schema.field(name).type, p)
             for name in names}

    out_columns = {}
    col_prov = {}
    for name in names:
        lane = lanes[name]
        arrow_type = arrow_schema.field(name).type
        if lane == "int":
            values, validity, dtype, nulls = _read_int(
                pf, name, arrow_type, p, row_count)
        elif lane == "bool":
            values, validity, dtype, nulls = _read_bool(pf, name, p, row_count)
        elif lane in ("float32", "float64"):
            values, validity, dtype, nulls = _read_float(
                pf, name, arrow_type, p, row_count)
        elif lane == "text":
            values, validity, dtype, nulls = _read_text(pf, name, p, row_count)
        elif lane == "timestamp":
            values, validity, dtype, nulls = _read_timestamp(
                pf, name, arrow_type, p, row_count)
        else:  # "null": an all-null column with no arrow value type
            values = np.zeros(row_count, dtype=np.int32)
            validity = np.zeros(row_count, dtype=bool)
            dtype, nulls = "int32", row_count
        # A null is 0 in the data and False in the mask -- assert it so a
        # future change cannot make a null observable as a value.
        if isinstance(values, np.ndarray):
            values[~validity] = 0
        prov = column_provenance(
            name=name, path=p, sha256=sha, row_count=row_count,
            source_dtype=str(arrow_type), dtype=dtype, nulls=nulls,
            slices=_row_group_slices(pf),
            extra={"row_groups": int(pf.metadata.num_row_groups)})
        out_columns[name] = {
            "name": name,
            "values": values,
            "validity": validity,
            "dtype": dtype,
            "source_dtype": str(arrow_type),
            "nulls": nulls,
            "row_count": row_count,
            "provenance": prov,
        }
        col_prov[name] = prov

    return {
        "columns": out_columns,
        "column_names": list(names),
        "row_count": row_count,
        "format": "parquet",
        "schema": {name: out_columns[name]["dtype"] for name in names},
        "provenance": table_provenance(
            path=p, fmt="parquet", sha256=sha, row_count=row_count,
            columns=col_prov,
            extra={"row_groups": int(pf.metadata.num_row_groups),
                   "available_columns": available}),
    }


def _row_group_slices(pf) -> list:
    """[row_group_slice] for every row group, from the footer alone."""
    out, offset = [], 0
    for rg in range(pf.metadata.num_row_groups):
        rows = int(pf.metadata.row_group(rg).num_rows)
        out.append(row_group_slice(rg, offset, rows))
        offset += rows
    return out


def _iter_row_groups(pf, name):
    """Yield (row_group_index, rows, arrow_array) for one column, in order."""
    for rg in range(pf.metadata.num_row_groups):
        table = pf.read_row_group(rg, columns=[name])
        n_rg = table.num_rows
        if n_rg:
            col = table.column(name)
            if col.num_chunks == 1:
                arr = col.chunk(0)
            else:
                arr = pa.concat_arrays(list(col.chunks))
            yield rg, n_rg, arr
        else:
            yield rg, 0, None


def _read_int(pf, name, arrow_type, path, row_count):
    """Integer column -> int32 when every value fits, else int64. Exact."""
    values = np.zeros(row_count, dtype=np.int64)   # fresh, owns its memory
    validity = np.zeros(row_count, dtype=bool)     # fresh, own memory
    nulls, offset = 0, 0
    for _rg, n_rg, arr in _iter_row_groups(pf, name):
        if n_rg:
            valid = _validity(arr)
            raw = arr.fill_null(0).to_numpy(zero_copy_only=False)
            if raw.size:
                lo, hi = int(raw.min()), int(raw.max())
                if lo < INT64_MIN or hi > INT64_MAX:
                    bad = lo if lo < INT64_MIN else hi
                    raise ValueError(
                        f"ColumnarIO: column '{name}' in {path} (parquet) holds "
                        f"{bad} (arrow {arrow_type}), which does not fit the "
                        f"int64 lane [{INT64_MIN}, {INT64_MAX}]. "
                        f"Cause: int64 is the widest integer lane; wrapping "
                        f"would return a WRONG NUMBER with no exception. "
                        f"Fix: store the column as float64 if the "
                        f"approximation is acceptable."
                    )
            values[offset:offset + n_rg] = raw
            validity[offset:offset + n_rg] = valid
            nulls += int((~valid).sum())
        offset += n_rg
    _check_offsets(offset, row_count, name, path, "int")
    if row_count == 0:
        return values.astype(np.int32), validity, "int32", nulls
    valid_values = values[validity]
    if valid_values.size and (int(valid_values.min()) < INT32_MIN
                              or int(valid_values.max()) > INT32_MAX):
        return values, validity, "int64", nulls
    return values.astype(np.int32), validity, "int32", nulls


def _read_bool(pf, name, path, row_count):
    values = np.zeros(row_count, dtype=bool)
    validity = np.zeros(row_count, dtype=bool)
    nulls, offset = 0, 0
    for _rg, n_rg, arr in _iter_row_groups(pf, name):
        if n_rg:
            valid = _validity(arr)
            raw = arr.fill_null(False).to_numpy(zero_copy_only=False)
            values[offset:offset + n_rg] = raw
            validity[offset:offset + n_rg] = valid
            nulls += int((~valid).sum())
        offset += n_rg
    _check_offsets(offset, row_count, name, path, "bool")
    return values, validity, "bool", nulls


def _read_float(pf, name, arrow_type, path, row_count):
    dtype = np.float32 if arrow_type == pa.float32() else np.float64
    logical = "float32" if dtype is np.float32 else "float64"
    values = np.zeros(row_count, dtype=dtype)
    validity = np.zeros(row_count, dtype=bool)
    nulls, offset = 0, 0
    for _rg, n_rg, arr in _iter_row_groups(pf, name):
        if n_rg:
            valid = _validity(arr)
            raw = arr.fill_null(0.0).to_numpy(zero_copy_only=False)
            values[offset:offset + n_rg] = raw
            validity[offset:offset + n_rg] = valid
            nulls += int((~valid).sum())
        offset += n_rg
    _check_offsets(offset, row_count, name, path, "float")
    return values, validity, logical, nulls


_TIMESTAMP_FACTOR = {"s": 1_000_000, "ms": 1_000, "us": 1}


def _read_timestamp(pf, name, arrow_type, path, row_count):
    """Timestamp column -> int64 microseconds EXACTLY (unit checked).

    A coarser unit multiplies (overflow refused), a nanosecond unit divides by
    1000 and refuses any value that is not a whole microsecond -- the
    conversion never truncates. Nulls stay in the validity mask.
    """
    unit = arrow_type.unit
    if unit not in ("s", "ms", "us", "ns"):
        raise ValueError(
            f"ColumnarIO: column '{name}' in {path} has timestamp unit "
            f"'{unit}', which has no exact microsecond form. "
            f"Fix: cast the column to timestamp[us] before writing the file.")
    values = np.zeros(row_count, dtype=np.int64)
    validity = np.zeros(row_count, dtype=bool)
    nulls, offset = 0, 0
    for _rg, n_rg, arr in _iter_row_groups(pf, name):
        if n_rg:
            valid = _validity(arr)
            raw = np.asarray(
                arr.fill_null(0).to_numpy(zero_copy_only=False)).astype(np.int64)
            if unit == "ns":
                bad = valid & (raw % 1000 != 0)
                if bool(bad.any()):
                    i = int(np.flatnonzero(bad)[0])
                    raise ValueError(
                        f"ColumnarIO: column '{name}' in {path} holds "
                        f"{raw[i]} ns at row {offset + i}, not a whole "
                        f"microsecond. Cause: the timestamp lane is "
                        f"microseconds and truncating would lose precision "
                        f"silently. Fix: round at the source, or drop the "
                        f"sub-microsecond precision deliberately.")
                us = raw // 1000
            else:
                factor = _TIMESTAMP_FACTOR[unit]
                if factor != 1 and raw.size:
                    lo, hi = int(raw.min()), int(raw.max())
                    lim = INT64_MAX // factor
                    if lo < -(lim) or hi > lim:
                        raise ValueError(
                            f"ColumnarIO: column '{name}' in {path} has "
                            f"timestamp[{unit}] values outside the int64 "
                            f"microsecond range. Fix: narrow the data first.")
                us = raw * factor
            values[offset:offset + n_rg] = us
            validity[offset:offset + n_rg] = valid
            nulls += int((~valid).sum())
        offset += n_rg
    _check_offsets(offset, row_count, name, path, "timestamp")
    return values, validity, "timestamp", nulls


def _read_text(pf, name, path, row_count):
    """Text column: keep the compact arrow chunks, one row group at a time."""
    chunks = []
    validity = np.zeros(row_count, dtype=bool)
    nulls, offset = 0, 0
    for _rg, n_rg, arr in _iter_row_groups(pf, name):
        if n_rg:
            valid = _validity(arr)
            for chunk in (arr.chunks if hasattr(arr, "chunks") else [arr]):
                # The text lane's carrier is pa.string(); large_string and
                # string_view hold the same UTF-8 but a different offset width.
                # Casting is exact (< 2 GiB) and otherwise arrow refuses.
                if _string_like(chunk.type) and not pa.types.is_string(chunk.type):
                    chunk = chunk.cast(pa.string())
                chunks.append(chunk)
            validity[offset:offset + n_rg] = valid
            nulls += int((~valid).sum())
        offset += n_rg
    _check_offsets(offset, row_count, name, path, "text")
    values = pa.chunked_array(chunks) if chunks else pa.chunked_array(
        [], type=pa.string())
    return values, validity, "text", nulls


def _check_offsets(offset, row_count, name, path, lane):
    if offset != row_count:
        raise ValueError(
            f"ColumnarIO: column '{name}' in {path} (parquet) produced "
            f"{offset} rows but the file declares {row_count} (lane {lane}). "
            f"Cause: the file is inconsistent with its own footer, so row "
            f"provenance cannot be stated. "
            f"Fix: rewrite the Parquet file; do not read it with this reader."
        )
