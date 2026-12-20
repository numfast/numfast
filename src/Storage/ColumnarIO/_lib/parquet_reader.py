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
  * Chunked reading: one row group is in flight at a time, and each row group
    is read ONCE for every requested column (not once per column). Numeric
    outputs are preallocated once from the footer's row count and filled
    straight from the Arrow buffers -- no fill_null/to_numpy intermediate per
    row group. Text columns keep the arrow chunks (compact, no per-row Python
    objects).
  * Provenance: whole-file SHA-256, path, row count, source dtype, logical
    dtype, null count, and the EXACT row-groups (index + row range) each column
    was read from. The digest is computed on a worker thread while the row
    groups are decoded (hashlib releases the GIL, and so does the parquet
    decoder), so its cost overlaps the read instead of adding to it.
  * Ownership: every returned NumPy array is freshly allocated; no output
    aliases a pyarrow buffer or another output.
  * Read-only: the file is opened, never created, truncated or mutated.
"""
from __future__ import annotations

import threading

import numpy as np

try:
    import pyarrow as pa
    _PA_ERR = None
except ImportError as e:  # optional dependency: import stays clean
    pa = None
    _PA_ERR = e

# pyarrow.parquet pulls in pandas (~0.5 s of cold start) and is only needed
# when a Parquet file is actually read: import it on first use.
_pq = None


def _parquet():
    global _pq
    if _pq is None:
        import pyarrow.parquet as pq
        _pq = pq
    return _pq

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


def _validity_view(arr):
    """Arrow validity bitmap -> bool view (True=present), or None if all valid.

    One `unpackbits` over the bitmap; the uint8 0/1 result is reinterpreted as
    bool (no second cast/copy). The array offset is a bit offset in the bitmap.
    """
    buf = arr.buffers()[0]
    if buf is None:
        return None
    bits = np.unpackbits(np.frombuffer(buf, dtype=np.uint8), bitorder="little",
                        count=arr.offset + len(arr))
    return bits[arr.offset:].view(bool)


def _data_view(arr, dtype):
    """Zero-copy view of a fixed-width Arrow data buffer (offset applied)."""
    buf = arr.buffers()[1]
    n = len(arr)
    if buf is None:  # all-null array: Arrow stores no data buffer
        return np.zeros(n, dtype=dtype)
    return np.frombuffer(buf, dtype=dtype, count=n,
                         offset=arr.offset * np.dtype(dtype).itemsize)


class _Sink:
    """One output column accumulated across the row-group pass."""

    def __init__(self, name, arrow_type, row_count, path):
        self.name = name
        self.arrow_type = arrow_type
        self.row_count = row_count
        self.path = path
        self.offset = 0
        self.nulls = 0

    def _take_validity(self, arr, validity):
        """Copy the Arrow validity into `validity` at the offset; return it."""
        n = len(arr)
        valid = _validity_view(arr)
        if valid is None:
            validity[self.offset:self.offset + n] = True
            return None
        validity[self.offset:self.offset + n] = valid
        return valid

    def feed(self, arr, offset):  # pragma: no cover - overridden
        raise NotImplementedError

    def finish(self):  # pragma: no cover - overridden
        raise NotImplementedError

    def record(self):
        values, validity, dtype = self.finish()
        return {
            "name": self.name,
            "values": values,
            "validity": validity,
            "dtype": dtype,
            "source_dtype": str(self.arrow_type),
            "nulls": self.nulls,
            "row_count": self.row_count,
        }


class _IntSink(_Sink):
    """Integer lane: one buffer, widened from int32 to int64 only on demand.

    The buffer starts as int32 (the contract's logical lane) and is upcast to
    int64 the first time a VALID value does not fit -- values already stored
    are exact, so the upcast preserves them. No final full-column astype.
    """

    def __init__(self, *a):
        super().__init__(*a)
        self.values = np.zeros(self.row_count, dtype=np.int32)
        self.validity = np.zeros(self.row_count, dtype=bool)

    def _fits32(self, raw, valid):
        if raw.size == 0 or raw.dtype.itemsize <= 2:
            return True
        if valid is None:
            return int(raw.min()) >= INT32_MIN and int(raw.max()) <= INT32_MAX
        if raw.dtype.kind == "u":
            bad = raw > np.array(INT32_MAX, dtype=raw.dtype)
        else:
            bad = (raw > INT32_MAX) | (raw < INT32_MIN)
        return not bool((bad & valid).any())

    def feed(self, arr, offset):
        self.offset = offset
        if pa.types.is_dictionary(arr.type):
            # Numeric dictionary: an encoding, not a lane. Decode exactly
            # (take semantics: null index -> null value).
            arr = arr.cast(arr.type.value_type)
        n = len(arr)
        raw = _data_view(arr, arr.type.to_pandas_dtype())
        valid = self._take_validity(arr, self.validity)
        if raw.dtype == np.uint64 and raw.size:
            # Only VALID slots are data; Arrow stores garbage under nulls.
            hi = int(raw.max()) if valid is None else (
                int(raw[np.flatnonzero(valid)].max()) if bool(valid.any()) else 0)
            if hi > INT64_MAX:
                raise ValueError(
                    f"ColumnarIO: column '{self.name}' in {self.path} "
                    f"(parquet) holds {hi} (arrow {self.arrow_type}), which "
                    f"does not fit the int64 lane [{INT64_MIN}, {INT64_MAX}]. "
                    f"Cause: int64 is the widest integer lane; wrapping "
                    f"would return a WRONG NUMBER with no exception. "
                    f"Fix: store the column as float64 if the approximation "
                    f"is acceptable."
                )
        if self.values.dtype == np.int32 and not self._fits32(raw, valid):
            self.values = self.values.astype(np.int64)
        seg = self.values[offset:offset + n]
        seg[...] = raw             # exact: checked above for the int32 lane
        if valid is not None:
            seg[~valid] = 0        # a null is never a value
            self.nulls += int(n - np.count_nonzero(valid))

    def finish(self):
        if self.values.dtype == np.int32:
            return self.values, self.validity, "int32"
        return self.values, self.validity, "int64"


class _BoolSink(_Sink):
    def __init__(self, *a):
        super().__init__(*a)
        self.values = np.zeros(self.row_count, dtype=bool)
        self.validity = np.zeros(self.row_count, dtype=bool)

    def feed(self, arr, offset):
        self.offset = offset
        n = len(arr)
        valid = self._take_validity(arr, self.validity)
        buf = arr.buffers()[1]
        if buf is None:
            seg_bits = np.zeros(n, dtype=np.uint8)
        else:
            bits = np.unpackbits(np.frombuffer(buf, dtype=np.uint8),
                                 bitorder="little", count=arr.offset + n)
            seg_bits = bits[arr.offset:]
        seg = self.values[offset:offset + n]
        seg[...] = seg_bits.view(bool)
        if valid is not None:
            seg[~valid] = False
            self.nulls += int(n - np.count_nonzero(valid))

    def finish(self):
        return self.values, self.validity, "bool"


class _FloatSink(_Sink):
    def __init__(self, *a, dtype):
        super().__init__(*a)
        self.values = np.zeros(self.row_count, dtype=dtype)
        self.validity = np.zeros(self.row_count, dtype=bool)

    def feed(self, arr, offset):
        self.offset = offset
        n = len(arr)
        raw = _data_view(arr, self.values.dtype)
        valid = self._take_validity(arr, self.validity)
        seg = self.values[offset:offset + n]
        seg[...] = raw
        if valid is not None:
            seg[~valid] = 0
            self.nulls += int(n - np.count_nonzero(valid))

    def finish(self):
        logical = "float32" if self.values.dtype == np.float32 else "float64"
        return self.values, self.validity, logical


_TIMESTAMP_FACTOR = {"s": 1_000_000, "ms": 1_000, "us": 1}


class _TimestampSink(_Sink):
    def __init__(self, *a):
        super().__init__(*a)
        self.unit = self.arrow_type.unit
        if self.unit not in ("s", "ms", "us", "ns"):
            raise ValueError(
                f"ColumnarIO: column '{self.name}' in {self.path} has "
                f"timestamp unit '{self.unit}', which has no exact "
                f"microsecond form. "
                f"Fix: cast the column to timestamp[us] before writing the "
                f"file.")
        self.values = np.zeros(self.row_count, dtype=np.int64)
        self.validity = np.zeros(self.row_count, dtype=bool)

    def feed(self, arr, offset):
        self.offset = offset
        n = len(arr)
        raw = _data_view(arr, np.int64)
        valid = self._take_validity(arr, self.validity)
        if self.unit == "ns":
            bad = (raw % 1000 != 0)
            if valid is not None:
                bad = bad & valid
            if bool(bad.any()):
                i = int(np.flatnonzero(bad)[0])
                raise ValueError(
                    f"ColumnarIO: column '{self.name}' in {self.path} holds "
                    f"{raw[i]} ns at row {offset + i}, not a whole "
                    f"microsecond. Cause: the timestamp lane is "
                    f"microseconds and truncating would lose precision "
                    f"silently. Fix: round at the source, or drop the "
                    f"sub-microsecond precision deliberately.")
            us = raw // 1000
        else:
            factor = _TIMESTAMP_FACTOR[self.unit]
            if factor != 1 and raw.size:
                # Only VALID slots are data: Arrow leaves arbitrary bytes under
                # NULLs, so they must not take part in the range check.
                check = raw if valid is None else raw[valid]
                if check.size:
                    lo, hi = int(check.min()), int(check.max())
                    lim = INT64_MAX // factor
                    if lo < -(lim) or hi > lim:
                        raise ValueError(
                            f"ColumnarIO: column '{self.name}' in {self.path} "
                            f"has timestamp[{self.unit}] values outside the "
                            f"int64 microsecond range. "
                            f"Fix: narrow the data first.")
            us = raw * factor
        seg = self.values[offset:offset + n]
        seg[...] = us
        if valid is not None:
            seg[~valid] = 0
            self.nulls += int(n - np.count_nonzero(valid))

    def finish(self):
        return self.values, self.validity, "timestamp"


class _TextSink(_Sink):
    """Text lane: keep the compact Arrow chunks, cast only the offset width."""

    def __init__(self, *a):
        super().__init__(*a)
        self.chunks = []
        self.validity = np.zeros(self.row_count, dtype=bool)

    def feed(self, arr, offset):
        self.offset = offset
        n = len(arr)
        valid = self._take_validity(arr, self.validity)
        if valid is not None:
            self.nulls += int(n - np.count_nonzero(valid))
        pieces = arr.chunks if isinstance(arr, pa.ChunkedArray) else [arr]
        for chunk in pieces:
            # The text lane's carrier is pa.string(); large_string and
            # string_view hold the same UTF-8 but a different offset width.
            # Casting is exact (< 2 GiB) and otherwise arrow refuses.
            # Dictionary arrays are kept as they are: the adapter owns their
            # decode/remap route.
            if _string_like(chunk.type) and not pa.types.is_string(chunk.type):
                chunk = chunk.cast(pa.string())
            self.chunks.append(chunk)

    def finish(self):
        values = (pa.chunked_array(self.chunks) if self.chunks
                  else pa.chunked_array([], type=pa.string()))
        return values, self.validity, "text"


class _NullSink(_Sink):
    def __init__(self, *a):
        super().__init__(*a)
        self.nulls = self.row_count

    def feed(self, arr, offset):
        self.offset = offset

    def finish(self):
        return (np.zeros(self.row_count, dtype=np.int32),
                np.zeros(self.row_count, dtype=bool), "int32")


def _sink(name, lane, arrow_type, row_count, path):
    if lane == "int":
        return _IntSink(name, arrow_type, row_count, path)
    if lane == "bool":
        return _BoolSink(name, arrow_type, row_count, path)
    if lane == "float32":
        return _FloatSink(name, arrow_type, row_count, path, dtype=np.float32)
    if lane == "float64":
        return _FloatSink(name, arrow_type, row_count, path, dtype=np.float64)
    if lane == "text":
        return _TextSink(name, arrow_type, row_count, path)
    if lane == "timestamp":
        return _TimestampSink(name, arrow_type, row_count, path)
    return _NullSink(name, arrow_type, row_count, path)


def _row_group_slices(pf) -> list:
    """[row_group_slice] for every row group, from the footer alone."""
    out, offset = [], 0
    for rg in range(pf.metadata.num_row_groups):
        rows = int(pf.metadata.row_group(rg).num_rows)
        out.append(row_group_slice(rg, offset, rows))
        offset += rows
    return out


def _sha_async(path):
    """Whole-file SHA-256 on a worker thread -> (thread, box).

    Pure provenance CPU over a read-only file: hashlib releases the GIL for
    large buffers, so the digest overlaps the parquet decode.
    """
    box = {}

    def run():
        try:
            box["sha"] = file_sha256(path)
        except BaseException as exc:  # noqa: BLE001 - re-raised on the main thread
            box["err"] = exc

    th = threading.Thread(target=run, name="columnar-sha256", daemon=True)
    th.start()
    return th, box


def read_parquet(path, columns=None) -> dict:
    """Read a Parquet file into NumFast logical columns + validity + provenance."""
    require_pyarrow(_PA_ERR)
    p = check_path(path)
    sha_thread, sha_box = _sha_async(p)
    try:
        result = _read_parquet_impl(p, columns)
    finally:
        sha_thread.join()
    if "err" in sha_box:
        raise sha_box["err"]
    sha = sha_box["sha"]
    for prov in result["provenance"]["columns"].values():
        prov["sha256"] = sha
    result["provenance"]["sha256"] = sha
    return result


def _read_parquet_impl(p, columns) -> dict:
    try:
        pf = _parquet().ParquetFile(p)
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
    slices = _row_group_slices(pf)

    sinks = {name: _sink(name, lanes[name], arrow_schema.field(name).type,
                        row_count, p) for name in names}

    offset = 0
    if names and row_count:
        # ONE pass per row group for every requested column: the parquet
        # decoder reads each row group sequentially instead of once per
        # column, and decodes a row group's columns in parallel. Exactly one
        # row group is in flight at a time -- the batch is that row group,
        # never a merge of several (which a large batch_size would produce).
        for rg in range(pf.metadata.num_row_groups):
            batch = pf.read_row_group(rg, columns=names)
            n = batch.num_rows
            for i, name in enumerate(names):
                col = batch.column(i)          # ChunkedArray (one RG of one column)
                arr = col.chunk(0) if col.num_chunks == 1 else col.combine_chunks()
                sinks[name].feed(arr, offset)
            offset += n
            del batch
    if offset != row_count:
        raise ValueError(
            f"ColumnarIO: {p} (parquet) produced {offset} rows but the "
            f"footer declares {row_count}. Cause: the file is inconsistent "
            f"with its own footer, so row provenance cannot be stated. "
            f"Fix: rewrite the Parquet file; do not read it with this reader."
        )

    out_columns, col_prov = {}, {}
    for name in names:
        sink = sinks[name]
        rec = sink.record()
        # sha256 is filled in by read_parquet once the worker thread joins.
        prov = column_provenance(
            name=name, path=p, sha256="", row_count=row_count,
            source_dtype=str(sink.arrow_type), dtype=rec["dtype"],
            nulls=sink.nulls, slices=slices,
            extra={"row_groups": int(pf.metadata.num_row_groups)})
        rec["provenance"] = prov
        out_columns[name] = rec
        col_prov[name] = prov

    return {
        "columns": out_columns,
        "column_names": list(names),
        "row_count": row_count,
        "format": "parquet",
        "schema": {name: out_columns[name]["dtype"] for name in names},
        "provenance": table_provenance(
            path=p, fmt="parquet", sha256="", row_count=row_count,
            columns=col_prov,
            extra={"row_groups": int(pf.metadata.num_row_groups),
                   "available_columns": available}),
    }
