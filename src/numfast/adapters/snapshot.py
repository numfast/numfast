# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""NFS v1 adapter: Series/Table/ndarray <-> portable column records.

This is the numfast boundary of the NfsSnapshot Extension. It adds no file
logic of its own: it hands the engine's own buffers (values, validity,
dictionary codes + UTF-8 body, timestamp unit) to the extension and rebuilds
Series/Table from the records that come back.

What is preserved exactly:
  * numeric lanes, bool masks and the validity sidecar (bitmap -> bool);
  * TEXT stays dictionary-shaped: int32 codes plus the D UTF-8 values, no
    re-encode of N rows (D-scale materialization only);
  * timestamp int64 with its unit (converted to microseconds exactly, or a
    named refusal) and timezone recorded in the schema;
  * each column's NumFast Schema record (scale/offset/auto/unit) as column
    metadata, so a restored Series reports the same schema.
Nothing stores a pointer, an object id or a native object layout.
"""

from collections.abc import Mapping

import numpy as np

from .._lib.series import Series, TIMESTAMP_UNIT
from .._lib.table import Table

#: Micosecond factors, exact by definition (a second is 1e6 us).
_UNIT_TO_US = {"s": 1_000_000, "ms": 1_000, "us": 1, "ns": None}


def _kernel():
    import numfast as nf
    return nf.get_kernel()


def _i64_bound():
    return 2 ** 63 - 1


def _to_us(values, unit, name):
    """int64 timestamp values in ``unit`` -> exact microseconds."""
    unit = unit or TIMESTAMP_UNIT
    if unit == TIMESTAMP_UNIT:
        return np.asarray(values, dtype=np.int64)
    v = np.asarray(values, dtype=np.int64)
    if unit == "ns":
        bad = v % 1000 != 0
        if bad.any():
            i = int(np.flatnonzero(bad)[0])
            raise ValueError(
                f"open: timestamp column '{name}' has nanosecond value {int(v[i])}"
                " that is not a whole microsecond. Fix: round at the source; "
                "NumFast timestamps are int64 microseconds.")
        return v // 1000
    factor = _UNIT_TO_US.get(unit)
    if factor is None:
        raise ValueError(
            f"open: timestamp column '{name}' unit {unit!r} is not one of "
            "s/ms/us/ns. Fix: convert it to microseconds before saving.")
    lim = _i64_bound() // factor
    bad = (v > lim) | (v < -lim)
    if bad.any():
        i = int(np.flatnonzero(bad)[0])
        raise ValueError(
            f"open: timestamp column '{name}' value {int(v[i])} ({unit}) "
            "overflows int64 microseconds. Fix: store it in a wider unit "
            "or split the column.")
    return v * factor


def _series_record(s):
    """Series -> one NFS v1 column record (no data copy)."""
    logical = s.dtype
    rec = {"name": s.name, "logical": logical, "values": s._values,
           "validity": s._validity,
           "metadata": {"numfast_schema": dict(s._schema)}}
    if logical == "text":
        rec["physical"] = "dictionary"
        rec["value_type"] = "utf8"
        rec["code_type"] = "int32"
        rec["dictionary"] = {"values": s._sidecar["values"]}
    elif logical == "timestamp":
        rec["unit"] = s._schema.get("unit", TIMESTAMP_UNIT)
        rec["timezone"] = s._schema.get("timezone")
    return rec


def _records(obj):
    if isinstance(obj, Series):
        return "series", [_series_record(obj)]
    if isinstance(obj, Table):
        return "table", [_series_record(obj.column(n)) for n in obj.names]
    if isinstance(obj, np.ndarray):
        if obj.ndim == 0:
            raise ValueError(
                "save: a 0-d array has no row dimension. Fix: save it as "
                "np.reshape(arr, (1,)) or a one-column Table.")
        if obj.dtype == np.dtype(bool):
            # bool has no fixed-width numeric lane in the file (it is a
            # bitmap for logical bool columns); a dense array is just bytes.
            values = obj.view(np.uint8)
            physical = "uint8"
        else:
            values = obj
            physical = str(obj.dtype).lstrip("<>=|")
        return "array", [{
            "name": "array", "logical": "tensor",
            "physical": physical,
            "values": values, "shape": [int(d) for d in obj.shape],
            "metadata": {"numpy_dtype": obj.dtype.str}}]
    raise ValueError(
        f"save: expected Series, Table or numpy.ndarray, got "
        f"{type(obj).__name__}. Fix: pass a NumFast object.")


def save(kernel, obj, path, profile="fast", block_rows=None, page_bytes=None,
         page_rows=None, codecs=None, metadata=None, atomic=True,
         overwrite=True, as_stream=False):
    """Write Series/Table/ndarray to one NFS v1 file; returns its stats."""
    kind, recs = _records(obj)
    if as_stream:
        kind = "stream"
    meta = {"numfast": {"version": _pkg_version(), "object_kind": kind,
                        "writer": "nf.save"}}
    if metadata:
        meta["user"] = dict(metadata)
    a = kernel.alias
    return a["nfs_snapshot_write"](
        str(path), kind, recs, profile=profile, block_rows=block_rows,
        metadata=meta, page_bytes=page_bytes, page_rows=page_rows,
        codecs=codecs, atomic=atomic, overwrite=overwrite)


def _pkg_version():
    try:
        import numfast
        return str(numfast.__version__)
    except Exception:
        return "unknown"


def _schema_metadata(col, name=None):
    """Metadata of one schema entry, validated as an object."""
    md = (col or {}).get("metadata") or {}
    if not isinstance(md, Mapping):
        raise ValueError(
            f"nfs: column '{name}' schema metadata must be an object, got "
            f"{type(md).__name__}")
    return md


def _saved_schema(rec):
    sch = _schema_metadata(rec.get("schema"), rec.get("name")).get(
        "numfast_schema")
    return sch if isinstance(sch, dict) else None


def _text_values(kernel, rec):
    d = rec["dictionary"]
    dd = int(d["d"])
    if dd == 0:
        return [""] if len(rec["values"]) else []
    if d.get("value_type") == "int64":
        return [str(int(v)) for v in np.asarray(d["values"])[:dd]]
    offs = np.asarray(d["offsets"], dtype=np.int64)
    data = bytes(d["data"])
    if offs.size != dd + 1 or int(offs[-1]) != len(data):
        raise ValueError(
            "open: dictionary offsets do not match their data. Fix: the file "
            "is corrupt; regenerate it.")
    # The native body carrier: offsets + UTF-8 data, no D Python strings.
    return kernel.alias["dictionary_body"](data, offs.astype(np.int32))


def _series_from_record(kernel, rec):
    logical = rec["logical"]
    name = rec["name"]
    validity = rec.get("validity")
    schema = _saved_schema(rec)
    if logical == "text":
        if rec.get("dictionary") is not None:
            values = _text_values(kernel, rec)
            return Series(kernel, name, rec["values"], "text",
                          validity=validity, sidecar={"values": values},
                          schema=schema)
        if isinstance(rec["values"], np.ndarray):
            # Dictionary-shaped codes with no dictionary page: an all-null
            # column (the writer stores no values for it). The empty-string
            # placeholder is the existing all-null convention.
            values = [""] if len(rec["values"]) else []
            return Series(kernel, name, rec["values"], "text",
                          validity=validity, sidecar={"values": values},
                          schema=schema)
        enc = kernel.alias["dict_encode_arrow"](
            np.asarray(rec["values"], dtype=object), materialize_values=False)
        valid = enc.get("validity")
        if validity is not None:
            merged = (np.asarray(valid, dtype=bool) & validity
                      if valid is not None else validity)
        else:
            merged = valid
        from .numpy import _text_series
        return _text_series(kernel, name, enc, len(rec["values"]),
                            validity=(None if merged is None
                                      else np.ascontiguousarray(merged)))
    if logical == "timestamp":
        values = _to_us(rec["values"], rec.get("unit"), name)
        sch = dict(schema or {"name": name, "logical": "timestamp",
                              "physical": "int64", "scale": 1, "offset": 0,
                              "auto": True, "encoding": {"type": "auto"}})
        sch.update(logical="timestamp", unit=TIMESTAMP_UNIT)
        if rec.get("timezone"):
            sch["timezone"] = rec["timezone"]
        return Series(kernel, name, values, "timestamp", validity=validity,
                      schema=sch)
    if logical in ("bool", "int32", "int64", "float32", "float64",
                   "int8", "int16", "uint8", "uint16", "uint32", "uint64",
                   "float16"):
        return Series(kernel, name, rec["values"], logical,
                      validity=validity, schema=schema)
    if logical == "binary":
        raise ValueError(
            f"open: column '{name}' is binary, which has no NumFast Series "
            "lane. Fix: read it with the NFS v1 extension API, or decode it to "
            "text before ingesting.")
    if logical == "null":
        raise ValueError(
            f"open: column '{name}' is an untyped NULL column. Fix: give it a "
            "logical type when writing (an all-null text/int column keeps its "
            "type and is readable).")
    raise ValueError(
        f"open: column '{name}' has logical type {logical!r}, which this "
        "NumFast version does not know. Fix: upgrade numfast.")


def _table_from_records(kernel, recs):
    cols = {}
    for rec in recs:
        cols[rec["name"]] = _series_from_record(kernel, rec)
    return Table(kernel, cols)


def _obj_from_result(kernel, res):
    schema = res.get("schema") or []
    order = list(res["columns"])
    if res["object"] == "series":
        return _series_from_record(kernel, res["columns"][order[0]])
    if res["object"] == "array":
        rec = res["columns"][order[0]]
        arr = np.asarray(rec["values"])
        full = list(schema[0].get("shape") or [])
        try:
            arr = arr.reshape(full)
        except ValueError:
            raise ValueError(
                f"open: array is {arr.shape} ({arr.size} values) but its "
                f"schema says {full}. Fix: the file is corrupt; regenerate "
                "it.") from None
        want = _schema_metadata(schema[0], schema[0].get("name")).get(
            "numpy_dtype")
        if want and arr.dtype.str != want:
            arr = arr.view(np.dtype(want))
        return arr
    return _table_from_records(kernel, [res["columns"][n] for n in order])


def open_file(kernel, path, columns=None, rows=None, mmap=True,
              cache_bytes=None, verify=True):
    """Open an NFS v1 file: Series, Table, ndarray or a block Stream."""
    a = kernel.alias
    kw = {"mmap_read": bool(mmap), "verify": bool(verify),
          "columns": columns}
    if cache_bytes is not None:
        kw["cache_bytes"] = int(cache_bytes)
    handle = a["nfs_snapshot_open"](str(path), **kw)
    info = a["nfs_snapshot_info"](handle)
    if info["object"] == "stream":
        if rows is not None:
            raise ValueError(
                "open: a stream is a block sequence, not one table; a row "
                "range has no meaning. Fix: iterate the blocks or call "
                "read_all() and slice the result.")
        return NfsStream(kernel, handle, info, selected=columns)
    rs, re_ = (None, None) if rows is None else (int(rows[0]), int(rows[1]))
    try:
        res = a["nfs_snapshot_read"](handle, None, rs, re_)
    finally:
        # Page arrays returned by the read keep their backing mmap/bytes
        # alive as numpy bases; the reader itself can go.
        info = a["nfs_snapshot_info"](handle)
        a["nfs_snapshot_close"](handle)
    obj = _obj_from_result(kernel, res)
    # Observability hook for benchmarks/diagnostics: exact page copy
    # accounting of THIS read (zero-copy vs materialized bytes) and the
    # file's own metadata (used for identity binding by the agent workflow).
    try:
        obj._nfs_stats = info["stats"]
        obj._nfs_info = {"path": info["path"], "metadata": info["metadata"],
                         "row_count": info["row_count"],
                         "file_bytes": info["file_bytes"],
                         "profile": info["profile"],
                         "columns": info["columns"]}
    except AttributeError:
        pass
    return obj


def open_stream(kernel, path, budget_frac=0.25, force_lazy=False):
    """Block-sequence view of an NFS v1 file (always lazy)."""
    a = kernel.alias
    handle = a["nfs_snapshot_open"](str(path), mmap_read=True, verify=True)
    info = a["nfs_snapshot_info"](handle)
    return NfsStream(kernel, handle, info, budget_frac=budget_frac)


class NfsStream:
    """Iterate blocks of an NFS v1 file as Tables; bounded memory."""

    def __init__(self, kernel, handle, info, budget_frac=0.25, selected=None):
        self._kernel = kernel
        self._handle = handle
        self._info = info
        self._budget_frac = float(budget_frac)
        self._selected = None if selected is None else list(selected)
        self._closed = False
        self._last_stats = {}

    @property
    def path(self):
        return self._info["path"]

    @property
    def mode(self):
        return "lazy"

    @property
    def columns(self):
        if self._selected is not None:
            return list(self._selected)
        return [c["name"] for c in self._info["columns"]]

    @property
    def nblocks(self):
        return int(self._info["block_count"])

    @property
    def row_count(self):
        return int(self._info["row_count"])

    @property
    def profile(self):
        return self._info["profile"]

    def __len__(self):
        return self.nblocks

    def read_block(self, idx):
        a = self._kernel.alias
        recs = a["nfs_snapshot_read_block"](self._handle, int(idx))
        self._last_stats = a["nfs_snapshot_info"](self._handle)["stats"]
        order = [c["name"] for c in self._info["columns"]
                 if c["name"] in recs]
        return _table_from_records(self._kernel, [recs[n] for n in order])

    @property
    def stats(self):
        """Live page/copy counters of this stream (last snapshot if closed)."""
        if self._closed:
            return dict(self._last_stats)
        return self._kernel.alias["nfs_snapshot_info"](self._handle)["stats"]

    def read_all(self):
        """Merge every block into one Table (materializes the whole file)."""
        a = self._kernel.alias
        res = a["nfs_snapshot_read"](self._handle)
        return _obj_from_result(self._kernel, res)

    def __iter__(self):
        for i in range(self.nblocks):
            yield self.read_block(i)

    def plan(self, budget_frac=0.10):
        """Chunk plan from the RAM budget: blocks per chunk, no hardcode."""
        try:
            import psutil
            avail = int(psutil.virtual_memory().available)
        except Exception:
            avail = 4 * 1024 ** 3
        n = max(1, self.nblocks)
        avg = max(1, int(self._info["file_bytes"] // n))
        budget = int(avail * float(budget_frac))
        per = max(1, min(n, budget // avg))
        return {"mode": "lazy", "avail_bytes": int(avail),
                "budget_bytes": int(budget), "avg_block_bytes": int(avg),
                "blocks_per_chunk": int(per),
                "nchunks": int((n + per - 1) // per), "nblocks": int(n)}

    def close(self):
        if not self._closed:
            try:
                self._last_stats = self._kernel.alias[
                    "nfs_snapshot_info"](self._handle)["stats"]
            except Exception:  # noqa: BLE001 - closing must never fail on stats
                self._last_stats = {}
            self._closed = True
            self._kernel.alias["nfs_snapshot_close"](self._handle)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False

    def __repr__(self):
        return (f"NfsStream({self.path!r}, blocks={self.nblocks}, "
                f"rows={self.row_count}, profile={self.profile!r})")
