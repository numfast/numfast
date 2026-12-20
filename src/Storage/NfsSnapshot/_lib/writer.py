# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""NFS v1 writer: one pass, page-at-a-time, atomic rename at close.

The writer owns the canonical mapping from NumFast buffers to portable
pages:

* values are stored as little-endian fixed-width buffers, booleans and
  validity as LSB-first bitmaps;
* TEXT keeps its dictionary shape (int32 codes + UTF-8 values), so restoring
  it is codes + sidecar, not a re-encode;
* invalid slots are canonicalised to zero (a null has no value), so the same
  logical column always produces the same bytes;
* timestamps stay int64 with their exact unit and timezone in the schema.

Two profiles share the format: ``fast`` writes raw pages with no
recompression, ``compact`` picks an encoding per page and compresses only
when the measurement says it pays. Pages are 64-byte aligned so a fast file
can be memory-mapped and read as numpy views.
"""

import hashlib
import os
import uuid
from pathlib import Path

import numpy as np

from . import codec as _codec
from . import encodings as _enc
from .format import (FLAG_HAS_DICTIONARY, FLAG_STREAM, FLAG_TENSOR,
                     FORMAT_NAME, HEADER_LEN, MAJOR, METADATA_VERSION, MINOR,
                     PAGE_ALIGN, align_up, crc32, dumps_metadata, fail,
                     pack_header, pack_trailer)
from .types import (FIXED_TYPES, le_view, native_dtype,
                    normalize_column, storage_dtype)

PROFILES = ("fast", "compact")

#: Page-size targets. Chosen by benchmarks/s21_storage/b5_chunk_size.py:
#: larger pages amortise metadata and syscalls; smaller pages bound lazy
#: reads and RSS. The measured knee for both profiles is 1 MiB (Fast: best
#: write time and lazy read; Compact: best size, full read and lazy read,
#: at ~18% more write time than 256 KiB). Not guesses.
FAST_PAGE_BYTES = 1 << 20
COMPACT_PAGE_BYTES = 1 << 20
MAX_PAGE_ROWS = 1 << 20

#: Compact compression is only accepted when it saves at least this much.
MIN_SAVING_BYTES = 64
MIN_SAVING_FRAC = 0.02

#: Compact-profile codec levels. zstd level 1 is the measured knee on
#: shuffled pages: within a few percent of level 3's size at 10-20x its
#: speed; zlib keeps its stdlib default; LZ4 has no level.
_CODEC_LEVEL = {"zstd": 1, "zlib": 6, "lz4": 0}


def _err(what, fix=""):
    return fail(what, fix=fix)


def _package_version():
    try:
        import numfast
        return str(numfast.__version__)
    except Exception:
        return "unknown"


def _value_rows(vals):
    if isinstance(vals, np.ndarray):
        return int(vals.shape[0])
    try:
        return len(vals)
    except TypeError:
        raise _err(f"nfs: values of type {type(vals).__name__} have no "
                   f"length") from None


def _record_rows(col, rec):
    """Row count of one record: length for a column, leading dim for tensor."""
    vals = rec["values"]
    if col["logical"] == "tensor":
        if not isinstance(vals, np.ndarray) or vals.ndim == 0:
            raise _err(f"nfs: tensor column '{col['name']}' needs a "
                       f"rank >= 1 array")
        return int(vals.shape[0])
    return _value_rows(vals)


def _as_record(rec, col):
    """Validate one column record for a block; returns a plain dict."""
    if not isinstance(rec, dict):
        raise _err(f"nfs: column '{col['name']}' record must be a dict, "
                   f"got {type(rec).__name__}")
    out = dict(rec)
    vals = out.get("values")
    if vals is None:
        vals = out["values"] = np.empty(0)
    varlen = (col["logical"] in ("text", "binary")
              and col["physical"] in ("utf8", "binary"))
    if not isinstance(vals, np.ndarray) and not varlen:
        vals = out["values"] = np.asarray(vals)
    if varlen and isinstance(vals, np.ndarray) and vals.dtype.kind not in "OU":
        raise _err(f"nfs: variable-length column '{col['name']}' needs "
                   f"strings or a dictionary body, got {vals.dtype}")
    if col["logical"] == "tensor":
        tail = list(col.get("shape") or [])[1:]
        if vals.ndim == 1 and tail and int(np.prod(tail)) and \
                vals.size % int(np.prod(tail)) == 0:
            vals = out["values"] = vals.reshape(
                (vals.size // int(np.prod(tail)), *tail))
        if list(vals.shape[1:]) != tail:
            raise _err(f"nfs: tensor column '{col['name']}' has shape "
                       f"{vals.shape}, schema tail is {tail}")
    elif isinstance(vals, np.ndarray) and vals.ndim != 1:
        raise _err(f"nfs: column '{col['name']}' values must be rank-1, "
                   f"got shape {vals.shape}")
    rows = _value_rows(vals)
    validity = out.get("validity")
    if validity is not None:
        validity = np.asarray(validity, dtype=bool)
        if validity.shape != (rows,):
            raise _err(f"nfs: column '{col['name']}' validity shape "
                       f"{validity.shape} != ({rows},)")
        out["validity"] = validity
    return out


def _canonical_values(values, validity):
    """Zero the slots under a null (a null has no value), without a needless copy."""
    if (validity is None or not isinstance(values, np.ndarray)
            or values.size == 0):
        return values
    invalid = ~validity
    if not bool(invalid.any()):
        return values
    bad = values[invalid]
    if values.dtype.kind == "f":
        dirty = bool(np.any(bad != 0)) or bool(np.any(np.isnan(bad)))
    else:
        dirty = bool(np.any(bad != 0))
    if not dirty:
        return values
    out = values.copy()
    out[invalid] = 0
    return out


class Writer:
    """Append blocks of column records, then close into one NFS v1 file."""

    def __init__(self, path, object_kind, columns, profile="fast",
                 metadata=None, extensions=None, page_bytes=None,
                 page_rows=None, block_rows=None, codecs=None,
                 atomic=True, overwrite=True, created_by=None):
        if profile not in PROFILES:
            raise _err(f"nfs: profile must be one of {PROFILES}, got "
                       f"{profile!r}")
        if object_kind not in ("series", "table", "stream", "array"):
            raise _err(f"nfs: object kind {object_kind!r} is not one of "
                       f"series/table/stream/array")
        cols = [normalize_column(c) for c in columns]
        if not cols:
            raise _err("nfs: a snapshot needs at least one column")
        if object_kind in ("series", "array") and len(cols) != 1:
            raise _err(f"nfs: a {object_kind} snapshot has exactly one "
                       f"column, got {len(cols)}")
        names = [c["name"] for c in cols]
        if len(set(names)) != len(names):
            raise _err(f"nfs: duplicate column names {names}")
        self.path = str(path)
        self.object_kind = object_kind
        self.columns = cols
        self.profile = profile
        self.metadata = dict(metadata or {})
        self.extensions = dict(extensions or {})
        try:
            dumps_metadata({"metadata": self.metadata,
                            "extensions": self.extensions})
        except (TypeError, ValueError) as e:
            raise _err(f"nfs: metadata is not JSON-serialisable ({e})",
                       fix="pass plain dict/list/str/int/float/bool/None") from None
        self.block_rows = (int(block_rows) if block_rows else None)
        if self.block_rows is not None and self.block_rows <= 0:
            raise _err(f"nfs: block_rows must be > 0, got {self.block_rows}")
        self.page_bytes = int(page_bytes) if page_bytes else (
            FAST_PAGE_BYTES if profile == "fast" else COMPACT_PAGE_BYTES)
        if self.page_bytes < 64:
            raise _err(f"nfs: page_bytes must be >= 64, got {self.page_bytes}")
        self.page_rows = int(page_rows) if page_rows else MAX_PAGE_ROWS
        avail = _codec.available()
        if codecs is None:
            codecs = ["zstd"] if profile == "compact" and avail["zstd"] else (
                ["zlib"] if profile == "compact" else [])
        self.codecs = [c for c in codecs if avail.get(c)]
        for c in codecs:
            if not avail.get(c):
                raise _err(f"nfs: codec {c!r} is not available in this process",
                           fix="install it or drop it from the codec list")
        self.atomic = bool(atomic)
        self.overwrite = bool(overwrite)
        target = Path(self.path)
        target.parent.mkdir(parents=True, exist_ok=True)
        if not self.overwrite and target.exists():
            raise _err(f"nfs: {self.path} already exists",
                       fix="pass overwrite=True or choose another path")
        self._tmp_path = None
        if self.atomic:
            self._tmp_path = str(target) + f".tmp-{os.getpid()}-{uuid.uuid4().hex[:8]}"
            self._fh = open(self._tmp_path, "w+b")
        else:
            self._fh = open(target, "w+b")
        self._fh.write(b"\x00" * HEADER_LEN)
        self._pos = HEADER_LEN
        self._pages = []
        self._dictionaries = []
        self._blocks = []
        self._rows = 0
        self._closed = False
        self._dict_index = {}
        self._dict_keep = []  # strong refs: interning keys must stay valid
        self._stats = {"blocks": 0, "rows": 0, "pages": 0, "page_raw_bytes": 0,
                       "page_stored_bytes": 0, "dictionary_entries": 0,
                       "columns": {c["name"]: {"pages": 0, "raw": 0,
                                              "stored": 0,
                                              "dictionary_entries": 0}
                                   for c in cols}}
        self.created_by = dict(created_by or {"name": "numfast",
                                              "version": _package_version()})

    # -- lifecycle ------------------------------------------------------
    @property
    def rows(self):
        return self._rows

    @property
    def blocks(self):
        return len(self._blocks)

    @property
    def stats(self):
        return dict(self._stats)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        if exc_type is None:
            self.close()
        else:
            self.abort()
        return False

    def abort(self):
        """Drop the partial file (never the previous complete snapshot)."""
        if self._closed:
            return
        self._closed = True
        try:
            self._fh.close()
        except Exception:
            pass
        if self._tmp_path and os.path.exists(self._tmp_path):
            try:
                os.remove(self._tmp_path)
            except OSError:
                pass

    # -- public append API ---------------------------------------------
    def write(self, columns):
        """Append records, split into blocks of ``block_rows`` when set."""
        recs = self._order_records(columns)
        n = self._block_rows(recs)
        if self.block_rows and n > self.block_rows:
            start = 0
            while start < n:
                stop = min(n, start + self.block_rows)
                self.write_block(self._slice_records(recs, start, stop))
                start = stop
            return
        self.write_block(recs)

    def write_block(self, columns):
        """Append one block (all columns, same length), no implicit splitting."""
        if self._closed:
            raise _err("nfs: writer is closed")
        recs = self._order_records(columns)
        n = self._block_rows(recs)
        block = {"id": len(self._blocks), "row_start": int(self._rows),
                 "rows": int(n), "columns": []}
        for j, (col, rec) in enumerate(zip(self.columns, recs)):
            block["columns"].append(self._write_column(j, col, rec, n))
        self._blocks.append(block)
        self._rows += n
        self._stats["blocks"] += 1
        self._stats["rows"] = self._rows

    def close(self):
        """Write footer + trailer, patch the header, fsync, atomic rename."""
        if self._closed:
            return self.stats
        features = set()
        if self._dictionaries:
            features.add("dictionary")
        if any(p["role"] == "validity" for p in self._pages):
            features.add("validity")
        if self.object_kind == "stream" or len(self._blocks) > 1:
            features.add("stream")
        if any(c["logical"] == "tensor" for c in self.columns):
            features.add("tensor")
        flags = 0
        if self._dictionaries:
            flags |= FLAG_HAS_DICTIONARY
        if self.object_kind == "stream" or len(self._blocks) > 1:
            flags |= FLAG_STREAM
        if any(c["logical"] == "tensor" for c in self.columns):
            flags |= FLAG_TENSOR
        meta = {
            "format": FORMAT_NAME,
            "format_version": [MAJOR, MINOR],
            "min_reader": [MAJOR, MINOR],
            "metadata_version": METADATA_VERSION,
            "endianness": "little",
            "object": self.object_kind,
            "profile": self.profile,
            "row_count": int(self._rows),
            "column_count": len(self.columns),
            "block_count": len(self._blocks),
            "schema": {"columns": self.columns},
            "pages": self._pages,
            "dictionaries": self._dictionaries,
            "blocks": self._blocks,
            "created_by": self.created_by,
            "metadata": self.metadata,
            "extensions": self.extensions,
            "required_features": sorted(features),
            "optional_features": [],
            "checksums": {"algorithm": "crc32",
                          "covers": "stored page bytes, footer bytes, "
                                    "header fields, trailer"},
            "statistics": {"pages": len(self._pages),
                           "page_raw_bytes": self._stats["page_raw_bytes"],
                           "page_stored_bytes": self._stats["page_stored_bytes"]},
        }
        raw = dumps_metadata(meta)
        footer_codec = "none"
        if self.profile == "compact" and len(raw) > 4096:
            footer_codec = "zlib"
        stored = (_codec.compress(footer_codec, raw) if footer_codec != "none"
                  else raw)
        footer_crc = crc32(stored)
        footer_offset = self._pos
        self._fh.write(stored)
        self._fh.write(pack_trailer(footer_offset, len(stored), footer_crc))
        self._fh.flush()
        self._fh.seek(0)
        # The file id is derived from the footer, not random: saving the
        # same logical data with the same writer produces the same bytes,
        # which is what makes result caching and dedup possible.
        file_id = hashlib.sha256(raw).digest()[:12]
        self._fh.write(pack_header(footer_offset, len(stored), len(raw),
                                   footer_crc, _codec.codec_id(footer_codec),
                                   flags, file_id))
        self._fh.flush()
        os.fsync(self._fh.fileno())
        self._fh.close()
        self._closed = True
        if self.atomic:
            try:
                os.replace(self._tmp_path, self.path)
            except PermissionError as e:
                try:
                    os.remove(self._tmp_path)
                except OSError:
                    pass
                raise _err(
                    f"nfs: cannot replace {self.path!r}: the destination is "
                    f"still open or memory-mapped by a reader",
                    fix="release the opened Series/Table (or open it with "
                        "mmap=False) and save again") from e
        self._stats["file_bytes"] = int(os.path.getsize(self.path))
        self._stats["footer_bytes"] = int(len(stored))
        return self.stats

    # -- internals ------------------------------------------------------
    def _order_records(self, columns):
        if isinstance(columns, dict):
            columns = [dict(rec, name=name) for name, rec in columns.items()]
        recs = list(columns)
        if len(recs) != len(self.columns):
            raise _err(f"nfs: block has {len(recs)} columns, schema has "
                       f"{len(self.columns)}")
        by_name = {}
        for rec in recs:
            if not isinstance(rec, dict) or "name" not in rec:
                raise _err("nfs: every column record needs a 'name'")
            by_name[rec["name"]] = rec
        missing = [c["name"] for c in self.columns if c["name"] not in by_name]
        if missing:
            raise _err(f"nfs: block is missing columns {missing}")
        extra = [k for k in by_name if k not in {c["name"] for c in self.columns}]
        if extra:
            raise _err(f"nfs: block has columns not in the schema {extra}")
        return [by_name[c["name"]] for c in self.columns]

    def _block_rows(self, recs):
        n = None
        for col, rec in zip(self.columns, recs):
            r = _as_record(rec, col)
            ln = _record_rows(col, r)
            if n is None:
                n = ln
            elif ln != n:
                raise _err(f"nfs: column '{col['name']}' has {ln} rows, "
                           f"first column has {n}")
        return int(n or 0)

    def _slice_records(self, recs, start, stop):
        out = []
        for col, rec in zip(self.columns, recs):
            r = dict(rec)
            r["values"] = r["values"][start:stop]
            if r.get("validity") is not None:
                r["validity"] = r["validity"][start:stop]
            out.append(r)
        return out

    def _emit_page(self, role, encoding, physical, raw, count, column=None,
                   null_count=None, mn=None, mx=None, enc_version=None,
                   force_codec=None):
        raw_mv = raw if isinstance(raw, memoryview) else memoryview(raw)
        raw_len = int(raw_mv.nbytes)
        if force_codec is not None:
            codec_name = force_codec
            stored = (raw_mv if codec_name == "none"
                      else memoryview(_codec.compress(codec_name, raw_mv)))
        else:
            codec_name, stored = self._encode_page_bytes(raw_mv)
        stored_len = int(stored.nbytes)
        pad = align_up(self._pos, PAGE_ALIGN) - self._pos
        if pad:
            self._fh.write(b"\x00" * pad)
            self._pos += pad
        offset = self._pos
        self._fh.write(stored)
        self._pos += stored_len
        pid = len(self._pages)
        page = {
            "id": pid,
            "role": role,
            "encoding": encoding,
            "encoding_version": int(enc_version or _enc.ENCODING_VERSION),
            "physical": physical,
            "codec": codec_name,
            "offset": int(offset),
            "stored_bytes": stored_len,
            "raw_bytes": raw_len,
            "count": int(count),
            "crc32": crc32(stored),
        }
        if null_count is not None:
            page["null_count"] = int(null_count)
        if mn is not None:
            page["min"] = mn
        if mx is not None:
            page["max"] = mx
        if column is not None:
            page["column"] = int(column)
        self._pages.append(page)
        self._stats["pages"] += 1
        self._stats["page_raw_bytes"] += raw_len
        self._stats["page_stored_bytes"] += stored_len
        if column is not None:
            cs = self._stats["columns"][self.columns[column]["name"]]
            cs["pages"] += 1
            cs["raw"] += raw_len
            cs["stored"] += stored_len
        return pid

    def _encode_page_bytes(self, raw):
        """(codec name, stored bytes) -- compress ONCE per candidate codec."""
        if self.profile != "compact" or not self.codecs or raw.nbytes < 128:
            return "none", raw
        best_name, best = "none", raw
        for name in self.codecs:
            try:
                c = _codec.compress(name, raw, level=_CODEC_LEVEL.get(name))
            except Exception:
                continue
            if len(c) < best.nbytes:
                best_name, best = name, memoryview(c)
        if best_name == "none":
            return "none", raw
        saving = raw.nbytes - best.nbytes
        if saving < MIN_SAVING_BYTES or saving < raw.nbytes * MIN_SAVING_FRAC:
            return "none", raw
        return best_name, best

    def _register_dictionary(self, col_index, values, code_type):
        col = self.columns[col_index]
        value_type = col.get("value_type", "utf8")
        if value_type in ("utf8", "binary"):
            offs, data = _enc.offsets_bytes(values, 4)
            offs_bytes = offs.tobytes()
            key = ("utf8", int(offs.size) - 1, len(data), crc32(offs_bytes),
                   crc32(data))
            for entry_id, k, o, d in self._dict_keep:
                if k == key and o == offs_bytes and d == data:
                    return entry_id
            offsets_page = self._emit_page(
                "dictionary_offsets", "plain", "int32", memoryview(offs),
                offs.size, column=col_index)
            data_page = self._emit_page(
                "dictionary_data", "plain", "uint8", memoryview(data),
                len(data), column=col_index)
            entry = {"id": len(self._dictionaries), "column": int(col_index),
                     "value_type": "utf8" if value_type == "utf8" else "binary",
                     "d": int(offs.size - 1), "offset_width": 4,
                     "offsets_page": int(offsets_page),
                     "data_page": int(data_page)}
            keep = (entry["id"], key, offs_bytes, data)
        elif value_type == "int64":
            arr = np.ascontiguousarray(np.asarray(values, dtype=np.int64))
            raw = le_view(arr, "int64")
            raw_bytes = raw.tobytes()
            key = ("int64", int(arr.size), crc32(raw_bytes))
            for entry_id, k, o, d in self._dict_keep:
                if k == key and o == raw_bytes and d is None:
                    return entry_id
            page = self._emit_page("dictionary_values", "plain", "int64",
                                   memoryview(arr), arr.size, column=col_index)
            entry = {"id": len(self._dictionaries), "column": int(col_index),
                     "value_type": "int64", "d": int(arr.size),
                     "values_page": int(page)}
            keep = (entry["id"], key, raw_bytes, None)
        else:
            raise _err(f"nfs: dictionary value type {value_type!r} is not "
                       f"supported")
        self._dictionaries.append(entry)
        self._dict_keep.append(keep)
        self._stats["dictionary_entries"] += 1
        self._stats["columns"][col["name"]]["dictionary_entries"] += 1
        return entry["id"]

    def _write_validity(self, col_index, validity, n):
        if validity is None:
            return None, 0
        null_count = int(n - np.count_nonzero(validity))
        if null_count == 0:
            return None, 0
        raw = _enc.pack_bitmap(validity)
        pid = self._emit_page("validity", "bitmap", "bool", raw, n,
                              column=col_index, null_count=null_count)
        return pid, null_count

    def _pick_fixed_encoding(self, values, physical):
        """(encoding name, raw bytes) for one fixed-width page.

        Fast stays raw. Compact only spends CPU when a measurement or a
        one-pass property says it pays: constant, few runs, monotonic
        integers (delta), and byte-shuffle for multi-byte lanes -- the last
        one because it makes the following codec both smaller and much
        faster, not because "more encoding" is assumed to help.
        """
        if self.profile == "fast":
            return "plain", _enc.plain_bytes(values, physical)
        n = int(values.size)
        if n and _enc.is_constant(values):
            raw = _enc.constant_encode(values)
            if raw is not None:
                return "constant", raw
        dt = storage_dtype(physical)
        if values.dtype.kind in "iu" and n >= 64:
            rle = _enc.rle_encode(values)
            if rle is not None and len(rle) < values.nbytes * 0.75:
                return "rle", rle
            if (dt.itemsize > 1 and n >= 256
                    and bool(np.all(values[1:] >= values[:-1]))):
                delta = _enc.delta_encode(values)
                if delta is not None:
                    return "delta", delta
        if dt.itemsize > 1 and n >= 256:
            return "shuffled", _enc.shuffle_encode(values, physical)
        return "plain", _enc.plain_bytes(values, physical)

    def _write_fixed_pages(self, col_index, values, physical):
        dt = storage_dtype(physical)
        isz = int(dt.itemsize)
        per_page = max(1, min(self.page_rows, self.page_bytes // isz))
        pages = []
        for start in range(0, values.size, per_page):
            chunk = np.ascontiguousarray(values[start:start + per_page])
            enc_name, raw = self._pick_fixed_encoding(chunk, physical)
            pages.append(self._emit_page("data", enc_name, physical, raw,
                                         chunk.size, column=col_index))
        return pages

    def _write_bitmap_pages(self, col_index, values):
        n = int(values.size)
        per_page = max(1, min(self.page_rows * 8, self.page_bytes * 8))
        pages = []
        for start in range(0, n, per_page):
            chunk = np.ascontiguousarray(values[start:start + per_page])
            raw = _enc.pack_bitmap(chunk)
            pages.append(self._emit_page("data", "bitmap", "bool", raw,
                                         chunk.size, column=col_index))
        return pages

    def _write_varlen_pages(self, col_index, values, offset_width,
                            validity=None):
        offs, data = _enc.offsets_bytes(values, offset_width, validity)
        n = int(offs.size - 1)
        pages = []
        start = 0
        while start < n:
            base = int(offs[start])
            stop = start + 1
            while (stop < n and int(offs[stop + 1]) - base <= self.page_bytes):
                stop += 1
            sub = np.ascontiguousarray(offs[start:stop + 1] - base)
            pages.append(self._emit_page(
                "offsets", "plain", "int32" if offset_width == 4 else "int64",
                memoryview(sub), int(sub.size), column=col_index))
            pages.append(self._emit_page(
                "data", "plain", "uint8",
                memoryview(data)[base:int(offs[stop])], int(offs[stop]) - base,
                column=col_index))
            start = stop
        if n == 0:
            pages.append(self._emit_page(
                "offsets", "plain", "int32" if offset_width == 4 else "int64",
                memoryview(np.zeros(1, np.int32 if offset_width == 4
                                    else np.int64)), 1, column=col_index))
            pages.append(self._emit_page("data", "plain", "uint8",
                                         memoryview(b""), 0, column=col_index))
        return pages, n

    def _write_column(self, col_index, col, rec, n):
        r = _as_record(rec, col)
        values = r["values"]
        validity = r.get("validity")
        if _record_rows(col, r) != n:
            raise _err(f"nfs: column '{col['name']}' has "
                       f"{_record_rows(col, r)} rows, block has {n}")
        values = _canonical_values(
            values if not isinstance(values, np.ndarray) or values.ndim == 1
            else values.reshape(-1), validity)
        logical = col["logical"]
        physical = col["physical"]
        out = {"name": col["name"], "logical": logical,
               "physical": physical, "null_count": 0,
               "encoding": "plain", "data": [], "validity": None,
               "dictionary": None}
        validity_page, null_count = self._write_validity(col_index, validity, n)
        out["validity"] = validity_page
        out["null_count"] = null_count
        if n == 0:
            out["data"] = []
            return out
        if _enc.all_null(validity, n):
            out["encoding"] = "null"
            return out
        if logical == "text" and physical == "dictionary":
            vals = r.get("dictionary")
            if vals is None:
                raise _err(f"nfs: text column '{col['name']}' needs its "
                           f"dictionary values",
                           fix="pass {'dictionary': {'values': ...}}")
            if isinstance(vals, dict):
                vals = vals.get("values")
            code_type = col.get("code_type", "int32")
            if values.dtype != native_dtype(code_type):
                raise _err(f"nfs: text column '{col['name']}' codes are "
                           f"{values.dtype}, schema says {code_type}")
            did = self._register_dictionary(col_index, vals, code_type)
            d = self._dictionaries[did]["d"]
            if d == 0:
                if values.size and int(values.max()) != 0:
                    raise _err(f"nfs: text column '{col['name']}' has an "
                               f"empty dictionary but code {int(values.max())}")
            elif values.size and int(values.max()) >= d:
                raise _err(f"nfs: text column '{col['name']}' code "
                           f"{int(values.max())} is outside dictionary D={d}")
            out["dictionary"] = int(did)
            out["encoding"] = "dictionary"
            out["data"] = self._write_fixed_pages(col_index, values, code_type)
        elif logical == "text" and physical == "utf8":
            pages, _ = self._write_varlen_pages(col_index, values,
                                               col.get("offset_width", 4),
                                               validity)
            out["encoding"] = "offsets"
            out["data"] = pages
        elif logical == "binary":
            pages, _ = self._write_varlen_pages(col_index, values,
                                               col.get("offset_width", 4),
                                               validity)
            out["encoding"] = "offsets"
            out["data"] = pages
        elif logical == "bool":
            out["data"] = self._write_bitmap_pages(col_index, values)
            out["encoding"] = "bitmap"
        elif logical == "null":
            out["encoding"] = "null"
        elif logical == "tensor":
            arr = np.ascontiguousarray(values).reshape(n, -1)
            if validity is not None and not bool(validity.all()):
                arr = arr.copy()
                arr[~validity] = 0
            elems = int(arr.shape[1]) if arr.ndim > 1 else 1
            isz = int(storage_dtype(physical).itemsize)
            per_rows = max(1, min(self.page_rows,
                                 self.page_bytes // max(1, isz * elems)))
            pages = []
            for start in range(0, n, per_rows):
                chunk = np.ascontiguousarray(arr[start:start + per_rows]).ravel()
                enc_name, raw = self._pick_fixed_encoding(chunk, physical)
                pages.append(self._emit_page("data", enc_name, physical, raw,
                                             chunk.size, column=col_index))
            out["data"] = pages
            out["encoding"] = "plain"
        else:
            if physical not in FIXED_TYPES:
                raise _err(f"nfs: column '{col['name']}' logical {logical} "
                           f"has unsupported physical {physical}")
            out["data"] = self._write_fixed_pages(col_index, values, physical)
            mn, mx = _enc.min_max(values, validity)
            out["min"], out["max"] = mn, mx
        return out


SCHEMA_FIELDS = ("physical", "value_type", "code_type", "offset_width",
                 "unit", "timezone", "shape", "nullable", "metadata")


def schema_from_records(columns):
    """Column records -> the schema list a Writer needs (no data copied)."""
    recs = list(columns.values()) if isinstance(columns, dict) else list(columns)
    schema = []
    for rec in recs:
        if not isinstance(rec, dict) or "name" not in rec or "logical" not in rec:
            raise _err("nfs: every column record needs 'name' and 'logical'")
        col = {"name": rec["name"], "logical": rec["logical"]}
        for k in SCHEMA_FIELDS:
            if k in rec:
                col[k] = rec[k]
        schema.append(col)
    return schema


def write_snapshot(path, object_kind, columns, profile="fast", block_rows=None,
                   metadata=None, extensions=None, page_bytes=None,
                   page_rows=None, codecs=None, atomic=True, overwrite=True):
    """One-shot write: schema from the column records, then close."""
    if not columns:
        raise _err("nfs: write_snapshot needs at least one column record")
    recs = list(columns.values()) if isinstance(columns, dict) else list(columns)
    schema = schema_from_records(recs)
    w = Writer(path, object_kind, schema, profile=profile,
               metadata=metadata, extensions=extensions,
               page_bytes=page_bytes, page_rows=page_rows,
               block_rows=block_rows, codecs=codecs, atomic=atomic,
               overwrite=overwrite)
    try:
        w.write(recs)
        return w.close()
    except BaseException:
        w.abort()
        raise
