# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""NFS v1 reader: footer-resident index, lazy pages, bounded decoded cache.

Open cost is the footer (schema + page directory), not the data. A page is
read only when a selected column/row range needs it, and then it is either:

* a zero-copy view -- fast profile, uncompressed, memory-mapped file -- or
* a decoded buffer kept in a bounded LRU cache (compressed pages and
  non-mmap reads), so a second access costs nothing and RSS stays bounded.

Integrity is checked where the bytes are used: header/trailer/footer CRCs at
open, a per-page CRC before decoding, and exact length/offset/count checks
before any buffer is handed to numpy. A corrupt file raises a named
``NfsFormatError``; it never returns a plausible-looking wrong array.
"""

import mmap
import os
import threading
from collections import OrderedDict

import numpy as np

from . import codec as _codec
from . import encodings as _enc
from .format import (FORMAT_NAME, HEADER_LEN, MAX_BLOCKS, MAX_COLUMNS,
                     MAX_FOOTER_RAW, MAX_FOOTER_STORED, MAX_PAGES,
                     MAX_PAGE_RAW, METADATA_VERSION, NfsFormatError, PAGE_ALIGN,
                     TRAILER_LEN, check_footer_limits, check_reader_version,
                     checked_window, crc32, fail, loads_metadata, read_header,
                     read_trailer)
from .types import (FIXED_TYPES, KNOWN_TYPES, native_dtype, normalize_column, storage_dtype, to_native)

KNOWN_FEATURES = {"dictionary", "validity", "stream", "tensor", "timestamp"}
PROFILE_NAMES = ("fast", "compact")

#: Absolute cap on one page's element/bit count. Together with the decoded
#: byte bound below it stops a CRC-valid footer from declaring, say, a
#: constant page of 2^40 values (a 4 TiB np.repeat) before any allocation.
MAX_PAGE_COUNT = 1 << 31

#: Default decompressed-page cache. One number for every workload: large
#: enough for several pages of a wide table, small enough to bound RSS.
DEFAULT_CACHE_BYTES = 64 << 20


class Reader:
    """Random-access reader over one NFS v1 file."""

    def __init__(self, path, mmap_read=True, cache_bytes=DEFAULT_CACHE_BYTES,
                 verify=True, columns=None):
        self.path = str(path)
        self.verify = bool(verify)
        self.cache_bytes = max(0, int(cache_bytes))
        self._lock = threading.RLock()
        self._cache = OrderedDict()
        self._cache_used = 0
        self._stats = {"page_reads": 0, "bytes_read": 0,
                       "bytes_decompressed": 0, "cache_hits": 0,
                       "cache_misses": 0, "zero_copy_pages": 0,
                       "materialized_pages": 0, "bytes_materialized": 0,
                       "blocks_read": 0, "columns_read": 0}
        self._mmap = None
        self._fh = open(self.path, "rb")
        try:
            self._file_size = os.fstat(self._fh.fileno()).st_size
            self._parse()
            if mmap_read:
                try:
                    self._mmap = mmap.mmap(self._fh.fileno(), 0,
                                           access=mmap.ACCESS_READ)
                except (OSError, ValueError):
                    self._mmap = None
        except BaseException:
            self._fh.close()
            raise
        if columns is not None:
            self.select_columns(columns)

    # -- open-time validation -------------------------------------------
    def _parse(self):
        size = self._file_size
        if size < HEADER_LEN + TRAILER_LEN:
            raise fail(f"nfs: file is {size} bytes, smaller than the "
                       f"{HEADER_LEN + TRAILER_LEN}-byte minimum: incomplete file",
                       fix="the writer did not finish; regenerate the file")
        self._fh.seek(0)
        self.header = read_header(self._fh.read(HEADER_LEN))
        self._fh.seek(size - TRAILER_LEN)
        self.trailer = read_trailer(self._fh.read(TRAILER_LEN))
        for k in ("footer_offset", "footer_stored", "footer_crc"):
            if self.header[k] != self.trailer[k]:
                raise fail(f"nfs: header and trailer disagree on {k}: "
                           f"{self.header[k]} != {self.trailer[k]}",
                           fix="the file is corrupt")
        # Footer sizes are untrusted header fields: cap stored and raw BEFORE
        # reading the stored window (its length becomes a buffer) and before
        # any decompression, so a corrupt 8-byte field cannot become an
        # allocation.
        stored_sz, raw_sz = check_footer_limits(
            self.header["footer_stored"], self.header["footer_raw"])
        foff, flen = checked_window(self.header["footer_offset"], stored_sz,
                                    size, "footer", low=HEADER_LEN)
        if foff + flen + TRAILER_LEN != size:
            raise fail(f"nfs: footer window {foff}+{flen} does not end at "
                       f"the trailer (file {size} bytes)",
                       fix="the file is truncated or has trailing garbage")
        codec_name = _codec.codec_name(self.header["footer_codec"])
        if codec_name not in _codec.CODEC_IDS:
            raise fail(f"nfs: footer codec id {self.header['footer_codec']} "
                       f"is unknown", fix="upgrade numfast")
        if codec_name == "none" and stored_sz != raw_sz:
            raise fail(f"nfs: uncompressed footer is {stored_sz} stored "
                       f"bytes but declares {raw_sz} raw bytes",
                       fix="the metadata is corrupt")
        self._footer_offset = foff
        stored = self._read_at(foff, flen)
        if crc32(stored) != self.header["footer_crc"]:
            raise fail("nfs: footer checksum mismatch",
                       fix="the file is corrupt; regenerate it")
        raw = _codec.decompress(codec_name, stored, raw_sz)
        meta = loads_metadata(raw, "footer")
        if not isinstance(meta, dict):
            raise fail("nfs: footer is not a JSON object")
        self.meta = meta
        if meta.get("format") != FORMAT_NAME:
            raise fail(f"nfs: footer format {meta.get('format')!r} != "
                       f"{FORMAT_NAME!r}",
                       fix="pass an NFS v1 snapshot")
        mver = meta.get("metadata_version")
        if mver != METADATA_VERSION:
            raise fail(f"nfs: footer metadata_version {mver!r} is not "
                       f"supported by this reader (supports "
                       f"{METADATA_VERSION})", fix="upgrade numfast")
        self.file_version, self.min_reader = check_reader_version(
            self.header, meta)
        req = meta.get("required_features") or []
        if not isinstance(req, list):
            raise fail("nfs: required_features must be a list")
        bad = [f for f in req if not isinstance(f, str)]
        if bad:
            raise fail(f"nfs: required_features entries must be strings, "
                       f"got {bad!r}")
        unknown = [f for f in req if f not in KNOWN_FEATURES]
        if unknown:
            raise fail(f"nfs: file requires features this reader does not "
                       f"implement: {unknown}",
                       fix="upgrade numfast")
        self.object = meta.get("object")
        if self.object not in ("series", "table", "stream", "array"):
            raise fail(f"nfs: unknown object kind {self.object!r}")
        self.profile = meta.get("profile")
        if self.profile not in PROFILE_NAMES:
            raise fail(f"nfs: unknown profile {self.profile!r}")
        if meta.get("endianness") != "little":
            raise fail(f"nfs: endianness {meta.get('endianness')!r} is not "
                       f"'little'")
        schema = meta.get("schema")
        if not isinstance(schema, dict) or not isinstance(
                schema.get("columns"), list):
            raise fail("nfs: footer has no schema.columns list")
        cols = schema["columns"]
        if not cols or len(cols) > MAX_COLUMNS:
            raise fail(f"nfs: column count {len(cols)} is outside 1..{MAX_COLUMNS}")
        self.columns = [normalize_column(c, strict=False) for c in cols]
        names = [c["name"] for c in self.columns]
        if len(set(names)) != len(names):
            raise fail(f"nfs: duplicate column names {names}")
        self._col_index = {n: i for i, n in enumerate(names)}
        if meta.get("column_count") not in (None, len(cols)):
            raise fail(f"nfs: column_count {meta.get('column_count')} != "
                       f"{len(cols)}")
        self.row_count = meta.get("row_count")
        if (not isinstance(self.row_count, int)
                or isinstance(self.row_count, bool) or self.row_count < 0):
            raise fail(f"nfs: row_count {self.row_count!r} is not a "
                       f"non-negative int")
        self.pages = meta.get("pages")
        if not isinstance(self.pages, list) or len(self.pages) > MAX_PAGES:
            raise fail("nfs: pages must be a list within the limit")
        self._validate_pages()
        self.dictionaries = meta.get("dictionaries") or []
        if not isinstance(self.dictionaries, list):
            raise fail("nfs: dictionaries must be a list")
        for i, d in enumerate(self.dictionaries):
            if not isinstance(d, dict):
                raise fail(f"nfs: dictionary {i} is not an object")
            if d.get("id") not in (None, i):
                raise fail(f"nfs: dictionary {i} has id {d.get('id')}")
            dd = d.get("d")
            if (not isinstance(dd, int) or isinstance(dd, bool) or dd < 0):
                raise fail(f"nfs: dictionary {i} has bad size d={dd!r}")
            vt = d.get("value_type")
            if not isinstance(vt, str) or not vt:
                raise fail(f"nfs: dictionary {i} needs a string value_type, "
                           f"got {vt!r}")
            ow = d.get("offset_width")
            if ow is not None and ow not in (4, 8):
                raise fail(f"nfs: dictionary {i} offset_width {ow!r} is not "
                           f"4 or 8")
            # The page references a dictionary NEEDS are decided by its value
            # type. They are validated here, not left optional: later code
            # (_validate_page_counts, _dictionary) indexes them directly.
            needed = (("offsets_page", "data_page")
                      if vt in ("utf8", "binary")
                      else ("values_page",) if vt == "int64" else ())
            for k in ("offsets_page", "data_page", "values_page"):
                if k in d:
                    self._page_ref(d[k], f"dictionary {i} {k}")
                elif k in needed:
                    raise fail(f"nfs: dictionary {i} ({vt}) has no {k}",
                               fix="the metadata is corrupt")
            col = d.get("column")
            if col is not None and (not isinstance(col, int)
                                    or isinstance(col, bool) or col < 0
                                    or col >= len(self.columns)):
                raise fail(f"nfs: dictionary {i} references column {col!r}, "
                           f"schema has {len(self.columns)}")
        blocks = meta.get("blocks")
        if not isinstance(blocks, list) or len(blocks) > MAX_BLOCKS:
            raise fail("nfs: blocks must be a list within the limit")
        self.blocks = blocks
        rows = 0
        starts = []
        for i, b in enumerate(blocks):
            starts.append(rows)
            if not isinstance(b, dict):
                raise fail(f"nfs: block {i} is not an object")
            br = b.get("rows")
            if (not isinstance(br, int) or isinstance(br, bool) or br < 0):
                raise fail(f"nfs: block {i} rows {br!r} is not a "
                           f"non-negative int")
            if br > MAX_PAGE_COUNT:
                raise fail(f"nfs: block {i} rows {br} exceeds the "
                           f"{MAX_PAGE_COUNT}-row block limit",
                           fix="the metadata is corrupt")
            if b.get("row_start") not in (None, rows):
                raise fail(f"nfs: block {i} row_start {b.get('row_start')} "
                           f"!= cumulative {rows}")
            bcols = b.get("columns")
            if not isinstance(bcols, list) or len(bcols) != len(self.columns):
                raise fail(f"nfs: block {i} has "
                           f"{len(bcols) if isinstance(bcols, list) else bcols} "
                           f"column entries, schema has {len(self.columns)}")
            for j, ent in enumerate(bcols):
                if ent is None:
                    continue
                if not isinstance(ent, dict):
                    raise fail(f"nfs: block {i} column {j} is not an object")
                data = ent.get("data")
                if data is None:
                    data = []
                if not isinstance(data, list):
                    raise fail(f"nfs: block {i} column {j} data must be a "
                               f"list of page ids, got "
                               f"{type(data).__name__}")
                for pid in data:
                    self._page_ref(pid, f"block {i} column {j} data")
                validity = ent.get("validity")
                if validity is not None:
                    self._page_ref(validity, f"block {i} column {j} validity")
                nc = ent.get("null_count")
                if nc is not None and (not isinstance(nc, int)
                                       or isinstance(nc, bool) or nc < 0
                                       or nc > br):
                    raise fail(f"nfs: block {i} column {j} null_count "
                               f"{nc!r} is invalid for {br} rows")
                if ent.get("dictionary") is not None:
                    did = ent["dictionary"]
                    if (not isinstance(did, int) or isinstance(did, bool)
                            or did < 0 or did >= len(self.dictionaries)):
                        raise fail(f"nfs: block {i} column {j} references "
                                   f"dictionary {did!r}, file has "
                                   f"{len(self.dictionaries)}")
            rows += br
        if rows != self.row_count:
            raise fail(f"nfs: blocks sum to {rows} rows, footer says "
                       f"{self.row_count}",
                       fix="the metadata is corrupt")
        self._block_starts = starts
        self._block_rows = rows
        self._validate_page_counts()
        self._selected = None
        self._closed = False

    def _validate_pages(self):
        """Page directory, in three phases per page.

        1. fields: presence, type, range and the file window;
        2. shape: the declared encoding/physical/count/raw sizes must
           describe the same bytes (a contradiction is refused here);
        3. decode size: the count cannot expand past the page cap.

        Nothing that consumes a field runs before the field is validated.
        """
        for i, p in enumerate(self.pages):
            self._validate_page_fields(i, p)
            self._validate_page_shape(i, p)
            self._check_page_decode_size(i, p, int(p["count"]))

    def _validate_page_fields(self, i, p):
        if not isinstance(p, dict):
            raise fail(f"nfs: page {i} is not an object")
        pid = p.get("id")
        if (not isinstance(pid, int) or isinstance(pid, bool) or pid != i):
            raise fail(f"nfs: page {i} has id {pid!r}, expected {i}")
        for key in ("role", "encoding", "physical", "codec"):
            v = p.get(key)
            if not isinstance(v, str) or not v:
                raise fail(f"nfs: page {i} needs a non-empty string {key}, "
                           f"got {v!r}")
        ev = p.get("encoding_version")
        if (not isinstance(ev, int) or isinstance(ev, bool) or ev < 1):
            raise fail(f"nfs: page {i} encoding_version {ev!r} is invalid")
        off, stored = p.get("offset"), p.get("stored_bytes")
        if (not isinstance(off, int) or isinstance(off, bool)
                or not isinstance(stored, int) or isinstance(stored, bool)):
            raise fail(f"nfs: page {i} offset/stored_bytes must be integers, "
                       f"got {off!r}/{stored!r}")
        if stored > MAX_PAGE_RAW:
            raise fail(f"nfs: page {i} stored_bytes {stored} exceeds the "
                       f"{MAX_PAGE_RAW}-byte page limit",
                       fix="the metadata is corrupt")
        off, stored = checked_window(off, stored, self._footer_offset,
                                     f"page {i}", low=HEADER_LEN)
        if off % PAGE_ALIGN:
            raise fail(f"nfs: page {i} offset {off} is not {PAGE_ALIGN}-byte "
                       f"aligned", fix="the metadata is corrupt")
        raw = p.get("raw_bytes")
        if (not isinstance(raw, int) or isinstance(raw, bool) or raw < 0
                or raw > MAX_PAGE_RAW):
            raise fail(f"nfs: page {i} raw_bytes {raw!r} is invalid")
        cnt = p.get("count")
        if (not isinstance(cnt, int) or isinstance(cnt, bool) or cnt < 0):
            raise fail(f"nfs: page {i} count {cnt!r} is invalid")
        if cnt > MAX_PAGE_COUNT:
            raise fail(f"nfs: page {i} count {cnt} exceeds the "
                       f"{MAX_PAGE_COUNT}-element page limit",
                       fix="the metadata is corrupt")
        crc = p.get("crc32")
        if (not isinstance(crc, int) or isinstance(crc, bool) or crc < 0
                or crc > 0xFFFFFFFF):
            raise fail(f"nfs: page {i} crc32 {crc!r} is invalid")
        nc = p.get("null_count")
        if nc is not None and (not isinstance(nc, int) or isinstance(nc, bool)
                               or nc < 0 or nc > cnt):
            raise fail(f"nfs: page {i} null_count {nc!r} is invalid")

    def _validate_page_shape(self, i, p):
        """The encoding, physical type, count and raw size must agree."""
        enc, phys = p["encoding"], p["physical"]
        raw, stored = int(p["raw_bytes"]), int(p["stored_bytes"])
        cnt = int(p["count"])
        if p["codec"] == "none" and stored != raw:
            raise fail(f"nfs: page {i} stores {stored} bytes but declares "
                       f"{raw} raw bytes with codec 'none'",
                       fix="the metadata is corrupt")
        fixed = FIXED_TYPES.get(phys)
        if enc == "bitmap":
            need = (cnt + 7) // 8
            if raw != need:
                raise fail(f"nfs: page {i} is a bitmap of {cnt} bits but "
                           f"declares {raw} bytes (needs {need})",
                           fix="the metadata is corrupt")
            if phys != "bool" and phys in KNOWN_TYPES:
                raise fail(f"nfs: page {i} is a bitmap of physical {phys!r}",
                           fix="the metadata is corrupt")
        elif enc == "null":
            if raw != 0:
                raise fail(f"nfs: null page {i} declares {raw} raw bytes",
                           fix="the metadata is corrupt")
        elif enc in ("plain", "delta", "shuffled"):
            if fixed is not None and raw != cnt * int(fixed.itemsize):
                raise fail(f"nfs: page {i} ({enc} {phys}) has {raw} bytes, "
                           f"{cnt} values need {cnt * int(fixed.itemsize)}",
                           fix="the metadata is corrupt")
        elif enc == "constant":
            if fixed is not None and raw != int(fixed.itemsize):
                raise fail(f"nfs: constant page {i} has {raw} bytes, one "
                           f"{phys} value needs {int(fixed.itemsize)}",
                           fix="the metadata is corrupt")
        elif enc == "rle":
            if fixed is not None and raw < 4:
                raise fail(f"nfs: RLE page {i} is {raw} bytes, shorter than "
                           f"its run count", fix="the metadata is corrupt")
        # An unknown (or reserved) encoding makes no layout claim here: it is
        # refused only when its page is read, so a newer writer's page does
        # not block other columns.

    def _check_page_decode_size(self, i, p, count):
        """Bound what decoding this page can allocate, before any of it.

        ``raw_bytes`` bounds pages whose layout is a byte image, but a
        constant/null/RLE page expands to ``count`` elements and a bitmap to
        ``count`` booleans -- the count itself is the only limit there.
        """
        enc = p.get("encoding")
        if not isinstance(enc, str) or enc not in _enc.ENCODING_IDS:
            return  # unknown encoding: refused at read time, before allocation
        phys = p.get("physical")
        dt = FIXED_TYPES.get(phys) if isinstance(phys, str) else None
        itemsize = int(dt.itemsize) if dt is not None else 1
        # A bitmap decodes to one bool byte per bit; every other known
        # encoding decodes to one element of the page's physical width.
        decoded = int(count) if enc == "bitmap" else int(count) * itemsize
        if decoded > MAX_PAGE_RAW:
            raise fail(f"nfs: page {i} count {count} would decode to "
                       f"{decoded} bytes, over the {MAX_PAGE_RAW}-byte page "
                       f"limit", fix="the metadata is corrupt")

    def _validate_page_counts(self):
        """Cross-check every reference: page counts, roles and physical type.

        One walk of the block/dictionary index checks four things that used
        to be checked piecemeal:

        * a referenced page id is an int that exists (a missing/None
          reference is not a page);
        * the same page used for two incompatible roles (a validity bitmap
          read as data, an int32 offsets page reused as int64, ...) is
          refused instead of decoded twice under different rules;
        * a page's declared physical type/encoding agrees with how it is
          consumed (a validity page is a bool bitmap, offsets are plain
          int32/int64, byte pages are plain uint8, ...);
        * a page holds at most the rows (tensor elements, validity bits) its
          blocks can address, and a dictionary page exactly D or D+1 entries.
          Without this a CRC-valid footer could declare one constant page of
          2^40 values for a 100-row block.
        """
        limits = {}
        uses = {}

        def tighten(pid, limit):
            limit = int(limit)
            limits[pid] = (min(limits[pid], limit) if pid in limits
                           else limit)

        def claim(pid, role, what, physical=None, encoding=None):
            self._page_ref(pid, what)
            p = self.pages[pid]
            if physical is not None and p["physical"] != physical:
                raise fail(f"nfs: {what} needs a page of physical "
                           f"{physical!r}, page {pid} is {p['physical']!r}",
                           fix="the metadata is corrupt")
            if encoding is not None and p["encoding"] != encoding:
                raise fail(f"nfs: {what} needs a page of encoding "
                           f"{encoding!r}, page {pid} is {p['encoding']!r}",
                           fix="the metadata is corrupt")
            prev = uses.get(pid)
            if prev is not None and prev[0] != role:
                raise fail(f"nfs: page {pid} is reused incompatibly: "
                           f"{prev[0]} ({prev[1]}) and {role} ({what})",
                           fix="the metadata is corrupt")
            uses[pid] = (role, what)

        for b in self.blocks:
            rows = int(b["rows"])
            for j, ent in enumerate(b["columns"]):
                if ent is None:
                    continue
                col = self.columns[j]
                elems = 1
                if col["logical"] == "tensor":
                    for dim in list(col.get("shape") or [])[1:]:
                        elems *= int(dim)
                varlen = (col["logical"] in ("text", "binary")
                          and col["physical"] in ("utf8", "binary"))
                if varlen:
                    width = 8 if int(col.get("offset_width", 4)) == 8 else 4
                    base = ("varlen", col["name"], width)
                    data = list(ent.get("data") or [])
                    if len(data) % 2:
                        raise fail(f"nfs: column '{col['name']}' "
                                   f"variable-length pages are not "
                                   f"offset/data pairs",
                                   fix="the metadata is corrupt")
                    for k, pid in enumerate(data):
                        if k % 2 == 0:
                            claim(pid, base + ("offsets",),
                                  f"column '{col['name']}' offsets",
                                  physical=("int32" if width == 4 else "int64"),
                                  encoding="plain")
                            tighten(pid, rows + 1)
                        else:
                            claim(pid, base + ("bytes",),
                                  f"column '{col['name']}' bytes",
                                  physical="uint8", encoding="plain")
                    continue
                want = col["physical"]
                if col["logical"] == "text" and \
                        col["physical"] == "dictionary":
                    want = col.get("code_type", "int32")
                is_bool = col["logical"] == "bool"
                for pid in ent.get("data") or []:
                    claim(pid, ("data", want), f"column '{col['name']}' data",
                          physical=want,
                          encoding="bitmap" if is_bool else None)
                    tighten(pid, rows * elems)
                if ent.get("validity") is not None:
                    pid = ent["validity"]
                    claim(pid, ("validity",),
                          f"column '{col['name']}' validity",
                          physical="bool", encoding="bitmap")
                    tighten(pid, rows)
                did = ent.get("dictionary")
                if did is not None:
                    vt = self.dictionaries[did].get("value_type")
                    col_vt = col.get("value_type")
                    if (isinstance(vt, str) and isinstance(col_vt, str)
                            and vt != col_vt):
                        raise fail(f"nfs: column '{col['name']}' value_type "
                                   f"{col_vt!r} references dictionary {did} "
                                   f"of {vt!r}",
                                   fix="the metadata is corrupt")
        for did, d in enumerate(self.dictionaries):
            vt = d.get("value_type")
            width = 8 if d.get("offset_width", 4) == 8 else 4
            if vt in ("utf8", "binary"):
                pid = d["offsets_page"]
                claim(pid, ("dict-offsets", width),
                      f"dictionary {did} offsets",
                      physical=("int32" if width == 4 else "int64"),
                      encoding="plain")
                want = int(d["d"]) + 1
                if int(self.pages[pid]["count"]) != want:
                    raise fail(f"nfs: dictionary {did} offsets page {pid} "
                               f"counts {self.pages[pid]['count']}, D+1 is "
                               f"{want}", fix="the metadata is corrupt")
                tighten(pid, want)
                claim(d["data_page"], ("dict-data",),
                      f"dictionary {did} data",
                      physical="uint8", encoding="plain")
            elif vt == "int64":
                pid = d["values_page"]
                claim(pid, ("dict-values",), f"dictionary {did} values",
                      physical="int64", encoding="plain")
                if int(self.pages[pid]["count"]) != int(d["d"]):
                    raise fail(f"nfs: dictionary {did} values page {pid} "
                               f"counts {self.pages[pid]['count']}, D is "
                               f"{int(d['d'])}",
                               fix="the metadata is corrupt")
        for pid, limit in limits.items():
            cnt = int(self.pages[pid]["count"])
            if cnt > limit:
                raise fail(f"nfs: page {pid} count {cnt} exceeds the {limit} "
                           f"values its blocks or dictionary can hold",
                           fix="the metadata is corrupt")

    def _page_ref(self, pid, what):
        if (not isinstance(pid, int) or isinstance(pid, bool) or pid < 0
                or pid >= len(self.pages)):
            raise fail(f"nfs: {what} references page {pid!r}, file has "
                       f"{len(self.pages)}")

    # -- low-level bytes -------------------------------------------------
    def _count_materialized(self, arr):
        self._stats["materialized_pages"] += 1
        self._stats["bytes_materialized"] += int(getattr(arr, "nbytes", 0))
        return arr

    def _read_at(self, offset, length):
        checked_window(offset, length, self._file_size, "read")
        with self._lock:
            self._fh.seek(offset)
            data = self._fh.read(length)
        if len(data) != length:
            raise fail(f"nfs: short read at {offset}: {len(data)} of "
                       f"{length} bytes",
                       fix="the file is truncated")
        return data

    def _stored_page(self, pid):
        p = self.pages[pid]
        off, ln = checked_window(p["offset"], p["stored_bytes"],
                                 self._footer_offset, f"page {pid}",
                                 low=HEADER_LEN)
        if self._mmap is not None:
            return memoryview(self._mmap)[off:off + ln]
        return self._read_at(off, ln)

    def _cache_get(self, pid):
        with self._lock:
            ent = self._cache.get(pid)
            if ent is None:
                return None
            self._cache.move_to_end(pid)
            self._stats["cache_hits"] += 1
            return ent

    def _cache_put(self, pid, buf):
        n = int(getattr(buf, "nbytes", len(buf)))
        if self.cache_bytes <= 0 or n > self.cache_bytes:
            return
        with self._lock:
            old = self._cache.pop(pid, None)
            if old is not None:
                self._cache_used -= int(getattr(old, "nbytes", len(old)))
            self._cache[pid] = buf
            self._cache_used += n
            while self._cache_used > self.cache_bytes and self._cache:
                _, ev = self._cache.popitem(last=False)
                self._cache_used -= int(getattr(ev, "nbytes", len(ev)))

    def _page_raw(self, pid):
        """Stored page -> raw bytes, verifying the CRC before decoding."""
        cached = self._cache_get(pid)
        if cached is not None:
            return cached
        self._stats["cache_misses"] += 1
        p = self.pages[pid]
        stored = self._stored_page(pid)
        self._stats["page_reads"] += 1
        self._stats["bytes_read"] += int(len(stored))
        if self.verify:
            got = crc32(stored)
            want = p.get("crc32")
            if want is None or got != int(want):
                raise fail(f"nfs: page {pid} checksum mismatch "
                           f"({got} != {want})",
                           fix="the page is corrupt; regenerate the file")
        codec_name = p["codec"]
        if codec_name == "none":
            if len(stored) != int(p["raw_bytes"]):
                raise fail(f"nfs: page {pid} stores {len(stored)} bytes, "
                           f"metadata says {p['raw_bytes']}")
            raw = stored
            if self._mmap is not None:
                self._stats["zero_copy_pages"] += 1
            else:
                self._stats["materialized_pages"] += 1
                self._stats["bytes_materialized"] += len(raw)
                self._cache_put(pid, bytes(raw))
        else:
            try:
                raw = _codec.decompress(codec_name, stored, p["raw_bytes"])
            except NfsFormatError as e:
                raise fail(f"nfs: page {pid} cannot be decoded with codec "
                           f"'{codec_name}': {e}") from None
            self._stats["bytes_decompressed"] += len(raw)
            self._stats["materialized_pages"] += 1
            self._stats["bytes_materialized"] += len(raw)
            self._cache_put(pid, raw)
        return raw

    def _check_encoding_version(self, pid):
        p = self.pages[pid]
        enc = p["encoding"]
        ver = int(p.get("encoding_version", 1))
        if enc in _enc.ENCODING_IDS and ver > _enc.ENCODING_VERSION:
            raise fail(f"nfs: page {pid} uses encoding {enc!r} version "
                       f"{ver}, this reader supports "
                       f"{_enc.ENCODING_VERSION}", fix="upgrade numfast")

    def _page_array(self, pid, physical, count):
        p = self.pages[pid]
        if p["physical"] != physical:
            raise fail(f"nfs: page {pid} is {p['physical']!r}, read as "
                       f"{physical!r}", fix="the metadata is corrupt")
        self._check_encoding_version(pid)
        raw = self._page_raw(pid)
        dt = storage_dtype(physical)
        need = int(count) * dt.itemsize
        if len(raw) != need:
            raise fail(f"nfs: page {pid} is {len(raw)} bytes, {count} "
                       f"{physical} values need {need}")
        arr = np.frombuffer(raw, dtype=dt, count=int(count))
        return to_native(arr, physical)

    def _page_bitmap(self, pid, count):
        self._check_encoding_version(pid)
        raw = self._page_raw(pid)
        out = _enc.unpack_bitmap(raw, int(count))
        self._stats["materialized_pages"] += 1
        self._stats["bytes_materialized"] += int(out.nbytes)
        return out

    # -- dictionaries ----------------------------------------------------
    def _dictionary(self, did):
        d = self.dictionaries[did]
        vt = d.get("value_type")
        out = {"value_type": vt, "d": int(d["d"])}
        if vt in ("utf8", "binary"):
            width = 8 if d.get("offset_width", 4) == 8 else 4
            count = int(d["d"]) + 1
            offs = self._page_array(d["offsets_page"],
                                    "int32" if width == 4 else "int64", count)
            data = self._page_raw(d["data_page"])
            if (offs.size and (int(offs[0]) != 0
                               or int(offs[-1]) != len(data)
                               or bool(np.any(offs[1:] < offs[:-1])))):
                raise fail(f"nfs: dictionary {did} offsets do not describe "
                           f"its {len(data)} data bytes",
                           fix="the metadata is corrupt")
            if not offs.size and len(data):
                raise fail(f"nfs: dictionary {did} has no offsets but "
                           f"{len(data)} data bytes",
                           fix="the metadata is corrupt")
            out["offsets"] = offs
            out["data"] = data
        elif vt == "int64":
            out["values"] = self._page_array(d["values_page"], "int64",
                                            int(d["d"]))
        else:
            raise fail(f"nfs: dictionary {did} has unknown value_type {vt!r}",
                       fix="upgrade numfast")
        return out

    # -- column decoding -------------------------------------------------
    def _decode_data_pages(self, pids, physical, want_start, want_stop,
                           col_name):
        """Decode fixed-width pages and slice [want_start, want_stop)."""
        out = []
        pos = 0
        for pid in pids:
            p = self.pages[pid]
            count = int(p["count"])
            enc = p["encoding"]
            if enc in _enc.ENCODING_IDS:
                self._check_encoding_version(pid)
            if enc == "plain":
                arr = self._page_array(pid, physical, count)
            elif enc == "bitmap":
                arr = self._page_bitmap(pid, count)
            elif enc == "rle":
                arr = _enc.rle_decode(self._page_raw(pid), physical, count)
                self._count_materialized(arr)
            elif enc == "constant":
                arr = _enc.constant_decode(self._page_raw(pid), physical, count)
                self._count_materialized(arr)
            elif enc == "delta":
                arr = _enc.delta_decode(self._page_raw(pid), physical, count)
                self._count_materialized(arr)
            elif enc == "shuffled":
                arr = _enc.shuffle_decode(self._page_raw(pid), physical, count)
                self._count_materialized(arr)
            elif enc == "null":
                arr = np.zeros(count, dtype=native_dtype(physical))
            elif enc == "offsets":
                raise fail(f"nfs: column '{col_name}' data page {pid} is an "
                           f"offsets page outside a variable-length column")
            else:
                raise fail(f"nfs: column '{col_name}' page {pid} uses "
                           f"unknown encoding {enc!r} (version "
                           f"{p.get('encoding_version')})",
                           fix="upgrade numfast")
            lo = max(0, want_start - pos)
            hi = min(count, want_stop - pos)
            if hi > lo:
                out.append(arr[lo:hi])
            pos += count
            if pos >= want_stop:
                break
        if pos < want_stop:
            raise fail(f"nfs: column '{col_name}' pages hold {pos} rows, "
                       f"need {want_stop}")
        if not out:
            return np.array([], dtype=native_dtype(physical))
        if len(out) == 1:
            return out[0]
        return np.concatenate(out)

    def _decode_varlen(self, pids, offset_width, want_start, want_stop,
                       col_name, as_text):
        offs_parts, data_parts = [], []
        pos = 0
        byte_base = 0
        if len(pids) % 2:
            raise fail(f"nfs: column '{col_name}' variable-length pages "
                       f"are not offset/data pairs")
        for k in range(0, len(pids), 2):
            opid, dpid = pids[k], pids[k + 1]
            count = int(self.pages[opid]["count"]) - 1
            if count < 0:
                raise fail(f"nfs: column '{col_name}' offsets page {opid} "
                           f"is empty")
            offs = self._page_array(opid, "int32" if offset_width == 4
                                    else "int64", count + 1)
            if int(offs[0]) != 0 or bool(np.any(offs[1:] < offs[:-1])):
                raise fail(f"nfs: column '{col_name}' offsets page {opid} "
                           f"is not a monotonic run from 0",
                           fix="the metadata is corrupt")
            lo = max(0, want_start - pos)
            hi = min(count, want_stop - pos)
            if hi > lo:
                base = int(offs[lo])
                sub = offs[lo:hi + 1].astype(np.int64, copy=False) - base
                data = self._page_raw(dpid)
                if int(sub[-1]) > len(data):
                    raise fail(f"nfs: column '{col_name}' offsets exceed "
                               f"its data page")
                offs_parts.append(sub + byte_base)
                data_parts.append(memoryview(data)[base:int(offs[hi])])
                byte_base += int(sub[-1])
            pos += count
            if pos >= want_stop:
                break
        if pos < want_stop:
            raise fail(f"nfs: column '{col_name}' pages hold {pos} rows, "
                       f"need {want_stop}")
        if not offs_parts:
            return []
        total = sum(len(x) for x in data_parts)
        data = b"".join(bytes(x) for x in data_parts)
        offs = (offs_parts[0] if len(offs_parts) == 1
                else np.concatenate([offs_parts[0]]
                                   + [o[1:] for o in offs_parts[1:]]))
        if int(offs[-1]) != total:
            raise fail(f"nfs: column '{col_name}' offsets end at "
                       f"{int(offs[-1])}, data is {total} bytes")
        return _enc.decode_offsets(offs, data, len(offs) - 1,
                                  what=f"column '{col_name}'", text=as_text)

    def _block_column(self, block, j, want_start, want_stop):
        col = self.columns[j]
        ent = block["columns"][j]
        rows = int(block["rows"])
        if ent is None:
            return None
        null_count = int(ent.get("null_count") or 0)
        validity = None
        if ent.get("validity") is not None:
            validity = self._page_bitmap(ent["validity"], rows)
            if want_start != 0 or want_stop != rows:
                validity = validity[want_start:want_stop]
        elif null_count:
            validity = np.zeros(rows, dtype=bool)
            if want_start != 0 or want_stop != rows:
                validity = validity[want_start:want_stop]
        logical = col["logical"]
        physical = col["physical"]
        data = list(ent.get("data") or [])
        rec = {"name": col["name"], "logical": logical,
               "physical": physical, "schema": dict(col),
               "unit": col.get("unit"), "timezone": col.get("timezone"),
               "shape": col.get("shape"), "dictionary": None}
        if logical == "null" or (not data and null_count >= rows):
            # No value page exists: every row is null. The value buffer is
            # still a real buffer of the column's lane (Series owns values
            # plus a validity sidecar; a null is never a sentinel).
            if logical in ("text",) and physical == "utf8":
                values = [""] * rows
            elif logical == "binary":
                values = [b""] * rows
            elif logical in ("text",):
                values = np.zeros(rows, dtype=np.int32)
            elif logical == "null":
                values = None
            elif physical in KNOWN_TYPES and physical not in (
                    "utf8", "binary", "dictionary"):
                values = np.zeros(rows, dtype=native_dtype(physical))
            else:
                values = None
            if values is not None and (want_start or want_stop != rows):
                values = values[want_start:want_stop]
            v = np.zeros(rows, dtype=bool)
            if want_start or want_stop != rows:
                v = v[want_start:want_stop]
            rec["values"] = values
            rec["validity"] = v if rows else None
            return rec
        if logical == "text" and physical == "dictionary":
            codes = self._decode_data_pages(data, col.get("code_type",
                                                          "int32"),
                                            want_start, want_stop, col["name"])
            dd = ent.get("dictionary")
            if dd is not None:
                rec["dictionary"] = self._dictionary(int(dd))
                d = rec["dictionary"]["d"]
                if codes.size and d == 0 and int(codes.max()) != 0:
                    raise fail(f"nfs: column '{col['name']}' has an empty "
                               f"dictionary but code {int(codes.max())}")
                if codes.size and d > 0 and int(codes.max()) >= d:
                    raise fail(f"nfs: column '{col['name']}' code "
                               f"{int(codes.max())} is outside D={d}")
            elif codes.size and int(codes.max()) != 0:
                raise fail(f"nfs: column '{col['name']}' has dictionary "
                           f"codes but no dictionary section",
                           fix="the metadata is corrupt")
            rec["values"] = codes
        elif logical == "text" and physical == "utf8":
            rec["values"] = self._decode_varlen(
                data, col.get("offset_width", 4), want_start, want_stop,
                col["name"], True)
        elif logical == "binary":
            rec["values"] = self._decode_varlen(
                data, col.get("offset_width", 4), want_start, want_stop,
                col["name"], False)
        elif logical == "null":
            rec["values"] = None
        elif logical == "tensor":
            tail = list(col.get("shape") or [])[1:]
            elems = 1
            for dim in tail:
                elems *= int(dim)
            flat = self._decode_data_pages(data, physical,
                                           int(want_start) * elems,
                                           int(want_stop) * elems, col["name"])
            rows = int(want_stop) - int(want_start)
            try:
                rec["values"] = flat.reshape((rows, *tail))
            except ValueError:
                raise fail(f"nfs: tensor column '{col['name']}' has "
                           f"{flat.size} values, {rows} rows of tail {tail} "
                           f"needs {rows * elems}",
                           fix="the metadata is corrupt") from None
            rec["shape"] = [rows, *tail]
        else:
            rec["values"] = self._decode_data_pages(
                data, physical, want_start, want_stop, col["name"])
        rec["validity"] = validity
        return rec

    # -- public access ---------------------------------------------------
    def select_columns(self, columns):
        if columns is None:
            self._selected = None
            return None
        if isinstance(columns, str):
            columns = [columns]
        out = []
        for name in columns:
            if name not in self._col_index:
                raise fail(f"nfs: no column {name!r}",
                           fix=f"available: {self.column_names()}")
            out.append(name)
        self._selected = out
        return list(out)

    def column_names(self):
        return [c["name"] for c in self.columns]

    def _selected_indices(self, columns):
        if columns is None:
            columns = self._selected
        if columns is None:
            return list(range(len(self.columns)))
        if isinstance(columns, str):
            columns = [columns]
        idx = []
        for name in columns:
            if name not in self._col_index:
                raise fail(f"nfs: no column {name!r}",
                           fix=f"available: {self.column_names()}")
            idx.append(self._col_index[name])
        return idx

    def _block_range(self, row_start, row_stop):
        if row_start is None and row_stop is None:
            return 0, len(self.blocks), 0, self.row_count, 0
        rs = 0 if row_start is None else int(row_start)
        re_ = self.row_count if row_stop is None else int(row_stop)
        if rs < 0 or re_ < rs or re_ > self.row_count:
            raise fail(f"nfs: row range [{rs}, {re_}) is outside "
                       f"[0, {self.row_count})")
        first = 0
        while (first < len(self.blocks)
               and self._block_starts[first] + self.blocks[first]["rows"] <= rs):
            first += 1
        last = first
        while last < len(self.blocks) and self._block_starts[last] < re_:
            last += 1
        # A range at the end of the file (or any range of a zero-block file)
        # lands past the last block: its base is row_count, not an IndexError.
        base = (self._block_starts[first] if first < len(self._block_starts)
                else self.row_count)
        return first, last, rs, re_, base

    def read_block(self, idx, columns=None):
        """One block as {column name: record}; independent of file position."""
        idx = int(idx)
        if idx < 0 or idx >= len(self.blocks):
            raise fail(f"nfs: block {idx} is outside [0, {len(self.blocks)})")
        block = self.blocks[idx]
        rows = int(block["rows"])
        out = {}
        for j in self._selected_indices(columns):
            rec = self._block_column(block, j, 0, rows)
            if rec is not None:
                out[self.columns[j]["name"]] = rec
        self._stats["blocks_read"] += 1
        self._stats["columns_read"] += len(out)
        return out

    def iter_blocks(self, columns=None, start=0, stop=None):
        stop = len(self.blocks) if stop is None else int(stop)
        for i in range(int(start), stop):
            yield i, int(self._block_starts[i]), \
                int(self.blocks[i]["rows"]), self.read_block(i, columns)

    def _merge_records(self, col, recs):
        if not recs:
            return None
        if len(recs) == 1:
            return recs[0]
        logical = recs[0]["logical"]
        base = dict(recs[0])
        vals = [r["values"] for r in recs if r["values"] is not None]
        is_dict = (logical == "text"
                   and col.get("physical") == "dictionary")
        if logical in ("text", "binary") and not is_dict:
            flat = []
            for r in recs:
                flat.extend(r["values"])
            base["values"] = flat
        elif vals:
            try:
                base["values"] = np.concatenate(vals)
            except ValueError:
                raise fail(f"nfs: column '{col['name']}' blocks disagree "
                           f"on dtype", fix="the metadata is corrupt") from None
        else:
            base["values"] = None
        valid = [r["validity"] for r in recs]
        if all(v is None for v in valid):
            base["validity"] = None
        else:
            base["validity"] = np.concatenate(
                [np.ones(len(r["values"]) if r["values"] is not None else 0,
                         dtype=bool) if r["validity"] is None
                 else r["validity"] for r in recs])
        if is_dict and any(r["dictionary"] is not None for r in recs):
            base.update(self._merge_dictionaries(col, recs))
        elif logical == "tensor":
            shapes = {tuple(r.get("shape") or ())[1:] for r in recs}
            if len(shapes) != 1:
                raise fail(f"nfs: tensor column '{col['name']}' blocks "
                           f"have different tails {shapes}")
            base["shape"] = [int(base["values"].shape[0]),
                             *list(next(iter(shapes)))]
        return base

    def _merge_dictionaries(self, col, recs):
        """Blocks with per-block dictionaries -> one column, one dictionary.

        Codes are remapped only when the dictionaries actually differ; the
        common stream case (one interned dictionary) shares it unchanged.
        A block whose rows are all null carries no dictionary entry (the
        writer stores none for it): its codes are all masked by its all-false
        validity, so it merges as an empty dictionary and its codes become 0.
        """
        dicts = [r["dictionary"] for r in recs]
        present = [d for d in dicts if d is not None]
        first = present[0]

        def same_as_first(d):
            return (d["d"] == first["d"]
                    and np.array_equal(d.get("offsets"), first.get("offsets"))
                    and d.get("data") == first.get("data")
                    and np.array_equal(d.get("values"), first.get("values")))

        if all(d is None or same_as_first(d) for d in dicts):
            return {"dictionary": first,
                    "values": np.concatenate([r["values"] for r in recs])}
        if first.get("value_type") == "int64":
            per_block = [np.asarray(d["values"]) if d is not None
                         else np.empty(0, dtype=np.int64) for d in dicts]
            uniq = np.unique(np.concatenate(per_block))
            mapping = {int(v): i for i, v in enumerate(uniq)}
            codes = []
            for r, vals, d in zip(recs, per_block, dicts):
                if d is None or vals.size == 0:
                    codes.append(np.zeros(r["values"].size,
                                          dtype=r["values"].dtype))
                    continue
                remap = np.array([mapping[int(v)] for v in vals],
                                 dtype=r["values"].dtype)
                codes.append(remap[r["values"]])
            return {"dictionary": {"value_type": "int64", "d": len(uniq),
                                    "values": uniq},
                    "values": np.concatenate(codes)}
        # UTF-8: materialize D strings (D-scale), dedupe, remap codes.
        as_text = first.get("value_type") != "binary"
        per_block = []
        for d in dicts:
            if d is None:
                per_block.append([])
                continue
            per_block.append(_enc.decode_offsets(
                d["offsets"], bytes(d["data"]), d["d"], what="dictionary",
                text=as_text))
        uniq = np.unique(np.asarray([v for vals in per_block for v in vals],
                                    dtype=object))
        mapping = {v: i for i, v in enumerate(uniq.tolist())}
        codes = []
        for r, vals, d in zip(recs, per_block, dicts):
            if d is None or not vals:
                codes.append(np.zeros(r["values"].size,
                                      dtype=r["values"].dtype))
                continue
            remap = np.array([mapping[v] for v in vals],
                             dtype=r["values"].dtype)
            codes.append(remap[r["values"]])
        offs, data = _enc.offsets_bytes(uniq.tolist(), 4)
        return {"dictionary": {"value_type": first.get("value_type", "utf8"),
                               "d": int(uniq.size),
                               "offsets": offs, "data": data},
                "values": np.concatenate(codes)}

    def _empty_record(self, col):
        """A zero-row record for a selected column of an empty file."""
        logical = col["logical"]
        rec = {"name": col["name"], "logical": logical,
               "physical": col["physical"], "schema": dict(col),
               "unit": col.get("unit"), "timezone": col.get("timezone"),
               "shape": col.get("shape"), "dictionary": None,
               "validity": None}
        if logical == "text":
            if col["physical"] == "dictionary":
                rec["values"] = np.zeros(
                    0, dtype=native_dtype(col.get("code_type", "int32")))
            else:
                rec["values"] = []
        elif logical == "binary":
            rec["values"] = []
        elif logical == "null":
            rec["values"] = None
        elif logical == "timestamp":
            rec["values"] = np.zeros(0, dtype=np.int64)
        elif logical == "bool":
            rec["values"] = np.zeros(0, dtype=bool)
        elif logical == "tensor":
            tail = list(col.get("shape") or [])[1:]
            rec["values"] = np.zeros((0, *tail),
                                     dtype=native_dtype(col["physical"]))
        else:
            rec["values"] = np.zeros(0, dtype=native_dtype(col["physical"]))
        return rec

    def read(self, columns=None, row_start=None, row_stop=None):
        """Selected columns over a row range -> {'columns', metadata, ...}.

        Whole-file, whole-column reads of a one-block file return the page
        arrays themselves (zero-copy in the fast profile); only a real row
        slice or a multi-block merge materialises.
        """
        first, last, rs, re_, base = self._block_range(row_start, row_stop)
        idxs = self._selected_indices(columns)
        out = {}
        for j in idxs:
            col = self.columns[j]
            recs = []
            acc = base
            for bi in range(first, last):
                block = self.blocks[bi]
                rows = int(block["rows"])
                lo = max(0, rs - acc)
                hi = min(rows, re_ - acc)
                if hi > lo:
                    rec = self._block_column(block, j, lo, hi)
                    if rec is not None:
                        recs.append(rec)
                acc += rows
            merged = self._merge_records(col, recs)
            if merged is None:
                merged = self._empty_record(col)
            out[col["name"]] = merged
        self._stats["columns_read"] += len(out)
        return {"object": self.object, "columns": out,
                "row_count": int(re_ - rs), "row_start": int(rs),
                "row_stop": int(re_), "profile": self.profile,
                "metadata": self.meta.get("metadata") or {},
                "extensions": self.meta.get("extensions") or {},
                "schema": [dict(c) for c in self.columns],
                "file_version": list(self.file_version),
                "stats": self.stats}

    @property
    def stats(self):
        return dict(self._stats, cache_bytes=self.cache_bytes,
                    cache_used=self._cache_used,
                    cache_entries=len(self._cache),
                    mmap=self._mmap is not None)

    def close(self):
        if getattr(self, "_closed", True):
            return
        self._closed = True
        self._cache.clear()
        self._cache_used = 0
        if self._mmap is not None:
            try:
                self._mmap.close()
            except BufferError:
                # Arrays still reference the mapping; it stays alive as
                # their base until they are released. Nothing leaks.
                pass
            self._mmap = None
        try:
            self._fh.close()
        except Exception:
            pass

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False
