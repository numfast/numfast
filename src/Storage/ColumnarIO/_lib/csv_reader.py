# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""Read-only CSV column reader with explicit dtype inference or a schema.

Contract (read_csv):
  * Header is REQUIRED and explicit. The first non-blank record is the header;
    a file with no header REFUSES. Duplicate or empty header names REFUSE.
  * Without `schema`, dtype inference is a REPORT, never a guess: every cell is
    classified as exactly one of {NA token, integer literal}. Anything else --
    "1.0", "1e3", "1_000", "abc", "0x10" -- REFUSES naming column, row and
    cell. A float column is NEVER coerced to int (that is the silent 2.5 -> 2
    narrowing). `source_dtype` is "int32" (at least one integer cell) or
    "null" (every cell an NA token, or no rows).
  * With `schema={name: dtype}` (dtype in int32, int64, bool, float64, text,
    timestamp) the named columns are parsed in that lane, exactly:
        int32/int64  integer literal only, range-checked (never wrapped);
        float64      decimal literal only, finite (no silent 1e999 -> inf);
        bool         'true'/'false' only;
        text         any cell, kept verbatim (NA matched after trim);
        timestamp    naive ISO-8601 (YYYY-MM-DD[ T]HH:MM[:SS[.ffffff]]),
                     stored as int64 microseconds; a timezone designator is
                     refused by name (no tz model in v1).
    float32 is refused at read time: narrow with an explicit cast instead.
    Columns not named by the schema keep the strict default inference.
  * NA handling goes into the SAME validity mask as Parquet: an NA cell becomes
    `validity[i] == False`. The NA token set is a fixed, explicit constant
    (guards.NA_TOKENS) and is carried in every CSV column's provenance, so the
    null/non-null decision is reproducible.
  * Provenance: whole-file SHA-256, path, record row count, source dtype,
    logical dtype, null count, and the exact record range + physical line range
    the column came from. Blank physical lines are SKIPPED and the count is
    reported.
  * Ownership: every returned array is freshly allocated. No output aliases
    another output or any shared buffer.
  * Read-only: opened, never created or mutated.

Two record parsers, one contract. The exact `csv.reader` walk is the reference
parser. When no newline sits inside a quoted field (checked on the raw bytes),
a record is exactly one physical line, so Arrow's C++ CSV reader produces the
same records; if it cannot parse the file the reference parser takes over and
its message is the one reported. Column values are then converted a whole
column at a time with Arrow kernels instead of one Python call per cell, in
both cases.

The bytes are read once: the SHA-256 is taken from the same buffer the parser
uses, and the text is only decoded when the reference parser is needed.
"""
from __future__ import annotations

import codecs
import csv
import hashlib
import io
import math

import numpy as np

try:
    import pyarrow as pa
    import pyarrow.compute as pc
    _PA_ERR = None
except ImportError as e:  # optional dependency: import stays clean
    pa = pc = None
    _PA_ERR = e

# pyarrow.csv pulls in pandas (~0.6 s of cold start) and is only needed when a
# CSV is actually read: import it on first use, never at package boot.
_pacsv = None


def _csv():
    global _pacsv
    if _pacsv is None:
        import pyarrow.csv as pacsv
        _pacsv = pacsv
    return _pacsv


from .guards import (BOOL_TOKENS, FLOAT_LITERAL, INT_LITERAL, NA_TOKENS,
                     TIMESTAMP_LITERAL, check_columns, check_not_text,
                     check_path, check_schema, fit_int32, fit_int64,
                     require_pyarrow)
from .ingest_plan import plan_csv
from .provenance import (column_provenance, csv_record_slice,
                         table_provenance)

#: A cell is NA when its " \t"-trimmed form is one of these. Built on first
#: use: pa.array() consults pyarrow's pandas bridge, which would import pandas
#: at package boot for a set only the strict CSV path needs.
_NA_SET = None


def _na_set():
    global _NA_SET
    if _NA_SET is None:
        _NA_SET = pa.array(list(NA_TOKENS))
    return _NA_SET


_INT_LITERAL = r"^[+-]?[0-9]+$"
_INT32_MIN, _INT32_MAX = -(2 ** 31), 2 ** 31 - 1
_INT64_MIN, _INT64_MAX = -(2 ** 63), 2 ** 63 - 1


# --------------------------------------------------------------- file level

def _read_bytes(p: str) -> bytes:
    with open(p, "rb") as fh:
        return fh.read()


def _sha256_bytes(data: bytes) -> str:
    """Hex SHA-256 of an in-memory buffer (same digest as file_sha256)."""
    return hashlib.sha256(data).hexdigest()


def _validate_utf8(raw: bytes, p: str) -> None:
    """UTF-8 check without materialising the decoded text.

    ASCII is UTF-8 by definition, so a pure-ASCII file (the common case) is
    validated by one C scan. Otherwise the incremental decoder keeps at most
    three pending bytes, so the absolute offset of a decode error is
    `chunk_start - len(pending) + exc.start`.
    """
    if raw.isascii():
        return
    dec = codecs.getincrementaldecoder("utf-8")()
    step = 1 << 20
    for start in range(0, len(raw), step):
        try:
            dec.decode(memoryview(raw)[start:start + step])
        except UnicodeDecodeError as exc:
            pos = start - len(dec.getstate()[0]) + exc.start
            _refuse_utf8(p, pos, exc.reason)
    try:
        dec.decode(b"", final=True)
    except UnicodeDecodeError as exc:
        _refuse_utf8(p, len(raw) - len(exc.object) + exc.start, exc.reason)


def _refuse_utf8(p, pos, reason):
    raise ValueError(
        f"ColumnarIO: {p} is not valid UTF-8 at byte {pos} "
        f"({reason}). Cause: the reader decodes explicitly and refuses "
        f"rather than substituting a replacement character, which would "
        f"fabricate data. "
        f"Fix: write the CSV as UTF-8, or read it with a decoder that "
        f"declares its source encoding."
    )


#: Bytes per scan chunk. The boolean compare is bounded to one chunk instead
#: of the whole file, so a 100 MB file never allocates a 100 MB mask.
_SCAN_CHUNK = 1 << 23


def _byte_positions(raw: bytes, byte: int) -> np.ndarray:
    """Positions of one byte value, scanned in bounded chunks."""
    parts = []
    for start in range(0, len(raw), _SCAN_CHUNK):
        n = min(_SCAN_CHUNK, len(raw) - start)
        chunk = np.frombuffer(raw, dtype=np.uint8, count=n, offset=start)
        hit = np.flatnonzero(chunk == byte)
        if hit.size:
            parts.append(hit + start)
    if not parts:
        return np.empty(0, dtype=np.int64)
    return parts[0] if len(parts) == 1 else np.concatenate(parts)


def _quoted_newline(raw: bytes) -> bool:
    """True when some newline sits inside a quoted field.

    Quote parity is exact even with doubled quotes: each `""` escape flips the
    parity twice. Scanned chunk by chunk with a running quote count, so no
    array of the file's size (or of its quote count) is ever allocated.
    """
    count = 0
    for start in range(0, len(raw), _SCAN_CHUNK):
        n = min(_SCAN_CHUNK, len(raw) - start)
        chunk = np.frombuffer(raw, dtype=np.uint8, count=n, offset=start)
        quotes = np.flatnonzero(chunk == 34)
        if not quotes.size and count == 0:
            continue                  # parity is even everywhere in this chunk
        newlines = np.flatnonzero(chunk == 10)
        if newlines.size:
            if quotes.size:
                inside = ((np.searchsorted(quotes, newlines) + count) & 1) == 1
                if bool(inside.any()):
                    return True
            elif count & 1:       # a quote opened in an earlier chunk
                return True
        count += int(quotes.size)
    return False


def _physical_lines(raw: bytes):
    """(blank_count, record_lines, first, second, last) of the raw text.

    `record_lines` counts non-blank physical lines; first/second/last are the
    1-based line numbers of the first, second and last of them (0 when none).
    Only the line count and four scalars are returned: callers do not need the
    per-line array, so it is never built.

    Only meaningful when no newline sits inside a quoted field. A line is
    blank when it is empty or just "\\r" -- the csv.reader definition.
    """
    if not raw:
        return 0, 0, 0, 0, 0
    buf = np.frombuffer(raw, dtype=np.uint8)
    newlines = _byte_positions(raw, 10)
    ends = np.append(newlines, len(raw))
    starts = np.concatenate(([0], newlines + 1))
    lengths = ends - starts
    blank = lengths == 0
    one = lengths == 1
    if bool(one.any()):
        blank[one] = buf[ends[one] - 1] == 13
    if raw.endswith(b"\n"):
        blank = blank[:-1]            # the empty tail is not a line
    present = ~blank
    count = int(present.sum())
    if not count:
        return int(blank.sum()), 0, 0, 0, 0
    first = int(np.argmax(present)) + 1
    last = blank.size - int(np.argmax(present[::-1]))
    second = first if count == 1 else first + int(np.argmax(present[first:])) + 1
    return int(blank.sum()), count, first, second, last


def _header_line(raw: bytes):
    """First non-blank physical line parsed as one CSV record, or None."""
    pos = 0
    while pos <= len(raw):
        end = raw.find(b"\n", pos)
        seg = raw[pos:] if end < 0 else raw[pos:end]
        body = seg[:-1] if seg.endswith(b"\r") else seg
        if body:
            try:
                text = body.decode("utf-8")
                rows = list(csv.reader([text], delimiter=",", quotechar='"',
                                       doublequote=True))
            except (UnicodeDecodeError, csv.Error):
                return None
            return rows[0] if len(rows) == 1 else None
        pos = len(raw) + 1 if end < 0 else end + 1
    return None


# --------------------------------------------------------------- fast parse

def _stream_columns(raw: bytes, p, header, names, declared, row_count,
                    has_plus, has_hex):
    """Arrow-CSV streaming pass -> {name: (values, validity, dtype, src, nulls)}.

    Only called when no newline is inside quotes, so the physical line scan
    and the record scan describe the same records. One batch is in flight at
    a time and each column converts batch by batch, so peak memory is the
    file bytes plus the finished columns -- never the whole parsed table.
    Any parse failure returns None: the reference parser then produces the
    exact refusal message.
    """
    types = {name: pa.string() for name in header}
    trim = b" " in raw or b"\t" in raw
    sinks = {name: _CsvSink(name, declared.get(name), row_count, p,
                            has_plus, has_hex, trim) for name in names}
    offset = 0
    try:
        reader = _csv().open_csv(
            pa.BufferReader(raw),
            # 256 KiB blocks: the threaded reader buffers ahead by block, so a
            # 1 MiB block costs ~50 MB of RSS for no measurable speed-up.
            read_options=_csv().ReadOptions(use_threads=True,
                                          block_size=1 << 18),
            parse_options=_csv().ParseOptions(delimiter=",", quote_char='"',
                                             double_quote=True,
                                             newlines_in_values=True),
            convert_options=_csv().ConvertOptions(
                column_types=types,
                include_columns=names,
                strings_can_be_null=False,
                quoted_strings_can_be_null=False,
                null_values=[],
            ))
        for batch in reader:
            n = batch.num_rows
            for i, name in enumerate(names):
                sinks[name].feed(batch.column(i), offset)
            offset += n
    except Exception:  # noqa: BLE001 - the reference parser reports it exactly
        return None
    if offset != row_count:
        return None
    return {name: sink.finish() for name, sink in sinks.items()}


class _CsvSink:
    """One output column accumulated batch by batch into its final buffer."""

    def __init__(self, name, req, row_count, p, has_plus, has_hex, trim):
        self.name = name
        self.req = req
        self.row_count = row_count
        self.p = p
        self.has_plus = has_plus
        self.has_hex = has_hex
        self.trim = trim
        self.validity = np.zeros(row_count, dtype=bool)
        self.text_chunks = []
        self.nulls = 0
        self.any_value = False
        dtype = {"int64": np.int64, "float64": np.float64,
                 "bool": np.bool_, "timestamp": np.int64}.get(req, np.int32)
        self.values = np.zeros(row_count, dtype=dtype)

    def feed(self, arr, offset):
        n = len(arr)
        if self.req is None:
            values, validity, _dtype, _src, nulls = _read_default_column(
                arr, self.name, self.p, self.has_plus, self.has_hex,
                base_row=offset, trim=self.trim)
            self.any_value = self.any_value or bool(validity.any())
        else:
            values, validity, _dtype, _src, nulls = _read_typed_column(
                arr, self.name, self.req, self.p, self.has_plus, self.has_hex,
                base_row=offset, trim=self.trim)
        if self.req == "text":
            if isinstance(values, pa.ChunkedArray):
                self.text_chunks.extend(values.chunks)
            else:
                self.text_chunks.append(values)
        else:
            self.values[offset:offset + n] = values
        self.validity[offset:offset + n] = validity
        self.nulls += nulls

    def finish(self):
        if self.req == "text":
            return (pa.chunked_array(self.text_chunks) if self.text_chunks
                    else pa.chunked_array([], type=pa.string()),
                    self.validity, "text", "string", self.nulls)
        if self.req is None:
            return (self.values, self.validity, "int32",
                    "int32" if self.any_value else "null", self.nulls)
        return (self.values, self.validity, self.req, self._source_dtype(),
                self.nulls)

    def _source_dtype(self):
        return {"int32": "int32(csv)", "int64": "int64(csv)",
                "float64": "float64(csv)", "bool": "bool(csv)",
                "timestamp": "timestamp(csv)"}.get(self.req, self.req)


# ------------------------------------------------------- native fast path

#: Rows buffered per column before the native Arrow chunks are folded into
#: the output arrays. Bounds the extra Arrow memory to one flush.
_NATIVE_FLUSH_ROWS = 1 << 17

#: Raw bytes parsed per window. The native parser runs in parallel per
#: window (the streaming reader does not), while peak memory stays one
#: window instead of the whole parsed table.
_NATIVE_WINDOW = 32 << 20  # parse whole file when it fits; window only for huge files

_NATIVE_NUMPY = {"int32": np.int32, "int64": np.int64, "float64": np.float64}


def _native_arrow():
    """Arrow type per native lane (built on use: pa may be absent at boot)."""
    return {"int32": pa.int32(), "int64": pa.int64(),
            "float64": pa.float64()}


class _NativeSink:
    """One column parsed natively by Arrow CSV, folded into its final buffer."""

    def __init__(self, name, req, row_count):
        self.name = name
        self.req = req
        self.row_count = row_count
        self.offset = 0
        self.nulls = 0
        self.bad = False
        self.buf = []
        self.buf_rows = 0
        self.validity = np.ones(row_count, dtype=bool)
        if req == "text":
            self.values = None
            self.text_chunks = []
        else:
            self.values = np.zeros(row_count,
                                   dtype=_NATIVE_NUMPY.get(req or "int32",
                                                          np.int32))

    def feed(self, arr):
        if isinstance(arr, pa.ChunkedArray):
            self.buf.extend(arr.chunks)
            self.buf_rows += len(arr)
        else:
            self.buf.append(arr)
            self.buf_rows += len(arr)
        if self.buf_rows >= _NATIVE_FLUSH_ROWS:
            self._flush()

    def _flush(self):
        if not self.buf:
            return
        part = pa.chunked_array(self.buf)
        n = len(part)
        if part.null_count:
            mask = _bool_np(pc.is_null(part))
            self.validity[self.offset:self.offset + n] = ~mask
            self.nulls += int(part.null_count)
        if self.req == "text":
            self.text_chunks.extend(part.chunks)
        else:
            if self.req == "float64" and not self.bad:
                # Arrow's float parser also takes "inf"/"nan"/overflow: the
                # contract does not, so the strict path refuses those.
                if part.null_count:
                    self.bad = bool(pc.any(pc.and_(
                        pc.invert(pc.is_finite(part)),
                        pc.invert(pc.is_null(part)))).as_py())
                else:
                    self.bad = not bool(pc.all(pc.is_finite(part)).as_py())
            filled = pc.fill_null(part, 0) if part.null_count else part
            self.values[self.offset:self.offset + n] = _gather_lane(
                filled, self.values.dtype)
        self.offset += n
        self.buf = []
        self.buf_rows = 0

    def finish(self):
        self._flush()
        if self.bad or self.offset != self.row_count:
            return None
        if self.req == "text":
            values = (pa.chunked_array(self.text_chunks) if self.text_chunks
                      else pa.chunked_array([], type=pa.string()))
            return values, self.validity, "text", "string", self.nulls
        if self.req is None:
            return (self.values, self.validity, "int32",
                    "int32" if bool(self.validity.any()) else "null",
                    self.nulls)
        return (self.values, self.validity, self.req, f"{self.req}(csv)",
                self.nulls)


def _header_end(raw: bytes) -> int:
    """Byte offset just past the (first non-blank) header line."""
    pos = 0
    while pos <= len(raw):
        end = raw.find(b"\n", pos)
        seg = raw[pos:] if end < 0 else raw[pos:end]
        body = seg[:-1] if seg.endswith(b"\r") else seg
        if body:
            return len(raw) if end < 0 else end + 1
        pos = len(raw) + 1 if end < 0 else end + 1
    return len(raw)


def _window_starts(raw: bytes, first: int, window: int) -> list[int]:
    """Record-aligned window starts after `first` (no quoted newline here)."""
    starts = [first]
    target = first + window
    while target < len(raw):
        nl = raw.find(b"\n", target)
        if nl < 0:
            break
        starts.append(nl + 1)
        target = nl + 1 + window
    starts.append(len(raw))
    return starts


def _native_columns(raw, header, names, declared, row_count):
    """Arrow-CSV native parse -> {name: column result}, or None.

    Only called when the file has no space/tab (trim is a no-op), no '+' and
    no hex prefix, and no newline inside quotes, so Arrow's own parsers
    accept exactly the contract's literals for the lanes handled here:

      * NA tokens match whole cells and become nulls -- the same validity
        mask the sink path builds, with no per-batch is_in/if_else;
      * integer lanes are the same Arrow integer cast (range-checked); a
        failure returns None and the strict path reports the exact refusal;
      * float lanes are post-checked for finiteness: "inf"/"nan"/overflow
        are refused by the strict path, never accepted here.

    bool and timestamp keep the strict sink path: their Arrow parsers are
    more lenient than the contract's grammar. The file is parsed window by
    window with `read_csv` (the parallel whole-buffer reader); the streaming
    reader is ~7x slower on the same options, and a window keeps peak memory
    at one parsed window instead of the whole parsed table.
    """
    if row_count == 0:
        return None
    types = {}
    for name in names:
        req = declared.get(name)
        if req in ("bool", "timestamp"):
            return None
        types[name] = _native_arrow().get(req or "int32", pa.string())
    sinks = {name: _NativeSink(name, declared.get(name), row_count)
             for name in names}
    convert = _csv().ConvertOptions(
        column_types=types,
        include_columns=names,
        strings_can_be_null=True,
        quoted_strings_can_be_null=True,
        null_values=list(NA_TOKENS),
    )
    parse = _csv().ParseOptions(delimiter=",", quote_char='"',
                               double_quote=True, newlines_in_values=True)
    starts = _window_starts(raw, _header_end(raw), _NATIVE_WINDOW)
    try:
        for a, b in zip(starts, starts[1:]):
            if b <= a:
                continue
            table = _csv().read_csv(
                pa.BufferReader(raw[a:b]),
                read_options=_csv().ReadOptions(column_names=header),
                parse_options=parse,
                convert_options=convert)
            for name in names:
                sinks[name].feed(table.column(name))
    except Exception:  # noqa: BLE001 - the strict path owns the exact refusal
        return None
    out = {}
    for name, sink in sinks.items():
        res = sink.finish()
        if res is None:
            return None
        out[name] = res
    return out


def read_csv(path, columns=None, schema=None) -> dict:
    """Read a CSV file into logical columns + validity masks + provenance."""
    require_pyarrow(_PA_ERR)
    p = check_path(path)
    raw = _read_bytes(p)
    import concurrent.futures as _cf
    _sha_ex = _cf.ThreadPoolExecutor(max_workers=1)
    _sha_future = _sha_ex.submit(_sha256_bytes, raw)
    _validate_utf8(raw, p)
    sha = None
    if _quoted_newline(raw):
        if sha is None:
            sha = _sha_future.result()
        return _read_csv_reference(p, raw, sha, columns, schema)
    blank, record_lines, line_first, line_second, line_last = _physical_lines(
        raw)
    header = _header_line(raw)
    if header is None:
        if sha is None:
            sha = _sha_future.result()
        return _read_csv_reference(p, raw, sha, columns, schema)
    checked = _check_header(header, p)
    if checked != header:
        # A header name that needs trimming: the reference path owns the
        # exact trimmed-name semantics.
        if sha is None:
            sha = _sha_future.result()
        return _read_csv_reference(p, raw, sha, columns, schema)
    names, available = check_columns(columns, header, path=p, fmt="csv")
    declared = check_schema(schema, header, path=p, fmt="csv")
    row_count = record_lines - 1
    first_line = last_line = line_first
    if row_count:
        first_line, last_line = line_second, line_last
    # Content-conditional grammar guards: '+' and hex are the only forms the
    # Arrow integer cast interprets differently from the contract's literal
    # grammar, and a file without the byte cannot contain them.
    has_plus = b"+" in raw
    has_hex = ((b"0x" in raw or b"0X" in raw)
               if (b"x" in raw or b"X" in raw) else False)
    results = None
    plan = plan_csv(
        row_count=row_count, has_plus=has_plus, has_hex=has_hex,
        has_whitespace=b" " in raw or b"\t" in raw,
        lanes=[declared.get(name) or "int32" for name in names])
    if plan["path"] == "native":
        results = _native_columns(raw, header, names, declared, row_count)
    if results is None:
        results = _stream_columns(raw, p, header, names, declared, row_count,
                                  has_plus, has_hex)
    if results is None:
        if sha is None:
            sha = _sha_future.result()
        _sha_ex.shutdown(wait=True)
        return _read_csv_reference(p, raw, sha, columns, schema)
    if sha is None:
        sha = _sha_future.result()
    _sha_ex.shutdown(wait=True)
    del raw
    return _assemble(p, sha, header, names, available, declared, row_count,
                     results, blank, first_line, last_line)


class _Records:
    """Header + data records, with the physical line bookkeeping."""

    def __init__(self, header, data, lines, blank):
        self.header = header
        self.data = data          # list[list[str]]
        self.lines = lines        # line number after each record (csv semantics)
        self.blank = blank

    @property
    def row_count(self):
        return len(self.data)

    def cells(self, pos):
        return [row[pos] for row in self.data]


def _read_records(text: str) -> _Records:
    """[(fields, last_physical_line)] with blank physical lines split out."""
    reader = csv.reader(io.StringIO(text, newline=""),
                        delimiter=",", quotechar='"', doublequote=True)
    records, lines, blank = [], [], 0
    while True:
        try:
            row = next(reader)
        except StopIteration:
            break
        if len(row) == 0:          # a blank physical line yields an empty record
            blank += 1
            continue
        records.append(row)
        lines.append(reader.line_num)
    if not records:
        return _Records([], [], [], blank)
    return _Records(records[0], records[1:], lines, blank)


# ------------------------------------------------------- column conversion

def _as_string_array(cells):
    if isinstance(cells, (pa.Array, pa.ChunkedArray)):
        return cells
    return pa.chunked_array([pa.array(cells, type=pa.string())])


def _to_np(arr, dtype=None) -> np.ndarray:
    """Arrow Array/ChunkedArray -> numpy (a fresh array, never a shared view)."""
    if isinstance(arr, pa.ChunkedArray):
        arr = arr.combine_chunks()
    out = arr.to_numpy(zero_copy_only=False)
    return np.asarray(out, dtype=dtype) if dtype is not None else out


def _bool_np(arr) -> np.ndarray:
    """Arrow boolean Array/ChunkedArray -> numpy bool without pyarrow's bridge.

    `to_numpy` on a boolean array goes through pyarrow's pandas compatibility
    layer, which imports pandas on first use; unpacking the bit-packed buffer
    is both direct and faster. Slices with a bit offset are handled.
    """
    chunks = arr.chunks if isinstance(arr, pa.ChunkedArray) else [arr]
    out = np.empty(len(arr), dtype=bool)
    off = 0
    for c in chunks:
        n = len(c)
        if n:
            buf = c.buffers()[1]
            if buf is None:
                out[off:off + n] = False
            else:
                bit = c.offset
                bits = np.frombuffer(buf, dtype=np.uint8,
                                     count=(bit + n + 7) // 8)
                out[off:off + n] = np.unpackbits(
                    bits, bitorder="little")[bit:bit + n].view(bool)
        off += n
    return out


def _gather_np(arr, dtype) -> np.ndarray:
    """Chunked Arrow array -> one freshly allocated numpy array, one copy.

    Each chunk is read zero-copy and copied straight into the output, so no
    combined Arrow array is materialised and the result never aliases an
    Arrow buffer.
    """
    if isinstance(arr, pa.Array):
        arr = pa.chunked_array([arr])
    out = np.empty(len(arr), dtype=dtype)
    off = 0
    for chunk in arr.chunks:
        view = chunk.to_numpy(zero_copy_only=True)
        out[off:off + len(view)] = view
        off += len(view)
    return out


def _gather_lane(arr, dtype) -> np.ndarray:
    """Primitive Arrow chunks -> one numpy array, one copy, no pandas bridge.

    `to_numpy` on Arrow arrays goes through pyarrow's pandas compatibility
    layer even for zero-copy primitive conversions, importing pandas on first
    use. Reading the values buffer directly is the same zero-copy view.
    """
    out = np.empty(len(arr), dtype=dtype)
    itemsize = np.dtype(dtype).itemsize
    off = 0
    chunks = arr.chunks if isinstance(arr, pa.ChunkedArray) else [arr]
    for c in chunks:
        n = len(c)
        if n:
            buf = c.buffers()[1]
            if buf is None:
                out[off:off + n] = 0
            else:
                out[off:off + n] = np.frombuffer(
                    buf, dtype=dtype, count=n, offset=c.offset * itemsize)
        off += n
    return out


def _first_true(mask) -> int:
    idx = np.flatnonzero(_to_np(mask, bool))
    return int(idx[0]) if idx.size else -1


def _cell_text(arr, i: int) -> str:
    v = arr[i].as_py()
    return "" if v is None else v


def _refuse_cell(cell: str, dtype: str, *, name: str, row: int, p: str):
    raise ValueError(
        f"ColumnarIO: column '{name}' at row {row} in {p} (csv) is {cell!r}, "
        f"which does not parse as the declared {dtype}. "
        f"Cause: the schema is explicit; the reader never coerces a cell into "
        f"a lane it does not parse as (that is how '2.5' becomes 2). "
        f"Fix: clean the cell, or declare the column's real dtype in schema."
    )


class _ColumnSource:
    """One column's raw cells plus the shared trim/NA views."""

    def __init__(self, name, cells, p, base_row=0, trim=True):
        self.name = name
        self.p = p
        self.base_row = int(base_row)   # first row of this slice in the file
        self.arr = _as_string_array(cells)
        # A " \t" trim is a no-op when the file holds no space or tab at all.
        self.trimmed = (pc.ascii_trim(self.arr, characters=" \t") if trim
                        else self.arr)
        self.na = pc.is_in(self.trimmed, value_set=_na_set())
        self._na_np = None

    def refuse_cell(self, i, dtype):
        _refuse_cell(_cell_text(self.arr, i), dtype, name=self.name,
                     row=self.base_row + i, p=self.p)

    def na_numpy(self) -> np.ndarray:
        """The NA mask as numpy, converted once per column slice."""
        if self._na_np is None:
            self._na_np = _to_np(self.na, bool)
        return self._na_np

    def validity(self) -> np.ndarray:
        return ~self.na_numpy()

    def has_na(self) -> bool:
        return bool(self.na_numpy().any())

    def null_count(self) -> int:
        return int(np.count_nonzero(self.na_numpy()))


def _int_values(src: _ColumnSource, dtype, has_plus: bool, has_hex: bool):
    """Integer lane (dtype None = strict inference, int32 only).

    Arrow's integer cast accepts exactly the decimal literals plus hex
    ("0x10") and rejects a leading "+": the grammar differences are handled
    explicitly (plus stripped, hex refused) instead of running a per-cell
    regex over the column. A cast failure is diagnosed cell by cell, in row
    order, so the reported offender is the one the reference loop reports.
    """
    trimmed = src.trimmed
    if has_plus:
        plus = pc.starts_with(trimmed, "+")
        if bool(pc.any(plus).as_py()):
            trimmed = pc.if_else(
                plus, pc.utf8_slice_codeunits(trimmed, start=1), trimmed)
    filled = (pc.if_else(src.na, pa.scalar("0", pa.string()), trimmed)
              if src.has_na() else trimmed)
    target = pa.int64() if dtype == "int64" else pa.int32()
    try:
        v = pc.cast(filled, target)
    except pa.ArrowInvalid:
        _int_failure(src, dtype)
    if has_hex:
        i = _first_true(pc.or_(pc.starts_with(trimmed, "0x"),
                               pc.starts_with(trimmed, "0X")))
        if i >= 0:
            _literal_refusal(src, i, dtype)
    logical = "int64" if dtype == "int64" else "int32"
    return _gather_np(v, np.int64 if dtype == "int64" else np.int32), \
        src.validity(), logical


def _literal_refusal(src: _ColumnSource, i: int, dtype):
    if dtype is None:
        check_not_text(_cell_text(src.trimmed, i), column=src.name,
                       row=src.base_row + i, fmt=str(src.p))
    src.refuse_cell(i, dtype)


def _int_failure(src: _ColumnSource, dtype):
    """Diagnose a failed integer cast in row order (the reference order)."""
    na = _to_np(src.na, bool)
    for i in range(len(na)):
        if na[i]:
            continue
        cell = _cell_text(src.trimmed, i)
        if not INT_LITERAL.match(cell):
            _literal_refusal(src, i, dtype)
        value = int(cell)
        row = src.base_row + i
        if dtype == "int64":
            fit_int64(value, column=src.name, row=row, source_dtype="int64(csv)")
        else:
            fit_int32(value, column=src.name, row=row, source_dtype="int32(csv)")
    # Unreachable: every literal in range casts. A shaped refusal beats a
    # raw Arrow error if a future Arrow version rejects one.
    src.refuse_cell(_first_true(pc.invert(src.na)), dtype or "int32")


def _float_values(src: _ColumnSource):
    filled = (pc.if_else(src.na, pa.scalar("0", pa.string()), src.trimmed)
              if src.has_na() else src.trimmed)
    try:
        v = pc.cast(filled, pa.float64())
    except pa.ArrowInvalid:
        _float_failure(src)
    i = _first_true(pc.and_(pc.invert(pc.is_finite(v)), pc.invert(src.na)))
    if i >= 0:
        src.refuse_cell(i, "float64")
    return _gather_np(v, np.float64), src.validity()


def _float_failure(src: _ColumnSource):
    """Diagnose a failed double cast in row order (the reference order)."""
    na = _to_np(src.na, bool)
    for i in range(len(na)):
        if na[i]:
            continue
        cell = _cell_text(src.trimmed, i)
        if not FLOAT_LITERAL.match(cell):
            src.refuse_cell(i, "float64")
        if not math.isfinite(float(cell)):
            src.refuse_cell(i, "float64")


def _bool_values(src: _ColumnSource):
    low = pc.utf8_lower(src.trimmed)
    ok = pc.is_in(low, value_set=pa.array(list(BOOL_TOKENS)))
    i = _first_true(pc.and_(pc.invert(ok), pc.invert(src.na)))
    if i >= 0:
        src.refuse_cell(i, "bool")
    return _to_np(pc.equal(low, "true"), bool), src.validity()


def _timestamp_values(src: _ColumnSource):
    filled = pc.if_else(src.na, pa.scalar("1970-01-01", pa.string()),
                        src.trimmed)
    try:
        ts = pc.cast(filled, pa.timestamp("us"))
    except pa.ArrowInvalid:
        # Invalid calendar date / unparseable form: the reference loop
        # reproduces the exact per-cell order and error of the original.
        return _timestamp_values_loop(src)
    i = _first_true(pc.and_(pc.invert(pc.match_substring_regex(
        src.trimmed, TIMESTAMP_LITERAL.pattern)), pc.invert(src.na)))
    if i >= 0:
        src.refuse_cell(i, "timestamp")
    return _gather_np(pc.cast(ts, pa.int64()), np.int64), src.validity()


def _timestamp_values_loop(src: _ColumnSource):
    """Reference per-cell timestamp parse (the original reader's code)."""
    n = len(src.arr)
    values = np.zeros(n, dtype=np.int64)
    validity = np.zeros(n, dtype=bool)
    for i in range(n):
        text = _cell_text(src.arr, i)
        t = text.strip(" \t")
        if t in NA_TOKENS:
            continue
        if not TIMESTAMP_LITERAL.match(t):
            src.refuse_cell(i, "timestamp")
        v = np.datetime64(t)          # same raw error as before on bad dates
        if np.isnat(v):
            src.refuse_cell(i, "timestamp")
        values[i] = int(v.astype("datetime64[us]").astype(np.int64))
        validity[i] = True
    return values, validity


def _read_default_column(cells, name, p, has_plus=False, has_hex=False,
                         base_row=0, trim=True):
    """The strict, schema-less inference: integer literals only."""
    src = _ColumnSource(name, cells, p, base_row=base_row, trim=trim)
    values, validity, _ = _int_values(src, None, has_plus, has_hex)
    source_dtype = "int32" if bool(validity.any()) else "null"
    return values, validity, "int32", source_dtype, src.null_count()


def _read_typed_column(cells, name, dtype, p, has_plus=False, has_hex=False,
                       base_row=0, trim=True):
    """One column parsed in an explicitly declared lane."""
    src = _ColumnSource(name, cells, p, base_row=base_row, trim=trim)
    nulls = src.null_count()
    if dtype == "text":
        if src.has_na():
            values = pc.if_else(src.na, pa.scalar(None, pa.string()), src.arr)
        else:
            values = src.arr
        return values, src.validity(), "text", "string", nulls
    if dtype in ("int32", "int64"):
        values, validity, _ = _int_values(src, dtype, has_plus, has_hex)
        return values, validity, dtype, f"{dtype}(csv)", nulls
    if dtype == "float64":
        values, validity = _float_values(src)
        return values, validity, dtype, "float64(csv)", nulls
    if dtype == "bool":
        values, validity = _bool_values(src)
        return values, validity, dtype, "bool(csv)", nulls
    if dtype == "timestamp":
        values, validity = _timestamp_values(src)
        return values, validity, dtype, "timestamp(csv)", nulls
    src.refuse_cell(0, dtype)


def _read_csv_reference(p, raw, sha, columns, schema):
    """The exact csv.reader path (reference parser + reference messages)."""
    text = raw.decode("utf-8")
    rec = _read_records(text)
    if not rec.header:
        raise ValueError(
            f"ColumnarIO: {p} (csv) is empty -- it has no header row. "
            f"Cause: the header IS the schema. Without it there is no column "
            f"to read, no dtype to infer and no provenance to state; inferring "
            f"column names would be a guess. "
            f"Fix: write a header row, or read the file outside this reader."
        )
    header = _check_header(rec.header, p)
    _check_field_counts(header, rec.data, p)
    names, available = check_columns(columns, header, path=p, fmt="csv")
    declared = check_schema(schema, header, path=p, fmt="csv")
    row_count = rec.row_count
    first_line = rec.lines[1] if row_count else rec.lines[0]
    last_line = rec.lines[-1] if row_count else rec.lines[0]
    has_plus = b"+" in raw
    has_hex = ((b"0x" in raw or b"0X" in raw)
               if (b"x" in raw or b"X" in raw) else False)
    trim = b" " in raw or b"\t" in raw
    results = {}
    for name in names:
        cells = rec.cells(header.index(name))
        if declared.get(name) is None:
            results[name] = _read_default_column(cells, name, p, has_plus,
                                                 has_hex, trim=trim)
        else:
            results[name] = _read_typed_column(cells, name, declared[name], p,
                                               has_plus, has_hex, trim=trim)
    return _assemble(p, sha, header, names, available, declared, row_count,
                     results, rec.blank, first_line, last_line)


def _assemble(p, sha, header, names, available, declared, row_count, results,
              blank, first_line, last_line):
    out_columns = {}
    col_prov = {}
    for name in names:
        pos = header.index(name)
        req = declared.get(name)
        values, validity, dtype, source_dtype, nulls = results[name]
        prov = column_provenance(
            name=name, path=p, sha256=sha, row_count=row_count,
            source_dtype=source_dtype, dtype=dtype, nulls=nulls,
            slices=[csv_record_slice(0, row_count, first_line, last_line)],
            extra={"na_tokens": list(NA_TOKENS),
                   "inferred": source_dtype if req is None else dtype,
                   "declared": req, "header_position": pos})
        out_columns[name] = {
            "name": name,
            "values": values,
            "validity": validity,
            "dtype": dtype,
            "source_dtype": source_dtype,
            "nulls": nulls,
            "row_count": row_count,
            "provenance": prov,
        }
        col_prov[name] = prov

    return {
        "columns": out_columns,
        "column_names": list(names),
        "row_count": row_count,
        "format": "csv",
        "schema": {name: out_columns[name]["dtype"] for name in names},
        "provenance": table_provenance(
            path=p, fmt="csv", sha256=sha, row_count=row_count,
            columns=col_prov,
            extra={"na_tokens": list(NA_TOKENS),
                   "blank_lines_skipped": blank,
                   "available_columns": available,
                   "schema_declared": dict(declared)}),
    }


def _check_header(header, p: str):
    names = [str(h).strip(" \t") for h in header]
    empty = [i for i, n in enumerate(names) if n == ""]
    if empty:
        raise ValueError(
            f"ColumnarIO: header of {p} (csv) has an empty name at position(s) "
            f"{empty}. Cause: an unnamed column cannot be projected or given a "
            f"provenance record. "
            f"Fix: name every column in the header row."
        )
    seen = set()
    dupes = sorted({n for n in names if n in seen or seen.add(n)})
    if dupes:
        raise ValueError(
            f"ColumnarIO: header of {p} (csv) names {dupes} more than once. "
            f"Cause: a duplicate column name makes projection ambiguous and "
            f"silently drops one of the columns. "
            f"Fix: give every column a unique name."
        )
    return names


def _check_field_counts(header, data, p: str):
    width = len(header)
    bad = [(i, len(row)) for i, row in enumerate(data) if len(row) != width]
    if bad:
        i, got = bad[0]
        raise ValueError(
            f"ColumnarIO: record {i} of {p} (csv) has {got} field(s) but the "
            f"header declares {width}; first offender is record {i} "
            f"({len(bad)} of {len(data)} affected). "
            f"Cause: an unquoted delimiter in a value would otherwise shift "
            f"every later cell, returning a wrong number attributed to the "
            f"wrong column. "
            f"Fix: quote any value containing a comma, or fix the field count."
        )
