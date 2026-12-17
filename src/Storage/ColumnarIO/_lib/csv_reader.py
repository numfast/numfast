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

The CSV reader materialises the file's records. That is a deliberate trade:
exact row counts and exact per-row provenance are not available from a stream,
and provenance is the point of this extension.
"""
from __future__ import annotations

import csv
import io
import math

import numpy as np

try:
    import pyarrow as pa
    _PA_ERR = None
except ImportError as e:  # optional dependency: import stays clean
    pa = None
    _PA_ERR = e

from .guards import (BOOL_TOKENS, FLOAT_LITERAL, INT_LITERAL, NA_TOKENS,
                     TIMESTAMP_LITERAL, check_columns, check_not_text,
                     check_path, check_schema, fit_int32, fit_int64,
                     require_pyarrow)
from .provenance import (column_provenance, csv_record_slice, file_sha256,
                         table_provenance)


def _decode(p: str) -> str:
    """UTF-8 the file. A decode failure names the byte offset; never guesses."""
    raw = open(p, "rb").read()
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(
            f"ColumnarIO: {p} is not valid UTF-8 at byte {exc.start} "
            f"({exc.reason}). Cause: the reader decodes explicitly and refuses "
            f"rather than substituting a replacement character, which would "
            f"fabricate data. "
            f"Fix: write the CSV as UTF-8, or read it with a decoder that "
            f"declares its source encoding."
        ) from None


def _read_records(p: str):
    """[(fields, last_physical_line)] with blank physical lines already split out."""
    text = _decode(p)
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
    return records, lines, blank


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


def _parse_cell(text: str, *, name: str, row: int, p: str):
    """One cell -> (value, is_valid). An NA token is (0, False); never a value."""
    t = text.strip(" \t")
    if t in NA_TOKENS:
        return 0, False
    if not INT_LITERAL.match(t):
        check_not_text(t, column=name, row=row, fmt=str(p))
    return fit_int32(int(t), column=name, row=row, source_dtype="int32(csv)"), True


def _refuse_cell(cell: str, dtype: str, *, name: str, row: int, p: str):
    raise ValueError(
        f"ColumnarIO: column '{name}' at row {row} in {p} (csv) is {cell!r}, "
        f"which does not parse as the declared {dtype}. "
        f"Cause: the schema is explicit; the reader never coerces a cell into "
        f"a lane it does not parse as (that is how '2.5' becomes 2). "
        f"Fix: clean the cell, or declare the column's real dtype in schema."
    )


def _parse_typed_cell(text: str, dtype: str, *, name: str, row: int, p: str):
    """One cell parsed in an explicitly declared lane -> (value, is_valid)."""
    t = text.strip(" \t")
    if t in NA_TOKENS:
        return (0.0 if dtype == "float64" else
                "" if dtype == "text" else 0), False
    if dtype == "text":
        # Verbatim: trimming is a transformation, not a read. NA above is
        # matched on the trimmed form so " NA " is still a null.
        return text, True
    if dtype in ("int32", "int64"):
        if not INT_LITERAL.match(t):
            _refuse_cell(text, dtype, name=name, row=row, p=p)
        v = int(t)
        if dtype == "int32":
            return fit_int32(v, column=name, row=row, source_dtype="int32(csv)"), True
        return fit_int64(v, column=name, row=row, source_dtype="int64(csv)"), True
    if dtype == "float64":
        if not FLOAT_LITERAL.match(t):
            _refuse_cell(text, dtype, name=name, row=row, p=p)
        v = float(t)
        if not math.isfinite(v):
            _refuse_cell(text, dtype, name=name, row=row, p=p)
        return v, True
    if dtype == "bool":
        if t.lower() not in BOOL_TOKENS:
            _refuse_cell(text, dtype, name=name, row=row, p=p)
        return BOOL_TOKENS[t.lower()], True
    if dtype == "timestamp":
        if not TIMESTAMP_LITERAL.match(t):
            _refuse_cell(text, dtype, name=name, row=row, p=p)
        v = np.datetime64(t)
        if np.isnat(v):
            _refuse_cell(text, dtype, name=name, row=row, p=p)
        return int(v.astype("datetime64[us]").astype(np.int64)), True
    _refuse_cell(text, dtype, name=name, row=row, p=p)


def read_csv(path, columns=None, schema=None) -> dict:
    """Read a CSV file into logical columns + validity masks + provenance."""
    require_pyarrow(_PA_ERR)
    p = check_path(path)
    sha = file_sha256(p)
    records, lines, blank = _read_records(p)
    if not records:
        raise ValueError(
            f"ColumnarIO: {p} (csv) is empty -- it has no header row. "
            f"Cause: the header IS the schema. Without it there is no column "
            f"to read, no dtype to infer and no provenance to state; inferring "
            f"column names would be a guess. "
            f"Fix: write a header row, or read the file outside this reader."
        )
    header = _check_header(records[0], p)
    data = records[1:]
    _check_field_counts(header, data, p)
    names, available = check_columns(columns, header, path=p, fmt="csv")
    declared = check_schema(schema, header, path=p, fmt="csv")
    n = len(data)
    row_count = n

    out_columns = {}
    col_prov = {}
    for name in names:
        pos = header.index(name)
        req = declared.get(name)
        if req is None:
            values, validity, dtype, source_dtype, nulls = _read_default_column(
                data, pos, name, p, row_count)
        else:
            values, validity, dtype, source_dtype, nulls = _read_typed_column(
                data, pos, name, req, p, row_count)
        first_line = lines[1] if n else lines[0]
        last_line = lines[-1] if n else lines[0]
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


def _read_default_column(data, pos, name, p, row_count):
    """The strict, schema-less inference: integer literals only."""
    values = np.zeros(row_count, dtype=np.int32)   # fresh allocation
    validity = np.zeros(row_count, dtype=bool)     # fresh allocation
    nulls = 0
    any_value = False
    for i in range(row_count):
        v, ok = _parse_cell(data[i][pos], name=name, row=i, p=p)
        if ok:
            values[i] = v
            validity[i] = True
            any_value = True
        else:
            nulls += 1               # values[i] stays 0; absence is the mask
    source_dtype = "int32" if any_value else "null"
    return values, validity, "int32", source_dtype, nulls


def _read_typed_column(data, pos, name, dtype, p, row_count):
    """One column parsed in an explicitly declared lane."""
    nulls = 0
    if dtype == "text":
        cells = []
        validity = np.zeros(row_count, dtype=bool)
        for i in range(row_count):
            v, ok = _parse_typed_cell(data[i][pos], dtype, name=name, row=i, p=p)
            cells.append(v if ok else None)
            validity[i] = ok
            nulls += 0 if ok else 1
        values = pa.chunked_array([pa.array(cells, type=pa.string())])
        return values, validity, "text", "string", nulls
    np_dtype = {"int32": np.int32, "int64": np.int64,
                "float64": np.float64, "bool": np.bool_,
                "timestamp": np.int64}[dtype]
    values = np.zeros(row_count, dtype=np_dtype)
    validity = np.zeros(row_count, dtype=bool)
    for i in range(row_count):
        v, ok = _parse_typed_cell(data[i][pos], dtype, name=name, row=i, p=p)
        if ok:
            values[i] = v
            validity[i] = True
        else:
            nulls += 1
    source_dtype = {"int32": "int32(csv)", "int64": "int64(csv)",
                    "float64": "float64(csv)", "bool": "bool(csv)",
                    "timestamp": "timestamp(csv)"}[dtype]
    return values, validity, dtype, source_dtype, nulls
