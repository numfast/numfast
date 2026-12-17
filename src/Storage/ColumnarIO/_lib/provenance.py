# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""Provenance: the ability to explain where every value came from.

A reader that cannot say "this value came from row 41 of row-group 2 of
file X, whose SHA-256 is ...", has thrown away the one advantage a columnar
engine has over a pile of NumPy arrays: it can account for its data.

Every column read carries, at minimum:
    source path, file SHA-256, row count, source dtype, logical dtype,
    and the exact slice(s) the data came from (Parquet: the row-groups;
    CSV: the record range and physical line range).

The SHA-256 is of the WHOLE file as it exists on disk, streamed in 1 MiB
chunks -- not of the bytes this reader happened to touch. Two reads of the
same path return the same digest; a changed file returns a different one.
"""
from __future__ import annotations

import hashlib

_CHUNK = 1 << 20  # 1 MiB


def file_sha256(path: str) -> str:
    """Hex SHA-256 of the whole file, streamed (never loads the file)."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            block = fh.read(_CHUNK)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def row_group_slice(index: int, row_start: int, rows: int) -> dict:
    """One Parquet row-group contribution, recorded explicitly."""
    return {
        "kind": "row_group",
        "index": int(index),
        "row_start": int(row_start),
        "row_stop": int(row_start) + int(rows),
        "rows": int(rows),
    }


def csv_record_slice(row_start: int, rows: int, first_line, last_line) -> dict:
    """One CSV record range contribution, recorded explicitly."""
    return {
        "kind": "csv_records",
        "row_start": int(row_start),
        "row_stop": int(row_start) + int(rows),
        "rows": int(rows),
        "first_line": first_line,
        "last_line": last_line,
    }


def column_provenance(*, name, path, sha256, row_count, source_dtype, dtype,
                      nulls, slices, extra=None) -> dict:
    """The provenance record carried by exactly one column of one read."""
    prov = {
        "name": str(name),
        "path": str(path),
        "sha256": str(sha256),
        "row_count": int(row_count),
        "source_dtype": str(source_dtype),
        "dtype": str(dtype),
        "nulls": int(nulls),
        "slices": list(slices),
    }
    if extra:
        prov.update(extra)
    return prov


def table_provenance(*, path, fmt, sha256, row_count, columns,
                     extra=None) -> dict:
    """The provenance record carried by one read (one file, one call)."""
    prov = {
        "path": str(path),
        "format": str(fmt),
        "sha256": str(sha256),
        "row_count": int(row_count),
        "column_count": len(columns),
        "columns": {name: columns[name] for name in columns},
    }
    if extra:
        prov.update(extra)
    return prov
