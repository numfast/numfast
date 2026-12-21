# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""Extension-internal API of NFS v1: handles in, plain records out.

The public boundary of the numfast package wraps these calls; nothing here
imports the package. A handle is a live Python object (Writer or Reader),
never a file descriptor number or a pointer.
"""

from . import codec
from .format import FORMAT_NAME, MAJOR, METADATA_VERSION, MINOR, fail
from .reader import DEFAULT_CACHE_BYTES, Reader
from .writer import (COMPACT_PAGE_BYTES, FAST_PAGE_BYTES, PROFILES, Writer,
                     schema_from_records, write_snapshot)


def write(path, object_kind, columns, profile="fast", block_rows=None,
          metadata=None, extensions=None, page_bytes=None, page_rows=None,
          codecs=None, atomic=True, overwrite=True):
    return write_snapshot(
        path, object_kind, columns, profile=profile, block_rows=block_rows,
        metadata=metadata, extensions=extensions, page_bytes=page_bytes,
        page_rows=page_rows, codecs=codecs, atomic=atomic, overwrite=overwrite)


def writer_open(path, object_kind, columns, profile="fast", metadata=None,
                extensions=None, page_bytes=None, page_rows=None,
                block_rows=None, codecs=None, atomic=True, overwrite=True):
    """Open an append writer. ``columns`` are records without data or schema
    entries; only their type fields are read."""
    schema = schema_from_records(columns)
    return Writer(path, object_kind, schema, profile=profile,
                  metadata=metadata, extensions=extensions,
                  page_bytes=page_bytes, page_rows=page_rows,
                  block_rows=block_rows, codecs=codecs, atomic=atomic,
                  overwrite=overwrite)


def writer_block(handle, columns):
    handle.write(columns)


def writer_close(handle):
    return handle.close()


def writer_abort(handle):
    handle.abort()


def open_reader(path, mmap_read=True, cache_bytes=DEFAULT_CACHE_BYTES,
                verify=True, columns=None):
    return Reader(path, mmap_read=mmap_read, cache_bytes=cache_bytes,
                  verify=verify, columns=columns)


def read(handle, columns=None, row_start=None, row_stop=None):
    return handle.read(columns, row_start, row_stop)


def read_block(handle, idx, columns=None):
    return handle.read_block(idx, columns)


def select_columns(handle, columns):
    return handle.select_columns(columns)


def columns(handle):
    return handle.column_names()


def info(handle):
    cols = []
    for c in handle.columns:
        cols.append({
            "name": c["name"], "logical": c["logical"],
            "physical": c["physical"], "nullable": bool(c.get("nullable",
                                                              True)),
            "unit": c.get("unit"), "timezone": c.get("timezone"),
            "shape": c.get("shape"),
            "value_type": c.get("value_type"),
        })
    return {
        "path": handle.path,
        "format": FORMAT_NAME,
        "format_version": list(handle.file_version),
        "min_reader": list(handle.min_reader),
        "object": handle.object,
        "profile": handle.profile,
        "row_count": int(handle.row_count),
        "block_count": len(handle.blocks),
        "page_count": len(handle.pages),
        "columns": cols,
        "file_bytes": int(handle._file_size),
        "footer_bytes": int(handle.header["footer_stored"]),
        "metadata": handle.meta.get("metadata") or {},
        "extensions": handle.meta.get("extensions") or {},
        "dictionaries": [
            {"id": int(d.get("id", i)), "column": d.get("column"),
             "value_type": d.get("value_type"), "d": int(d.get("d", 0))}
            for i, d in enumerate(handle.meta.get("dictionaries") or [])],
        "stats": handle.stats,
    }


def block_info(handle, idx):
    idx = int(idx)
    if idx < 0 or idx >= len(handle.blocks):
        raise fail(f"nfs: block {idx} is outside [0, {len(handle.blocks)})")
    b = handle.blocks[idx]
    return {"id": idx, "row_start": int(b.get("row_start") or 0),
            "rows": int(b["rows"])}


def close(handle):
    handle.close()


def codec_info():
    return {"available": codec.available(),
            "profiles": list(PROFILES),
            "page_bytes": {"fast": FAST_PAGE_BYTES,
                           "compact": COMPACT_PAGE_BYTES}}


def format_info():
    """Identity of the NFS format this build reads and writes.

    Result-affecting for any prepared representation, so a cache key must
    include it: the same logical table written under a different format
    version is a different prepared artifact.
    """
    return {"name": FORMAT_NAME, "version": [MAJOR, MINOR],
            "min_reader": [MAJOR, MINOR],
            "metadata_version": METADATA_VERSION,
            "endianness": "little"}
