# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""Compute-stage entries on the existing persistent cache mechanics.

There is no second cache here. Every directory, manifest, lock, atomic
publication, LRU eviction and cleanup is the NfsCache Extension's
(``Storage/NfsCache/_lib/cache.py``), reached through its registered aliases;
the payload is an ordinary NFS v1 file (``Storage/NfsSnapshot``) holding the
stage result as one nullable column named ``values``. This module only maps a
stage key to that payload:

* write: NFS payload first, then the manifest -- an interrupted write is
  never a valid entry (the publication order is the cache's, not ours);
* read: open the payload by column, read only the needed column, close the
  reader (page arrays keep their backing bytes alive as numpy bases);
* a wrong-typed or unreadable payload is a MISS with a reason, never an
  exception and never a partial result;
* the cache root is the same marked root the prepared-dataset cache uses:
  sharing it means one ownership marker, one eviction policy, one clear.

Payload layout (v1): one NFS series with a single column ``values`` whose
logical type is the stage's logical dtype and whose validity sidecar is the
stage's validity (absent when every row is valid).
"""

from __future__ import annotations

import platform
from pathlib import Path

import numpy as np

from . import keys

_box = {}


def set_kernel(kernel):
    _box["kernel"] = kernel


def kernel():
    k = _box.get("kernel")
    if k is None:
        import numfast as nf
        k = _box["kernel"] = nf.get_kernel()
    return k


def _a(name):
    return kernel().alias[name]


def _pkg_version():
    try:
        import numfast
        return str(numfast.__version__)
    except Exception:  # noqa: BLE001
        return "unknown"


# -- root --------------------------------------------------------------------

def default_root():
    return str(_a("nfs_cache_default_root")())


def root(cache_dir=None):
    return default_root() if cache_dir is None else str(cache_dir)


# -- lookup / read -----------------------------------------------------------

def check(key_fields, cache_dir=None, verify_data=False, touch=True):
    """Look one stage key up through the shared cache mechanics."""
    return _a("nfs_cache_check")(root(cache_dir), key_fields,
                                 verify_data=bool(verify_data),
                                 touch=bool(touch))


def read_stage(payload_path):
    """(values, validity, logical) of one payload; raises ValueError if bad."""
    a = _a
    handle = a("nfs_snapshot_open")(str(payload_path), mmap_read=True,
                                   verify=True, columns=["values"])
    try:
        res = a("nfs_snapshot_read")(handle, ["values"])
    finally:
        a("nfs_snapshot_close")(handle)
    columns = res.get("columns") or {}
    rec = columns.get("values")
    if rec is None:
        raise ValueError("stage payload has no 'values' column")
    values = rec.get("values")
    if not isinstance(values, np.ndarray):
        values = np.asarray(values)
    validity = rec.get("validity")
    if validity is not None:
        validity = np.ascontiguousarray(np.asarray(validity, dtype=bool))
    return values, validity, rec.get("logical")


# -- publication -------------------------------------------------------------

def publish(key_fields, values, validity, dtype, op, cache_dir=None,
            max_bytes=None):
    """Create the entry for ``key_fields`` if it does not exist.

    Returns ``(manifest, hit)``; ``hit`` is True when another writer (this
    process or a concurrent one) already published a valid entry and nothing
    was written.
    """
    values = np.ascontiguousarray(np.asarray(values))
    if validity is not None:
        validity = np.ascontiguousarray(np.asarray(validity, dtype=bool))

    def write(staging):
        path = Path(staging) / "stage.nfs"
        rec = {"name": "values", "logical": str(dtype), "values": values}
        if validity is not None:
            rec["validity"] = validity
        meta = {"numfast": {"version": _pkg_version(),
                            "object_kind": "series",
                            "writer": "nf.stage_cache"}}
        _a("nfs_snapshot_write")(str(path), "series", [rec], profile="fast",
                                 metadata=meta)
        handle = _a("nfs_snapshot_open")(str(path))
        try:
            inf = _a("nfs_snapshot_info")(handle)
        finally:
            _a("nfs_snapshot_close")(handle)
        return {
            "data_path": path,
            "prepared": {
                "format": inf["format"],
                "format_version": inf["format_version"],
                "min_reader": inf["min_reader"],
                "object": inf["object"],
                "rows": int(inf["row_count"]),
                "columns": [{"name": c["name"], "logical": c["logical"],
                             "physical": c["physical"],
                             "nullable": c["nullable"]}
                            for c in inf["columns"]],
                "profile": inf["profile"],
                "blocks": inf["block_count"],
                "pages": inf["page_count"],
                "file_bytes": inf["file_bytes"],
                "logical": str(dtype),
                "physical": str(values.dtype),
                "nullable": validity is not None,
                "null_rows": (0 if validity is None
                              else int(np.count_nonzero(~validity))),
            },
            "producer": {"stage_cache": keys.LOGIC_VERSION,
                         "numfast": _pkg_version(),
                         "python": platform.python_version()},
        }

    src = {"stage": {"op": op, "dtype": str(dtype)}}
    cache_root = _a("nfs_cache_ensure_root")(root(cache_dir))
    return _a("nfs_cache_publish")(cache_root, key_fields, write,
                                   source=src,
                                   producer={"stage_cache":
                                             keys.LOGIC_VERSION},
                                   max_bytes=max_bytes)


def evict_after_hit(key, max_bytes, cache_dir=None):
    """Apply the size bound after a hit (publication does it on a write)."""
    if max_bytes is None:
        return None
    return _a("nfs_cache_evict")(root(cache_dir), int(max_bytes),
                                 protect=key)


# -- management --------------------------------------------------------------

def info(cache_dir=None, entries=True, limit=0):
    return _a("nfs_cache_info")(root(cache_dir), entries=bool(entries),
                                limit=int(limit))


def clear(cache_dir=None, key=None, older_than=None):
    return _a("nfs_cache_clear")(root(cache_dir), key=key,
                                 older_than=older_than)


def entry_dir(key, cache_dir=None):
    return str(_a("nfs_cache_entry_dir")(root(cache_dir), key))
