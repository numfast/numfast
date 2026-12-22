# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""Profile reuse through the managed persistent cache (NfsCache).

A profile is a prepared artifact like any other: content-addressed by the
source identity plus the profiler identity and options, stored atomically,
validated on read, evictable by the same LRU. The payload is one NFS v1 file
holding the profile JSON as a uint8 column -- no second file format, no
profiles in the user's data directories (the cache root carries its own
marker and clearing it never touches ``nf.save`` output).

A stale entry can only cost a miss, never a wrong profile: the key contains
the source identity and the profiler/option versions.
"""

import json

import numpy as np

PROFILE_CACHE_SCHEMA = "numfast-profile"


def key_fields(source_record, options):
    """Canonical cache key fields of one profile."""
    return {"schema": PROFILE_CACHE_SCHEMA,
            "source": source_record,
            "options": options}


def _root(kernel, cache_dir):
    return kernel.alias["nfs_cache_ensure_root"](
        str(cache_dir) if cache_dir is not None
        else kernel.alias["nfs_cache_default_root"]())


def lookup(kernel, fields, cache_dir=None, touch=True):
    """The stored profile for ``fields`` or None (never raises for a miss)."""
    try:
        root = _root(kernel, cache_dir)
        res = kernel.alias["nfs_cache_check"](
            str(root), fields, verify_data=False, touch=bool(touch))
        if not res.get("hit"):
            return None
        _man, payload = kernel.alias["nfs_cache_open_entry"](
            str(root), fields, verify_data=False, touch=bool(touch))
        handle = kernel.alias["nfs_snapshot_open"](str(payload))
        try:
            got = kernel.alias["nfs_snapshot_read"](handle, columns=["profile"])
        finally:
            kernel.alias["nfs_snapshot_close"](handle)
        rec = got["columns"]["profile"]
        raw = np.asarray(rec["values"]).reshape(-1).astype(
            np.uint8, copy=False).tobytes()
        profile = json.loads(raw.decode("utf-8"))
    except Exception:  # noqa: BLE001 - reuse is an optimisation: a broken
        # entry must cost a miss and a rebuild, never the caller's call.
        return None
    profile.setdefault("reuse", {})["reused"] = True
    profile["reuse"]["cache_key"] = res.get("key")
    return profile


def store(kernel, fields, profile, source_record, cache_dir=None,
          max_bytes=None):
    """Publish ``profile`` under ``fields``; returns the cache key."""
    root = _root(kernel, cache_dir)
    raw = json.dumps(profile, sort_keys=True, separators=(",", ":"),
                     allow_nan=False).encode("utf-8")
    payload = np.frombuffer(raw, dtype=np.uint8).copy()

    def write(staging):
        from pathlib import Path
        data_path = Path(staging) / "data.nfs"
        kernel.alias["nfs_snapshot_write"](
            str(data_path), "array",
            [{"name": "profile", "logical": "tensor", "physical": "uint8",
              "values": payload, "shape": [int(payload.size)],
              "metadata": {"payload": "data-profile JSON"}}],
            profile="compact", metadata={"numfast_profile": {
                "schema": PROFILE_CACHE_SCHEMA,
                "bytes": int(payload.size)}})
        handle = kernel.alias["nfs_snapshot_open"](str(data_path))
        try:
            info = kernel.alias["nfs_snapshot_info"](handle)
        finally:
            kernel.alias["nfs_snapshot_close"](handle)
        return {"data_path": data_path,
                "prepared": {"format": info["format"],
                             "format_version": info["format_version"],
                             "min_reader": info["min_reader"],
                             "object": info["object"],
                             "rows": info["row_count"],
                             "columns": [{"name": c["name"],
                                          "logical": c["logical"],
                                          "physical": c["physical"],
                                          "nullable": c["nullable"]}
                                         for c in info["columns"]],
                             "profile": info["profile"],
                             "dictionary": [],
                             "incremental": None},
                "producer": {"numfast_profile": PROFILE_CACHE_SCHEMA}}

    kw = {}
    if max_bytes is not None:
        kw["max_bytes"] = int(max_bytes)
    man, _hit = kernel.alias["nfs_cache_publish"](
        str(root), fields, write, source_record or {"kind": "memory"},
        {"numfast_profile": PROFILE_CACHE_SCHEMA}, **kw)
    return man["key"]


__all__ = ["PROFILE_CACHE_SCHEMA", "key_fields", "lookup", "store"]
