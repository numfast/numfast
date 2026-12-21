# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""NfsCache Extension entry: managed persistent cache of prepared datasets.

The cache is a directory of immutable entries keyed by a SHA-256 over
everything that affects the prepared result (source content, import and
conversion parameters, NFS format version, NumFast logic identity). It is
strictly separate from user NFS files: only a directory carrying the
``.numfast-cache`` marker is ever written to or cleared, and ``nf.save``
never goes through the cache.

This module only re-exports the _lib implementation and fills
kernel.metadata; no business logic lives here.
"""
from _lib import cache as _cache

nfs_cache_key = _cache.digest
nfs_cache_canonical_json = _cache.canonical_json
nfs_cache_check = _cache.check
nfs_cache_open_entry = _cache.open_entry
nfs_cache_publish = _cache.publish
nfs_cache_entry_dir = _cache.entry_dir_for
nfs_cache_info = _cache.info
nfs_cache_clear = _cache.clear
nfs_cache_evict = _cache.evict
nfs_cache_version = _cache.version_info
nfs_cache_default_root = _cache.default_root
nfs_cache_ensure_root = _cache.ensure_root
nfs_cache_file_digest = _cache.file_digest


def setup(kernel):
    md = kernel.metadata.setdefault("NfsCache", {})
    md["version"] = "0.1.0"
    md["cache_version"] = _cache.CACHE_VERSION
    md["logic_version"] = _cache.CACHE_LOGIC_VERSION
    md["layout"] = "entries/<k2>/<key>/{manifest.json,data-*.nfs}"
    md["publication"] = "atomic: payload renamed first, manifest written last"
    md["locking"] = "OS file lock per entry (released on process death)"
    md["ownership"] = "only directories carrying .numfast-cache are touched"


PUBLIC = {
    "nfs_cache_key": nfs_cache_key,
    "nfs_cache_canonical_json": nfs_cache_canonical_json,
    "nfs_cache_check": nfs_cache_check,
    "nfs_cache_open_entry": nfs_cache_open_entry,
    "nfs_cache_publish": nfs_cache_publish,
    "nfs_cache_entry_dir": nfs_cache_entry_dir,
    "nfs_cache_info": nfs_cache_info,
    "nfs_cache_clear": nfs_cache_clear,
    "nfs_cache_evict": nfs_cache_evict,
    "nfs_cache_version": nfs_cache_version,
    "nfs_cache_default_root": nfs_cache_default_root,
    "nfs_cache_ensure_root": nfs_cache_ensure_root,
    "nfs_cache_file_digest": nfs_cache_file_digest,
}
