# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""NfsSnapshot Extension entry: NFS - NumFast Storage v1.

The format is `nfs-v1` (see _specs/numfast/
S21_NFS_SNAPSHOT_FORMAT.md): a versioned, page-based container for prepared
NumFast representations -- numeric Series, dictionary TEXT, timestamps,
Tables, dense arrays and block sequences -- independent of process
addresses, ABI, machine layout and NumFast version. "NFS" names the storage
format, not only a snapshot: the same container will carry Table, Series,
Time Series, Tensor and streaming.

This module only re-exports the _lib implementation and fills
kernel.metadata; no business logic lives here.
"""
from _lib import api as _api

nfs_snapshot_write = _api.write
nfs_snapshot_writer_open = _api.writer_open
nfs_snapshot_writer_block = _api.writer_block
nfs_snapshot_writer_close = _api.writer_close
nfs_snapshot_writer_abort = _api.writer_abort
nfs_snapshot_open = _api.open_reader
nfs_snapshot_read = _api.read
nfs_snapshot_read_block = _api.read_block
nfs_snapshot_select_columns = _api.select_columns
nfs_snapshot_columns = _api.columns
nfs_snapshot_info = _api.info
nfs_snapshot_block_info = _api.block_info
nfs_snapshot_close = _api.close
nfs_snapshot_codec_info = _api.codec_info
nfs_snapshot_format_info = _api.format_info

_box = {}


def setup(kernel):
    _box["kernel"] = kernel
    md = kernel.metadata.setdefault("NfsSnapshot", {})
    md["version"] = "0.1.0"
    md["format"] = "nfs-v1"
    md["profiles"] = ["fast", "compact"]
    md["lazy"] = "footer-resident index; pages read on demand; bounded cache"
    md["integrity"] = "crc32 per page, footer, header, trailer"


PUBLIC = {
    "nfs_snapshot_write": nfs_snapshot_write,
    "nfs_snapshot_writer_open": nfs_snapshot_writer_open,
    "nfs_snapshot_writer_block": nfs_snapshot_writer_block,
    "nfs_snapshot_writer_close": nfs_snapshot_writer_close,
    "nfs_snapshot_writer_abort": nfs_snapshot_writer_abort,
    "nfs_snapshot_open": nfs_snapshot_open,
    "nfs_snapshot_read": nfs_snapshot_read,
    "nfs_snapshot_read_block": nfs_snapshot_read_block,
    "nfs_snapshot_select_columns": nfs_snapshot_select_columns,
    "nfs_snapshot_columns": nfs_snapshot_columns,
    "nfs_snapshot_info": nfs_snapshot_info,
    "nfs_snapshot_block_info": nfs_snapshot_block_info,
    "nfs_snapshot_close": nfs_snapshot_close,
    "nfs_snapshot_codec_info": nfs_snapshot_codec_info,
    "nfs_snapshot_format_info": nfs_snapshot_format_info,
}
