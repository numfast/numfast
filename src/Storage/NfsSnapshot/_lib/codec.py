# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""Page codecs: none, zlib, Zstandard and LZ4 frame.

A codec is a property of a page, recorded by id in the footer, so a file may
mix them (metadata zlib, one text page zstd, numeric pages raw). Every codec
name maps to a standard container -- zlib (RFC 1950), Zstandard (RFC 8878),
LZ4 frame -- never to a private byte stream, so an independent reader in
another language can decode the same page.

Availability is runtime truth: zlib is stdlib, Zstandard comes from
``zstandard`` or ``pyzstd``, LZ4 frame from ``lz4.frame`` or pyarrow's codec.
A writer only selects a codec that is available; a reader that lacks the
codec refuses that page by name instead of guessing.
"""

import io
import zlib

from .format import NfsFormatError, fail

CODEC_NONE = 0
CODEC_ZLIB = 1
CODEC_ZSTD = 2
CODEC_LZ4 = 3

CODEC_IDS = {"none": CODEC_NONE, "zlib": CODEC_ZLIB,
             "zstd": CODEC_ZSTD, "lz4": CODEC_LZ4}
CODEC_NAMES = {v: k for k, v in CODEC_IDS.items()}

#: Compression level per codec when the profile asks for "best size".
DEFAULT_LEVEL = {"zlib": 6, "zstd": 3, "lz4": 0}


def codec_id(name):
    try:
        return CODEC_IDS[str(name)]
    except KeyError:
        raise fail(f"nfs: unknown codec {name!r}",
                   fix=f"use one of {sorted(CODEC_IDS)}") from None


def codec_name(cid):
    return CODEC_NAMES.get(int(cid), f"unknown-{int(cid)}")


def _zstd_module():
    try:
        import zstandard
        return ("zstandard", zstandard)
    except ImportError:
        pass
    try:
        import pyzstd
        return ("pyzstd", pyzstd)
    except ImportError:
        return (None, None)


def _lz4_module():
    try:
        import lz4.frame
        return ("lz4.frame", lz4.frame)
    except ImportError:
        return (None, None)


def available():
    """{codec name: bool} for this process (writer policy reads it)."""
    zstd_mod, _ = _zstd_module()
    lz4_mod, _ = _lz4_module()
    lz4_pa = False
    try:
        import pyarrow as pa
        pa.Codec("lz4")
        lz4_pa = True
    except Exception:
        pass
    return {"none": True, "zlib": True, "zstd": zstd_mod is not None,
            "lz4": lz4_mod is not None or lz4_pa}


def compress(name, data, level=None):
    """Compress bytes with a named codec (standard frame containers)."""
    data = bytes(data)
    if name == "none":
        return data
    if name == "zlib":
        return zlib.compress(data, DEFAULT_LEVEL["zlib"] if level is None
                             else int(level))
    if name == "zstd":
        kind, mod = _zstd_module()
        if kind is None:
            raise fail("nfs: Zstandard is not available to write",
                       fix="pip install zstandard (or pyzstd)")
        lvl = DEFAULT_LEVEL["zstd"] if level is None else int(level)
        if kind == "zstandard":
            return mod.ZstdCompressor(level=lvl).compress(data)
        return mod.compress(data, lvl)
    if name == "lz4":
        kind, mod = _lz4_module()
        if kind is not None:
            return mod.compress(data)
        try:
            import pyarrow as pa
            return pa.Codec("lz4").compress(data)
        except Exception:
            raise fail("nfs: LZ4 frame is not available to write",
                       fix="pip install lz4 (or pyarrow with lz4)") from None
    raise fail(f"nfs: unknown codec {name!r}")


def _zstd_decompress_zstandard(mod, data, raw_len):
    """One Zstandard frame, streamed: the output is capped at raw_len + 1.

    ``ZstdDecompressor.decompress(max_output_size=...)`` sizes its output
    from the frame header when the frame declares a content size, so a
    forged header could still ask for a huge buffer. A stream reader has no
    such allocation: it is pulled for at most raw_len + 1 bytes.
    """
    dctx = mod.ZstdDecompressor()
    # Pull in fixed-size pieces: ZstdDecompressionReader.read(n) allocates
    # its requested size up front, so asking for raw_len + 1 at once would
    # itself be the allocation this function exists to prevent.
    piece = 1 << 18
    with dctx.stream_reader(io.BytesIO(data)) as reader:
        chunks = []
        remaining = raw_len + 1
        while remaining > 0:
            chunk = reader.read(min(remaining, piece))
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
        out = b"".join(chunks)
        if len(out) > raw_len or reader.read(1):
            raise fail(f"nfs: Zstandard page expands beyond its declared "
                       f"{raw_len} bytes", fix="the page is corrupt")
    return out


def _zstd_decompress_pyzstd(mod, data, raw_len):
    """pyzstd with an explicit output cap, never an unbounded one-shot call."""
    dec_cls = getattr(mod, "ZstdDecompressor", None)
    if dec_cls is None:
        raise fail("nfs: this pyzstd build cannot bound page decompression",
                   fix="upgrade pyzstd or install zstandard")
    dec = dec_cls()
    try:
        out = dec.decompress(data, max_length=raw_len + 1)
    except TypeError:
        raise fail("nfs: this pyzstd build cannot bound page decompression",
                   fix="upgrade pyzstd or install zstandard") from None
    if len(out) > raw_len:
        raise fail(f"nfs: Zstandard page expands beyond its declared "
                   f"{raw_len} bytes", fix="the page is corrupt")
    if not dec.eof:
        raise fail(f"nfs: Zstandard page is truncated or larger than its "
                   f"declared {raw_len} bytes", fix="the page is corrupt")
    return out


def decompress(name, data, raw_len):
    """Decompress bytes; ``raw_len`` is a validated bound and a check."""
    data = bytes(data)
    raw_len = int(raw_len)
    if name == "none":
        if len(data) != raw_len:
            raise fail(f"nfs: raw page is {len(data)} bytes, metadata says "
                       f"{raw_len}")
        return data
    if name == "zlib":
        d = zlib.decompressobj()
        try:
            out = d.decompress(data, raw_len + 1)
            if len(out) > raw_len or d.unconsumed_tail:
                raise fail(f"nfs: zlib page expands beyond its declared "
                           f"{raw_len} bytes",
                           fix="the page is corrupt")
            out += d.flush()
        except zlib.error as e:
            raise fail(f"nfs: zlib page is invalid ({e})",
                       fix="the page is corrupt") from None
    elif name == "zstd":
        kind, mod = _zstd_module()
        if kind is None:
            raise fail("nfs: this file uses Zstandard pages but the codec "
                       "is not installed",
                       fix="pip install zstandard (or pyzstd)")
        try:
            if kind == "zstandard":
                out = _zstd_decompress_zstandard(mod, data, raw_len)
            else:
                out = _zstd_decompress_pyzstd(mod, data, raw_len)
        except (NfsFormatError, MemoryError):
            raise
        except Exception as e:
            raise fail(f"nfs: Zstandard page is invalid ({e})",
                       fix="the page is corrupt") from None
    elif name == "lz4":
        kind, mod = _lz4_module()
        try:
            if kind is not None:
                # lz4.frame.decompress() has no size limit; the incremental
                # decompressor does, so a page can never expand past its
                # declared raw length before the length is checked.
                dec_cls = getattr(mod, "LZ4FrameDecompressor", None)
                if dec_cls is None:
                    raise fail("nfs: this lz4.frame build cannot bound page "
                               "decompression",
                               fix="upgrade lz4 or install pyarrow with lz4")
                d = dec_cls()
                try:
                    out = d.decompress(data, max_length=raw_len + 1)
                except TypeError:
                    raise fail("nfs: this lz4.frame build cannot bound page "
                               "decompression",
                               fix="upgrade lz4 or install pyarrow with lz4") from None
                if len(out) > raw_len or not getattr(d, "eof", True):
                    raise fail(f"nfs: LZ4 page expands beyond its declared "
                               f"{raw_len} bytes", fix="the page is corrupt")
            else:
                try:
                    import pyarrow as pa
                except ImportError:
                    raise fail("nfs: this file uses LZ4 frame pages but the "
                               "codec is not installed",
                               fix="pip install lz4 (or pyarrow with lz4)") from None
                out = pa.Codec("lz4").decompress(
                    data, decompressed_size=max(1, raw_len))
        except (NfsFormatError, MemoryError):
            raise
        except Exception as e:
            raise fail(f"nfs: LZ4 page is invalid ({e})",
                       fix="the page is corrupt") from None
    else:
        raise fail(f"nfs: page uses unknown codec id {name!r}",
                   fix="upgrade numfast")
    if len(out) != raw_len:
        raise fail(f"nfs: page decompressed to {len(out)} bytes, metadata "
                   f"says {raw_len}",
                   fix="the page is corrupt")
    return out
