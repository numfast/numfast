# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""NFS v1 container primitives: magic, header, trailer, checksums, bounds.

The on-disk grammar is deliberately small and endian-explicit:

    [HEADER 64B][DATA PAGES ...][FOOTER stored bytes][TRAILER 32B]

Every integer is little-endian. A file is complete only when the trailer is
present and the footer CRC matches, so a writer that dies mid-way leaves a
file that the reader refuses instead of a half-valid snapshot. Nothing here
knows about columns or encodings; ``writer.py`` and ``reader.py`` do.
"""

import json
import struct
import zlib

MAGIC = b"NFS1\r\n\x1a\n"
TRAILER_MAGIC = b"NFS1END\n"
FORMAT_NAME = "nfs-v1"
MAJOR = 1
MINOR = 0
HEADER_LEN = 64
TRAILER_LEN = 32
PAGE_ALIGN = 64
#: A page is decoded into host memory whole; refuse absurd declarations
#: before allocating anything.
MAX_PAGE_RAW = 1 << 31
#: Metadata is JSON. It is small (KBs for a table, a few MB for a very long
#: stream), but a corrupt length must not become an allocation.
MAX_METADATA_RAW = 1 << 30
#: The footer is metadata, never data: both its stored (possibly compressed)
#: and its decompressed size are capped before a byte is read or inflated.
#: The raw cap is the documented footer limit; a compressed footer cannot be
#: meaningfully larger than what it decodes to, so the same cap bounds the
#: stored bytes as well.
MAX_FOOTER_RAW = MAX_METADATA_RAW
MAX_FOOTER_STORED = MAX_METADATA_RAW
MAX_BLOCKS = 1 << 24
MAX_PAGES = 1 << 26
MAX_COLUMNS = 1 << 20

# header: magic, major, minor, footer_codec, flags, metadata_version,
# reserved, footer_offset, footer_stored, footer_raw, footer_crc,
# file_id(12), header_crc
_HDR = struct.Struct("<8sHHBBHIQQQI12sI")
_TRL = struct.Struct("<8sQQII")
assert _HDR.size == HEADER_LEN, _HDR.size
assert _TRL.size == TRAILER_LEN, _TRL.size

FLAG_HAS_DICTIONARY = 1 << 0
FLAG_STREAM = 1 << 1
FLAG_TENSOR = 1 << 2
KNOWN_FLAGS = FLAG_HAS_DICTIONARY | FLAG_STREAM | FLAG_TENSOR

METADATA_VERSION = 1


class NfsFormatError(ValueError):
    """A malformed, truncated, unsupported or corrupt NFS v1 file."""


def fail(what, fix="", doc=""):
    """Contract-shaped error (what + how to fix + doc), as Core does."""
    msg = str(what)
    if fix:
        msg += f" Fix: {fix}."
    if doc:
        msg += f" See {doc}"
    return NfsFormatError(msg)


def crc32(data):
    """CRC-32 (IEEE, the zlib polynomial) of a bytes-like object."""
    return zlib.crc32(data) & 0xFFFFFFFF


def align_up(n, alignment=PAGE_ALIGN):
    n = int(n)
    a = int(alignment)
    if a <= 1:
        return n
    return ((n + a - 1) // a) * a


def checked_window(offset, length, limit, what, low=0):
    """Validate [offset, offset+length) inside [low, limit); return ints.

    Python ints cannot overflow, but metadata is untrusted input: a negative
    or out-of-file window must be refused before it reaches mmap or read().
    ``low`` is the first byte a window may use -- pages live after the header,
    so a page window starting inside it is corrupt even if it fits the file.
    A bool is an int subclass and is refused too.
    """
    if isinstance(offset, bool) or isinstance(length, bool):
        raise fail(f"nfs: {what}: offset/length must be integers, got "
                   f"booleans")
    try:
        off, ln = int(offset), int(length)
    except (TypeError, ValueError):
        raise fail(f"nfs: {what}: offset/length must be integers") from None
    if off < 0 or ln < 0:
        raise fail(f"nfs: {what}: negative window offset={off} length={ln}")
    low = int(low)
    if off < low:
        raise fail(f"nfs: {what}: window starts at {off}, before the "
                   f"{low}-byte header", fix="the metadata is corrupt")
    if off > limit or ln > limit - off:
        raise fail(f"nfs: {what}: window {off}+{ln} exceeds limit {limit}",
                   fix="the file is truncated or its metadata is corrupt")
    return off, ln


def check_footer_limits(stored, raw):
    """Validate the declared footer sizes against the caps; return ints.

    Called before the stored footer is read into memory and before any
    decompression, so a corrupt 8-byte header field can never become an
    allocation. Python integers are exact here (no 32/64-bit wrap), and each
    bound is checked and named separately.
    """
    out = []
    for name, value, limit in (("stored", stored, MAX_FOOTER_STORED),
                               ("raw", raw, MAX_FOOTER_RAW)):
        if isinstance(value, bool) or not isinstance(value, int):
            raise fail(f"nfs: footer {name} size {value!r} is not an integer",
                       fix="the metadata is corrupt")
        if value < 0:
            raise fail(f"nfs: footer {name} size {value} is negative",
                       fix="the metadata is corrupt")
        if value > limit:
            raise fail(f"nfs: footer {name} size {value} exceeds the "
                       f"{limit}-byte limit",
                       fix="the metadata is corrupt or this is not an NFS v1 "
                           "snapshot")
        out.append(int(value))
    return out[0], out[1]


def pack_header(footer_offset, footer_stored, footer_raw, footer_crc,
                footer_codec=0, flags=0, file_id=b"\x00" * 12):
    """Header bytes with the final footer location (written last)."""
    if len(file_id) != 12:
        raise ValueError("file_id must be 12 bytes")
    body = _HDR.pack(MAGIC, MAJOR, MINOR, int(footer_codec) & 0xFF,
                     int(flags) & 0xFFFF, METADATA_VERSION, 0,
                     int(footer_offset), int(footer_stored),
                     int(footer_raw), int(footer_crc) & 0xFFFFFFFF,
                     bytes(file_id), 0)
    crc = crc32(body[:HEADER_LEN - 4])
    return body[:HEADER_LEN - 4] + struct.pack("<I", crc)


def read_header(raw):
    """Parse and validate the 64-byte header; returns a dict."""
    if len(raw) < HEADER_LEN:
        raise fail(f"nfs: truncated header ({len(raw)} of {HEADER_LEN} bytes)",
                   fix="the file is incomplete; regenerate it")
    (magic, major, minor, fcodec, flags, mver, _res, foff, fstored, fraw,
     fcrc, file_id, hcrc) = _HDR.unpack(raw[:HEADER_LEN])
    if magic != MAGIC:
        raise fail(f"nfs: bad magic {magic!r}",
                   fix="pass an NFS v1 file (magic is b'NFS1\\r\\n\\x1a\\n')")
    if crc32(raw[:HEADER_LEN - 4]) != hcrc:
        raise fail("nfs: header checksum mismatch",
                   fix="the header is corrupt; regenerate the file")
    if major != MAJOR:
        raise fail(f"nfs: format major {major} is not supported by this "
                   f"reader (supports {MAJOR})",
                   fix="upgrade numfast or read the file with a matching "
                       "writer version")
    if flags & ~KNOWN_FLAGS:
        raise fail(f"nfs: header flags 0x{flags:x} carry unknown bits",
                   fix="this reader does not understand the file's features")
    if mver != METADATA_VERSION:
        raise fail(f"nfs: header metadata_version {mver} is not supported by "
                   f"this reader (supports {METADATA_VERSION})",
                   fix="upgrade numfast")
    return {"major": major, "minor": minor, "footer_codec": fcodec,
            "flags": flags, "metadata_version": mver,
            "footer_offset": foff, "footer_stored": fstored,
            "footer_raw": fraw, "footer_crc": fcrc,
            "file_id": bytes(file_id), "header_crc": hcrc}


def pack_trailer(footer_offset, footer_stored, footer_crc):
    body = _TRL.pack(TRAILER_MAGIC, int(footer_offset), int(footer_stored),
                    int(footer_crc) & 0xFFFFFFFF, 0)
    crc = crc32(body[:TRAILER_LEN - 4])
    return body[:TRAILER_LEN - 4] + struct.pack("<I", crc)


def read_trailer(raw):
    """Parse and validate the 32-byte trailer; returns a dict."""
    if len(raw) < TRAILER_LEN:
        raise fail("nfs: file ends before the trailer: incomplete file",
                   fix="the writer did not finish; regenerate the file")
    magic, foff, fstored, fcrc, tcrc = _TRL.unpack(raw[:TRAILER_LEN])
    if magic != TRAILER_MAGIC:
        raise fail("nfs: trailer magic missing: incomplete or truncated file",
                   fix="the writer did not finish; regenerate the file")
    if crc32(raw[:TRAILER_LEN - 4]) != tcrc:
        raise fail("nfs: trailer checksum mismatch",
                   fix="the file is corrupt; regenerate it")
    return {"footer_offset": foff, "footer_stored": fstored,
            "footer_crc": fcrc}


def dumps_metadata(meta):
    """Deterministic compact JSON (sorted keys, no NaN/Infinity)."""
    return json.dumps(meta, sort_keys=True, separators=(",", ":"),
                      allow_nan=False, ensure_ascii=False).encode("utf-8")


def loads_metadata(raw, what="footer"):
    """UTF-8 JSON -> object, with controlled failures (never a raw traceback)."""
    if len(raw) > MAX_METADATA_RAW:
        raise fail(f"nfs: {what} is {len(raw)} bytes > {MAX_METADATA_RAW}",
                   fix="the file is corrupt")
    try:
        text = bytes(raw).decode("utf-8")
    except UnicodeDecodeError as e:
        raise fail(f"nfs: {what} is not UTF-8 ({e})",
                   fix="the file is corrupt") from None
    try:
        return json.loads(text)
    except json.JSONDecodeError as e:
        raise fail(f"nfs: {what} JSON is invalid ({e})",
                   fix="the file is corrupt") from None


def version_tuple(major, minor):
    return (int(major), int(minor))


def _version_pair(value, what):
    """[major, minor] as two non-negative ints; anything else is named.

    JSON is untyped from the reader's point of view: a bool, a float or a
    numeric string must not be silently coerced into a version.
    """
    if (not isinstance(value, (list, tuple)) or len(value) != 2
            or any(isinstance(v, bool) or not isinstance(v, int) for v in value)
            or value[0] < 0 or value[1] < 0):
        raise fail(f"nfs: {what} {value!r} is not [major, minor]",
                   fix="the metadata is corrupt")
    return int(value[0]), int(value[1])


def check_reader_version(header, meta):
    """Forward/backward compatibility policy for a 1.x file.

    Readers accept every file of the same major whose ``min_reader`` is at
    most this reader's version. A newer minor with an older minimum is
    readable; unknown optional keys are ignored. A newer minimum is refused
    with the feature list, never half-parsed.

    The footer's ``format_version`` is redundant with the header on purpose,
    so it is validated rather than trusted: it must name the header's major,
    and ``min_reader`` must not be newer than it. A footer rewritten to
    contradict either is refused by name even when every CRC was recomputed.
    """
    reader = version_tuple(MAJOR, MINOR)
    file_v = version_tuple(header["major"], header["minor"])
    fmt_t = _version_pair(meta.get("format_version", list(file_v)),
                          "format_version")
    if fmt_t[0] != file_v[0]:
        raise fail(f"nfs: footer format_version {fmt_t[0]}.{fmt_t[1]} "
                   f"contradicts the header version {file_v[0]}.{file_v[1]}",
                   fix="the metadata is corrupt")
    min_t = _version_pair(meta.get("min_reader", list(file_v)), "min_reader")
    if min_t[0] != MAJOR:
        raise fail(f"nfs: file requires format {min_t[0]}.{min_t[1]}, this "
                   f"reader implements {MAJOR}.{MINOR}",
                   fix="upgrade numfast")
    if min_t > reader:
        req = meta.get("required_features") or []
        raise fail(f"nfs: file requires reader {min_t[0]}.{min_t[1]}, this "
                   f"reader is {MAJOR}.{MINOR} (required features: {req})",
                   fix="upgrade numfast")
    if min_t[0] != fmt_t[0] or min_t > fmt_t:
        raise fail(f"nfs: min_reader {min_t[0]}.{min_t[1]} contradicts "
                   f"format_version {fmt_t[0]}.{fmt_t[1]}",
                   fix="the metadata is corrupt")
    return file_v, min_t
