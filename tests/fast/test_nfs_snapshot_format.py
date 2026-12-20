# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""NFS v1 format-level tests: integrity, mutation, compatibility, laziness.

These tests do not only use the happy path: they truncate files, flip bytes,
rewrite the footer with wrong offsets/counts/references, inject future
encodings and features, and check that every failure is a controlled
ValueError -- never a crash, a hang or a plausible wrong array. The
independent oracle is the original buffer (and Parquet/Arrow where a lane
overlaps).
"""

import importlib
import importlib.util as ilu
import json
import struct
import sys
import threading
from pathlib import Path

import numpy as np
import pytest

import numfast as nf

_HERE = Path(__file__).resolve().parents[2]
_SNAP = _HERE / "src" / "Storage" / "NfsSnapshot"
_spec = ilu.spec_from_file_location(
    "nfs_snapshot_lib", _SNAP / "_lib" / "__init__.py",
    submodule_search_locations=[str(_SNAP / "_lib")])
_pkg = ilu.module_from_spec(_spec)
sys.modules["nfs_snapshot_lib"] = _pkg
_spec.loader.exec_module(_pkg)
fmt = importlib.import_module("nfs_snapshot_lib.format")
codec = importlib.import_module("nfs_snapshot_lib.codec")


def alias():
    return nf.get_kernel().alias


def make_file(tmp_path, name="f.nfs", profile="fast", **kw):
    t = nf.from_pandas(__import__("pandas").DataFrame({
        "a": np.arange(100, dtype=np.int32),
        "b": np.linspace(0, 1, 100),
        "c": [f"k{i % 7}" for i in range(100)],
    }))
    p = str(tmp_path / name)
    nf.save(t, p, profile=profile, **kw)
    return p, t


# -- byte surgery ----------------------------------------------------------

def read_parts(path):
    data = Path(path).read_bytes()
    h = fmt.read_header(data[:fmt.HEADER_LEN])
    fmt.read_trailer(data[-fmt.TRAILER_LEN:])
    stored = data[h["footer_offset"]:h["footer_offset"] + h["footer_stored"]]
    raw = codec.decompress(codec.codec_name(h["footer_codec"]), stored,
                           h["footer_raw"])
    meta = json.loads(raw.decode("utf-8"))
    return data, h, meta


def rewrite(path, mutate_meta=None, mutate_header=None):
    """Rewrite footer uncompressed with a mutation, fixing every CRC.

    The header/trailer checksums are recomputed, so the mutated file is
    structurally valid: a reader must reject it on SEMANTICS, which is what
    the mutation tests pin.
    """
    data, h, meta = read_parts(path)
    if mutate_meta is not None:
        mutate_meta(meta)
    raw = json.dumps(meta, sort_keys=True, separators=(",", ":")).encode()
    foff = h["footer_offset"]
    out = bytearray(data[:foff])
    out += raw
    crc = fmt.crc32(raw)
    out += fmt.pack_trailer(foff, len(raw), crc)
    out[:fmt.HEADER_LEN] = fmt.pack_header(foff, len(raw), len(raw), crc, 0,
                                          h["flags"], h["file_id"])
    if mutate_header is not None:
        mutate_header(out)
        struct.pack_into("<I", out, 60, fmt.crc32(out[:60]))
    Path(path).write_bytes(bytes(out))


def truncate(path, length):
    data = Path(path).read_bytes()
    Path(path).write_bytes(data[:length])


# -- header / footer / page integrity --------------------------------------

def test_header_trailer_and_layout(tmp_path):
    p, _ = make_file(tmp_path)
    data = Path(p).read_bytes()
    h = fmt.read_header(data[:fmt.HEADER_LEN])
    assert data[:8] == fmt.MAGIC
    assert h["major"] == 1 and h["minor"] == 0
    tr = fmt.read_trailer(data[-fmt.TRAILER_LEN:])
    assert tr["footer_offset"] == h["footer_offset"]
    assert tr["footer_stored"] == h["footer_stored"]
    _, _, meta = read_parts(p)
    assert meta["format"] == fmt.FORMAT_NAME
    assert meta["endianness"] == "little"
    assert meta["min_reader"] == [1, 0]
    offs = []
    for page in meta["pages"]:
        assert page["offset"] % fmt.PAGE_ALIGN == 0
        assert page["offset"] >= fmt.HEADER_LEN
        assert page["offset"] + page["stored_bytes"] <= h["footer_offset"]
        offs.append(page["offset"])
    assert offs == sorted(offs)


def test_format_identity_is_nfs_v1():
    """One name, one version: NFS (NumFast Storage) v1."""
    assert fmt.FORMAT_NAME == "nfs-v1"
    assert fmt.MAGIC == b"NFS1\r\n\x1a\n"
    assert fmt.TRAILER_MAGIC == b"NFS1END\n"
    assert (fmt.MAJOR, fmt.MINOR) == (1, 0)


def test_bad_magic_is_refused(tmp_path):
    p, _ = make_file(tmp_path)
    data = bytearray(Path(p).read_bytes())
    data[0] ^= 0xFF
    Path(p).write_bytes(bytes(data))
    with pytest.raises(ValueError, match="bad magic"):
        nf.open(p)


def test_unsupported_major_is_refused(tmp_path):
    p, _ = make_file(tmp_path)
    data = bytearray(Path(p).read_bytes())
    struct.pack_into("<H", data, 8, 2)
    struct.pack_into("<I", data, 60, fmt.crc32(bytes(data[:60])))
    Path(p).write_bytes(bytes(data))
    with pytest.raises(ValueError, match="format major 2"):
        nf.open(p)


def test_removed_legacy_stream_is_not_accepted(tmp_path):
    """The unpublished 8-column stream (removed) is not an NFS v1 file."""
    p = str(tmp_path / "legacy.nfs")
    with open(p, "wb") as fh:
        fh.write(b"NFS1" + struct.pack("<I", 1) + b"\x00" * 120)
        fh.write(struct.pack("<I", 4) + b"data")
        fh.write(b"NFS1")
    with pytest.raises(ValueError, match="bad magic"):
        nf.open(p)


def test_deterministic_bytes(tmp_path):
    """Same logical data + writer version -> byte-identical file (cacheable)."""
    t = nf.from_pandas(__import__("pandas").DataFrame({
        "a": np.arange(100, dtype=np.int32),
        "c": [f"k{i % 7}" for i in range(100)],
    }))
    p1, p2 = str(tmp_path / "a.nfs"), str(tmp_path / "b.nfs")
    nf.save(t, p1, profile="compact")
    nf.save(t, p2, profile="compact")
    assert Path(p1).read_bytes() == Path(p2).read_bytes()


@pytest.mark.parametrize("cut", [1, 7, 8, 63, 64, 65, 100])
def test_truncated_files_are_refused(tmp_path, cut):
    p, _ = make_file(tmp_path)
    size = Path(p).stat().st_size
    truncate(p, max(0, size - cut))
    with pytest.raises(ValueError):
        nf.open(p)


def test_truncated_at_every_footer_page_boundary(tmp_path):
    p, _ = make_file(tmp_path, page_bytes=256)
    data, h, meta = read_parts(p)
    size = len(data)
    points = {h["footer_offset"], size - fmt.TRAILER_LEN, size - 1}
    for page in meta["pages"][:5]:
        points.add(page["offset"])
        points.add(page["offset"] + page["stored_bytes"] // 2)
    for cut in sorted(points):
        q = str(tmp_path / f"cut_{cut}.nfs")
        Path(q).write_bytes(data[:cut])
        with pytest.raises(ValueError):
            nf.open(q)


def test_lz4_frame_decompression_is_bounded(monkeypatch):
    """The lz4.frame lane passes max_length instead of decompressing raw."""
    seen = {}

    class FakeDecomp:
        eof = True

        def decompress(self, data, max_length=-1):
            seen["max_length"] = max_length
            return b"\x00" * max_length

    class FakeFrame:
        LZ4FrameDecompressor = FakeDecomp

    monkeypatch.setattr(codec, "_lz4_module",
                        lambda: ("lz4.frame", FakeFrame))
    with pytest.raises(ValueError, match="expands beyond"):
        codec.decompress("lz4", b"x", 16)
    assert seen["max_length"] == 17

    class OldDecomp:
        def decompress(self, data):
            return b""

    class OldFrame:
        LZ4FrameDecompressor = OldDecomp

    monkeypatch.setattr(codec, "_lz4_module",
                        lambda: ("lz4.frame", OldFrame))
    with pytest.raises(ValueError, match="cannot bound"):
        codec.decompress("lz4", b"x", 16)


def test_corrupt_page_checksum(tmp_path):
    p, _ = make_file(tmp_path)
    data, h, meta = read_parts(p)
    page = meta["pages"][0]
    buf = bytearray(data)
    buf[page["offset"] + 1] ^= 0xFF
    Path(p).write_bytes(bytes(buf))
    with pytest.raises(ValueError, match="checksum mismatch"):
        nf.open(p)


def test_corrupt_footer_checksum(tmp_path):
    p, _ = make_file(tmp_path)
    data, h, _ = read_parts(p)
    buf = bytearray(data)
    buf[h["footer_offset"] + 2] ^= 0xFF
    Path(p).write_bytes(bytes(buf))
    with pytest.raises(ValueError, match="footer checksum"):
        nf.open(p)


def test_corrupt_header_checksum(tmp_path):
    p, _ = make_file(tmp_path)
    buf = bytearray(Path(p).read_bytes())
    buf[20] ^= 0xFF
    Path(p).write_bytes(bytes(buf))
    with pytest.raises(ValueError, match="header checksum"):
        nf.open(p)


def test_verify_false_skips_page_crc(tmp_path):
    p, t = make_file(tmp_path)
    data, h, meta = read_parts(p)
    buf = bytearray(data)
    buf[meta["pages"][0]["offset"] + 1] ^= 0xFF
    Path(p).write_bytes(bytes(buf))
    with pytest.raises(ValueError):
        nf.open(p)
    # verify=False reads the page; the value may be wrong, but no crash.
    got = nf.open(p, verify=False)
    assert len(got) == 100


# -- metadata mutation -----------------------------------------------------

_MUTATIONS = {
    "page_offset_beyond_footer": lambda m: m["pages"][0].update(
        offset=m["pages"][0]["offset"] + 10 ** 9),
    "page_offset_inside_header": lambda m: m["pages"][0].update(offset=8),
    "page_length_huge": lambda m: m["pages"][0].update(stored_bytes=10 ** 12),
    "page_raw_huge": lambda m: m["pages"][0].update(raw_bytes=2 ** 31),
    "page_count_negative": lambda m: m["pages"][0].update(count=-1),
    "page_count_huge": lambda m: m["pages"][0].update(count=2 ** 40),
    "page_count_over_block_rows": lambda m: m["pages"][0].update(count=10 ** 6),
    "page_crc_not_int": lambda m: m["pages"][0].update(crc32="not-a-crc"),
    "page_encoding_not_string": lambda m: m["pages"][0].update(encoding=[1]),
    "page_physical_not_string": lambda m: m["pages"][0].update(physical=[1]),
    "page_null_count_over": lambda m: m["pages"][0].update(null_count=10 ** 9),
    "block_rows_changed": lambda m: m["blocks"][0].update(rows=m["blocks"][0]["rows"] + 1),
    "block_page_ref": lambda m: m["blocks"][0]["columns"][0].update(data=[999999]),
    "block_data_not_list": lambda m: m["blocks"][0]["columns"][0].update(data=5),
    "block_data_item_type": lambda m: m["blocks"][0]["columns"][0].update(data=["x"]),
    "block_validity_ref": lambda m: m["blocks"][0]["columns"][0].update(validity=999999),
    "block_validity_not_page": lambda m: m["blocks"][0]["columns"][0].update(validity=[0]),
    "block_column_not_object": lambda m: m["blocks"][0]["columns"].__setitem__(0, 5),
    "block_dictionary_ref": lambda m: m["blocks"][0]["columns"][2].update(dictionary=999999),
    "row_count_negative": lambda m: m.update(row_count=-1),
    "column_count_wrong": lambda m: m.update(column_count=99),
    "metadata_version_wrong": lambda m: m.update(metadata_version=2),
    "format_wrong": lambda m: m.update(format="nfs-other"),
    "format_version_major": lambda m: m.update(format_version=[2, 0]),
    "format_version_not_pair": lambda m: m.update(format_version=[1]),
    "format_version_not_numeric": lambda m: m.update(
        format_version=["1", 0]),
    "endianness_big": lambda m: m.update(endianness="big"),
    "min_reader_future": lambda m: m.update(min_reader=[3, 0]),
    "required_feature_unknown": lambda m: m.update(
        required_features=["a-feature-from-2030"]),
    "required_feature_not_string": lambda m: m.update(
        required_features=[{}]),
    "schema_not_list": lambda m: m["schema"].update(columns="nope"),
    "duplicate_column": lambda m: m["schema"]["columns"].append(
        dict(m["schema"]["columns"][0])),
    "block_columns_short": lambda m: m["blocks"][0]["columns"].pop(),
    "dictionary_size_negative": lambda m: m["dictionaries"][0].update(d=-1),
    "pages_not_list": lambda m: m.update(pages={}),
}


@pytest.mark.parametrize("name", sorted(_MUTATIONS))
def test_mutated_metadata_is_refused(tmp_path, name):
    p, _ = make_file(tmp_path,
                     **({"page_bytes": 256} if name == "block_rows_changed"
                        else {}))
    rewrite(p, mutate_meta=_MUTATIONS[name])
    # nf.open reads every column of a Table, so both open-time validation
    # and page-decode-time checks are covered; either way it must be a
    # controlled ValueError.
    with pytest.raises(ValueError):
        nf.open(p)


def test_constant_page_count_bomb_is_refused_by_name(tmp_path):
    """A CRC-valid footer cannot make constant_decode repeat 2^40 times."""
    t = nf.from_numpy(np.zeros(1000, dtype=np.int32), name="z")
    p = str(tmp_path / "bomb.nfs")
    nf.save(t, p, profile="compact", page_rows=100)
    _, _, meta = read_parts(p)
    idx = next(i for i, pg in enumerate(meta["pages"])
               if pg.get("role") == "data" and pg.get("encoding") == "constant")
    rewrite(p, mutate_meta=lambda m: m["pages"][idx].update(count=2 ** 40))
    with pytest.raises(ValueError, match="count"):
        nf.open(p)


def test_header_metadata_version_is_refused(tmp_path):
    p, _ = make_file(tmp_path)

    def hdr(out):
        struct.pack_into("<H", out, 14, 2)  # header metadata_version

    rewrite(p, mutate_header=hdr)
    with pytest.raises(ValueError, match="metadata_version"):
        nf.open(p)


def test_block_rows_bomb_is_refused(tmp_path):
    """A block cannot declare more rows than one page-scale cap."""
    p, _ = make_file(tmp_path)

    def mut(m):
        m["blocks"][0]["rows"] = 2 ** 40
        m["row_count"] = 2 ** 40

    rewrite(p, mutate_meta=mut)
    with pytest.raises(ValueError, match="block 0 rows"):
        nf.open(p)


def test_empty_and_end_row_ranges(tmp_path):
    """A row range at EOF or on a blockless file is empty, not IndexError."""
    a = alias()
    empty = nf.from_numpy(np.array([], dtype=np.float64), name="e")
    p = str(tmp_path / "empty.nfs")
    empty.save(p)
    got = nf.open(p, rows=(0, 0))
    assert len(got) == 0
    s = nf.from_numpy(np.arange(10, dtype=np.int32), name="x")
    q = str(tmp_path / "ten.nfs")
    s.save(q)
    tail = nf.open(q, rows=(10, 10))
    assert len(tail) == 0
    # A writer with no block at all: the footer has an empty block list.
    w = a["nfs_snapshot_writer_open"](str(tmp_path / "zero.nfs"), "table",
                                     [{"name": "x", "logical": "int32"}])
    a["nfs_snapshot_writer_close"](w)
    h = a["nfs_snapshot_open"](str(tmp_path / "zero.nfs"))
    out = a["nfs_snapshot_read"](h, None, 0, 0)
    a["nfs_snapshot_close"](h)
    assert out["row_count"] == 0


def test_unknown_optional_metadata_is_ignored(tmp_path):
    p, t = make_file(tmp_path)

    def mut(m):
        m["future_key"] = {"anything": [1, 2, 3]}
        m["pages"][0]["future_page_key"] = "ignored"
        m["schema"]["columns"][0]["future_column_key"] = True
    rewrite(p, mutate_meta=mut)
    got = nf.open(p)
    assert got.column("a").to_numpy().tolist() == list(range(100))


def test_unknown_encoding_is_lazy(tmp_path):
    """A future page encoding must not block reading OTHER columns."""
    p, t = make_file(tmp_path)
    data, h, meta = read_parts(p)
    # page 0 belongs to column 'a'; set a future encoding on it.
    assert meta["pages"][0]["column"] == 0
    rewrite(p, mutate_meta=lambda m: m["pages"][0].update(
        encoding="future-encoding", encoding_version=99))
    got = nf.open(p, columns=["b"])
    assert np.allclose(got.column("b").to_numpy(), np.linspace(0, 1, 100))
    with pytest.raises(ValueError, match="unknown encoding"):
        nf.open(p, columns=["a"])


def test_forward_compatible_newer_minor(tmp_path):
    p, _ = make_file(tmp_path)

    def hdr(out):
        struct.pack_into("<H", out, 10, 7)  # minor = 7
    rewrite(p, mutate_header=hdr,
            mutate_meta=lambda m: (m.update(min_reader=[1, 0]),
                                   m.update(format_version=[1, 7])))
    got = nf.open(p)
    assert len(got) == 100


def test_newer_min_reader_is_refused(tmp_path):
    p, _ = make_file(tmp_path)
    rewrite(p, mutate_meta=lambda m: m.update(min_reader=[1, 9]))
    with pytest.raises(ValueError, match="requires reader"):
        nf.open(p)


def test_format_version_contradicting_the_header_is_named(tmp_path):
    """A CRC-valid footer rewritten to [2, 0] is refused by name.

    The header and min_reader stay at 1.0, so only the redundant
    format_version field contradicts them; the reader must catch it rather
    than reporting the file as NFS v1.
    """
    p, _ = make_file(tmp_path)
    rewrite(p, mutate_meta=lambda m: m.update(format_version=[2, 0]))
    with pytest.raises(ValueError,
                       match=r"format_version 2\.0 contradicts the header"):
        nf.open(p)


def test_format_version_older_than_min_reader_is_named(monkeypatch):
    """min_reader cannot require a version newer than the format itself.

    Exercised on the policy function with a future reader minor: under the
    current 1.0 reader any min_reader above [1, 0] is already refused as
    "requires reader" first, so the contradiction branch needs a reader that
    could satisfy it.
    """
    monkeypatch.setattr(fmt, "MINOR", 5)
    with pytest.raises(ValueError,
                       match=r"min_reader 1\.4 contradicts format_version 1\.3"):
        fmt.check_reader_version({"major": 1, "minor": 5},
                                 {"format_version": [1, 3],
                                  "min_reader": [1, 4]})


def test_future_major_is_refused(tmp_path):
    p, _ = make_file(tmp_path)
    rewrite(p, mutate_meta=lambda m: m.update(min_reader=[2, 0]))
    with pytest.raises(ValueError, match="requires format"):
        nf.open(p)


# -- laziness, cache, mmap, concurrency ------------------------------------

def test_lazy_reads_only_selected_column(tmp_path):
    p, _ = make_file(tmp_path, page_bytes=1024)
    a = alias()
    h = a["nfs_snapshot_open"](p, columns=["c"])
    a["nfs_snapshot_read"](h)
    stats = a["nfs_snapshot_info"](h)["stats"]
    _, _, meta = read_parts(p)
    col_c_pages = [pg for pg in meta["pages"] if pg.get("column") == 2]
    assert stats["page_reads"] == len(col_c_pages)
    a["nfs_snapshot_close"](h)


def test_mmap_and_pread_agree(tmp_path):
    p, _ = make_file(tmp_path, profile="compact")
    a = nf.open(p, mmap=True)
    b = nf.open(p, mmap=False)
    for name in ("a", "b", "c"):
        assert np.array_equal(np.asarray(a.column(name)._values),
                              np.asarray(b.column(name)._values))
    assert a.column("c").to_numpy().tolist() == b.column("c").to_numpy().tolist()


def test_cache_is_bounded(tmp_path):
    p, _ = make_file(tmp_path, profile="compact")
    a = alias()
    h = a["nfs_snapshot_open"](p, cache_bytes=512)
    for _ in range(5):
        a["nfs_snapshot_read"](h)
    info = a["nfs_snapshot_info"](h)
    assert info["stats"]["cache_used"] <= 512
    assert info["stats"]["cache_entries"] >= 0
    a["nfs_snapshot_close"](h)


def test_concurrent_readers(tmp_path):
    p, t = make_file(tmp_path, profile="compact")
    errors = []

    def work(_):
        try:
            got = nf.open(p)
            assert got.column("a").to_numpy().tolist() == list(range(100))
            assert got.column("c").to_numpy().tolist() == [f"k{i % 7}" for i in range(100)]
        except Exception as e:  # pragma: no cover - failure transported
            errors.append(e)

    threads = [threading.Thread(target=work, args=(i,)) for i in range(8)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    assert not errors, errors


# -- low-level type matrix -------------------------------------------------

def _type_columns():
    return [
        {"name": "i8", "logical": "int8", "values": np.array([-128, 0, 127], np.int8)},
        {"name": "i16", "logical": "int16", "values": np.array([-32768, 0, 32767], np.int16)},
        {"name": "i32", "logical": "int32", "values": np.array([-2**31, 0, 2**31 - 1], np.int32)},
        {"name": "i64", "logical": "int64", "values": np.array([-2**63, 0, 2**63 - 1], np.int64)},
        {"name": "u8", "logical": "uint8", "values": np.array([0, 255], np.uint8)},
        {"name": "u16", "logical": "uint16", "values": np.array([0, 65535], np.uint16)},
        {"name": "u32", "logical": "uint32", "values": np.array([0, 2**32 - 1], np.uint32)},
        {"name": "u64", "logical": "uint64", "values": np.array([0, 2**64 - 1], np.uint64)},
        {"name": "f16", "logical": "float16", "values": np.array([1.5, -2.0], np.float16)},
        {"name": "f32", "logical": "float32", "values": np.array([np.inf, -np.inf, np.nan, 1.5], np.float32)},
        {"name": "f64", "logical": "float64", "values": np.array([np.inf, -np.inf, np.nan, 1.5])},
        {"name": "bool", "logical": "bool", "values": np.array([True, False, True])},
        {"name": "txt", "logical": "text", "physical": "utf8",
         "values": ["a", "", "üñï", "four"]},
        {"name": "bin", "logical": "binary",
         "values": [b"\x00\x01", b"", b"\xff\xfe", b"12345"]},
        {"name": "nul", "logical": "null", "values": np.zeros(3, np.int32)},
        {"name": "ts", "logical": "timestamp",
         "values": np.array([1, 2, 3], np.int64), "unit": "ms",
         "timezone": "UTC"},
        {"name": "tensor", "logical": "tensor", "physical": "float32",
         "values": np.arange(12, dtype=np.float32).reshape(3, 4),
         "shape": [3, 4]},
        {"name": "dict64", "logical": "text", "value_type": "int64",
         "code_type": "int32", "values": np.array([0, 1, 0], np.int32),
         "dictionary": {"values": np.array([10, 20], np.int64)}},
    ]


def _check_type_record(c, got):
    logical = c["logical"]
    if logical in ("text", "binary"):
        if c.get("value_type") == "int64":
            assert np.array_equal(got["dictionary"]["values"],
                                  c["dictionary"]["values"])
        else:
            assert list(got["values"]) == list(c["values"])
    elif logical == "timestamp":
        assert np.array_equal(got["values"], c["values"])
        assert got["unit"] == "ms" and got["timezone"] == "UTC"
    elif logical == "tensor":
        assert np.array_equal(got["values"], c["values"])
        assert got["values"].shape == (3, 4)
    elif logical == "null":
        assert got["values"] is None
        assert not got["validity"].any()
    elif c["values"].dtype.kind == "f":
        assert np.array_equal(np.asarray(got["values"]), c["values"],
                              equal_nan=True)
    else:
        assert np.array_equal(np.asarray(got["values"]),
                              np.asarray(c["values"]))


def test_type_matrix(tmp_path):
    a = alias()
    p = str(tmp_path / "types.nfs")
    cols = _type_columns()
    for profile in ("fast", "compact"):
        for c in cols:
            kind = "array" if c["logical"] == "tensor" else "series"
            p = str(tmp_path / f"{profile}_{c['name']}.nfs")
            a["nfs_snapshot_write"](p, kind, [c], profile=profile)
            h = a["nfs_snapshot_open"](p)
            out = a["nfs_snapshot_read"](h)["columns"][c["name"]]
            a["nfs_snapshot_close"](h)
            _check_type_record(c, out)
    # A multi-column table with equal lengths and mixed lanes.
    table = [
        {"name": "x", "logical": "int32",
         "values": np.array([1, 2, 3], np.int32)},
        {"name": "y", "logical": "float64",
         "values": np.array([1.5, np.nan, -2.0])},
        {"name": "z", "logical": "text", "physical": "dictionary",
         "values": np.array([0, 1, 0], np.int32),
         "dictionary": {"values": ["a", "b"]}},
        {"name": "w", "logical": "bool",
         "values": np.array([True, False, True])},
        {"name": "v", "logical": "timestamp",
         "values": np.array([1, 2, 3], np.int64), "unit": "us"},
    ]
    a["nfs_snapshot_write"](str(tmp_path / "matrix.nfs"), "table", table,
                            profile="compact", page_bytes=64)
    h = a["nfs_snapshot_open"](str(tmp_path / "matrix.nfs"))
    out = a["nfs_snapshot_read"](h)["columns"]
    assert list(out) == ["x", "y", "z", "w", "v"]
    assert np.array_equal(out["x"]["values"], table[0]["values"])
    assert np.array_equal(out["y"]["values"], table[1]["values"], equal_nan=True)
    assert list(out["z"]["values"]) == [0, 1, 0]
    assert np.array_equal(out["w"]["values"], table[3]["values"])
    a["nfs_snapshot_close"](h)


# -- writer lifecycle ------------------------------------------------------

def test_interrupted_writer_leaves_no_target(tmp_path):
    a = alias()
    p = str(tmp_path / "never.nfs")
    w = a["nfs_snapshot_writer_open"](p, "table",
                                     [{"name": "x", "logical": "int32"}])
    a["nfs_snapshot_writer_block"](w, [
        {"name": "x", "logical": "int32",
         "values": np.arange(10, dtype=np.int32)}])
    a["nfs_snapshot_writer_abort"](w)
    assert not Path(p).exists()
    assert not list(tmp_path.glob("*.tmp-*"))


def test_atomic_write_keeps_previous_snapshot(tmp_path):
    a = alias()
    p = str(tmp_path / "keep.nfs")
    t = nf.from_numpy(np.arange(5, dtype=np.int32), name="x")
    nf.save(t, p)
    before = Path(p).read_bytes()
    w = a["nfs_snapshot_writer_open"](p, "table",
                                     [{"name": "x", "logical": "int32"}])
    a["nfs_snapshot_writer_block"](w, [
        {"name": "x", "logical": "int32",
         "values": np.arange(3, dtype=np.int32)}])
    a["nfs_snapshot_writer_abort"](w)
    assert Path(p).read_bytes() == before


def test_non_atomic_interrupted_file_is_refused(tmp_path):
    a = alias()
    p = str(tmp_path / "partial.nfs")
    w = a["nfs_snapshot_writer_open"](p, "table",
                                     [{"name": "x", "logical": "int32"}],
                                     atomic=False)
    a["nfs_snapshot_writer_block"](w, [
        {"name": "x", "logical": "int32",
         "values": np.arange(10, dtype=np.int32)}])
    # Do not close: simulate a crash by dropping the handle's file.
    w._fh.flush()
    w._fh.close()
    with pytest.raises(ValueError):
        nf.open(p)


# -- property-based round-trip --------------------------------------------

def _random_column(rng, n):
    kind = int(rng.integers(0, 8))
    validity = None
    if rng.random() < 0.4:
        validity = rng.random(n) > 0.2
    if kind == 0:
        values = rng.integers(-(2 ** 31), 2 ** 31 - 1, n, dtype=np.int64).astype(np.int32)
        logical = "int32"
    elif kind == 1:
        values = rng.integers(-(2 ** 63), 2 ** 63 - 1, n, dtype=np.int64)
        logical = "int64"
    elif kind == 2:
        values = rng.standard_normal(n)
        logical = "float64"
    elif kind == 3:
        values = rng.standard_normal(n).astype(np.float32)
        logical = "float32"
    elif kind == 4:
        values = rng.random(n) > 0.5
        logical = "bool"
    elif kind == 5:
        d = int(rng.integers(1, 50))
        vals = np.array([f"v{i}-ü" for i in range(d)], dtype=object)
        codes = rng.integers(0, d, n).astype(np.int32)
        if validity is not None:
            codes = np.where(validity, codes, 0).astype(np.int32)
        return {"name": "c", "logical": "text", "physical": "dictionary",
                "values": codes, "dictionary": {"values": vals},
                "validity": validity}, "text"
    elif kind == 6:
        values = rng.integers(-10 ** 12, 10 ** 12, n, dtype=np.int64)
        logical = "timestamp"
    else:
        values = rng.integers(0, 2 ** 32 - 1, n, dtype=np.int64).astype(np.uint32)
        logical = "uint32"
    if validity is not None and values.dtype.kind != "b":
        values = values.copy()
        values[~validity] = 0
    rec = {"name": "c", "logical": logical, "values": values,
           "validity": validity}
    if logical == "timestamp":
        rec["unit"] = "us"
    return rec, logical


def logical_text():
    return "text"


def _compare_column(rec, got):
    if len(rec["values"]) == 0:
        assert len(got["values"]) == 0
        return
    valid = rec.get("validity")
    if valid is not None and bool(np.all(valid)):
        valid = None  # an all-valid mask is not stored: same semantics
    a = np.asarray(rec["values"])
    b = np.asarray(got["values"])
    if rec["logical"] in ("text", "binary"):
        assert list(got["dictionary"] and
                   _dict_strings(got["dictionary"])) == list(rec["dictionary"]["values"])
    eq = dict(equal_nan=True) if a.dtype.kind == "f" else {}
    if valid is None:
        assert np.array_equal(a, b, **eq)
        assert got["validity"] is None
    else:
        assert np.array_equal(a[valid], b[valid], **eq)
        # A null has no value: the file canonicalises invalid slots to zero.
        assert not np.any(b[~valid])
        assert np.array_equal(got["validity"], valid)


def _dict_strings(d):
    offs = np.asarray(d["offsets"], dtype=np.int64)
    data = bytes(d["data"])
    return [data[int(offs[i]):int(offs[i + 1])].decode("utf-8")
            for i in range(int(d["d"]))]


def test_property_roundtrip_200_cases(tmp_path):
    rng = np.random.default_rng(42)
    a = alias()
    p = str(tmp_path / "prop.nfs")
    for case in range(200):
        n = int(rng.integers(0, 300))
        rec, _ = _random_column(rng, n)
        profile = "fast" if case % 2 == 0 else "compact"
        a["nfs_snapshot_write"](p, "table", [rec], profile=profile,
                                page_bytes=int(rng.choice([128, 512, 4096])))
        h = a["nfs_snapshot_open"](p, mmap_read=False)
        got = a["nfs_snapshot_read"](h)["columns"]["c"]
        _compare_column(rec, got)
        a["nfs_snapshot_close"](h)


def test_random_row_slices_match_numpy(tmp_path):
    rng = np.random.default_rng(7)
    n = 500
    values = rng.integers(-1000, 1000, n, dtype=np.int32)
    s = nf.from_numpy(values, name="x")
    p = str(tmp_path / "s.nfs")
    nf.save(s, p, page_rows=13, block_rows=61)
    for _ in range(50):
        lo = int(rng.integers(0, n))
        hi = int(rng.integers(lo, n + 1))
        got = nf.open(p, rows=(lo, hi))
        assert got.to_numpy().tolist() == values[lo:hi].tolist()
