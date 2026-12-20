# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""Adversarial NFS v1 tests for the four S21 Guardian findings.

Every case starts from a real file written by the writer, then mutates one
structure and RECOMPUTES every checksum it invalidates. A mutated file is
therefore CRC-valid: the reader has to refuse it on semantics, never because
of a stale checksum, and never with a raw KeyError/TypeError/IndexError.

Covered:
1. mandatory page fields -- missing/wrong-typed fields, contradictions
   between the page metadata and its bytes;
2. mandatory dictionary references -- a dictionary without the pages its
   value type needs, wrong-typed/out-of-file refs, incompatible reuse,
   count/schema mismatches;
3. footer limits before decompression -- stored and raw caps, header/trailer
   consistency, checked arithmetic, no allocation above the cap;
4. the pyzstd fallback -- bounded output on the main and fallback paths,
   invalid frames as NfsFormatError.

Each negative case matches the message of the INTENDED branch, so it cannot
pass because of an unrelated crash elsewhere.
"""

import importlib
import importlib.util as ilu
import json
import struct
import sys
import tracemalloc
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import numfast as nf

_HERE = Path(__file__).resolve().parents[2]
_SNAP = _HERE / "src" / "Storage" / "NfsSnapshot"
_spec = ilu.spec_from_file_location(
    "nfs_adversarial_lib", _SNAP / "_lib" / "__init__.py",
    submodule_search_locations=[str(_SNAP / "_lib")])
_pkg = ilu.module_from_spec(_spec)
sys.modules["nfs_adversarial_lib"] = _pkg
_spec.loader.exec_module(_pkg)
fmt = importlib.import_module("nfs_adversarial_lib.format")
codec = importlib.import_module("nfs_adversarial_lib.codec")


# -- real extension modules (the ones nf.open actually uses) --------------

def real_reader_globals():
    """Globals of the live reader module behind the kernel alias.

    The extension loads `_lib` under top-level names and drops it from
    sys.modules, so the module object is reached through the function that
    nf.open calls. Used only to inject test limits/fakes; restored by
    monkeypatch.
    """
    a = nf.get_kernel().alias
    return a["nfs_snapshot_open"].__globals__["Reader"]._parse.__globals__


def real_format_globals():
    return real_reader_globals()["check_footer_limits"].__globals__


# -- file builders ---------------------------------------------------------

def make_file(tmp_path, name="f.nfs", profile="fast", **kw):
    t = nf.from_pandas(pd.DataFrame({
        "a": np.arange(100, dtype=np.int32),
        "b": np.linspace(0, 1, 100),
        "c": [f"k{i % 7}" for i in range(100)],
    }))
    p = str(tmp_path / name)
    nf.save(t, p, profile=profile, **kw)
    return p, t


def write_records(tmp_path, name, recs, kind="table", **kw):
    p = str(tmp_path / name)
    nf.get_kernel().alias["nfs_snapshot_write"](p, kind, recs, **kw)
    return p


def make_mixed(tmp_path, name="mixed.nfs", profile="fast", **kw):
    """Every reference shape in one file: validity, bool, utf8 and int64
    dictionaries, var-length text and an int8 lane."""
    n = 10
    validity = np.array([True, False] * (n // 2))
    bool_validity = np.array([True, True, False] + [True] * (n - 3))
    recs = [
        {"name": "i", "logical": "int32",
         "values": np.arange(n, dtype=np.int32), "validity": validity},
        {"name": "b", "logical": "bool",
         "values": np.array([True, False] * (n // 2)),
         "validity": bool_validity},
        {"name": "t", "logical": "text", "physical": "dictionary",
         "value_type": "utf8", "code_type": "int32",
         "values": np.array([0, 1] * (n // 2), dtype=np.int32),
         "dictionary": {"values": ["x", "yy"]}},
        {"name": "t64", "logical": "text", "physical": "dictionary",
         "value_type": "int64", "code_type": "int32",
         "values": np.array([0, 1] * (n // 2), dtype=np.int32),
         "dictionary": {"values": np.array([7, 9], dtype=np.int64)}},
        {"name": "s", "logical": "text", "physical": "utf8",
         "offset_width": 4,
         "values": [f"s{i}" for i in range(n)]},
        {"name": "i64", "logical": "int64",
         "values": np.arange(n, dtype=np.int64)},
    ]
    return write_records(tmp_path, name, recs, profile=profile, **kw)


def make_compressed_footer(tmp_path, name="big.nfs"):
    """Compact file whose footer is zlib-compressed (>4 KiB metadata)."""
    t = nf.from_pandas(pd.DataFrame({"x": np.arange(50, dtype=np.int32)}))
    p = str(tmp_path / name)
    nf.save(t, p, profile="compact", metadata={"pad": "x" * 8000})
    return p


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


def rewrite(path, mutate_meta=None, mutate_header=None, mutate_data=None):
    """Rewrite the footer uncompressed with mutations, fixing every CRC."""
    data, h, meta = read_parts(path)
    if mutate_meta is not None:
        mutate_meta(meta)
    foff = h["footer_offset"]
    out = bytearray(data[:foff])
    if mutate_data is not None:
        mutate_data(out, meta)
    raw = json.dumps(meta, sort_keys=True, separators=(",", ":")).encode()
    out += raw
    crc = fmt.crc32(raw)
    out += fmt.pack_trailer(foff, len(raw), crc)
    out[:fmt.HEADER_LEN] = fmt.pack_header(foff, len(raw), len(raw), crc, 0,
                                          h["flags"], h["file_id"])
    if mutate_header is not None:
        mutate_header(out)
        struct.pack_into("<I", out, 60, fmt.crc32(out[:60]))
    Path(path).write_bytes(bytes(out))


def patch_header(path, fn):
    """Mutate the header in place and fix its CRC (footer bytes untouched)."""
    data = bytearray(Path(path).read_bytes())
    fn(data)
    struct.pack_into("<I", data, 60, fmt.crc32(bytes(data[:60])))
    Path(path).write_bytes(bytes(data))


def patch_footer_fields(path, offset=None, stored=None, crc=None, raw=None):
    """Mutate header/trailer footer fields together, fixing both CRCs."""
    data = bytearray(Path(path).read_bytes())
    tail = len(data) - fmt.TRAILER_LEN
    if offset is not None:
        struct.pack_into("<Q", data, 20, offset)
        struct.pack_into("<Q", data, tail + 8, offset)
    if stored is not None:
        struct.pack_into("<Q", data, 28, stored)
        struct.pack_into("<Q", data, tail + 16, stored)
    if crc is not None:
        struct.pack_into("<I", data, 44, crc)
        struct.pack_into("<I", data, tail + 24, crc)
    if raw is not None:
        struct.pack_into("<Q", data, 36, raw)
    struct.pack_into("<I", data, 60, fmt.crc32(bytes(data[:60])))
    struct.pack_into("<I", data, tail + 28,
                     fmt.crc32(bytes(data[tail:tail + 28])))
    Path(path).write_bytes(bytes(data))


def replace_page_bytes(out, meta, pid, new):
    """Swap a page's stored bytes (same length) and fix its metadata CRC."""
    p = meta["pages"][pid]
    assert len(new) == p["stored_bytes"], (len(new), p["stored_bytes"])
    out[p["offset"]:p["offset"] + len(new)] = new
    p["crc32"] = fmt.crc32(new)


def find_page(meta, **want):
    for i, p in enumerate(meta["pages"]):
        if all(p.get(k) == v for k, v in want.items()):
            return i
    raise AssertionError(f"no page with {want}")


def refuses(path, match):
    """The open must fail as a controlled NfsFormatError with this message."""
    with pytest.raises(ValueError, match=match) as ei:
        nf.open(path)
    e = ei.value
    assert not isinstance(e, (KeyError, TypeError, IndexError)), repr(e)
    assert "nfs" in str(e), str(e)
    return e


# =========================================================================
# Baseline: correct files still read (mutations below must be the only cause)
# =========================================================================

def test_baseline_fast_and_compact_still_read(tmp_path):
    for profile in ("fast", "compact"):
        p, _ = make_file(tmp_path, name=f"ok_{profile}.nfs", profile=profile)
        got = nf.open(p)
        assert got.column("a").to_numpy().tolist() == list(range(100))
        assert got.column("c").to_numpy().tolist() == [f"k{i % 7}"
                                                      for i in range(100)]
    p = make_mixed(tmp_path)
    got = nf.open(p)
    assert got.column("s").to_numpy().tolist() == [f"s{i}" for i in range(10)]


def test_pre_existing_golden_files_still_read():
    """Files written before this change (checked-in golden artifacts) open."""
    gold = _HERE / "benchmarks" / "s21_storage" / "js" / "golden"
    for name in ("sample-fast.nfs", "sample-compact-zlib.nfs"):
        exp = json.loads((gold / (name + ".expected.json")).read_text())
        got = nf.open(str(gold / name))
        assert got.names == [c["name"] for c in exp["columns"]]
        assert len(got) == exp["rows"]
        c = next(c for c in exp["columns"] if c["logical"] == "int32")
        s = got.column(c["name"])
        assert np.asarray(s._values).tolist() == c["values"]
        if c["validity"] is not None:
            assert s._validity.tolist() == [bool(v) for v in c["validity"]]


# =========================================================================
# Finding 1: mandatory page fields
# =========================================================================

_PAGE_FIELDS = ["id", "role", "encoding", "encoding_version", "physical",
                "codec", "offset", "stored_bytes", "raw_bytes", "count",
                "crc32"]


@pytest.mark.parametrize("field", _PAGE_FIELDS)
def test_page_missing_required_field_is_named(tmp_path, field):
    p, _ = make_file(tmp_path)
    rewrite(p, mutate_meta=lambda m: m["pages"][0].pop(field))
    refuses(p, rf"page 0.*{field}|{field}.*page 0")


@pytest.mark.parametrize("field,value", [
    ("encoding", 1), ("encoding", []), ("physical", {}), ("codec", 1.5),
    ("count", "10"), ("count", True), ("count", -1),
    ("raw_bytes", 1.5), ("raw_bytes", -1), ("raw_bytes", 2 ** 31 + 1),
    ("stored_bytes", "10"), ("offset", None), ("offset", "64"),
    ("crc32", True), ("crc32", -1), ("crc32", 2 ** 32),
    ("null_count", -1), ("null_count", "x"), ("null_count", 10 ** 9),
    ("encoding_version", 0), ("encoding_version", "1"), ("role", None),
])
def test_page_wrong_typed_field_is_named(tmp_path, field, value):
    p, _ = make_file(tmp_path)
    rewrite(p, mutate_meta=lambda m: m["pages"][0].update({field: value}))
    refuses(p, rf"page 0.*{field}|{field}.*page 0")


def test_page_id_must_be_its_index(tmp_path):
    p, _ = make_file(tmp_path)
    rewrite(p, mutate_meta=lambda m: m["pages"][3].update(id=1))
    refuses(p, "page 3 has id 1")


def test_page_stored_bytes_is_capped(tmp_path):
    p, _ = make_file(tmp_path)
    rewrite(p, mutate_meta=lambda m: m["pages"][0].update(
        stored_bytes=2 ** 31 + 1))
    refuses(p, "stored_bytes .* page limit")


def test_page_offset_must_be_aligned(tmp_path):
    p, _ = make_file(tmp_path)
    rewrite(p, mutate_meta=lambda m: m["pages"][0].update(
        offset=m["pages"][0]["offset"] + 1))
    refuses(p, "not 64-byte aligned")


def test_page_without_encoding_is_refused_before_any_consumer(tmp_path):
    """The Guardian case: CRC-valid footer, no `encoding` on a page.

    Also corrupt the page bytes: the structural error must win, proving the
    field check runs before the CRC/decode path (and not because of it).
    """
    p, _ = make_file(tmp_path)
    data, h, meta = read_parts(p)
    pid = 0
    page = meta["pages"][pid]

    def mutate_data(out, m):
        out[page["offset"]] ^= 0xFF  # stale page CRC on purpose

    rewrite(p, mutate_meta=lambda m: m["pages"][pid].pop("encoding"),
            mutate_data=mutate_data)
    refuses(p, "page 0 needs a non-empty string encoding")


def test_page_shape_contradictions(tmp_path):
    p, _ = make_file(tmp_path)
    data, h, meta = read_parts(p)
    page = meta["pages"][0]
    assert page["codec"] == "none" and page["encoding"] == "plain"

    # stored != raw with codec none
    q = str(tmp_path / "stored.nfs")
    Path(q).write_bytes(Path(p).read_bytes())
    rewrite(q, mutate_meta=lambda m: m["pages"][0].update(
        stored_bytes=m["pages"][0]["stored_bytes"] + 1))
    refuses(q, "codec 'none'")

    # plain page whose raw size is understated / overstated
    for delta in (-4, 4):
        q = str(tmp_path / f"raw{delta}.nfs")
        Path(q).write_bytes(Path(p).read_bytes())
        rewrite(q, mutate_meta=lambda m, d=delta: m["pages"][0].update(
            raw_bytes=m["pages"][0]["raw_bytes"] + d,
            stored_bytes=m["pages"][0]["stored_bytes"] + d))
        refuses(q, "values need")

    # a plain page relabelled constant / null must contradict its bytes
    q = str(tmp_path / "const.nfs")
    Path(q).write_bytes(Path(p).read_bytes())
    rewrite(q, mutate_meta=lambda m: m["pages"][0].update(encoding="constant"))
    refuses(q, "constant page 0")

    q = str(tmp_path / "null.nfs")
    Path(q).write_bytes(Path(p).read_bytes())
    rewrite(q, mutate_meta=lambda m: m["pages"][0].update(encoding="null"))
    refuses(q, "null page 0")


def test_bitmap_contradictions(tmp_path):
    p = make_mixed(tmp_path, name="bitmap.nfs")
    _, _, meta = read_parts(p)
    vid = find_page(meta, role="validity")

    q = str(tmp_path / "bitmap_raw.nfs")
    Path(q).write_bytes(Path(p).read_bytes())
    rewrite(q, mutate_meta=lambda m: m["pages"][vid].update(
        raw_bytes=m["pages"][vid]["raw_bytes"] + 1,
        stored_bytes=m["pages"][vid]["stored_bytes"] + 1))
    refuses(q, "bitmap of")

    q = str(tmp_path / "bitmap_phys.nfs")
    Path(q).write_bytes(Path(p).read_bytes())
    rewrite(q, mutate_meta=lambda m: m["pages"][vid].update(physical="int32"))
    refuses(q, "bitmap of physical")


def test_validity_page_must_be_a_bitmap(tmp_path):
    p = make_mixed(tmp_path, name="valid.nfs")
    _, _, meta = read_parts(p)
    vid = find_page(meta, role="validity")
    did = find_page(meta, role="data", encoding="plain", physical="int32")

    q = str(tmp_path / "valid_as_data.nfs")
    Path(q).write_bytes(Path(p).read_bytes())
    rewrite(q, mutate_meta=lambda m: m["blocks"][0]["columns"][0].update(
        validity=did))
    refuses(q, "validity needs a page of physical 'bool'|validity needs a "
                "page of encoding 'bitmap'|reused incompatibly")

    q = str(tmp_path / "valid_enc.nfs")
    Path(q).write_bytes(Path(p).read_bytes())
    rewrite(q, mutate_meta=lambda m: m["pages"][vid].update(encoding="plain"))
    refuses(q, "bitmap of|validity needs a page of encoding")


def test_data_page_physical_must_match_column(tmp_path):
    p = make_mixed(tmp_path, name="phys.nfs")
    _, _, meta = read_parts(p)
    pid = find_page(meta, role="data", physical="int64")

    q = str(tmp_path / "phys2.nfs")
    Path(q).write_bytes(Path(p).read_bytes())
    # int64 -> uint64 keeps the plain-page shape valid (8 bytes per value),
    # so the reference check, not the shape check, must be the one that fires.
    rewrite(q, mutate_meta=lambda m: m["pages"][pid].update(physical="uint64"))
    refuses(q, "needs a page of physical 'int64'")


# =========================================================================
# Finding 2: mandatory dictionary references
# =========================================================================

@pytest.mark.parametrize("key", ["offsets_page", "data_page"])
def test_utf8_dictionary_missing_required_page(tmp_path, key):
    p, _ = make_file(tmp_path)
    rewrite(p, mutate_meta=lambda m: m["dictionaries"][0].pop(key))
    refuses(p, rf"dictionary 0 .*has no {key}")


def test_int64_dictionary_missing_required_page(tmp_path):
    p = make_mixed(tmp_path)
    _, _, meta = read_parts(p)
    did = next(i for i, d in enumerate(meta["dictionaries"])
               if d.get("value_type") == "int64")
    rewrite(p, mutate_meta=lambda m: m["dictionaries"][did].pop("values_page"))
    refuses(p, rf"dictionary {did} .*has no values_page")


@pytest.mark.parametrize("value", ["0", [0], -1, 10 ** 9, True])
def test_dictionary_page_reference_is_typed_and_in_range(tmp_path, value):
    p, _ = make_file(tmp_path)
    rewrite(p, mutate_meta=lambda m: m["dictionaries"][0].update(
        offsets_page=value))
    refuses(p, "dictionary 0 offsets_page references page")


def test_dictionary_value_type_must_be_a_string(tmp_path):
    p, _ = make_file(tmp_path)
    rewrite(p, mutate_meta=lambda m: m["dictionaries"][0].pop("value_type"))
    refuses(p, "dictionary 0 needs a string value_type")


def test_dictionary_count_mismatches(tmp_path):
    p, _ = make_file(tmp_path)
    _, _, meta = read_parts(p)
    d = meta["dictionaries"][0]
    assert d["value_type"] == "utf8"
    opid = d["offsets_page"]

    q = str(tmp_path / "off_count.nfs")
    Path(q).write_bytes(Path(p).read_bytes())
    rewrite(q, mutate_meta=lambda m: m["pages"][opid].update(
        count=m["pages"][opid]["count"] + 1,
        raw_bytes=m["pages"][opid]["raw_bytes"] + 4,
        stored_bytes=m["pages"][opid]["stored_bytes"] + 4))
    refuses(q, "dictionary 0 offsets page")

    p64 = make_mixed(tmp_path, name="d64.nfs")
    _, _, meta = read_parts(p64)
    did = next(i for i, d in enumerate(meta["dictionaries"])
               if d.get("value_type") == "int64")
    vpid = meta["dictionaries"][did]["values_page"]
    rewrite(p64, mutate_meta=lambda m: m["pages"][vpid].update(
        count=m["pages"][vpid]["count"] + 1,
        raw_bytes=m["pages"][vpid]["raw_bytes"] + 8,
        stored_bytes=m["pages"][vpid]["stored_bytes"] + 8))
    refuses(p64, rf"dictionary {did} values page")


def test_page_reused_as_validity_and_data_is_refused(tmp_path):
    """Same bitmap page, same physical type, two incompatible roles."""
    p = make_mixed(tmp_path, name="reuse.nfs")
    _, _, meta = read_parts(p)
    j = next(j for j, c in enumerate(meta["schema"]["columns"])
             if c["name"] == "b")
    ent = meta["blocks"][0]["columns"][j]
    assert ent["validity"] is not None and ent["data"]
    rewrite(p, mutate_meta=lambda m: m["blocks"][0]["columns"][j].update(
        validity=m["blocks"][0]["columns"][j]["data"][0]))
    refuses(p, "reused incompatibly")


def test_block_null_count_cannot_exceed_rows(tmp_path):
    p = make_mixed(tmp_path, name="nc.nfs")
    rewrite(p, mutate_meta=lambda m: m["blocks"][0]["columns"][0].update(
        null_count=10 ** 6))
    refuses(p, "null_count 1000000 is invalid")


def test_dictionary_page_reused_incompatibly(tmp_path):
    p = make_mixed(tmp_path)
    _, _, meta = read_parts(p)
    # The offsets page of the utf8 dictionary is also declared as its data
    # page: one page, two incompatible roles.
    rewrite(p, mutate_meta=lambda m: m["dictionaries"][0].update(
        data_page=m["dictionaries"][0]["offsets_page"]))
    refuses(p, "reused incompatibly|needs a page of physical 'uint8'")


def test_dictionary_column_value_type_mismatch(tmp_path):
    p = make_mixed(tmp_path)
    _, _, meta = read_parts(p)
    did = next(i for i, d in enumerate(meta["dictionaries"])
               if d.get("value_type") == "int64")
    j = next(j for j, c in enumerate(meta["schema"]["columns"])
             if any(e and e.get("dictionary") == did
                    for e in [meta["blocks"][0]["columns"][j]]))
    rewrite(p, mutate_meta=lambda m: m["schema"]["columns"][j].update(
        value_type="utf8"))
    refuses(p, "value_type 'utf8' references dictionary")


def test_dictionary_column_index_must_exist(tmp_path):
    p, _ = make_file(tmp_path)
    rewrite(p, mutate_meta=lambda m: m["dictionaries"][0].update(column=999))
    refuses(p, "dictionary 0 references column 999")


def test_dictionary_offsets_must_describe_data(tmp_path):
    p, _ = make_file(tmp_path)
    _, h, meta = read_parts(p)
    d = meta["dictionaries"][0]
    opid = d["offsets_page"]
    opage = meta["pages"][opid]
    count = int(opage["count"])
    offs = np.frombuffer(Path(p).read_bytes()[
        opage["offset"]:opage["offset"] + opage["raw_bytes"]], dtype="<i4")
    assert count == len(offs)

    # Non-monotonic offsets, same page length, CRC fixed.
    bad = offs.copy()
    bad[1] = bad[0] + 1 if count > 1 else 1
    if count > 2:
        bad[2] = 0
    rewrite(p, mutate_data=lambda out, m: replace_page_bytes(
        out, m, opid, bad.tobytes()))
    refuses(p, "dictionary 0 offsets do not describe|monotonic")

    q = str(tmp_path / "last.nfs")
    Path(q).write_bytes(Path(p).read_bytes())
    bad2 = offs.copy()
    bad2[-1] = int(bad2[-1]) + 1
    rewrite(q, mutate_data=lambda out, m: replace_page_bytes(
        out, m, opid, bad2.tobytes()))
    refuses(q, "dictionary 0 offsets do not describe")


def test_varlen_offsets_must_start_at_zero(tmp_path):
    p = make_mixed(tmp_path)
    _, _, meta = read_parts(p)
    # first offsets page of column 's'
    j = next(j for j, c in enumerate(meta["schema"]["columns"])
             if c["name"] == "s")
    pid = meta["blocks"][0]["columns"][j]["data"][0]
    page = meta["pages"][pid]
    offs = np.frombuffer(Path(p).read_bytes()[
        page["offset"]:page["offset"] + page["raw_bytes"]], dtype="<i4")
    bad = offs.copy()
    bad[0] = -5
    rewrite(p, mutate_data=lambda out, m: replace_page_bytes(
        out, m, pid, bad.tobytes()))
    refuses(p, "column 's' offsets page .* not a monotonic run from 0")


@pytest.mark.parametrize("pid", [None, -1, 10 ** 9, "0", True])
def test_block_data_reference_is_typed_and_in_range(tmp_path, pid):
    p, _ = make_file(tmp_path)
    rewrite(p, mutate_meta=lambda m: m["blocks"][0]["columns"][0].update(
        data=[pid]))
    refuses(p, "column 0 data references page")


def test_block_validity_reference_out_of_file(tmp_path):
    p = make_mixed(tmp_path)
    rewrite(p, mutate_meta=lambda m: m["blocks"][0]["columns"][0].update(
        validity=10 ** 9))
    refuses(p, "validity references page 1000000000")


def test_page_count_must_fit_its_block(tmp_path):
    p = make_mixed(tmp_path)
    _, _, meta = read_parts(p)
    pid = find_page(meta, role="validity")
    rewrite(p, mutate_meta=lambda m: m["pages"][pid].update(
        count=m["pages"][pid]["count"] + 1))
    refuses(p, "exceeds the .* values its blocks or dictionary can hold")


# =========================================================================
# Finding 3: footer limits before decompression
# =========================================================================

def test_footer_size_limit_unit_boundaries(monkeypatch):
    monkeypatch.setattr(fmt, "MAX_FOOTER_STORED", 64)
    monkeypatch.setattr(fmt, "MAX_FOOTER_RAW", 64)
    assert fmt.check_footer_limits(63, 63) == (63, 63)
    assert fmt.check_footer_limits(64, 64) == (64, 64)  # at the limit: allowed
    with pytest.raises(ValueError, match="footer stored size 65"):
        fmt.check_footer_limits(65, 64)
    with pytest.raises(ValueError, match="footer raw size 65"):
        fmt.check_footer_limits(64, 65)
    with pytest.raises(ValueError, match="not an integer"):
        fmt.check_footer_limits("64", 64)
    with pytest.raises(ValueError, match="negative"):
        fmt.check_footer_limits(-1, 64)


def test_footer_raw_bomb_is_refused_before_decompression(tmp_path, monkeypatch):
    """A header footer_raw of 2^63 must never reach a decompressor."""
    p = make_compressed_footer(tmp_path)
    data, h, _ = read_parts(p)
    assert h["footer_codec"] == codec.CODEC_IDS["zlib"]

    # Only the header's declared raw size changes: the stored footer stays a
    # zlib stream, so a reader without the limit would really inflate it.
    patch_footer_fields(p, raw=2 ** 63)
    rg = real_reader_globals()

    def boom(*a, **k):
        raise AssertionError("decompression ran before the footer limit")

    monkeypatch.setattr(rg["_codec"], "decompress", boom)
    tracemalloc.start()
    try:
        refuses(p, "footer raw size .* exceeds")
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 8 << 20, f"peak {peak} bytes for a refused footer"


def test_footer_stored_limit_before_read(tmp_path, monkeypatch):
    p, _ = make_file(tmp_path, name="stored.nfs")
    _, h, _ = read_parts(p)
    stored = int(h["footer_stored"])
    fg = real_format_globals()
    for limit, ok in ((stored + 1, True), (stored, True), (stored - 1, False)):
        monkeypatch.setitem(fg, "MAX_FOOTER_STORED", limit)
        if ok:
            nf.open(p).column("a")
        else:
            refuses(p, "footer stored size .* exceeds")


def test_footer_raw_limit_boundary_on_compressed_footer(tmp_path, monkeypatch):
    p = make_compressed_footer(tmp_path, name="raw.nfs")
    _, h, _ = read_parts(p)
    raw = int(h["footer_raw"])
    fg = real_format_globals()
    for limit, ok in ((raw + 1, True), (raw, True)):
        monkeypatch.setitem(fg, "MAX_FOOTER_RAW", limit)
        assert nf.open(p).column("x").to_numpy().tolist() == list(range(50))
    monkeypatch.setitem(fg, "MAX_FOOTER_RAW", raw - 1)
    rg = real_reader_globals()

    def boom(*a, **k):
        raise AssertionError("decompression ran above the raw limit")

    monkeypatch.setattr(rg["_codec"], "decompress", boom)
    refuses(p, "footer raw size .* exceeds")


def test_footer_declared_size_mismatch_is_controlled(tmp_path):
    p = make_compressed_footer(tmp_path, name="mismatch.nfs")
    _, h, _ = read_parts(p)
    raw = int(h["footer_raw"])

    for declared, match in ((raw - 1, "expands beyond|decompressed to"),
                            (raw + 1, "decompressed to")):
        q = str(tmp_path / f"raw_{declared}.nfs")
        Path(q).write_bytes(Path(p).read_bytes())
        patch_footer_fields(q, raw=declared)
        refuses(q, match)


def test_footer_window_arithmetic_is_checked(tmp_path):
    p = make_compressed_footer(tmp_path, name="window.nfs")
    # Both header and trailer agree on an absurd offset, so the window
    # arithmetic (not the agreement check) is the branch that must fire.
    patch_footer_fields(p, offset=2 ** 63)
    refuses(p, "footer: window .* exceeds limit")


@pytest.mark.parametrize("field", ["footer_offset", "footer_stored",
                                  "footer_crc"])
def test_header_and_trailer_footer_fields_must_agree(tmp_path, field):
    p, _ = make_file(tmp_path)
    data = bytearray(Path(p).read_bytes())
    if field == "footer_crc":
        old = struct.unpack_from("<I", data, 44)[0]
        struct.pack_into("<I", data, 44, (old + 1) & 0xFFFFFFFF)
    else:
        off = 20 if field == "footer_offset" else 28
        old = struct.unpack_from("<Q", data, off)[0]
        struct.pack_into("<Q", data, off, old + 1)
    struct.pack_into("<I", data, 60, fmt.crc32(bytes(data[:60])))
    Path(p).write_bytes(bytes(data))
    refuses(p, f"header and trailer disagree on {field}")


def test_footer_codec_id_is_checked_before_read(tmp_path):
    p, _ = make_file(tmp_path)

    def hdr(out):
        struct.pack_into("<B", out, 12, 200)  # footer_codec

    rewrite(p, mutate_header=hdr)
    refuses(p, "footer codec id 200 is unknown")


# =========================================================================
# Finding 4: the pyzstd fallback is bounded; invalid frames are format errors
# =========================================================================

def make_zstd_file(tmp_path, name="z.nfs"):
    values = np.repeat(np.arange(1000, dtype=np.int32), 4)
    s = nf.from_numpy(values, name="x")
    p = str(tmp_path / name)
    nf.save(s, p, profile="compact", codecs=["zstd"], page_rows=4000)
    return p


def test_zstd_main_path_streams_instead_of_decompress(monkeypatch):
    """`decompress(max_output_size=...)` can trust a forged frame size; the
    main path must pull from a stream reader instead."""
    calls = []

    class FakeReader:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self, n):
            calls.append(n)
            return b""

    class FakeDctx:
        def stream_reader(self, src):
            return FakeReader()

        def decompress(self, *a, **k):
            raise AssertionError("unbounded/frame-sized decompress used")

    class FakeMod:
        ZstdDecompressor = FakeDctx

    monkeypatch.setattr(codec, "_zstd_module",
                        lambda: ("zstandard", FakeMod))
    with pytest.raises(ValueError, match="decompressed to 0 bytes"):
        codec.decompress("zstd", b"x", 4)
    assert calls and calls[0] == 5


def test_forged_zstd_content_size_is_not_allocated(monkeypatch):
    """A frame header may declare a huge content size; neither lane may
    size an allocation from it (the streamed/main path reads at most raw+1).
    """
    zstandard = pytest.importorskip("zstandard")
    frame = zstandard.ZstdCompressor(
        level=1, write_content_size=True).compress(b"hello world")
    desc = frame[4]
    if not (desc & 0x20) or (desc >> 6) != 0:
        pytest.skip("compressor did not emit a single-segment 1-byte size")
    # single-segment frame: widen the 1-byte content size to 8 bytes and
    # declare 2^40, keeping the compressed block intact.
    bad = (frame[:4] + bytes([(desc & 0x3F) | (3 << 6)])
           + (1 << 40).to_bytes(8, "little") + frame[6:])
    tracemalloc.start()
    try:
        with pytest.raises(ValueError, match="Zstandard"):
            codec.decompress("zstd", bad, 16)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 1 << 20, f"peak {peak} bytes for a forged frame size"

    pyzstd = pytest.importorskip("pyzstd")
    monkeypatch.setattr(codec, "_zstd_module", lambda: ("pyzstd", pyzstd))
    tracemalloc.start()
    try:
        with pytest.raises(ValueError, match="Zstandard"):
            codec.decompress("zstd", bad, 16)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 1 << 20, f"peak {peak} bytes for a forged frame size"


def test_huge_declared_raw_with_tiny_zstd_frame_does_not_preallocate(
        monkeypatch):
    """A 1 GiB declared raw size over a 5-byte frame must not allocate 1 GiB."""
    zstandard = pytest.importorskip("zstandard")
    frame = zstandard.ZstdCompressor().compress(b"hello")
    tracemalloc.start()
    try:
        with pytest.raises(ValueError, match="decompressed to"):
            codec.decompress("zstd", frame, 1 << 30)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 4 << 20, f"peak {peak} bytes for a tiny frame"

    pyzstd = pytest.importorskip("pyzstd")
    monkeypatch.setattr(codec, "_zstd_module", lambda: ("pyzstd", pyzstd))
    tracemalloc.start()
    try:
        with pytest.raises(ValueError, match="decompressed to"):
            codec.decompress("zstd", frame, 1 << 30)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 4 << 20, f"peak {peak} bytes for a tiny frame"


def test_pyzstd_fallback_passes_a_bound(monkeypatch):
    seen = []

    class FakeDec:
        eof = True

        def decompress(self, data, max_length=-1):
            seen.append(max_length)
            return b"\x00\x00\x00\x00"

    class FakeMod:
        ZstdDecompressor = FakeDec

    monkeypatch.setattr(codec, "_zstd_module", lambda: ("pyzstd", FakeMod))
    assert codec.decompress("zstd", b"x", 4) == b"\x00\x00\x00\x00"
    assert seen == [5]


def test_pyzstd_without_a_bound_is_refused_not_unbounded(monkeypatch):
    called = []

    class OldDec:
        def decompress(self, data):  # no max_length
            called.append(data)
            return b""

    class OldMod:
        ZstdDecompressor = OldDec

    monkeypatch.setattr(codec, "_zstd_module", lambda: ("pyzstd", OldMod))
    with pytest.raises(ValueError, match="cannot bound"):
        codec.decompress("zstd", b"x", 4)
    assert not called


def test_pyzstd_and_zstandard_read_the_same_file(tmp_path, monkeypatch):
    p = make_zstd_file(tmp_path)
    want = nf.open(p).to_numpy().tolist()
    rg = real_reader_globals()
    pyzstd = pytest.importorskip("pyzstd")
    monkeypatch.setattr(rg["_codec"], "_zstd_module",
                        lambda: ("pyzstd", pyzstd))
    got = nf.open(p).to_numpy().tolist()
    assert got == want


@pytest.mark.parametrize("kind", ["magic", "truncated", "garbage"])
def test_invalid_zstd_frame_is_a_format_error(tmp_path, kind, monkeypatch):
    p = make_zstd_file(tmp_path, name=f"bad_{kind}.nfs")
    _, _, meta = read_parts(p)
    pid = find_page(meta, role="data", codec="zstd")

    def mutate(out, m):
        page = m["pages"][pid]
        seg = bytearray(out[page["offset"]:page["offset"] + page["stored_bytes"]])
        if kind == "magic":
            seg[0:4] = b"\x00\x00\x00\x00"
        elif kind == "truncated":
            seg[len(seg) // 2:] = b"\x00" * (len(seg) - len(seg) // 2)
        else:
            seg[:] = b"\xff" * len(seg)
        replace_page_bytes(out, m, pid, bytes(seg))

    rewrite(p, mutate_data=mutate)
    e = refuses(p, "cannot be decoded with codec 'zstd'")
    assert "Zstandard page is invalid" in str(e)
    # The fallback lane must refuse the same frame with the same category.
    pyzstd = pytest.importorskip("pyzstd")
    rg = real_reader_globals()
    monkeypatch.setattr(rg["_codec"], "_zstd_module",
                        lambda: ("pyzstd", pyzstd))
    e = refuses(p, "cannot be decoded with codec 'zstd'")
    assert "Zstandard page is invalid" in str(e)


def test_zstd_expansion_beyond_declared_size_is_refused(tmp_path, monkeypatch):
    p = make_zstd_file(tmp_path)
    _, _, meta = read_parts(p)
    pid = find_page(meta, role="data", encoding="rle", codec="zstd")
    page = meta["pages"][pid]
    assert page["raw_bytes"] > 8
    # Keep the RLE shape plausible (raw >= 4) but declare less than the frame
    # really expands to: both decompression lanes must refuse it.
    rewrite(p, mutate_meta=lambda m: m["pages"][pid].update(
        raw_bytes=m["pages"][pid]["raw_bytes"] - 4))

    refuses(p, "expands beyond")
    rg = real_reader_globals()
    pyzstd = pytest.importorskip("pyzstd")
    monkeypatch.setattr(rg["_codec"], "_zstd_module",
                        lambda: ("pyzstd", pyzstd))
    refuses(p, "expands beyond")


# =========================================================================
# Invalid structures that pass CRC but violate the schema (summary case)
# =========================================================================

def test_crc_valid_but_schema_invalid_footer_is_refused(tmp_path):
    p, _ = make_file(tmp_path)
    data, h, meta = read_parts(p)
    # A page entry that is not an object, with every checksum still valid.
    rewrite(p, mutate_meta=lambda m: m["pages"].__setitem__(0, 7))
    refuses(p, "page 0 is not an object")


# =========================================================================
# Finding 5: schema column metadata must be an object
# =========================================================================

@pytest.mark.parametrize("bad", [True, 1, "x", [1]])
def test_schema_column_metadata_must_be_an_object(tmp_path, bad):
    """The adapter calls md.get(); a CRC-valid `metadata: true` must be a
    named format error at open, not a raw AttributeError."""
    p, _ = make_file(tmp_path)
    rewrite(p, mutate_meta=lambda m: m["schema"]["columns"][0].update(
        metadata=bad))
    refuses(p, "metadata must be an object")


def test_array_column_metadata_must_be_an_object(tmp_path):
    """Same check on the array path (_obj_from_result reads schema[0])."""
    p = str(tmp_path / "arr.nfs")
    nf.save(np.arange(4, dtype=np.int32), p)
    rewrite(p, mutate_meta=lambda m: m["schema"]["columns"][0].update(
        metadata=True))
    refuses(p, "metadata must be an object")


# =========================================================================
# Finding 6: binary column offset_width is typed
# =========================================================================

@pytest.mark.parametrize("bad", [[4], None, {}, "abc", True])
def test_binary_offset_width_is_typed_and_named(tmp_path, bad):
    p = write_records(tmp_path, "bin.nfs", [
        {"name": "bin", "logical": "binary",
         "values": [b"a", b"bb", b"", b"ccc"]}])
    rewrite(p, mutate_meta=lambda m: m["schema"]["columns"][0].update(
        offset_width=bad))
    e = refuses(p, r"binary column 'bin' offset_width must be 4 or 8")
    assert str(e).startswith("nfs:")
