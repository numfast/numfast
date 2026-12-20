# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""NFS v1 public API: Series/Table/array save -> open round-trips (fast).

Everything here goes through nf.save / nf.open / nf.open_stream and the
Table/Series methods, never through the Extension internals. The oracle for
text is the original Series (codes + sidecar + validity), for tables the
original Table, and for the file-level comparison Parquet/Arrow where the
lanes overlap.
"""

import os

import numpy as np
import pandas as pd
import pytest

import numfast as nf


def assert_series_same(a, b):
    assert a.name == b.name
    assert a.dtype == b.dtype
    av, bv = a._validity, b._validity
    assert (av is None) == (bv is None), (av, bv)
    valid = bv if bv is not None else slice(None)
    assert np.array_equal(np.asarray(a._values)[valid],
                          np.asarray(b._values)[valid])
    if bv is not None:
        # A null has no value: the file canonicalises invalid slots to zero.
        assert not np.any(np.asarray(b._values)[~bv])
        assert np.array_equal(av, bv)
    if a.dtype == "text":
        assert list(a._sidecar["values"]) == list(b._sidecar["values"])


def assert_table_same(a, b):
    assert a.names == b.names
    for name in a.names:
        assert_series_same(a.column(name), b.column(name))


@pytest.mark.parametrize("dtype", ["int32", "int64", "float32", "float64",
                                  "bool"])
@pytest.mark.parametrize("nullable", [False, True])
def test_series_numeric_roundtrip(tmp_path, dtype, nullable):
    values = {
        "int32": np.array([-(2 ** 31), -1, 0, 1, 2 ** 31 - 1],
                          dtype=np.int32),
        "int64": np.array([-(2 ** 63), -1, 0, 1, 2 ** 63 - 1],
                          dtype=np.int64),
        "float32": np.array([-np.inf, -1.5, -0.0, 0.0, 1.5, np.inf,
                             np.nan], dtype=np.float32),
        "float64": np.array([-np.inf, -1.5, -0.0, 0.0, 1.5, np.inf,
                             np.nan], dtype=np.float64),
        "bool": np.array([True, False, True, False, True], dtype=bool),
    }[dtype]
    validity = None
    if nullable:
        validity = np.ones(values.shape, dtype=bool)
        validity[1] = False
        if dtype not in ("float32", "float64"):
            values = values.copy()
            values[1] = 0
    s = nf.from_numpy(values, name="c", validity=validity)
    p = str(tmp_path / "s.nfs")
    s.save(p)
    got = nf.open(p)
    assert isinstance(got, nf.Series)
    assert_series_same(s, got)


def test_series_text_roundtrip(tmp_path):
    raw = np.array(["b", "a", None, "b", "", "üñï", "a"], dtype=object)
    s = nf.from_numpy(raw, name="t")
    p = str(tmp_path / "t.nfs")
    assert s.save(p)["rows"] == len(raw)
    got = nf.open(p)
    assert_series_same(s, got)
    assert got.to_numpy().tolist() == ["b", "a", None, "b", "", "üñï", "a"]


def test_series_text_all_null(tmp_path):
    s = nf.from_numpy(np.array([None, None, None], dtype=object), name="t")
    p = str(tmp_path / "n.nfs")
    s.save(p)
    got = nf.open(p)
    assert_series_same(s, got)
    assert got.to_numpy().tolist() == [None, None, None]


def _rows_with_all_null_block(where):
    """6 rows in 3 blocks of 2; one block is entirely null."""
    values = ["a", "b", "c", "a"]
    if where == "start":
        return [None, None] + values
    if where == "middle":
        return values[:2] + [None, None] + values[2:]
    return values + [None, None]


@pytest.mark.parametrize("where", ["start", "middle", "end"])
def test_multiblock_text_dictionary_with_all_null_block(tmp_path, where):
    """An all-null block stores no dictionary; open and stream merge it."""
    df = pd.DataFrame({"d": _rows_with_all_null_block(where),
                       "x": np.arange(6, dtype=np.int32)})
    t = nf.from_pandas(df)
    p = str(tmp_path / f"t_{where}.nfs")
    nf.save(t, p, block_rows=2)
    expect = _rows_with_all_null_block(where)
    got = nf.open(p)
    assert got.column("d").to_numpy().tolist() == expect
    merged = nf.open_stream(p).read_all()
    assert merged.column("d").to_numpy().tolist() == expect
    with nf.open_stream(p) as st:
        blocks = [b.column("d").to_numpy().tolist() for b in st]
    assert [v for b in blocks for v in b] == expect


def _write_int64_dictionary_blocks(path, where):
    """Three blocks of an int64-dictionary TEXT column, one all null.

    The two value blocks use DIFFERENT dictionaries, so the reader has to
    remap codes as well as skip the dictionary-less all-null block.
    """
    a = nf.get_kernel().alias
    w = a["nfs_snapshot_writer_open"](path, "table", [
        {"name": "d", "logical": "text", "value_type": "int64",
         "code_type": "int32"}])
    full = [
        (np.array([10, 20], np.int64), np.array([0, 1], np.int32),
         np.array([True, True])),
        (np.array([20, 30], np.int64), np.array([0, 1], np.int32),
         np.array([True, True])),
    ]
    null = (np.array([], np.int64), np.array([0, 0], np.int32),
            np.array([False, False]))
    blocks = {"start": [null] + full,
              "middle": [full[0], null, full[1]],
              "end": full + [null]}[where]
    for vals, codes, validity in blocks:
        a["nfs_snapshot_writer_block"](w, [{
            "name": "d", "logical": "text", "physical": "dictionary",
            "value_type": "int64", "code_type": "int32",
            "values": codes, "validity": validity,
            "dictionary": {"values": vals}}])
    a["nfs_snapshot_writer_close"](w)


@pytest.mark.parametrize("where", ["start", "middle", "end"])
def test_multiblock_int64_dictionary_with_all_null_block(tmp_path, where):
    p = str(tmp_path / f"i64_{where}.nfs")
    _write_int64_dictionary_blocks(p, where)
    expect = {"start": [None, None, "10", "20", "20", "30"],
              "middle": ["10", "20", None, None, "20", "30"],
              "end": ["10", "20", "20", "30", None, None]}[where]
    assert nf.open(p).column("d").to_numpy().tolist() == expect
    merged = nf.open_stream(p).read_all()
    assert merged.column("d").to_numpy().tolist() == expect


def test_series_timestamp_roundtrip(tmp_path):
    df = pd.DataFrame({"ts": pd.to_datetime(
        ["2020-01-01 01:02:03.000004", "1970-01-01", None,
         "2262-04-11 23:47:16.854775"], format="mixed")})
    t = nf.from_pandas(df).column("ts")
    p = str(tmp_path / "ts.nfs")
    t.save(p)
    got = nf.open(p)
    assert_series_same(t, got)
    assert got.schema["unit"] == "us"
    assert got.dtype == "timestamp"


def test_series_empty(tmp_path):
    s = nf.from_numpy(np.array([], dtype=np.float64), name="e")
    p = str(tmp_path / "e.nfs")
    s.save(p)
    got = nf.open(p)
    assert_series_same(s, got)
    assert len(got) == 0


def test_table_mixed_roundtrip(tmp_path):
    t = nf.from_pandas(pd.DataFrame({
        "i32": np.array([1, -2, 3], dtype=np.int32),
        "i64": np.array([2 ** 40, -2 ** 40, 7], dtype=np.int64),
        "f32": np.array([1.5, np.nan, -2.5], dtype=np.float32),
        "f64": np.array([1.5, np.nan, -2.5], dtype=np.float64),
        "b": np.array([True, False, True]),
        "t": ["x", None, "ü"],
        "ts": pd.to_datetime(["2020-01-01", "2021-02-03", None]),
    }))
    p = str(tmp_path / "t.nfs")
    nf.save(t, p)
    got = nf.open(p)
    assert isinstance(got, nf.Table)
    assert_table_same(t, got)


def test_no_eight_column_limit(tmp_path):
    cols = {}
    for i in range(20):
        if i % 4 == 0:
            cols[f"c{i}"] = nf.from_numpy(np.arange(7, dtype=np.int32) + i,
                                         name=f"c{i}")
        elif i % 4 == 1:
            cols[f"c{i}"] = nf.from_numpy(np.linspace(0, 1, 7) + i,
                                         name=f"c{i}")
        elif i % 4 == 2:
            cols[f"c{i}"] = nf.from_numpy(
                np.array([f"v{j % 3}" for j in range(7)], dtype=object),
                name=f"c{i}")
        else:
            cols[f"c{i}"] = nf.from_numpy(
                np.array([j % 2 == 0 for j in range(7)]), name=f"c{i}")
    t = nf.Table(nf.get_kernel(), cols)
    p = str(tmp_path / "wide.nfs")
    nf.save(t, p)
    got = nf.open(p)
    assert len(got.names) == 20
    assert_table_same(t, got)


def test_block_rows_and_stream(tmp_path):
    t = nf.from_pandas(pd.DataFrame({
        "x": np.arange(1000, dtype=np.int32),
        "t": [f"k{i % 17}" for i in range(1000)],
    }))
    p = str(tmp_path / "stream.nfs")
    nf.save(t, p, block_rows=128, as_stream=True)
    st = nf.open(p)
    assert isinstance(st, nf.adapters.snapshot.NfsStream)
    assert st.nblocks == 8
    rows = 0
    for block in st:
        assert isinstance(block, nf.Table)
        rows += len(block)
    assert rows == 1000
    st.close()
    merged = nf.open_stream(p).read_all()
    assert_table_same(t, merged)
    with nf.open_stream(p) as st2:
        assert st2.plan()["nblocks"] == 8
        assert len(list(st2)) == 8
    st3 = nf.open(p, columns=["t"])
    assert st3.columns == ["t"]
    assert st3.read_block(0).names == ["t"]
    st3.close()
    with pytest.raises(ValueError, match="block sequence"):
        nf.open(p, rows=(0, 10))


def test_profiles_and_codecs(tmp_path):
    rng = np.random.default_rng(42)
    n = 20_000
    t = nf.from_pandas(pd.DataFrame({
        "x": rng.integers(-1000, 1000, n).astype(np.int32),
        "f": rng.standard_normal(n),
        "t": [f"key{i % 100}" for i in range(n)],
    }))
    base = None
    for profile, codecs in (("fast", None), ("compact", None),
                            ("compact", ["zstd"]), ("compact", ["lz4"]),
                            ("compact", ["zlib"])):
        p = str(tmp_path / f"{profile}_{codecs}.nfs")
        nf.save(t, p, profile=profile, codecs=codecs, page_bytes=4096)
        got = nf.open(p, mmap=False)
        assert_table_same(t, got)
        if base is None:
            base = os.path.getsize(p)
    # Compact must actually be smaller than fast on this data.
    fast = os.path.getsize(str(tmp_path / "fast_None.nfs"))
    compact = os.path.getsize(str(tmp_path / "compact_None.nfs"))
    assert compact < fast


def test_column_selection_and_row_range(tmp_path):
    t = nf.from_pandas(pd.DataFrame({
        "a": np.arange(50, dtype=np.int32),
        "b": np.arange(50, dtype=np.float64) * 0.5,
        "c": [f"s{i}" for i in range(50)],
    }))
    p = str(tmp_path / "t.nfs")
    nf.save(t, p, page_rows=7)
    got = nf.open(p, columns=["c", "a"], rows=(5, 33))
    assert got.names == ["c", "a"]
    assert got.column("a").to_numpy().tolist() == list(range(5, 33))
    assert got.column("c").to_numpy().tolist() == [f"s{i}" for i in range(5, 33)]


def test_array_roundtrip(tmp_path):
    for arr in (np.arange(10, dtype=np.int32),
                np.arange(24, dtype=np.float32).reshape(2, 3, 4),
                np.arange(12, dtype=np.int64).reshape(3, 4),
                np.array([True, False, True])):
        p = str(tmp_path / "a.nfs")
        nf.save(arr, p)
        got = nf.open(p)
        assert got.shape == arr.shape
        assert got.dtype == arr.dtype
        assert np.array_equal(got, arr)
        # Zero-copy arrays keep the file mapped on Windows; release before
        # overwriting the same path.
        del got


def test_chain_to_nfs(tmp_path):
    t = nf.from_pandas(pd.DataFrame({
        "g": ["a", "b", "a", "b", "a"],
        "x": np.array([1, 2, 3, 4, 5], dtype=np.int32),
    }))
    q = nf.app().query(t).group("g", {"x": ("sum", "count")})
    p = str(tmp_path / "chain.nfs")
    stats = q.to_nfs(p, block_rows=1)
    assert stats["blocks"] == 2
    st = nf.open_stream(p)
    assert [len(b) for b in st] == [1, 1]
    st.close()
    got = nf.open(p)
    assert isinstance(got, nf.adapters.snapshot.NfsStream)
    merged = got.read_all()
    assert sorted(merged.column("g").to_numpy().tolist()) == ["a", "b"]


def test_app_open_stream_reads_a_block_sequence(tmp_path):
    """App.open_stream is the read side of Chain.to_nfs on the app's kernel."""
    t = nf.from_pandas(pd.DataFrame({
        "k": [f"r{i % 5}" for i in range(20)],
        "x": np.arange(20, dtype=np.int32),
    }))
    p = str(tmp_path / "app_stream.nfs")
    nf.save(t, p, block_rows=6, as_stream=True)
    app = nf.app()
    with app.open_stream(p) as st:
        assert st.plan()["nblocks"] == 4
        xs = [b.column("x").to_numpy().tolist() for b in st]
    assert [v for block in xs for v in block] == list(range(20))
    # The same functional path through a Chain written by to_nfs.
    q = app.query(t).filter(app.c("x") >= 10)
    p2 = str(tmp_path / "app_chain.nfs")
    q.to_nfs(p2, block_rows=5)
    with app.open_stream(p2) as st2:
        out = st2.read_all()
    assert sorted(out.column("x").to_numpy().tolist()) == list(range(10, 20))


def test_table_and_series_open_methods(tmp_path):
    s = nf.from_numpy(np.arange(5, dtype=np.int32), name="x")
    ps = str(tmp_path / "s.nfs")
    s.save(ps)
    assert isinstance(nf.Series.open(ps), nf.Series)
    t = nf.from_numpy(np.arange(6, dtype=np.float64).reshape(2, 3),
                     names=list("abc"))
    pt = str(tmp_path / "t.nfs")
    t.save(pt)
    assert isinstance(nf.Table.open(pt), nf.Table)
    with pytest.raises(ValueError, match="not a Table"):
        nf.Table.open(ps)
    with pytest.raises(ValueError, match="not a Series"):
        nf.Series.open(pt)


def test_overwrite_and_metadata(tmp_path):
    s = nf.from_numpy(np.arange(3, dtype=np.int32), name="x")
    p = str(tmp_path / "s.nfs")
    nf.save(s, p, metadata={"run": "a"})
    with pytest.raises(ValueError, match="already exists"):
        nf.save(s, p, overwrite=False)
    nf.save(s, p, metadata={"run": "b"})
    h = nf.get_kernel().alias["nfs_snapshot_open"](p)
    info = nf.get_kernel().alias["nfs_snapshot_info"](h)
    assert info["metadata"]["user"] == {"run": "b"}
    nf.get_kernel().alias["nfs_snapshot_close"](h)


def test_parquet_oracle(tmp_path):
    """The same Table through Parquet and NFS v1 must agree column by column."""
    rng = np.random.default_rng(42)
    n = 5000
    df = pd.DataFrame({
        "i": rng.integers(-(2 ** 31), 2 ** 31 - 1, n, dtype=np.int64),
        "f": rng.standard_normal(n),
        "t": [f"k{i % 37}" for i in range(n)],
        "b": rng.integers(0, 2, n).astype(bool),
    })
    df.loc[3, "i"] = None
    df.loc[7, "f"] = None
    df.loc[11, "t"] = None
    pq = str(tmp_path / "t.parquet")
    df.to_parquet(pq, index=False)
    from_pq = nf.from_parquet(pq)
    p = str(tmp_path / "t.nfs")
    nf.save(from_pq, p)
    got = nf.open(p)
    assert_table_same(from_pq, got)


def test_timestamp_unit_conversion_and_overflow(tmp_path):
    """A non-us timestamp unit converts exactly or is refused by name."""
    a = nf.get_kernel().alias
    lim = (2 ** 63 - 1) // 1_000_000
    rec = {"name": "ts", "logical": "timestamp",
           "values": np.array([1, -1, lim, -lim], np.int64), "unit": "s"}
    p = str(tmp_path / "ok.nfs")
    a["nfs_snapshot_write"](p, "series", [rec], profile="fast")
    got = nf.open(p)
    assert got._values.tolist() == [1_000_000, -1_000_000,
                                   lim * 1_000_000, -lim * 1_000_000]
    p2 = str(tmp_path / "over.nfs")
    a["nfs_snapshot_write"](p2, "series", [
        dict(rec, values=np.array([lim + 1], np.int64))], profile="fast")
    with pytest.raises(ValueError, match="overflows int64 microseconds"):
        nf.open(p2)
    p3 = str(tmp_path / "ns.nfs")
    a["nfs_snapshot_write"](p3, "series", [
        dict(rec, values=np.array([1001], np.int64), unit="ns")],
        profile="fast")
    with pytest.raises(ValueError, match="not a whole microsecond"):
        nf.open(p3)


def test_save_refuses_foreign_object(tmp_path):
    with pytest.raises(ValueError, match="expected Series, Table"):
        nf.save({"a": 1}, str(tmp_path / "x.nfs"))


def test_open_refuses_non_nfs(tmp_path):
    p = str(tmp_path / "plain.bin")
    with open(p, "wb") as fh:
        fh.write(b"not a snapshot")
    with pytest.raises(ValueError, match="smaller than|magic|incomplete"):
        nf.open(p)


def test_two_series_same_name_different_files(tmp_path):
    a = nf.from_numpy(np.array([1, 2], dtype=np.int32), name="same")
    b = nf.from_numpy(np.array([3.5, 4.5]), name="same")
    pa_, pb = str(tmp_path / "a.nfs"), str(tmp_path / "b.nfs")
    a.save(pa_)
    b.save(pb)
    assert nf.open(pa_).dtype == "int32"
    assert nf.open(pb).dtype == "float64"
