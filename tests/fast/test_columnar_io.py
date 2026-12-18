# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""ColumnarIO regression suite: Parquet/CSV -> Table (fast).

Contract: `_specs/numfast/S14_B2_COLUMNAR_IO_CONTRACT.md`. The oracle is
pandas/pyarrow (an I/O format is defined by the ecosystem's reader, unlike a
compute op, where NumFast's own semantics are the definition).

Covered:
  1. ROUND-TRIP every lane (int32/int64/bool/float32/float64/text) with nulls,
     against the pandas/Arrow oracle.
  2. NULL vs VALUE: a null and a genuine 0/0.0/False/"" share the value slot
     and differ only in the validity mask; an Arrow NaN is a VALUE.
  3. EDGE CASES: empty file, single row, dictionary-encoded text, multi row
     group, a large file read row-group by row-group.
  4. PROJECTION and the absent-vs-null boundary.
  5. EXACTNESS: int32/int64 lane selection, uint64 beyond int64 REFUSED.
  6. REFUSALS: temporal (until the datetime block), binary, decimal, nested,
     corrupt file, missing path, malformed CSV cells/records/headers.
  7. PROVENANCE: whole-file SHA-256 against hashlib, row groups, CSV lines.
  8. OWNERSHIP: two reads of one path are independent memory.
  9. INTEGRATION: the returned Table is a real Table - chain verbs run on it.
 10. REAL WORLD: the ClickBench hits_1m.parquet projection matches pandas.
"""
from __future__ import annotations

import hashlib
import pathlib as _pl

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import numfast as nf


# ------------------------------------------------------------------ helpers

def _write_parquet(path, columns: dict, row_group_size=None) -> str:
    pq.write_table(pa.table(columns), str(path), row_group_size=row_group_size)
    return str(path)


def _write_csv(path, text: str) -> str:
    _pl.Path(path).write_text(text, encoding="utf-8")
    return str(path)


def _state(s):
    """Series -> (values with nulls filled by 0, validity) via the Arrow exit.

    `to_numpy()` applies the logical null contract (None / NaN), which would
    hide the stored value slot; `to_arrow` keeps the null marker, so the mask
    and the raw 0 under it are both observable.
    """
    arr = nf.to_arrow(s)
    if s.dtype in ("int32", "int64"):
        values = arr.fill_null(0).to_numpy(zero_copy_only=False)
    elif s.dtype == "bool":
        values = arr.fill_null(False).to_numpy(zero_copy_only=False)
    elif s.dtype in ("float32", "float64"):
        values = arr.fill_null(0.0).to_numpy(zero_copy_only=False)
    else:
        values = None
    return values, np.asarray(arr.is_valid().to_numpy(zero_copy_only=False),
                              dtype=bool)


def _assert_int_col(s, pairs, dtype):
    """Oracle: [(value or None)] -> exact values, validity and lane."""
    exp = np.array([0 if v is None else v for v in pairs], dtype=dtype)
    exp_valid = np.array([v is not None for v in pairs], dtype=bool)
    got, got_valid = _state(s)
    assert s.dtype == str(np.dtype(dtype))
    np.testing.assert_array_equal(got, exp)
    np.testing.assert_array_equal(got_valid, exp_valid)


def _assert_text_col(s, pairs):
    assert s.dtype == "text"
    back = nf.to_arrow(s).to_pylist()
    assert back == pairs


def _sha256(path) -> str:
    return hashlib.sha256(_pl.Path(path).read_bytes()).hexdigest()


# ------------------------------------------------- 1. parquet lane round-trip

def test_parquet_roundtrip_every_lane_matches_the_oracle(tmp_path):
    data = {
        "i32": [1, -7, None, 2 ** 31 - 1],
        "i64": [2 ** 40, 2, None, -(2 ** 40)],
        "b":   [True, None, False, True],
        "f32": [1.5, None, -0.25, 3.0],
        "f64": [1.1, 2.2, None, 0.0],
        "s":   ["a", None, "ccc", ""],
    }
    p = _write_parquet(tmp_path / "all.parquet", {
        "i32": pa.array(data["i32"], pa.int32()),
        "i64": pa.array(data["i64"], pa.int64()),
        "b":   pa.array(data["b"], pa.bool_()),
        "f32": pa.array(data["f32"], pa.float32()),
        "f64": pa.array(data["f64"], pa.float64()),
        "s":   pa.array(data["s"], pa.string()),
    }, row_group_size=2)

    t = nf.from_parquet(p)
    assert t.names == ["i32", "i64", "b", "f32", "f64", "s"]
    assert len(t) == 4
    _assert_int_col(t.column("i32"), data["i32"], np.int32)
    _assert_int_col(t.column("i64"), data["i64"], np.int64)
    got, valid = _state(t.column("b"))
    assert got.tolist() == [True, False, False, True]
    assert valid.tolist() == [True, False, True, True]
    f32, f32_valid = _state(t.column("f32"))
    np.testing.assert_array_equal(f32_valid, [True, False, True, True])
    np.testing.assert_allclose(f32[[0, 2, 3]], [1.5, -0.25, 3.0])
    f64, f64_valid = _state(t.column("f64"))
    np.testing.assert_array_equal(f64_valid, [True, True, False, True])
    assert f64[0] == 1.1 and f64[3] == 0.0
    _assert_text_col(t.column("s"), data["s"])

    # the same values through pandas, dtype aside
    pdf = t.to_pandas()
    assert pdf["i32"].tolist()[:2] == [1, -7] and pd.isna(pdf["i32"][2])
    assert pdf["s"].tolist()[0] == "a" and pd.isna(pdf["s"].tolist()[1])


# --------------------------------------------- 2. nulls are never values

@pytest.mark.parametrize("lane,arrow_type,zero,null_dtype", [
    ("int", pa.int32(), 0, np.int32),
    ("float", pa.float64(), 0.0, np.float64),
    ("bool", pa.bool_(), False, np.bool_),
])
def test_null_and_a_genuine_zero_differ_only_by_the_mask(tmp_path, lane, arrow_type,
                                                        zero, null_dtype):
    p = _write_parquet(tmp_path / f"{lane}.parquet",
                       {"k": pa.array([zero, None, zero], arrow_type)})
    s = nf.from_parquet(p).column("k")
    values, valid = _state(s)
    assert values[0] == values[1] == values[2] == zero   # same value slot
    assert valid.tolist() == [True, False, True]          # only the mask differs
    assert s.to_pandas().isna().tolist() == [False, True, False]


def test_null_text_is_not_the_empty_string(tmp_path):
    p = _write_parquet(tmp_path / "s.parquet",
                       {"s": pa.array(["", None, ""], pa.string())})
    s = nf.from_parquet(p).column("s")
    _values, valid = _state(s)
    assert valid.tolist() == [True, False, True]
    back = s.to_pandas().tolist()
    assert back[0] == "" and pd.isna(back[1]) and back[2] == ""


def test_arrow_nan_is_a_value_not_a_null(tmp_path):
    p = _write_parquet(tmp_path / "nan.parquet",
                       {"f": pa.array([1.0, None, np.nan], pa.float64())})
    s = nf.from_parquet(p).column("f")
    values, valid = _state(s)
    assert valid.tolist() == [True, False, True]     # NaN stays VALID
    assert np.isnan(values[2])


def test_all_null_column_is_all_invalid(tmp_path):
    p = _write_parquet(tmp_path / "an.parquet",
                       {"k": pa.array([None, None, None], pa.int32())})
    s = nf.from_parquet(p).column("k")
    _values, valid = _state(s)
    assert valid.tolist() == [False, False, False]


# ------------------------------------ 3. encoding, row groups, edge shapes

def test_dictionary_encoded_text_reads_as_text(tmp_path):
    p = str(tmp_path / "d.parquet")
    # write with dictionary encoding forced, verify it really is encoded
    pq.write_table(pa.table({"s": pa.array(["x", "y", "x", None, "y", "x"])}), p,
                   use_dictionary=True)
    on_disk = pq.ParquetFile(p)
    enc = on_disk.metadata.row_group(0).column(0).encodings
    assert any("DICTIONARY" in str(e).upper() for e in enc)
    s = nf.from_parquet(p).column("s")
    _assert_text_col(s, ["x", "y", "x", None, "y", "x"])


def test_multi_row_group_reads_align_and_record_every_slice(tmp_path):
    pairs = [1, 2, None, 4, 5, None, 7, 8, 9, 10]
    p = _write_parquet(tmp_path / "rg.parquet",
                       {"k": pa.array(pairs, pa.int32()),
                        "v": pa.array(range(10), pa.int64())},
                       row_group_size=3)
    t = nf.from_parquet(p)
    _assert_int_col(t.column("k"), pairs, np.int32)
    slices = t.provenance["columns"]["k"]["slices"]
    assert [s["rows"] for s in slices] == [3, 3, 3, 1]
    assert [s["row_start"] for s in slices] == [0, 3, 6, 9]


def test_empty_parquet_file_keeps_the_schema(tmp_path):
    p = _write_parquet(tmp_path / "e.parquet", {
        "i": pa.array([], pa.int32()),
        "s": pa.array([], pa.string()),
        "f": pa.array([], pa.float64()),
        "b": pa.array([], pa.bool_()),
    })
    t = nf.from_parquet(p)
    assert t.names == ["i", "s", "f", "b"] and len(t) == 0
    for name in t.names:
        assert len(t.column(name)) == 0
    assert t.provenance["row_count"] == 0


def test_single_row_single_column(tmp_path):
    p = _write_parquet(tmp_path / "one.parquet",
                       {"only": pa.array([12345], pa.int32())})
    t = nf.from_parquet(p)
    assert t.names == ["only"]
    assert t.column("only").to_numpy().tolist() == [12345]


def test_large_file_is_read_row_group_by_row_group(tmp_path):
    """120k rows x 3 lanes, 12 row groups: every value must survive the chunking."""
    n = 120_000
    rng = np.random.default_rng(42)
    i32 = rng.integers(-(2 ** 31), 2 ** 31 - 1, n, dtype=np.int64)
    i32[[3, 50_000, n - 1]] = -(2 ** 31)
    i32_arrow = pa.array(i32.tolist(), pa.int32())
    f64 = rng.standard_normal(n)
    text = pa.array([f"t{v % 977}" for v in rng.integers(0, 977, n)])
    p = _write_parquet(tmp_path / "big.parquet",
                       {"i": i32_arrow, "f": pa.array(f64), "s": text},
                       row_group_size=10_000)
    t = nf.from_parquet(p)
    assert len(t) == n
    got_i, valid_i = _state(t.column("i"))
    np.testing.assert_array_equal(got_i, i32_arrow.to_numpy())
    assert valid_i.all()
    got_f, valid_f = _state(t.column("f"))
    np.testing.assert_array_equal(got_f, f64)
    assert valid_f.all()
    assert t.column("s").to_pandas().tolist() == text.to_pylist()
    assert len(t.provenance["columns"]["i"]["slices"]) == 12


# ---------------------------------------------- 4. projection, absent vs null

def test_projection_subset_order_and_absent_vs_null(tmp_path):
    p = _write_parquet(tmp_path / "p.parquet", {
        "a": pa.array([1, 2], pa.int32()),
        "b": pa.array([None, None], pa.int32()),
        "c": pa.array(["x", "y"]),
    })
    t = nf.from_parquet(p, columns=["c", "b"])
    assert t.names == ["c", "b"]
    # present-but-null is DATA
    _values, valid = _state(t.column("b"))
    assert valid.tolist() == [False, False]
    # absent refuses, naming the file's columns
    with pytest.raises(ValueError) as e:
        nf.from_parquet(p, columns=["zzz"])
    assert "zzz" in str(e.value) and "['a', 'b', 'c']" in str(e.value)
    assert "Fix:" in str(e.value)


@pytest.mark.parametrize("columns", [[], ["a", "a"]])
def test_bad_projection_refuses(tmp_path, columns):
    p = _write_parquet(tmp_path / "p.parquet", {"a": pa.array([1], pa.int32())})
    with pytest.raises(ValueError) as e:
        nf.from_parquet(p, columns=columns)
    assert "Fix:" in str(e.value)


# ----------------------------------------------------- 5. exactness, refusals

def test_integer_lane_is_int32_when_every_value_fits_else_int64(tmp_path):
    fits = _write_parquet(tmp_path / "fits.parquet",
                          {"k": pa.array([0, 2 ** 31 - 1, -(2 ** 31)], pa.int64())})
    assert nf.from_parquet(fits).column("k").dtype == "int32"
    wide = _write_parquet(tmp_path / "wide.parquet",
                          {"k": pa.array([0, 2 ** 31], pa.int64())})
    s = nf.from_parquet(wide).column("k")
    assert s.dtype == "int64"
    assert s.to_numpy().tolist() == [0, 2 ** 31]


def test_uint64_beyond_int64_refuses(tmp_path):
    p = _write_parquet(tmp_path / "u.parquet",
                       {"k": pa.array([2 ** 63 + 5], pa.uint64())})
    with pytest.raises(ValueError) as e:
        nf.from_parquet(p)
    msg = str(e.value)
    assert str(2 ** 63 + 5) in msg and "Fix:" in msg


@pytest.mark.parametrize("arrow_type,value,cause_word", [
    (pa.date32(), 1, "instant"),
    (pa.duration("s"), 1, "instant"),
    (pa.binary(), b"ab", "binary"),
    (pa.decimal128(10, 2), 1, "decimal"),
    (pa.list_(pa.int32()), [1, 2], "nested"),
])
def test_unsupported_arrow_types_refuse_by_name(tmp_path, arrow_type, value,
                                               cause_word):
    p = _write_parquet(tmp_path / "t.parquet", {"c": pa.array([value], arrow_type)})
    with pytest.raises(ValueError) as e:
        nf.from_parquet(p)
    msg = str(e.value)
    assert "column 'c'" in msg and "Fix:" in msg and cause_word in msg


def test_float_parquet_column_is_a_float_lane_not_an_int(tmp_path):
    p = _write_parquet(tmp_path / "f.parquet",
                       {"f": pa.array([1.5, 2.5], pa.float64())})
    s = nf.from_parquet(p).column("f")
    assert s.dtype == "float64"
    assert s.to_numpy().tolist() == [1.5, 2.5]


def test_missing_path_and_directory_refuse(tmp_path):
    with pytest.raises(FileNotFoundError) as e:
        nf.from_parquet(tmp_path / "nope.parquet")
    assert "Fix:" in str(e.value)
    with pytest.raises(ValueError) as e:
        nf.from_parquet(tmp_path)
    assert "directory" in str(e.value)


def test_corrupt_parquet_refuses_with_a_fix(tmp_path):
    bad = tmp_path / "bad.parquet"
    bad.write_bytes(b"this is not a parquet file at all")
    with pytest.raises(ValueError) as e:
        nf.from_parquet(bad)
    assert "Fix:" in str(e.value)


# --------------------------------------------------------------- 6. provenance

def test_parquet_provenance_sha_rowcount_dtype_and_ownership(tmp_path):
    p = _write_parquet(tmp_path / "prov.parquet",
                       {"k": pa.array([1, None, 3], pa.int32()),
                        "s": pa.array(["a", "b", "c"])})
    t = nf.from_parquet(p)
    prov = t.provenance
    assert prov["format"] == "parquet"
    assert prov["sha256"] == _sha256(p)          # independent hashlib
    assert prov["row_count"] == 3 and prov["column_count"] == 2
    assert prov["columns"]["k"]["dtype"] == "int32"
    assert prov["columns"]["k"]["nulls"] == 1
    assert prov["columns"]["s"]["dtype"] == "text"
    # two reads are independent memory
    t2 = nf.from_parquet(p)
    a1 = t.column("k").to_numpy()
    a2 = t2.column("k").to_numpy()
    assert not np.shares_memory(a1, a2)
    a1[0] = 99
    assert a2[0] == 1


# ---------------------------------------------------------------- 7. CSV matrix

def test_csv_strict_inference_and_na_tokens(tmp_path):
    p = _write_csv(tmp_path / "a.csv", "a,b\n1,10\nNA,20\n3,\n")
    t = nf.from_csv(p)
    _assert_int_col(t.column("a"), [1, None, 3], np.int32)
    _assert_int_col(t.column("b"), [10, 20, None], np.int32)
    assert t.column("a").dtype == "int32"


def test_csv_all_na_column_is_null_dtype_source(tmp_path):
    # a bare empty line is SKIPPED (blank-line caveat); a quoted "" is a field
    p = _write_csv(tmp_path / "n.csv", 'a\nNA\n""\n')
    t = nf.from_csv(p)
    _values, valid = _state(t.column("a"))
    assert valid.tolist() == [False, False]
    assert t.provenance["columns"]["a"]["source_dtype"] == "null"


def test_csv_non_integer_cell_refuses_naming_column_and_row(tmp_path):
    p = _write_csv(tmp_path / "b.csv", "a\n1\n2.5\n")
    with pytest.raises(ValueError) as e:
        nf.from_csv(p)
    msg = str(e.value)
    assert "column 'a'" in msg and "row 1" in msg and "2.5" in msg
    assert "Fix:" in msg


def test_csv_schema_lanes(tmp_path):
    p = _write_csv(tmp_path / "s.csv",
                   "i32,i64,b,f,t\n1,4294967296,true,1.5,x\n"
                   "NA,NA,false,NA,\n-2,-3,true,-0.25,y\n")
    t = nf.from_csv(p, schema={"i32": "int32", "i64": "int64", "b": "bool",
                               "f": "float64", "t": "text"})
    _assert_int_col(t.column("i32"), [1, None, -2], np.int32)
    _assert_int_col(t.column("i64"), [4294967296, None, -3], np.int64)
    got_b, valid_b = _state(t.column("b"))
    assert got_b.tolist() == [True, False, True]
    assert valid_b.tolist() == [True, True, True]
    got_f, valid_f = _state(t.column("f"))
    assert valid_f.tolist() == [True, False, True]
    assert got_f[[0, 2]].tolist() == [1.5, -0.25]
    _assert_text_col(t.column("t"), ["x", None, "y"])


@pytest.mark.parametrize("schema,needle", [
    ({"a": "float32"}, "float32"),
    ({"a": "int8"}, "int8"),
    ({"zz": "text"}, "zz"),
])
def test_csv_bad_schema_refuses(tmp_path, schema, needle):
    p = _write_csv(tmp_path / "c.csv", "a\n1\n")
    with pytest.raises(ValueError) as e:
        nf.from_csv(p, schema=schema)
    assert needle in str(e.value) and "Fix:" in str(e.value)


def test_csv_bool_parses_only_true_false(tmp_path):
    p = _write_csv(tmp_path / "b.csv", "b\nyes\n")
    with pytest.raises(ValueError) as e:
        nf.from_csv(p, schema={"b": "bool"})
    assert "bool" in str(e.value) and "Fix:" in str(e.value)


def test_csv_header_is_required_and_unique(tmp_path):
    empty = _write_csv(tmp_path / "e.csv", "")
    with pytest.raises(ValueError) as e:
        nf.from_csv(empty)
    assert "header" in str(e.value).lower()
    dup = _write_csv(tmp_path / "d.csv", "a,a\n1,2\n")
    with pytest.raises(ValueError) as e:
        nf.from_csv(dup)
    assert "more than once" in str(e.value)


def test_csv_short_record_refuses(tmp_path):
    p = _write_csv(tmp_path / "s.csv", "a,b\n1\n")
    with pytest.raises(ValueError) as e:
        nf.from_csv(p)
    assert "field" in str(e.value) and "Fix:" in str(e.value)


def test_csv_blank_lines_are_skipped_and_counted(tmp_path):
    p = _write_csv(tmp_path / "bl.csv", "a\n1\n\n2\n\n")
    t = nf.from_csv(p)
    assert t.column("a").to_numpy().tolist() == [1, 2]
    assert t.provenance["blank_lines_skipped"] == 2


def test_csv_quoted_field_with_comma(tmp_path):
    p = _write_csv(tmp_path / "q.csv", 't\n"a,b"\nc\n')
    t = nf.from_csv(p, schema={"t": "text"})
    assert t.column("t").to_pandas().tolist() == ["a,b", "c"]


def test_csv_empty_data_keeps_columns(tmp_path):
    p = _write_csv(tmp_path / "h.csv", "a,b\n")
    t = nf.from_csv(p)
    assert t.names == ["a", "b"] and len(t) == 0


def test_csv_projection_and_provenance(tmp_path):
    p = _write_csv(tmp_path / "p.csv", "a,b\n1,x\n2,y\n")
    t = nf.from_csv(p, columns=["b"], schema={"b": "text"})
    assert t.names == ["b"]
    prov = t.provenance
    assert prov["format"] == "csv" and prov["sha256"] == _sha256(p)
    rec = prov["columns"]["b"]["slices"][0]
    assert rec["kind"] == "csv_records" and rec["rows"] == 2
    assert rec["first_line"] == 2 and rec["last_line"] == 3


def test_csv_non_utf8_refuses(tmp_path):
    p = tmp_path / "latin1.csv"
    p.write_bytes("a\né\n".encode("latin-1"))
    with pytest.raises(ValueError) as e:
        nf.from_csv(p)
    assert "UTF-8" in str(e.value) and "Fix:" in str(e.value)


@pytest.mark.parametrize("cell,schema,needle", [
    ("2147483648", None, "int32"),                     # inference overflow
    ("9223372036854775808", {"a": "int64"}, "int64"),  # widest lane overflow
    ("1e999", {"a": "float64"}, "1e999"),              # no silent inf
])
def test_csv_out_of_lane_values_refuse(tmp_path, cell, schema, needle):
    p = _write_csv(tmp_path / "o.csv", f"a\n{cell}\n")
    with pytest.raises(ValueError) as e:
        nf.from_csv(p, schema=schema)
    msg = str(e.value)
    assert needle in msg and "Fix:" in msg


def test_parquet_large_string_reads_as_text(tmp_path):
    p = _write_parquet(tmp_path / "ls.parquet",
                       {"s": pa.array(["a", None, "ü"], pa.large_string())})
    _assert_text_col(nf.from_parquet(p).column("s"), ["a", None, "ü"])


# ------------------------------------------------------- 8. engine integration

def test_read_table_is_a_real_table_for_chain_verbs(tmp_path):
    p = _write_parquet(tmp_path / "q.parquet", {
        "region": pa.array(["emea", "apac", "emea", "amer"]),
        "revenue": pa.array([120.0, 80.0, 240.5, 60.0], pa.float64()),
    })
    t = nf.from_parquet(p)
    app = nf.app()
    got = (t.query()
           .filter(app.c("revenue").gt(70.0))
           .group("region", {"revenue": ("sum",)})
           .sort("revenue.sum", desc=True)
           .compile()
           .to_pandas())
    assert got["region"].tolist() == ["emea", "apac"]
    assert got["revenue.sum"].tolist() == [360.5, 80.0]


def test_read_text_column_supports_text_expressions(tmp_path):
    p = _write_parquet(tmp_path / "t.parquet",
                       {"k": pa.array(["google.com", "x", None, "googler"])})
    t = nf.from_parquet(p)
    app = nf.app()
    out = t.query().filter(app.c("k").str_contains("google")).compile()
    assert out.column("k").to_pandas().tolist() == ["google.com", "googler"]


def test_columnar_io_contract_data_is_internally_consistent():
    contract = nf.get_kernel().alias["columnar_io_contract"]()
    assert contract["logical_lanes"] == [
        "int32", "int64", "bool", "float32", "float64", "text", "timestamp"]
    assert contract["access"].startswith("read-only")
    assert "validity" in contract["null_representation"]


# ------------------------------------------------ 9. real-world file (HITS)

HITS = _pl.Path("C:/App/competitions/ClickBench/data/hits_1m.parquet")


@pytest.mark.skipif(not HITS.exists(), reason="ClickBench hits_1m.parquet absent")
def test_real_clickbench_file_projection_matches_pandas():
    """A 112 MB, 9-row-group, ~1M-row production file, 4 lanes at once."""
    cols = ["WatchID", "Title", "UserID", "FlashMinor2", "EventTime"]
    t = nf.from_parquet(str(HITS), columns=cols)
    oracle = pd.read_parquet(HITS, columns=cols)
    assert len(t) == len(oracle) == 999_978
    for c in cols:
        s = t.column(c)
        if s.dtype == "timestamp":
            # S14 Block 3: a temporal column is a timestamp lane now, read in
            # the file's own unit and compared at datetime64[us] precision.
            assert nf.to_arrow(s).type == pa.timestamp("us")
            np.testing.assert_array_equal(
                s.to_numpy(), oracle[c].to_numpy().astype("datetime64[us]"),
                err_msg=c)
            continue
        if s.dtype == "text":
            got = nf.to_arrow(s).to_pylist()
            want = [None if pd.isna(v) else v for v in oracle[c].tolist()]
            assert got == want, c
        else:
            arr = nf.to_arrow(s)
            np.testing.assert_array_equal(
                arr.fill_null(0).to_numpy(zero_copy_only=False),
                np.nan_to_num(oracle[c].to_numpy(), nan=0.0), err_msg=c)
            np.testing.assert_array_equal(
                arr.is_null().to_numpy(zero_copy_only=False),
                oracle[c].isna().to_numpy(), err_msg=c)
    # date/time/duration still have no instant and are refused by name
    assert t.column("EventTime").dtype == "timestamp"


# ---------------------------------------- 11. timestamp: a NULL slot is not data
#
# A Parquet file cannot carry garbage under a NULL (the format stores only
# defined values), but the Arrow array the decoder hands to the sink CAN:
# null slots are uninitialised buffer bytes. So the range check is pinned
# directly on the sink, with crafted arrays whose null slots hold exactly the
# garbage that used to raise.

import importlib as _il
import importlib.util as _ilu
import sys as _sys

_COLUMNAR = _pl.Path(__file__).resolve().parents[2] / "src" / "Storage" / "ColumnarIO"
_spec = _ilu.spec_from_file_location(
    "columnar_io_lib", _COLUMNAR / "_lib" / "__init__.py",
    submodule_search_locations=[str(_COLUMNAR / "_lib")])
_pkg = _ilu.module_from_spec(_spec)
_sys.modules["columnar_io_lib"] = _pkg
_spec.loader.exec_module(_pkg)
_pr = _il.import_module("columnar_io_lib.parquet_reader")

_INT64_MAX = 2 ** 63 - 1


def _timestamp_array(unit, raw, valid):
    """Arrow timestamp[unit] with EXACT raw slots and a validity bitmap.

    The raw content of a NULL slot is arbitrary on purpose: Arrow makes no
    promise about it, so a reader must never treat it as a value.
    """
    raw = np.asarray(raw, dtype=np.int64)
    valid = np.asarray(valid, dtype=bool)
    bits = np.packbits(valid, bitorder="little")
    return pa.Array.from_buffers(
        pa.timestamp(unit), len(raw),
        [pa.py_buffer(bits.tobytes()), pa.py_buffer(raw.tobytes())],
        null_count=int(len(raw) - np.count_nonzero(valid)))


def _timestamp_sink(unit, rows):
    return _pr._TimestampSink("t", pa.timestamp(unit), rows, "mem.parquet")


@pytest.mark.parametrize("unit,factor", [("s", 1_000_000), ("ms", 1_000)])
def test_timestamp_sink_null_slots_are_not_range_checked(unit, factor):
    """Garbage under a NULL must not raise; only valid slots are data."""
    sink = _timestamp_sink(unit, 4)
    sink.feed(_timestamp_array(unit, [1, _INT64_MAX, -2 ** 63, 2],
                               [True, False, False, True]), 0)
    values, validity, dtype = sink.finish()
    assert dtype == "timestamp"
    assert validity.tolist() == [True, False, False, True]
    assert values.tolist() == [1 * factor, 0, 0, 2 * factor]


def test_timestamp_sink_range_boundaries_are_exact():
    """The largest and smallest representable microsecond values pass."""
    lim = _INT64_MAX // 1_000_000
    sink = _timestamp_sink("s", 2)
    sink.feed(_timestamp_array("s", [-lim, lim], [True, True]), 0)
    values, validity, _ = sink.finish()
    assert validity.tolist() == [True, True]
    assert values.tolist() == [-lim * 1_000_000, lim * 1_000_000]


@pytest.mark.parametrize("unit,factor", [("s", 1_000_000), ("ms", 1_000)])
def test_timestamp_sink_valid_out_of_range_still_refuses(unit, factor):
    """A VALID value past the boundary keeps the named error."""
    bad = _INT64_MAX // factor + 1
    sink = _timestamp_sink(unit, 1)
    with pytest.raises(ValueError, match="int64 microsecond range"):
        sink.feed(_timestamp_array(unit, [bad], [True]), 0)


def test_timestamp_sink_mixed_nullable_and_non_nullable():
    """An all-valid chunk (no validity buffer) then a nullable one: the
    range check must respect each chunk's own validity, not the sink's."""
    sink = _timestamp_sink("s", 4)
    sink.feed(_timestamp_array("s", [10, 20], [True, True]), 0)
    sink.feed(_timestamp_array("s", [_INT64_MAX, 40], [False, True]), 2)
    values, validity, _ = sink.finish()
    assert validity.tolist() == [True, True, False, True]
    assert values.tolist() == [10_000_000, 20_000_000, 0, 40_000_000]


def test_timestamp_sink_ns_null_garbage_is_ignored():
    """The ns whole-microsecond check already masks NULLs; keep it pinned."""
    sink = _timestamp_sink("ns", 3)
    sink.feed(_timestamp_array("ns", [1_001_000, 1, 2_000_000],
                               [True, False, True]), 0)
    values, validity, _ = sink.finish()
    assert validity.tolist() == [True, False, True]
    assert values.tolist() == [1001, 0, 2000]


def test_timestamp_sink_ns_valid_sub_microsecond_refuses():
    sink = _timestamp_sink("ns", 1)
    with pytest.raises(ValueError, match="not a whole microsecond"):
        sink.feed(_timestamp_array("ns", [1001], [True]), 0)


def test_parquet_timestamp_nulls_and_range_through_the_real_reader(tmp_path):
    """Integration: the same rules through from_parquet on a real file."""
    lim = _INT64_MAX // 1_000_000
    p = _write_parquet(tmp_path / "t.parquet", {
        "ok": pa.array([1, None, lim], pa.timestamp("s")),
    })
    got = nf.to_arrow(nf.from_parquet(p).column("ok"))
    assert got.is_valid().to_pylist() == [True, False, True]
    assert got.fill_null(0).cast(pa.int64()).to_pylist() == [
        1_000_000, 0, lim * 1_000_000]
    bad = _write_parquet(tmp_path / "bad.parquet", {
        "t": pa.array([lim + 1], pa.timestamp("s")),
    })
    with pytest.raises(ValueError, match="int64 microsecond range"):
        nf.from_parquet(bad)
