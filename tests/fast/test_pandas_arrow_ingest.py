# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""Arrow-backed EA ingest fast path in `from_pandas` (Wave-1 slice 2).

The Arrow lane must produce codes+sidecar **byte-identical** to the legacy
Python-object lane (`dictionary_encode` over `tolist()`), including for
sliced arrays (non-zero offset), chunked arrays, NULLs, all-NULL, empty,
unicode and empty strings. Order-sensitive consumers (text </> filters,
sort, grouped output ordering) are checked against pandas, because a
remap bug there would not show up in equality of codes alone.
"""

import numpy as np
import pandas as pd
import pytest


def _legacy_enc(vals):
    import numfast as nf
    return nf.get_kernel().alias["dictionary_encode"](list(vals))


def _codes_sidecar(series):
    return (np.asarray(series._values).tolist(),
            list(series._sidecar["values"]))


def _assert_equiv(series_values, *, dtype="string"):
    """Ingest via from_pandas; compare codes+sidecar+validity to legacy."""
    import numfast as nf
    s = pd.Series(pd.array(series_values, dtype=dtype))
    got = nf.from_pandas(s)
    vals = [None if pd.isna(v) else v for v in s.tolist()]
    enc = _legacy_enc(vals)
    exp_values = list(enc["values"]) or ([""] if len(vals) > 0 else [])
    codes, sidecar = _codes_sidecar(got)
    assert sidecar == exp_values
    assert codes == np.asarray(enc["codes"]).tolist()
    exp_valid = enc["validity"]
    if got.validity is None:
        assert exp_valid is None or bool(np.asarray(exp_valid).all())
    else:
        assert got.validity.tolist() == np.asarray(exp_valid, dtype=bool).tolist()
    return got


@pytest.mark.fast
def test_arrow_ingest_codes_equal_legacy_basic_and_unicode():
    _assert_equiv(["b", "a", "b", "", "é", "b", ""])


@pytest.mark.fast
def test_arrow_ingest_codes_equal_legacy_with_nulls():
    _assert_equiv(["b", None, "a", None, "b"])


@pytest.mark.fast
def test_arrow_ingest_sliced_offset_and_validity_bitmap():
    import numfast as nf
    s = pd.Series(pd.array(["x", "y", None, "x", "z", None], dtype="string"))
    sliced = s.iloc[2:]  # Arrow offset > 0, NULL at both ends of tolerance
    got = nf.from_pandas(sliced)
    enc = _legacy_enc([None, "x", "z", None])
    codes, sidecar = _codes_sidecar(got)
    assert sidecar == list(enc["values"])
    assert codes == np.asarray(enc["codes"]).tolist()
    assert got.validity.tolist() == [False, True, True, False]


@pytest.mark.fast
def test_arrow_ingest_chunked_array():
    import numfast as nf
    import pyarrow as pa
    chunked = pa.chunked_array([
        pa.array(["b", "a"], type=pa.string()),
        pa.array(["b", None, "c"], type=pa.string()),
    ])
    s = pd.Series(pd.arrays.ArrowExtensionArray(chunked))
    got = nf.from_pandas(s)
    enc = _legacy_enc(["b", "a", "b", None, "c"])
    codes, sidecar = _codes_sidecar(got)
    assert sidecar == list(enc["values"])
    assert codes == np.asarray(enc["codes"]).tolist()
    assert got.validity.tolist() == [True, True, True, False, True]


@pytest.mark.fast
def test_arrow_ingest_branch_actually_executes(monkeypatch):
    """Equivalence alone cannot prove the Arrow lane ran (its fallback is
    the legacy lane with identical output). Count dict_encode_arrow calls:
    the Arrow-backed EA ingest must go through it exactly once."""
    import numfast as nf
    kernel = nf.get_kernel()
    orig = kernel.alias["dict_encode_arrow"]
    calls = []

    def counting(*args, **kw):
        calls.append(1)
        return orig(*args, **kw)

    monkeypatch.setitem(kernel.alias, "dict_encode_arrow", counting)
    # The Arrow lane only applies to an ARROW-BACKED string EA. On pandas
    # < 3 the plain "string" dtype is python-backed, so asking for it would
    # test the legacy lane while believing it tested this one.
    pytest.importorskip("pyarrow")
    s = pd.Series(pd.array(["b", "a", None, "b"],
                           dtype=pd.StringDtype(storage="pyarrow")))
    got = nf.from_pandas(s)
    enc = _legacy_enc(["b", "a", None, "b"])
    codes, sidecar = _codes_sidecar(got)
    assert sidecar == list(enc["values"])
    assert codes == np.asarray(enc["codes"]).tolist()
    assert len(calls) == 1


@pytest.mark.fast
def test_arrow_ingest_all_null_and_empty():
    got = _assert_equiv([None, None, None])
    assert got.validity.tolist() == [False, False, False]
    got_empty = _assert_equiv([])
    assert len(got_empty) == 0


@pytest.mark.fast
def test_arrow_ingest_text_ordering_sort_and_group_match_pandas():
    import numfast as nf
    frame = pd.DataFrame({
        "k": pd.array(["b", "a", "é", "b", "a", ""], dtype="string"),
        "v": [1, 2, 3, 4, 5, 6],
    })
    tbl = nf.from_pandas(frame)
    app = nf.app()
    # Text ordering comparisons refuse by design (no collation contract);
    # the sorted-dictionary invariant is instead exercised through sort
    # and grouped output ordering below, which rank by code.
    with pytest.raises(ValueError, match="ordering on text has no lowering"):
        tbl.query().filter(app.c("k") < "b").compile()
    with pytest.raises(ValueError, match="ordering on text has no lowering"):
        tbl.query().filter(app.c("k") > "b").compile()
    # Sort by the text key must agree with pandas stable string sort.
    sorted_got = tbl.query().sort("k").compile().to_pandas()
    exp_sorted = frame.sort_values("k", kind="stable")
    assert sorted_got["v"].tolist() == exp_sorted["v"].tolist()
    # Grouped output rows are ordered by key; sums must match pandas.
    grouped = tbl.query().group("k", {"v": ("sum", "count")}).compile().to_pandas()
    exp = frame.groupby("k", dropna=False)["v"].agg(["sum", "count"]).reset_index()
    assert grouped["k"].tolist() == exp["k"].tolist()
    assert grouped["v.sum"].tolist() == exp["sum"].tolist()
    assert grouped["v.count"].tolist() == exp["count"].tolist()


@pytest.mark.fast
def test_to_pandas_text_arrow_path_no_decode_and_roundtrip(monkeypatch):
    """to_pandas on a text Series must not call dictionary_decode (the
    Arrow codes path builds the pandas string array directly), must keep
    NULL distinct from empty string, and must round-trip through
    from_pandas to identical codes+sidecar."""
    import numfast as nf
    vals = ["b", None, "", "é", "b", None]
    s = nf.from_pandas(pd.Series(pd.array(vals, dtype="string")))
    kernel = nf.get_kernel()
    orig_decode = kernel.alias["dictionary_decode"]
    calls = []

    def counting_decode(*args, **kw):
        calls.append(1)
        return orig_decode(*args, **kw)

    monkeypatch.setitem(kernel.alias, "dictionary_decode", counting_decode)
    out = nf.to_pandas(s)
    assert calls == []
    # A pandas string dtype, whichever storage the installed pandas picks
    # (pandas < 3 defaults to python storage, our Arrow export is pyarrow).
    assert isinstance(out.dtype, pd.StringDtype), out.dtype
    got = out.tolist()
    assert got[0] == "b" and pd.isna(got[1]) and got[2] == "" and got[3] == "é"
    assert pd.isna(got[5])
    back = nf.from_pandas(out)
    assert back._values.tolist() == s._values.tolist()
    assert back._sidecar["values"] == s._sidecar["values"]
    assert back.validity.tolist() == s.validity.tolist()


@pytest.mark.fast
def test_to_pandas_text_all_null_empty_and_sliced():
    import numfast as nf
    for vals in ([None, None], [], [""]):
        s = nf.from_pandas(pd.Series(pd.array(vals, dtype="string")))
        out = nf.to_pandas(s)
        assert isinstance(out.dtype, pd.StringDtype), out.dtype
        assert len(out) == len(vals)
        if vals and vals[0] is None:
            assert bool(out.isna().all())
        elif vals:
            assert out.tolist() == [""]
    # Sliced codes (non-zero offset) through a Table query materialization.
    frame = pd.DataFrame({"k": pd.array(["x", "y", "x"], dtype="string"),
                          "v": [1, 2, 3]})
    tbl = nf.from_pandas(frame)
    sliced = tbl.query().filter(nf.app().c("v") > 1).compile()
    got = sliced.to_pandas()
    assert got["k"].tolist() == ["y", "x"]


# --- from_arrow string DictionaryArray remap (Wave-1 slice 8) ----------

def _legacy_arrow_text(kernel, name, col):
    """Reference: the pre-slice adapter route (cast + dict_encode_arrow)."""
    import pyarrow as pa
    a = kernel.alias
    combined = col.combine_chunks() if hasattr(col, "combine_chunks") else col
    arr_col = col.cast(pa.string()).combine_chunks() \
        if pa.types.is_dictionary(combined.type) else combined
    enc = a["dict_encode_arrow"](arr_col)
    return enc


def _assert_dict_remap_equiv(chunked):
    import numfast as nf
    import pyarrow as pa
    kernel = nf.get_kernel()
    got = nf.from_arrow(chunked)
    enc = _legacy_arrow_text(kernel, "v", chunked)
    exp_values = list(enc["values"]) or ([""] if len(chunked) else [])
    assert list(got._sidecar["values"]) == exp_values
    assert got._values.tolist() == np.asarray(enc["codes"]).tolist()
    exp_valid = enc["validity"]
    if exp_valid is None:
        assert got.validity is None or bool(np.asarray(got.validity).all())
    else:
        assert got.validity.tolist() == np.asarray(exp_valid, dtype=bool).tolist()
    return got


@pytest.mark.fast
def test_from_arrow_string_dictionary_remap_equiv_legacy():
    import pyarrow as pa
    dic = pa.array(["b", "a", "é", ""], type=pa.string())
    idx = pa.array([0, 1, 0, 3, 2, 1], type=pa.int32())
    chunked = pa.chunked_array([pa.DictionaryArray.from_arrays(idx, dic)])
    _assert_dict_remap_equiv(chunked)


@pytest.mark.fast
def test_from_arrow_dictionary_duplicates_unused_and_null_indices():
    import pyarrow as pa
    # Dictionary contains duplicates and an unused entry; indices contain NULLs.
    dic = pa.array(["a", "b", "b", "unused", "é"], type=pa.string())
    idx = pa.array([1, 0, None, 4, 0], type=pa.int64())
    chunked = pa.chunked_array([pa.DictionaryArray.from_arrays(idx, dic, ordered=True)])
    _assert_dict_remap_equiv(chunked)


@pytest.mark.fast
def test_from_arrow_dictionary_null_entry_decodes_as_null():
    import numfast as nf
    import pyarrow as pa
    dic = pa.array(["a", "b", None], type=pa.string())
    idx = pa.array([0, 2, 1, 2], type=pa.int32())
    chunked = pa.chunked_array([pa.DictionaryArray.from_arrays(idx, dic, ordered=True)])
    got = nf.from_arrow(chunked)
    vals = got.to_pandas().tolist()
    # Rows pointing at the NULL dictionary entry are NULL (pandas semantics),
    # not whatever sorted_dict[0] happens to be.
    assert vals[0] == "a" and pd.isna(vals[1]) and vals[2] == "b" and pd.isna(vals[3])


@pytest.mark.fast
def test_from_arrow_dictionary_sliced_and_chunked_same_dictionary():
    import numfast as nf
    import pyarrow as pa
    d1 = pa.DictionaryArray.from_arrays(
        pa.array([0, 1, 0, 1], type=pa.int32()), pa.array(["b", "a"], type=pa.string()))
    # Arrow itself rejects chunked arrays whose chunks carry different
    # dictionaries/types, so differing per-chunk dictionaries cannot
    # occur in a valid ChunkedArray; same-dictionary chunks (and slices
    # with non-zero offset) are the realistic cases.
    chunked = pa.chunked_array([d1.slice(0, 3), d1.slice(3, 1)])
    got = nf.from_arrow(chunked)
    assert got.to_pandas().tolist() == ["b", "a", "b", "a"]
    sliced = chunked.slice(1, 3)
    got_sliced = nf.from_arrow(sliced)
    assert got_sliced.to_pandas().tolist() == ["a", "b", "a"]


@pytest.mark.fast
def test_from_arrow_dictionary_empty_and_all_null():
    import numfast as nf
    import pyarrow as pa
    empty = pa.chunked_array([
        pa.DictionaryArray.from_arrays(pa.array([], type=pa.int32()),
                                       pa.array(["a"], type=pa.string()))])
    got = nf.from_arrow(empty)
    assert len(got) == 0 and len(got.to_pandas()) == 0
    all_null = pa.chunked_array([
        pa.DictionaryArray.from_arrays(
            pa.array([None, None], type=pa.int32()),
            pa.array(["a"], type=pa.string()))])
    got2 = nf.from_arrow(all_null)
    assert bool(got2.to_pandas().isna().all())


# --- from_arrow int64 kept as int64 logical (Wave-1 slice 9) ----------

@pytest.mark.fast
def test_from_arrow_int64_out_of_range_keeps_int64_logical():
    import numfast as nf
    import pyarrow as pa
    vals = [-(2**63), -5, 0, 2**40, 2**63 - 1]
    arr = pa.chunked_array([pa.array(vals, type=pa.int64())])
    s = nf.from_arrow(arr)
    assert s.dtype == "int64"
    assert s.to_pandas().tolist() == vals
    back = nf.to_arrow(s)
    assert pa.types.is_int64(back.type)
    assert back.to_pylist() == vals


@pytest.mark.fast
def test_from_arrow_int64_in_range_still_narrows_to_int32():
    import numfast as nf
    import pyarrow as pa
    arr = pa.chunked_array([pa.array([1, -2, 3], type=pa.int64())])
    s = nf.from_arrow(arr)
    assert s.dtype == "int32"
    assert s.to_pandas().tolist() == [1, -2, 3]


@pytest.mark.fast
def test_from_arrow_int64_nulls_sliced_chunked():
    import numfast as nf
    import pyarrow as pa
    c1 = pa.array([2**40, None, -7], type=pa.int64())
    c2 = pa.array([9, None], type=pa.int64())
    chunked = pa.chunked_array([c1, c2])
    s = nf.from_arrow(chunked)
    assert s.dtype == "int64"
    got = s.to_pandas().tolist()
    assert got[0] == 2**40 and pd.isna(got[1]) and got[2] == -7 and pd.isna(got[4])
    sliced = nf.from_arrow(chunked.slice(2, 3))
    assert sliced.to_pandas().tolist()[:1] == [-7]


@pytest.mark.fast
def test_from_arrow_int64_group_filter_sort_match_pandas():
    import numfast as nf
    import pyarrow as pa
    frame = pd.DataFrame({
        "k": pd.array([2**40, -(2**50), 2**40, 5, -(2**50)], dtype="int64"),
        "v": [1, 2, 3, 4, 5],
    })
    tbl = nf.from_arrow(pa.table({"k": pa.array(frame["k"].tolist(), type=pa.int64()),
                                  "v": pa.array(frame["v"].tolist(), type=pa.int64())}))
    grouped = tbl.query().group("k", {"v": ("sum", "count")}).compile().to_pandas()
    exp = frame.groupby("k")["v"].agg(["sum", "count"]).reset_index()
    assert grouped["k"].tolist() == exp["k"].tolist()
    assert grouped["v.sum"].tolist() == exp["sum"].tolist()
    app = nf.app()
    kept = tbl.query().filter(app.c("k") > 0).compile().to_pandas()
    assert kept["v"].tolist() == [1, 3, 4]
    sorted_got = tbl.query().sort("k").compile().to_pandas()
    assert sorted_got["v"].tolist() == frame.sort_values("k", kind="stable")["v"].tolist()


@pytest.mark.fast
def test_int64_snapshot_at_query_preserved():
    import numfast as nf
    df = pd.DataFrame({"k": np.array([2**40, 2**40, 7], dtype=np.int64),
                       "v": np.array([1, 2, 3], dtype=np.int64)})
    tbl = nf.from_pandas(df)
    ch = tbl.query()
    df.iloc[0, 1] = 999
    got = ch.group("k", {"v": ("sum",)}).compile().to_pandas()
    assert got["v.sum"].tolist() == [3, 3]


@pytest.mark.fast
def test_from_arrow_int64_buffer_outlives_source_table():
    """Aliasing contract (slice 9): the int64 Series shares the Arrow
    buffer (zero-copy) and keeps it alive after the source table/array
    is released."""
    import gc

    import numfast as nf
    import pyarrow as pa
    arr = pa.chunked_array([pa.array([2**40, -5, 2**63 - 1], type=pa.int64())])
    s = nf.from_arrow(arr)
    del arr
    gc.collect()
    assert s.to_pandas().tolist() == [2**40, -5, 2**63 - 1]
    tbl_src = pa.table({"x": pa.array([2**41, 3], type=pa.int64())})
    t = nf.from_arrow(tbl_src)
    del tbl_src
    gc.collect()
    assert t.column("x").to_pandas().tolist() == [2**41, 3]


# --- from_arrow DictionaryArray<int64> decoded to int64 (slice 9b) -----

@pytest.mark.fast
def test_from_arrow_dict_int64_decodes_to_int64_logical():
    import numfast as nf
    import pyarrow as pa
    dic = pa.array([2**40, -5, 2**63 - 1, 10], type=pa.int64())
    idx = pa.array([0, 1, 2, 3, 0], type=pa.int32())
    arr = pa.chunked_array([pa.DictionaryArray.from_arrays(idx, dic)])
    s = nf.from_arrow(arr)
    assert s.dtype == "int64"
    assert s._sidecar is None
    assert s.to_pandas().tolist() == [2**40, -5, 2**63 - 1, 10, 2**40]
    back = nf.to_arrow(s)
    assert pa.types.is_int64(back.type)
    assert back.to_pylist() == [2**40, -5, 2**63 - 1, 10, 2**40]


@pytest.mark.fast
def test_from_arrow_dict_int64_in_range_narrows_and_null_semantics():
    import numfast as nf
    import pyarrow as pa
    # In-range dictionary values still narrow to int32 (unchanged path).
    dic = pa.array([3, -7], type=pa.int64())
    idx = pa.array([0, 1, 0], type=pa.int64())
    arr = pa.chunked_array([pa.DictionaryArray.from_arrays(idx, dic)])
    s = nf.from_arrow(arr)
    assert s.dtype == "int32"
    assert s.to_pandas().tolist() == [3, -7, 3]
    # NULL index and NULL dictionary entry both decode as NULL.
    dic2 = pa.array([10, None, -1], type=pa.int64())
    idx2 = pa.array([0, 1, 2, None], type=pa.int32())
    arr2 = pa.chunked_array([pa.DictionaryArray.from_arrays(idx2, dic2)])
    s2 = nf.from_arrow(arr2)
    vals = s2.to_pandas().tolist()
    assert vals[0] == 10 and pd.isna(vals[1]) and vals[2] == -1 and pd.isna(vals[3])


@pytest.mark.fast
def test_from_arrow_dict_int64_sliced_chunked_groupby():
    import numfast as nf
    import pyarrow as pa
    dic = pa.array([2**41, -9, 12], type=pa.int64())
    d1 = pa.DictionaryArray.from_arrays(pa.array([0, 1, 0], type=pa.int32()), dic)
    d2 = pa.DictionaryArray.from_arrays(pa.array([2, 1], type=pa.int32()), dic)
    chunked = pa.chunked_array([d1, d2])
    s = nf.from_arrow(chunked)
    assert s.to_pandas().tolist() == [2**41, -9, 2**41, 12, -9]
    sliced = nf.from_arrow(chunked.slice(2, 3))
    assert sliced.to_pandas().tolist() == [2**41, 12, -9]
    frame = pd.DataFrame({"k": s.to_pandas(), "v": [1, 2, 3, 4, 5]})
    tbl = nf.from_arrow(pa.table({"k": chunked,
                                  "v": pa.array([1, 2, 3, 4, 5], type=pa.int64())}))
    got = tbl.query().group("k", {"v": ("sum",)}).compile().to_pandas()
    exp = frame.groupby("k")["v"].sum().rename("v.sum").reset_index()
    assert got["k"].tolist() == exp["k"].tolist()
    assert got["v.sum"].tolist() == exp["v.sum"].tolist()


@pytest.mark.fast
def test_arrow_ingest_frame_group_oracle_mixed_columns():
    import numfast as nf
    frame = pd.DataFrame({
        "k": pd.array(["id2", "id1", "id2", None, "id1"], dtype="string"),
        "n": pd.array([10, 20, 30, 40, 50], dtype="int64"),
    })
    tbl = nf.from_pandas(frame)
    app = nf.app()
    kept = (tbl.query().filter(app.c("k").is_null().not_())
            .group("k", {"n": ("sum",)}).compile().to_pandas())
    exp = (frame.dropna(subset=["k"]).groupby("k")["n"].sum()
           .rename("n.sum").reset_index())
    assert kept["k"].tolist() == exp["k"].tolist()
    assert kept["n.sum"].tolist() == exp["n.sum"].tolist()


@pytest.mark.fast
def test_from_arrow_remap_trace_counter(monkeypatch):
    """The ordered-remap branch must be observable: success increments
    remap_ok, a forced remap failure increments remap_fallback and the
    legacy cast path still produces the identical result."""
    import numfast as nf
    import pyarrow as pa
    from numfast.adapters import arrow as arrow_mod

    dic = pa.array(["a", "b"], type=pa.string())
    idx = pa.array([0, 1, 0], type=pa.int32())
    chunked = pa.chunked_array([
        pa.DictionaryArray.from_arrays(idx, dic, ordered=True)])
    before = dict(arrow_mod.REMTRACE)
    nf.from_arrow(chunked)
    assert arrow_mod.REMTRACE["remap_ok"] == before["remap_ok"] + 1

    def boom(*a, **k):
        raise RuntimeError("forced remap failure")

    monkeypatch.setattr(arrow_mod, "_dict_remap_series", boom)
    got = nf.from_arrow(chunked)
    assert arrow_mod.REMTRACE["remap_fallback"] == before["remap_fallback"] + 1
    assert got.to_pandas().tolist() == ["a", "b", "a"]
    assert got._values.dtype == np.dtype("int32")
    assert len(got) == 3
