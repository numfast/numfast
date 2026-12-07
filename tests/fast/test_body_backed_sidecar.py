# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""Body-backed text sidecar (Stage D): resident carrier is the native
DictionaryBody, never a retained [str]*D list; to_list() caches nothing.
"""
import gc

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

import numfast as nf


def _carrier(series):
    return series._sidecar["values"]


def _is_body(carrier):
    return (hasattr(carrier, "utf8_data") and hasattr(carrier, "offsets")
            and hasattr(carrier, "d"))


@pytest.mark.fast
def test_from_arrow_text_sidecar_is_native_body():
    arr = pa.chunked_array([pa.array(["b", "a", None, "é", "", "a"],
                                      type=pa.string())])
    s = nf.from_arrow(arr)
    carrier = _carrier(s)
    assert _is_body(carrier)
    assert carrier.d == 4  # "", "a", "b", "é"
    assert getattr(carrier, "_vals", None) is None
    assert s.to_numpy().tolist() == ["b", "a", None, "é", "", "a"]
    # decode/groupby consumers must not leave a retained str cache behind
    assert getattr(carrier, "_vals", None) is None


@pytest.mark.fast
def test_body_sidecar_survives_source_table_release():
    table = pa.table({"k": pa.array(["hello", "world", "hello", "a"],
                                     type=pa.string())})
    s = nf.from_arrow(table).column("k")
    del table
    gc.collect()
    assert s.to_numpy().tolist() == ["hello", "world", "hello", "a"]
    assert _is_body(_carrier(s))


@pytest.mark.fast
def test_to_list_is_explicit_boundary_without_retained_cache():
    s = nf.from_arrow(pa.chunked_array(
        [pa.array(["b", "a", "b"], type=pa.string())]))
    carrier = _carrier(s)
    assert _is_body(carrier)
    assert carrier.to_list() == ["a", "b"]
    assert carrier._vals is None  # no automatic permanent cache
    assert carrier.to_list() == ["a", "b"]
    assert carrier._vals is None


@pytest.mark.fast
def test_sliced_chunked_body_ingest_and_groupby():
    c1 = pa.chunked_array([pa.array(["b", "a", "c"], type=pa.string()),
                           pa.array(["a", "b"], type=pa.string())])
    s = nf.from_arrow(c1.slice(1, 4))
    assert s.to_numpy().tolist() == ["a", "c", "a", "b"]
    t = nf.from_arrow(pa.table({
        "k": c1.slice(0, 5),
        "v": pa.array([1, 2, 3, 4, 5], type=pa.int64())}))
    got = t.query().group("k", {"v": ("sum",)}).compile().to_pandas()
    assert dict(zip(got["k"], got["v.sum"])) == {"a": 6, "b": 6, "c": 3}
    out = t.query().group("k", {"v": ("sum",)}).compile()
    assert _is_body(_carrier(out.column("k")))


@pytest.mark.fast
def test_body_sidecar_str_contains_and_pandas_roundtrip():
    t = nf.from_arrow(pa.table({
        "k": pa.array(["google.com", "x", None, "googler"], type=pa.string())}))
    app = nf.app()
    out = t.query().filter(app.c("k").str_contains("google")).compile()
    assert len(out.to_pandas()) == 2
    back = t.to_pandas()
    vals = back["k"].tolist()
    assert vals[:2] == ["google.com", "x"] and pd.isna(vals[2]) and vals[3] == "googler"
    arr = nf.to_arrow(t.column("k"))
    assert arr.to_pylist()[:2] == ["google.com", "x"]
    assert arr.to_pylist()[2] is None


@pytest.mark.fast
def test_to_arrow_text_plain_string_contract_and_roundtrip():
    """R2: to_arrow stays a plain StringArray (never DictionaryArray),
    values/nulls identical, and from_arrow(codes) round-trips exactly."""
    vals = ["b", "a", None, "é", "", "a", "\U0001F600"]
    s = nf.from_arrow(pa.chunked_array([pa.array(vals, type=pa.string())]))
    back = nf.to_arrow(s)
    assert back.type == pa.string()
    assert not pa.types.is_dictionary(back.type)
    assert back.to_pylist() == vals
    expected = pa.array(vals, type=pa.string())
    assert back.equals(expected)
    s2 = nf.from_arrow(pa.chunked_array([back]))
    assert np.array_equal(np.asarray(s2._values), np.asarray(s._values))
    # sliced source
    sliced = nf.from_arrow(pa.chunked_array(
        [pa.array(["b", "a", "c", "d"], type=pa.string())]).slice(1, 3))
    assert nf.to_arrow(sliced).to_pylist() == ["a", "c", "d"]
    # list-carrier Series (legacy fallback lane) takes the same route
    codes = np.array([1, 0, 1], dtype=np.int32)
    s_list = nf.Series(nf.get_kernel(), "k", codes, "text",
                       sidecar={"values": ["a", "b"]})
    assert nf.to_arrow(s_list).to_pylist() == ["b", "a", "b"]
    assert nf.to_arrow(s_list).type == pa.string()


@pytest.mark.fast
def test_ordered_dictionary_remap_emits_body_carrier():
    """R3: ordered DictionaryArray ingest remaps onto the native body
    carrier (no list sidecar), bit-identical codes/values to the cast route."""
    import pyarrow.compute as pc

    raw = pa.array(["b", "a", "b", None, "c", "a"], type=pa.string())
    unord = pc.dictionary_encode(raw)
    perm = np.asarray(pc.sort_indices(unord.dictionary).to_numpy(
        zero_copy_only=False))
    sorted_dic = unord.dictionary.take(pa.array(perm, type=pa.int32()))
    ranks = np.empty(len(perm), dtype=np.int32)
    ranks[perm] = np.arange(len(perm), dtype=np.int32)
    idx_sorted = ranks[np.asarray(
        unord.indices.fill_null(0).to_numpy(zero_copy_only=False))]
    idx_mask = np.asarray(unord.indices.is_null().to_numpy(
        zero_copy_only=False), dtype=bool)
    otype = pa.dictionary(index_type=pa.int32(), value_type=pa.string(),
                          ordered=True)
    ordered = pa.DictionaryArray.from_arrays(
        pa.array(idx_sorted, type=pa.int32(), mask=idx_mask),
        sorted_dic).cast(otype)
    s = nf.from_arrow(pa.chunked_array([ordered]))
    carrier = _carrier(s)
    assert _is_body(carrier)
    assert carrier.to_list() == ["a", "b", "c"]
    assert s.to_numpy().tolist() == ["b", "a", "b", None, "c", "a"]
    # dtype-explicit equality vs the legacy cast+encode route (02_numfast:
    # codes are int32 logicals; value-only equality would not catch int64)
    s_cast = nf.from_arrow(pa.chunked_array([ordered.cast(pa.string())]))
    assert np.asarray(s._values).dtype == np.dtype("int32")
    assert np.asarray(s_cast._values).dtype == np.dtype("int32")
    np.testing.assert_array_equal(np.asarray(s._values),
                                  np.asarray(s_cast._values))
    assert np.asarray(s._values).dtype == np.asarray(s_cast._values).dtype
    # duplicate dictionary entries share a rank; unused entries compact away
    dic2 = pa.array(["a", "a", "b", None, "unused"], type=pa.string())
    idx2 = pa.array([0, 1, 2, 3, 0], type=pa.int32())
    ordered2 = pa.DictionaryArray.from_arrays(idx2, dic2).cast(otype)
    s2 = nf.from_arrow(pa.chunked_array([ordered2]))
    assert _is_body(_carrier(s2))
    assert _carrier(s2).to_list() == ["a", "b"]
    assert s2.to_numpy().tolist() == ["a", "a", "b", None, "a"]
    # large_string ordered dictionary: remap casts D-scale, same answers
    otype_large = pa.dictionary(index_type=pa.int32(),
                                value_type=pa.large_string(), ordered=True)
    ordered3 = pa.DictionaryArray.from_arrays(
        pa.array([0, 1, 0], type=pa.int32()),
        pa.array(["m", "n"], type=pa.large_string())).cast(otype_large)
    s3 = nf.from_arrow(pa.chunked_array([ordered3]))
    assert s3.to_numpy().tolist() == ["m", "n", "m"]
    assert _carrier(s3).to_list() == ["m", "n"]


@pytest.mark.fast
def test_to_arrow_all_null_and_empty_columns():
    s_null = nf.from_arrow(pa.chunked_array(
        [pa.array([None, None], type=pa.string())]))
    back = nf.to_arrow(s_null)
    assert back.type == pa.string()
    assert back.to_pylist() == [None, None]
    s_empty = nf.from_arrow(pa.chunked_array(
        [pa.array([], type=pa.string())]))
    back0 = nf.to_arrow(s_empty)
    assert back0.type == pa.string()
    assert back0.to_pylist() == [] and len(back0) == 0


@pytest.mark.fast
def test_all_null_and_empty_keep_placeholder_semantics():
    s_null = nf.from_arrow(pa.chunked_array(
        [pa.array([None, None], type=pa.string())]))
    assert s_null.to_numpy().tolist() == [None, None]
    s_empty = nf.from_arrow(pa.chunked_array(
        [pa.array([], type=pa.string())]))
    assert len(s_empty) == 0
    assert s_empty.to_numpy().tolist() == []
