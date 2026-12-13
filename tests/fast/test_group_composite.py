# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""Composite (multi-key) groupby through the public Chain API (Q2 v1).

Oracle = pandas groupby(sorted=True) on the same frame. Covers
int+int and int+text composites, NULL-key refusal, loud refusals
for float keys / min-max / nunique / duplicate keys, and the
empty-input path. Seed 42 throughout.
"""
import numpy as np
import pandas as pd
import pytest

import numfast as nf


def _grouped_arrays(result, names):
    return {name: np.asarray(nf.to_numpy(result.column(name))) for name in names}


def test_composite_int_keys_exact_vs_pandas():
    rng = np.random.default_rng(42)
    n = 20_000
    df = pd.DataFrame({
        "id1": rng.integers(0, 50, n).astype(np.int32),
        "id2": rng.integers(0, 30, n).astype(np.int32),
        "v1": rng.integers(0, 100, n).astype(np.int32),
    })
    result = (nf.from_pandas(df).query()
              .group(["id1", "id2"], {"v1": ("sum", "count")}).compile())
    exp = (df.groupby(["id1", "id2"], sort=True)["v1"]
           .agg(["sum", "count"]).reset_index())
    got = _grouped_arrays(result, ["id1", "id2", "v1.sum", "v1.count"])
    assert list(got["id1"]) == list(exp["id1"].to_numpy())
    assert list(got["id2"]) == list(exp["id2"].to_numpy())
    assert np.array_equal(got["v1.sum"], exp["sum"].to_numpy())
    assert np.array_equal(got["v1.count"], exp["count"].to_numpy())


def test_composite_int_and_text_keys():
    rng = np.random.default_rng(42)
    n = 5_000
    df = pd.DataFrame({
        "k": rng.integers(0, 20, n).astype(np.int32),
        "s": rng.choice(["alpha", "beta", "gamma"], size=n),
        "v": rng.integers(0, 10, n).astype(np.int32),
    })
    result = (nf.from_pandas(df).query()
              .group(["k", "s"], {"v": ("sum", "count")}).compile())
    exp = (df.groupby(["k", "s"], sort=True)["v"]
           .agg(["sum", "count"]).reset_index())
    got = _grouped_arrays(result, ["k", "s", "v.sum", "v.count"])
    assert list(got["k"]) == list(exp["k"].to_numpy())
    assert list(got["s"].astype(object)) == list(exp["s"].astype(object))
    assert np.array_equal(got["v.sum"], exp["sum"].to_numpy())


def test_composite_mean_matches_pandas():
    rng = np.random.default_rng(42)
    df = pd.DataFrame({
        "a": rng.integers(0, 10, 4000).astype(np.int32),
        "b": rng.integers(0, 10, 4000).astype(np.int32),
        "v": rng.random(4000),
    })
    result = (nf.from_pandas(df).query()
              .group(["a", "b"], {"v": ("mean", "count")}).compile())
    exp = (df.groupby(["a", "b"], sort=True)["v"]
           .agg(["mean", "count"]).reset_index())
    got = _grouped_arrays(result, ["a", "b", "v.mean", "v.count"])
    assert np.allclose(got["v.mean"].astype(np.float64), exp["mean"].to_numpy(),
                       rtol=1e-12, atol=1e-12)
    assert np.array_equal(got["v.count"], exp["count"].to_numpy())


def _small_df():
    return pd.DataFrame({
        "id1": np.array([1, 1, 2], dtype=np.int32),
        "id2": np.array([1, 2, 1], dtype=np.int32),
        "v1": np.array([10, 20, 30], dtype=np.int32),
        "f": np.array([0.5, 1.5, 2.5]),
    })


def test_composite_refusals_are_loud():
    df = _small_df()
    tbl = nf.from_pandas(df)
    with pytest.raises(ValueError, match="composite key column"):
        tbl.query().group(["id1", "f"], {"v1": ("sum",)}).compile()
    with pytest.raises(ValueError, match="not supported in v1"):
        tbl.query().group(["id1", "id2"], {"v1": ("min",)}).compile()
    with pytest.raises(ValueError, match="nunique on composite"):
        tbl.query().group(["id1", "id2"], {"v1": ("nunique",)}).compile()
    with pytest.raises(ValueError, match="duplicate key"):
        tbl.query().group(["id1", "id1"], {"v1": ("sum",)}).compile()


def test_composite_null_key_refused():
    df = _small_df()
    df.loc[0, "id1"] = pd.NA
    df["id1"] = df["id1"].astype("Int64")
    with pytest.raises(ValueError, match="NULL"):
        nf.from_pandas(df).query().group(["id1", "id2"], {"v1": ("sum",)}).compile()


def test_composite_text_text_keys():
    rng = np.random.default_rng(42)
    n = 3_000
    df = pd.DataFrame({
        "a": rng.choice(["red", "green", "blue"], size=n),
        "b": rng.choice(["x", "yy", "zzz"], size=n),
        "v": rng.integers(0, 10, n).astype(np.int32),
    })
    result = (nf.from_pandas(df).query()
              .group(["a", "b"], {"v": ("sum", "count")}).compile())
    exp = (df.groupby(["a", "b"], sort=True)["v"]
           .agg(["sum", "count"]).reset_index())
    got = _grouped_arrays(result, ["a", "b", "v.sum", "v.count"])
    assert list(got["a"].astype(object)) == list(exp["a"].astype(object))
    assert list(got["b"].astype(object)) == list(exp["b"].astype(object))
    assert np.array_equal(got["v.sum"], exp["sum"].to_numpy())
    assert np.array_equal(got["v.count"], exp["count"].to_numpy())


def test_composite_single_row():
    df = pd.DataFrame({"id1": np.array([7], dtype=np.int32),
                       "id2": np.array([9], dtype=np.int32),
                       "v1": np.array([42], dtype=np.int32)})
    result = (nf.from_pandas(df).query()
              .group(["id1", "id2"], {"v1": ("sum", "count")}).compile())
    got = _grouped_arrays(result, ["id1", "id2", "v1.sum", "v1.count"])
    assert list(got["id1"]) == [7] or list(got["id1"]) == [7.0]
    assert int(got["v1.sum"][0]) == 42
    assert int(got["v1.count"][0]) == 1


def test_composite_multi_measure_with_nulls():
    rng = np.random.default_rng(42)
    n = 8_000
    df = pd.DataFrame({
        "id1": rng.integers(0, 12, n).astype(np.int32),
        "id2": rng.integers(0, 12, n).astype(np.int32),
        "a": rng.integers(0, 100, n).astype(np.int64),
        "b": rng.integers(0, 100, n).astype(np.int64),
    })
    df.loc[rng.random(n) < 0.3, "a"] = pd.NA
    df.loc[rng.random(n) < 0.1, "b"] = pd.NA
    df["a"] = df["a"].astype("Int64")
    df["b"] = df["b"].astype("Int64")
    result = (nf.from_pandas(df).query()
              .group(["id1", "id2"], {"a": ("sum", "count"), "b": ("sum",)}).compile())
    exp = (df.groupby(["id1", "id2"], sort=True)
           .agg(a_sum=("a", "sum"), a_cnt=("a", "count"), b_sum=("b", "sum"))
           .reset_index())
    got = _grouped_arrays(result, ["id1", "id2", "a.sum", "a.count", "b.sum"])
    assert list(got["id1"]) == list(exp["id1"].to_numpy())
    assert np.array_equal(got["a.sum"].astype(np.int64), exp["a_sum"].to_numpy())
    assert np.array_equal(got["a.count"], exp["a_cnt"].to_numpy())
    assert np.array_equal(got["b.sum"].astype(np.int64), exp["b_sum"].to_numpy())


def test_composite_empty_input():
    df = _small_df().iloc[0:0]
    result = (nf.from_pandas(df).query()
              .group(["id1", "id2"], {"v1": ("sum", "count")}).compile())
    got = _grouped_arrays(result, ["id1", "id2", "v1.sum", "v1.count"])
    assert all(len(v) == 0 for v in got.values())


def test_composite_negative_secondary_key_signed_order():
    # owner contract: every integer component is signed lexicographic.
    # The packed int32 lane used to order the SECOND component unsigned.
    df = pd.DataFrame({
        "a": np.array([-2, -1, 0, 1, -2, 1], dtype=np.int32),
        "b": np.array([10, -5, 3, -8, -10, 8], dtype=np.int32),
        "v": np.array([1, 2, 3, 4, 5, 6], dtype=np.int32),
    })
    result = (nf.from_pandas(df).query()
              .group(["a", "b"], {"v": ("sum",)}).compile())
    exp = df.groupby(["a", "b"], sort=True)["v"].agg(["sum"]).reset_index()
    got = _grouped_arrays(result, ["a", "b", "v.sum"])
    assert list(got["a"]) == list(exp["a"].to_numpy())
    assert list(got["b"]) == list(exp["b"].to_numpy())
    assert np.array_equal(got["v.sum"], exp["sum"].to_numpy())


def test_composite_three_int32_keys_signed_order():
    # 3 keys hit the packed pair + third column lexsort; the packed word must
    # stay the PRIMARY key (np.lexsort: last key is primary).
    rng = np.random.default_rng(42)
    n = 5_000
    df = pd.DataFrame({
        "a": rng.integers(-10, 10, n).astype(np.int32),
        "b": rng.integers(-10, 10, n).astype(np.int32),
        "c": rng.integers(-10, 10, n).astype(np.int32),
        "v": rng.integers(0, 100, n).astype(np.int32),
    })
    result = (nf.from_pandas(df).query()
              .group(["a", "b", "c"], {"v": ("sum",)}).compile())
    exp = df.groupby(["a", "b", "c"], sort=True)["v"].agg(["sum"]).reset_index()
    got = _grouped_arrays(result, ["a", "b", "c", "v.sum"])
    assert list(got["a"]) == list(exp["a"].to_numpy())
    assert list(got["b"]) == list(exp["b"].to_numpy())
    assert list(got["c"]) == list(exp["c"].to_numpy())
    assert np.array_equal(got["v.sum"], exp["sum"].to_numpy())


def test_int64_group_sum_is_exact():
    # the float64 accumulator used to round above 2**53
    A, B = 2 ** 60, 2 ** 60 + 1
    df = pd.DataFrame({
        "k": np.array([1, 1, 2], dtype=np.int32),
        "v": np.array([A, B, 2 ** 63 - 1], dtype=np.int64),
    })
    result = (nf.from_pandas(df).query()
              .group("k", {"v": ("sum",)}).compile())
    got = _grouped_arrays(result, ["v.sum"])
    assert list(got["v.sum"]) == [A + B, 2 ** 63 - 1]
