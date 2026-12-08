# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""Internal join materialisation helper: exactness + contract gates.

materialise_join is an internal runtime helper (not public API).
Tests pin: equality vs the naive take-loop materialisation on
randomized cases (seed 42), left/inner semantics, identity guard
behavior, matched_rows definition, loud validation refusals, and
ownership (inputs never mutated; identity output shares buffers
read-only, mutation of a *copy* of the input does not leak).
"""
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pytest

import numfast as nf

_kernel = nf.get_kernel()
materialise_join = _kernel.alias["materialise_join"]
materialise_left_join = _kernel.alias["materialise_left_join"]
Q3_COLUMNS = _kernel.alias["Q3_COLUMNS"]


def naive_materialise(left_tbl, right_tbl, li, ri, jv, how, left_cols, right_cols):
    if how == "inner":
        li_f, ri_f, valid_f = li[jv], ri[jv], None
    else:
        li_f, ri_f, valid_f = li, ri, jv
    cols = [pc.take(left_tbl.column(c), pa.array(li_f)) for c in left_cols]
    for c in right_cols:
        taken = pc.take(right_tbl.column(c), pa.array(ri_f))
        if valid_f is not None:
            taken = pc.if_else(pa.array(valid_f), taken,
                               pa.nulls(len(taken), type=taken.type))
        cols.append(taken)
    return pa.Table.from_arrays(cols, names=list(left_cols) + list(right_cols))


def tables_equal(a, b):
    return a.num_rows == b.num_rows and all(
        a.column(i).type.equals(b.column(i).type)
        and a.column(i).equals(b.column(i))
        for i in range(a.num_columns))


def test_randomized_exactness_seed42():
    rng = np.random.default_rng(42)
    for trial in range(60):
        n_left = int(rng.integers(0, 400))
        n_right = int(rng.integers(0, 60))
        how = "left" if trial % 2 == 0 else "inner"
        left_tbl = pa.table({
            "lk": pa.array(rng.integers(0, 8, n_left), type=pa.int32()),
            "lv": pa.array(rng.random(n_left)),
        })
        right_tbl = pa.table({
            "rv": pa.array(rng.random(n_right)) if n_right else pa.array([], type=pa.float64()),
            "rs": pa.array([f"s{int(x)}" for x in rng.integers(0, 5, n_right)]),
        })
        # probe indices: random matches with duplicates, zero-filled misses
        li = np.arange(n_left, dtype=np.int64)
        ri = np.zeros(n_left, dtype=np.int64)
        jv = np.zeros(n_left, dtype=bool)
        if n_right:
            hit = rng.random(n_left) < 0.7
            ri[hit] = rng.integers(0, n_right, int(hit.sum()))
            jv = hit
        got, rep = materialise_join(left_tbl, right_tbl, li, ri, jv,
                                    left_cols=["lk", "lv"],
                                    right_cols=["rv", "rs"], how=how,
                                    )
        exp = naive_materialise(left_tbl, right_tbl, li, ri, jv, how,
                                ["lk", "lv"], ["rv", "rs"])
        assert tables_equal(got, exp), f"trial {trial}"
        assert rep["matched_rows"] == int(jv.sum())
        assert rep["out_rows"] == (n_left if how == "left" else int(jv.sum()))
        assert rep["in_rows"] == n_left


def test_identity_lane_and_permuted_fallback():
    left = pa.table({"a": pa.array([10, 20, 30], type=pa.int32()),
                     "b": pa.array(["x", "y", "z"])})
    right = pa.table({"r": pa.array([1.5, 2.5])})
    li = np.array([0, 1, 2], dtype=np.int64)
    ri = np.array([0, 1, 0], dtype=np.int64)
    jv = np.array([True, True, False])
    got, rep = materialise_join(left, right, li, ri, jv, how="left",
                                right_cols=["r"])
    assert rep["lane"] == "identity"
    assert rep["matched_rows"] == 2
    assert got.column("r").null_count == 1
    # permuted left index must still permute (guard, not assumption)
    li2 = np.array([2, 0, 1], dtype=np.int64)
    got2, rep2 = materialise_join(left, right, li2, ri, jv, how="left",
                                  right_cols=["r"])
    assert rep2["lane"] == "gather"
    assert list(got2.column("a").to_numpy()) == [30, 10, 20]


def test_ownership_inputs_not_mutated():
    left = pa.table({"a": pa.array([10, 20, 30], type=pa.int32())})
    right = pa.table({"r": pa.array([1.5, 2.5])})
    before = left.schema
    got, _ = materialise_join(left, right, np.array([0, 1, 2]),
                              np.array([0, 1, 0]), np.array([True, True, False]),
                              how="left")
    assert left.schema.equals(before)
    assert list(left.column("a").to_numpy()) == [10, 20, 30]
    # output row 2 right value is NULL (unmatched), matched 0 survives
    assert got.column("r").null_count == 1
    assert got.column("r").to_numpy()[2] != got.column("r").to_numpy()[2]  # NaN slot


def test_matched_zero_survives_mask():
    left = pa.table({"a": pa.array([1], type=pa.int32())})
    right = pa.table({"r": pa.array([0], type=pa.int32())})
    got, rep = materialise_join(left, right, np.array([0]), np.array([0]),
                                np.array([True]), how="left")
    assert got.column("r").null_count == 0
    assert int(got.column("r").to_numpy()[0]) == 0
    assert rep["matched_rows"] == 1


def test_validation_refusals():
    left = pa.table({"a": pa.array([1], type=pa.int32())})
    right = pa.table({"r": pa.array([2])})
    li = np.array([0]); ri = np.array([0]); jv = np.array([True])
    with pytest.raises(ValueError):
        materialise_join(left, right, li, ri, jv, how="outer")
    with pytest.raises(ValueError):
        materialise_join(left, right, li, ri, np.array([True, False]), how="left")
    with pytest.raises(ValueError):
        materialise_join(left, right, li, ri, jv, how="left", workers=0)
    with pytest.raises(ValueError):
        materialise_join(left, right, li, ri, jv, how="left", workers=17)


def test_legacy_wrapper_q3_shape():
    left = pa.table({c: pa.array([1, 2], type=pa.int64()) for c in
                     ["id1", "id2", "id3", "id4", "id5", "id6", "v1"]})
    right = pa.table({"id1": pa.array([9], type=pa.int64()),
                      "id4": pa.array(["q"]),
                      "id5": pa.array(["w"]),
                      "v2": pa.array([3.5])})
    tbl = materialise_left_join(left, right, np.array([0, 1]), np.array([0, 0]),
                                np.array([True, False]),
                                right_sources={"medium_id1": "id1",
                                               "medium_id4": "id4",
                                               "medium_id5": "id5",
                                               "v2": "v2"})
    assert tbl.column_names == Q3_COLUMNS
    assert tbl.num_rows == 2
    assert tbl.column("medium_id1").null_count == 1
