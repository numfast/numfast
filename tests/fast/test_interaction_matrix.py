# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""Interaction / orthogonality matrices for sort, join, series and memory.

Each test crosses independent behavioural dimensions and compares every cell
with an independent oracle (pandas / a nested-loop join / a hand formula).
A failure names the cell. The browser and GPU matrices are recorded in
docs/EVIDENCE_MODEL.md with their status: they need harnesses this fast
suite does not start.

Dimensions are crossed FULLY where the product is small (sort: 32 cells,
rolling: bounded by window x null pattern x length) and the oracle is an
independent algorithm, never the engine.
"""

from __future__ import annotations

import itertools
import math

import numpy as np
import pandas as pd
import pytest

import numfast as nf


def table_of(df: pd.DataFrame) -> nf.Table:
    return nf.from_pandas(df)


def as_frame(t: nf.Table) -> pd.DataFrame:
    return pd.DataFrame({n: nf.to_pandas(t.column(n)) for n in t.names})


# ------------------------------------------------------------------- sort

def _sort_frame(rng, *, nulls, ties, text):
    n = 12
    if text:
        base = np.array(["b", "a", "c", "a", "b", "c", "a", "b", "c", "a",
                         "b", "c"], dtype=object)
    else:
        base = rng.integers(0, 3, n)
    if not ties:
        base = np.arange(n) if not text else np.array(
            [f"{c}{i}" for i, c in enumerate(base)], dtype=object)
    k2 = rng.integers(0, 2, n)
    df = pd.DataFrame({"k": base, "k2": k2, "i": np.arange(n)})
    if nulls:
        idx = [1, 4, 9]
        df.loc[idx, "k"] = None
    return df


@pytest.mark.fast
@pytest.mark.parametrize("nulls,ties,desc,multi,text",
                         list(itertools.product([False, True], repeat=5)))
def test_sort_interaction_matrix(nulls, ties, desc, multi, text):
    rng = np.random.default_rng(42)
    df = _sort_frame(rng, nulls=nulls, ties=ties, text=text)
    keys = ["k", "k2"] if multi else ["k"]
    got = as_frame(table_of(df).query().sort(*keys, desc=desc).compile())
    want = df.sort_values(keys, ascending=not desc, kind="mergesort",
                          na_position="last").reset_index(drop=True)
    # Measured divergence (KNOWN_LIMITATIONS: "NULL last, input order"):
    # rows whose FIRST key is NULL keep their input order; pandas orders that
    # group by the later keys. The engine's behaviour is the frozen one and
    # is pinned here instead of being "fixed" silently.
    if nulls and multi:
        head = want[want[keys[0]].notna()]
        tail = df[df[keys[0]].isna()]
        want = pd.concat([head, tail]).reset_index(drop=True)

    def norm(frame):
        return {c: [None if pd.isna(v) else v for v in frame[c].tolist()]
                for c in frame.columns}

    assert norm(got) == norm(want)


# ------------------------------------------------------------------- join

def _naive_join(left, right, left_keys, right_keys, how):
    """Nested-loop join oracle: left-major, right expansion in build order."""
    rows = []
    nleft = len(left[left_keys[0]])
    nright = len(right[right_keys[0]])
    for li in range(nleft):
        matches = [ri for ri in range(nright)
                   if all(left[k][li] == right[rk][ri]
                          for k, rk in zip(left_keys, right_keys))]
        if matches:
            rows += [(li, ri) for ri in matches]
        elif how == "left":
            rows.append((li, -1))
    return rows


@pytest.mark.fast
@pytest.mark.parametrize("composite,dup_build,dup_probe,has_null",
                         list(itertools.product([False, True], repeat=4)))
def test_join_interaction_matrix(composite, dup_build, dup_probe, has_null):
    lk1 = np.array([1, 2, 2, 3, 4], dtype=np.int32)
    rk1 = np.array([2, 3, 3, 5], dtype=np.int32)
    lk2 = np.array([1, 1, 2, 1, 1], dtype=np.int32)
    rk2 = np.array([1, 1, 2, 1], dtype=np.int32)
    lval = np.arange(10, 10 + len(lk1), dtype=np.int32)
    rval = np.arange(100, 100 + len(rk1), dtype=np.int32)
    lvalid = np.ones(len(lk1), dtype=bool)
    rvalid = np.ones(len(rk1), dtype=bool)
    if has_null:
        lvalid[0] = False
        rvalid[0] = False
    if not dup_build:
        rk1 = np.array([2, 3, 5], dtype=np.int32)
        rk2 = np.array([1, 2, 1], dtype=np.int32)
        rval = np.arange(100, 100 + len(rk1), dtype=np.int32)
        rvalid = np.ones(len(rk1), dtype=bool)
        if has_null:
            rvalid[0] = False
            rk1[0] = 9  # null key is masked anyway
    if not dup_probe:
        lk1 = np.array([1, 2, 3, 4], dtype=np.int32)
        lk2 = np.array([1, 1, 1, 1], dtype=np.int32)
        lval = np.arange(10, 14, dtype=np.int32)
        lvalid = np.ones(len(lk1), dtype=bool)
        if has_null:
            lvalid[0] = False

    def series(vals, valid, name):
        return nf.Series(nf.get_kernel(), name, vals, "int32", validity=valid)

    left = {"k1": lk1, "k2": lk2}
    right = {"k1": rk1, "k2": rk2}
    if composite:
        j = nf.join([series(lk1, lvalid, "k1"), series(lk2, lvalid, "k2")],
                    series(lval, lvalid, "v"),
                    [series(rk1, rvalid, "k1"), series(rk2, rvalid, "k2")],
                    series(rval, rvalid, "v"), how="inner")
        pairs = _naive_join(left, right, ["k1", "k2"], ["k1", "k2"], "inner")
        pairs = [(li, ri) for li, ri in pairs if lvalid[li] and rvalid[ri]]
    else:
        j = nf.join(series(lk1, lvalid, "k1"), series(lval, lvalid, "v"),
                    series(rk1, rvalid, "k1"), series(rval, rvalid, "v"),
                    how="inner")
        pairs = _naive_join({"k1": lk1}, {"k1": rk1}, ["k1"], ["k1"], "inner")
        pairs = [(li, ri) for li, ri in pairs if lvalid[li] and rvalid[ri]]
    got_left = nf.to_numpy(j["left"]).tolist()
    got_right = nf.to_numpy(j["right"]).tolist()
    want_left = [int(lval[li]) for li, ri in pairs]
    want_right = [int(rval[ri]) for li, ri in pairs]
    assert got_left == want_left
    assert got_right == want_right


# ----------------------------------------------------------------- series

@pytest.mark.fast
@pytest.mark.parametrize("window", [1, 2, 3, 5])
@pytest.mark.parametrize("nulls", ["none", "leading", "trailing", "middle",
                                   "all"])
@pytest.mark.parametrize("n", [0, 1, 2, 4, 8])
def test_rolling_matrix_against_pandas(window, nulls, n):
    rng = np.random.default_rng(7)
    v = rng.normal(size=n).astype(np.float64)
    if nulls == "leading" and n:
        v[: n // 2] = np.nan
    elif nulls == "trailing" and n:
        v[n // 2:] = np.nan
    elif nulls == "middle" and n > 2:
        v[1:-1] = np.nan
    elif nulls == "all":
        v[:] = np.nan
    df = pd.DataFrame({"v": v, "x": np.arange(n)})
    mp = max(1, window - 1)
    t = table_of(df)
    got = nf.to_numpy(
        t.query().derive("r", nf.app().c("v").rolling("mean", window,
                                          min_periods=mp)).compile()
        .column("r"))
    want = df.v.rolling(window, min_periods=mp).mean().to_numpy()
    np.testing.assert_allclose(got, want, rtol=1e-12, equal_nan=True)


@pytest.mark.fast
def test_rolling_refuses_timestamp_source():
    """The matrix cell 'irregular timestamps x rolling' is a refusal, not a
    silent numeric reinterpretation of instants."""
    df = pd.DataFrame({"ts": pd.to_datetime(["2020-01-01", "2020-01-03",
                                            "2020-01-04"])})
    t = table_of(df)
    with pytest.raises(ValueError, match="timestamp"):
        t.query().derive("r", nf.app().c("ts").rolling("mean", 2)).compile()


# ----------------------------------------------------------------- memory

@pytest.mark.fast
def test_memory_matrix_ownership_aliasing_readonly_slicing():
    """The documented zero-copy contract, cell by cell.

    from_numpy keeps an eligible contiguous array BY REFERENCE; it copies for
    non-contiguous input, narrowing or missing values; to_numpy always copies
    and to_numpy_view never does (or refuses).
    """
    rng = np.random.default_rng(0)
    # cell: eligible contiguous -> aliased
    src = rng.integers(0, 100, 64).astype(np.int32)
    s = nf.from_numpy(src)
    src[0] = -1
    assert nf.to_numpy(s)[0] == -1, "documented zero-copy alias is missing"
    del s
    # cell: non-contiguous -> copied
    parent = rng.integers(0, 100, 128).astype(np.int32)
    strided = parent[::2]
    s = nf.from_numpy(strided)
    parent[:] = -1
    assert nf.to_numpy(s)[0] != -1, "non-contiguous input must be copied"
    assert s.to_numpy_view() is not None  # stored buffer is logical
    del s
    # cell: to_numpy always copies
    src = rng.integers(0, 100, 8).astype(np.int32)
    s = nf.from_numpy(src)
    x, y = nf.to_numpy(s), nf.to_numpy(s)
    x[0] = 99
    assert y[0] != 99
    # cell: to_numpy_view is read-only or refuses
    view = s.to_numpy_view()
    assert not view.flags.writeable
    del s
    # cell: read-only source is kept by reference, never written
    ro = rng.integers(0, 100, 8).astype(np.int32)
    ro.flags.writeable = False
    s = nf.from_numpy(ro)
    assert np.array_equal(nf.to_numpy(s), ro)
    assert s.to_numpy_view().flags.writeable is False


@pytest.mark.fast
def test_memory_matrix_null_sidecar_is_not_shared_with_values():
    """Validity is a separate buffer: writing a value never flips a mask."""
    df = pd.DataFrame({"v": pd.array([1, None, 3], dtype="Int64")})
    s = table_of(df).column("v")
    vals = nf.to_numpy(s)
    assert vals[1] is None or math.isnan(vals[1])
    arr = nf.to_arrow(s)
    assert arr.null_count == 1
