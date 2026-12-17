# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""Join completeness proof set (S14 Block 4).

Contract: `_specs/numfast/S14_B4_JOIN_CONTRACT.md` (written before the code).

Covers what the historical one-key inner/left gate does not: composite keys,
TEXT keys, many-to-many, right/outer/semi/anti, NULL rules, row order and
empty sides.

Oracle: `pandas.merge(..., sort=False)` for inner/left/right/outer and an
independent set-based oracle for semi/anti. NULL-key rows follow SQL
semantics (never match) and pandas matches NaN keys, so NaN-key rows are
checked against the documented rule explicitly, never through pandas.
Fixed seed 42, stage timings printed per test.
"""

import time

import numpy as np
import pandas as pd
import pytest

import numfast as nf

HOWS = ("inner", "left", "right", "outer", "semi", "anti")


def _s(arr, name="c", validity=None):
    if isinstance(arr, list):
        arr = np.array(arr, dtype=np.int32)
    if np.asarray(arr).dtype == object and np.asarray(arr).size == 0:
        arr = np.asarray(arr, dtype="<U1")   # empty text still needs a lane
    kw = {"name": name}
    if validity is not None:
        kw["validity"] = validity
    return nf.from_numpy(np.ascontiguousarray(arr), **kw)


def _keys(spec):
    """Series or list of Series -> list."""
    return [spec] if isinstance(spec, nf.Series) else list(spec)


def _join(how, lk, lv, rk, rv, **kw):
    return nf.join(lk, lv, rk, rv, how=how, **kw)


def _out_frame(r, key_names):
    """Join result -> DataFrame with the output key columns + payloads."""
    keys = r["keys"] if isinstance(r["keys"], list) else [r["keys"]]
    d = {}
    for name, s in zip(key_names, keys):
        d[name] = nf.to_numpy(s)
    d["l"] = nf.to_numpy(r["left"])
    if "right" in r:
        d["r"] = nf.to_numpy(r["right"])
    if "valid" in r:
        d["valid"] = nf.to_numpy(r["valid"])
    return pd.DataFrame(d)


def _oracle(how, L, R, keys):
    """pandas oracle for a NON-NULL-key input (NULLs are a separate rule)."""
    if how in ("inner", "left", "right", "outer"):
        m = L.merge(R, on=keys, how=how, sort=False, indicator=True)
        m["valid"] = (m["_merge"] == "both").to_numpy()
        m = m.drop(columns=["_merge"])
        for c in ("l", "r"):
            if c in m:
                m[c] = m[c].fillna(0).astype(np.int32)
        return m
    rkeys = set(map(tuple, R[keys].itertuples(index=False, name=None)))
    keep = []
    for row in L[keys].itertuples(index=False, name=None):
        hit = tuple(row) in rkeys
        keep.append(hit if how == "semi" else not hit)
    return L[np.asarray(keep, dtype=bool)].reset_index(drop=True)


def _check(how, lk, lv, rk, rv, key_names, label=""):
    t0 = time.perf_counter()
    got = _out_frame(_join(how, lk, lv, rk, rv), key_names)
    L = pd.DataFrame({k: nf.to_numpy(x) for k, x in zip(key_names, _keys(lk))})
    L["l"] = np.asarray(nf.to_numpy(lv))
    R = pd.DataFrame({k: nf.to_numpy(x) for k, x in zip(key_names, _keys(rk))})
    R["r"] = np.asarray(nf.to_numpy(rv))
    exp = _oracle(how, L, R, key_names)
    if how == "inner":
        exp = exp.drop(columns=["valid"])   # inner has no `valid` lane
    cols = list(exp.columns)
    assert list(got.columns) == cols, (label, how, list(got.columns), cols)
    assert len(got) == len(exp), (label, how, len(got), len(exp))
    # Row ORDER is pinned by the dedicated order tests; here the invariant is
    # the multiset (pandas regroups repeated left keys, the join does not).
    got = got.sort_values(by=cols, kind="stable", ignore_index=True)
    exp = exp.sort_values(by=cols, kind="stable", ignore_index=True)
    for c in cols:
        a, b = got[c].to_numpy(), exp[c].to_numpy()
        if c == "valid" or a.dtype.kind in "iu" and b.dtype.kind in "iu":
            assert np.array_equal(a, b), (label, how, c, a, b)
        else:
            assert list(a) == list(b), (label, how, c, list(a), list(b))
    print(f"\njoin {label or how}: {time.perf_counter() - t0:.2f} ms")


def test_inner_left_right_outer_semi_anti_single_key():
    lk = _s([2, 3, 2, 9, 1], "k")
    lv = _s([20, 30, 21, 90, 10], "l")
    rk = _s([2, 5, 3, 2], "k")
    rv = _s([200, 500, 300, 201], "r")
    for how in HOWS:
        _check(how, lk, lv, rk, rv, ["k"])


def test_many_to_many_fanout_and_order():
    # probe 2 appears twice, build 2 appears three times -> 6 rows for key 2
    lk = _s([2, 2, 3], "k")
    lv = _s([10, 11, 30], "l")
    rk = _s([2, 2, 2, 3], "k")
    rv = _s([100, 101, 102, 300], "r")
    r = _join("inner", lk, lv, rk, rv)
    assert nf.to_numpy(r["keys"]).tolist() == [2, 2, 2, 2, 2, 2, 3]
    assert nf.to_numpy(r["left"]).tolist() == [10, 10, 10, 11, 11, 11, 30]
    assert nf.to_numpy(r["right"]).tolist() == [100, 101, 102, 100, 101, 102,
                                                300]
    _check("inner", lk, lv, rk, rv, ["k"], "m2m")
    for how in ("left", "right", "outer"):
        _check(how, lk, lv, rk, rv, ["k"], "m2m")


def test_composite_int_keys():
    lk = [_s([1, 1, 2, 2, 3], "i"), _s([10, 20, 10, 10, 10], "j")]
    lv = _s([1, 2, 3, 4, 5], "l")
    rk = [_s([1, 2, 2, 4], "i"), _s([20, 10, 10, 10], "j")]
    rv = _s([100, 200, 201, 400], "r")
    for how in HOWS:
        _check(how, lk, lv, rk, rv, ["i", "j"])


def test_text_keys():
    lk = _s(np.array(["b", "a", "c", "b"], dtype=object), "k")
    lv = _s([1, 2, 3, 4], "l")
    rk = _s(np.array(["c", "b", "z"], dtype=object), "k")
    rv = _s([30, 20, 90], "r")
    for how in HOWS:
        _check(how, lk, lv, rk, rv, ["k"])


def test_text_key_orders_by_value_not_by_dictionary_code():
    """A hand-built dictionary in non-sorted order must still join by value."""
    kernel = nf.get_kernel()
    left = nf.Series(kernel, "k", np.array([0, 1], dtype=np.int32), "text",
                     sidecar={"values": ["z", "a"]})   # code 0 = "z"
    right = nf.Series(kernel, "k", np.array([1, 0], dtype=np.int32), "text",
                      sidecar={"values": ["a", "z"]})   # code 0 = "a"
    r = _join("inner", left, _s([1, 2], "l"), right, _s([10, 20], "r"))
    # right row 0 = "z" (payload 10), row 1 = "a" (payload 20)
    assert nf.to_numpy(r["left"]).tolist() == [1, 2]
    assert nf.to_numpy(r["right"]).tolist() == [10, 20]
    assert nf.to_numpy(r["keys"]).tolist() == ["z", "a"]


def test_composite_mixed_lanes():
    lk = [_s([1, 1, 2], "i"),
          _s(np.array(["a", "b", "a"], dtype=object), "t"),
          _s(np.array([True, False, True]), "b")]
    lv = _s([10, 11, 20], "l")
    rk = [_s([1, 2], "i"),
          _s(np.array(["b", "a"], dtype=object), "t"),
          _s(np.array([False, True]), "b")]
    rv = _s([100, 200], "r")
    for how in ("inner", "left", "right", "outer", "semi", "anti"):
        _check(how, lk, lv, rk, rv, ["i", "t", "b"])


def test_semi_anti_keep_the_shared_code_lane():
    """TEXT codes remapped to the union rank must be read back through it."""
    L = _s(np.array(["m", "n", "m"], dtype=object), "t")
    R = _s(np.array(["a", "z"], dtype=object), "t")
    se = _join("semi", L, _s([1, 2, 3], "l"), R, _s([10, 20], "r"))
    assert nf.to_numpy(se["keys"]).tolist() == []
    an = _join("anti", L, _s([1, 2, 3], "l"), R, _s([10, 20], "r"))
    assert nf.to_numpy(an["keys"]).tolist() == ["m", "n", "m"]
    R2 = _s(np.array(["a", "n"], dtype=object), "t")
    se2 = _join("semi", L, _s([1, 2, 3], "l"), R2, _s([10, 20], "r"))
    assert nf.to_numpy(se2["keys"]).tolist() == ["n"]
    # int64 keys beyond 2^31 must not narrow in semi/anti
    big = 2 ** 40
    se3 = _join("semi", _s(np.array([big, big + 1], np.int64), "k"),
                _s([1, 2], "l"), _s(np.array([big], np.int64), "k"),
                _s([9], "r"))
    assert nf.to_numpy(se3["keys"]).tolist() == [big]


def test_null_keys_never_match():
    # invalid probe row is forced to miss even when the value coincides
    pv = _s([2, 9, 3], "k", validity=np.array([False, True, True]))
    b = _s([2, 3], "k")
    r = _join("inner", pv, _s([1, 2, 3], "l"), b, _s([20, 30], "r"))
    assert nf.to_numpy(r["keys"]).tolist() == [3]
    l = _join("left", pv, _s([1, 2, 3], "l"), b, _s([20, 30], "r"))
    assert nf.to_numpy(r["keys"]).tolist() == [3]
    assert nf.to_numpy(l["keys"]).tolist() == [2, 9, 3]
    assert nf.to_numpy(l["valid"]).tolist() == [False, False, True]
    assert nf.to_numpy(l["right"]).tolist() == [0, 0, 30]
    # invalid build row is not in the build table
    bv = _s([2, 3], "k", validity=np.array([False, True]))
    r2 = _join("inner", _s([2, 3], "k"), _s([1, 2], "l"), bv,
               _s([20, 30], "r"))
    assert nf.to_numpy(r2["keys"]).tolist() == [3]
    # right/outer keep an invalid build row once, as unmatched
    rr = _join("right", _s([3], "k"), _s([1], "l"), bv, _s([20, 30], "r"))
    # build order: the invalid build row is kept once (payload 20), then 30
    assert nf.to_numpy(rr["right"]).tolist() == [20, 30]
    assert nf.to_numpy(rr["valid"]).tolist() == [False, True]
    oo = _join("outer", _s([3], "k"), _s([1], "l"), bv, _s([20, 30], "r"))
    assert len(nf.to_numpy(oo["valid"])) == 2
    # semi drops the invalid probe row, anti keeps it
    se = _join("semi", pv, _s([1, 2, 3], "l"), b, _s([20, 30], "r"))
    assert nf.to_numpy(se["keys"]).tolist() == [3]
    an = _join("anti", pv, _s([1, 2, 3], "l"), b, _s([20, 30], "r"))
    # the general path preserves key validity: the NULL probe key stays NULL
    assert nf.to_numpy(an["keys"]).tolist() == [None, 9]


def test_composite_null_component_never_matches():
    lk = [_s([1, 1], "i"), _s([10, 20], "j", validity=np.array([False, True]))]
    rk = [_s([1, 1], "i"), _s([10, 20], "j")]
    r = _join("inner", lk, _s([1, 2], "l"), rk, _s([100, 200], "r"))
    # row 0 is NULL on j -> no match even though i/j coincide
    assert nf.to_numpy(r["left"]).tolist() == [2]


def test_empty_sides_defined():
    e = np.zeros(0, dtype=np.int32)
    lk, lv = _s([1, 2], "k"), _s([10, 20], "l")
    for how in HOWS:
        r = _join(how, lk, lv, _s(e, "k"), _s(e, "r"))
        n = 0 if how in ("inner", "right", "semi") else 2
        assert len(nf.to_numpy(r["keys"])) == n, how
        if how in ("left", "outer"):
            assert nf.to_numpy(r["valid"]).tolist() == [False, False], how
        r2 = _join(how, _s(e, "k"), _s(e, "l"), _s([1, 2], "k"), _s([10, 20], "r"))
        n2 = 0 if how in ("inner", "left", "semi", "anti") else 2
        assert len(nf.to_numpy(r2["keys"])) == n2, how
    r = _join("inner", _s(e, "k"), _s(e, "l"), _s(e, "k"), _s(e, "r"))
    assert len(nf.to_numpy(r["left"])) == 0


def test_fuzz_vs_pandas_seed_42():
    rng = np.random.default_rng(42)
    bad = 0
    cases = 0
    for t in range(60):
        n = int(rng.integers(0, 25))
        m = int(rng.integers(0, 25))
        pk = rng.integers(-6, 6, n).astype(np.int32)
        bk = rng.integers(-6, 6, m).astype(np.int32)   # duplicates allowed
        pv = rng.integers(1, 50, n).astype(np.int32)
        bv = rng.integers(1, 50, m).astype(np.int32)
        pj = rng.integers(0, 4, n).astype(np.int32)
        bj = rng.integers(0, 4, m).astype(np.int32)
        pt = rng.choice(np.array(["a", "b", "c", ""], dtype=object), n)
        bt = rng.choice(np.array(["a", "b", "c", ""], dtype=object), m)
        shapes = [
            ("single", [_s(pk, "k")], [_s(bk, "k")], ["k"]),
            ("comp", [_s(pk, "i"), _s(pj, "j")], [_s(bk, "i"), _s(bj, "j")],
             ["i", "j"]),
            ("text", [_s(pt, "t")], [_s(bt, "t")], ["t"]),
            ("mix", [_s(pk, "i"), _s(pt, "t")],
             [_s(bk, "i"), _s(bt, "t")], ["i", "t"]),
        ]
        for label, lk, rk, kn in shapes:
            for how in HOWS:
                cases += 1
                try:
                    _check(how, lk, _s(pv, "l"), rk, _s(bv, "r"), kn,
                           f"fuzz{t}/{label}")
                except AssertionError:
                    bad += 1
                    if bad > 3:
                        raise
    assert bad == 0, f"{bad}/{cases} fuzz cases mismatched"


def test_refusals():
    k = _s([1, 2], "k")
    v = _s([1, 2], "v")
    with pytest.raises(ValueError, match="NumFast Series"):
        nf.join(np.array([1], np.int32), v, k, v)
    with pytest.raises(ValueError, match="num join-key semantics|join key"):
        nf.join(_s(np.array([1.0, 2.0]), "k"), v, k, v)
    with pytest.raises(ValueError, match="TEXT on one side"):
        nf.join(_s(np.array(["a"], dtype=object), "k"), v, k, v)
    with pytest.raises(ValueError, match="share ONE lane"):
        nf.join(_s(np.array([1], np.int64), "k"), v, k, v)
    with pytest.raises(ValueError, match="how must be"):
        nf.join(k, v, k, v, how="cross")
    with pytest.raises(ValueError, match="threads must be"):
        nf.join(k, v, k, v, threads=0)
    with pytest.raises(ValueError, match="length mismatch"):
        nf.join(k, _s([1], "v"), k, v)
    with pytest.raises(ValueError, match="length mismatch"):
        nf.join(k, v, k, _s([1], "v"))
    with pytest.raises(ValueError, match="at least one key"):
        nf.join([], v, k, v)
    with pytest.raises(ValueError, match="needs a NumFast Series"):
        nf.join([k, np.array([1])], v, [k, k], v)
    with pytest.raises(ValueError, match="same key column count"):
        nf.join([k, k], v, k, v)
    with pytest.raises(ValueError, match="int32"):
        nf.join(k, _s(np.array([1, 2], np.int64), "v"), k, _s([3, 4], "v"))
