# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""Public Join contract gate: nf.join(...) thin over the Join Extension.

Contract (fixed, 0.2.2): one int32 key; inner drops misses (probe-order
compacted survivors) and left keeps every probe row with a `valid` bool
mask (miss -> right payload 0, valid False); output keys are the probe
keys. Build keys MUST be unique over valid rows (dupes -> ValueError "not
unique"); probe keys may repeat. Invalid build rows are excluded from the
table; invalid probe rows are forced to miss (never undefined). Empty
inputs are defined (empty build -> inner 0 rows / left all-invalid;
empty probe -> 0-row outputs). Non-Series and non-int32 (incl. int64)
inputs are refused with a fix. No composite keys. Backend reported per
call (native when available, proven NumPy when disabled); results are
backend-identical.
Gates: pandas-merge oracle (inner + left, fixed + fuzz seed 42); native /
NUMFAST_NATIVE_DISABLE=1 parity; fixed seed 42, stage breakdown (ms)
printed per run.
"""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

APP_DIR = str(Path(__file__).resolve().parents[1] / "src")


@pytest.fixture(scope="module")
def nf():
    if APP_DIR not in sys.path:
        sys.path.insert(0, APP_DIR)
    import numfast as _nf
    _nf.get_kernel(fresh=True)
    return _nf


def _s(nf, arr, name="c", validity=None):
    if isinstance(arr, list):
        # Bare lists are test shorthand for int32 keys; explicit np arrays
        # keep their dtype (so the int64/float refusal cases stay real).
        arr = np.array(arr, dtype=np.int32)
    kw = {"name": name}
    if validity is not None:
        kw["validity"] = validity
    return nf.from_numpy(np.ascontiguousarray(arr), **kw)


def _oracle_inner(lk, lv, rk, rv):
    left = pd.DataFrame({"k": np.asarray(lk), "l": np.asarray(lv)})
    right = pd.DataFrame({"k": np.asarray(rk), "r": np.asarray(rv)})
    m = left.merge(right, on="k", how="inner", sort=False)
    return (m["k"].to_numpy(dtype=np.int32), m["l"].to_numpy(dtype=np.int32),
            m["r"].to_numpy(dtype=np.int32))


def _oracle_left(lk, lv, rk, rv):
    left = pd.DataFrame({"k": np.asarray(lk), "l": np.asarray(lv)})
    right = pd.DataFrame({"k": np.asarray(rk), "r": np.asarray(rv)})
    m = left.merge(right, on="k", how="left", sort=False,
                   indicator=True)
    valid = (m["_merge"] == "both").to_numpy()
    return (m["k"].to_numpy(dtype=np.int32), m["l"].to_numpy(dtype=np.int32),
            m["r"].fillna(0).to_numpy(dtype=np.int32), valid)


def test_join_in_all_and_signature(nf):
    t0 = time.perf_counter()
    assert "join" in nf.__all__ and "join" in dir(nf)
    r = nf.join(_s(nf, [2, 3], name="k"), _s(nf, [20, 30], name="v1"),
                _s(nf, [3, 4], name="rk"), _s(nf, [300, 400], name="v2"))
    assert sorted(r.keys()) == ["backend", "keys", "left", "ms", "right"]
    assert r["keys"].dtype == "int32" and r["left"].dtype == "int32"
    assert r["right"].dtype == "int32" and isinstance(r["backend"], str)
    assert isinstance(r["ms"], dict) and r["ms"]
    l = nf.join(_s(nf, [2, 3], name="k"), _s(nf, [20, 30], name="v1"),
                _s(nf, [3, 4], name="rk"), _s(nf, [300, 400], name="v2"),
                how="left")
    assert sorted(l.keys()) == ["backend", "keys", "left", "ms", "right",
                                "valid"]
    assert l["valid"].dtype == "bool"
    print(f"\njoin api stages ms: total={(time.perf_counter()-t0)*1000:.2f}")


def test_join_input_contract(nf):
    k = _s(nf, [1, 2], name="k")
    v = _s(nf, [10, 20], name="v")
    with pytest.raises(ValueError, match="NumFast Series"):
        nf.join(np.array([1, 2], dtype=np.int32), v, k, v)
    with pytest.raises(ValueError, match="NumFast Series"):
        nf.join(k, v, k, np.array([1, 2], dtype=np.int32))
    for arr in (np.array([1.0, 2.0]), np.array([True, False]),
                np.array([1, 2], dtype=np.int64)):
        with pytest.raises(ValueError, match="int32 keys"):
            nf.join(_s(nf, arr, name="k"), v, k, v)
    with pytest.raises(ValueError, match="int32 keys"):
        nf.join(k, v, k, _s(nf, np.array(["a", "b"], dtype=object)))
    with pytest.raises(ValueError, match="how must be"):
        nf.join(k, v, k, v, how="outer")
    with pytest.raises(ValueError, match="threads must be"):
        nf.join(k, v, k, v, threads=0)
    with pytest.raises(ValueError, match="equal-length"):
        nf.join(k, _s(nf, [1, 2, 3], name="v"), k, v)
    with pytest.raises(ValueError, match="equal-length"):
        nf.join(k, v, k, _s(nf, [1], name="v"))


def test_join_inner_vs_pandas_oracle(nf):
    t0 = time.perf_counter()
    lk = np.array([1, 2, 3, 2, 9], dtype=np.int32)
    lv = np.array([10, 20, 30, 40, 90], dtype=np.int32)
    rk = np.array([2, 3, 4], dtype=np.int32)
    rv = np.array([200, 300, 400], dtype=np.int32)
    r = nf.join(_s(nf, lk, name="k"), _s(nf, lv, name="v1"),
                _s(nf, rk, name="rk"), _s(nf, rv, name="v2"))
    ek, el, er = _oracle_inner(lk, lv, rk, rv)
    assert nf.to_numpy(r["keys"]).tolist() == ek.tolist() == [2, 3, 2]
    assert nf.to_numpy(r["left"]).tolist() == el.tolist() == [20, 30, 40]
    assert nf.to_numpy(r["right"]).tolist() == er.tolist() == [200, 300, 200]
    rng = np.random.default_rng(42)
    bad = 0
    for _ in range(200):
        m = int(rng.integers(0, 32))
        n = int(rng.integers(0, 32))
        B = np.unique(rng.integers(-20, 20, max(m, 1)).astype(np.int32))
        P = rng.integers(-25, 25, max(n, 1)).astype(np.int32)
        pv = rng.integers(1, 100, max(n, 1)).astype(np.int32)
        bv = rng.integers(1, 100, max(len(B), 1)).astype(np.int32)
        got = nf.join(_s(nf, P), _s(nf, pv), _s(nf, B), _s(nf, bv))
        ek, el, er = _oracle_inner(P, pv, B, bv)
        if not (np.array_equal(nf.to_numpy(got["keys"]), ek)
                and np.array_equal(nf.to_numpy(got["left"]), el)
                and np.array_equal(nf.to_numpy(got["right"]), er)):
            bad += 1
    assert bad == 0, f"{bad}/200 inner vs pandas mismatch"
    print(f"\njoin inner stages ms: total={(time.perf_counter()-t0)*1000:.2f}")


def test_join_left_vs_pandas_oracle(nf):
    t0 = time.perf_counter()
    lk = np.array([1, 2, 3, 2], dtype=np.int32)
    lv = np.array([10, 20, 30, 40], dtype=np.int32)
    rk = np.array([2, 3, 4], dtype=np.int32)
    rv = np.array([200, 300, 400], dtype=np.int32)
    r = nf.join(_s(nf, lk, name="k"), _s(nf, lv, name="v1"),
                _s(nf, rk, name="rk"), _s(nf, rv, name="v2"), how="left")
    assert nf.to_numpy(r["keys"]).tolist() == [1, 2, 3, 2]
    assert nf.to_numpy(r["right"]).tolist() == [0, 200, 300, 200]
    assert nf.to_numpy(r["valid"]).tolist() == [False, True, True, True]
    rng = np.random.default_rng(42)
    bad = 0
    for _ in range(200):
        m = int(rng.integers(0, 32))
        n = int(rng.integers(0, 32))
        B = np.unique(rng.integers(-20, 20, max(m, 1)).astype(np.int32))
        P = rng.integers(-25, 25, max(n, 1)).astype(np.int32)
        pv = rng.integers(1, 100, max(n, 1)).astype(np.int32)
        bv = rng.integers(1, 100, max(len(B), 1)).astype(np.int32)
        got = nf.join(_s(nf, P), _s(nf, pv), _s(nf, B), _s(nf, bv),
                      how="left")
        ek, el, er, ev = _oracle_left(P, pv, B, bv)
        if not (np.array_equal(nf.to_numpy(got["keys"]), ek)
                and np.array_equal(nf.to_numpy(got["left"]), el)
                and np.array_equal(nf.to_numpy(got["right"]), er)
                and np.array_equal(nf.to_numpy(got["valid"]), ev)):
            bad += 1
    assert bad == 0, f"{bad}/200 left vs pandas mismatch"
    print(f"\njoin left stages ms: total={(time.perf_counter()-t0)*1000:.2f}")


def test_join_empty_inputs_defined(nf):
    e = np.zeros(0, dtype=np.int32)
    k = _s(nf, [1, 2], name="k")
    v = _s(nf, [10, 20], name="v")
    # empty build: inner 0 rows; left all-invalid
    r = nf.join(k, v, _s(nf, e, name="rk"), _s(nf, e, name="rv"))
    assert len(nf.to_numpy(r["keys"])) == 0
    assert len(nf.to_numpy(r["left"])) == 0
    l = nf.join(k, v, _s(nf, e, name="rk"), _s(nf, e, name="rv"),
                how="left")
    assert nf.to_numpy(l["keys"]).tolist() == [1, 2]
    assert nf.to_numpy(l["right"]).tolist() == [0, 0]
    assert not nf.to_numpy(l["valid"]).any()
    # empty probe: 0-row outputs, left keeps a length-0 valid mask
    r2 = nf.join(_s(nf, e, name="k"), _s(nf, e, name="v"),
                 _s(nf, [1], name="rk"), _s(nf, [5], name="rv"))
    assert len(nf.to_numpy(r2["keys"])) == 0
    l2 = nf.join(_s(nf, e, name="k"), _s(nf, e, name="v"),
                 _s(nf, [1], name="rk"), _s(nf, [5], name="rv"),
                 how="left")
    assert len(nf.to_numpy(l2["keys"])) == 0
    assert len(nf.to_numpy(l2["valid"])) == 0


def test_join_dupe_build_refused(nf):
    dup = np.array([5, 5, 7], dtype=np.int32)
    with pytest.raises(ValueError, match="not unique"):
        nf.join(_s(nf, [5], name="k"), _s(nf, [1], name="v"),
                _s(nf, dup, name="rk"),
                _s(nf, [1, 2, 3], name="rv"))


def test_join_validity_never_matches(nf):
    # invalid probe rows forced to miss even when the value matches
    pv = _s(nf, np.array([20, 99, 10], dtype=np.int32),
            validity=np.array([False, True, True]))
    b = _s(nf, np.array([10, 20, 30], dtype=np.int32))
    r = nf.join(pv, _s(nf, [1, 2, 3]), b, _s(nf, [100, 200, 300]))
    assert nf.to_numpy(r["keys"]).tolist() == [10]
    l = nf.join(pv, _s(nf, [1, 2, 3]), b, _s(nf, [100, 200, 300]),
                how="left")
    assert nf.to_numpy(l["keys"]).tolist() == [20, 99, 10]
    assert nf.to_numpy(l["valid"]).tolist() == [False, False, True]
    assert nf.to_numpy(l["right"]).tolist() == [0, 0, 100]
    # invalid build rows excluded from the table (never match)
    bv = _s(nf, np.array([10, 20, 30], dtype=np.int32),
            validity=np.array([True, False, True]))
    p = _s(nf, np.array([20, 10, 30], dtype=np.int32))
    r2 = nf.join(p, _s(nf, [1, 2, 3]), bv, _s(nf, [100, 200, 300]))
    assert nf.to_numpy(r2["keys"]).tolist() == [10, 30]


def test_join_native_and_disabled_parity(nf, monkeypatch):
    t0 = time.perf_counter()
    lk = np.array([1, 2, 3, 2, 7], dtype=np.int32)
    lv = np.array([10, 20, 30, 40, 70], dtype=np.int32)
    rk = np.array([2, 3, 4], dtype=np.int32)
    rv = np.array([200, 300, 400], dtype=np.int32)
    args = (_s(nf, lk, name="k"), _s(nf, lv, name="v1"),
            _s(nf, rk, name="rk"), _s(nf, rv, name="v2"))
    native_inner = nf.join(*args, how="inner")
    native_left = nf.join(*args, how="left")
    assert native_inner["backend"] != "numpy"
    monkeypatch.setenv("NUMFAST_NATIVE_DISABLE", "1")
    assert nf.native_info()["disabled"] is True
    dis_inner = nf.join(*args, how="inner")
    dis_left = nf.join(*args, how="left")
    assert dis_inner["backend"] == "numpy"
    assert dis_left["backend"] == "numpy"
    for key in ("keys", "left", "right"):
        assert np.array_equal(nf.to_numpy(dis_inner[key]),
                              nf.to_numpy(native_inner[key]))
        assert np.array_equal(nf.to_numpy(dis_left[key]),
                              nf.to_numpy(native_left[key]))
    assert np.array_equal(nf.to_numpy(dis_left["valid"]),
                          nf.to_numpy(native_left["valid"]))
    print(f"\njoin parity stages ms: total={(time.perf_counter()-t0)*1000:.2f}")
