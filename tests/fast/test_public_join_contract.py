# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""Public Join contract gate: nf.join(...) thin over the Join Extension.

Contract (fixed, 0.2.2; int64 key lane added via native_i64, ADR-007
option A): ONE key column of int32 or int64; payloads stay int32-only.
Inner drops misses (probe-order compacted survivors) and left keeps every
probe row with a `valid` bool mask (miss -> right payload 0, valid False);
output keys are the probe keys and follow the key lane dtype. Build keys
MUST be unique over valid rows (dupes -> ValueError "not unique"); probe
keys may repeat. Both key sides must share ONE width (heterogeneous
int32+int64 -> ValueError "SAME width"). Invalid build rows are excluded
from the table; invalid probe rows are forced to miss (never undefined).
Empty inputs are defined (empty build -> inner 0 rows / left all-invalid;
empty probe -> 0-row outputs). Non-Series and non-(int32|int64) keys
(float/bool/text) are refused with a fix; int64 payloads are refused
(int32-only) with a fix. No composite keys. Backend reported per call
(native when available, proven NumPy when disabled); results are
backend-identical.

Historical: this gate was int32-keys-only (non-int32 incl. int64 refused).
Superseded by the native_i64 lane; the int32 payload rule is unchanged.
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
    # int64 KEYS are a supported lane (native_i64, ADR-007 option A);
    # S14-B4 adds TEXT and bool keys through the general join, so only
    # float (no join-key semantics) still refuses.
    with pytest.raises(ValueError, match="join key"):
        nf.join(_s(nf, np.array([1.0, 2.0]), name="k"), v, k, v)
    for arr in (np.array([True, False]),
                np.array(["a", "b"], dtype=object)):
        r = nf.join(_s(nf, arr, name="k"), _s(nf, [10, 20], name="v1"),
                    _s(nf, arr, name="rk"), _s(nf, [30, 40], name="v2"))
        assert len(nf.to_numpy(r["left"])) == 2
    # VALUES stay int32-only: int64 payloads are not a supported lane.
    with pytest.raises(ValueError, match="int32"):
        nf.join(k, _s(nf, np.array([10, 20], dtype=np.int64), name="v"), k, v)
    # both key sides must share ONE lane; mixed width refuses loudly.
    with pytest.raises(ValueError, match="share ONE lane"):
        nf.join(_s(nf, np.array([1, 2], dtype=np.int64), name="k"), v, k, v)
    # S14-B4: outer is a real join now; an unknown name still refuses.
    with pytest.raises(ValueError, match="how must be"):
        nf.join(k, v, k, v, how="cross")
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


def test_join_dupe_build_is_many_to_many(nf):
    """S14-B4: a non-unique build side fans out instead of refusing."""
    dup = np.array([5, 5, 7], dtype=np.int32)
    r = nf.join(_s(nf, [5], name="k"), _s(nf, [1], name="v"),
                _s(nf, dup, name="rk"), _s(nf, [1, 2, 3], name="rv"))
    assert nf.to_numpy(r["keys"]).tolist() == [5, 5]
    assert nf.to_numpy(r["left"]).tolist() == [1, 1]
    assert nf.to_numpy(r["right"]).tolist() == [1, 2]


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


def test_join_native_disabled_is_a_named_error(nf, monkeypatch):
    """S8: NUMFAST_NATIVE_DISABLE leaves no NumPy join lane to fall back to."""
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
    assert native_left["backend"] != "numpy"
    monkeypatch.setenv("NUMFAST_NATIVE_DISABLE", "1")
    assert nf.native_info()["disabled"] is True
    with pytest.raises(RuntimeError, match="join native backend unavailable"):
        nf.join(*args, how="inner")
    with pytest.raises(RuntimeError, match="join native backend unavailable"):
        nf.join(*args, how="left")
    print(f"\njoin disabled-error stages ms: total={(time.perf_counter()-t0)*1000:.2f}")


# ---------------------------------------------------------------------------
# int64 key lane (native_i64, ADR-007 option A). The int32 lane above is
# untouched; these pin the second lane to the SAME public contract.
# ---------------------------------------------------------------------------

def _i(nf, arr, name="k"):
    return _s(nf, np.asarray(arr, dtype=np.int64), name=name)


def test_join_i64_inner_left_vs_pandas(nf):
    import pandas as pd
    lk = [1, 1, 2, 3, 3, 4, -7]
    lv = [10, 11, 20, 30, 31, 40, 70]
    rk = [2, 3, 5, -7]
    rv = [200, 300, 500, 700]
    L = pd.DataFrame({"k": lk, "v": lv})
    R = pd.DataFrame({"k": rk, "w": rv})
    r = nf.join(_i(nf, lk), _s(nf, lv, name="v1"), _i(nf, rk), _s(nf, rv, name="v2"),
                how="inner")
    assert r["keys"].dtype == "int64"
    got = pd.DataFrame({"k": np.asarray(nf.to_numpy(r["keys"]), dtype=np.int64),
                        "v": np.asarray(nf.to_numpy(r["left"]), dtype=np.int64),
                        "w": np.asarray(nf.to_numpy(r["right"]), dtype=np.int64)})
    exp = L.merge(R, on="k", how="inner").astype(
        {"k": np.int64, "v": np.int64, "w": np.int64}).sort_values(
            ["k", "v"], ignore_index=True)
    assert got.sort_values(["k", "v"], ignore_index=True).equals(exp)
    assert str(r["backend"]).endswith("i64")


def test_join_i64_left_valid_mask(nf):
    lk, rk = [1, 2, 3, 4], [2, 3]
    r = nf.join(_i(nf, lk), _s(nf, [1, 2, 3, 4], name="v1"), _i(nf, rk),
                _s(nf, [20, 30], name="v2"), how="left")
    assert r["keys"].dtype == "int64" and r["valid"].dtype == "bool"
    assert list(np.asarray(nf.to_numpy(r["valid"])).astype(int)) == [0, 1, 1, 0]
    assert list(np.asarray(nf.to_numpy(r["keys"]))) == lk


def test_join_i64_boundaries(nf):
    big = np.array([-(2 ** 63), -1, 0, 1, 2 ** 63 - 1], dtype=np.int64)
    rb = np.array([0], dtype=np.int64)
    r = nf.join(_i(nf, big), _s(nf, [1, 2, 3, 4, 5], name="v1"), _i(nf, rb),
                _s(nf, [9], name="v2"), how="inner")
    assert list(np.asarray(nf.to_numpy(r["keys"]))) == [0]
    r2 = nf.join(_i(nf, big), _s(nf, [1, 2, 3, 4, 5], name="v1"), _i(nf, rb),
                 _s(nf, [9], name="v2"), how="left")
    assert list(np.asarray(nf.to_numpy(r2["keys"])).astype(np.int64)) == list(big)
    assert list(np.asarray(nf.to_numpy(r2["valid"])).astype(int)) == [0, 0, 1, 0, 0]


def test_join_i64_probe_dupes_and_build_dupes(nf):
    # probe keys may repeat: one output row per probe row
    r = nf.join(_i(nf, [5, 5, 6]), _s(nf, [1, 2, 3], name="v1"), _i(nf, [5, 6]),
                _s(nf, [50, 60], name="v2"), how="inner")
    assert list(np.asarray(nf.to_numpy(r["keys"]))) == [5, 5, 6]
    # S14-B4: build dupes are the documented many-to-many fan-out now
    r2 = nf.join(_i(nf, [7]), _s(nf, [1], name="v1"), _i(nf, [7, 7]),
                 _s(nf, [70, 71], name="v2"))
    assert list(np.asarray(nf.to_numpy(r2["right"]))) == [70, 71]


def test_join_i64_empty_and_allmiss(nf):
    r = nf.join(_i(nf, []), _s(nf, [], name="v1"), _i(nf, [1, 2]),
                _s(nf, [10, 20], name="v2"), how="inner")
    assert len(r["keys"]) == 0
    r2 = nf.join(_i(nf, []), _s(nf, [], name="v1"), _i(nf, [1, 2]),
                 _s(nf, [10, 20], name="v2"), how="left")
    assert len(r2["keys"]) == 0
    r3 = nf.join(_i(nf, [9, 9]), _s(nf, [1, 2], name="v1"), _i(nf, [1, 2]),
                 _s(nf, [10, 20], name="v2"), how="left")
    assert list(np.asarray(nf.to_numpy(r3["valid"])).astype(int)) == [0, 0]
    assert len(nf.join(_i(nf, [9, 9]), _s(nf, [1, 2], name="v1"), _i(nf, [1, 2]),
                       _s(nf, [10, 20], name="v2"), how="inner")["keys"]) == 0


def test_join_i64_fuzz_vs_pandas(nf):
    import pandas as pd
    rng = np.random.default_rng(42)
    cases = 1000
    for t in range(cases):
        nb = int(rng.integers(1, 40))
        npb = int(rng.integers(0, 60))
        pool = rng.choice(np.array([-5, -1, 0, 1, 2, 7, 9, 11], dtype=np.int64),
                          size=max(nb, 4), replace=True)
        rb = rng.choice(pool, size=nb, replace=False)
        rb = np.unique(rb)
        rb = rb.astype(np.int64)
        pk = rng.choice(pool, size=npb)
        rv = rng.integers(0, 100, size=rb.size).astype(np.int32)
        lv = rng.integers(0, 100, size=pk.size).astype(np.int32)
        L = pd.DataFrame({"k": pk, "v": lv})
        R = pd.DataFrame({"k": rb, "w": rv})
        for how in ("inner", "left"):
            r = nf.join(_i(nf, pk), _s(nf, lv, name="v1"), _i(nf, rb),
                        _s(nf, rv, name="v2"), how=how)
            got = pd.DataFrame({
                "k": np.asarray(nf.to_numpy(r["keys"])).astype(np.int64),
                "v": np.asarray(nf.to_numpy(r["left"])),
                "w": np.asarray(nf.to_numpy(r["right"]))})
            exp = L.merge(R, on="k", how=how)
            if how == "inner":
                assert got.sort_values(["k", "v"], ignore_index=True).equals(
                    exp.sort_values(["k", "v"], ignore_index=True)), t
            else:
                assert len(got) == len(exp)
                assert got["k"].tolist() == exp["k"].tolist()
                assert got["w"].tolist() == [
                    (int(x) if pd.notna(x) else 0) for x in exp["w"]]
                assert np.array_equal(
                    np.asarray(nf.to_numpy(r["valid"])).astype(int),
                    exp["w"].notna().astype(int).to_numpy()), t
