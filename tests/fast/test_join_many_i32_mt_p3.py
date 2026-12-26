# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""P3.1 parallel native many-to-many int32 join contract tests.

The parallel kernel (`nf_join_many_i32_mt`) must be bit-identical to the
serial kernel for the plain all-valid one-int32-key inner/left shape:
probe order primary, right input order inside each duplicate key, exact
validity on left misses. These tests exercise both public routing and the
raw FFI error/scratch contract.
"""
import ctypes
from pathlib import Path
import sys

import numpy as np
import pytest

APP_DIR = str(Path(__file__).resolve().parents[1] / "src")
INT32_MIN = -2147483648
INT32_MAX = 2147483647


@pytest.fixture(scope="module")
def nf():
    if APP_DIR not in sys.path:
        sys.path.insert(0, APP_DIR)
    import numfast as _nf
    _nf.get_kernel(fresh=True)
    return _nf


def _s(nf, arr, name="c"):
    return nf.from_numpy(np.ascontiguousarray(arr, dtype=np.int32), name=name)


def _run(nf, lk, lv, rk, rv, how="inner", threads=16):
    o = nf.join([_s(nf, lk, "k")], _s(nf, lv, "v"),
                [_s(nf, rk, "rk")], _s(nf, rv, "rv"),
                how=how, threads=threads)
    out = [np.array(nf.to_numpy(o["keys"]), copy=True),
           np.array(nf.to_numpy(o["left"]), copy=True),
           np.array(nf.to_numpy(o["right"]), copy=True)]
    if how == "left":
        out.append(np.array(nf.to_numpy(o["valid"]), copy=True))
    return out, o


def _assert_equal_to_serial(nf, lk, lv, rk, rv, threads=(2, 4, 16, 20)):
    for how in ("inner", "left"):
        ref, ref_o = _run(nf, lk, lv, rk, rv, how=how, threads=1)
        assert ref_o["backend"] == "join-many-i32 (hash fanout)"
        for t in threads:
            got, got_o = _run(nf, lk, lv, rk, rv, how=how, threads=t)
            assert got_o["backend"] == "join-many-i32 (hash fanout)"
            assert len(got) == len(ref)
            for idx, (a, b) in enumerate(zip(got, ref)):
                assert a.dtype == b.dtype
                assert a.shape == b.shape, (how, t, idx, a.shape, b.shape)
                assert np.array_equal(a, b), (how, t, idx)


def test_random_many_to_many_matches_serial(nf):
    rs = np.random.RandomState(42)
    n, m, d = 70000, 12000, 4000
    lk = rs.randint(0, d, size=n).astype(np.int32)
    rk = rs.randint(0, d, size=m).astype(np.int32)
    lv = rs.randint(0, 1 << 20, size=n).astype(np.int32)
    rv = rs.randint(0, 1 << 20, size=m).astype(np.int32)
    _assert_equal_to_serial(nf, lk, lv, rk, rv)


def test_skew_missing_and_extremes_match_serial(nf):
    rs = np.random.RandomState(42)
    # Heavy fanout on key 7, but bounded number of matching left rows.
    n, m = 70000, 5000
    lk = rs.randint(10, 100000, size=n).astype(np.int32)
    lk[:100] = 7
    rk = np.full(m, 7, dtype=np.int32)
    rk[:1000] = rs.randint(10, 100000, size=1000).astype(np.int32)
    lv = np.arange(n, dtype=np.int32)
    rv = np.arange(m, dtype=np.int32)
    _assert_equal_to_serial(nf, lk, lv, rk, rv)

    keys = np.array([INT32_MIN, INT32_MAX, -1, 0, 1], dtype=np.int32)
    lk2 = rs.choice(keys, size=65536).astype(np.int32)
    rk2 = rs.choice(keys, size=200).astype(np.int32)
    lv2 = rs.randint(-(1 << 30), 1 << 30, size=65536).astype(np.int32)
    rv2 = rs.randint(-(1 << 30), 1 << 30, size=200).astype(np.int32)
    _assert_equal_to_serial(nf, lk2, lv2, rk2, rv2)


def test_large_fanout_matches_serial(nf):
    rs = np.random.RandomState(42)
    n, m = 65536, 2000
    lk = rs.randint(100, 10000, size=n).astype(np.int32)
    lk[:100] = 42
    rk = np.full(m, 42, dtype=np.int32)
    lv = rs.randint(0, 1000, size=n).astype(np.int32)
    rv = np.arange(m, dtype=np.int32)
    _assert_equal_to_serial(nf, lk, lv, rk, rv)


def test_huge_single_key_fanout_matches_serial(nf):
    # One key with 20,000 duplicate right rows and 50 matching left rows:
    # 1,000,000 inner output rows; right input order must be preserved.
    rs = np.random.RandomState(42)
    n, m = 65536, 20000
    lk = rs.randint(100, 10000, size=n).astype(np.int32)
    lk[:50] = 7
    rk = np.full(m, 7, dtype=np.int32)
    lv = np.arange(n, dtype=np.int32)
    rv = np.arange(m, dtype=np.int32)
    for how in ("inner", "left"):
        ref, _ = _run(nf, lk, lv, rk, rv, how=how, threads=1)
        assert ref[0].size == (1_000_000 if how == "inner" else 1_065_486)
        assert ref[2][:m].tolist() == list(range(m))
        for t in (4, 16):
            got, _ = _run(nf, lk, lv, rk, rv, how=how, threads=t)
            assert all(np.array_equal(a, b) for a, b in zip(got, ref))


def test_duplicate_after_prefix_still_uses_many_to_many(nf):
    rs = np.random.RandomState(42)
    n, m = 65536, 6000
    rk = np.arange(m, dtype=np.int32)
    rk[5000] = rk[0]  # first 4096 build keys are unique
    lk = rs.randint(0, m, size=n).astype(np.int32)
    lv = np.arange(n, dtype=np.int32)
    rv = np.arange(m, dtype=np.int32)
    _assert_equal_to_serial(nf, lk, lv, rk, rv)


def _mt_shard(key, low_mask):
    h = ((int(key) & 0xffffffff) * 0x9E3779B97F4A7C15) & 0xffffffffffffffff
    return (h >> 32) & low_mask


def test_shard_overflow_falls_back_serially(nf):
    # m=2000 -> cap=4096, P=4, shard_cap=1024. Put >1024 distinct keys in
    # shard 0 to force the serial full-table fallback, plus an early
    # duplicate so the public dispatcher enters the many-to-many lane.
    same = [k for k in range(1, 60000) if _mt_shard(k, 7) == 0][:1035]
    other = list(range(-1000000, -999000))
    rk = np.array(same + other[:2000 - len(same)], dtype=np.int32)
    rk[1] = rk[0]
    rs = np.random.RandomState(42)
    lk = np.array([same[i % len(same)] for i in range(0, 65536)], dtype=np.int32)
    lk = np.where(rs.rand(65536) < 0.2, lk, rs.randint(0, 2000, size=65536).astype(np.int32))
    lv = np.arange(65536, dtype=np.int32)
    rv = np.arange(2000, dtype=np.int32)
    _assert_equal_to_serial(nf, lk, lv, rk, rv, threads=(4, 16))


def test_unique_small_and_empty_contracts_unchanged(nf):
    # Unique build still takes the historical unique path, not many-to-many.
    rs = np.random.RandomState(42)
    m = 100000
    rk = np.arange(m, dtype=np.int32)
    rv = np.arange(m, dtype=np.int32) * 3
    lk = rs.randint(0, m, size=65536).astype(np.int32)
    lv = np.arange(65536, dtype=np.int32)
    out, o = _run(nf, lk, lv, rk, rv, how="inner", threads=16)
    assert "join-many" not in o["backend"]
    assert len(out[0]) == 65536
    # Every left key is present; result must preserve probe order.
    assert np.array_equal(out[0], lk)
    assert np.array_equal(out[1], lv)
    assert np.array_equal(out[2], lk * 3)

    # Empty sides (including duplicate build keys on the empty-probe side).
    dup_rk = np.array([5, 5, 7, 7], dtype=np.int32)
    dup_rv = np.array([10, 11, 20, 21], dtype=np.int32)
    for how in ("inner", "left"):
        empty_i = np.empty(0, dtype=np.int32)
        got, _ = _run(nf, empty_i, empty_i, dup_rk, dup_rv,
                      how=how, threads=16)
        assert all(a.size == 0 for a in got)
        got2, _ = _run(nf, np.array([5, 7], dtype=np.int32),
                       np.array([1, 2], dtype=np.int32),
                       empty_i, empty_i, how=how, threads=16)
        if how == "inner":
            assert all(a.size == 0 for a in got2)
        else:
            assert got2[0].tolist() == [5, 7]
            assert got2[1].tolist() == [1, 2]
            assert got2[2].tolist() == [0, 0]
            assert got2[3].tolist() == [False, False]


def _raw(nf, arr, name="c"):
    return nf.from_numpy(np.ascontiguousarray(arr), name=name)


def test_non_int32_payload_refused_even_with_early_duplicate(nf):
    # Regression for the pre-check bypass: an early build duplicate must
    # not skip the payload dtype validation of the unique path.
    lk = np.array([5, 5, 7], dtype=np.int32)
    lv = np.array([1, 2, 3], dtype=np.int32)
    rk = np.array([5, 5, 7], dtype=np.int32)
    rv_i64 = np.array([10, 11, 20], dtype=np.int64)
    rv_f64 = np.array([10.0, 11.0, 20.0], dtype=np.float64)
    lv_i64 = np.array([1, 2, 3], dtype=np.int64)
    lv_f64 = np.array([1.0, 2.0, 3.0], dtype=np.float64)
    for how in ("inner", "left"):
        for bad_lv, bad_rv in ((lv, rv_i64), (lv, rv_f64),
                               (lv_i64, rv_i64), (lv_f64, rv_i64)):
            with pytest.raises(ValueError, match="int32"):
                nf.join([_s(nf, lk, "k")], _raw(nf, bad_lv, "v"),
                        [_s(nf, rk, "rk")], _raw(nf, bad_rv, "rv"),
                        how=how, threads=16)


def test_small_threshold_and_output_independence(nf):
    rs = np.random.RandomState(42)
    # Below the 65536-row MT threshold the wrapper keeps the serial kernel.
    n, m = 1000, 300
    lk = rs.randint(0, 100, size=n).astype(np.int32)
    rk = rs.randint(0, 100, size=m).astype(np.int32)
    lv = rs.randint(0, 1000, size=n).astype(np.int32)
    rv = rs.randint(0, 1000, size=m).astype(np.int32)
    ref, _ = _run(nf, lk, lv, rk, rv, how="left", threads=1)
    for t in (2, 16):
        got, _ = _run(nf, lk, lv, rk, rv, how="left", threads=t)
        for a, b in zip(got, ref):
            assert np.array_equal(a, b)

    # Result buffers are independent of the caller's input rows.
    lks = _s(nf, lk, "k")
    lvs = _s(nf, lv, "v")
    rks = _s(nf, rk, "rk")
    rvs = _s(nf, rv, "rv")
    o = nf.join([lks], lvs, [rks], rvs, how="left", threads=16)
    before = {c: np.array(nf.to_numpy(o[c]), copy=True)
              for c in ("keys", "left", "right", "valid")}
    # Mutate the original numpy buffers behind the input Series.
    lk[:] = -12345
    rk[:] = 12345
    for c, exp in before.items():
        assert np.array_equal(nf.to_numpy(o[c]), exp), c
    assert np.shares_memory(nf.to_numpy(o["keys"]), lk) is False


def _mt_fn(nf):
    lib = ctypes.CDLL(nf.native_info()["dll"])
    fn = lib.nf_join_many_i32_mt
    P, Z, I = ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int32
    fn.argtypes = [P, Z, P, Z, P, P, Z, P, P, P, P, I,
                   P, P, P, P, Z, P, Z]
    fn.restype = ctypes.c_int64
    return fn


def test_raw_ffi_geometry_overflow_and_contract(nf):
    fn = _mt_fn(nf)
    rk = np.array([1, 1, 2], dtype=np.int32)
    rv = np.array([10, 11, 20], dtype=np.int32)
    lk = np.array([1, 2, 1, 3], dtype=np.int32)
    lv = np.array([100, 200, 101, 300], dtype=np.int32)
    m, n, cap = 3, 4, 8
    table = np.empty(cap, dtype=np.int64)
    cursor = np.empty(cap, dtype=np.int32)
    right_pos = np.empty(m, dtype=np.int32)
    left_gid = np.empty(n, dtype=np.int32)
    chunks = np.empty(66, dtype=np.int64)
    d1 = np.empty(1, dtype=np.int32)
    du = np.empty(1, dtype=np.uint8)

    def args(emit, ok, ol, orr, ov, out_cap, nth=16, capv=cap):
        return (rk.ctypes.data, m, lk.ctypes.data, n,
                lv.ctypes.data, rv.ctypes.data, capv,
                table.ctypes.data, cursor.ctypes.data, right_pos.ctypes.data,
                left_gid.ctypes.data, emit,
                ok.ctypes.data, ol.ctypes.data, orr.ctypes.data,
                ov.ctypes.data, out_cap, chunks.ctypes.data, nth)

    # Inner total = 2*2 + 1 = 5.
    total = int(fn(*args(0, d1, d1, d1, du, 0)))
    assert total == 5
    ok = np.empty(5, dtype=np.int32)
    ol = np.empty(5, dtype=np.int32)
    orr = np.empty(5, dtype=np.int32)
    # Too-small out_cap is rejected with JOIN_GEOM (-3).
    assert int(fn(*args(0, ok, ol, orr, du, 4))) == -3
    # Exact capacity succeeds; inner does not write the dummy out_valid.
    assert int(fn(*args(0, ok, ol, orr, du, 5))) == 5
    assert ok.tolist() == [1, 1, 2, 1, 1]
    assert ol.tolist() == [100, 100, 200, 101, 101]
    assert orr.tolist() == [10, 11, 20, 10, 11]

    # Left adds one miss row for left key 3; validity is written.
    ltotal = int(fn(*args(1, d1, d1, d1, du, 0)))
    assert ltotal == 6
    lok = np.empty(6, dtype=np.int32)
    lol = np.empty(6, dtype=np.int32)
    lor = np.empty(6, dtype=np.int32)
    lov = np.empty(6, dtype=np.uint8)
    assert int(fn(*args(1, lok, lol, lor, lov, 6))) == 6
    assert lok.tolist() == [1, 1, 2, 1, 1, 3]
    assert lov.tolist() == [1, 1, 1, 1, 1, 0]
    assert lor.tolist() == [10, 11, 20, 10, 11, 0]

    # Invalid geometry / missing phase-1 metadata / nthreads=1 clamping.
    assert int(fn(*args(0, d1, d1, d1, du, 0, capv=7))) == -3
    bad = np.zeros(66, dtype=np.int64)
    saved = chunks.copy()
    chunks[:] = bad
    assert int(fn(*args(0, ok, ol, orr, du, 5))) == -3
    chunks[:] = saved
    # nthreads=0 clamps to one and reproduces the same totals.
    assert int(fn(*args(0, d1, d1, d1, du, 0, nth=0))) == 5
    assert int(fn(*args(0, ok, ol, orr, du, 5, nth=0))) == 5
    assert ok.tolist() == [1, 1, 2, 1, 1]
