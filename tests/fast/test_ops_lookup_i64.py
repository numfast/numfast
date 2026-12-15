# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""S11 Block 1: `lookup` int64 end to end (facade -> driver -> Rust kernel).

Contract (S11): build and probe keys may be int32 or int64 and must share
ONE width; positions stay int32 in the SORTED-UNIQUE build order (-1 on a
miss), `hit` is the match mask and `k` the distinct valid build count. An
int64 key above 2^31 must reach the kernel as int64: the pre-S11 driver cast
both sides to int32 and answered a wrong rank with no error.

Proofs here:
- exact ranks for INT64_MIN/MAX and values beyond float64 exactness
  (2^53 + 1, 2^63 - 1), negative/zero/duplicate/missing probe keys;
- NULL build/probe sides, empty inputs, duplicate build keys;
- an FFI spy observes the i64 kernels and re-reads the argument pointer as
  int64: had the driver narrowed, the re-read values would differ;
- the int32-only build symbol is NOT called for an int64 build;
- a missing required i64 symbol is a NAMED RuntimeError (no NumPy result).
"""

import contextlib
import ctypes
import sys
from pathlib import Path

import numpy as np
import pytest

_FORK = Path(__file__).resolve().parents[2]
APP_DIR = str(_FORK)

sys.path.insert(0, str(_FORK / "src" / "Drivers" / "CPU"))


@pytest.fixture(scope="module")
def kernel():
    from builder import MAIN

    return MAIN["build"](APP_DIR)


def _cpu_globals(a):
    """Module globals of `_lib/cpu`, reached without importing it."""
    return a["cpu_execute"].__globals__["_cpu_execute_impl"].__globals__


def _native_globals(a):
    """Module globals of the `native_cpu` instance the driver really uses."""
    return _cpu_globals(a)["_native_bsearch"].__globals__


def _bufs(a, jobs):
    return a["cpu_execute"](a["optimize"](a["compile"](jobs))["nodes"])


def _srs(a, name, arr, dtype, validity=None):
    if validity is None:
        return a["ir_series"](name, arr, dtype)
    return a["ir_series"](name, arr, dtype, validity=validity)


def _oracle(sorted_keys, probes):
    """Independent lower-bound oracle over ascending keys (-1 on miss)."""
    if sorted_keys.size == 0:
        return np.full(probes.size, -1, dtype=np.int32)
    pos = np.searchsorted(sorted_keys, probes)
    in_range = pos < sorted_keys.size
    hit = in_range & (sorted_keys[np.where(in_range, pos, 0)] == probes)
    return np.where(hit, pos, -1).astype(np.int32)


class _SymbolSpy:
    """Wrap one ctypes symbol of the loaded DLL, count calls and record args."""

    def __init__(self, native_globals, name, capture=None):
        self.g = native_globals
        self.name = name
        self.capture = capture
        self.calls = 0
        self.records = []
        self.orig = None

    def __enter__(self):
        self.orig = getattr(self.g["_lib"], self.name)
        outer = self

        def spy(*args):
            outer.calls += 1
            if outer.capture is not None:
                outer.records.append(outer.capture(args))
            return outer.orig(*args)

        setattr(self.g["_lib"], self.name, spy)
        return self

    def __exit__(self, *exc):
        setattr(self.g["_lib"], self.name, self.orig)
        return False


class _SymbolAbsent:
    """Proxy the loaded DLL so exactly one required symbol is missing."""

    def __init__(self, native_globals, name):
        self.g = native_globals
        self.name = name
        self.real = None

    def __enter__(self):
        self.real = self.g["_lib"]
        outer = self

        class _Proxy:
            def __getattr__(self, attr):
                if attr == outer.name:
                    raise AttributeError(outer.name)
                return getattr(outer.real, attr)

        self.g["_lib"] = _Proxy()
        return self

    def __exit__(self, *exc):
        self.g["_lib"] = self.real
        return False


@contextlib.contextmanager
def _serial_lane(ng):
    """Force the binary-search lane by disabling the hash dispatch."""
    old = ng["_HASH_MIN_PROBE_LEN"]
    ng["_HASH_MIN_PROBE_LEN"] = 1 << 62
    try:
        yield
    finally:
        ng["_HASH_MIN_PROBE_LEN"] = old


def _int64_at(ptr, n):
    """Re-read a native pointer as n int64 values (what the kernel sees)."""
    if n == 0:
        return np.zeros(0, dtype=np.int64)
    return np.frombuffer(
        (ctypes.c_int64 * n).from_address(int(ptr)), dtype=np.int64).copy()


def _lookup_jobs(a, build, probe, dtype="int64", bvalid=None, pvalid=None):
    return [_srs(a, "b", build, dtype, bvalid), _srs(a, "p", probe, dtype, pvalid),
            a["ir_lookup"]("L", "b", "p")]


# --------------------------------------------------------------- exact ranks
def test_i64_exact_ranks_extremes_and_beyond_f64(kernel):
    a = kernel.alias
    hi = np.int64(2 ** 63 - 1)   # INT64_MAX
    lo = np.int64(-(2 ** 63))    # INT64_MIN
    build = np.array([hi, 0, -(2 ** 31), 2 ** 32, 2 ** 53 + 1, lo, -1],
                     dtype=np.int64)
    probe = np.array([lo, hi, 2 ** 53 + 1, 2 ** 53, -1, 0, 2 ** 32, hi,
                      -7, 1], dtype=np.int64)
    bufs = _bufs(a, _lookup_jobs(a, build, probe))
    sorted_keys = np.sort(build)
    want = _oracle(sorted_keys, probe)
    got = np.asarray(bufs["L"])
    # the IR lane is int64 by contract; the facade narrows to int32
    assert got.dtype == np.int64
    assert np.array_equal(got, want), (got, want)
    assert np.array_equal(np.asarray(bufs["L#hit"], dtype=bool), want >= 0)
    assert int(bufs["L#k"]) == sorted_keys.size
    # spot-check the ranks are the sorted order, not the input order
    assert got[0] == 0 and got[1] == sorted_keys.size - 1
    assert got[3] == -1  # 2^53 is absent (only 2^53+1 is a key)


def test_i64_facade_exact_ranks(kernel):
    import numfast as nf

    nf.get_kernel(fresh=True)
    build = np.array([2 ** 63 - 1, 0, 2 ** 53 + 1, -(2 ** 63), 5],
                     dtype=np.int64)
    probe = np.array([5, 2 ** 53 + 1, 2 ** 53, -(2 ** 63), 0, 2 ** 63 - 1],
                     dtype=np.int64)
    r = nf.lookup(nf.from_numpy(build), nf.from_numpy(probe))
    pos = nf.to_numpy(r["positions"])
    hit = nf.to_numpy(r["hit"])
    assert pos.dtype == np.int32 and hit.dtype == bool
    assert pos.tolist() == _oracle(np.sort(build), probe).tolist()
    assert r["k"] == 5
    assert pos[hit].max() < r["k"] and (pos[~hit] == -1).all()


# ------------------------------------------------------- NULL / empty / dupes
def test_i64_null_sides(kernel):
    a = kernel.alias
    build = np.array([10, 2 ** 40, -(2 ** 40), 30], dtype=np.int64)
    bvalid = np.array([True, False, True, True])
    probe = np.array([2 ** 40, -(2 ** 40), 10, 99], dtype=np.int64)
    pvalid = np.array([False, True, True, True])
    bufs = _bufs(a, _lookup_jobs(a, build, probe, bvalid=bvalid, pvalid=pvalid))
    # valid build image: [-(2^40), 10, 30]. The IR lane does not read the
    # probe validity sidecar (the facade forces invalid probe rows to a
    # miss afterwards); the invalid probe row still ranks here.
    assert np.asarray(bufs["L"]).tolist() == [3, 0, 1, -1]
    assert np.asarray(bufs["L#hit"], dtype=bool).tolist() == [
        True, True, True, False]
    # the IR lane counts the whole build; the facade excludes invalid rows
    assert int(bufs["L#k"]) == 4


def test_i64_facade_null_sides(kernel):
    import numfast as nf

    nf.get_kernel(fresh=True)
    b = nf.from_numpy(np.array([2 ** 40, 7, -(2 ** 40)], dtype=np.int64),
                      validity=np.array([True, False, True]))
    p = nf.from_numpy(np.array([7, -(2 ** 40), 2 ** 40], dtype=np.int64),
                      validity=np.array([True, False, True]))
    r = nf.lookup(b, p)
    assert nf.to_numpy(r["positions"]).tolist() == [-1, -1, 1]
    assert nf.to_numpy(r["hit"]).tolist() == [False, False, True]
    assert r["k"] == 2


def test_i64_empty_inputs(kernel):
    a = kernel.alias
    empty = np.zeros(0, dtype=np.int64)
    keys = np.array([2 ** 40, -5], dtype=np.int64)
    # empty probe: no rows, the build is still counted
    bufs = _bufs(a, _lookup_jobs(a, keys, empty))
    assert np.asarray(bufs["L"]).size == 0
    assert int(bufs["L#k"]) == 2
    # empty build: every probe misses, k = 0
    bufs = _bufs(a, _lookup_jobs(a, empty, keys))
    assert np.asarray(bufs["L"]).tolist() == [-1, -1]
    assert not np.asarray(bufs["L#hit"], dtype=bool).any()
    assert int(bufs["L#k"]) == 0
    # both empty
    bufs = _bufs(a, _lookup_jobs(a, empty, empty))
    assert np.asarray(bufs["L"]).size == 0 and int(bufs["L#k"]) == 0


def test_i64_duplicate_build_keys_refused(kernel):
    import numfast as nf

    nf.get_kernel(fresh=True)
    with pytest.raises(ValueError, match="not unique"):
        nf.lookup(nf.from_numpy(np.array([2 ** 40, 5, 2 ** 40], dtype=np.int64)),
                  nf.from_numpy(np.array([5], dtype=np.int64)))


def test_mixed_width_refused_naming_both(kernel):
    import numfast as nf

    nf.get_kernel(fresh=True)
    with pytest.raises(ValueError, match="int32.*int64|int64.*int32"):
        nf.lookup(nf.from_numpy(np.array([1, 2], dtype=np.int32)),
                  nf.from_numpy(np.array([1], dtype=np.int64)))
    with pytest.raises(ValueError, match="int32.*int64|int64.*int32"):
        nf.lookup(nf.from_numpy(np.array([1], dtype=np.int64)),
                  nf.from_numpy(np.array([1, 2], dtype=np.int32)))


# ------------------------------------------------------------- FFI evidence
def test_i64_ffi_bsearch_lane_no_narrowing(kernel):
    a = kernel.alias
    ng = _native_globals(a)
    build = np.array([-(2 ** 63), -1, 0, 2 ** 53 + 1, 2 ** 63 - 1],
                     dtype=np.int64)
    probe = np.array([2 ** 53 + 1, -(2 ** 63), 7, 2 ** 63 - 1], dtype=np.int64)
    jobs = _lookup_jobs(a, build, probe)
    with _serial_lane(ng):
        want = _bufs(a, jobs)  # warm every optional-ABI memo
        with _SymbolSpy(ng, "nf_unique_inverse_i64",
                        capture=lambda args: _int64_at(args[0], int(args[1]))) as ub:
            with _SymbolSpy(ng, "nf_bsearch_i64",
                            capture=lambda args: (
                                _int64_at(args[0], int(args[1])),
                                _int64_at(args[2], int(args[4])))) as bs:
                with _SymbolSpy(ng, "nf_unique_sorted_i32") as us:
                    with _SymbolSpy(ng, "nf_bsearch_i32") as bs32:
                        got = _bufs(a, jobs)
    assert ub.calls == 1 and bs.calls == 1
    assert us.calls == 0 and bs32.calls == 0
    # the kernel saw the exact int64 values (a narrowing would differ)
    assert np.array_equal(ub.records[0], build)
    sorted_keys, probes_seen = bs.records[0]
    assert np.array_equal(sorted_keys, np.sort(build))
    assert np.array_equal(probes_seen, probe)
    assert np.array_equal(np.asarray(got["L"]), np.asarray(want["L"]))
    assert np.array_equal(np.asarray(got["L#hit"]), np.asarray(want["L#hit"]))


def test_i64_ffi_hash_lane(kernel):
    a = kernel.alias
    ng = _native_globals(a)
    rng = np.random.default_rng(42)
    build = np.unique(rng.integers(-(2 ** 62), 2 ** 62, 50_000,
                                  dtype=np.int64))
    probe = rng.integers(-(2 ** 62), 2 ** 62, 120_000, dtype=np.int64)
    jobs = _lookup_jobs(a, build, probe)
    want = _bufs(a, jobs)
    with _SymbolSpy(ng, "nf_hash_build_i64",
                    capture=lambda args: _int64_at(args[0], int(args[1]))) as hb:
        with _SymbolSpy(ng, "nf_hash_probe_i64",
                        capture=lambda args: _int64_at(args[3], int(args[5]))) as hp:
            with _SymbolSpy(ng, "nf_hash_build_i32") as hb32:
                with _SymbolSpy(ng, "nf_hash_probe_i32") as hp32:
                    got = _bufs(a, jobs)
    assert hb.calls == 1 and hp.calls == 1
    assert hb32.calls == 0 and hp32.calls == 0
    assert np.array_equal(hb.records[0], build)
    assert np.array_equal(hp.records[0], probe)
    assert np.array_equal(np.asarray(got["L"]), np.asarray(want["L"]))
    assert np.array_equal(np.asarray(got["L#hit"]), np.asarray(want["L#hit"]))


def test_i64_missing_symbol_is_named_no_numpy(kernel):
    a = kernel.alias
    ng = _native_globals(a)
    build = np.array([1, 2, 3], dtype=np.int64)
    probe = np.array([2, 4], dtype=np.int64)
    jobs = _lookup_jobs(a, build, probe)
    with _serial_lane(ng):
        _bufs(a, jobs)  # warm every memo against the real DLL
        with _SymbolAbsent(ng, "nf_unique_inverse_i64"):
            with pytest.raises(RuntimeError, match="nf_unique_inverse_i64"):
                _bufs(a, jobs)
        with _SymbolAbsent(ng, "nf_bsearch_i64"):
            with pytest.raises(RuntimeError, match="nf_bsearch_i64"):
                _bufs(a, jobs)
