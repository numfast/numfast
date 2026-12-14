# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""Legacy `rolling_sum` on the native Rust rolling kernels.

Owner-authorized contract unification (2026-12-14): the v1 `ir_rolling_sum`
node follows the Window contract's observation semantics (NULL skipped, a
valid NaN poisons its window, min_periods counts valid observations) and its
compute is the same `nf_rolling_sum_*` kernel `rolling_agg` uses.

Proofs here:
- a symbol spy on the loaded ctypes library observes the exact FFI symbol;
- a proxy that makes a required rolling symbol absent asserts a NAMED error
  and never a NumPy fallback result;
- NULL/NaN/empty/int64-boundary/repeated/large checks against an independent
  oracle;
- a before/after timing on seed-42 data (before = the pre-change NumPy
  sliding-window algorithm, after = the production driver branch).
"""
import time
from pathlib import Path

import numpy as np
import pytest

APP_DIR = str(Path(__file__).resolve().parents[2])


@pytest.fixture(scope="module")
def kernel():
    from builder import MAIN

    return MAIN["build"](APP_DIR)


def _cpu_globals(a):
    """Module globals of `_lib/cpu`, reached without importing it."""
    return a["cpu_execute"].__globals__["_cpu_execute_impl"].__globals__


def _native_globals(a):
    """Module globals of the `native_cpu` instance the driver really uses."""
    return _cpu_globals(a)["_native_rolling"].__globals__


def _bufs(a, jobs):
    return a["cpu_execute"](a["optimize"](a["compile"](jobs))["nodes"])


def _srs(a, name, arr, dtype, validity=None):
    if validity is None:
        return a["ir_series"](name, arr, dtype)
    return a["ir_series"](name, arr, dtype,
                          validity=[int(t) for t in np.asarray(validity)])


def _warm(a, jobs):
    """First run: fills the optional-ABI memo before a spy/absence swap."""
    return _bufs(a, jobs)


class _SymbolSpy:
    """Wrap one ctypes symbol of the loaded DLL and count its calls."""

    def __init__(self, native_globals, name):
        self.g = native_globals
        self.name = name
        self.calls = 0
        self.orig = None

    def __enter__(self):
        self.orig = getattr(self.g["_lib"], self.name)
        outer = self

        def spy(*args):
            outer.calls += 1
            return outer.orig(*args)

        setattr(self.g["_lib"], self.name, spy)
        return self

    def __exit__(self, *exc):
        setattr(self.g["_lib"], self.name, self.orig)
        return False


class _SymbolAbsent:
    """Proxy the loaded DLL so exactly one rolling symbol is missing."""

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


# ------------------------------------------------------------------ proofs

@pytest.mark.fast
def test_rolling_sum_calls_the_exact_ffi_symbol(kernel):
    a = kernel.alias
    ng = _native_globals(a)
    jobs = [_srs(a, "s", np.array([1, -2, 3, 4, -5], np.int32), "int32"),
            a["ir_rolling_sum"]("r", "s", 3, min_periods=1)]
    _warm(a, jobs)
    with _SymbolSpy(ng, "nf_rolling_sum_i32") as spy:
        _bufs(a, jobs)
    assert spy.calls == 1, spy.calls
    fjobs = [_srs(a, "s", np.array([1.5, -2.5, 3.5], np.float64), "float64"),
             a["ir_rolling_sum"]("r", "s", 2, min_periods=1)]
    _warm(a, fjobs)
    with _SymbolSpy(ng, "nf_rolling_sum_f64") as spy:
        _bufs(a, fjobs)
    assert spy.calls == 1, spy.calls


@pytest.mark.fast
def test_rolling_sum_missing_symbol_is_a_named_error(kernel):
    a = kernel.alias
    ng = _native_globals(a)
    jobs = [_srs(a, "s", np.array([1, 2, 3], np.int32), "int32"),
            a["ir_rolling_sum"]("r", "s", 2, min_periods=1)]
    _warm(a, jobs)
    saved = ng["_rolling_ok"]
    try:
        ng["_rolling_ok"] = None
        with _SymbolAbsent(ng, "nf_rolling_sum_i32"):
            with pytest.raises(ValueError,
                               match="native rolling capability is missing"):
                _bufs(a, jobs)
    finally:
        ng["_rolling_ok"] = saved


@pytest.mark.fast
def test_rolling_sum_null_is_skipped_nan_poisons(kernel):
    """NULL rows contribute nothing; a valid NaN still poisons its window."""
    a = kernel.alias
    jobs = [_srs(a, "s", np.array([1.0, np.nan, 3.0, 4.0], np.float64),
                 "float64", validity=[1, 1, 1, 0]),
            a["ir_rolling_sum"]("r", "s", 2, min_periods=1)]
    got = np.asarray(_bufs(a, jobs)["r"])
    # row 2: [NaN, 3] -> NaN; row 3: [3, NULL] -> 3 (NULL skipped)
    assert got[0] == 1.0
    assert np.isnan(got[1]) and np.isnan(got[2])
    assert got[3] == 3.0
    # min_periods counts only valid observations
    jobs2 = [_srs(a, "s", np.array([1.0, 2.0, 3.0], np.float64), "float64",
                  validity=[0, 1, 1]),
             a["ir_rolling_sum"]("r", "s", 2, min_periods=2)]
    got2 = np.asarray(_bufs(a, jobs2)["r"])
    assert np.isnan(got2[0]) and np.isnan(got2[1])
    assert got2[2] == 5.0


@pytest.mark.fast
def test_rolling_sum_empty_inputs(kernel):
    a = kernel.alias
    for dtype, val in (("int32", np.zeros(0, np.int32)),
                       ("int64", np.zeros(0, np.int64)),
                       ("float64", np.zeros(0, np.float64))):
        got = np.asarray(_bufs(a, [_srs(a, "s", val, dtype),
                                  a["ir_rolling_sum"]("r", "s", 3,
                                                      min_periods=1)])["r"])
        assert got.size == 0


@pytest.mark.fast
def test_rolling_sum_int64_boundaries_are_exact_or_refused(kernel):
    """INT64_MIN/MAX round-trip exactly; a true overflow is a NAMED refusal."""
    a = kernel.alias
    mn, mx = -(2 ** 63), 2 ** 63 - 1
    vals = np.array([mn, 1, mx - 1], np.int64)
    got = np.asarray(_bufs(a, [_srs(a, "s", vals, "int64"),
                              a["ir_rolling_sum"]("r", "s", 2,
                                                  min_periods=1)])["r"])
    assert got.dtype == np.int64
    assert list(got) == [mn, mn + 1, mx]
    with pytest.raises(ValueError, match=r"row 1, window 2"):
        _bufs(a, [_srs(a, "s", np.array([1, mx], np.int64), "int64"),
                  a["ir_rolling_sum"]("r", "s", 2, min_periods=1)])


@pytest.mark.fast
def test_rolling_sum_repeated_calls_are_identical(kernel):
    a = kernel.alias
    rng = np.random.default_rng(42)
    vals = rng.integers(-1000, 1000, size=5000).astype(np.int32)
    jobs = [_srs(a, "s", vals, "int32"),
            a["ir_rolling_sum"]("r", "s", 37, min_periods=5)]
    first = np.asarray(_bufs(a, jobs)["r"])
    for _ in range(4):
        again = np.asarray(_bufs(a, jobs)["r"])
        assert again.dtype == first.dtype
        assert np.array_equal(again, first, equal_nan=True)


@pytest.mark.fast
def test_rolling_sum_large_matches_prefix_oracle(kernel):
    """1M rows: independent int64 prefix-difference oracle (exact here)."""
    a = kernel.alias
    rng = np.random.default_rng(42)
    n, w, mp = 1_000_000, 1000, 7
    vals = rng.integers(-1000, 1000, size=n).astype(np.int64)
    pref = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(vals, out=pref[1:])
    idx = np.arange(n)
    lo = np.maximum(0, idx - w + 1)
    total = pref[idx + 1] - pref[lo]
    present = (idx - lo + 1) >= mp
    got = np.asarray(_bufs(a, [_srs(a, "s", vals, "int64"),
                              a["ir_rolling_sum"]("r", "s", w,
                                                  min_periods=mp)])["r"])
    # head rows are absent -> the v1 float64 surface; bounded values are exact
    assert got.dtype == np.float64
    assert np.array_equal(got[present], total[present].astype(np.float64))
    assert np.isnan(got[~present]).all()
    # with no absent row the integer surface stays int64 and exact
    got1 = np.asarray(_bufs(a, [_srs(a, "s", vals, "int64"),
                               a["ir_rolling_sum"]("r", "s", w,
                                                   min_periods=1)])["r"])
    assert got1.dtype == np.int64
    assert np.array_equal(got1, total)


def _pre_change_numpy(a, window, mp):
    """The pre-change branch's core, verbatim (sliding_window_view + np.sum)."""
    a = np.asarray(a, dtype=np.float64)
    n = a.size
    out = np.full(n, np.nan)
    if n:
        k = min(window, n)
        for i in range(k - 1):
            if i + 1 >= mp:
                w = a[:i + 1]
                if not np.isnan(w).any():
                    out[i] = w.sum()
        if k >= mp:
            v = np.lib.stride_tricks.sliding_window_view(a, k)
            out[k - 1:] = v.sum(axis=1)
    return out


@pytest.mark.fast
def test_before_after_timing_seed_42(kernel, capsys):
    """Seed-42 timing: pre-change NumPy sliding window vs the native branch."""
    a = kernel.alias
    rng = np.random.default_rng(42)
    n, w, mp = 1_000_000, 1000, 1
    vals = (rng.standard_normal(n) * 100.0).astype(np.float64)
    jobs = [_srs(a, "s", vals, "float64"),
            a["ir_rolling_sum"]("r", "s", w, min_periods=mp)]
    graph = a["optimize"](a["compile"](jobs))
    a["cpu_execute"](graph["nodes"])  # warm memo/caches
    t0 = time.perf_counter()
    _pre_change_numpy(vals, w, mp)
    before = (time.perf_counter() - t0) * 1000
    t0 = time.perf_counter()
    a["cpu_execute"](graph["nodes"])
    after = (time.perf_counter() - t0) * 1000
    with capsys.disabled():
        print(f"\nrolling_sum 1M w={w} mp={mp}: numpy-before={before:.2f} ms "
              f"native-after={after:.2f} ms ratio={before / after:.2f}x")
    assert after > 0
