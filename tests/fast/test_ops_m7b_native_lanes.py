# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""M7b: the three CPU-driver native lanes wired to the already-bound DLL.

`cumsum`, `unique_inverse` and `map` `div` now have a call site into
`native_cpu` (`nf_cumsum_*`, `nf_unique_inverse_*`, `nf_map_*`). The values
are bit-identical to the NumPy lanes they replaced, so a value-only test
cannot tell the two apart -- and these tests are also the *fail-before*
signal for the wiring itself.

Each test therefore counts the lane calls by swapping the module-global lane
helper in `_lib/cpu` for a counting wrapper (reached through
`alias["cpu_execute"].__globals__["_cpu_execute_impl"].__globals__`, so no
import machinery and no private path). Pre-M7b those helpers do not exist, so
the swap raises AttributeError -> FAIL. Post-M7b the counter must be exactly
what the documented gate predicts:

    cumsum          no gate     (native wins at every n)
    unique_inverse  n >= 100 000
    map             no gate     (S8: the Rust lane is the only compute path,
                                 all seven fns, scalar and array, i32/i64/f32/f64)

Oracle: independent NumPy, verbatim from the pre-M7b driver branch. Seed 42.
"""

import time
from pathlib import Path

import numpy as np
import pytest

APP_DIR = str(Path(__file__).resolve().parents[2])

CUMSUM_FLOAT_MIN = 8192
UNIQUE_MIN = 100_000


@pytest.fixture(scope="module")
def kernel():
    from builder import MAIN

    return MAIN["build"](APP_DIR)


def _cpu_globals(a):
    """Module globals of `_lib/cpu`, reached without importing it."""
    return a["cpu_execute"].__globals__["_cpu_execute_impl"].__globals__


class _Counter:
    """Swaps a `_lib/cpu` lane helper for a counting wrapper."""

    def __init__(self, a, name):
        self.g = _cpu_globals(a)
        self.name = name
        self.calls = 0
        self.native = 0          # lane actually executed the DLL
        self.fell_back = 0       # lane returned None -> NumPy reference

    def __enter__(self):
        if self.name not in self.g:
            raise AttributeError(
                "_lib/cpu has no %r -- the M7b native lane is not wired"
                % self.name)
        self.orig = self.g[self.name]
        outer = self

        def counting(*args, **kw):
            r = outer.orig(*args, **kw)
            outer.calls += 1
            if r is None:
                outer.fell_back += 1
            else:
                outer.native += 1
            return r

        self.g[self.name] = counting
        return self

    def __exit__(self, *exc):
        self.g[self.name] = self.orig
        return False


def _bufs(a, jobs):
    s = time.perf_counter()
    graph = a["optimize"](a["compile"](jobs))
    t_compile = (time.perf_counter() - s) * 1000
    s = time.perf_counter()
    bufs = a["cpu_execute"](graph["nodes"])
    t_exec = (time.perf_counter() - s) * 1000
    print(f"\nstages ms: compile+optimize={t_compile:.3f} execute={t_exec:.3f}")
    return bufs


def _srs(a, name, arr, dtype, validity=None):
    if validity is None:
        return a["ir_series"](name, arr, dtype)
    return a["ir_series"](name, arr, dtype,
                          validity=[int(t) for t in np.asarray(validity)])


def _exact(got, ref, label):
    got, ref = np.asarray(got), np.asarray(ref)
    assert got.dtype == ref.dtype, "%s: dtype %s != %s" % (label, got.dtype,
                                                           ref.dtype)
    gn = np.isnan(got.astype(np.float64))
    rn = np.isnan(ref.astype(np.float64))
    assert np.array_equal(gn, rn), "%s: NaN mask differs at %s" % (
        label, np.flatnonzero(gn != rn))
    assert np.array_equal(got[~rn], ref[~rn]), "%s: values differ" % label


def _oracle_cumsum(vals, validity=None):
    """Pre-M7b `_cumsum_ref` body, verbatim."""
    a = np.ascontiguousarray(np.asarray(vals))
    is_int = np.issubdtype(a.dtype, np.integer)

    def wrap(x):
        acc = np.cumsum(x.astype(np.int64, copy=False), dtype=np.int64)
        w = acc % np.int64(2 ** 32)
        return np.ascontiguousarray(
            np.where(w >= np.int64(2 ** 31), w - np.int64(2 ** 32),
                     w).astype(np.int32))

    if validity is None:
        return wrap(a) if is_int else np.ascontiguousarray(
            np.cumsum(a, dtype=a.dtype))
    filled = np.where(np.asarray(validity, dtype=bool), a, a.dtype.type(0))
    return wrap(filled) if is_int else np.ascontiguousarray(
        np.cumsum(filled, dtype=filled.dtype))


# ---------------------------------------------------------------- cumsum
@pytest.mark.fast
def test_m7b_cumsum_native_lane_runs_and_is_bit_identical(kernel):
    """The cumsum lane is entered and the DLL kernel executes (not the
    NumPy fallback); the values stay bit-identical to the 5-pass chain."""
    a = kernel.alias
    rng = np.random.default_rng(42)
    with _Counter(a, "_native_cumsum_lane") as c:
        for dtype in ("int32", "float32", "float64"):
            for n in ((1, 17, 1000, 100000) if dtype == "int32"
                      else (CUMSUM_FLOAT_MIN, 4 * CUMSUM_FLOAT_MIN, 100000)):
                if dtype == "int32":
                    vals = rng.integers(-1000, 1000, size=n).astype(dtype)
                else:
                    vals = (rng.standard_normal(n) * 100.0).astype(dtype)
                vals = np.ascontiguousarray(vals)
                got = np.asarray(_bufs(a, [_srs(a, "s", vals, dtype),
                                           a["ir_cumsum"]("r", "s")])["r"])
                _exact(got, _oracle_cumsum(vals), "cumsum %s n=%d" % (dtype, n))
        # validity sidecar path (0-fill then scan) also lanes
        vals = np.ascontiguousarray(rng.integers(-50, 50, size=4096).astype(
            np.int32))
        vl = (np.arange(4096) % 3 != 1).astype(np.int8)
        got = np.asarray(_bufs(a, [_srs(a, "s", vals, "int32", vl),
                                   a["ir_cumsum"]("r", "s")])["r"])
        _exact(got, _oracle_cumsum(vals, vl), "cumsum int32 validity")
    assert c.calls == 11, c.calls
    # the DLL executed every time -- a None return would mean NumPy owned it
    assert c.native == 11 and c.fell_back == 0, (c.native, c.fell_back)


@pytest.mark.fast
def test_m7b_cumsum_lane_is_ungated_for_every_dtype(kernel):
    """S8 removed the float gate: the Rust scan is the ONLY cumsum compute.

    The old 8192-row gate was a native-vs-NumPy crossover; with the NumPy
    lane gone there is nothing to cross over to, so int32/float32/float64
    all lane at every n (including n=1).
    """
    a = kernel.alias
    with _Counter(a, "_native_cumsum_lane") as c:
        for n in (1, 2, 7, 100, 1000, CUMSUM_FLOAT_MIN - 1, CUMSUM_FLOAT_MIN):
            for dtype in ("int32", "float32", "float64"):
                vals = np.arange(1, n + 1, dtype=dtype)
                _bufs(a, [_srs(a, "s", vals, dtype), a["ir_cumsum"]("r", "s")])
    assert c.calls == 21 and c.native == 21, (c.calls, c.native)


@pytest.mark.fast
def test_m7b_cumsum_int32_wraps_mod_2_32(kernel):
    """int32 wrapping is the one place the two lanes could disagree
    (int64 accumulator + %2**32 vs Rust wrapping_add). It must not."""
    a = kernel.alias
    for vals in (np.full(8, 2_000_000_000, dtype=np.int32),
                 np.full(8, -2_000_000_000, dtype=np.int32),
                 np.array([2_147_483_647, 1, 1, 1, -2_147_483_648] * 3,
                          dtype=np.int32)):
        got = np.asarray(_bufs(a, [_srs(a, "s", vals, "int32"),
                                   a["ir_cumsum"]("r", "s")])["r"])
        _exact(got, _oracle_cumsum(vals), "cumsum wrap %s" % list(vals[:2]))


# -------------------------------------------------------- unique_inverse
@pytest.mark.fast
def test_m7b_unique_inverse_lane_gated_at_1e5(kernel):
    """The fused radix lane is entered from n >= 100 000 and NOT below it
    (np.unique is measurably faster on short / low-cardinality keys), and
    both sides return exactly np.unique(return_inverse=True)."""
    a = kernel.alias
    rng = np.random.default_rng(42)
    for n, want_calls in ((UNIQUE_MIN - 1, 0), (UNIQUE_MIN, 1),
                          (4 * UNIQUE_MIN, 1)):
        keys = (rng.integers(0, max(1, n // 100), size=n)).astype(np.int32)
        with _Counter(a, "_native_unique_lane") as c:
            bufs = _bufs(a, [_srs(a, "k", keys, "int32"),
                             a["ir_unique_inverse"]("u", "k")])
        ref_u, ref_i = np.unique(keys, return_inverse=True)
        _exact(bufs["u"], ref_u, "uniq n=%d" % n)
        _exact(bufs["u#inv"], np.asarray(ref_i, dtype=np.int64),
               "inv n=%d" % n)
        assert int(bufs["u#ng"]) == int(ref_u.size)
        assert np.array_equal(np.asarray(bufs["u"])[bufs["u#inv"]], keys), \
            "uniq[inv] == keys invariant"
        # Below the gate the helper IS called but returns None immediately
        # (NumPy owns the row), so `native` -- not `calls` -- is the gate.
        assert c.calls == 1, "n=%d: %d helper calls" % (n, c.calls)
        assert c.native == want_calls, "n=%d: %d native" % (n, c.native)
        assert c.fell_back == 1 - want_calls, "n=%d: %d fell back" % (
            n, c.fell_back)


@pytest.mark.fast
@pytest.mark.parametrize("card", [2, 8, 1000, UNIQUE_MIN])
def test_m7b_unique_inverse_lane_wins_at_every_cardinality(kernel, card):
    """Above the gate the lane must win at EVERY cardinality: the 4-pass LSD
    radix is bandwidth-bound, so low cardinality is where it could regress
    (it did at n < 1e5)."""
    a = kernel.alias
    n = UNIQUE_MIN
    keys = (np.arange(n, dtype=np.int64) * 2654435761 % card).astype(np.int32)
    with _Counter(a, "_native_unique_lane") as c:
        bufs = _bufs(a, [_srs(a, "k", keys, "int32"),
                         a["ir_unique_inverse"]("u", "k")])
    ref_u, ref_i = np.unique(keys, return_inverse=True)
    _exact(bufs["u"], ref_u, "uniq card=%d" % card)
    _exact(bufs["u#inv"], np.asarray(ref_i, dtype=np.int64),
           "inv card=%d" % card)
    assert c.native == 1, (card, c.native)


@pytest.mark.fast
def test_m7b_unique_inverse_lane_int64_and_all_duplicate(kernel):
    """int64 keys and the fully-duplicated / all-unique extremes all take the
    lane and stay exact."""
    a = kernel.alias
    rng = np.random.default_rng(42)
    for keys in (rng.integers(-2 ** 40, 2 ** 40, size=UNIQUE_MIN).astype(
                     np.int64),
                 np.zeros(UNIQUE_MIN, dtype=np.int32),
                 rng.permutation(UNIQUE_MIN).astype(np.int32)):
        with _Counter(a, "_native_unique_lane") as c:
            bufs = _bufs(a, [_srs(a, "k", keys, keys.dtype.name),
                             a["ir_unique_inverse"]("u", "k")])
        ref_u, ref_i = np.unique(keys, return_inverse=True)
        _exact(bufs["u"], ref_u, "uniq %s" % keys.dtype)
        _exact(bufs["u#inv"], np.asarray(ref_i, dtype=np.int64),
               "inv %s" % keys.dtype)
        assert c.native == 1, (keys.dtype, c.native)


@pytest.mark.fast
def test_m7b_unique_inverse_validity_path_never_lanes(kernel):
    """The validity sidecar path compacts rows first, so its key count is not
    the array length the gate keys on. It must stay on NumPy verbatim."""
    a = kernel.alias
    n = 4 * UNIQUE_MIN
    keys = np.arange(n, dtype=np.int32) % 977
    vl = (np.arange(n) % 2 == 0).astype(np.int8)
    with _Counter(a, "_native_unique_lane") as c:
        bufs = _bufs(a, [_srs(a, "k", keys, "int32", vl),
                         a["ir_unique_inverse"]("u", "k")])
    m = vl.astype(bool)
    ref_u, ref_iv = np.unique(keys[m], return_inverse=True)
    ref_i = np.full(keys.shape, -1, dtype=np.int64)
    ref_i[m] = ref_iv.astype(np.int64)
    _exact(bufs["u"], ref_u, "uniq valid-gap")
    _exact(bufs["u#inv"], ref_i, "inv valid-gap")
    assert c.calls == 0, c.calls


# --------------------------------------------------------------- map
def _oracle_map(alias, a, fn, b):
    """Pre-S8 driver branch body, verbatim (the independent NumPy oracle)."""
    fb = _cpu_globals(alias)["_native_map"].__globals__["_fb_map"]
    return fb(a, fn, b)


@pytest.mark.fast
@pytest.mark.parametrize("dtype", ["int32", "int64", "float32", "float64"])
def test_m7b_map_array_lane_runs_for_every_fn(kernel, dtype):
    """S8: array-array map is Rust for all six binary fns at every n.

    The old M7b gate sent add/sub/mul/mod/floor_div and everything below
    n=1e5 to NumPy; S8 makes the Rust lane the only compute path.
    """
    a = kernel.alias
    rng = np.random.default_rng(42)
    for n in (1, 7, 1000):
        if dtype == "int32":
            x = rng.integers(-1000, 1000, size=n).astype(dtype)
            y = rng.integers(1, 1000, size=n).astype(dtype)
            y[0] = 3
        elif dtype == "int64":
            x = rng.integers(-(2 ** 40), 2 ** 40, size=n).astype(dtype)
            y = rng.integers(1, 2 ** 20, size=n).astype(dtype)
        else:
            x = (rng.standard_normal(n) * 100.0).astype(dtype)
            y = (np.abs(rng.standard_normal(n)) * 100.0 + 1.0).astype(dtype)
        for fn in ("add", "sub", "mul", "div", "floor_div", "mod"):
            with _Counter(a, "_native_map") as c:
                got = np.asarray(_bufs(a, [
                    _srs(a, "x", x, dtype), _srs(a, "y", y, dtype),
                    a["ir_map"]("r", "x", fn, "y")])["r"])
            assert c.calls == 1 and c.native == 1, (dtype, fn, n, c.calls)
            _exact(got, _oracle_map(a, x, fn, y),
                   "map %s %s n=%d" % (fn, dtype, n))


@pytest.mark.fast
@pytest.mark.parametrize("dtype", ["int32", "int64", "float32", "float64"])
def test_m7b_map_scalar_lane_runs_for_int_and_float(kernel, dtype):
    """S8: scalar map is Rust too -- the old 'scalar never lanes' rule is gone."""
    a = kernel.alias
    rng = np.random.default_rng(42)
    n = 257
    if dtype in ("int32", "int64"):
        x = rng.integers(-1000, 1000, size=n).astype(dtype)
    else:
        x = (rng.standard_normal(n) * 10.0).astype(dtype)
    for fn in ("add", "sub", "mul", "floor_div", "mod"):
        for s in (3, 2.5):
            with _Counter(a, "_native_map") as c:
                got = np.asarray(_bufs(a, [
                    _srs(a, "x", x, dtype),
                    a["ir_map"]("r", "x", fn, s)])["r"])
            assert c.calls == 1 and c.native == 1, (dtype, fn, s, c.calls)
            _exact(got, _oracle_map(a, x, fn, s),
                   "map %s %s by %r" % (fn, dtype, s))
    for fn in ("div", "pow"):
        for s in (3, 2.5):
            with _Counter(a, "_native_map") as c:
                got = np.asarray(_bufs(a, [
                    _srs(a, "x", x, dtype),
                    a["ir_map"]("r", "x", fn, s)])["r"])
            assert c.calls == 1 and c.native == 1, (dtype, fn, s, c.calls)
            _exact(got, _oracle_map(a, x, fn, s),
                   "map %s %s by %r" % (fn, dtype, s))


@pytest.mark.fast
def test_m7b_map_i64_lane_is_new_and_exact(kernel):
    """S8 adds the int64 lane: 2**62/2**53 magnitudes stay exact or wrap
    exactly like the NumPy reference (never a lossy float round-trip)."""
    a = kernel.alias
    x = np.array([2 ** 62, -(2 ** 62), 2 ** 53 + 1, -1], dtype=np.int64)
    y = np.array([3, 5, 2, 7], dtype=np.int64)
    for fn in ("add", "sub", "mul", "div", "floor_div", "mod"):
        with _Counter(a, "_native_map") as c:
            got = np.asarray(_bufs(a, [
                _srs(a, "x", x, "int64"), _srs(a, "y", y, "int64"),
                a["ir_map"]("r", "x", fn, "y")])["r"])
        assert c.native == 1, (fn, c.calls)
        _exact(got, _oracle_map(a, x, fn, y), "i64 %s" % fn)


@pytest.mark.fast
def test_m7b_map_mixed_lane_keeps_the_cast_back_contract(kernel):
    """int32 source + int64 operand: compute promoted, cast BACK to int32."""
    a = kernel.alias
    x = np.array([1, -2, 3, -2 ** 31], dtype=np.int32)
    y = np.array([2 ** 40, -1, 2 ** 33, -1], dtype=np.int64)
    for fn in ("add", "sub", "mul"):
        with _Counter(a, "_native_map") as c:
            got = np.asarray(_bufs(a, [
                _srs(a, "x", x, "int32"), _srs(a, "y", y, "int64"),
                a["ir_map"]("r", "x", fn, "y")])["r"])
        assert c.native == 1, (fn, c.calls)
        assert got.dtype == np.int32, (fn, got.dtype)
        _exact(got, _oracle_map(a, x, fn, y), "mixed %s" % fn)


@pytest.mark.fast
def test_m7b_map_div_zero_and_i32_min_by_minus_one(kernel):
    """The two integer-division corners where float64 and the fused lane
    could round differently: b == 0, and INT32_MIN / -1 (both end in an
    out-of-range int32 cast)."""
    a = kernel.alias
    n = 64
    zero = np.zeros(n, dtype=np.int32)
    one = np.ones(n, dtype=np.int32)
    cases = [
        (one.copy(), zero.copy()),                      # 1/0 -> inf
        (zero.copy(), one.copy()),                      # 0/1 -> 0
        (np.full(n, -2_147_483_648, dtype=np.int32),
         np.full(n, -1, dtype=np.int32)),               # INT32_MIN / -1
        (np.full(n, 2_147_483_647, dtype=np.int32),
         np.full(n, 3, dtype=np.int32)),                # rint overflows int32
    ]
    for x, y in cases:
        got = np.asarray(_bufs(a, [_srs(a, "x", x, "int32"),
                                   _srs(a, "y", y, "int32"),
                                   a["ir_map"]("r", "x", "div", "y")])["r"])
        _exact(got, _oracle_map(a, x, "div", y), "div %s/%s" % (x[0], y[0]))


@pytest.mark.fast
def test_m7b_map_pow_binary_still_rejected(kernel):
    """map pow with an array exponent is rejected by the driver BEFORE any
    lane; S8 did not change that."""
    a = kernel.alias
    x = np.arange(1, 8, dtype=np.int32)
    y = np.full(7, 2, dtype=np.int32)
    graph = a["optimize"](a["compile"]([_srs(a, "x", x, "int32"),
                                        _srs(a, "y", y, "int32"),
                                        a["ir_map"]("r", "x", "pow", "y")]))
    with pytest.raises(Exception, match="array exponent"):
        a["cpu_execute"](graph["nodes"])
