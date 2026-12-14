# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""S8 Slice 1: compare/where/gather/mask/map/filter run the Rust DLL.

Two proofs per operation:
- a symbol spy on the loaded ctypes library object observes the exact FFI
  symbol being called by the PRODUCTION driver branch;
- a proxy that makes the required symbol absent asserts a NAMED error and
  never a NumPy fallback result.

Plus NULL/NaN/dtype/empty/boundary/repeated-call/large-array checks against an
independent NumPy oracle, and a before/after timing on seed-42 data.
"""
import contextlib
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
    return _cpu_globals(a)["_native_compare"].__globals__


def _bufs(a, jobs):
    return a["cpu_execute"](a["optimize"](a["compile"](jobs))["nodes"])


def _srs(a, name, arr, dtype, validity=None):
    if validity is None:
        return a["ir_series"](name, arr, dtype)
    return a["ir_series"](name, arr, dtype,
                          validity=[int(t) for t in np.asarray(validity)])


def _plain(v):
    """Buffer -> plain ndarray (unpacks a BoolMask/BitPack)."""
    return np.asarray(v.to_array() if hasattr(v, "to_array") else v)


def _valid(v, n):
    if v is None:
        return np.ones(n, dtype=bool)
    return np.asarray(_plain(v), dtype=bool)


def _assert_same(got, want, label):
    got, want = _plain(got), _plain(want)
    assert got.dtype == want.dtype, (
        f"{label}: dtype {got.dtype} != {want.dtype}")
    assert got.shape == want.shape, (
        f"{label}: shape {got.shape} != {want.shape}")
    if got.dtype.kind == "f":
        assert np.array_equal(np.isnan(got), np.isnan(want)), (
            f"{label}: NaN mask differs")
        m = ~np.isnan(want)
        assert np.array_equal(got[m], want[m]), f"{label}: values differ"
    else:
        assert np.array_equal(got, want), f"{label}: values differ"


class _SymbolSpy:
    """Wrap one ctypes symbol of the loaded DLL and count its calls.

    `key` is the module-global name holding the CDLL: "_lib" for the CPU
    driver's native_cpu, "_dll" for the Join extension's native.py.
    """

    def __init__(self, native_globals, name, key="_lib"):
        self.g = native_globals
        self.name = name
        self.key = key
        self.calls = 0
        self.lib = None
        self.orig = None

    def __enter__(self):
        self.lib = self.g[self.key]
        self.orig = getattr(self.lib, self.name)
        outer = self

        def spy(*args):
            outer.calls += 1
            return outer.orig(*args)

        setattr(self.lib, self.name, spy)
        return self

    def __exit__(self, *exc):
        setattr(self.lib, self.name, self.orig)
        return False


class _SymbolAbsent:
    """Proxy the loaded DLL so exactly one required symbol is missing."""

    def __init__(self, native_globals, name, key="_lib"):
        self.g = native_globals
        self.name = name
        self.key = key
        self.real = None

    def __enter__(self):
        self.real = self.g[self.key]
        outer = self

        class _Proxy:
            def __getattr__(self, attr):
                if attr == outer.name:
                    raise AttributeError(outer.name)
                return getattr(outer.real, attr)

        self.g[self.key] = _Proxy()
        return self

    def __exit__(self, *exc):
        self.g[self.key] = self.real
        return False


def _warm(a, jobs):
    """First run: fills every optional-ABI memo before a spy/absence swap."""
    return _bufs(a, jobs)


# ---------------------------------------------------------------- compare
@pytest.mark.fast
def test_compare_calls_the_exact_ffi_symbols(kernel):
    a = kernel.alias
    ng = _native_globals(a)
    x = np.array([1, 2, 3, 4], dtype=np.int32)
    y = np.array([4, 3, 2, 1], dtype=np.int32)
    jobs = [_srs(a, "x", x, "int32"), _srs(a, "y", y, "int32"),
            a["ir_compare"]("c", "x", "y", ">")]
    want = _warm(a, jobs)["c"]
    with _SymbolSpy(ng, "nf_compare_i32") as spy:
        got = _bufs(a, jobs)["c"]
    assert spy.calls == 1, spy.calls
    _assert_same(got, want, "compare array")
    jobs = [_srs(a, "x", x, "int32"), a["ir_compare"]("c", "x", 2, "<=")]
    want = _warm(a, jobs)["c"]
    with _SymbolSpy(ng, "nf_compare_scalar_i32") as spy:
        got = _bufs(a, jobs)["c"]
    assert spy.calls == 1, spy.calls
    _assert_same(got, want, "compare scalar")


@pytest.mark.fast
def test_compare_missing_symbol_is_a_named_error(kernel):
    a = kernel.alias
    ng = _native_globals(a)
    jobs = [_srs(a, "x", np.array([1, 2], np.int32), "int32"),
            _srs(a, "y", np.array([2, 1], np.int32), "int32"),
            a["ir_compare"]("c", "x", "y", "==")]
    _warm(a, jobs)
    with _SymbolAbsent(ng, "nf_compare_i32"):
        with pytest.raises(RuntimeError, match="nf_compare_i32"):
            _bufs(a, jobs)


# ------------------------------------------------------------------ where
@pytest.mark.fast
def test_where_calls_the_exact_ffi_symbol(kernel):
    a = kernel.alias
    ng = _native_globals(a)
    m = np.array([True, False, True, False])
    t = np.array([1, 2, 3, 4], dtype=np.int32)
    f = np.array([10, 20, 30, 40], dtype=np.int32)
    jobs = [_srs(a, "m", m, "bool"), _srs(a, "t", t, "int32"),
            _srs(a, "f", f, "int32"), a["ir_where"]("w", "m", "t", "f")]
    want = _warm(a, jobs)["w"]
    with _SymbolSpy(ng, "nf_where_i32") as spy:
        got = _bufs(a, jobs)["w"]
    assert spy.calls == 1, spy.calls
    _assert_same(got, want, "where")


@pytest.mark.fast
def test_where_missing_symbol_is_a_named_error(kernel):
    a = kernel.alias
    ng = _native_globals(a)
    jobs = [_srs(a, "m", np.array([True, False]), "bool"),
            _srs(a, "t", np.array([1, 2], np.int32), "int32"),
            _srs(a, "f", np.array([3, 4], np.int32), "int32"),
            a["ir_where"]("w", "m", "t", "f")]
    _warm(a, jobs)
    with _SymbolAbsent(ng, "nf_where_i32"):
        with pytest.raises(RuntimeError, match="nf_where_i32"):
            _bufs(a, jobs)


# ----------------------------------------------------------------- gather
@pytest.mark.fast
def test_gather_calls_the_exact_ffi_symbol(kernel):
    a = kernel.alias
    ng = _native_globals(a)
    v = np.array([10, 20, 30, 40], dtype=np.int32)
    idx = np.array([3, 0, 2], dtype=np.int32)
    jobs = [_srs(a, "v", v, "int32"), _srs(a, "i", idx, "int32"),
            a["ir_gather"]("g", "v", "i")]
    want = _warm(a, jobs)["g"]
    with _SymbolSpy(ng, "nf_gather_i32") as spy:
        got = _bufs(a, jobs)["g"]
    assert spy.calls == 1, spy.calls
    _assert_same(got, want, "gather")


@pytest.mark.fast
def test_gather_missing_symbol_is_a_named_error(kernel):
    a = kernel.alias
    ng = _native_globals(a)
    jobs = [_srs(a, "v", np.array([10, 20], np.int32), "int32"),
            _srs(a, "i", np.array([1, 0], np.int32), "int32"),
            a["ir_gather"]("g", "v", "i")]
    _warm(a, jobs)
    with _SymbolAbsent(ng, "nf_gather_i32"):
        with pytest.raises(RuntimeError, match="nf_gather_i32"):
            _bufs(a, jobs)


# ------------------------------------------------------------------- mask
@pytest.mark.fast
def test_mask_calls_the_exact_ffi_symbols(kernel):
    a = kernel.alias
    ng = _native_globals(a)
    x = np.array([True, False, True, False])
    y = np.array([True, True, False, False])
    # Bool series are BitPack-backed, so and/or take the S9 bitwise exports
    # (nf_mask_*_bits); not stays on the normalized nf_mask_not.
    for op, sym, extra in (("and", "nf_mask_and_bits", ["y"]),
                           ("or", "nf_mask_or_bits", ["y"]),
                           ("not", "nf_mask_not", [])):
        ins = [_srs(a, "x", x, "bool")]
        if op != "not":
            ins.append(_srs(a, "y", y, "bool"))
        jobs = ins + [a["ir_mask"]("m", "x", *extra, op=op)]
        want = _warm(a, jobs)["m"]
        with _SymbolSpy(ng, sym) as spy:
            got = _bufs(a, jobs)["m"]
        assert spy.calls == 1, (op, spy.calls)
        _assert_same(got, want, "mask " + op)


@pytest.mark.fast
def test_mask_missing_symbol_is_a_named_error(kernel):
    a = kernel.alias
    ng = _native_globals(a)
    jobs = [_srs(a, "x", np.array([True, False]), "bool"),
            _srs(a, "y", np.array([False, True]), "bool"),
            a["ir_mask"]("m", "x", "y", "and")]
    _warm(a, jobs)
    with _SymbolAbsent(ng, "nf_mask_and_bits"):
        with pytest.raises(RuntimeError, match="nf_mask_and_bits"):
            _bufs(a, jobs)


# -------------------------------------------------------------------- map
@pytest.mark.fast
def test_map_calls_the_exact_ffi_symbols_incl_int64(kernel):
    a = kernel.alias
    ng = _native_globals(a)
    x = np.array([1, 2, 3], dtype=np.int32)
    jobs = [_srs(a, "x", x, "int32"), a["ir_map"]("m", "x", "add", 7)]
    want = _warm(a, jobs)["m"]
    with _SymbolSpy(ng, "nf_map_scalar_i32") as spy:
        got = _bufs(a, jobs)["m"]
    assert spy.calls == 1, spy.calls
    _assert_same(got, want, "map i32 scalar")
    y = np.array([2, 3, 4], dtype=np.int32)
    jobs = [_srs(a, "x", x, "int32"), _srs(a, "y", y, "int32"),
            a["ir_map"]("m", "x", "mul", "y")]
    want = _warm(a, jobs)["m"]
    with _SymbolSpy(ng, "nf_map_i32") as spy:
        got = _bufs(a, jobs)["m"]
    assert spy.calls == 1, spy.calls
    _assert_same(got, want, "map i32 array")
    xl = np.array([2 ** 40, -1], dtype=np.int64)
    jobs = [_srs(a, "x", xl, "int64"), a["ir_map"]("m", "x", "add", 3)]
    want = _warm(a, jobs)["m"]
    with _SymbolSpy(ng, "nf_map_scalar_i64") as spy:
        got = _bufs(a, jobs)["m"]
    assert spy.calls == 1, spy.calls
    _assert_same(got, want, "map i64 scalar")
    yl = np.array([5, 7], dtype=np.int64)
    jobs = [_srs(a, "x", xl, "int64"), _srs(a, "y", yl, "int64"),
            a["ir_map"]("m", "x", "add", "y")]
    want = _warm(a, jobs)["m"]
    with _SymbolSpy(ng, "nf_map_i64") as spy:
        got = _bufs(a, jobs)["m"]
    assert spy.calls == 1, spy.calls
    _assert_same(got, want, "map i64 array")


@pytest.mark.fast
def test_map_missing_symbol_is_a_named_error(kernel):
    a = kernel.alias
    ng = _native_globals(a)
    jobs = [_srs(a, "x", np.array([1, 2], np.int32), "int32"),
            a["ir_map"]("m", "x", "add", 1)]
    _warm(a, jobs)
    with _SymbolAbsent(ng, "nf_map_scalar_i32"):
        with pytest.raises(RuntimeError, match="nf_map_scalar_i32"):
            _bufs(a, jobs)
    jobs = [_srs(a, "x", np.array([1, 2], np.int64), "int64"),
            a["ir_map"]("m", "x", "add", 1)]
    _warm(a, jobs)
    with _SymbolAbsent(ng, "nf_map_scalar_i64"):
        with pytest.raises(RuntimeError, match="nf_map_scalar_i64"):
            _bufs(a, jobs)


# ----------------------------------------------------------------- filter
@pytest.mark.fast
def test_filter_calls_the_exact_ffi_symbols(kernel):
    a = kernel.alias
    ng = _native_globals(a)
    v = np.array([10, 20, 30, 40], dtype=np.int32)
    m = np.array([True, False, True, True])
    jobs = [_srs(a, "v", v, "int32"), _srs(a, "m", m, "bool"),
            a["ir_filter"]("f", "v", "m")]
    want = _warm(a, jobs)["f"]
    with _SymbolSpy(ng, "nf_select_count") as cnt:
        with _SymbolSpy(ng, "nf_select_scatter_i32") as sc:
            got = _bufs(a, jobs)["f"]
    assert cnt.calls == 1 and sc.calls == 1, (cnt.calls, sc.calls)
    _assert_same(got, want, "filter")


@pytest.mark.fast
def test_filter_missing_symbol_is_a_named_error(kernel):
    a = kernel.alias
    ng = _native_globals(a)
    jobs = [_srs(a, "v", np.array([10, 20], np.int32), "int32"),
            _srs(a, "m", np.array([True, False]), "bool"),
            a["ir_filter"]("f", "v", "m")]
    _warm(a, jobs)
    for sym in ("nf_select_count", "nf_select_scatter_i32"):
        with _SymbolAbsent(ng, sym):
            with pytest.raises(RuntimeError, match=sym):
                _bufs(a, jobs)


# ---------------------------------------------------------------- cumsum
@pytest.mark.fast
def test_cumsum_calls_the_exact_ffi_symbols(kernel):
    a = kernel.alias
    ng = _native_globals(a)
    for dtype, sym in (("int32", "nf_cumsum_i32"),
                       ("float32", "nf_cumsum_f32"),
                       ("float64", "nf_cumsum_f64")):
        x = np.arange(1, 6, dtype=dtype)
        jobs = [_srs(a, "x", x, dtype), a["ir_cumsum"]("c", "x")]
        want = _warm(a, jobs)["c"]
        with _SymbolSpy(ng, sym) as spy:
            got = _bufs(a, jobs)["c"]
        assert spy.calls == 1, (dtype, spy.calls)
        _assert_same(got, want, "cumsum " + dtype)


@pytest.mark.fast
def test_cumsum_validity_path_calls_zero_invalid(kernel):
    a = kernel.alias
    ng = _native_globals(a)
    x = np.array([5, -3, 7, 2], dtype=np.int32)
    v = np.array([True, False, True, True])
    jobs = [_srs(a, "x", x, "int32", v), a["ir_cumsum"]("c", "x")]
    want = _warm(a, jobs)["c"]
    with _SymbolSpy(ng, "nf_zero_invalid_i32") as zi:
        with _SymbolSpy(ng, "nf_cumsum_i32") as cs:
            got = _bufs(a, jobs)["c"]
    assert zi.calls == 1 and cs.calls == 1, (zi.calls, cs.calls)
    _assert_same(got, want, "cumsum validity")


@pytest.mark.fast
def test_cumsum_missing_symbol_is_a_named_error(kernel):
    a = kernel.alias
    ng = _native_globals(a)
    for dtype, sym in (("int32", "nf_cumsum_i32"),
                       ("float64", "nf_cumsum_f64")):
        jobs = [_srs(a, "x", np.arange(3, dtype=dtype), dtype),
                a["ir_cumsum"]("c", "x")]
        _warm(a, jobs)
        with _SymbolAbsent(ng, sym):
            with pytest.raises(RuntimeError, match=sym):
                _bufs(a, jobs)
    jobs = [_srs(a, "x", np.array([1, 2, 3], np.int32), "int32", [1, 0, 1]),
            a["ir_cumsum"]("c", "x")]
    _warm(a, jobs)
    with _SymbolAbsent(ng, "nf_zero_invalid_i32"):
        with pytest.raises(RuntimeError, match="nf_zero_invalid_i32"):
            _bufs(a, jobs)


# ----------------------------------------------------------------- shift
@pytest.mark.fast
def test_shift_calls_the_exact_ffi_symbols(kernel):
    a = kernel.alias
    ng = _native_globals(a)
    for dtype, sym in (("int32", "nf_shift_i32"),
                       ("int64", "nf_shift_i64"),
                       ("float32", "nf_shift_f32"),
                       ("float64", "nf_shift_f64")):
        x = np.arange(1, 6, dtype=dtype)
        jobs = [_srs(a, "x", x, dtype), a["ir_shift"]("s", "x", 2)]
        want = _warm(a, jobs)
        with _SymbolSpy(ng, sym) as spy:
            got = _bufs(a, jobs)
        assert spy.calls == 1, (dtype, spy.calls)
        _assert_same(got["s"], want["s"], "shift " + dtype)
        _assert_same(got["s#validity"], want["s#validity"],
                     "shift validity " + dtype)


@pytest.mark.fast
def test_shift_validity_carry_calls_shift_u8(kernel):
    a = kernel.alias
    ng = _native_globals(a)
    x = np.array([10, 20, 30, 40], dtype=np.int32)
    v = np.array([True, False, True, True])
    jobs = [_srs(a, "x", x, "int32", v), a["ir_shift"]("s", "x", 1)]
    want = _warm(a, jobs)
    with _SymbolSpy(ng, "nf_shift_u8") as spy:
        got = _bufs(a, jobs)
    assert spy.calls == 1, spy.calls
    _assert_same(got["s#validity"], want["s#validity"], "shift u8 carry")


@pytest.mark.fast
def test_shift_missing_symbol_is_a_named_error(kernel):
    a = kernel.alias
    ng = _native_globals(a)
    jobs = [_srs(a, "x", np.array([1, 2, 3], np.int32), "int32"),
            a["ir_shift"]("s", "x", 1)]
    _warm(a, jobs)
    with _SymbolAbsent(ng, "nf_shift_i32"):
        with pytest.raises(RuntimeError, match="nf_shift_i32"):
            _bufs(a, jobs)
    with _SymbolAbsent(ng, "nf_shift_u8"):
        with pytest.raises(RuntimeError, match="nf_shift_u8"):
            _bufs(a, jobs)
    jobs = [_srs(a, "x", np.array([1, 2, 3], np.int64), "int64"),
            a["ir_shift"]("s", "x", 1)]
    _warm(a, jobs)
    with _SymbolAbsent(ng, "nf_shift_i64"):
        with pytest.raises(RuntimeError, match="nf_shift_i64"):
            _bufs(a, jobs)


# ---------------------------------------------------------------- reduce
def _assert_scalar(got, want, label):
    """NaN-aware scalar comparison that also pins the Python kind."""
    if isinstance(want, float) and np.isnan(want):
        assert isinstance(got, float) and np.isnan(got), (label, got)
        return
    if isinstance(want, (bool, np.bool_)):
        assert isinstance(got, (bool, np.bool_)), (label, type(got))
        assert bool(got) == bool(want), (label, got, want)
        return
    if isinstance(want, float):
        assert isinstance(got, float), (label, type(got))
        assert abs(got - want) <= 1e-9 * max(1.0, abs(want)), (label, got, want)
        return
    assert got == want, (label, got, want)


@pytest.mark.fast
def test_reduce_calls_the_exact_ffi_symbols(kernel):
    a = kernel.alias
    ng = _native_globals(a)
    nan = float("nan")
    cases = [
        ("sum", np.array([1, 2, 3], np.int32), "int32", "nf_reduce_sum_i32"),
        ("sum", np.array([2 ** 40, 2], np.int64), "int64", "nf_reduce_sum_i64"),
        ("sum", np.array([1.5, nan], np.float32), "float32", "nf_reduce_sum_f32"),
        ("sum", np.array([1.5, nan], np.float64), "float64", "nf_reduce_sum_f64"),
        ("count", np.array([1, 2], np.int32), "int32", "nf_reduce_count"),
        ("count", np.array([1.0, nan]), "float64", "nf_reduce_count_f64"),
        ("mean", np.array([1, 2], np.int32), "int32", "nf_reduce_mean_i32"),
        ("mean", np.array([1.5, 2.5], np.float32), "float32", "nf_reduce_mean_f32"),
        ("min", np.array([3, 1], np.int32), "int32", "nf_reduce_minmax_i32"),
        ("max", np.array([3.0, 1.0]), "float64", "nf_reduce_minmax_f64"),
        ("var", np.array([1.0, 2.0]), "float32", "nf_reduce_var_f32"),
        ("std", np.array([1.0, 2.0]), "float64", "nf_reduce_var_f64"),
        # bool has no lane of its own: it is promoted, then reduced in Rust.
        ("max", np.array([True, False, True]), "bool", "nf_reduce_minmax_i32"),
    ]
    for op, x, dtype, sym in cases:
        jobs = [_srs(a, "s", x, dtype),
                a["ir_reduce"]("r", "s", op, skipna=True)]
        want = _warm(a, jobs)["r"]
        with _SymbolSpy(ng, sym) as spy:
            got = _bufs(a, jobs)["r"]
        assert spy.calls == 1, (op, dtype, spy.calls)
        _assert_scalar(got, want, f"reduce {op} {dtype}")


@pytest.mark.fast
def test_reduce_missing_symbol_is_a_named_error(kernel):
    a = kernel.alias
    ng = _native_globals(a)
    cases = [
        ("sum", np.array([1, 2], np.int32), "int32", "nf_reduce_sum_i32"),
        ("count", np.array([1, 2], np.int32), "int32", "nf_reduce_count"),
        ("mean", np.array([1, 2], np.int32), "int32", "nf_reduce_mean_i32"),
        ("min", np.array([1, 2], np.int32), "int32", "nf_reduce_minmax_i32"),
        ("sum", np.array([1.0, 2.0]), "float64", "nf_reduce_sum_f64"),
        ("count", np.array([1.0, 2.0]), "float64", "nf_reduce_count_f64"),
        ("var", np.array([1.0, 2.0]), "float64", "nf_reduce_var_f64"),
    ]
    for op, x, dtype, sym in cases:
        jobs = [_srs(a, "s", x, dtype),
                a["ir_reduce"]("r", "s", op, skipna=True)]
        _warm(a, jobs)
        with _SymbolAbsent(ng, sym):
            with pytest.raises(RuntimeError, match=sym):
                _bufs(a, jobs)


# ------------------------------------------------- edges and differential
@pytest.mark.fast
def test_empty_inputs_are_valid_for_every_op(kernel):
    a = kernel.alias
    e_i = np.zeros(0, dtype=np.int32)
    e_b = np.zeros(0, dtype=bool)
    bufs = _bufs(a, [
        _srs(a, "x", e_i, "int32"),
        _srs(a, "y", e_i, "int32"),
        _srs(a, "e", e_i, "int32"),
        _srs(a, "m", e_b, "bool"),
        a["ir_compare"]("c", "x", "y", "<"),
        a["ir_map"]("mp", "x", "add", 1),
        a["ir_mask"]("mk", "m", "m", "and"),
        a["ir_where"]("w", "m", "x", "y"),
        a["ir_gather"]("g", "x", "e"),
        a["ir_filter"]("f", "x", "m"),
    ])
    for name in ("c", "mp", "mk", "w", "g", "f"):
        assert np.asarray(_plain(bufs[name])).size == 0, name


@pytest.mark.fast
def test_null_nan_and_dtype_contracts(kernel):
    a = kernel.alias
    # compare validity = AND of operands; NaN is never equal to itself.
    x = np.array([1.0, np.nan, 3.0], dtype=np.float32)
    y = np.array([1.0, np.nan, 2.0], dtype=np.float32)
    vx = np.array([True, True, False])
    vy = np.array([True, False, True])
    bufs = _bufs(a, [
        _srs(a, "x", x, "float32", vx), _srs(a, "y", y, "float32", vy),
        a["ir_compare"]("eq", "x", "y", "=="),
        a["ir_compare"]("ne", "x", "y", "!="),
    ])
    assert _plain(bufs["eq"]).tolist() == [True, False, False]
    assert _plain(bufs["ne"]).tolist() == [False, True, True]
    assert _valid(bufs.get("eq#validity"), 3).tolist() == [True, False, False]
    # where: invalid mask takes the false branch; chosen-branch validity.
    m = np.array([True, False, True])
    mv = np.array([True, False, True])
    t = np.array([10, 20, 30], dtype=np.int64)
    f = np.array([1, 2, 3], dtype=np.int64)
    tv = np.array([True, True, False])
    fv = np.array([True, True, True])
    bufs = _bufs(a, [
        _srs(a, "m", m, "bool", mv), _srs(a, "t", t, "int64", tv),
        _srs(a, "f", f, "int64", fv),
        a["ir_where"]("w", "m", "t", "f")])
    assert _plain(bufs["w"]).tolist() == [10, 2, 30]
    assert _valid(bufs.get("w#validity"), 3).tolist() == [True, True, False]
    # gather: validity follows the taken positions; dtype preserved.
    v = np.array([7, 8, 9, 10], dtype=np.int64)
    vv = np.array([True, False, True, True])
    bufs = _bufs(a, [
        _srs(a, "v", v, "int64", vv),
        _srs(a, "i", np.array([3, 1, 0], dtype=np.int32), "int32"),
        a["ir_gather"]("g", "v", "i")])
    assert _plain(bufs["g"]).dtype == np.int64
    assert _plain(bufs["g"]).tolist() == [10, 8, 7]
    assert _valid(bufs.get("g#validity"), 3).tolist() == [True, False, True]
    # map: validity = AND; int div keeps the source lane.
    x = np.array([7, -9, 5], dtype=np.int32)
    vx = np.array([True, False, True])
    bufs = _bufs(a, [
        _srs(a, "x", x, "int32", vx),
        a["ir_map"]("d", "x", "div", 2)])
    assert _plain(bufs["d"]).dtype == np.int32
    assert _plain(bufs["d"]).tolist() == [4, -4, 2]
    assert _valid(bufs.get("d#validity"), 3).tolist() == [True, False, True]


@pytest.mark.fast
def test_boundaries_and_repeated_calls(kernel):
    a = kernel.alias
    x = np.array([2 ** 31 - 1, -(2 ** 31), 0, 5], dtype=np.int32)
    jobs = [_srs(a, "x", x, "int32"),
            a["ir_compare"]("c", "x", 2 ** 31, "<"),
            a["ir_map"]("m", "x", "mul", 2)]
    first = _bufs(a, jobs)
    assert _plain(first["c"]).tolist() == [True, True, True, True]
    # int32 wraps mod 2**32 (NumPy lane rule), never saturates
    assert _plain(first["m"]).tolist() == [-2, 0, 0, 10]
    for _ in range(3):
        again = _bufs(a, jobs)
        assert np.array_equal(_plain(again["c"]), _plain(first["c"]))
        assert np.array_equal(_plain(again["m"]), _plain(first["m"]))


@pytest.mark.fast
def test_large_arrays_match_the_numpy_oracle(kernel):
    a = kernel.alias
    rng = np.random.default_rng(42)
    n = 1_000_000
    x = rng.integers(-(2 ** 20), 2 ** 20, size=n).astype(np.int32)
    y = rng.integers(1, 2 ** 20, size=n).astype(np.int32)
    m = rng.integers(0, 2, size=n).astype(bool)
    idx = rng.permutation(n).astype(np.int32)
    bufs = _bufs(a, [
        _srs(a, "x", x, "int32"), _srs(a, "y", y, "int32"),
        _srs(a, "m", m, "bool"), _srs(a, "i", idx, "int32"),
        a["ir_compare"]("c", "x", "y", "<="),
        a["ir_map"]("mp", "x", "add", "y"),
        a["ir_mask"]("mk", "m", op="not"),
        a["ir_where"]("w", "m", "x", "y"),
        a["ir_gather"]("g", "x", "i"),
        a["ir_filter"]("f", "x", "m"),
    ])
    assert np.array_equal(_plain(bufs["c"]), x <= y)
    assert np.array_equal(_plain(bufs["mp"]), (x + y).astype(np.int32))
    assert np.array_equal(_plain(bufs["mk"]), ~m)
    assert np.array_equal(_plain(bufs["w"]), np.where(m, x, y))
    assert np.array_equal(_plain(bufs["g"]), x[idx])
    assert np.array_equal(_plain(bufs["f"]), x[m])


@pytest.mark.fast
def test_scanner_and_reduce_edges_match_the_numpy_oracle(kernel):
    a = kernel.alias
    nan = float("nan")
    # cumsum: empty, int32 wrap, NaN forward propagation, validity copy.
    bufs = _bufs(a, [_srs(a, "x", np.zeros(0, np.int32), "int32"),
                     a["ir_cumsum"]("c", "x")])
    assert _plain(bufs["c"]).size == 0
    x = np.array([2 ** 31 - 1, 1, 1], dtype=np.int32)
    bufs = _bufs(a, [_srs(a, "x", x, "int32"), a["ir_cumsum"]("c", "x")])
    assert _plain(bufs["c"]).tolist() == [2 ** 31 - 1, -2 ** 31, -2 ** 31 + 1]
    x = np.array([1.0, nan, 3.0, 4.0], dtype=np.float64)
    v = np.array([True, True, True, False])
    bufs = _bufs(a, [_srs(a, "x", x, "float64", v),
                     a["ir_cumsum"]("c", "x")])
    got = _plain(bufs["c"])
    assert np.isnan(got[1]) and np.isnan(got[2]) and np.isnan(got[3])
    assert _plain(bufs["c#validity"]).tolist() == [True, True, True, False]
    # shift: empty, periods>=n, periods=0 keeps the no-sidecar shape,
    # NaN rides as a value, int64 boundary values survive exactly.
    bufs = _bufs(a, [_srs(a, "x", np.zeros(0, np.int32), "int32"),
                     a["ir_shift"]("s", "x", 1)])
    assert _plain(bufs["s"]).size == 0 and "s#validity" not in bufs
    bufs = _bufs(a, [_srs(a, "x", np.array([1, 2], np.int32), "int32"),
                     a["ir_shift"]("s", "x", 5)])
    assert _plain(bufs["s"]).tolist() == [0, 0]
    assert _plain(bufs["s#validity"]).tolist() == [False, False]
    bufs = _bufs(a, [_srs(a, "x", np.array([5, 6], np.int32), "int32"),
                     a["ir_shift"]("s", "x", 0)])
    assert _plain(bufs["s"]).tolist() == [5, 6] and "s#validity" not in bufs
    x = np.array([1.0, nan, 3.0], dtype=np.float32)
    bufs = _bufs(a, [_srs(a, "x", x, "float32"), a["ir_shift"]("s", "x", 1)])
    got = _plain(bufs["s"])
    assert got[0] == 0.0 and got[1] == 1.0 and np.isnan(got[2])
    x = np.array([2 ** 63 - 1, -(2 ** 63), 7], dtype=np.int64)
    bufs = _bufs(a, [_srs(a, "x", x, "int64"), a["ir_shift"]("s", "x", 1)])
    assert _plain(bufs["s"]).tolist() == [0, 2 ** 63 - 1, -(2 ** 63)]
    # reduce: identities on empty, no identity for min/max, all-NULL -> NaN,
    # bool keeps its logical kind, int64 sum wraps exactly, ddof honored.
    bufs = _bufs(a, [_srs(a, "e", np.zeros(0, np.int32), "int32"),
                     a["ir_reduce"]("rs", "e", "sum"),
                     a["ir_reduce"]("rc", "e", "count"),
                     a["ir_reduce"]("rm", "e", "mean")])
    assert bufs["rs"] == 0 and bufs["rc"] == 0
    assert isinstance(bufs["rm"], float) and np.isnan(bufs["rm"])
    with pytest.raises(ValueError, match="no identity"):
        _bufs(a, [_srs(a, "e", np.zeros(0, np.int32), "int32"),
                  a["ir_reduce"]("r", "e", "min")])
    with pytest.warns(UserWarning, match="all-NA"):
        bufs = _bufs(a, [
            _srs(a, "s", np.array([7, 8], np.int32), "int32", [0, 0]),
            a["ir_reduce"]("r", "s", "min", skipna=True)])
    assert isinstance(bufs["r"], float) and np.isnan(bufs["r"])
    bufs = _bufs(a, [_srs(a, "b", np.array([True, False, True]), "bool"),
                     a["ir_reduce"]("mx", "b", "max", skipna=True),
                     a["ir_reduce"]("mn", "b", "min", skipna=True)])
    assert bufs["mx"] is True and bufs["mn"] is False
    x = np.array([2 ** 63 - 1, 1, -2], dtype=np.int64)
    bufs = _bufs(a, [_srs(a, "x", x, "int64"),
                     a["ir_reduce"]("r", "x", "sum", skipna=True)])
    assert bufs["r"] == 2 ** 63 - 2  # exact i64 wrapping, not a float sum
    x = np.array([1.0, 2.0, 4.0])
    bufs = _bufs(a, [_srs(a, "x", x, "float64"),
                     a["ir_reduce"]("v0", "x", "var", skipna=True),
                     a["ir_reduce"]("v1", "x", "var", skipna=True, ddof=1),
                     a["ir_reduce"]("sd", "x", "std", skipna=True)])
    assert abs(bufs["v0"] - np.var(x)) < 1e-12
    assert abs(bufs["v1"] - np.var(x, ddof=1)) < 1e-12
    assert abs(bufs["sd"] - np.std(x)) < 1e-12
    # repeated calls are stable
    jobs = [_srs(a, "x", x, "float64"), a["ir_reduce"]("r", "x", "mean")]
    first = _bufs(a, jobs)["r"]
    for _ in range(3):
        assert _bufs(a, jobs)["r"] == first


@pytest.mark.fast
def test_scanner_and_reduce_large_arrays_match_the_numpy_oracle(kernel):
    a = kernel.alias
    rng = np.random.default_rng(42)
    n = 1_000_000
    xi = rng.integers(-(2 ** 20), 2 ** 20, size=n).astype(np.int32)
    xf = rng.standard_normal(n)
    bufs = _bufs(a, [
        _srs(a, "xi", xi, "int32"), _srs(a, "xf", xf, "float64"),
        a["ir_cumsum"]("ci", "xi"),
        a["ir_cumsum"]("cf", "xf"),
        a["ir_shift"]("si", "xi", 3),
        a["ir_reduce"]("ri", "xi", "sum"),
        a["ir_reduce"]("rf", "xf", "sum", skipna=True),
        a["ir_reduce"]("rm", "xf", "mean", skipna=True),
        a["ir_reduce"]("rmin", "xf", "min", skipna=True),
        a["ir_reduce"]("rvar", "xf", "var", skipna=True),
    ])
    acc = np.cumsum(xi.astype(np.int64), dtype=np.int64)
    w = acc % np.int64(2 ** 32)
    ref_ci = np.where(w >= np.int64(2 ** 31), w - np.int64(2 ** 32),
                      w).astype(np.int32)
    assert np.array_equal(_plain(bufs["ci"]), ref_ci)
    assert np.array_equal(_plain(bufs["cf"]), np.cumsum(xf, dtype=np.float64))
    ref_si = np.zeros(n, dtype=np.int32)
    ref_si[3:] = xi[:n - 3]
    assert np.array_equal(_plain(bufs["si"]), ref_si)
    assert bufs["ri"] == int(xi.astype(np.int64).sum())
    assert abs(bufs["rf"] - float(xf.sum())) <= 1e-9 * abs(float(xf.sum()))
    assert abs(bufs["rm"] - float(xf.mean())) <= 1e-12
    assert bufs["rmin"] == float(xf.min())
    assert abs(bufs["rvar"] - float(xf.var())) <= 1e-9 * float(xf.var())


@pytest.mark.fast
def test_reduce_float_sum_tolerance_across_data(kernel):
    """The 8-accumulator sum keeps the accepted last-bit tolerance.

    Owner review 2026-12-14: the multi-accumulator order may differ from the
    sequential/NumPy pairwise order in the last bits ONLY with explicit,
    tested tolerances. Contract: |got - oracle| <= 1e-9 * max(1, |oracle|),
    enforced here over 1000 seed-42 cases with varied length, magnitude,
    validity and lane width (f64 and f32).
    """
    a = kernel.alias
    rng = np.random.default_rng(42)
    for case in range(1000):
        n = int(rng.integers(1, 2000))
        kind = case % 4
        if kind == 0:
            x = rng.standard_normal(n)
        elif kind == 1:
            x = rng.standard_normal(n) * 10.0 ** int(rng.integers(-6, 7))
        elif kind == 2:
            x = rng.uniform(-1e6, 1e6, n)
        else:
            # Large offset: catastrophic cancellation is the worst case for
            # any reordering, so it is the case the tolerance must survive.
            x = rng.standard_normal(n) + 1e8
        valid = None
        if case % 3 == 0:
            valid = rng.integers(0, 2, n).astype(bool)
        if case % 5 == 0:
            # f32 lane: the kernel widens to f64 and sums there, so the
            # oracle is the f64 sum of the f32 values.
            x = x.astype(np.float32)
            jobs = [_srs(a, "x", x, "float32", valid),
                    a["ir_reduce"]("r", "x", "sum", skipna=True)]
            ref = x.astype(np.float64)
        else:
            jobs = [_srs(a, "x", x, "float64", valid),
                    a["ir_reduce"]("r", "x", "sum", skipna=True)]
            ref = x
        got = _bufs(a, jobs)["r"]
        ref = ref if valid is None else np.where(valid, ref, np.nan)
        want = float(np.nansum(ref))
        tol = 1e-9 * max(1.0, abs(want))
        assert abs(got - want) <= tol, (case, n, kind, got, want, abs(got - want), tol)


# ---------------------------------------------------------------- timing
def _bench(fn, repeat=7):
    best = float("inf")
    for _ in range(repeat):
        t0 = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - t0)
    return best * 1e3


@pytest.mark.fast
def test_before_after_timing_seed_42(kernel):
    """One timing per migrated op: pre-S8 NumPy expression vs the Rust lane.

    Both sides use the SAME seed-42 buffers. The 'after' number is the
    production wrapper, FFI call included.
    """
    a = kernel.alias
    g = _cpu_globals(a)
    nmap, ncmp = g["_native_map"], g["_native_compare"]
    nwhere, ngather = g["_native_where"], g["_native_gather"]
    nselect, nmask = g["_native_select"], g["_native_mask"]
    rng = np.random.default_rng(42)
    n = 1_000_000
    x = rng.integers(-(2 ** 20), 2 ** 20, size=n).astype(np.int32)
    y = rng.integers(1, 2 ** 20, size=n).astype(np.int32)
    m = rng.integers(0, 2, size=n).astype(bool)
    m2 = rng.integers(0, 2, size=n).astype(bool)
    idx = rng.permutation(n).astype(np.int32)
    rows = [
        ("map add",
         lambda: (x + y).astype(x.dtype), lambda: nmap(x, "add", y)),
        ("compare <",
         lambda: x < y, lambda: ncmp(x, y, "<")),
        ("where",
         lambda: np.where(m, x, y), lambda: nwhere(m, x, y)),
        ("gather",
         lambda: x[idx], lambda: ngather(x, idx)),
        ("filter",
         lambda: x[m], lambda: nselect(x, m)),
        ("mask and (packed in+out)",
         lambda: m & m2, lambda: nmask(m, m2, "and")),
    ]
    print("\nop                        numpy_ms  rust_ms   speedup")
    for label, before, after in rows:
        tb, ta = _bench(before), _bench(after)
        print(f"{label:<24} {tb:8.3f} {ta:8.3f}   {tb / ta:6.2f}x")
        assert ta > 0.0


# ------------------------------------------------------------------ sort
def _stable_desc_ref(k):
    """Independent stable-descending oracle: reverse group order, keep ties."""
    asc = np.argsort(k, kind="stable")
    if asc.size == 0:
        return asc
    sk = k[asc]
    ch = np.empty(sk.shape, dtype=bool)
    ch[0] = True
    if sk.size > 1:
        ch[1:] = sk[1:] != sk[:-1]
    grp = np.cumsum(ch)
    rev = grp.max(initial=0) - grp
    return asc[np.argsort(rev, kind="stable")]


@pytest.mark.fast
def test_sort_calls_the_exact_ffi_symbols(kernel):
    a = kernel.alias
    ng = _native_globals(a)
    cases = [
        ("int32", np.array([5, -1, 3, 0, 9], np.int32), "nf_sort_perm_i32"),
        ("int64", np.array([2 ** 40, -5, 7, 2 ** 40 - 1], np.int64),
         "nf_sort_perm_i64"),
        ("float64", np.array([1.5, np.nan, -0.0, 2.5], np.float64),
         "nf_sort_perm_f64"),
        # float32 and bool are widened exactly to the f64/i32 radix lanes.
        ("float32", np.array([1.5, -2.5, 0.5], np.float32),
         "nf_sort_perm_f64"),
        ("bool", np.array([True, False, True, False]), "nf_sort_perm_i32"),
    ]
    for dtype, x, sym in cases:
        jobs = [_srs(a, "x", x, dtype), a["ir_sort"]("p", "x")]
        want = _warm(a, jobs)["p"]
        with _SymbolSpy(ng, sym) as spy:
            got = _bufs(a, jobs)["p"]
        assert spy.calls >= 1, (dtype, spy.calls)
        assert np.array_equal(np.asarray(got), np.asarray(want)), dtype


@pytest.mark.fast
def test_sort_missing_symbol_is_a_named_error(kernel):
    a = kernel.alias
    ng = _native_globals(a)
    jobs = [_srs(a, "x", np.array([5, -1, 3, 0], np.int32), "int32"),
            a["ir_sort"]("p", "x")]
    _warm(a, jobs)
    with _SymbolAbsent(ng, "nf_sort_perm_i32"):
        with pytest.raises(RuntimeError, match="nf_sort_perm_i32"):
            _bufs(a, jobs)
    jobs = [_srs(a, "x", np.array([1.5, -0.5, 2.5], np.float64), "float64"),
            a["ir_sort"]("p", "x")]
    _warm(a, jobs)
    with _SymbolAbsent(ng, "nf_sort_perm_f64"):
        with pytest.raises(RuntimeError, match="nf_sort_perm_f64"):
            _bufs(a, jobs)


@pytest.mark.fast
def test_sort_text_orders_by_value_with_an_unsorted_dictionary(kernel):
    """Owner decision: TEXT sorts by the text VALUE, not by raw code number.

    The dictionary here is deliberately unsorted; the kept test caught a real
    defect where codes were sorted as if they were ranks.
    """
    import numfast as nf

    k = nf.get_kernel()
    codes = np.array([0, 1, 0, 2], dtype=np.int32)
    tcol = nf.Series(k, "t", codes, "text",
                     sidecar={"values": ["b", "a", "c"]})
    vcol = nf.Series(k, "v", np.array([10, 20, 30, 40], np.int32), "int32")
    out = nf.app().query(nf.Table(k, {"t": tcol, "v": vcol})).sort("t").compile()
    assert out.column("t").to_numpy().tolist() == ["a", "b", "b", "c"]
    assert out.column("v").to_numpy().tolist() == [20, 10, 30, 40]


@pytest.mark.fast
def test_sort_edges_and_null_last_match_the_numpy_oracle(kernel):
    a = kernel.alias

    def perm(x, dtype, desc=False, validity=None):
        jobs = [_srs(a, "x", x, dtype, validity),
                a["ir_sort"]("p", "x", descending=desc)]
        return np.asarray(_bufs(a, jobs)["p"]).tolist()

    assert perm(np.zeros(0, np.int32), "int32") == []
    assert perm(np.array([7], np.int32), "int32") == [0]
    assert perm(np.array([2, 2, 2, 2], np.int32), "int32") == [0, 1, 2, 3]
    for desc in (False, True):
        x = np.array([3, 1, 2, 1, 3, 0], np.int32)
        ref = _stable_desc_ref(x) if desc else np.argsort(x, kind="stable")
        assert perm(x, "int32", desc) == ref.tolist()
    x = np.array([2 ** 63 - 1, -(2 ** 63), 0, -(2 ** 63)], np.int64)
    assert perm(x, "int64") == np.argsort(x, kind="stable").tolist()
    # NaN sorts last ascending, first descending; -0.0 == 0.0 stays stable.
    x = np.array([1.5, np.nan, -0.0, np.inf, 0.0, -np.inf], np.float64)
    assert perm(x, "float64") == np.argsort(x, kind="stable").tolist()
    assert perm(x, "float64", True) == _stable_desc_ref(x).tolist()
    # NULL keys go last in input order, both directions.
    v = np.array([1, 0, 1, 0])
    for desc in (False, True):
        got = perm(np.array([3, 1, 2, 0], np.int32), "int32", desc, v)
        assert got[2:] == [1, 3], got
    # repeated calls are stable
    x = np.random.default_rng(42).integers(-9, 9, size=1000).astype(np.int32)
    first = perm(x, "int32")
    for _ in range(3):
        assert perm(x, "int32") == first
    # large array against the oracle
    x = np.random.default_rng(42).integers(-(2 ** 30), 2 ** 30,
                                          size=1_000_000).astype(np.int32)
    assert perm(x, "int32") == np.argsort(x, kind="stable").tolist()


# ----------------------------------------------------------------- group
def _group_carry(a, k, v, ops, kdtype="int64", vdtype="int32",
                 kvalid=None, vvalid=None):
    jobs = [_srs(a, "v", v, vdtype, vvalid), _srs(a, "k", k, kdtype, kvalid),
            a["ir_groupby_multi"]("G", ["v"], "k", {"v": ops},
                                  result="carry")]
    return _bufs(a, jobs)["G"]


@pytest.mark.fast
def test_group_calls_the_exact_ffi_symbols(kernel):
    a = kernel.alias
    ng = _native_globals(a)
    keys = np.array([0, 10_000_000, -7, 10_000_000, 0, -7, 2 ** 31 - 1, 5],
                    dtype=np.int64)
    vals = np.array([1, 2, 3, 4, 5, 6, 7, 8], dtype=np.int32)
    jobs = [_srs(a, "v", vals, "int32"), _srs(a, "k", keys, "int64"),
            a["ir_groupby_multi"]("G", ["v"], "k",
                                  {"v": ("sum", "count", "mean")},
                                  result="carry")]
    _warm(a, jobs)
    with _SymbolSpy(ng, "nf_group_id_sorted_i64") as ids:
        with _SymbolSpy(ng, "nf_group_accum_i64") as acc:
            got = _bufs(a, jobs)["G"]
    assert ids.calls == 1, ids.calls
    assert acc.calls == 1, acc.calls
    assert got.ukeys.tolist() == [-7, 0, 5, 10_000_000, 2 ** 31 - 1]
    assert got.sums["v"].tolist() == [9, 6, 8, 6, 7]
    assert got.counts.tolist() == [2, 2, 1, 2, 1]


@pytest.mark.fast
def test_group_missing_symbol_is_a_named_error(kernel):
    a = kernel.alias
    ng = _native_globals(a)
    keys = np.array([0, 10_000_000, -7, 10_000_000], dtype=np.int64)
    vals = np.array([1, 2, 3, 4], dtype=np.int32)
    jobs = [_srs(a, "v", vals, "int32"), _srs(a, "k", keys, "int64"),
            a["ir_groupby_multi"]("G", ["v"], "k", {"v": ("sum",)},
                                  result="carry")]
    _warm(a, jobs)
    for sym in ("nf_group_id_sorted_i64", "nf_group_accum_i64"):
        with _SymbolAbsent(ng, sym):
            with pytest.raises(RuntimeError, match=sym):
                _bufs(a, jobs)


@pytest.mark.fast
def test_group_nunique_calls_the_native_run_count(kernel):
    a = kernel.alias
    ng = _native_globals(a)
    k = np.array([0, 0, 1, 1, 2], np.int64)
    v = np.array([7, 7, 5, 6, 5], np.int32)
    jobs = [_srs(a, "v", v, "int32"), _srs(a, "k", k, "int64"),
            a["ir_count_distinct"]("nd", "v", "k")]
    want = _warm(a, jobs)["nd"]
    with _SymbolSpy(ng, "nf_group_run_count_i32") as spy:
        got = _bufs(a, jobs)["nd"]
    assert spy.calls == 1, spy.calls
    assert {int(x): int(y) for x, y in dict(want).items()} == {
        int(x): int(y) for x, y in dict(got).items()}
    assert dict(got) == {0: 1, 1: 2, 2: 1}


@pytest.mark.fast
def test_group_nunique_missing_symbol_is_a_named_error(kernel):
    a = kernel.alias
    ng = _native_globals(a)
    jobs = [_srs(a, "v", np.array([7, 7, 5], np.int32), "int32"),
            _srs(a, "k", np.array([0, 0, 1], np.int64), "int64"),
            a["ir_count_distinct"]("nd", "v", "k")]
    _warm(a, jobs)
    with _SymbolAbsent(ng, "nf_group_run_count_i32"):
        with pytest.raises(RuntimeError, match="nf_group_run_count_i32"):
            _bufs(a, jobs)


@pytest.mark.fast
def test_group_edges_match_the_numpy_oracle(kernel):
    a = kernel.alias
    # Empty input -> no groups, same dtypes.
    c = _group_carry(a, np.zeros(0, np.int64), np.zeros(0, np.int32), ("sum",))
    assert c.ukeys.size == 0 and c.sums["v"].dtype == np.int64
    # NULL key rows are in no group; NULL measure rows drop out of a
    # single-measure group set (pinned v0 behaviour).
    k = np.array([2, 0, 2, 0, 1, 1], np.int64)
    v = np.array([1, 10, 3, 30, 100, 7], np.int32)
    kv = np.array([1, 1, 0, 1, 1, 0])
    vv = np.array([1, 1, 1, 0, 1, 1])
    c = _group_carry(a, k, v, ("sum", "count"), kvalid=kv, vvalid=vv)
    # Groups come from the key alone (multi-measure rule): k=0 keeps both its
    # rows, so the SHARED count is 2 while the measure's own count is 1.
    assert c.ukeys.tolist() == [0, 1, 2]
    assert c.sums["v"].tolist() == [10, 100, 1]
    assert c.counts.tolist() == [2, 1, 1]
    assert c.counts_of("v").tolist() == [1, 1, 1]
    # NaN is a value in sum/min/max; bool sums ride the f64 lane.
    v = np.array([1.0, np.nan, 3.0], np.float64)
    k = np.array([0, 0, 1], np.int64)
    c = _group_carry(a, k, v, ("sum", "min", "max"), vdtype="float64")
    assert np.isnan(c.sums["v"][0]) and c.sums["v"][1] == 3.0
    assert np.isnan(c.mins["v"][0]) and np.isnan(c.maxs["v"][0])
    b = np.array([True, False, True])
    c = _group_carry(a, np.array([0, 0, 1], np.int64), b, ("sum", "min", "max"),
                     vdtype="bool")
    assert c.sums["v"].dtype == np.float64 and c.sums["v"].tolist() == [1.0, 1.0]
    assert c.mins["v"].tolist() == [False, True]
    # A group with no valid row for a measure (key-only group set keeps it
    # alive): int min promotes to f64 NaN, f32 min promotes too (the
    # accepted _empty_as_nan rule).
    v = np.array([5, 6, 7], np.int32)
    vv = np.array([1, 0, 0])
    c = _group_carry(a, np.array([0, 1, 1], np.int64), v, ("min",),
                     vvalid=vv)
    assert c.mins["v"].dtype == np.float64
    assert c.mins["v"][0] == 5.0 and np.isnan(c.mins["v"][1])
    v = np.array([5, 6, 7], np.float32)
    c = _group_carry(a, np.array([0, 1, 1], np.int64), v, ("min",),
                     vdtype="float32", vvalid=vv)
    assert c.mins["v"].dtype == np.float64
    assert c.mins["v"][0] == 5.0 and np.isnan(c.mins["v"][1])
    c_ref = c
    # Exact int64 sums wrap; never a float64 bincount.
    big = np.array([2 ** 60 + 1, 2 ** 60 + 1, -(2 ** 62)], np.int64)
    c = _group_carry(a, np.array([0, 0, 1], np.int64), big, ("sum",),
                     vdtype="int64")
    assert c.sums["v"].tolist() == [2 ** 61 + 2, -(2 ** 62)]
    # repeated calls are stable
    for _ in range(3):
        c2 = _group_carry(a, np.array([0, 1, 1], np.int64),
                          np.array([5, 6, 7], np.float32), ("min",),
                          vdtype="float32", vvalid=vv)
        assert np.array_equal(c2.mins["v"], c_ref.mins["v"], equal_nan=True)


@pytest.mark.fast
def test_group_large_matches_the_numpy_oracle(kernel):
    a = kernel.alias
    rng = np.random.default_rng(42)
    n = 1_000_000
    # Wide key span: the Planner refuses dense, so the native grouped core
    # (not the dense_by_code lane) serves the query.
    k = rng.integers(-(2 ** 40), 2 ** 40, size=n).astype(np.int64)
    v = rng.integers(-1000, 1000, size=n).astype(np.int32)
    c = _group_carry(a, k, v, ("sum", "count", "mean"))
    uk = np.unique(k)
    assert c.ukeys.tolist() == uk.tolist()
    order = np.argsort(k, kind="stable")
    sk = k[order]
    starts = np.flatnonzero(np.r_[True, sk[1:] != sk[:-1]])
    ref_sums = np.add.reduceat(v[order].astype(np.int64), starts)
    ref_counts = np.diff(np.r_[starts, n])
    assert np.array_equal(c.sums["v"], ref_sums)
    assert np.array_equal(c.counts, ref_counts)
    assert np.allclose(c.means("v"), ref_sums / ref_counts)


@pytest.mark.fast
def test_before_after_timing_sort_and_group_seed_42(kernel):
    """Slices 4-5: pre-S8 NumPy expression vs the Rust lane, seed 42."""
    a = kernel.alias
    g = _cpu_globals(a)
    nsort = g["_native_sort_step"]
    ngroup = g["_native_group_carry"]
    rng = np.random.default_rng(42)
    n = 1_000_000
    x = rng.integers(-(2 ** 30), 2 ** 30, size=n).astype(np.int32)
    keys = rng.integers(0, n // 4, size=n).astype(np.int64)
    vals = rng.integers(-1000, 1000, size=n).astype(np.int32)

    def _numpy_group():
        uk, inv = np.unique(keys, return_inverse=True)
        return uk, np.bincount(inv, weights=vals.astype(np.float64))

    def _native_group():
        return ngroup([keys], [vals], ["v"], {"v": ("sum",)}, [None],
                      None)[0].sums["v"]

    rows = [
        ("sort int32", lambda: np.argsort(x, kind="stable"),
         lambda: nsort(x, False)[0]),
        ("group sum int32", _numpy_group, _native_group),
    ]
    print("\nop                        numpy_ms  rust_ms   speedup")
    for label, before, after in rows:
        tb, ta = _bench(before), _bench(after)
        print(f"{label:<24} {tb:8.3f} {ta:8.3f}   {tb / ta:6.2f}x")
        assert ta > 0.0


@pytest.mark.fast
def test_before_after_timing_scanner_and_reduce_seed_42(kernel):
    """Slices 2-3: the pre-S8 NumPy expression vs the Rust lane, seed 42.

    Same buffers on both sides; the 'after' number is the production wrapper,
    FFI call included.
    """
    a = kernel.alias
    g = _cpu_globals(a)
    ncumsum = g["_native_cumsum"]
    nshift = g["_native_shift"]
    nreduce = g["_native_reduce"]
    rng = np.random.default_rng(42)
    n = 1_000_000
    xi = rng.integers(-(2 ** 20), 2 ** 20, size=n).astype(np.int32)
    xf = rng.standard_normal(n)

    def _cumsum_i32_ref(x):
        acc = np.cumsum(x.astype(np.int64), dtype=np.int64)
        w = acc % np.int64(2 ** 32)
        return np.where(w >= np.int64(2 ** 31),
                        w - np.int64(2 ** 32), w).astype(np.int32)

    def _shift_ref(x, p):
        out = np.zeros(x.size, dtype=x.dtype)
        out[p:] = x[:-p]
        return out

    rows = [
        ("cumsum int32", lambda: _cumsum_i32_ref(xi), lambda: ncumsum(xi)),
        ("cumsum float64", lambda: np.cumsum(xf), lambda: ncumsum(xf)),
        ("shift int32 p=1", lambda: _shift_ref(xi, 1),
         lambda: nshift(xi, 1)),
        ("reduce sum i32", lambda: np.sum(xi, dtype=np.int64),
         lambda: nreduce(xi, "sum")),
        ("reduce mean f64", lambda: np.mean(xf),
         lambda: nreduce(xf, "mean")),
        ("reduce min f64", lambda: np.min(xf),
         lambda: nreduce(xf, "min")),
        ("reduce var f64", lambda: np.var(xf),
         lambda: nreduce(xf, "var")),
    ]
    print("\nop                        numpy_ms  rust_ms   speedup")
    for label, before, after in rows:
        tb, ta = _bench(before), _bench(after)
        print(f"{label:<24} {tb:8.3f} {ta:8.3f}   {tb / ta:6.2f}x")
        assert ta > 0.0



# ------------------------------------------------------------ join / lookup
# Slice 6. `join` is the Join Extension's native dispatch; `lookup` is the IR
# lookup branch of the CPU driver. Both are proved the same way as the other
# slices: the exact FFI symbol observed on the production path, a forced
# absence that must be a NAMED error, and the semantics against an
# independent oracle.

def _pub_alias():
    """Alias of the SINGLETON kernel the public nf.join/nf.lookup call."""
    import numfast as nf
    return nf.get_kernel().alias


def _join_globals(a):
    """Module globals of the live Join/_lib/native.py production dispatch."""
    return a["join_inner"].__globals__["_prod_inner"].__globals__


def _join_i64_globals(a):
    """Module globals of the live Join/_lib/native_i64.py lane."""
    return a["join_inner_i64"].__globals__["_i64_inner"].__globals__


def _pub(a, name, data, dtype, validity=None):
    import numfast as nf
    return nf.Series(nf.get_kernel(), name,
                     np.ascontiguousarray(data, dtype=dtype), dtype,
                     validity=(None if validity is None
                               else np.asarray(validity, dtype=bool)))


@contextlib.contextmanager
def _serial_join_lane(ng):
    """Force the serial binary-search lane: no fused, gather or hash probe."""
    saved = (ng["_fused_ok"], ng["_gather_ok"])
    ng["_fused_ok"] = False
    ng["_gather_ok"] = False
    try:
        with _SymbolAbsent(ng, "nf_join_probe", key="_dll"):
            yield
    finally:
        ng["_fused_ok"], ng["_gather_ok"] = saved


def _join_args(a):
    # Deliberately UNSORTED build keys/payloads: the serial lane must align
    # the payload with the sorted key image, not with the raw build order.
    return (_pub(a, "k", [1, 2, 3, 2, 7], "int32"),
            _pub(a, "v1", [10, 20, 30, 40, 70], "int32"),
            _pub(a, "rk", [4, 2, 3], "int32"),
            _pub(a, "v2", [400, 200, 300], "int32"))


def _same_public(got, want, nf, keys):
    for key in keys:
        g, w = nf.to_numpy(got[key]), nf.to_numpy(want[key])
        assert g.dtype == w.dtype, (key, g.dtype, w.dtype)
        assert np.array_equal(g, w), (key, g, w)


@pytest.mark.fast
def test_join_public_path_calls_the_fused_ffi_symbols():
    import numfast as nf
    a = _pub_alias()
    ng = _join_globals(a)
    args = _join_args(a)
    want_inner = nf.join(*args, how="inner")   # warms the optional-ABI memos
    want_left = nf.join(*args, how="left")
    assert want_inner["backend"] == "fused"
    with _SymbolSpy(ng, "nf_join_fused_inner_i32", key="_dll") as spy:
        got = nf.join(*args, how="inner")
    assert spy.calls == 1, spy.calls
    _same_public(got, want_inner, nf, ("keys", "left", "right"))
    with _SymbolSpy(ng, "nf_join_fused_left_i32", key="_dll") as spy:
        got = nf.join(*args, how="left")
    assert spy.calls == 1, spy.calls
    _same_public(got, want_left, nf, ("keys", "left", "right", "valid"))


@pytest.mark.fast
def test_join_serial_lane_calls_nf_bsearch():
    import numfast as nf
    a = _pub_alias()
    ng = _join_globals(a)
    args = _join_args(a)
    want_inner = nf.join(*args, how="inner")
    want_left = nf.join(*args, how="left")
    with _serial_join_lane(ng):
        nf.join(*args, how="inner")  # warm: argtypes live on the real symbol
        with _SymbolSpy(ng, "nf_bsearch_i32", key="_dll") as spy:
            got = nf.join(*args, how="inner")
        assert got["backend"] == "probe+bsearch"
        assert spy.calls == 1, spy.calls
        _same_public(got, want_inner, nf, ("keys", "left", "right"))
        with _SymbolSpy(ng, "nf_bsearch_i32", key="_dll") as spy:
            got = nf.join(*args, how="left")
        assert got["backend"] == "probe+bsearch"
        assert spy.calls == 1, spy.calls
        _same_public(got, want_left, nf, ("keys", "left", "right", "valid"))


@pytest.mark.fast
def test_join_required_symbols_absent_are_named_errors():
    import numfast as nf
    a = _pub_alias()
    ng = _join_globals(a)
    args = _join_args(a)
    nf.join(*args, how="inner")  # warm: the DLL object exists
    with _SymbolAbsent(ng, "nf_join_build", key="_dll"):
        with pytest.raises(RuntimeError, match="nf_join_build"):
            nf.join(*args, how="inner")
    with _serial_join_lane(ng):
        with _SymbolAbsent(ng, "nf_bsearch_i32", key="_dll"):
            with pytest.raises(RuntimeError, match="nf_bsearch_i32"):
                nf.join(*args, how="inner")


@pytest.mark.fast
def test_join_i64_calls_nf_join_probe_i64_and_bsearch_without_it():
    import numfast as nf
    a = _pub_alias()
    ng = _join_i64_globals(a)
    args = (_pub(a, "k", [1, 1, 2, 3], "int64"),
            _pub(a, "v1", [10, 11, 20, 30], "int32"),
            _pub(a, "rk", [2, 3, 5], "int64"),
            _pub(a, "v2", [200, 300, 500], "int32"))
    want = nf.join(*args, how="inner")
    assert want["backend"] == "native_i64"
    with _SymbolSpy(ng, "nf_join_probe_i64", key="_dll") as spy:
        got = nf.join(*args, how="inner")
    assert spy.calls == 1, spy.calls
    _same_public(got, want, nf, ("keys", "left", "right"))
    # Probe symbol absent -> the serial nf_bsearch_i64 lane, same result.
    with _SymbolAbsent(ng, "nf_join_probe_i64", key="_dll"):
        nf.join(*args, how="inner")  # warm: argtypes live on the real symbol
        with _SymbolSpy(ng, "nf_bsearch_i64", key="_dll") as spy:
            got = nf.join(*args, how="inner")
        assert spy.calls == 1, spy.calls
        _same_public(got, want, nf, ("keys", "left", "right"))


def _join_oracle(lk, lv, rk, rv, how, lvalid=None, rvalid=None):
    """Independent per-row dict oracle (unique build keys, first match)."""
    lvalid = [True] * len(lk) if lvalid is None else list(map(bool, lvalid))
    rvalid = [True] * len(rk) if rvalid is None else list(map(bool, rvalid))
    table = {}
    for k, v, ok in zip(rk, rv, rvalid):
        if ok:
            assert int(k) not in table, "oracle domain: build keys must be unique"
            table[int(k)] = int(v)
    if how == "inner":
        ok, o1, o2 = [], [], []
        for k, v, good in zip(lk, lv, lvalid):
            if good and int(k) in table:
                ok.append(int(k))
                o1.append(int(v))
                o2.append(table[int(k)])
        return (np.array(ok, np.int32), np.array(o1, np.int32),
                np.array(o2, np.int32))
    o2, valid = [], []
    for k, v, good in zip(lk, lv, lvalid):
        hit = good and int(k) in table
        valid.append(bool(hit))
        o2.append(table[int(k)] if hit else 0)
    return (np.asarray(lk, np.int32), np.asarray(lv, np.int32),
            np.asarray(o2, np.int32), np.asarray(valid, bool))


@pytest.mark.fast
def test_join_null_empty_boundary_and_repeated_calls():
    import numfast as nf
    a = _pub_alias()
    # NULL keys: invalid build rows never match; invalid probe rows miss.
    lk = np.array([20, 99, 10, 30], np.int32)
    lv = np.array([1, 2, 3, 4], np.int32)
    rk = np.array([10, 20, 30], np.int32)
    rv = np.array([100, 200, 300], np.int32)
    lvalid = np.array([True, True, True, False])
    rvalid = np.array([True, False, True])
    for how in ("inner", "left"):
        got = nf.join(_pub(a, "k", lk, "int32", lvalid),
                      _pub(a, "v1", lv, "int32"),
                      _pub(a, "rk", rk, "int32", rvalid),
                      _pub(a, "v2", rv, "int32"), how=how)
        want = _join_oracle(lk, lv, rk, rv, how, lvalid, rvalid)
        lanes = ("keys", "left", "right") + (("valid",) if how == "left" else ())
        for lane, w in zip(lanes, want):
            assert np.array_equal(nf.to_numpy(got[lane]), w), (how, lane)
    # Empty build / empty probe are defined, no engine call.
    e = np.zeros(0, np.int32)
    inner = nf.join(_pub(a, "k", [1, 2], "int32"), _pub(a, "v", [1, 2], "int32"),
                    _pub(a, "rk", e, "int32"), _pub(a, "v2", e, "int32"))
    assert all(nf.to_numpy(inner[c]).size == 0
               for c in ("keys", "left", "right"))
    left = nf.join(_pub(a, "k", [1, 2], "int32"), _pub(a, "v", [1, 2], "int32"),
                   _pub(a, "rk", e, "int32"), _pub(a, "v2", e, "int32"),
                   how="left")
    assert nf.to_numpy(left["valid"]).tolist() == [False, False]
    # int32 extremes survive (the i32 lane is exact over the full range).
    lo, hi = np.int32(-(2 ** 31)), np.int32(2 ** 31 - 1)
    got = nf.join(_pub(a, "k", [hi, lo, 0], "int32"),
                  _pub(a, "v", [7, 8, 9], "int32"),
                  _pub(a, "rk", [lo, hi], "int32"),
                  _pub(a, "v2", [80, 70], "int32"))
    assert nf.to_numpy(got["keys"]).tolist() == [hi, lo]
    assert nf.to_numpy(got["right"]).tolist() == [70, 80]
    # Repeated calls are stable.
    args = _join_args(a)
    first = nf.join(*args, how="left")
    for _ in range(3):
        again = nf.join(*args, how="left")
        _same_public(again, first, nf, ("keys", "left", "right", "valid"))


@pytest.mark.fast
def test_join_large_matches_the_searchsorted_oracle():
    import numfast as nf
    a = _pub_alias()
    rng = np.random.default_rng(42)
    n, s = 300_000, 50_000
    rk = rng.permutation(s).astype(np.int32)  # unique build keys
    rv = rng.integers(1, 101, s).astype(np.int32)
    lk = rng.integers(0, s + s // 4, n).astype(np.int32)
    lv = rng.integers(1, 101, n).astype(np.int32)
    order = np.argsort(rk.astype(np.int64), kind="stable")
    u, pu = rk[order], rv[order]
    pos = np.searchsorted(u, lk)
    in_range = pos < u.size
    hit = in_range & (u[np.where(in_range, pos, 0)] == lk)
    got = nf.join(_pub(a, "k", lk, "int32"), _pub(a, "v1", lv, "int32"),
                  _pub(a, "rk", rk, "int32"), _pub(a, "v2", rv, "int32"))
    assert np.array_equal(nf.to_numpy(got["keys"]), lk[hit])
    assert np.array_equal(nf.to_numpy(got["left"]), lv[hit])
    assert np.array_equal(nf.to_numpy(got["right"]), pu[pos[hit]])


# ---------------------------------------------------------------- lookup
@pytest.mark.fast
def test_lookup_calls_the_exact_ffi_symbols(kernel):
    a = kernel.alias
    ng = _native_globals(a)
    b = np.array([30, 10, 20], np.int32)
    p = np.array([20, 99, 10, 20], np.int32)
    jobs = [_srs(a, "b", b, "int32"), _srs(a, "p", p, "int32"),
            a["ir_lookup"]("L", "b", "p")]
    want = _warm(a, jobs)
    with _SymbolSpy(ng, "nf_unique_sorted_i32") as un:
        with _SymbolSpy(ng, "nf_bsearch_i32") as bs:
            got = _bufs(a, jobs)
    assert un.calls == 1 and bs.calls == 1, (un.calls, bs.calls)
    _assert_same(got["L"], want["L"], "lookup positions")
    _assert_same(got["L#hit"], want["L#hit"], "lookup hit")
    assert got["L#k"] == want["L#k"] == 3


@pytest.mark.fast
def test_lookup_public_path_calls_nf_bsearch():
    import numfast as nf
    a = _pub_alias()
    ng = _native_globals(a)
    build = _pub(a, "b", [30, 10, 20], "int32")
    probe = _pub(a, "p", [20, 99, 10, 20], "int32")
    want = nf.lookup(build, probe)
    with _SymbolSpy(ng, "nf_bsearch_i32") as spy:
        got = nf.lookup(build, probe)
    assert spy.calls == 1, spy.calls
    assert np.array_equal(nf.to_numpy(got["positions"]),
                          nf.to_numpy(want["positions"]))
    assert np.array_equal(nf.to_numpy(got["hit"]), nf.to_numpy(want["hit"]))
    assert got["k"] == want["k"] == 3


@pytest.mark.fast
def test_lookup_missing_symbols_are_named_errors(kernel):
    a = kernel.alias
    ng = _native_globals(a)
    jobs = [_srs(a, "b", np.array([5, 7], np.int32), "int32"),
            _srs(a, "p", np.array([5, 6], np.int32), "int32"),
            a["ir_lookup"]("L", "b", "p")]
    _warm(a, jobs)
    for sym in ("nf_unique_sorted_i32", "nf_bsearch_i32"):
        with _SymbolAbsent(ng, sym):
            with pytest.raises(RuntimeError, match=sym):
                _bufs(a, jobs)


def _lookup_oracle(build, probe):
    """Independent np.unique + searchsorted oracle (sorted-unique order)."""
    u = np.unique(build)
    pos = np.searchsorted(u, probe)
    in_range = pos < u.size
    hit = in_range & (u[np.where(in_range, pos, 0)] == probe)
    return np.where(hit, pos, -1).astype(np.int64), hit, int(u.size)


def rng_keys(n, seed=42):
    return np.random.default_rng(seed).permutation(n).astype(np.int32)


@pytest.mark.fast
def test_lookup_null_empty_boundary_and_repeated_calls():
    import numfast as nf
    a = _pub_alias()
    # NULL build/probe rows never match; positions index sorted-unique order.
    build = _pub(a, "b", [30, 10, 20, 40], "int32", [1, 1, 0, 1])
    probe = _pub(a, "p", [20, 99, 10, 30], "int32", [1, 1, 0, 1])
    out = nf.lookup(build, probe)
    assert nf.to_numpy(out["positions"]).tolist() == [-1, -1, -1, 1]
    assert nf.to_numpy(out["hit"]).tolist() == [False, False, False, True]
    assert out["k"] == 3
    # Empty build / empty probe.
    e = np.zeros(0, np.int32)
    out = nf.lookup(_pub(a, "b", e, "int32"), _pub(a, "p", [1, 2], "int32"))
    assert nf.to_numpy(out["positions"]).tolist() == [-1, -1]
    assert not nf.to_numpy(out["hit"]).any() and out["k"] == 0
    out = nf.lookup(_pub(a, "b", [1, 2], "int32"), _pub(a, "p", e, "int32"))
    assert nf.to_numpy(out["positions"]).size == 0 and out["k"] == 2
    # int32 extremes.
    lo, hi = np.int32(-(2 ** 31)), np.int32(2 ** 31 - 1)
    out = nf.lookup(_pub(a, "b", [hi, lo], "int32"),
                    _pub(a, "p", [lo, hi, 0], "int32"))
    assert nf.to_numpy(out["positions"]).tolist() == [0, 1, -1]
    assert nf.to_numpy(out["hit"]).tolist() == [True, True, False]
    # Duplicate build keys refuse by name, never collapse.
    with pytest.raises(ValueError, match="not unique"):
        nf.lookup(_pub(a, "b", [1, 1], "int32"), _pub(a, "p", [1], "int32"))
    # Repeated calls are stable.
    b = _pub(a, "b", rng_keys(1000), "int32")
    q = _pub(a, "p", rng_keys(2000), "int32")
    first = nf.lookup(b, q)
    for _ in range(3):
        again = nf.lookup(b, q)
        assert np.array_equal(nf.to_numpy(again["positions"]),
                              nf.to_numpy(first["positions"]))
        assert np.array_equal(nf.to_numpy(again["hit"]),
                              nf.to_numpy(first["hit"]))


@pytest.mark.fast
def test_lookup_large_matches_the_numpy_oracle():
    import numfast as nf
    a = _pub_alias()
    rng = np.random.default_rng(42)
    n, s = 200_000, 50_000
    build = rng.permutation(s).astype(np.int32)
    probe = rng.integers(0, s + s // 4, n).astype(np.int32)
    out = nf.lookup(_pub(a, "b", build, "int32"),
                    _pub(a, "p", probe, "int32"))
    pos, hit, k = _lookup_oracle(build, probe)
    assert out["k"] == k
    assert np.array_equal(nf.to_numpy(out["positions"]), pos)
    assert np.array_equal(nf.to_numpy(out["hit"]), hit)


@pytest.mark.fast
def test_before_after_timing_join_and_lookup_seed_42():
    """Slice 6: the pre-S8 NumPy expression vs the Rust lane, seed 42.

    Same seed-42 buffers on both sides; 'after' is the production wrapper,
    FFI call included.
    """
    import numfast as nf
    a = _pub_alias()
    ng = _join_globals(a)
    g = _cpu_globals(a)
    rng = np.random.default_rng(42)
    n, s = 1_000_000, 200_000
    rk = rng.permutation(s).astype(np.int32)
    rv = rng.integers(1, 101, s).astype(np.int32)
    lk = rng.integers(0, s, n).astype(np.int32)
    lv = rng.integers(1, 101, n).astype(np.int32)
    build = a["join_build"](rk, rv)[0]
    prod_inner = ng["prod_inner"]
    order = np.argsort(rk.astype(np.int64), kind="stable")
    u, pu = rk[order], rv[order]

    def before_join():
        pos = np.searchsorted(u, lk)
        in_range = pos < u.size
        hit = in_range & (u[np.where(in_range, pos, 0)] == lk)
        return lk[hit], lv[hit], pu[pos[hit]]

    def after_join():
        return prod_inner(lk, lv, build, threads=16)[0]

    nb, nbs = g["_native_unique_sorted"], g["_native_bsearch"]
    ncmp = g["_native_compare"]

    def before_lookup():
        o = np.argsort(rk.astype(np.int64), kind="stable")
        uu = rk[o]
        pos = np.searchsorted(uu, lk)
        in_range = pos < uu.size
        hit = in_range & (uu[np.where(in_range, pos, 0)] == lk)
        return np.where(hit, pos, -1), hit

    def after_lookup():
        uu = nb(rk)
        pos = nbs(uu, lk)
        return pos, ncmp(pos, 0, ">=")[0]

    rows = [
        ("join inner (probe+take)", before_join, after_join),
        ("lookup (sort+probe)", before_lookup, after_lookup),
    ]
    print("\nop                        numpy_ms  rust_ms   speedup")
    for label, before, after in rows:
        tb, ta = _bench(before), _bench(after)
        print(f"{label:<24} {tb:8.3f} {ta:8.3f}   {tb / ta:6.2f}x")
        assert ta > 0.0
