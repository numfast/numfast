# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""S10: measured switching gates for `unique` and the int64 dictionary encode.

The native radix unique is not a universal winner: it loses to np.unique at
low cardinality and small n (measured), so the shared 1e5 gate stays and
NumPy keeps the lane below it. Above the gate the Rust kernel is observed by
an FFI spy. The text "U" path is a documented, measured NumPy fallback: the
utf8 conversion needed by nf_unique_dict_utf8 costs 3-4x what np.unique
costs on a fixed-width U array.
"""
from pathlib import Path

import numpy as np
import pytest

APP_DIR = str(Path(__file__).resolve().parents[2])
_MIN = 100_000


class _SymbolSpy:
    def __init__(self, native_globals, name, key="_lib"):
        self.g = native_globals
        self.name = name
        self.key = key
        self.calls = 0
        self.orig = None

    def __enter__(self):
        self.orig = getattr(self.g[self.key], self.name)
        outer = self

        def spy(*args):
            outer.calls += 1
            return outer.orig(*args)

        setattr(self.g[self.key], self.name, spy)
        return self

    def __exit__(self, *exc):
        setattr(self.g[self.key], self.name, self.orig)
        return False


@pytest.fixture(scope="module")
def kernel():
    from builder import MAIN

    return MAIN["build"](APP_DIR)


def _cpu_globals(a):
    return a["cpu_execute"].__globals__["_cpu_execute_impl"].__globals__


def _unique_sorted(a):
    return _cpu_globals(a)["_unique_sorted"]


def _nc_globals(a):
    return _cpu_globals(a)["_native_unique_sorted"].__globals__


@pytest.mark.fast
def test_unique_below_gate_stays_numpy(kernel):
    a = kernel.alias
    rng = np.random.default_rng(42)
    keys = rng.integers(0, 100, _MIN - 1).astype(np.int32)
    # load the DLL through the native lane once, then check the small lane
    _unique_sorted(a)(rng.integers(0, 100, _MIN).astype(np.int32))
    with _SymbolSpy(_nc_globals(a), "nf_unique_sorted_i32") as spy:
        got = _unique_sorted(a)(keys)
    assert spy.calls == 0
    assert np.array_equal(got, np.unique(keys))


@pytest.mark.fast
def test_unique_above_gate_is_rust_i32(kernel):
    a = kernel.alias
    rng = np.random.default_rng(42)
    keys = rng.integers(0, _MIN // 10, _MIN).astype(np.int32)
    _unique_sorted(a)(keys)  # warm
    with _SymbolSpy(_nc_globals(a), "nf_unique_sorted_i32") as spy:
        got = _unique_sorted(a)(keys)
    assert spy.calls == 1
    assert np.array_equal(got, np.unique(keys))


@pytest.mark.fast
def test_unique_above_gate_i64_uses_inverse_lane(kernel):
    a = kernel.alias
    rng = np.random.default_rng(42)
    keys = rng.integers(0, _MIN // 10, _MIN).astype(np.int64)
    _unique_sorted(a)(keys)  # warm
    with _SymbolSpy(_nc_globals(a), "nf_unique_inverse_i64") as spy:
        got = _unique_sorted(a)(keys)
    assert spy.calls == 1
    assert np.array_equal(got, np.unique(keys))


@pytest.mark.fast
def test_unique_op_above_gate_matches_oracle(kernel):
    a = kernel.alias
    rng = np.random.default_rng(42)
    keys = rng.integers(-(2 ** 40), 2 ** 40, _MIN).astype(np.int64)
    jobs = [a["ir_series"]("k", keys, "int64"),
            a["ir_unique"]("u", "k")]
    bufs = a["cpu_execute"](a["optimize"](a["compile"](jobs))["nodes"])
    assert np.array_equal(np.asarray(bufs["u"]), np.unique(keys))
    assert int(bufs["u#ng"]) == np.unique(keys).size


@pytest.mark.fast
def test_dict_encode_i64_above_gate_is_rust(kernel):
    a = kernel.alias
    rng = np.random.default_rng(42)
    vals = rng.integers(-(2 ** 40), 2 ** 40, _MIN).tolist()
    a["dictionary_encode"](vals)  # warm the native module resolution
    dict_mod = a["dictionary_encode"].__globals__["_encode_impl"].__globals__
    fn = dict_mod["_native_attr"]("unique_inverse")
    assert fn is not None
    with _SymbolSpy(fn.__globals__, "nf_unique_inverse_i64") as spy:
        r = a["dictionary_encode"](vals)
    assert spy.calls == 1
    uniq, inv = np.unique(np.asarray(vals, dtype=np.int64), return_inverse=True)
    assert np.array_equal(np.asarray(r["dictionary"]), uniq)
    assert np.array_equal(np.asarray(r["codes"]), inv.astype(np.int32))
    assert r["metadata"]["d"] == uniq.size


@pytest.mark.fast
def test_dict_encode_text_u_path_documented_numpy(kernel):
    """The U-array encode path stays NumPy (measured 0.25-0.37x native)."""
    a = kernel.alias
    got = a["dictionary_encode"](["bb", "aa", "bb", None, "cc"])
    assert got["values"] == ["aa", "bb", "cc"]
    assert list(np.asarray(got["codes"])) == [1, 0, 1, 0, 2]
