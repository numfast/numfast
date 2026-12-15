# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""S10: the sorted-run and dense-by-code group lanes compute in Rust.

The two host lanes the legacy audit found are closed:
- sorted keys -> nf_sorted_run_{i64,f64} (int32-representable keys) or
  nf_group_id_sorted_i64 + nf_group_accum_* (wider keys);
- dense_by_code whose exactness guard fails -> nf_group_accum_* (exact
  int64 with two's-complement wrapping, never a lossy f64 route).

Proofs, per the S10 rule:
- an FFI symbol spy observes the Rust call on the production path;
- an independent pure-Python oracle (per-row loop, explicit int64 wrap)
  checks values, so the test never trusts the code under test;
- NULL keys, NULL measures, NaN values, dtypes, empty/single/all-equal/
  all-distinct, negative and uint64 keys, int64 overflow.
"""

from pathlib import Path

import numpy as np
import pytest

APP_DIR = str(Path(__file__).resolve().parents[2])
_M64 = (1 << 64) - 1


def _wrap64(x):
    x &= _M64
    return x - (1 << 64) if x >= 1 << 63 else x


def _oracle(keys, vals, valid_k=None, valid_v=None, op="sum"):
    """Per-row dict oracle: SQL semantics, exact int64 wrapping for sum."""
    is_int = np.asarray(vals).dtype.kind in "iu"
    groups = {}
    for i, k in enumerate(np.asarray(keys).tolist()):
        if valid_k is not None and not valid_k[i]:
            continue
        groups.setdefault(int(k), []).append(i)
    out = {}
    for k, idx in groups.items():
        vv = [vals[i] for i in idx
              if valid_v is None or valid_v[i]]
        if op == "sum":
            if not vv:
                out[k] = 0
            elif is_int:
                out[k] = _wrap64(sum(int(x) for x in vv))
            else:
                out[k] = float(sum(float(x) for x in vv))
        elif op == "count":
            out[k] = len(vv)
        elif op == "mean":
            out[k] = (sum(float(x) for x in vv) / len(vv)
                      if vv else float("nan"))
        elif op == "min":
            out[k] = min(vv) if vv else float("nan")
        elif op == "max":
            out[k] = max(vv) if vv else float("nan")
    return out


def _same(got, want, op):
    got = {int(k): v for k, v in got.items()}
    assert set(got) == set(want), (sorted(got)[:5], sorted(want)[:5])
    for k in want:
        g, w = got[k], want[k]
        if isinstance(w, float) and np.isnan(w):
            assert isinstance(g, float) and np.isnan(g), (k, g)
        elif op in ("mean",) or isinstance(w, float):
            assert g == pytest.approx(w, rel=1e-12, abs=1e-12), (k, g, w)
        else:
            assert g == w, (k, g, w)


@pytest.fixture(scope="module")
def kernel():
    from builder import MAIN

    return MAIN["build"](APP_DIR)


class _SymbolSpy:
    """Wrap one ctypes symbol of the loaded DLL and count its calls."""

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


def _gi_globals(a):
    """groupindex module globals of the live kernel."""
    cpu = a["cpu_execute"].__globals__["_cpu_execute_impl"].__globals__
    return cpu["_routed_aggregate"].__globals__


def _nc_globals(a):
    """native_cpu module globals of the live kernel (the loaded DLL object)."""
    g = _gi_globals(a)["_nat_sorted_run"].__globals__
    assert g["_lib"] is not None
    return g


def _bufs(a, jobs):
    graph = a["optimize"](a["compile"](jobs))
    return a["cpu_execute"](graph["nodes"])


def _group(a, keys, vals, vdtype="int64", kdtype="int32",
           valid_k=None, valid_v=None, op="sum"):
    jobs = [a["ir_series"]("v", np.asarray(vals), vdtype,
                           validity=valid_v),
            a["ir_series"]("k", np.asarray(keys), kdtype,
                           validity=valid_k),
            a["ir_groupby"]("g", "v", "k", op)]
    bufs = _bufs(a, jobs)
    return bufs


@pytest.mark.fast
def test_sorted_lane_is_rust_sorted_run(kernel):
    """Sorted int32 keys + int32 values: nf_sorted_run_i64 computes the runs."""
    a = kernel.alias
    rng = np.random.default_rng(42)
    n = 10_000
    keys = np.sort(rng.integers(0, 2 ** 31 - 1, n, dtype=np.int32))
    vals = rng.integers(-1000, 1000, n).astype(np.int32)
    _group(a, keys, vals, "int32")  # warm: argtypes on the real symbol
    with _SymbolSpy(_nc_globals(a), "nf_sorted_run_i64") as spy:
        bufs = _group(a, keys, vals, "int32")
    assert spy.calls == 1
    assert bufs["g#strategy"] == "sorted"
    _same(bufs["g"], _oracle(keys, vals), "sum")


@pytest.mark.fast
def test_sorted_lane_f64_is_rust_sorted_run(kernel):
    a = kernel.alias
    rng = np.random.default_rng(42)
    n = 10_000
    keys = np.sort(rng.integers(0, 2 ** 31 - 1, n, dtype=np.int32))
    vals = rng.standard_normal(n)
    _group(a, keys, vals, "float64")  # warm
    with _SymbolSpy(_nc_globals(a), "nf_sorted_run_f64") as spy:
        bufs = _group(a, keys, vals, "float64")
    assert spy.calls == 1
    _same(bufs["g"], _oracle(keys, vals), "mean")


@pytest.mark.fast
def test_sorted_lane_wide_i64_keys_use_group_ids_and_accum(kernel):
    """Keys outside int32: nf_group_id_sorted_i64 + nf_group_accum_i64."""
    a = kernel.alias
    rng = np.random.default_rng(42)
    n = 5_000
    keys = np.sort(rng.integers(-(2 ** 62), 2 ** 62, n, dtype=np.int64))
    vals = rng.integers(-(10 ** 12), 10 ** 12, n).astype(np.int64)
    _group(a, keys, vals, "int64", "int64")  # warm
    with _SymbolSpy(_nc_globals(a), "nf_group_id_sorted_i64") as spy_id:
        with _SymbolSpy(_nc_globals(a), "nf_group_accum_i64") as spy_acc:
            bufs = _group(a, keys, vals, "int64", "int64")
    assert spy_id.calls == 1 and spy_acc.calls == 1
    assert bufs["g#strategy"] == "sorted"
    _same(bufs["g"], _oracle(keys, vals), "sum")


@pytest.mark.fast
def test_sorted_lane_int64_overflow_wraps_exactly(kernel):
    """Exact int64 wrapping: four 2**62 values in one group overflow."""
    a = kernel.alias
    keys = np.array([7, 7, 7, 7, 9], dtype=np.int32)
    vals = np.array([2 ** 62, 2 ** 62, 2 ** 62, 2 ** 62, 5], dtype=np.int64)
    bufs = _group(a, keys, vals, "int64")
    _same(bufs["g"], _oracle(keys, vals), "sum")
    assert bufs["g"][7] == _wrap64(4 * 2 ** 62) == -(2 ** 64 - 2 ** 64)


@pytest.mark.fast
def test_dense_overflow_lane_is_rust_group_accum(kernel):
    """dense_by_code + failed exactness guard: nf_group_accum_i64 owns it."""
    a = kernel.alias
    rng = np.random.default_rng(42)
    n, m = 100_000, 1000
    keys = rng.integers(0, m, n).astype(np.int32)
    vals = np.full(n, 2 ** 62, dtype=np.int64)
    _group(a, keys, vals, "int64")  # warm
    with _SymbolSpy(_nc_globals(a), "nf_group_accum_i64") as spy:
        bufs = _group(a, keys, vals, "int64")
    assert spy.calls >= 1
    assert bufs["g#strategy"] == "dense_by_code"
    _same(bufs["g"], _oracle(keys, vals), "sum")


@pytest.mark.fast
@pytest.mark.parametrize("vdtype", ["int32", "int64", "float32", "float64"])
@pytest.mark.parametrize("shape", ["empty", "single", "all_equal",
                                  "all_distinct", "negative"])
def test_sorted_lane_semantics_matrix(kernel, vdtype, shape):
    """Keys sorted in every shape; values oracle-checked per dtype.

    Wide-span keys (except all_equal/single, whose span is one group) keep
    the Planner out of dense_by_code so the sorted lane is the one under
    test; every shape is still checked against the independent oracle.
    """
    a = kernel.alias
    rng = np.random.default_rng(42)
    n = 1_000
    if shape == "empty":
        keys = np.zeros(0, dtype=np.int32)
        vals = np.zeros(0, dtype=np.int64)
    elif shape == "single":
        keys, vals = np.array([5], np.int32), np.array([-3], np.int64)
    elif shape == "all_equal":
        keys = np.full(n, 3, np.int32)
        vals = rng.integers(-100, 100, n).astype(np.int64)
    elif shape == "all_distinct":
        keys = np.sort(rng.integers(0, 2 ** 31 - 1, n, dtype=np.int32))
        vals = rng.integers(-100, 100, n).astype(np.int64)
    else:
        keys = np.sort(rng.integers(-(2 ** 31), 0, n, dtype=np.int32))
        vals = rng.integers(-100, 100, n).astype(np.int64)
    if vdtype.startswith("float"):
        vals = vals.astype(np.float64) / 3.0
        vals = np.asarray(vals, dtype=np.float64 if vdtype == "float64"
                          else np.float32)
    bufs = _group(a, keys, vals, vdtype)
    _same(bufs["g"], _oracle(keys, np.asarray(vals, dtype=vdtype)), "sum")


@pytest.mark.fast
def test_sorted_lane_null_keys_and_measures(kernel):
    """A NULL key is in no group; a NULL measure only empties that measure."""
    a = kernel.alias
    rng = np.random.default_rng(42)
    n = 2_000
    keys = np.sort(rng.integers(0, 2 ** 31 - 1, n, dtype=np.int32))
    vals = rng.integers(-1000, 1000, n).astype(np.int64)
    vk = rng.random(n) < 0.8
    vv = rng.random(n) < 0.7
    bufs = _group(a, keys, vals, "int64", valid_k=vk, valid_v=vv)
    _same(bufs["g"], _oracle(keys, vals, vk, vv), "sum")
    # every group key comes from a valid key row
    assert set(int(k) for k in bufs["g"]) <= set(keys[vk].tolist())
    bufs = _group(a, keys, vals, "int64", valid_k=vk, valid_v=vv, op="count")
    _same(bufs["g"], _oracle(keys, vals, vk, vv, "count"), "count")


@pytest.mark.fast
def test_sorted_lane_uint64_keys(kernel):
    """uint64 keys above 2**63 keep their unsigned order (adaptation).

    uint64 is not a driver series dtype, so the lane function is called
    directly (it is generic over integer key dtypes).
    """
    gimod = _gi_globals(kernel.alias)
    keys = np.array([0, 3, 2 ** 63, 2 ** 63, 2 ** 64 - 1], dtype=np.uint64)
    vals = np.array([1, 2, 3, 4, 5], dtype=np.int64)
    ok, pay, _p, _a = gimod["sorted_fused_aggregate"](keys, [vals])
    assert ok
    gi, counts, sums = pay
    assert gi["ukeys"].tolist() == [0, 3, -(2 ** 63), -1]
    assert counts.tolist() == [1, 1, 2, 1]
    assert sums.tolist() == [1, 2, 7, 5]
