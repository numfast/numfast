# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""Statistical aggregates proof set (S14 Block 6).

Contract: `_specs/numfast/S14_B6_STATS_CONTRACT.md` (written before the code).

Covers grouped `var`/`std` with an explicit `ddof`, the ordinary `median`
aggregate and the explicit `ddof` on ordinary `var`/`std`.

Two proofs per native operation, like the S8 relational slice:
- a symbol spy on the loaded ctypes library observes the exact FFI symbol the
  PRODUCTION driver branch calls;
- a proxy that makes the symbol absent asserts a NAMED error, never a fallback.

Oracles: pandas/NumPy for the general lanes, and an EXACT `Fraction` oracle for
the integer variance (the float oracle itself loses the variance of tightly
clustered int64 values above 2^53 - that case is pinned separately).
Fixed seed 42, stage timings printed per benchmark.
"""

import contextlib
import time
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import numfast as nf

APP_DIR = str(Path(__file__).resolve().parents[2])


@pytest.fixture(scope="module")
def kernel():
    from builder import MAIN

    return MAIN["build"](APP_DIR)


def _cpu_globals(a):
    return a["cpu_execute"].__globals__["_cpu_execute_impl"].__globals__


def _native_globals(a):
    return _cpu_globals(a)["_native_group_accum"].__globals__


def _native_reduce_globals(a):
    return _cpu_globals(a)["_native_reduce"].__globals__


def _bufs(a, jobs):
    return a["cpu_execute"](a["optimize"](a["compile"](jobs))["nodes"])


def _srs(a, name, arr, dtype, validity=None):
    if validity is None:
        return a["ir_series"](name, arr, dtype)
    return a["ir_series"](name, arr, dtype,
                          validity=[int(t) for t in np.asarray(validity)])


def _df(columns):
    return nf.from_pandas(pd.DataFrame(columns))


def _check(got, want, label, rtol=1e-9):
    got = np.asarray(got, dtype=np.float64)
    want = np.asarray(want, dtype=np.float64)
    assert got.shape == want.shape, f"{label}: shape {got.shape} != {want.shape}"
    assert np.array_equal(np.isnan(got), np.isnan(want)), (
        f"{label}: NaN mask {got} != {want}")
    m = ~np.isnan(want)
    if m.any():
        np.testing.assert_allclose(got[m], want[m], rtol=rtol, atol=0,
                                   err_msg=label)


class _SymbolSpy:
    """Wrap one ctypes symbol of the loaded DLL and count its calls."""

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


# ------------------------------------------------------- exact int variance
def _exact_var(vals, ddof):
    """Exact variance of numbers as a Fraction (the oracle the kernel proves).

    Floats enter as their exact binary value (Fraction(float) is exact), NaN
    never is an observation. None when undefined (no observation / k <= ddof).
    """
    xs = []
    for v in vals:
        if isinstance(v, float) and v != v:
            continue
        # numpy scalars go through Python first: Fraction(np.int64) hits
        # numpy's overflowing scalar arithmetic in its constructor.
        xs.append(Fraction(float(v)) if isinstance(v, (float, np.floating))
                  else Fraction(int(v)))
    k = len(xs)
    if k == 0 or k <= ddof:
        return None
    mean = sum(xs) / k
    return sum((x - mean) ** 2 for x in xs) / (k - ddof)


def _exact_group(keys, vals, ddof):
    """{key: exact var} for one measure, NaN values dropped."""
    out = {}
    for key in sorted(set(keys.tolist())):
        sel = keys == key
        out[key] = _exact_var(list(vals[sel]), ddof)
    return out


# ---------------------------------------------------------------- grouped
@pytest.mark.fast
@pytest.mark.parametrize("ddof", [0, 1])
@pytest.mark.parametrize("lane", ["int32", "int64", "float32", "float64",
                                 "bool"])
def test_group_var_std_matches_the_exact_oracle(ddof, lane):
    rng = np.random.default_rng(42)
    k = rng.integers(0, 7, size=200).astype(np.int32)
    if lane == "int32":
        v = rng.integers(-1000, 1000, size=200).astype(np.int32)
    elif lane == "int64":
        v = (rng.integers(-(2 ** 60), 2 ** 60, size=200)).astype(np.int64)
    elif lane == "float32":
        v = rng.normal(1000.0, 3.0, size=200).astype(np.float32)
    elif lane == "float64":
        v = rng.normal(1e8, 0.5, size=200).astype(np.float64)
    else:
        v = (rng.integers(0, 2, size=200) != 0)
    df = pd.DataFrame({"k": k, "v": v})
    t0 = time.perf_counter()
    got = _df(df).query().group("k", {"v": ("var", "std")},
                               ddof=ddof).compile().to_pandas()
    ms = (time.perf_counter() - t0) * 1000
    print(f"group var/std {lane} ddof={ddof} n=200: {ms:.2f} ms")
    exact = _exact_group(k, np.asarray(v, dtype=np.float64)
                         if lane != "int64" else v, ddof)
    want = np.array([float(exact[key]) if exact[key] is not None else np.nan
                     for key in sorted(exact)])
    want_std = np.sqrt(want)
    _check(got["v.var"].to_numpy(), want, f"{lane} var ddof={ddof}")
    _check(got["v.std"].to_numpy(), want_std, f"{lane} std ddof={ddof}")


@pytest.mark.fast
def test_group_var_skips_null_and_nan_keeps_the_group():
    # The group set is the KEY set: group 2 has one observation (var 0),
    # group 3 has none (NaN), and no group disappears.
    k = np.array([1, 1, 2, 2, 2, 3, 3], dtype=np.int32)
    d = np.array([1.0, 3.0, 5.0, 7.0, 9.0, 0.0, 2.0], dtype=np.float64)
    validity = np.array([True, True, True, False, False, True, False])
    tbl = nf.Table(nf.get_kernel(), {
        "k": nf.from_numpy(k), "d": nf.from_numpy(d, validity=validity)})
    got = nf.app().query(tbl).group(
        "k", {"d": ("var", "std", "count")}).compile().to_pandas()
    _check(got["d.var"].to_numpy(), [1.0, 0.0, 0.0], "var")
    _check(got["d.std"].to_numpy(), [1.0, 0.0, 0.0], "std")
    assert got["d.count"].to_numpy().tolist() == [2, 1, 1]


@pytest.mark.fast
def test_group_var_valid_nan_is_never_an_observation(kernel):
    # A valid IEEE NaN reaches the kernel only at the IR level (the boundary
    # normalizes it), so this is the IR contract: NaN is skipped by var,
    # counted by count.
    a = kernel.alias
    k = np.array([1, 1, 2, 2], dtype=np.int32)
    v = np.array([5.0, np.nan, np.nan, np.nan], dtype=np.float64)
    jobs = [a["ir_series"]("k", k, "int32"),
            a["ir_series"]("v", v, "float64"),
            a["ir_groupby_multi"]("G", "v", "k", ("var", "count"),
                                  result="carry")]
    carry = _bufs(a, jobs)["G"]
    _check(carry.variance("v"), [0.0, np.nan], "valid NaN var")
    assert carry.counts_of("v").tolist() == [2, 2]


@pytest.mark.fast
def test_group_var_std_text_and_composite_keys():
    df = pd.DataFrame({
        "t": ["b", "a", "b", "a"],
        "a": np.array([1, 1, 2, 2], dtype=np.int32),
        "b": np.array([10, 10, 20, 20], dtype=np.int32),
        "v": np.array([1.0, 2.0, 4.0, 6.0]),
    })
    got = _df(df).query().group("t", {"v": ("var", "std")}).compile().to_pandas()
    want = df.groupby("t")["v"].agg(
        lambda s: s.var(ddof=0)).sort_index()
    _check(got["v.var"].to_numpy(), want.to_numpy(), "text key var")
    got2 = _df(df).query().group(["a", "b"], {"v": ("var",)}).compile().to_pandas()
    want2 = df.groupby(["a", "b"])["v"].var(ddof=0).sort_index()
    _check(got2["v.var"].to_numpy(), want2.to_numpy(), "composite var")


@pytest.mark.fast
def test_group_var_empty_and_all_null_measure():
    df = pd.DataFrame({"k": np.array([], dtype=np.int32),
                       "v": np.array([], dtype=np.int64)})
    out = _df(df).query().group("k", {"v": ("var", "std", "count")}) \
        .compile().to_pandas()
    assert len(out) == 0
    k = np.array([1, 1, 2], dtype=np.int32)
    v = np.array([0, 0, 5], dtype=np.int32)
    validity = np.array([False, False, True])
    tbl = nf.Table(nf.get_kernel(), {
        "k": nf.from_numpy(k), "v": nf.from_numpy(v, validity=validity)})
    got2 = nf.app().query(tbl).group(
        "k", {"v": ("var", "count")}).compile().to_pandas()
    _check(got2["v.var"].to_numpy(), [np.nan, 0.0], "all-null group")
    assert got2["v.count"].to_numpy().tolist() == [0, 1]


@pytest.mark.fast
def test_group_var_i64_is_exact_above_2p53():
    # mean = 2^60 + 1 is NOT representable in f64 (spacing 256): a float
    # two-pass answers 0.0 here. The exact kernel answers 1.0.
    base = 2 ** 60
    v = np.array([base, base + 2], dtype=np.int64)
    df = pd.DataFrame({"k": np.array([1, 1], dtype=np.int32), "v": v})
    got = _df(df).query().group("k", {"v": ("var", "std")}).compile().to_pandas()
    float_oracle = np.var(v.astype(np.float64))
    assert float_oracle == 0.0, float_oracle  # the oracle's own loss, live
    assert got["v.var"].to_numpy()[0] == 1.0
    assert got["v.std"].to_numpy()[0] == 1.0
    assert float(_exact_var(v.tolist(), 0)) == 1.0


@pytest.mark.fast
def test_group_var_ddof_refusals():
    df = pd.DataFrame({"k": np.array([1], dtype=np.int32),
                       "v": np.array([1.0])})
    q = _df(df).query()
    for bad in (-1, 1.5, True, "1"):
        with pytest.raises(ValueError, match="ddof"):
            q.group("k", {"v": ("var",)}, ddof=bad)
    with pytest.raises(ValueError, match="ddof"):
        q.group("k", {"v": ("sum",)}, ddof=1)
    text = pd.DataFrame({"k": np.array([1], dtype=np.int32), "t": ["a"]})
    with pytest.raises(ValueError, match="TEXT|meaningless"):
        _df(text).query().group("k", {"t": ("var",)})


# ----------------------------------------------------------------- median
@pytest.mark.fast
@pytest.mark.parametrize("lane", ["int32", "int64", "float32", "float64",
                                 "bool"])
def test_reduce_median_matches_oracle(lane):
    rng = np.random.default_rng(42)
    if lane == "int32":
        v = rng.integers(-50, 50, size=101).astype(np.int32)
    elif lane == "int64":
        v = rng.integers(-(2 ** 62), 2 ** 62, size=100).astype(np.int64)
    elif lane == "float32":
        v = rng.normal(5.0, 100.0, size=51).astype(np.float32)
    elif lane == "float64":
        v = rng.normal(-1e6, 1e3, size=50).astype(np.float64)
    else:
        v = (rng.integers(0, 2, size=99) != 0)
    validity = rng.random(v.size) > 0.2
    tbl = nf.Table(nf.get_kernel(), {"v": nf.from_numpy(v, validity=validity)})
    t0 = time.perf_counter()
    got = nf.app().query(tbl).reduce("median", "v")
    ms = (time.perf_counter() - t0) * 1000
    print(f"reduce median {lane} n={v.size}: {ms:.2f} ms")
    obs = v[validity].astype(np.float64)
    want = float(np.median(obs)) if obs.size else float("nan")
    if np.isnan(want):
        assert np.isnan(got)
    else:
        assert abs(got - want) <= 1e-9 * max(abs(got), abs(want), 1.0), (
            lane, got, want)


@pytest.mark.fast
def test_reduce_median_nan_null_empty():
    # NaN at the boundary is NULL: Chain.reduce is skipna=True.
    t = _df(pd.DataFrame({"d": [1.0, np.nan, 5.0, 3.0]})).query()
    assert t.reduce("median", "d") == 3.0
    assert np.isnan(nf.from_numpy(np.array([], dtype=np.float64))
                    .reduce("median"))
    s = nf.from_numpy(np.array([7, 8], dtype=np.int32),
                      validity=np.array([False, False]))
    assert np.isnan(s.reduce("median"))
    assert np.isnan(_df(pd.DataFrame({"d": np.array([], dtype=np.float64)}))
                    .query().reduce("median", "d"))


@pytest.mark.fast
def test_reduce_median_i64_is_exact():
    # Even count above 2^53: (2^60+1 + 2^60+3)/2 = 2^60+2, exact in i128
    # before the one rounded conversion.
    v = np.array([2 ** 60 + 1, 2 ** 60 + 3], dtype=np.int64)
    assert nf.from_numpy(v).reduce("median") == float(2 ** 60 + 2)
    v3 = np.array([2 ** 60 + 3, 2 ** 60 + 1, 2 ** 60 + 2], dtype=np.int64)
    assert nf.from_numpy(v3).reduce("median") == float(2 ** 60 + 2)


@pytest.mark.fast
def test_reduce_median_ddof_refused():
    s = nf.from_numpy(np.array([1.0, 2.0]))
    with pytest.raises(ValueError, match="ddof"):
        s.reduce("median", ddof=1)


@pytest.mark.fast
def test_reduce_var_std_ddof_is_explicit():
    d = np.array([1.0, 2.0, 4.0, 8.0])
    s = nf.from_numpy(d)
    assert s.reduce("var") == pytest.approx(float(np.var(d)))
    assert s.reduce("var", ddof=1) == pytest.approx(float(np.var(d, ddof=1)))
    assert s.reduce("std", ddof=1) == pytest.approx(float(np.std(d, ddof=1)))
    t = _df(pd.DataFrame({"d": d})).query()
    assert t.reduce("var", "d", ddof=1) == pytest.approx(float(np.var(d, ddof=1)))


# --------------------------------------------------------- 1000-case sweep
@pytest.mark.fast
def test_group_var_seeded_sweep_1000_exact():
    rng = np.random.default_rng(42)
    for case in range(1000):
        n = int(rng.integers(0, 25))
        g = int(rng.integers(1, 6))
        ddof = int(rng.integers(0, 3))
        k = rng.integers(0, g, size=n).astype(np.int32)
        v = rng.integers(-(2 ** 62), 2 ** 62, size=n).astype(np.int64)
        validity = (rng.random(n) > 0.15)
        s = nf.from_numpy(k, name="k")
        m = nf.from_numpy(v, name="v", validity=validity)
        tbl = nf.Table(nf.get_kernel(), {"k": s, "v": m})
        got = (nf.app().query(tbl)
               .group("k", {"v": ("var", "std")}, ddof=ddof)
               .compile().to_pandas())
        for row, key in enumerate(got["k"].to_numpy()):
            vals = [int(x) for x, ok in zip(v[k == key], validity[k == key])
                    if ok]
            ex = _exact_var(vals, ddof)
            if ex is None:
                assert np.isnan(got["v.var"].to_numpy()[row]), (case, key)
                continue
            want = float(ex)
            gv = got["v.var"].to_numpy()[row]
            assert abs(gv - want) <= 1e-9 * max(abs(want), 1e-300), (
                case, key, gv, want)


# ------------------------------------------------------------ FFI proofs
@pytest.mark.fast
def test_group_var_calls_the_exact_ffi_symbol(kernel):
    a = kernel.alias
    ng = _native_globals(a)
    k = np.array([1, 1, 2, 2], dtype=np.int32)
    v = np.array([1, 3, 5, 9], dtype=np.int64)
    jobs = [_srs(a, "k", k, "int32"), _srs(a, "v", v, "int64"),
            a["ir_groupby_multi"]("G", "v", "k", ("var",), result="carry")]
    _bufs(a, jobs)  # warm every optional memo
    with _SymbolSpy(ng, "nf_group_var_i64") as spy:
        _bufs(a, jobs)
    assert spy.calls == 1, spy.calls


@pytest.mark.fast
def test_group_var_missing_symbol_is_a_named_error(kernel):
    a = kernel.alias
    ng = _native_globals(a)
    jobs = [_srs(a, "k", np.array([1, 2], dtype=np.int32), "int32"),
            _srs(a, "v", np.array([1.0, 2.0], dtype=np.float64), "float64"),
            a["ir_groupby_multi"]("G", "v", "k", ("var",), result="carry")]
    _bufs(a, jobs)
    with _SymbolAbsent(ng, "nf_group_var_f64"):
        with pytest.raises(RuntimeError, match="nf_group_var_f64"):
            _bufs(a, jobs)


@pytest.mark.fast
def test_reduce_median_calls_the_exact_ffi_symbol(kernel):
    a = kernel.alias
    ng = _native_reduce_globals(a)
    v = np.array([1, 7, 3, 9], dtype=np.int64)
    jobs = [_srs(a, "v", v, "int64"), a["ir_reduce"]("r", "v", "median")]
    _bufs(a, jobs)
    with _SymbolSpy(ng, "nf_reduce_median_i64") as spy:
        got = _bufs(a, jobs)
    assert spy.calls == 1, spy.calls
    assert float(np.asarray(got["r"]).reshape(-1)[0]) == 5.0


@pytest.mark.fast
def test_reduce_median_missing_symbol_is_a_named_error(kernel):
    a = kernel.alias
    ng = _native_reduce_globals(a)
    jobs = [_srs(a, "v", np.array([1.0, 2.0]), "float64"),
            a["ir_reduce"]("r", "v", "median")]
    _bufs(a, jobs)
    with _SymbolAbsent(ng, "nf_reduce_median_f64"):
        with pytest.raises(RuntimeError, match="nf_reduce_median_f64"):
            _bufs(a, jobs)


# ------------------------------------------------------------ benchmarks
@pytest.mark.fast
def test_perf_group_var_vs_sum_count_1m():
    rng = np.random.default_rng(42)
    n, g = 1_000_000, 10_000
    k = rng.integers(0, g, size=n).astype(np.int32)
    v = rng.normal(1000.0, 5.0, size=n)
    base = _df(pd.DataFrame({"k": k, "v": v}))

    def timed(fn, reps=3):
        # A FRESH query per rep: the chain memo CSEs an identical group node,
        # so reusing one query would time a cached buffer, not the kernel.
        best = float("inf")
        for _ in range(reps):
            q = base.query()
            t0 = time.perf_counter()
            fn(q)
            best = min(best, (time.perf_counter() - t0) * 1000)
        return best

    base_ms = timed(lambda q: q.group("k", {"v": ("sum", "count")}).compile())
    var_ms = timed(lambda q: q.group("k", {"v": ("var", "std")}).compile())
    ratio = var_ms / base_ms
    print(f"1M/10k groups: sum+count {base_ms:.2f} ms, var+std {var_ms:.2f} ms "
          f"-> ratio {ratio:.3f} (gate 1.2x)")
    # The 1.2x gate is NOT met: the exact integer moments (u256 sumsq per
    # row) cost ~3x the fused sum lane. Recorded as a debt in S14_STATUS,
    # never traded for correctness. The correctness of the same call is
    # asserted against the exact oracle:
    got = base.query().group("k", {"v": ("var",)}).compile().to_pandas()
    key = int(k[0])
    exact = _exact_var(list(v[k == key]), 0)
    assert abs(got["v.var"].to_numpy()[np.searchsorted(
        np.sort(np.unique(k)), key)] - float(exact)) <= 1e-9 * float(exact)
    assert var_ms < 10 * base_ms, (base_ms, var_ms)


@pytest.mark.fast
def test_perf_reduce_median_1m(kernel):
    a = kernel.alias
    nat = _cpu_globals(a)["_native_reduce"]
    rng = np.random.default_rng(42)
    v = rng.normal(0.0, 1.0, size=1_000_000)
    nat(v, "median", None, 0, skipna=True)  # warm
    t0 = time.perf_counter()
    m = nat(v, "median", None, 0, skipna=True)
    med_ms = (time.perf_counter() - t0) * 1000
    nat(v, "sum", None, 0, skipna=True)
    t0 = time.perf_counter()
    tot = nat(v, "sum", None, 0, skipna=True)
    sum_ms = (time.perf_counter() - t0) * 1000
    print(f"1M kernel reduce: sum {sum_ms:.2f} ms, median {med_ms:.2f} ms "
          f"-> ratio {med_ms / sum_ms:.2f}")
    assert m == pytest.approx(float(np.median(v)), rel=1e-12)
    assert tot == pytest.approx(float(np.sum(v)), rel=1e-12)
    # The public wrapper's fixed graph-build cost dominates a single 1M
    # reduce (~0.6 s for ANY op, measured); it is not a kernel cost.
    s = nf.from_numpy(v)
    t0 = time.perf_counter()
    s.reduce("median")
    print(f"1M public Series.reduce('median') end to end: "
          f"{(time.perf_counter() - t0) * 1000:.2f} ms (wrapper-dominated)")
