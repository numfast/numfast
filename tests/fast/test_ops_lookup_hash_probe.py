# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""S9: the hash probe lane of `lookup` (additive beside the serial bsearch).

The S8 contract fixes the RESULT, not the algorithm. Two proofs per
direction, same discipline as the S8 proof file:
- a symbol spy on the loaded ctypes library object observes the exact FFI
  symbols (`nf_hash_build_i32` / `nf_hash_probe_i32`) called by the
  production driver for a large lookup, and that the serial `nf_bsearch_i32`
  is NOT called there;
- a proxy that makes a required symbol absent asserts a NAMED error.

Plus parity against the serial `nf_bsearch` lane and an independent NumPy
oracle over int32/int64, NULL validity, empty inputs, int extremes,
duplicate build keys (lower-bound rank), repeated calls, input/table
immutability and the reusable `HashIndex` object.
"""
import contextlib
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


def _srs(a, name, arr, dtype):
    return a["ir_series"](name, arr, dtype)


def _plain(v):
    return np.asarray(v.to_array() if hasattr(v, "to_array") else v)


def _assert_same(got, want, label):
    got, want = _plain(got), _plain(want)
    assert got.dtype == want.dtype, (
        f"{label}: dtype {got.dtype} != {want.dtype}")
    assert got.shape == want.shape, (
        f"{label}: shape {got.shape} != {want.shape}")
    assert np.array_equal(got, want), f"{label}: values differ"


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


def rng_keys(n, seed=42):
    return np.random.default_rng(seed).permutation(n).astype(np.int32)


def _oracle(keys, probes, valid=None):
    """Independent lower-bound oracle over ascending `keys` (-1 on miss)."""
    if keys.size == 0:
        out = np.full(probes.size, -1, dtype=np.int32)
    else:
        pos = np.searchsorted(keys, probes)
        in_range = pos < keys.size
        hit = in_range & (keys[np.where(in_range, pos, 0)] == probes)
        out = np.where(hit, pos, -1).astype(np.int32)
    if valid is not None:
        out = np.where(np.asarray(valid, dtype=bool), out, -1)
    return out.astype(np.int32)


# ------------------------------------------------------- production lookup
def _lookup_jobs(a, build, probe):
    return [_srs(a, "b", build, "int32"), _srs(a, "p", probe, "int32"),
            a["ir_lookup"]("L", "b", "p")]


@pytest.mark.fast
def test_large_lookup_calls_hash_symbols_not_bsearch(kernel):
    a = kernel.alias
    ng = _native_globals(a)
    build = rng_keys(100_000)
    probe = rng_keys(200_000)
    jobs = _lookup_jobs(a, build, probe)
    want = _bufs(a, jobs)  # warm every optional-ABI memo
    with _SymbolSpy(ng, "nf_hash_build_i32") as hb:
        with _SymbolSpy(ng, "nf_hash_probe_i32") as hp:
            with _SymbolSpy(ng, "nf_bsearch_i32") as bs:
                got = _bufs(a, jobs)
    assert hb.calls == 1, hb.calls
    assert hp.calls == 1, hp.calls
    assert bs.calls == 0, bs.calls
    _assert_same(got["L"], want["L"], "hash lookup positions")
    _assert_same(got["L#hit"], want["L#hit"], "hash lookup hit")
    assert got["L#k"] == want["L#k"] == 100_000


@pytest.mark.fast
def test_small_lookup_keeps_the_serial_bsearch_lane(kernel):
    a = kernel.alias
    ng = _native_globals(a)
    jobs = _lookup_jobs(a, np.array([30, 10, 20], np.int32),
                       np.array([20, 99, 10, 20], np.int32))
    _bufs(a, jobs)  # warm
    with _SymbolSpy(ng, "nf_hash_build_i32") as hb:
        with _SymbolSpy(ng, "nf_bsearch_i32") as bs:
            _bufs(a, jobs)
    assert hb.calls == 0, hb.calls
    assert bs.calls == 1, bs.calls


@pytest.mark.fast
def test_hash_symbols_absent_are_named_errors(kernel):
    a = kernel.alias
    ng = _native_globals(a)
    jobs = _lookup_jobs(a, rng_keys(100_000), rng_keys(200_000))
    _bufs(a, jobs)  # warm: the DLL object exists and the memos are filled
    for sym in ("nf_hash_build_i32", "nf_hash_probe_i32"):
        with _SymbolAbsent(ng, sym):
            with pytest.raises(RuntimeError, match=sym):
                _bufs(a, jobs)


# ----------------------------------------------------------- kernel parity
@pytest.mark.fast
@pytest.mark.parametrize("dtype", [np.int32, np.int64])
def test_hash_matches_bsearch_and_oracle(kernel, dtype):
    a = kernel.alias
    ng = _native_globals(a)
    hash_fn = ng["hash_positions"]
    bsearch_fn = ng["bsearch_positions"]
    rng = np.random.default_rng(42)
    lo, hi = (np.iinfo(dtype).min, np.iinfo(dtype).max)
    for m, n in ((0, 64), (1, 64), (7, 7), (1_000, 5_000), (50_000, 100_000)):
        keys = np.sort(rng.integers(lo, hi, m, dtype=np.int64).astype(dtype))
        probes = rng.integers(lo, hi, n, dtype=np.int64).astype(dtype)
        if m:
            probes[: n // 2] = keys[rng.integers(0, m, n // 2)]
        valid = rng.integers(0, 2, n).astype(bool)
        want = _oracle(keys, probes, valid)
        with _serial_lane(ng):
            want_b = bsearch_fn(keys, probes, valid)
        got = hash_fn(keys, probes, valid)
        assert np.array_equal(want_b, want), (dtype, m, n, "bsearch")
        assert np.array_equal(got, want), (dtype, m, n, "hash")


@pytest.mark.fast
@pytest.mark.parametrize("dtype", [np.int32, np.int64])
def test_hash_extremes_and_empty_inputs(kernel, dtype):
    a = kernel.alias
    ng = _native_globals(a)
    hash_fn = ng["hash_positions"]
    info = np.iinfo(dtype)
    keys = np.array([info.max, info.min, 0], dtype=dtype)
    keys.sort()
    probes = np.array([info.min, info.max, 0, 1], dtype=dtype)
    assert hash_fn(keys, probes).tolist() == _oracle(keys, probes).tolist()
    e = np.zeros(0, dtype=dtype)
    assert hash_fn(e, probes).tolist() == [-1, -1, -1, -1]
    assert hash_fn(keys, e).size == 0
    # duplicate build keys keep the first (lower-bound) rank, like bsearch
    dup = np.array([1, 1, 2, 2, 2, 5], dtype=dtype)
    q = np.array([1, 2, 5, 3], dtype=dtype)
    with _serial_lane(ng):
        want = ng["bsearch_positions"](dup, q)
    assert np.array_equal(hash_fn(dup, q), want)
    # an all-invalid probe batch is all misses
    v = np.zeros(q.size, dtype=bool)
    assert hash_fn(dup, q, v).tolist() == [-1, -1, -1, -1]


# ------------------------------------------------------- dispatch boundary
# The shipped rule is probe_len >= 2048 and 2 * probe_len >= build_len
# (owner decision 2026-12-14). Cases sit on both sides of each clause.
_BOUNDARY_CASES = (
    (256, 1024),     # probe below the floor
    (2048, 1024),    # probe below the floor although 2*probe >= build
    (4096, 2047),    # one probe below the floor
    (4095, 2048),    # floor reached, ratio satisfied
    (4096, 2048),    # 2*probe == build exactly
    (4097, 2048),    # one key over 2*probe
    (1024, 4096),    # small build, large probe
    (8192, 4096),    # 2*probe == build exactly
    (8193, 4096),    # one key over
    (16384, 8192),   # 2*probe == build exactly
    (16385, 8192),   # one key over
)
_BOUNDARY_REGIMES = ("mixed", "repeat", "miss")


def _boundary_data(dtype, build_len, probe_len, regime, rng):
    """Ascending unique build keys and one probe batch per regime."""
    keys = np.sort(rng.choice(1 << 20, build_len, replace=False)).astype(dtype)
    if regime == "mixed":
        probes = rng.integers(0, 1 << 20, probe_len, dtype=np.int64).astype(dtype)
        hits = probe_len // 2
        probes[:hits] = keys[rng.integers(0, build_len, hits)]
    elif regime == "repeat":
        pool = keys[rng.integers(0, build_len, min(100, build_len))]
        probes = pool[rng.integers(0, pool.size, probe_len)]
    else:  # miss: values disjoint from the build range -> guaranteed absent
        probes = np.arange(1 << 21, (1 << 21) + probe_len,
                           dtype=np.int64).astype(dtype)
    return keys, probes


@pytest.mark.fast
@pytest.mark.parametrize("dtype", [np.int32, np.int64])
@pytest.mark.parametrize("regime", _BOUNDARY_REGIMES)
@pytest.mark.parametrize("build_len, probe_len", _BOUNDARY_CASES)
def test_dispatch_boundary_matches_rule(kernel, dtype, regime,
                                        build_len, probe_len):
    a = kernel.alias
    ng = _native_globals(a)
    lane = "i32" if dtype == np.dtype(np.int32) else "i64"
    keys, probes = _boundary_data(
        dtype, build_len, probe_len, regime, np.random.default_rng(42))
    want_hash = probe_len >= 2048 and 2 * probe_len >= build_len
    assert ng["_hash_preferred"](build_len, probe_len) is want_hash
    ng["hash_positions"](keys, probes)  # warm the optional-ABI memos
    with _serial_lane(ng):
        want = ng["bsearch_positions"](keys, probes)
    with _SymbolSpy(ng, "nf_hash_build_" + lane) as hb:
        with _SymbolSpy(ng, "nf_bsearch_" + lane) as bs:
            got = ng["bsearch_positions"](keys, probes)
    assert hb.calls == (1 if want_hash else 0), (hb.calls, want_hash)
    assert bs.calls == (0 if want_hash else 1), (bs.calls, want_hash)
    assert np.array_equal(got, want), (dtype, regime, build_len, probe_len)
    assert np.array_equal(got, _oracle(keys, probes)), (
        dtype, regime, build_len, probe_len)


# --------------------------------------------------- reusable index object
@pytest.mark.fast
def test_hash_index_reuse_is_stable_and_immutable(kernel):
    a = kernel.alias
    ng = _native_globals(a)
    keys = np.sort(rng_keys(10_000))
    probes = rng_keys(20_000, seed=7)
    idx = ng["HashIndex"](keys)
    cap, power = idx.cap, 1 << (idx.cap.bit_length() - 1)
    assert cap == power, "cap must be a power of two"
    assert keys.size < cap, "at least one empty bucket must remain"
    table0 = [x.copy() for x in idx._table]
    keys0, probes0 = keys.copy(), probes.copy()
    first = idx.probe(probes)
    assert np.array_equal(first, _oracle(keys, probes))
    for _ in range(5):
        again = idx.probe(probes)
        assert np.array_equal(again, first), "repeated probes drifted"
    assert np.array_equal(keys, keys0), "build keys were mutated"
    assert np.array_equal(probes, probes0), "probe keys were mutated"
    for before, after in zip(table0, idx._table):
        assert np.array_equal(before, after), "the build object was mutated"
    # probe output owns its memory: never an alias of an input
    out = idx.probe(probes)
    assert not np.shares_memory(out, keys)
    assert not np.shares_memory(out, probes)
    assert out.dtype == np.int32


@pytest.mark.fast
def test_hash_loader_is_adaptation_only_no_numpy_search():
    """The wrapper contains no NumPy search/substitution for the probe."""
    path = (_FORK / "src" / "Drivers" / "CPU" / "_lib" / "native_cpu.py")
    text = path.read_text(encoding="utf-8")
    body = text[text.index("def _hash_run("):text.index("def _hash_preferred(")]
    for banned in ("searchsorted", "np.unique", "partition_point", "argsort"):
        assert banned not in body, banned
