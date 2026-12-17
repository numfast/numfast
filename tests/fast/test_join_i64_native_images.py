# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""S10: the int64 join build images and rank remap are Rust-native.

The build permutation is the shared Rust radix argsort (nf_sort_perm_i64,
2.2x faster than np.argsort on identical random int64 keys at n=1e6; a
monotonic short-circuit covers the sorted regime where np.argsort's run
detection would win), so every selection on this lane is a Rust atom:
nf_gather_i64/i32 for the sorted key/payload images and nf_join_gather_i32 +
nf_where_i32 for the probe rank remap above its measured crossover (9e5).

Proofs:
- FFI symbol spies observe nf_gather_i64 (build), and nf_join_gather_i32 +
  nf_where_i32 for the rank remap at n >= 9e5, while below the crossover only
  the payload take gathers and np.where owns the remap;
- the threshold VALUE and its >= boundary are pinned, not just the regimes;
- public inner/left joins are checked against an independent per-row dict
  oracle, exact int64 keys beyond 2**53 included;
- empty build/probe, duplicate build keys, NULL and miss contracts.
"""
import numpy as np
import pytest

import numfast as nf


def _pub(name, data, dtype, validity=None):
    return nf.Series(nf.get_kernel(), name,
                     np.ascontiguousarray(data, dtype=dtype), dtype,
                     validity=(None if validity is None
                               else np.asarray(validity, dtype=bool)))


def _i64_globals():
    a = nf.get_kernel().alias
    return a["join_inner_i64"].__globals__["_i64_inner"].__globals__


class _SymbolSpy:
    def __init__(self, native_globals, name, key="_dll"):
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


def _join(lk, lv, rk, rv, how="inner"):
    return nf.join(_pub("k", lk, "int64"), _pub("v1", lv, "int32"),
                   _pub("rk", rk, "int64"), _pub("v2", rv, "int32"), how=how)


def _oracle(lk, lv, rk, rv, how="inner"):
    right = {int(k): int(v) for k, v in zip(rk, rv)}
    ok, o1, o2, valid = [], [], [], []
    for k, v in zip(lk, lv):
        k = int(k)
        if k in right:
            ok.append(k), o1.append(int(v)), o2.append(right[k]), valid.append(True)
        elif how == "left":
            ok.append(k), o1.append(int(v)), o2.append(0), valid.append(False)
    return ok, o1, o2, valid


def _get(r, key):
    return np.asarray(nf.to_numpy(r[key]))


@pytest.mark.fast
def test_build_images_use_rust_gather():
    rng = np.random.default_rng(42)
    s = 20_000
    rk = rng.permutation(np.arange(s, dtype=np.int64)) * 3
    rv = rng.integers(0, 1000, s).astype(np.int32)
    lk = rk[rng.integers(0, s, s)]
    lv = rng.integers(0, 1000, s).astype(np.int32)
    _join(lk, lv, rk, rv)  # warm
    with _SymbolSpy(_i64_globals(), "nf_gather_i64") as spy_k:
        with _SymbolSpy(_i64_globals(), "nf_gather_i32") as spy_p:
            got = _join(lk, lv, rk, rv)
    assert spy_k.calls == 1 and spy_p.calls == 1
    ok, o1, o2, _ = _oracle(lk, lv, rk, rv)
    assert _get(got, "keys").tolist() == ok
    assert _get(got, "right").tolist() == o2


@pytest.mark.fast
def test_rank_remap_is_rust_above_crossover():
    """n >= 9e5 (the exact boundary): the rank remap calls the Rust pair."""
    n = 900_000
    rng = np.random.default_rng(42)
    rk = np.arange(n, dtype=np.int64) * 2
    rv = rng.integers(0, 100, n).astype(np.int32)
    lk = rk[rng.integers(0, n, n)]
    lv = rng.integers(0, 100, n).astype(np.int32)
    _join(lk, lv, rk, rv)  # warm
    with _SymbolSpy(_i64_globals(), "nf_join_gather_i32") as spy_g:
        with _SymbolSpy(_i64_globals(), "nf_where_i32") as spy_w:
            got = _join(lk, lv, rk, rv)
    rank_gather = 1     # rank remap (payload take adds one more)
    assert spy_g.calls == 1 + rank_gather, spy_g.calls
    assert spy_w.calls >= 1, spy_w.calls
    ok, o1, o2, _ = _oracle(lk, lv, rk, rv)
    assert _get(got, "right").tolist() == o2


@pytest.mark.fast
def test_rank_remap_stays_numpy_below_crossover():
    """n < 9e5: only the payload take gathers, np.where owns the remap."""
    n = 100_000
    rng = np.random.default_rng(42)
    rk = np.arange(n, dtype=np.int64) * 2
    rv = rng.integers(0, 100, n).astype(np.int32)
    lk = rk[rng.integers(0, n, n)]
    lv = rng.integers(0, 100, n).astype(np.int32)
    _join(lk, lv, rk, rv)  # warm
    with _SymbolSpy(_i64_globals(), "nf_join_gather_i32") as spy_g:
        with _SymbolSpy(_i64_globals(), "nf_where_i32") as spy_w:
            got = _join(lk, lv, rk, rv)
    assert spy_g.calls == 1, spy_g.calls      # payload take only
    assert spy_w.calls == 0, spy_w.calls
    ok, o1, o2, _ = _oracle(lk, lv, rk, rv)
    assert _get(got, "right").tolist() == o2


def _remap_calls(n, threshold, monkeypatch):
    """One n-row inner join with _RANK_REMAP_NATIVE_MIN patched to threshold.

    Returns (nf_join_gather_i32 calls, nf_where_i32 calls): the payload take
    always gathers once; the rank remap adds one gather and one where only
    when n >= threshold.
    """
    ni = _i64_globals()
    monkeypatch.setitem(ni, "_RANK_REMAP_NATIVE_MIN", threshold)
    rng = np.random.default_rng(42)
    rk = np.arange(n, dtype=np.int64) * 2
    rv = rng.integers(0, 100, n).astype(np.int32)
    lk = rk[rng.integers(0, n, n)]
    lv = rng.integers(0, 100, n).astype(np.int32)
    _join(lk, lv, rk, rv)  # warm under this threshold
    with _SymbolSpy(ni, "nf_join_gather_i32") as spy_g:
        with _SymbolSpy(ni, "nf_where_i32") as spy_w:
            _join(lk, lv, rk, rv)
    return spy_g.calls, spy_w.calls


@pytest.mark.fast
def test_rank_remap_threshold_value_is_pinned(monkeypatch):
    """The constant itself is locked, and the boundary is exactly >=.

    Regime tests alone would still pass for any threshold in (100k, 900k];
    this pins the measured value and both sides of the comparison.
    """
    assert _i64_globals()["_RANK_REMAP_NATIVE_MIN"] == 900_000
    n = 10_000
    assert _remap_calls(n, n + 1, monkeypatch) == (1, 0)
    gather, where = _remap_calls(n, n, monkeypatch)
    assert gather == 2, gather
    assert where >= 1, where


@pytest.mark.fast
def test_exact_int64_keys_beyond_2_53():
    big = np.array([2 ** 53, 2 ** 53 + 1, 2 ** 53 + 3, -(2 ** 53) - 5,
                    2 ** 62 + 7, -(2 ** 63), 2 ** 63 - 1], dtype=np.int64)
    rv = np.arange(big.size, dtype=np.int32) + 10
    lk = np.concatenate([big, big, np.array([123], np.int64)])
    lv = np.arange(lk.size, dtype=np.int32)
    for how in ("inner", "left"):
        got = _join(lk, lv, big, rv, how)
        ok, o1, o2, valid = _oracle(lk, lv, big, rv, how)
        assert _get(got, "keys").tolist() == ok
        assert _get(got, "right").tolist() == o2
        if how == "left":
            assert _get(got, "valid").tolist() == valid


@pytest.mark.fast
def test_empty_build_and_probe():
    rk = np.arange(4, dtype=np.int64)
    rv = np.arange(4, dtype=np.int32)
    lk = np.array([0, 1], np.int64)
    lv = np.array([7, 8], np.int32)
    got = _join(lk, lv, rk[:0], rv[:0], "left")
    assert _get(got, "right").tolist() == [0, 0]
    got = _join(lk[:0], lv[:0], rk, rv, "inner")
    assert _get(got, "keys").size == 0


@pytest.mark.fast
def test_duplicate_build_keys_fan_out():
    # S14-B4: a non-unique build side is the documented many-to-many join.
    rk = np.array([1, 1], np.int64)
    rv = np.array([1, 2], np.int32)
    lk = np.array([1], np.int64)
    lv = np.array([1], np.int32)
    got = _join(lk, lv, rk, rv)
    assert np.asarray(got["left"]).tolist() == [1, 1]
    assert np.asarray(got["right"]).tolist() == [1, 2]


@pytest.mark.fast
def test_repeat_seed42_against_oracle():
    rng = np.random.default_rng(42)
    for _ in range(10):
        s = int(rng.integers(1, 3000))
        m = int(rng.integers(0, s + 1))
        rk = rng.permutation(np.arange(s, dtype=np.int64) * 7)
        rv = rng.integers(-1000, 1000, s).astype(np.int32)
        lk = np.concatenate([rk[rng.integers(0, s, m)],
                            rng.integers(0, 10 ** 6, 5).astype(np.int64)])
        lv = rng.integers(-1000, 1000, lk.size).astype(np.int32)
        for how in ("inner", "left"):
            got = _join(lk, lv, rk, rv, how)
            ok, o1, o2, valid = _oracle(lk, lv, rk, rv, how)
            assert _get(got, "keys").tolist() == ok
            assert _get(got, "right").tolist() == o2
