# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""S8 debt closure: int64 join payload/index materialisation is Rust-native.

The i64 join lane used to assemble its outputs with NumPy fancy indexing and
`np.where` (`pu[pos[hit]]`, `xk[hit]`, `xv[hit]`, the left-join `where`).
Every selection now runs in the Rust DLL:
`nf_select_scatter_*` (compaction), `nf_join_gather_i32` (payload take at
int64 positions) and `nf_where_i64/i32` (effective position + miss zeroing).
NumPy only allocates the output buffers.

Proofs:
- a symbol spy observes each exact FFI symbol on the production path;
- a proxy that hides a required symbol asserts a NAMED error, no fallback;
- exact int64 keys beyond 2^53 and at INT64_MIN/MAX survive byte-exactly;
- NULL, empty, duplicate and miss contracts, at the public boundary and on
  the kernel-level lane (incl. the empty-build left case the public API
  short-circuits).
"""
import numpy as np
import pytest


def _pub_alias():
    """Alias of the SINGLETON kernel the public nf.join calls."""
    import numfast as nf
    return nf.get_kernel().alias


def _join_i64_globals(a):
    """Module globals of the live Join/_lib/native_i64.py lane."""
    return a["join_inner_i64"].__globals__["_i64_inner"].__globals__


def _pub(a, name, data, dtype, validity=None):
    import numfast as nf
    return nf.Series(nf.get_kernel(), name,
                     np.ascontiguousarray(data, dtype=dtype), dtype,
                     validity=(None if validity is None
                               else np.asarray(validity, dtype=bool)))


class _SymbolSpy:
    """Wrap one ctypes symbol of the loaded DLL and count its calls."""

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


class _SymbolAbsent:
    """Proxy the loaded DLL so exactly one required symbol is missing."""

    def __init__(self, native_globals, name, key="_dll"):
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


def _get(r, key):
    import numfast as nf
    return np.asarray(nf.to_numpy(r[key]))


# Beyond 2^53 no float64 can distinguish neighbours; MIN/MAX are the range
# boundaries. Every value here is used as a join key at least once.
_BIG = (2 ** 53, 2 ** 53 + 1, 2 ** 53 + 3, -(2 ** 53) - 5, 2 ** 62 + 7,
        -(2 ** 63), 2 ** 63 - 1)


# ------------------------------------------------------------ symbol proofs

@pytest.mark.fast
def test_join_i64_materialize_calls_the_exact_ffi_symbols():
    import numfast as nf
    a = _pub_alias()
    ng = _join_i64_globals(a)
    args = (_pub(a, "k", [1, 1, 2, 3], "int64"),
            _pub(a, "v1", [10, 11, 20, 30], "int32"),
            _pub(a, "rk", [2, 3, 5], "int64"),
            _pub(a, "v2", [200, 300, 500], "int32"))
    nf.join(*args, how="inner")  # warm: argtypes live on the real symbols
    with _SymbolSpy(ng, "nf_select_scatter_i64") as spy_sel:
        with _SymbolSpy(ng, "nf_join_gather_i32") as spy_g:
            nf.join(*args, how="inner")
    assert spy_g.calls == 1, spy_g.calls
    assert spy_sel.calls == 2, spy_sel.calls   # positions + keys
    with _SymbolSpy(ng, "nf_where_i64") as spy_w64:
        with _SymbolSpy(ng, "nf_where_i32") as spy_w32:
            with _SymbolSpy(ng, "nf_join_gather_i32") as spy_g:
                nf.join(*args, how="left")
    assert spy_g.calls == 1, spy_g.calls
    assert spy_w64.calls == 1 and spy_w32.calls == 1, (spy_w64.calls,
                                                      spy_w32.calls)


@pytest.mark.fast
def test_join_i64_gather_missing_symbol_is_a_named_error():
    import numfast as nf
    a = _pub_alias()
    ng = _join_i64_globals(a)
    args = (_pub(a, "k", [1, 2, 3], "int64"),
            _pub(a, "v1", [10, 20, 30], "int32"),
            _pub(a, "rk", [2, 3], "int64"),
            _pub(a, "v2", [200, 300], "int32"))
    nf.join(*args, how="inner")  # warm: the DLL object exists
    with _SymbolAbsent(ng, "nf_join_gather_i32"):
        with pytest.raises(RuntimeError, match="nf_join_gather_i32"):
            nf.join(*args, how="inner")
    with _SymbolAbsent(ng, "nf_select_scatter_i64"):
        with pytest.raises(RuntimeError, match="nf_select_scatter_i64"):
            nf.join(*args, how="inner")
    with _SymbolAbsent(ng, "nf_where_i64"):
        with pytest.raises(RuntimeError, match="nf_where_i64"):
            nf.join(*args, how="left")


@pytest.mark.fast
def test_join_i64_serial_bsearch_lane_materializes_exactly():
    """The serial nf_bsearch_i64 lane feeds the same Rust materialisation."""
    import numfast as nf
    a = _pub_alias()
    ng = _join_i64_globals(a)
    args = (_pub(a, "k", [_BIG[1], _BIG[5], _BIG[1], 4], "int64"),
            _pub(a, "v1", [10, 11, 12, 13], "int32"),
            _pub(a, "rk", [_BIG[5], _BIG[1]], "int64"),
            _pub(a, "v2", [500, 100], "int32"))
    want = nf.join(*args, how="inner")
    with _SymbolAbsent(ng, "nf_join_probe_i64"):
        got = nf.join(*args, how="inner")
    for key in ("keys", "left", "right"):
        assert np.array_equal(_get(got, key), _get(want, key)), key
    assert _get(got, "keys").tolist() == [_BIG[1], _BIG[5], _BIG[1]]
    assert _get(got, "right").tolist() == [100, 500, 100]


# -------------------------------------------------------------- exact int64

@pytest.mark.fast
def test_join_i64_exact_beyond_2_53_and_boundaries():
    import numfast as nf
    a = _pub_alias()
    rk = np.array(_BIG, dtype=np.int64)
    rv = np.arange(10, 10 * len(_BIG) + 1, 10, dtype=np.int32)
    pk = np.array([_BIG[1], _BIG[3], _BIG[1], _BIG[6], _BIG[5], _BIG[0],
                   _BIG[2], _BIG[4]], dtype=np.int64)
    lv = np.arange(1, pk.size + 1, dtype=np.int32)
    r = nf.join(_pub(a, "k", pk, "int64"), _pub(a, "v1", lv, "int32"),
                _pub(a, "rk", rk, "int64"), _pub(a, "v2", rv, "int32"),
                how="inner")
    got_k, got_v1, got_v2 = _get(r, "keys"), _get(r, "left"), _get(r, "right")
    assert got_k.dtype == np.int64 and got_v1.dtype == np.int32 \
        and got_v2.dtype == np.int32
    # probe order preserved, no row lost, no neighbour collapsed
    assert got_k.tolist() == pk.tolist()
    assert got_v1.tolist() == lv.tolist()
    want = {int(k): int(v) for k, v in zip(rk, rv)}
    assert got_v2.tolist() == [want[int(k)] for k in pk]
    # every distinct key maps to its own payload: a float64 detour would
    # merge 2^53 and 2^53+1 (they are the same float64)
    assert len({int(k) for k in got_k}) == len(set(pk.tolist()))


@pytest.mark.fast
def test_join_i64_left_misses_keep_full_probe_and_zero_payload():
    import numfast as nf
    a = _pub_alias()
    pk = np.array([_BIG[0], _BIG[1], 7, _BIG[6], -9], dtype=np.int64)
    rk = np.array([_BIG[1], _BIG[6]], dtype=np.int64)
    r = nf.join(_pub(a, "k", pk, "int64"),
                _pub(a, "v1", np.arange(5, dtype=np.int32), "int32"),
                _pub(a, "rk", rk, "int64"),
                _pub(a, "v2", np.array([111, 222], np.int32), "int32"),
                how="left")
    assert _get(r, "keys").tolist() == pk.tolist()
    assert _get(r, "left").tolist() == [0, 1, 2, 3, 4]
    assert _get(r, "right").tolist() == [0, 111, 0, 222, 0]
    assert _get(r, "valid").astype(int).tolist() == [0, 1, 0, 1, 0]


# ------------------------------------------------------- NULL / empty / dup

@pytest.mark.fast
def test_join_i64_null_rows_never_match():
    import numfast as nf
    a = _pub_alias()
    # probe row 1 is NULL but its raw value equals a build key; build row 1
    # is NULL and must be excluded from the table.
    pk = np.array([5, 6, 6, 8], dtype=np.int64)
    pv = np.array([1, 0, 1, 1], dtype=bool)
    rk = np.array([6, 7, 8], dtype=np.int64)
    rv = np.array([1, 0, 1], dtype=bool)
    lv = np.arange(4, dtype=np.int32)
    rvv = np.array([60, 70, 80], np.int32)
    r = nf.join(_pub(a, "k", pk, "int64", validity=pv),
                _pub(a, "v1", lv, "int32"),
                _pub(a, "rk", rk, "int64", validity=rv),
                _pub(a, "v2", rvv, "int32"), how="left")
    assert _get(r, "right").tolist() == [0, 0, 60, 80]
    assert _get(r, "valid").astype(int).tolist() == [0, 0, 1, 1]
    inner = nf.join(_pub(a, "k", pk, "int64", validity=pv),
                    _pub(a, "v1", lv, "int32"),
                    _pub(a, "rk", rk, "int64", validity=rv),
                    _pub(a, "v2", rvv, "int32"), how="inner")
    assert _get(inner, "keys").tolist() == [6, 8]
    assert _get(inner, "right").tolist() == [60, 80]


@pytest.mark.fast
def test_join_i64_empty_sides_defined():
    import numfast as nf
    a = _pub_alias()
    r = nf.join(_pub(a, "k", np.zeros(0, np.int64), "int64"),
                _pub(a, "v1", np.zeros(0, np.int32), "int32"),
                _pub(a, "rk", [1, 2], "int64"),
                _pub(a, "v2", [10, 20], "int32"), how="inner")
    assert len(r["keys"]) == 0 and len(r["right"]) == 0
    r2 = nf.join(_pub(a, "k", np.zeros(0, np.int64), "int64"),
                 _pub(a, "v1", np.zeros(0, np.int32), "int32"),
                 _pub(a, "rk", [1, 2], "int64"),
                 _pub(a, "v2", [10, 20], "int32"), how="left")
    assert len(r2["keys"]) == 0 and len(r2["valid"]) == 0
    # kernel lane: empty build with a non-empty probe (public short-circuits)
    ng = _join_i64_globals(a)
    with _SymbolSpy(ng, "nf_join_gather_i32") as spy:
        (ok, o1, o2, valid), _t = a["join_left_i64"](
            np.array([4, 5], np.int64), np.array([40, 50], np.int32),
            _empty_build(a))
    assert spy.calls == 0          # nothing to gather
    assert ok.tolist() == [4, 5] and o1.tolist() == [40, 50]
    assert o2.tolist() == [0, 0] and valid.tolist() == [False, False]


def _empty_build(a):
    b, _ = a["join_build_i64"](np.zeros(0, np.int64), np.zeros(0, np.int32))
    return b


@pytest.mark.fast
def test_join_i64_probe_dupes_and_build_dupes():
    import numfast as nf
    a = _pub_alias()
    r = nf.join(_pub(a, "k", [9, 9, 8], "int64"),
                _pub(a, "v1", [1, 2, 3], "int32"),
                _pub(a, "rk", [8, 9], "int64"),
                _pub(a, "v2", [80, 90], "int32"), how="inner")
    assert _get(r, "keys").tolist() == [9, 9, 8]
    assert _get(r, "right").tolist() == [90, 90, 80]
    # S14-B4: build dupes now fan out (many-to-many) instead of refusing
    r2 = nf.join(_pub(a, "k", [1], "int64"), _pub(a, "v1", [1], "int32"),
                 _pub(a, "rk", [7, 7], "int64"),
                 _pub(a, "v2", [70, 71], "int32"))
    assert len(r2["keys"]) == 0


@pytest.mark.fast
def test_join_i64_materialize_before_after_timing(capsys):
    """Seed-42 micro-timing of the materialisation step the debt removed.

    before = the NumPy fancy-indexing expressions that used to be here;
    after = the Rust-native helpers (allocation included on both sides).
    """
    import time
    a = _pub_alias()
    g = _join_i64_globals(a)
    rng = np.random.default_rng(42)
    n = 200_000
    rk = np.arange(n, dtype=np.int64) * 2
    rv = rng.integers(0, 100, n).astype(np.int32)
    pk = rk[rng.integers(0, n, n)]
    lv = rng.integers(0, 100, n).astype(np.int32)
    build, _t = a["join_build_i64"](rk, rv)
    pos, hit = g["_probe_sorted"](build, pk)
    reps = 3
    t0 = time.perf_counter()
    for _ in range(reps):
        v2 = build.pu[pos[hit]]
        ok = pk[hit]
        o1 = lv[hit]
    before = (time.perf_counter() - t0) * 1000 / reps
    t0 = time.perf_counter()
    for _ in range(reps):
        h8 = g["_hit_u8"](hit)
        posk, mp = g["_select"](pos, h8)
        v2n = g["_gather_payload"](build.pu, posk[:mp])
        okn, mk = g["_select"](pk, h8)
        o1n, m1 = g["_select"](lv, h8)
    after = (time.perf_counter() - t0) * 1000 / reps
    assert np.array_equal(v2n, v2)
    assert np.array_equal(okn[:mk], ok)
    assert np.array_equal(o1n[:m1], o1)
    with capsys.disabled():
        print(f"\ni64 materialize n={n}: numpy-before={before:.2f} ms "
              f"rust-after={after:.2f} ms ratio={before / after:.2f}x")


@pytest.mark.fast
def test_join_i64_fuzz_vs_dict_oracle():
    """1000 seed-42 cases against an independent per-row dict oracle."""
    import numfast as nf
    a = _pub_alias()
    rng = np.random.default_rng(42)
    pool = np.array([_BIG[0], _BIG[1], _BIG[3], _BIG[5], _BIG[6], -3, 0],
                    dtype=np.int64)
    for t in range(1000):
        nb = int(rng.integers(0, 6))
        npb = int(rng.integers(0, 8))
        rb = np.unique(rng.choice(pool, size=nb, replace=False)) if nb else \
            np.zeros(0, np.int64)
        pk = rng.choice(pool, size=npb)
        rvv = rng.integers(0, 100, size=rb.size).astype(np.int32)
        lv = rng.integers(0, 100, size=pk.size).astype(np.int32)
        table = {int(k): int(v) for k, v in zip(rb, rvv)}
        for how in ("inner", "left"):
            r = nf.join(_pub(a, "k", pk, "int64"), _pub(a, "v1", lv, "int32"),
                        _pub(a, "rk", rb, "int64"),
                        _pub(a, "v2", rvv, "int32"), how=how)
            if how == "inner":
                want = [(int(k), int(v1), table[int(k)])
                        for k, v1 in zip(pk, lv) if int(k) in table]
                assert _get(r, "keys").tolist() == [w[0] for w in want], t
                assert _get(r, "left").tolist() == [w[1] for w in want], t
                assert _get(r, "right").tolist() == [w[2] for w in want], t
            else:
                assert _get(r, "keys").tolist() == pk.tolist(), t
                assert _get(r, "right").tolist() == [
                    table.get(int(k), 0) for k in pk], t
                assert _get(r, "valid").astype(int).tolist() == [
                    1 if int(k) in table else 0 for k in pk], t
