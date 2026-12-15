# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""S10: Series maximum/minimum/clip run through the IR, not raw NumPy.

`np.maximum` / `np.minimum` / `Series.clip` used to call the NumPy ufunc on
the storage buffers directly (outside the IR). They are lowered to
compare + mask + where over the Rust driver kernels now.

Proofs:
- an FFI symbol spy observes nf_where_* on the production path;
- the result is checked against the NumPy ufunc as an independent oracle
  (NaN, signed zero, ties included);
- NULL validity is the AND of the operands, NaN stays a value, dtype
  widening is still refused, empty/boundary shapes are covered.
"""
import numpy as np
import pytest

import numfast as nf


def _vals(s):
    return np.asarray(s.to_numpy())


def _valid(s):
    return None if s.validity is None else np.asarray(s.validity)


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


def _nc_globals():
    a = nf.get_kernel().alias
    impl = a["cpu_execute"].__globals__["_cpu_execute_impl"]
    return impl.__globals__["_native_where"].__globals__


def _assert_like_oracle(got, exp_vals, exp_valid):
    gv, ev = _vals(got), np.asarray(exp_vals)
    assert gv.dtype == ev.dtype, (gv.dtype, ev.dtype)
    if exp_valid is not None and ev.dtype.kind == "f":
        # to_numpy() restores NaN on invalid rows: the oracle must too.
        ev = ev.copy()
        ev[~np.asarray(exp_valid, dtype=bool)] = np.nan
    if ev.dtype.kind == "f":
        assert np.array_equal(np.isnan(gv), np.isnan(ev))
        mask = ~np.isnan(ev)
        assert np.array_equal(gv[mask], ev[mask])
        # signed zero is part of the contract
        assert np.array_equal(np.signbit(gv[ev == 0]), np.signbit(ev[ev == 0]))
    else:
        assert np.array_equal(gv, ev)
    gvalid = _valid(got)
    if exp_valid is None:
        assert gvalid is None
    else:
        assert np.array_equal(np.asarray(gvalid, dtype=bool),
                              np.asarray(exp_valid, dtype=bool))


@pytest.mark.fast
@pytest.mark.parametrize("ufunc", [np.maximum, np.minimum])
def test_ufunc_is_ir_where(ufunc):
    s = nf.from_numpy(np.array([3.0, -1.0, 2.0], dtype=np.float32))
    np.maximum(s, 0)  # warm: argtypes on the real symbol
    with _SymbolSpy(_nc_globals(), "nf_where_f32") as spy:
        got = ufunc(s, 0)
    assert spy.calls == 1
    assert got.backend == "cpu"
    exp = ufunc(np.array([3.0, -1.0, 2.0], dtype=np.float32), np.float32(0))
    _assert_like_oracle(got, exp, None)


@pytest.mark.fast
def test_ufunc_int64_is_ir_where_i64():
    s = nf.from_numpy(np.array([3, -1, 2], dtype=np.int64))
    np.maximum(s, np.int64(0))
    with _SymbolSpy(_nc_globals(), "nf_where_i64") as spy:
        got = np.maximum(s, np.int64(0))
    assert spy.calls == 1
    _assert_like_oracle(got, np.maximum(np.array([3, -1, 2], np.int64), 0), None)


@pytest.mark.fast
def test_nan_is_a_value_not_a_tie():
    """A valid NaN in storage propagates (maximum(NaN, x) == NaN)."""
    s = nf.from_numpy(np.array([0.0, 1.0], np.float32))
    z = nf.from_numpy(np.array([0.0, 2.0], np.float32))
    d = s / z  # 0/0 -> valid NaN, no validity sidecar
    assert d.validity is None and np.isnan(np.asarray(d._values)[0])
    raw = np.array([0.0, 0.5], np.float32)
    raw[0] = np.nan
    for uf in (np.maximum, np.minimum):
        got = uf(d, np.float32(0))
        _assert_like_oracle(got, uf(raw.astype(np.float64), 0.0), None)
        # reversed order: NaN on the right still wins
        got = uf(np.float32(0), d)
        _assert_like_oracle(got, uf(0.0, raw.astype(np.float64)), None)


@pytest.mark.fast
def test_signed_zero_tie_keeps_second_operand():
    s = nf.from_numpy(np.array([0.0, -0.0], np.float32))
    t = nf.from_numpy(np.array([-0.0, 0.0], np.float32))
    for uf in (np.maximum, np.minimum):
        got = uf(s, t)
        exp = uf(np.array([0.0, -0.0], np.float32),
                 np.array([-0.0, 0.0], np.float32))
        _assert_like_oracle(got, exp, None)
        assert np.array_equal(np.signbit(_vals(got)), np.signbit(exp))


@pytest.mark.fast
def test_validity_is_and_of_operands():
    row = np.array([3.0, -1.0, 2.0, 5.0], dtype=np.float32)
    s = nf.from_numpy(row)
    d = s - s.shift(1)             # validity: first row invalid
    got = np.maximum(d, 0)
    exp_valid = np.asarray(d.validity, dtype=bool)
    exp = np.maximum(np.asarray(d._values, dtype=np.float32), np.float32(0))
    _assert_like_oracle(got, exp, exp_valid)
    # a second nullable operand ANDs in
    e = nf.from_numpy(row)
    e2 = e.shift(2)
    got2 = np.maximum(d, e2)
    exp2_valid = exp_valid & np.asarray(e2.validity, dtype=bool)
    exp2 = np.maximum(np.asarray(d._values, np.float32),
                      np.asarray(e2._values, np.float32))
    _assert_like_oracle(got2, exp2, exp2_valid)


@pytest.mark.fast
def test_clip_lowers_both_bounds():
    s = nf.from_numpy(np.array([3.0, -1.0, 2.0, np.nan], np.float32))
    raw = np.asarray(s._values)
    valid = np.asarray(s.validity)
    for lo, hi in ((0, 1.5), (None, 1.0), (1.0, None), (1.5, 0.5)):
        got = s.clip(lo, hi)
        exp = np.clip(raw, lo, hi)
        _assert_like_oracle(got, exp, valid)
        assert np.array_equal(_vals(got)[~valid], np.full((~valid).sum(),
                                                          np.nan,
                                                          dtype=np.float32)) \
            or np.all(np.isnan(_vals(got)[~valid]))


@pytest.mark.fast
def test_empty_series():
    s = nf.from_numpy(np.array([], dtype=np.float32))
    for uf in (np.maximum, np.minimum):
        got = uf(s, 0)
        assert _vals(got).size == 0 and got.backend == "cpu"
    assert _vals(s.clip(0, 1)).size == 0


@pytest.mark.fast
def test_series_series_and_repeat():
    rng = np.random.default_rng(42)
    for _ in range(20):
        a = rng.standard_normal(257).astype(np.float32)
        b = rng.standard_normal(257).astype(np.float32)
        sa, sb = nf.from_numpy(a), nf.from_numpy(b)
        for uf in (np.maximum, np.minimum):
            _assert_like_oracle(uf(sa, sb), uf(a, b), None)


@pytest.mark.fast
def test_dtype_widening_still_refused():
    s32 = nf.from_numpy(np.array([3.0, -1.0], dtype=np.float32))
    with pytest.raises(TypeError):
        np.maximum(s32, np.float64(0))
    si = nf.from_numpy(np.array([3, -1], dtype=np.int32))
    s64 = nf.from_numpy(np.array([1, 1], dtype=np.int64))
    with pytest.raises(TypeError):
        np.maximum(si, s64)


@pytest.mark.fast
def test_length_mismatch_raises():
    a = nf.from_numpy(np.array([1.0, 2.0], dtype=np.float32))
    b = nf.from_numpy(np.array([1.0, 2.0, 3.0], dtype=np.float32))
    with pytest.raises(ValueError):
        np.maximum(a, b)
