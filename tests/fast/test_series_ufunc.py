"""G5 regression tests: NumPy maximum/minimum/clip on Series.

Root cause (diagnosed in the librosa prototype report): Series had
no __array_ufunc__, so np.maximum(series, 0) went through NumPy's
0-d object loop and silently returned the input values unchanged.
These tests pin values, dtype, validity, and loud failure for
unsupported ufuncs, in both native and reference modes (the mode
is environment-wide; assertions are mode-agnostic by design).
"""
import numpy as np
import pytest

import numfast as nf


def _vals(series):
    return np.asarray(series.to_numpy())


def test_maximum_scalar_both_orders():
    s = nf.from_numpy(np.array([3.0, -1.0, 2.0], dtype=np.float32))
    got = np.maximum(s, 0)
    assert type(got) is type(s)
    assert list(_vals(got)) == [3.0, 0.0, 2.0]
    assert got.dtype == "float32"
    got_rev = np.maximum(0, s)
    assert list(_vals(got_rev)) == [3.0, 0.0, 2.0]


def test_minimum_scalar_and_series_series():
    s = nf.from_numpy(np.array([3.0, -1.0, 2.0], dtype=np.float32))
    assert list(_vals(np.minimum(s, 0))) == [0.0, -1.0, 0.0]
    t = nf.from_numpy(np.array([1.0, 5.0, -2.0], dtype=np.float32))
    assert list(_vals(np.maximum(s, t))) == [3.0, 5.0, 2.0]
    assert list(_vals(np.minimum(s, t))) == [1.0, -1.0, -2.0]


def test_clip_via_function_and_method():
    s = nf.from_numpy(np.array([3.0, -1.0, 2.0], dtype=np.float32))
    assert list(_vals(np.clip(s, 0, 1.5))) == [1.5, 0.0, 1.5]
    assert list(_vals(np.clip(s, 0, None))) == [3.0, 0.0, 2.0]
    assert list(_vals(np.clip(s, None, 1))) == [1.0, -1.0, 1.0]
    assert list(_vals(s.clip(0, 1.5))) == [1.5, 0.0, 1.5]


def test_validity_propagates_through_maximum():
    row = np.array([3.0, -1.0, 2.0, 5.0], dtype=np.float32)
    s = nf.from_numpy(row)
    d = s - s.shift(1)
    got = np.maximum(d, 0)
    vals = _vals(got)
    assert np.isnan(vals[0])
    assert list(vals[1:]) == [0.0, 3.0, 3.0]
    assert got.validity is not None and not got.validity[0]
    assert int(got.validity.sum()) == 3


def test_long_row_diff_maximum_matches_numpy_oracle():
    rng = np.random.default_rng(42)
    row = (rng.random(78976) * 100).astype(np.float32)
    s = nf.from_numpy(row)
    got = np.maximum(s - s.shift(1), 0)
    exp = np.maximum(np.concatenate([[np.float32(np.nan)], row[1:] - row[:-1]]),
                     np.float32(0))
    gv, ev = _vals(got), exp
    assert np.array_equal(np.isnan(gv), np.isnan(ev))
    assert np.array_equal(gv[~np.isnan(ev)], ev[~np.isnan(ev)])


def test_int_series_maximum_dtype_preserved():
    s = nf.from_numpy(np.array([3, -1, 2], dtype=np.int32))
    got = np.maximum(s, 0)
    assert got.dtype == "int32"
    assert list(_vals(got)) == [3, 0, 2]


def test_unsupported_ufunc_is_loud():
    s = nf.from_numpy(np.array([3.0, -1.0, 2.0], dtype=np.float32))
    with pytest.raises(TypeError):
        np.abs(s)
    with pytest.raises(TypeError):
        np.sqrt(s)


def test_clip_min_max_aliases_and_unknown_kwargs():
    s = nf.from_numpy(np.array([3.0, -1.0, 2.0], dtype=np.float32))
    assert list(_vals(np.clip(s, min=0, max=1))) == [1.0, 0.0, 1.0]
    assert list(_vals(np.clip(s, 0, 1, out=None))) == [1.0, 0.0, 1.0]
    with pytest.raises(TypeError):
        np.clip(s, 0, 1, axis=0)
    with pytest.raises(TypeError):
        s.clip(0, 1, axis=0)


def test_result_backend_is_cpu_after_ir_lowering():
    # S10: maximum/minimum are lowered to IR compare+mask+where and run on
    # the CPU driver, so the result reports the backend that produced it
    # (it used to be a pure-NumPy host computation with backend None).
    s = nf.from_numpy(np.array([3.0, -1.0, 2.0], dtype=np.float32))
    got = np.maximum(s, 0)
    assert got.backend == "cpu"


def test_dtype_widening_refused():
    s32 = nf.from_numpy(np.array([3.0, -1.0], dtype=np.float32))
    with pytest.raises(TypeError):
        np.maximum(s32, np.float64(0))
    si = nf.from_numpy(np.array([3, -1], dtype=np.int32))
    s64 = nf.from_numpy(np.array([1, 1], dtype=np.int64))
    with pytest.raises(TypeError):
        np.maximum(si, s64)


def test_length_mismatch_series_series_raises():
    a = nf.from_numpy(np.array([1.0, 2.0], dtype=np.float32))
    b = nf.from_numpy(np.array([1.0, 2.0, 3.0], dtype=np.float32))
    with pytest.raises(ValueError):
        np.maximum(a, b)
