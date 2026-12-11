# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""to_numpy() on nullable int/bool: object array with None (owner contract).

Fully valid columns keep their dtype. to_pandas() is the oracle for values
and missingness. int64 cases are built with from_numpy so the lane really
is int64 (from_pandas narrows into int32 range). A real 0 stays distinct
from None, and nothing in the consumer chain turns None back into 0.

Run:
  PYTHONPATH="numfast/src;app-builder" python -m pytest \
    numfast/tests/fast/test_to_numpy_nullable.py -q -p no:cacheprovider
"""
import numpy as np
import pandas as pd
import pytest

import numfast as nf


def _series(values):
    return nf.from_pandas(pd.Series(values))


def _assert_object_matches(pdf, out):
    assert out.dtype == object
    for got, exp in zip(out.tolist(), pdf.tolist()):
        if exp is pd.NA or exp is None:
            assert got is None
        else:
            assert got == exp
            assert type(got) is type(exp)


@pytest.mark.fast
@pytest.mark.parametrize("dtype", ["int32", "int64"])
@pytest.mark.parametrize("where", ["head", "middle", "tail", "all"])
def test_nullable_int_to_object(dtype, where):
    vals = [1, 2, 3, 4, 5, 6]
    if where == "head":
        vals[0] = None
    elif where == "middle":
        vals[2] = None
    elif where == "tail":
        vals[-1] = None
    else:
        vals = [None] * 6
    pdf = pd.Series(vals, dtype=f"Int{dtype[3:]}")
    out = _series(pdf).to_numpy()
    _assert_object_matches(pdf, out)


@pytest.mark.fast
def test_real_int64_lane():
    vals = np.array([1, 2, 3], dtype=np.int64)
    s = nf.from_numpy(vals, validity=np.array([True, False, True]))
    assert s.dtype == "int64"
    out = s.to_numpy()
    assert out.dtype == object
    assert out.tolist() == [1, None, 3]


@pytest.mark.fast
def test_fully_valid_int_keeps_dtype():
    out = nf.from_numpy(np.array([1, 2, 3], dtype=np.int64)).to_numpy()
    assert out.dtype == np.int64
    out32 = nf.from_numpy(np.array([1, 2, 3], dtype=np.int32)).to_numpy()
    assert out32.dtype == np.int32


@pytest.mark.fast
def test_validity_present_but_all_valid_keeps_dtype():
    s = nf.from_numpy(np.array([1, 2], dtype=np.int32),
                      validity=np.array([True, True]))
    assert s.validity is not None
    assert s.to_numpy().dtype == np.int32


@pytest.mark.fast
def test_zero_stays_distinct_from_none():
    s = _series(pd.Series([0, None, 0], dtype="Int64"))
    out = s.to_numpy().tolist()
    assert out[0] == 0 and out[0] is not None
    assert out[1] is None
    assert out[2] == 0 and out[2] is not None


@pytest.mark.fast
def test_int64_boundaries_exact():
    big = 9007199254740993  # 2^53 + 1: not representable in float64
    s = nf.from_numpy(np.array([big, 0, np.iinfo(np.int64).min,
                                np.iinfo(np.int64).max], dtype=np.int64),
                      validity=np.array([True, False, True, True]))
    out = s.to_numpy()
    assert out.dtype == object
    assert out[0] == big and type(out[0]) is int
    assert out[1] is None
    assert out[2] == np.iinfo(np.int64).min
    assert out[3] == np.iinfo(np.int64).max
    assert int(np.float64(big)) != big  # why object, not float64


@pytest.mark.fast
@pytest.mark.parametrize("where", ["middle", "all"])
def test_nullable_bool_to_object(where):
    pdf = (pd.Series([True, None, False], dtype="boolean") if where == "middle"
           else pd.Series([None, None, None], dtype="boolean"))
    out = _series(pdf).to_numpy()
    _assert_object_matches(pdf, out)


@pytest.mark.fast
def test_fully_valid_bool_keeps_dtype():
    out = _series(pd.Series([True, False], dtype="boolean")).to_numpy()
    assert out.dtype == np.bool_
    assert out.tolist() == [True, False]


@pytest.mark.fast
def test_float_unchanged():
    out = _series(pd.Series([1.5, None, 3.0], dtype="Float64")).to_numpy()
    assert out.dtype == np.float64
    assert np.isnan(out[1]) and out[0] == 1.5


@pytest.mark.fast
def test_to_pandas_oracle_agrees():
    pdf = pd.Series([7, None, -2], dtype="Int64")
    got = _series(pdf).to_numpy().tolist()
    assert got == [None if e is pd.NA else e for e in pdf.tolist()]


@pytest.mark.fast
def test_to_pandas_roundtrip_keeps_none_as_na_not_zero():
    pdf = pd.Series([0, None, 5], dtype="Int64")
    back = _series(pdf).to_pandas()
    # engine lane may be Int32 after ingest narrowing; the point is that
    # the None became <NA>, never a 0.
    assert list(back.array)[1] is pd.NA
    assert list(back.array)[0] == 0 and list(back.array)[2] == 5
    assert str(back.dtype) in ("Int32", "Int64")


@pytest.mark.fast
def test_table_to_numpy_mixed_nullable_is_object():
    t = nf.Table(nf.get_kernel(), {
        "a": _series(pd.Series([1, None, 3], dtype="Int64")),
        "b": nf.from_numpy(np.array([1.5, 2.5, 3.5])),
    })
    out = t.to_numpy()
    assert out.dtype == object
    assert out[:, 0].tolist() == [1, None, 3]
    assert out[:, 1].tolist() == [1.5, 2.5, 3.5]


@pytest.mark.fast
def test_table_to_numpy_text_mix_still_refuses():
    # The object-matrix branch is ONLY for nullable int/bool. A text
    # column mixed with numbers keeps the documented ValueError.
    t = nf.Table(nf.get_kernel(), {
        "a": nf.from_numpy(np.array([1.5, 2.5])),
        "t": nf.from_pandas(pd.Series(["x", "yy"])),
    })
    with pytest.raises(ValueError, match="uniform dtype kind"):
        t.to_numpy()


@pytest.mark.fast
def test_join_accepts_offset_window_with_validity():
    # Regression: _valid_values' offset fallback must not try to cast an
    # object array (None) to int32.
    # NO arithmetic after the slice: the input must keep base != None
    # (a real offset window), otherwise the fallback branch never runs.
    k = nf.from_numpy(np.arange(10, dtype=np.int32)[1:5],
                      validity=[True, True, False, True])
    assert k.to_numpy_view.__self__._values.base is not None
    r = nf.join(k, nf.from_numpy(np.arange(4, dtype=np.int32)),
                nf.from_numpy(np.arange(1, 5, dtype=np.int32)),
                nf.from_numpy(np.arange(4, dtype=np.int32)))
    assert len(r["left"]) == 3 and len(r["right"]) == 3


@pytest.mark.fast
def test_randomized_differential_against_to_pandas():
    rng = np.random.default_rng(42)
    for _ in range(1000):
        kind = rng.choice(["int32", "int64", "bool"])
        n = int(rng.integers(0, 40))
        null_frac = float(rng.choice([0.0, 0.1, 0.5, 1.0, rng.random()]))
        nulls = rng.random(n) < null_frac
        if kind == "bool":
            base = rng.integers(0, 2, n).astype(bool)
        else:
            lo, hi = ((-5, 6) if kind == "int32"
                      else (-(2 ** 53) - 3, 2 ** 53 + 3))
            base = rng.integers(lo, hi, n, dtype=np.int64 if kind == "int64" else np.int32)
            if kind == "int64":
                base = base.astype(np.int64)
        s = nf.from_numpy(np.ascontiguousarray(base), validity=~nulls)
        out = s.to_numpy()
        exp = s.to_pandas()
        if nulls.any() and kind != "bool":
            assert out.dtype == object
        if nulls.any():
            for got, e in zip(out.tolist(), exp.tolist()):
                if e is pd.NA:
                    assert got is None
                else:
                    assert got == e
        else:
            assert np.array_equal(out, base)
