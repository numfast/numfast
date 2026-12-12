# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""Public `Expr.rolling` - the v0 facade over the native Window kernels.

WINDOW_CONTRACT.md is normative: trailing window, NULL rows skipped,
`min_periods` counts valid observations (default window), mean/stddev divide
by that count, stddev ddof=0, a valid NaN propagates window-locally, and the
dtype matrix is sum -> int64 (integers) or the source lane (floats),
mean/stddev -> float64, min/max -> the source lane.

The oracle below is written from that contract; the native kernel matrix
itself is proved in `test_rolling_native.py` against the Rust DLL.
"""
import math
from decimal import Decimal, localcontext
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from _native_rolling import fresh_native_dll  # noqa: F401 (pytest fixture)

NUMERIC = (np.int32, np.int64, np.float32, np.float64)
AGGS = ("sum", "mean", "min", "max", "stddev")

# dtype KEYS: np.dtype(...) and the np.int32 class compare equal but hash
# differently, so a class-keyed dict would miss every dtype lookup.
EXPECTED = {
    ("sum", np.dtype(np.int32)): "int64", ("sum", np.dtype(np.int64)): "int64",
    ("sum", np.dtype(np.float32)): "float32", ("sum", np.dtype(np.float64)): "float64",
    ("mean", np.dtype(np.int32)): "float64", ("mean", np.dtype(np.int64)): "float64",
    ("mean", np.dtype(np.float32)): "float64", ("mean", np.dtype(np.float64)): "float64",
    ("min", np.dtype(np.int32)): "int32", ("min", np.dtype(np.int64)): "int64",
    ("min", np.dtype(np.float32)): "float32", ("min", np.dtype(np.float64)): "float64",
    ("max", np.dtype(np.int32)): "int32", ("max", np.dtype(np.int64)): "int64",
    ("max", np.dtype(np.float32)): "float32", ("max", np.dtype(np.float64)): "float64",
    ("stddev", np.dtype(np.int32)): "float64", ("stddev", np.dtype(np.int64)): "float64",
    ("stddev", np.dtype(np.float32)): "float64", ("stddev", np.dtype(np.float64)): "float64",
}


@pytest.fixture(scope="module")
def nf():
    import numfast

    return numfast


@pytest.fixture(scope="module", autouse=True)
def _fresh(fresh_native_dll):
    return fresh_native_dll


def _run(nf, values, dtype, agg, w, mp=None, validity=None):
    """One public chain: derive(rolling) -> compile -> (values, validity)."""
    app = nf.app()
    arr = np.asarray(values, dtype=dtype).reshape(-1, 1)
    table = nf.from_numpy(arr, names=["v"], validity=validity)
    expr = app.c("v").rolling(agg, w) if mp is None else \
        app.c("v").rolling(agg, w, min_periods=mp)
    res = app.query(table).derive("r", expr).compile()
    logical = res.schema["r"]["logical"]
    pdf = res.to_pandas()
    out = pdf["r"]
    if out.dtype.kind == "f" or str(out.dtype).startswith(("Int", "Float")):
        vals = out.to_numpy(dtype=np.float64, na_value=np.nan)
    else:
        vals = out.to_numpy()
    return vals, out.isna().to_numpy(), logical


def _sqrt_fraction(fr):
    """Correctly rounded sqrt of an exact non-negative rational."""
    if fr <= 0:
        return 0.0
    with localcontext() as ctx:
        ctx.prec = 60
        d = Decimal(fr.numerator) / Decimal(fr.denominator)
        return float(d.sqrt())


def _oracle(values, valid, agg, w, mp):
    """(value, absent) per row, written from the contract, exactly.

    Fraction arithmetic for the moments (the naive f64 form is itself
    inaccurate on near-constant windows), one correct rounding at the end -
    independent of the Rust kernel.
    """
    n = len(values)
    out = []
    for i in range(n):
        lo = max(0, i - w + 1)
        obs = [values[j] for j in range(lo, i + 1) if valid[j]]
        k = len(obs)
        if k < mp:
            out.append((None, True))
            continue
        if agg in ("min", "max"):
            if any(isinstance(x, float) and math.isnan(x) for x in obs):
                v = float("nan")
            else:
                v = min(obs) if agg == "min" else max(obs)
        elif agg in ("sum", "mean"):
            fr = sum((Fraction(x) for x in obs), Fraction(0))
            if agg == "mean":
                fr = fr / k
            v = float(fr)
        else:
            fv = [Fraction(x) for x in obs]
            s = sum(fv, Fraction(0))
            sq = sum((x * x for x in fv), Fraction(0))
            v = _sqrt_fraction((k * sq - s * s) / (k * k))
        out.append((v, False))
    return out


def _ulp(x, dt):
    a = abs(float(x))
    if math.isnan(a):
        return math.nan
    lane = np.dtype(dt)
    if a == 0.0:
        return float(np.finfo(lane).smallest_subnormal)
    v = lane.type(a)
    nxt = np.nextafter(v, lane.type(np.inf))
    if math.isinf(float(nxt)):
        nxt = np.nextafter(v, lane.type(0.0))
    return abs(float(nxt) - float(v))


def _assert_row(got, absent, want, want_absent, agg, logical):
    assert bool(absent) == want_absent, (got, absent, want, want_absent)
    if want_absent:
        return
    if isinstance(want, float) and math.isnan(want):
        assert math.isnan(float(got))
        return
    if agg in ("min", "max") or logical.startswith("int"):
        assert float(got) == float(want), (got, want)
        return
    lane = np.float32 if logical == "float32" else np.float64
    u = abs(float(got) - float(want)) / max(_ulp(got, lane), _ulp(want, lane))
    assert u <= 32.0 if agg == "stddev" else u <= 2.0, (got, want, u)


@pytest.mark.fast
def test_rolling_is_in_v0_on_expr_only(nf):
    from Semantic.TableExpr._lib import names as N

    assert "rolling" in N.V0
    app = nf.app()
    t = nf.from_numpy(np.array([[1.0], [2.0]]), names=["v"])
    q = app.query(t)
    assert hasattr(app.c("v"), "rolling")
    assert not hasattr(q, "rolling")  # Expr verb, not a chain verb
    assert not hasattr(app, "window")


@pytest.mark.fast
@pytest.mark.parametrize("agg", AGGS)
@pytest.mark.parametrize("dtype", NUMERIC, ids=lambda d: np.dtype(d).name)
def test_dtype_matrix(nf, agg, dtype):
    vals = [3, -1, 7, 2, -5, 4]
    _, _, logical = _run(nf, vals, dtype, agg, 3, mp=1)
    assert logical == EXPECTED[(agg, np.dtype(dtype))]


@pytest.mark.fast
@pytest.mark.parametrize("agg", AGGS)
@pytest.mark.parametrize("dtype", NUMERIC, ids=lambda d: np.dtype(d).name)
def test_values_match_the_contract_oracle(nf, agg, dtype):
    rng = np.random.default_rng(42)
    for _ in range(5):
        n = 40
        vals = (rng.integers(-1000, 1001, n) if np.dtype(dtype).kind in "iu"
                else rng.standard_normal(n) * 10.0).astype(dtype)
        valid = rng.random(n) > 0.2
        valid[0] = True
        w = int(rng.choice([1, 2, 3, 7, 40]))
        mp = int(rng.choice([1, w]))
        got, absent, logical = _run(nf, vals, dtype, agg, w, mp=mp,
                                   validity=valid)
        exp = _oracle([float(v) for v in vals], valid, agg, w, mp)
        for i, (want, want_absent) in enumerate(exp):
            _assert_row(got[i], absent[i], want, want_absent, agg, logical)


@pytest.mark.fast
def test_default_min_periods_is_the_window(nf):
    vals = [1.0, 2.0, 3.0]
    got, absent, _ = _run(nf, vals, np.float64, "sum", 2)
    assert absent.tolist() == [True, False, False]
    assert got[1] == 3.0 and got[2] == 5.0
    got, absent, _ = _run(nf, vals, np.float64, "sum", 2, mp=1)
    assert not absent.any()
    assert got.tolist() == [1.0, 3.0, 5.0]


@pytest.mark.fast
def test_null_rows_are_skipped(nf):
    vals = [1.0, 2.0, 3.0]
    valid = [True, False, True]
    got, absent, _ = _run(nf, vals, np.float64, "sum", 2, mp=1,
                         validity=valid)
    # row1: [1, NULL] -> 1 (NULL is skipped, not zero-filled as an observation)
    assert not absent.any()
    assert got.tolist() == [1.0, 1.0, 3.0]


@pytest.mark.fast
def test_nan_from_numpy_arrives_as_null(nf):
    # The NumPy boundary maps NaN to NULL (pre-existing ingest contract,
    # adapters/numpy.py), so at this surface a NaN never counts as an
    # observation. A VALID NaN can only be built below the boundary; its
    # window-local propagation is proved in test_rolling_agg.py.
    vals = [1.0, float("nan"), 3.0, 4.0]
    got, absent, _ = _run(nf, vals, np.float64, "max", 2, mp=1)
    assert not absent.any()
    assert got.tolist() == [1.0, 1.0, 3.0, 4.0]


@pytest.mark.fast
def test_integer_sum_is_exact_above_2_53_and_widens(nf):
    vals = [2 ** 53, 1, 5]
    got, _, logical = _run(nf, vals, np.int64, "sum", 2, mp=1)
    assert logical == "int64"
    assert int(got[1]) == 2 ** 53 + 1  # the v1 float64 path would answer 2**53


@pytest.mark.fast
def test_nested_rolling_reads_the_inner_result(nf):
    app = nf.app()
    t = nf.from_numpy(np.array([[3], [-1], [7], [2]], dtype=np.int32),
                      names=["v"])
    expr = app.c("v").rolling("sum", 2).rolling("max", 2, min_periods=1)
    pdf = app.query(t).derive("r", expr).compile().to_pandas()
    # inner sum w2 (default mp=w): row0 absent (data lane 0), then [2, 6, 9].
    # outer max w2 mp1 reads the inner VALIDITY: row1 sees one valid
    # observation (2), rows 2-3 see two -> [absent, 2, 6, 9].
    assert pdf["r"].isna().tolist() == [True, False, False, False]
    assert pdf["r"].dropna().tolist() == [2, 6, 9]


@pytest.mark.fast
def test_bad_params_are_refused_at_the_facade(nf):
    app = nf.app()
    e = app.c("v")
    with pytest.raises(ValueError, match="agg must be one of"):
        e.rolling("nope", 3)
    with pytest.raises(ValueError, match="window must be an int"):
        e.rolling("sum", 0)
    with pytest.raises(ValueError, match="window must be an int"):
        e.rolling("sum", True)
    with pytest.raises(ValueError, match="min_periods"):
        e.rolling("sum", 3, min_periods=4)
    with pytest.raises(ValueError, match="min_periods"):
        e.rolling("sum", 3, min_periods=0)
    with pytest.raises(ValueError, match="min_periods"):
        e.rolling("sum", 3, min_periods=True)


@pytest.mark.fast
def test_bool_and_text_sources_are_refused_at_bind(nf):
    import pandas as pd

    app = nf.app()
    tb = nf.from_numpy(np.array([[True], [False]]), names=["b"])
    with pytest.raises(ValueError, match="rolling needs an int32/int64"):
        app.query(tb).derive("r", app.c("b").rolling("sum", 2))
    tt = nf.from_pandas(pd.DataFrame({"s": ["a", "b"]}))
    with pytest.raises(ValueError, match="rolling needs an int32/int64"):
        app.query(tt).derive("r", app.c("s").rolling("sum", 2))


@pytest.mark.fast
def test_rolling_is_not_chunkable_and_is_cpu_only(nf):
    caps = nf.app().capabilities()
    assert "rolling_agg" in caps["ops"]
    assert "rolling_agg" not in caps["chunkable_hints"]


@pytest.mark.fast
def test_rolling_result_is_a_normal_expression(nf):
    """Usable in filter, after sort/filter, and nested (row-space epoch)."""
    app = nf.app()
    t = np.array([[1], [2], [3], [4]], dtype=np.int32)
    q = app.query(nf.from_numpy(t, names=["a"]))
    got = q.filter(app.c("a").rolling("sum", 2) > 2).compile().to_pandas()
    assert got["a"].tolist() == [2, 3, 4]
    got = q.sort("a", desc=True).derive(
        "r", app.c("a").rolling("sum", 2, min_periods=1)).compile().to_pandas()
    assert got["r"].tolist() == [4, 7, 5, 3]
    got = q.filter(app.c("a") > 1).derive(
        "r", app.c("a").rolling("sum", 2, min_periods=1)).compile().to_pandas()
    assert got["r"].tolist() == [2, 5, 7]


@pytest.mark.fast
def test_rolling_over_arithmetic_is_refused_while_dtype_is_undeclared(nf):
    # v0 declares no dtype for arithmetic expressions, so rolling must not
    # guess one - it refuses with a fix that names what does carry a dtype.
    app = nf.app()
    t = nf.from_numpy(np.array([[1], [2]], dtype=np.int32), names=["a"])
    with pytest.raises(ValueError, match="cannot infer the dtype"):
        app.query(t).derive("r", (app.c("a") * 2).rolling("sum", 2))


@pytest.mark.fast
def test_two_rolling_derives_on_different_columns_do_not_share_a_node(nf):
    """The memo key carries the SOURCE column.

    A repr-keyed memo once handed c('a').rolling(...) back for
    c('b').rolling(...) - a silent wrong answer with the right shape.
    """
    app = nf.app()
    t = np.array([[1, 10], [2, 20], [3, 30]], dtype=np.int32)
    pdf = (app.query(nf.from_numpy(t, names=["a", "b"]))
           .derive("ra", app.c("a").rolling("sum", 2, min_periods=1))
           .derive("rb", app.c("b").rolling("sum", 2, min_periods=1))
           .compile().to_pandas())
    assert pdf["ra"].tolist() == [1, 3, 5]
    assert pdf["rb"].tolist() == [10, 30, 50]
    # nested sources too: the inner scan's column must distinguish the key
    pdf = (app.query(nf.from_numpy(t, names=["a", "b"]))
           .derive("ra", app.c("a").cumsum().rolling("max", 2, min_periods=1))
           .derive("rb", app.c("b").cumsum().rolling("max", 2, min_periods=1))
           .compile().to_pandas())
    assert pdf["ra"].tolist() == [1, 3, 6]
    assert pdf["rb"].tolist() == [10, 30, 60]


@pytest.mark.fast
def test_agg_code_mirror_matches_ir():
    """expr._ROLLING_AGGS mirrors IR.ROLLING_AGG_CODE (ABI v2 typed codes).

    The facade speaks the ABI locally instead of importing across
    Extensions; this pins the two maps equal so they cannot drift.
    """
    from Semantic.IR._lib import nodes as IRN
    from Semantic.TableExpr._lib import expr as E

    assert E._ROLLING_AGGS == IRN.ROLLING_AGG_CODE
