# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""Window generalization proof set (S14 Block 7).

Contract: `_specs/numfast/S14_B7_WINDOW_CONTRACT.md` (written before the code).

Covers `expanding`, `ewm` and `partition_by` on the rolling aggregates.
Oracles: pandas for the shared definitions (expanding == rolling with an
unbounded window, groupby.rolling for partitions) and an independent Python
reference of the CONTRACT formulas for ewm (so the ewm test is not pandas
checking itself, and the documented adjust=False divergence is pinned to the
contract, not to pandas).
"""

import time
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


def _app():
    return nf.app()


def _expr(vals, validity=None):
    return nf.from_numpy(np.ascontiguousarray(vals), validity=validity)


def _derive(df, build):
    """DataFrame -> (chain table, the derived column)."""
    app = _app()
    q = app.query(nf.from_pandas(df))
    e = build(app, q)
    out = q.derive("_o", e).compile().to_pandas()
    return out["_o"]


def _vals(df, build, validity=None):
    """Like _derive but with an explicit validity on the source column."""
    app = _app()
    kernel = nf.get_kernel()
    tbl = nf.Table(kernel, {c: nf.from_numpy(
        np.ascontiguousarray(df[c].to_numpy()),
        validity=None if validity is None else validity[c])
        for c in df.columns})
    q = app.query(tbl)
    e = build(app, q)
    return q.derive("_o", e).compile().to_pandas()["_o"]


# --------------------------------------------------------------- expanding
@pytest.mark.fast
@pytest.mark.parametrize("agg,pdagg", [("sum", "sum"), ("mean", "mean"),
                                      ("min", "min"), ("max", "max"),
                                      ("stddev", "std")])
def test_expanding_matches_pandas(agg, pdagg):
    rng = np.random.default_rng(42)
    v = rng.normal(10.0, 2.0, size=64).astype(np.float64)
    df = pd.DataFrame({"v": v})
    t0 = time.perf_counter()
    got = _derive(df, lambda app, q: app.c("v").expanding(agg))
    ms = (time.perf_counter() - t0) * 1000
    print(f"expanding {agg} n=64: {ms:.2f} ms")
    ew = df["v"].expanding()
    want = {"sum": ew.sum(), "mean": ew.mean(), "min": ew.min(),
            "max": ew.max(), "stddev": ew.std(ddof=0)}[agg].to_numpy()
    np.testing.assert_allclose(got.to_numpy(), want, rtol=1e-12, atol=0)


@pytest.mark.fast
def test_expanding_min_periods_and_nulls():
    v = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    validity = np.array([True, False, True, True, False])
    df = pd.DataFrame({"v": v})
    s = nf.from_numpy(v, validity=validity)
    tbl = nf.Table(nf.get_kernel(), {"v": s})
    q = _app().query(tbl)
    got = q.derive("_o", _app().c("v").expanding("mean", 2)).compile().to_pandas()
    # observations per row: 1, 1, 2, 3, 3 -> NULL until the second one
    ser = pd.Series(v).mask(~validity)
    want = ser.expanding(2).mean()
    got_v = got["_o"]
    assert list(got_v.isna()) == list(want.isna())
    np.testing.assert_allclose(got_v.dropna().to_numpy(),
                               want.dropna().to_numpy(), rtol=1e-12)


@pytest.mark.fast
def test_expanding_dtype_matrix():
    v_int = _expr(np.array([1, 2, 3], dtype=np.int32))
    got = _app().query(nf.Table(nf.get_kernel(), {"v": v_int})) \
        .derive("_o", _app().c("v").expanding("sum")).compile().to_pandas()
    assert got["_o"].dtype == np.dtype(np.int64)
    got = _app().query(nf.Table(nf.get_kernel(), {"v": v_int})) \
        .derive("_o", _app().c("v").expanding("mean")).compile().to_pandas()
    assert got["_o"].dtype == np.dtype(np.float64)
    with pytest.raises(ValueError, match="min_periods"):
        _app().c("v").expanding("sum", 0)


# --------------------------------------------------------------------- ewm
def _ewm_ref(x, alpha, adjust):
    """The CONTRACT formula, written independently of the engine."""
    b = 1.0 - alpha
    out = []
    y = num = den = 0.0
    w = 1.0
    started = False
    for v in x:
        missing = v is None or v != v
        if adjust:
            num *= b
            den *= b
            if not missing:
                num += v
                den += 1.0
                y = num / den
                started = True
        else:
            w *= b
            if not missing:
                if not started:
                    y = v
                    started = True
                else:
                    y = (w * y + alpha * v) / (w + alpha)
                w = 1.0
        out.append(y if started else None)
    return out


@pytest.mark.fast
@pytest.mark.parametrize("adjust", [True, False])
def test_ewm_matches_the_contract_reference(adjust):
    rng = np.random.default_rng(42)
    v = rng.normal(0.0, 5.0, size=100)
    df = pd.DataFrame({"v": v})
    for alpha in (0.2, 0.5, 0.9):
        got = _derive(df, lambda app, q: app.c("v").ewm(alpha=alpha,
                                                      adjust=adjust))
        want = _ewm_ref(v.tolist(), alpha, adjust)
        np.testing.assert_allclose(got.to_numpy(), np.array(want),
                                   rtol=1e-12, atol=0)


@pytest.mark.fast
@pytest.mark.parametrize("adjust", [True, False])
def test_ewm_matches_pandas_at_alpha_not_half(adjust):
    # alpha == 0.5 with adjust=False is pandas' com==1 special case; the
    # contract keeps the general formula there (documented divergence).
    rng = np.random.default_rng(42)
    v = rng.normal(0.0, 5.0, size=100)
    df = pd.DataFrame({"v": v})
    for alpha in (0.2, 0.9):
        got = _derive(df, lambda app, q: app.c("v").ewm(alpha=alpha,
                                                      adjust=adjust))
        want = df["v"].ewm(alpha=alpha, adjust=adjust).mean().to_numpy()
        np.testing.assert_allclose(got.to_numpy(), want, rtol=1e-12, atol=0)


@pytest.mark.fast
def test_ewm_span_min_periods_and_nulls():
    v = np.array([1.0, 2.0, 3.0, 4.0])
    validity = np.array([True, False, True, True])
    s = nf.from_numpy(v, validity=validity)
    tbl = nf.Table(nf.get_kernel(), {"v": s})
    got = _app().query(tbl).derive(
        "_o", _app().c("v").ewm(span=3, min_periods=2)).compile().to_pandas()
    # obs counts 1,1,2,3 -> valid from row 2
    assert list(got["_o"].isna()) == [True, True, False, False]
    want = pd.Series(v).mask(~validity).ewm(span=3, min_periods=2).mean()
    np.testing.assert_allclose(got["_o"].dropna().to_numpy(),
                               want.dropna().to_numpy(), rtol=1e-12)


@pytest.mark.fast
def test_ewm_refusals():
    e = _app().c("v")
    with pytest.raises(ValueError, match="exactly one"):
        e.ewm()
    with pytest.raises(ValueError, match="exactly one"):
        e.ewm(alpha=0.5, span=3)
    with pytest.raises(ValueError, match="alpha"):
        e.ewm(alpha=1.5)
    with pytest.raises(ValueError, match="span"):
        e.ewm(span=0)
    with pytest.raises(ValueError, match="min_periods"):
        e.ewm(span=3, min_periods=-1)


# ------------------------------------------------------------- partition_by
@pytest.mark.fast
@pytest.mark.parametrize("agg,pdagg", [("sum", "sum"), ("mean", "mean"),
                                      ("min", "min"), ("max", "max"),
                                      ("stddev", "std")])
@pytest.mark.parametrize("w,mp", [(1, 1), (3, 1), (3, 2), (5, 5)])
def test_partition_rolling_matches_pandas_groupby(agg, pdagg, w, mp):
    rng = np.random.default_rng(42)
    n = 60
    key = rng.integers(0, 4, size=n).astype(np.int32)
    v = rng.normal(5.0, 1.0, size=n)
    df = pd.DataFrame({"k": key, "v": v})
    got = _vals(df, lambda app, q: app.c("v").rolling(
        agg, w, mp, partition_by="k"))
    rg = df.groupby("k")["v"].rolling(w, min_periods=mp)
    want = ({"sum": rg.sum(), "mean": rg.mean(), "min": rg.min(),
             "max": rg.max(), "stddev": rg.std(ddof=0)}[agg]
            .reset_index(level=0, drop=True)
            .reindex(df.index).to_numpy())
    got_np = got.to_numpy()
    assert np.array_equal(np.isnan(got_np), np.isnan(want))
    m = ~np.isnan(want)
    np.testing.assert_allclose(got_np[m], want[m], rtol=1e-12, atol=0)


@pytest.mark.fast
def test_partition_expanding_and_text_key():
    df = pd.DataFrame({
        "t": ["b", "a", "b", "a", "c"],
        "v": np.array([1.0, 2.0, 3.0, 4.0, 5.0]),
    })
    got = _derive(df, lambda app, q: app.c("v").expanding(
        "sum", 1, partition_by="t"))
    want = (df.groupby("t")["v"].expanding().sum()
            .reset_index(level=0, drop=True).reindex(df.index).to_numpy())
    np.testing.assert_allclose(got.to_numpy(), want, rtol=1e-12)


@pytest.mark.fast
def test_partition_sorted_key_is_zero_copy_order():
    # An already-sorted key must answer exactly the unsorted result: the
    # fast path (no sort) and the sort path share one semantics.
    rng = np.random.default_rng(42)
    key = rng.integers(0, 3, size=50).astype(np.int32)
    v = rng.normal(size=50)
    df = pd.DataFrame({"k": key, "v": v})
    a = _vals(df, lambda app, q: app.c("v").rolling("mean", 3, 1,
                                      partition_by="k"))
    order = np.argsort(key, kind="stable")
    df2 = df.iloc[order].reset_index(drop=True)
    b = _vals(df2, lambda app, q: app.c("v").rolling("mean", 3, 1,
                                        partition_by="k"))
    np.testing.assert_allclose(a[order].to_numpy(), b.to_numpy(), rtol=1e-15)


@pytest.mark.fast
def test_partition_refusals():
    df = pd.DataFrame({"k": np.array([1, 0, 1], dtype=np.int32),
                       "v": [1.0, 2.0, 3.0]})
    kernel = nf.get_kernel()
    tbl = nf.Table(kernel, {
        "k": nf.from_numpy(df["k"].to_numpy(), validity=np.array([True, False, True])),
        "v": nf.from_numpy(df["v"].to_numpy())})
    q = _app().query(tbl)
    with pytest.raises(ValueError, match="NULL"):
        q.derive("_o", _app().c("v").rolling("sum", 2, 1, partition_by="k"))
    with pytest.raises(ValueError, match="partition_by"):
        _app().c("v").rolling("sum", 2, 1, partition_by="")
    with pytest.raises(ValueError, match="partition_by"):
        _app().c("v").expanding("sum", 1, partition_by=7)


# ------------------------------------------------------------- benchmarks
@pytest.mark.fast
def test_perf_expanding_and_partition_1m():
    rng = np.random.default_rng(42)
    n = 1_000_000
    v = rng.normal(0.0, 1.0, size=n)
    key = rng.integers(0, 1000, size=n).astype(np.int32)
    df = pd.DataFrame({"v": v, "k": key})
    app = _app()
    q = app.query(nf.from_pandas(df))

    def timed(build, reps=3):
        best = float("inf")
        for _ in range(reps):
            qq = app.query(nf.from_pandas(df))
            t0 = time.perf_counter()
            qq.derive("_o", build(app, qq)).compile()
            best = min(best, (time.perf_counter() - t0) * 1000)
        return best

    roll = timed(lambda a, qq: a.c("v").rolling("mean", 100, 1))
    exp = timed(lambda a, qq: a.c("v").expanding("mean", 1))
    ewm = timed(lambda a, qq: a.c("v").ewm(alpha=0.1))
    part = timed(lambda a, qq: a.c("v").rolling("mean", 100, 1,
                                   partition_by="k"))
    print(f"1M rows: rolling(100) {roll:.1f} ms, expanding {exp:.1f} ms, "
          f"ewm {ewm:.1f} ms, partition(1000 groups) {part:.1f} ms "
          f"(partition/rolling {part / roll:.2f}x)")
    assert ewm <= 2.0 * roll, (ewm, roll)
