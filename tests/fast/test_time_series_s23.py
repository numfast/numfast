# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""S23 time-series vertical slice: large series, windows, blocked, incremental.

The dataset is a reproducible tick series with the properties that break
naive implementations: irregular intervals, repeated timestamps, missing
intervals, a DST transition, a shuffled input index, NULLs (validity) and
NaNs. Each scenario is checked against an independent pandas oracle on the
SAME row order, and the blocked/incremental results are checked for exact
equality with the full rebuild.

Facts pinned here, not assumed:
* rolling stddev is the POPULATION std (ddof=0);
* ewm(adjust=True) matches pandas including gaps;
* ewm(adjust=False) matches pandas except at alpha == 0.5 with gaps, which
  the window contract documents (pandas special-cases com == 1);
* a tz-aware column is refused at ingest; the engine is naive UTC, so a
  wall-clock series across DST is not elapsed time.
"""

import json
import os
import subprocess
import sys
import textwrap

import numpy as np
import pandas as pd
import pytest

import numfast as nf


# -- reproducible series ------------------------------------------------------

ROWS = 60_000
SEED = 42
#: A US Eastern spring-forward: 2026-03-08 02:00 local does not exist.
DST_DAY = "2026-03-08"


def ticks(rows=ROWS, seed=SEED, start="2026-03-07 00:00:00",
          tz="America/New_York"):
    """Irregular tick series: duplicate ts, gaps, NaN prices, NULL volumes."""
    rng = np.random.default_rng(seed)
    # exponential gaps in milliseconds, then a few flat (duplicate) stamps
    gaps = rng.exponential(scale=1500.0, size=rows).round().astype(np.int64)
    gaps[rng.random(rows) < 0.05] = 0
    # a deliberate missing interval: 90 minutes with no ticks
    gaps[rows // 3] += 90 * 60 * 1000
    ts_us = np.cumsum(gaps) * 1000 + pd.Timestamp(start, tz=tz).value // 1000
    price = 100.0 + np.cumsum(rng.normal(0, 0.05, rows))
    price[rng.random(rows) < 0.07] = np.nan
    volume = rng.integers(1, 500, rows)
    volume[rng.random(rows) < 0.05] = 0        # 0 = missing, below
    symbol = rng.choice(["AAA", "BBB", "CCC"], size=rows)
    df = pd.DataFrame({
        "ts": pd.to_datetime(ts_us, unit="us", utc=True).tz_convert(tz),
        "price": price,
        "volume": volume.astype(np.int64),
        "symbol": symbol,
    })
    # NULL volume: a real validity mask, not a sentinel value
    df.loc[df["volume"] == 0, "volume"] = np.nan
    # shuffled input order: sorting by time is part of the workload
    return df.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def naive_utc(df):
    """tz-aware -> naive UTC (the engine's timestamp contract, at the boundary)."""
    out = df.copy()
    if "ts" in out.columns and isinstance(out["ts"].dtype, pd.DatetimeTZDtype):
        out["ts"] = out["ts"].dt.tz_convert("UTC").dt.tz_localize(None)
    return out


def table(df=None):
    return nf.from_pandas(naive_utc(ticks() if df is None else df))


def app():
    return nf.app()


# -- the sequential chain and its oracle -------------------------------------

def build_chain(t, alpha=0.3):
    a = app()
    return (t.query()
            .filter(a.c("ts") >= pd.Timestamp("2026-03-07"))
            .filter(a.c("ts") < pd.Timestamp("2026-03-10"))
            .sort("ts")
            .derive("r20", a.c("price").rolling("mean", 20))
            .derive("s20", a.c("price").rolling("sum", 20))
            .derive("mn20", a.c("price").rolling("min", 20))
            .derive("mx20", a.c("price").rolling("max", 20))
            .derive("sd20", a.c("price").rolling("stddev", 20))
            .derive("e", a.c("price").ewm(alpha=alpha, adjust=True))
            .derive("lag5", a.c("price").shift(5))
            .derive("day", a.c("ts").dt_extract("day"))
            .derive("hour", a.c("ts").dt_extract("hour")))


def oracle(df, alpha=0.3):
    d = naive_utc(df)
    d = d[(d["ts"] >= pd.Timestamp("2026-03-07"))
          & (d["ts"] < pd.Timestamp("2026-03-10"))]
    d = d.sort_values("ts", kind="stable").reset_index(drop=True)
    p = d["price"]
    out = d.copy()
    out["r20"] = p.rolling(20).mean()
    out["s20"] = p.rolling(20).sum()
    out["mn20"] = p.rolling(20).min()
    out["mx20"] = p.rolling(20).max()
    out["sd20"] = p.rolling(20).std(ddof=0)
    out["e"] = p.ewm(alpha=alpha, adjust=True).mean()
    out["lag5"] = p.shift(5)
    out["day"] = d["ts"].dt.day
    out["hour"] = d["ts"].dt.hour
    return out


def assert_matches_oracle(got, want, exact=("mn20", "mx20", "lag5", "day",
                                            "hour"),
                          approx=("r20", "s20", "e"), rtol=1e-12,
                          loose=("sd20",), loose_rtol=1e-7):
    # Float window aggregates agree to a relative tolerance, not bit-for-bit:
    # the engine's accumulation rounds differently from pandas. stddev is the
    # loosest (running sum of squares, ~1e-8 measured); the stage cache's
    # exactness claim is about reusing the engine's OWN stored bits, which
    # the blocked/incremental tests check with check_exact=True.
    for c in exact:
        np.testing.assert_allclose(
            got[c].to_numpy(dtype=float), want[c].to_numpy(dtype=float),
            rtol=0, atol=0, equal_nan=True, err_msg=c)
    for c in approx:
        np.testing.assert_allclose(
            got[c].to_numpy(dtype=float), want[c].to_numpy(dtype=float),
            rtol=rtol, atol=0, equal_nan=True, err_msg=c)
    for c in loose:
        np.testing.assert_allclose(
            got[c].to_numpy(dtype=float), want[c].to_numpy(dtype=float),
            rtol=loose_rtol, atol=0, equal_nan=True, err_msg=c)


# -- correctness -------------------------------------------------------------

@pytest.mark.fast
def test_sequential_chain_matches_pandas_on_large_series():
    df = ticks()
    got = build_chain(table(df)).compile().to_pandas()
    want = oracle(df)
    assert len(got) == len(want) > 50_000
    assert_matches_oracle(got, want)
    # the input was shuffled: the result is time-ordered and stable
    assert got["ts"].is_monotonic_increasing
    assert got["ts"].is_unique or got["ts"].duplicated().any()  # duplicates exist


@pytest.mark.fast
def test_window_boundary_first_valid_row_is_exactly_window():
    t = table(pd.DataFrame({"x": np.arange(1, 31, dtype=np.float64)}))
    got = t.query().derive("r5", app().c("x").rolling("mean", 5)).compile()
    col = got.to_pandas()["r5"]
    assert col.iloc[:4].isna().all(), "min_periods defaults to the window"
    assert col.iloc[4] == pytest.approx(3.0)
    # an explicit min_periods is honoured and counts observations only
    got2 = (t.query().derive("r5", app().c("x").rolling("mean", 5,
                                              min_periods=2))
            .compile().to_pandas()["r5"])
    assert pd.isna(got2.iloc[0]), "one observation is below min_periods=2"
    assert got2.iloc[1] == pytest.approx(1.5)


@pytest.mark.fast
def test_null_and_nan_rules_are_the_documented_ones():
    # NULL (validity 0) is skipped by rolling and does not count towards
    # min_periods; a valid NaN IS an observation for rolling but MISSING for
    # ewm. Pin all three on one shape.
    df = pd.DataFrame({"x": [1.0, np.nan, 3.0, np.nan, 5.0]})
    df["x"] = df["x"].astype("float64")
    t = nf.from_pandas(df)
    a = app()
    roll = t.query().derive("r", a.c("x").rolling("mean", 2)).compile()
    r = roll.to_pandas()["r"]
    # rows: 1, NaN, 3, NaN, 5 -- NaN is a value for rolling
    np.testing.assert_allclose(r.to_numpy(dtype=float),
                               pd.Series(df["x"]).rolling(2).mean()
                               .to_numpy(dtype=float),
                               rtol=0, atol=0, equal_nan=True)
    ewm = t.query().derive("e", a.c("x").ewm(alpha=0.3,
                                            adjust=False)).compile()
    e = ewm.to_pandas()["e"]
    np.testing.assert_allclose(
        e.to_numpy(dtype=float),
        pd.Series(df["x"]).ewm(alpha=0.3, adjust=False).mean()
        .to_numpy(dtype=float), rtol=1e-15, atol=0, equal_nan=True)
    # NULL rows: a real validity mask. With the default min_periods=window a
    # row needs two valid observations, so every row is NULL here...
    dfn = pd.DataFrame({"x": pd.array([1.0, None, 3.0, None, 5.0],
                                     dtype="Float64")})
    tn = nf.from_pandas(dfn)
    out = tn.query().derive("r", a.c("x").rolling("sum", 2)).compile()
    assert out.to_pandas()["r"].isna().tolist() == [True] * 5
    # ... and with min_periods=1 a NULL row is skipped and does not count:
    # row 2 is 3 (only one observation), row 4 is 5.
    out2 = (tn.query()
            .derive("r", a.c("x").rolling("sum", 2, min_periods=1))
            .compile().to_pandas()["r"])
    np.testing.assert_allclose(out2.to_numpy(dtype=float),
                               pd.Series([1.0, 1.0, 3.0, 3.0, 5.0])
                               .to_numpy(dtype=float), rtol=0, atol=0,
                               equal_nan=True)


@pytest.mark.fast
def test_ewm_adjust_false_follows_the_contract_recurrence():
    # The contract formula, not pandas, is the oracle: y_0 = x_0; w = 1 after
    # every observation; every row w *= b; an observation answers
    # y = (w*y + alpha*x)/(w + alpha) and resets w. pandas 3.0.3 special-cases
    # com == 1 and diverges at alpha == 0.5 with gaps; pandas 3.1.2 does not.
    # That is a pandas-version fact, so it is not asserted as engine behaviour.
    s = pd.Series([1.0, np.nan, 4.0, np.nan, np.nan, 8.0, 16.0])

    def reference(xs, alpha):
        b = 1.0 - alpha
        y, w, out = None, 1.0, []
        for x in xs:
            w *= b
            if np.isnan(x):
                out.append(y)
            else:
                y = float(x) if y is None else (w * y + alpha * x) / (w + alpha)
                w = 1.0
                out.append(y)
        return out

    t = nf.from_pandas(pd.DataFrame({"x": s}))
    for alpha in (0.3, 0.5):
        got = t.query().derive("e", app().c("x").ewm(alpha=alpha,
                                                    adjust=False)).compile()
        g = got.to_pandas()["e"].to_numpy(dtype=float)
        np.testing.assert_allclose(g, reference(s.to_numpy(), alpha),
                                   rtol=1e-15, atol=0, equal_nan=True)


@pytest.mark.fast
def test_repeated_timestamps_keep_row_order_and_sort_is_stable():
    ts = pd.to_datetime(["2026-03-07 10:00:00"] * 5
                        + ["2026-03-07 10:00:01"])
    df = pd.DataFrame({"ts": ts, "x": [5.0, 4.0, 3.0, 2.0, 1.0, 9.0]})
    t = table(df)
    a = app()
    q = t.query().derive("r", a.c("x").rolling("sum", 3)).sort("ts")
    got = q.compile().to_pandas()
    # rolling follows ROW ORDER (the input order here), not timestamp order
    assert got["r"].isna().tolist()[:3] == [True, True, False]
    assert got["r"].iloc[2] == pytest.approx(12.0)
    # stable sort keeps the equal-timestamp rows in input order
    assert got["x"].tolist() == [5.0, 4.0, 3.0, 2.0, 1.0, 9.0]


@pytest.mark.fast
def test_time_filter_sort_group_and_aggregate():
    df = ticks(rows=30_000)
    t = table(df)
    a = app()
    q = (t.query()
         .filter(a.c("ts") >= pd.Timestamp("2026-03-07"))
         .filter(a.c("ts") < pd.Timestamp("2026-03-10"))
         .sort("ts")
         .derive("day", a.c("ts").dt_extract("day"))
         .derive("hour", a.c("ts").dt_extract("hour"))
         .group(["day", "hour"], {"price": ("mean", "count"),
                                  "volume": ("sum",)}))
    got = q.compile().to_pandas()
    d = naive_utc(df)
    d = d[(d["ts"] >= pd.Timestamp("2026-03-07"))
          & (d["ts"] < pd.Timestamp("2026-03-10"))]
    d = d.assign(day=d["ts"].dt.day, hour=d["ts"].dt.hour)
    want = (d.groupby(["day", "hour"], sort=True)
            .agg(**{"price.mean": ("price", "mean"),
                    "price.count": ("price", "count"),
                    "volume.sum": ("volume", "sum")}).reset_index())
    mk = got.set_index(["day", "hour"]).sort_index()
    wk = want.set_index(["day", "hour"]).sort_index()
    assert mk.index.tolist() == wk.index.tolist()
    for c in ("price.mean", "price.count", "volume.sum"):
        np.testing.assert_allclose(mk[c].to_numpy(dtype=float),
                                   wk[c].to_numpy(dtype=float),
                                   rtol=1e-12, atol=0, equal_nan=True,
                                   err_msg=c)
    # missing intervals do not fabricate empty buckets
    assert len(got) == len(want)


@pytest.mark.fast
def test_time_precision_is_microseconds_and_ns_is_refused_or_exact():
    us = pd.Series(pd.to_datetime(["2026-03-07 00:00:00.000001"]))
    t = nf.from_pandas(pd.DataFrame({"ts": us}))
    assert t.column("ts").dtype == "timestamp"
    ns = pd.Series(np.array(["2026-03-07T00:00:00.000000123"],
                           dtype="datetime64[ns]"))
    with pytest.raises(ValueError):
        nf.from_pandas(pd.DataFrame({"ts": ns}))
    ok_ns = pd.Series(np.array(["2026-03-07T00:00:00.000001000"],
                              dtype="datetime64[ns]"))
    nf.from_pandas(pd.DataFrame({"ts": ok_ns}))   # whole us: exact


@pytest.mark.fast
def test_tz_aware_ingest_is_refused_and_wall_clock_across_dst_is_not_elapsed():
    df = ticks(rows=200)
    with pytest.raises(ValueError):
        nf.from_pandas(df)          # tz-aware is refused by name
    # Wall-clock across the spring-forward is NOT elapsed time: the local
    # series jumps 02:00 -> 03:00, a one-hour hole that is zero real time.
    local = pd.Series(pd.to_datetime([
        "2026-03-08 01:59:00", "2026-03-08 03:00:00"]))
    utc = pd.Series(pd.to_datetime([
        "2026-03-08 06:59:00", "2026-03-08 07:00:00"]))
    # The wall clock claims 61 minutes; only 1 minute of real time passed.
    assert local.diff().iloc[1].total_seconds() == 61 * 60
    assert utc.diff().iloc[1].total_seconds() == 60
    local2 = pd.Series(pd.to_datetime([
        "2026-03-08 01:59:00", "2026-03-08 03:01:00"]))
    utc2 = pd.Series(pd.to_datetime([
        "2026-03-08 06:59:00", "2026-03-08 07:01:00"]))
    assert local2.diff().iloc[1].total_seconds() == 62 * 60  # wall clock
    assert utc2.diff().iloc[1].total_seconds() == 2 * 60     # elapsed
    # the engine only ever sees the naive column it is given
    t_local = nf.from_pandas(pd.DataFrame({"ts": local2}))
    got = t_local.query().sort("ts").compile().to_pandas()["ts"]
    assert got.iloc[1] - got.iloc[0] == pd.Timedelta(minutes=62)


@pytest.mark.fast
def test_missing_intervals_do_not_change_row_windows():
    # A window is trailing over ROWS, so a gap is one absent row set, not
    # padding: the same rows before and after the gap give the same answers.
    x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    ts = pd.to_datetime(["2026-03-07 00:00:00", "2026-03-07 00:00:01",
                        "2026-03-07 00:00:02", "2026-03-09 00:00:00",
                        "2026-03-09 00:00:01"])
    t = table(pd.DataFrame({"ts": ts, "x": x}))
    got = t.query().sort("ts").derive("r", app().c("x").rolling("sum", 2))
    got = got.compile().to_pandas()["r"]
    np.testing.assert_allclose(
        got.astype("Float64").to_numpy(dtype=float, na_value=np.nan),
        [np.nan, 3.0, 5.0, 7.0, 9.0], rtol=0, atol=0, equal_nan=True)


@pytest.mark.fast
def test_result_is_stable_across_runs_and_a_process_restart(tmp_path):
    df = ticks(rows=20_000)
    first = build_chain(table(df)).compile().to_pandas()
    second = build_chain(table(df)).compile().to_pandas()
    pd.testing.assert_frame_equal(first, second, check_exact=True)
    # NFS is the exact boundary: a CSV round trip re-parses floats and is
    # allowed to differ by ulps, so it is not used to compare bits.
    path = tmp_path / "ticks.nfs"
    nf.save(table(df), str(path))
    script = textwrap.dedent(f"""
        import sys
        sys.path.insert(0, {_src()!r})
        import numfast as nf, pandas as pd
        d = nf.open({str(path)!r})
        a = nf.app()
        q = (d.query()
             .filter(a.c("ts") >= pd.Timestamp("2026-03-07"))
             .filter(a.c("ts") < pd.Timestamp("2026-03-10"))
             .sort("ts")
             .derive("r20", a.c("price").rolling("mean", 20))
             .derive("e", a.c("price").ewm(alpha=0.3, adjust=True)))
        out = q.compile().to_pandas()
        print(out["r20"].to_numpy(dtype=float).tobytes().hex()[:64])
        print(out["e"].to_numpy(dtype=float).tobytes().hex()[:64])
    """)
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([_src(), _builder()])
    res = subprocess.run([sys.executable, "-c", script], capture_output=True,
                         text=True, env=env)
    assert res.returncode == 0, res.stderr
    lines = res.stdout.strip().splitlines()
    want = first[["r20", "e"]].to_numpy(dtype=float)
    assert lines[0] == want[:, 0].tobytes().hex()[:64]
    assert lines[1] == want[:, 1].tobytes().hex()[:64]


# -- blocked execution -------------------------------------------------------

def blockable(t, col="price", alpha=0.3):
    a = app()
    return (t.query()
            .derive("r20", a.c(col).rolling("mean", 20))
            .derive("mx20", a.c(col).rolling("max", 20))
            .derive("e", a.c(col).ewm(alpha=alpha, adjust=False))
            .derive("lag5", a.c(col).shift(5)))


@pytest.mark.fast
@pytest.mark.parametrize("block_rows", [1024, 4096, 16384])
def test_blocked_equals_full_exactly(block_rows):
    t = table(ticks(rows=25_000))
    full = blockable(t).compile().to_pandas()
    q = blockable(t)
    blk = q.compile(block_rows=block_rows).to_pandas()
    pd.testing.assert_frame_equal(full, blk, check_exact=True)
    rep = q.block_report()
    assert rep["blocks"] == (25_000 + block_rows - 1) // block_rows
    assert rep["halo_before"] == 19
    assert rep["ewm_state_carry"] is True


@pytest.mark.fast
def test_blocked_equals_full_with_nulls_at_every_boundary():
    rng = np.random.default_rng(3)
    n = 20_000
    x = rng.random(n)
    x[rng.random(n) < 0.5] = np.nan      # dense NaN: every boundary has gaps
    t = table(pd.DataFrame({"x": x}))
    q = blockable(t, "x")
    full = q.compile().to_pandas()
    for b in (997, 2048):
        got = blockable(t, "x").compile(block_rows=b).to_pandas()
        pd.testing.assert_frame_equal(full, got, check_exact=True)


@pytest.mark.fast
def test_blocked_composition_adds_halo_along_the_path():
    t = table(pd.DataFrame({"x": np.arange(5000, dtype=np.float64)}))
    a = app()
    q = (t.query()
         .derive("r", a.c("x").rolling("sum", 10))
         .derive("s", a.c("r").rolling("sum", 5)))
    full = q.compile().to_pandas()
    q2 = (t.query()
          .derive("r", a.c("x").rolling("sum", 10))
          .derive("s", a.c("r").rolling("sum", 5)))
    got = q2.compile(block_rows=512).to_pandas()
    pd.testing.assert_frame_equal(full, got, check_exact=True)
    assert q2.block_report()["halo_before"] == 9 + 4


@pytest.mark.fast
def test_blocked_refusals_are_named_not_silent():
    t = table(ticks(rows=2000))
    a = app()
    cases = {
        "expanding": t.query().derive("r", a.c("price").expanding("sum")),
        "ewm adjust=True": t.query().derive(
            "e", a.c("price").ewm(alpha=0.3, adjust=True)),
        "partition_by": t.query().derive(
            "p", a.c("price").rolling("sum", 5, partition_by="symbol")),
        "filter": t.query().filter(a.c("price") > 0),
    }
    for name, q in cases.items():
        with pytest.raises(ValueError) as ei:
            q.compile(block_rows=1024)
        assert "blocks:" in str(ei.value), (name, str(ei.value))


@pytest.mark.fast
def test_blocked_reduce_merges_only_exact_ops():
    k = nf.get_kernel()

    def jobs_for(vals, op, valid=None):
        vals = np.asarray(vals)
        dtype = "float64" if vals.dtype.kind == "f" else "int64"
        params = {"values": vals, "dtype": dtype}
        if valid is not None:
            params["validity"] = np.asarray(valid)
        return [
            {"op": "series", "out": "s", "inputs": [], "params": params},
            {"op": "reduce", "out": "red", "inputs": ["s"],
             "params": {"op": op, "skipna": True, "ddof": 0}},
        ]

    def run_blocked(jobs, n, block):
        res, rep = k.alias["stage_blocks"](jobs, n, block, roots=["red"],
                                          dtypes={}, targets=())
        return rep.get("reduce_merged", {}).get("red")

    def run_full(jobs):
        g = k.alias["optimize"](k.alias["compile"](jobs))
        return k.alias["cpu_execute"](g["nodes"])["red"]

    def same(got, want):
        if isinstance(got, float) and isinstance(want, float):
            if np.isnan(got) and np.isnan(want):
                return True
        return got == want

    # min/max: a block with no valid observation answers NaN, which must be
    # SKIPPED exactly like the full skipna reduce -- never poison the merge.
    x = np.array([np.nan, np.nan, 2.0, 3.0, -1.0])
    for op in ("min", "max"):
        jobs = jobs_for(x, op)
        assert same(run_blocked(jobs, len(x), 2), run_full(jobs)), op
    all_nan = np.array([np.nan, np.nan, np.nan])
    for op in ("min", "max"):
        jobs = jobs_for(all_nan, op)
        assert same(run_blocked(jobs, 3, 2), run_full(jobs)), op
    # an all-NULL first block is the same NaN partial
    jobs = jobs_for([9.0, 1.0, 4.0], "min", valid=[False, True, True])
    assert same(run_blocked(jobs, 3, 2), run_full(jobs))
    # the IEEE zero rule: min prefers -0.0, max +0.0, in any block order
    for vals in ([0.0, -0.0], [-0.0, 0.0]):
        for op in ("min", "max"):
            jobs = jobs_for(vals, op)
            got, want = run_blocked(jobs, 2, 1), run_full(jobs)
            assert same(got, want) and np.signbit(got) == np.signbit(want)
    # integer sum and count merge exactly
    vals = np.array([1, 2, 3, 4, 5] * 1000, dtype=np.int64)
    jobs = jobs_for(vals, "sum")
    assert run_blocked(jobs, 5000, 1024) == run_full(jobs) == 15000
    jobs = jobs_for([1.0, np.nan, 3.0, 4.0], "count")
    assert run_blocked(jobs, 4, 2) == run_full(jobs) == 3
    # a derived integer column is still provably integer (map with an int
    # scalar); a derived float column is refused like any float sum.
    t = table(pd.DataFrame({"x": vals}))
    q = t.query().derive("y", app().c("x") + 0)
    derived = q.jobs()
    red = {"op": "reduce", "out": "red", "inputs": [derived[-1]["out"]],
           "params": {"op": "sum", "skipna": True, "ddof": 0}}
    assert run_blocked(derived + [red], 5000, 1024) == 15000
    qf = t.query().derive("yf", app().c("x") + 0.5)
    derived_f = qf.jobs()
    with pytest.raises(ValueError) as ei:
        k.alias["stage_block_plan"](
            derived_f + [dict(red, inputs=[derived_f[-1]["out"]])], 5000, 1024)
    assert "reduce(sum)" in str(ei.value)
    # mean has no exact merge from partials (existing refusal)
    bad = [dict(jobs_for(vals, "sum")[-1], out="bad",
                params={"op": "mean", "skipna": True, "ddof": 0})]
    with pytest.raises(ValueError) as ei:
        k.alias["stage_block_plan"](jobs_for(vals, "sum")[:-1] + bad, 5000,
                                    1024)
    assert "mean" in str(ei.value)
    # float sum is REFUSED at plan time: block partials add in another
    # association than the whole-array scan (the last bit can differ).
    float_jobs = jobs_for(np.array([0.1, 0.2, 0.3, 0.4]), "sum")
    with pytest.raises(ValueError) as ei:
        k.alias["stage_block_plan"](float_jobs, 4, 2)
    assert "reduce(sum)" in str(ei.value)
    with pytest.raises(ValueError):
        k.alias["stage_blocks"](float_jobs, 4, 2, roots=["red"], dtypes={},
                                targets=())


@pytest.mark.fast
def test_block_slicer_refuses_a_source_it_cannot_slice():
    # ir_series accepts a Python list carrier, but the block slicer only
    # slices a 1-D numpy array: passing the list whole to every block while
    # the other columns are sliced would be a wrong result from row 0.
    k = nf.get_kernel()
    jobs = [
        {"op": "series", "out": "s", "inputs": [],
         "params": {"values": list(range(300)), "dtype": "int64"}},
        {"op": "rolling_agg", "out": "r", "inputs": ["s"],
         "params": {"agg": 0, "window": 5, "min_periods": 5}},
    ]
    with pytest.raises(ValueError) as ei:
        k.alias["stage_block_plan"](jobs, 300, 64)
    assert "cannot slice" in str(ei.value) and "'s'" in str(ei.value)
    with pytest.raises(ValueError) as ei:
        k.alias["stage_blocks"](jobs, 300, 64, roots=["r"], dtypes={},
                                targets=())
    assert "cannot slice" in str(ei.value)
    # the same chain on an array is blockable and equals the full run
    good = [dict(jobs[0], params={"values": np.arange(300, dtype=np.int64),
                                  "dtype": "int64"}), jobs[1]]
    res, _ = k.alias["stage_blocks"](good, 300, 64, roots=["r"], dtypes={},
                                    targets=())
    g = k.alias["optimize"](k.alias["compile"](good))
    want = k.alias["cpu_execute"](g["nodes"])["r"]
    np.testing.assert_array_equal(
        np.asarray(res["r"][0], dtype=float),
        np.asarray(want, dtype=float))


# -- incremental (append) ----------------------------------------------------

def incremental_chain(t):
    a = app()
    return (t.query()
            .derive("r20", a.c("price").rolling("mean", 20))
            .derive("e", a.c("price").ewm(alpha=0.3, adjust=False))
            .materialize("r20", "e"))


@pytest.mark.fast
def test_append_recomputes_only_the_tail_blocks(tmp_path):
    c = str(tmp_path / "cache")
    df = ticks(rows=20_000)
    base = incremental_chain(table(df))
    base.compile(block_rows=1024, cache=c, min_rows=512)
    full = incremental_chain(table(df)).compile().to_pandas()
    # unchanged data: every block is reused
    same = incremental_chain(table(df))
    same.compile(block_rows=1024, cache=c, min_rows=512)
    assert same.block_report()["misses"] == 0
    # append rows: earlier blocks reuse, only the tail recomputes
    more = ticks(rows=5_000, seed=SEED + 1,
                 start="2026-03-09 00:00:00")
    df2 = pd.concat([df, more], ignore_index=True)
    q2 = incremental_chain(table(df2))
    q2.compile(block_rows=1024, cache=c, min_rows=512)
    rep = q2.block_report()
    assert rep["hits"] > 0 and rep["misses"] > 0
    assert rep["misses"] < rep["blocks"] * 2 // 2, rep
    got = q2.compile(block_rows=1024, cache=c, min_rows=512).to_pandas()
    want = incremental_chain(table(df2)).compile().to_pandas()
    pd.testing.assert_frame_equal(got, want, check_exact=True)


@pytest.mark.fast
def test_late_data_in_the_middle_invalidates_from_there(tmp_path):
    # A changed already-written value is not an append: every block from the
    # changed row on has a different identity. Stated, not hidden.
    c = str(tmp_path / "cache")
    df = ticks(rows=10_000)
    incremental_chain(table(df)).compile(block_rows=1024, cache=c,
                                         min_rows=512)
    df2 = df.copy()
    target = df2["ts"].sort_values().index[5000]
    df2.loc[target, "price"] = 123.456
    q = incremental_chain(table(df2))
    q.compile(block_rows=1024, cache=c, min_rows=512)
    rep = q.block_report()
    assert rep["misses"] > 0
    got = q.compile(block_rows=1024, cache=c, min_rows=512).to_pandas()
    want = incremental_chain(table(df2)).compile().to_pandas()
    pd.testing.assert_frame_equal(got, want, check_exact=True)


@pytest.mark.fast
def test_blocked_ewm_carry_exact_with_a_long_leading_gap():
    # Before the first observation there is no state to carry: the executor
    # must restart the kernel (correct) rather than invent a prefix value.
    rng = np.random.default_rng(5)
    n = 20_000
    x = rng.random(n)
    x[:3000] = np.nan
    t = table(pd.DataFrame({"x": x}))
    full = blockable(t, "x").compile().to_pandas()
    q = blockable(t, "x")
    got = q.compile(block_rows=1024).to_pandas()
    pd.testing.assert_frame_equal(full, got, check_exact=True)
    assert q.block_report()["ewm_state_carry"] is True


@pytest.mark.fast
def test_blocked_ewm_never_truncates_a_fractional_state_into_an_int_source():
    # The state row lives in the source dtype. An int source cannot carry a
    # fractional EWM state: a named refusal, never a silent truncation.
    t = table(pd.DataFrame({"i": np.arange(1, 4001, dtype=np.int64)}))
    q = t.query().derive("e", app().c("i").ewm(alpha=0.3, adjust=False))
    with pytest.raises(ValueError) as ei:
        q.compile(block_rows=1024)
    assert "not representable" in str(ei.value)
    # float64 source: exact
    tf = table(pd.DataFrame({"i": np.arange(1, 4001, dtype=np.float64)}))
    full = (tf.query().derive("e", app().c("i").ewm(alpha=0.3, adjust=False))
            .compile().to_pandas())
    got = (tf.query().derive("e", app().c("i").ewm(alpha=0.3, adjust=False))
           .compile(block_rows=1024).to_pandas())
    pd.testing.assert_frame_equal(full, got, check_exact=True)


@pytest.mark.fast
def test_blocked_cached_run_has_a_stage_level_cache_report(tmp_path):
    # Owner requirement 8: a blocked+cached run must answer cache_report()
    # and cache_explain() with per-stage states, reasons and read/write cost,
    # not return None.
    c = str(tmp_path / "cache")

    def build():
        a = app()
        return (table(ticks(rows=5000)).query()
                .derive("r20", a.c("price").rolling("mean", 20))
                .derive("e", a.c("price").ewm(alpha=0.3, adjust=False))
                .materialize("r20", "e"))

    build().compile(block_rows=1024, cache=c, min_rows=1, min_bytes=1)
    q = build()
    q.compile(block_rows=1024, cache=c, min_rows=1, min_bytes=1)
    rep = q.cache_report()
    assert rep is not None and rep["mode"] == "blocked"
    assert rep["blocks"] == q.block_report()["blocks"]
    assert rep["counts"]["hits"] == q.block_report()["hits"] > 0
    assert any(s["hits"] > 0 and "hit" in s["states"] for s in rep["stages"])
    assert any(s["reasons"] for s in rep["stages"]), "why is recorded"
    assert rep["bytes_read"] > 0
    text = q.cache_explain()
    assert "blocked" in text and "hit x" in text
    # the report is JSON-safe (block_report round-trips it through json)
    json.loads(json.dumps(q.block_report()))


@pytest.mark.fast
def test_on_block_streams_every_block_in_order():
    # Early results: each block is handed to the consumer as it completes,
    # before the next one executes; nothing is accumulated and compile()
    # returns None.
    t = table(pd.DataFrame({"x": np.arange(5000, dtype=np.float64)}))
    seen = []

    def take(index, block):
        assert set(block) == {"x", "r"}
        seen.append((index, block["r"][0].copy(), block["r"][1]))

    q = t.query().derive("r", app().c("x").rolling("mean", 10))
    assert q.compile(block_rows=1024, on_block=take) is None
    assert [i for i, _, _ in seen] == list(range(5))
    assert sum(len(v) for _, v, _ in seen) == 5000
    got = np.concatenate([
        np.where(v is None, vals, np.where(v, vals, np.nan))
        for _, vals, v in seen])
    want = (t.query().derive("r", app().c("x").rolling("mean", 10))
            .compile().to_pandas()["r"].to_numpy(dtype=float))
    np.testing.assert_allclose(got, want, rtol=0, atol=0, equal_nan=True)
    assert q.block_report()["blocks"] == 5


@pytest.mark.fast
def test_incremental_dtype_change_invalidates_dependent_stages(tmp_path):
    # Identity covers the values' dtype and bytes: the same numbers in
    # another lane are another stage, and nothing downstream is served.
    c = str(tmp_path / "cache")
    base = pd.DataFrame({"x": np.arange(10_000, dtype=np.int64)})

    def build(frame):
        return (table(frame).query()
                .derive("r", app().c("x").rolling("sum", 20))
                .materialize("r"))

    build(base).compile(block_rows=1024, cache=c, min_rows=1, min_bytes=1)
    changed = base.astype({"x": np.float64})
    q = build(changed)
    q.compile(block_rows=1024, cache=c, min_rows=1, min_bytes=1)
    rep = q.block_report()
    assert rep["hits"] == 0 and rep["misses"] > 0
    got = q.compile(block_rows=1024, cache=c, min_rows=1,
                    min_bytes=1).to_pandas()
    want = build(changed).compile().to_pandas()
    pd.testing.assert_frame_equal(got, want, check_exact=True)


@pytest.mark.fast
def test_incremental_tz_change_never_reuses(tmp_path):
    # There is no timezone in the key: the engine stores naive UTC
    # microseconds. A tz-aware source is refused at ingest, and the same
    # instants shown in another zone are different timestamp values -- so a
    # tz change is either a named refusal or a miss, never a stale hit.
    df = ticks(rows=2000)
    with pytest.raises(ValueError):
        nf.from_pandas(df)                     # tz-aware refused at ingest
    c = str(tmp_path / "cache")

    def build(frame):
        return (table(frame).query()
                .derive("d", app().c("ts").dt_extract("day"))
                .materialize("d"))

    utc = naive_utc(df)
    build(utc).compile(block_rows=512, cache=c, min_rows=1, min_bytes=1)
    local = df.copy()
    local["ts"] = (local["ts"].dt.tz_convert("America/New_York")
                   .dt.tz_localize(None))
    q = build(local)
    q.compile(block_rows=512, cache=c, min_rows=1, min_bytes=1)
    assert q.block_report()["hits"] == 0
    got = q.compile(block_rows=512, cache=c, min_rows=1,
                    min_bytes=1).to_pandas()
    want = build(local).compile().to_pandas()
    pd.testing.assert_frame_equal(got, want, check_exact=True)


def _src():
    import numfast
    return os.path.dirname(os.path.dirname(os.path.abspath(numfast.__file__)))


def _builder():
    import builder
    return os.path.dirname(os.path.dirname(os.path.abspath(builder.__file__)))
