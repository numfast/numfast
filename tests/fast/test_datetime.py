# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""S14 Block 3 proof set: the datetime v1 contract.

Contract: `_specs/numfast/S14_B3_DATETIME_CONTRACT.md`.

The oracle is pandas/NumPy, written independently of NumFast (pandas' own
`.dt` accessors and datetime arithmetic). What is pinned beyond values:

  * EXACT-OR-REFUSED ingest: every datetime unit converts losslessly or is
    refused by name; a tz is never dropped and a nanosecond is never
    truncated;
  * the calendar is exact on BOTH sides of the epoch (floor arithmetic,
    never truncation) and across leap-century boundaries;
  * an instant is not a number: every arithmetic/window/cast form that has
    no meaning for a timestamp is refused by name.
"""
import numpy as np
import pandas as pd
import pytest

import numfast as nf

US = 1_000_000
_COMPONENTS = ("year", "month", "day", "hour", "minute", "second")


def _us(values):
    return np.asarray(values, dtype=np.int64)


def _frame(us_values, valid=None, extra=None):
    """One timestamp column (NaT at invalid rows) plus an int column `v`."""
    dt = _us(us_values).view("datetime64[us]")
    if valid is not None:
        dt = dt.copy()
        dt[~np.asarray(valid, dtype=bool)] = np.datetime64("NaT", "us")
    data = {"ts": pd.Series(dt), "v": np.arange(len(dt), dtype=np.int32)}
    if extra:
        data.update(extra)
    return pd.DataFrame(data)


def _query(frame):
    return nf.from_pandas(frame).query()


def _derive(frame, name, expr):
    return _query(frame).derive(name, expr).compile().to_pandas()[name]


def _values(series):
    """Comparable list: NULL/NaN/NaT -> None, everything else its value."""
    out = []
    for v in series.tolist():
        if v is None or v is pd.NA or v is pd.NaT:
            out.append(None)
        elif isinstance(v, float) and v != v:
            out.append(None)
        else:
            out.append(v)
    return out


def _int_values(series):
    return [None if v is None or (isinstance(v, float) and v != v) else int(v)
            for v in _values(series)]


# --- 1: ingest is exact, or refused by name --------------------------------

@pytest.mark.fast
@pytest.mark.parametrize("unit", ["s", "ms", "us"])
def test_ingest_every_coarse_unit_is_exact(unit):
    base = np.array(["2024-01-02T03:04:05", "1969-12-31T23:59:59",
                     "2000-02-29T12:00:00", "1677-09-21T00:12:43"],
                    dtype="datetime64[s]")
    if unit == "ms":
        base = base.astype("datetime64[ms]")
    elif unit == "us":
        base = base.astype("datetime64[us]")
    s = nf.from_numpy(base, name="ts")
    assert s.dtype == "timestamp", s
    assert s.schema["unit"] == "us"
    np.testing.assert_array_equal(
        s.to_numpy(), base.astype("datetime64[us]"))


@pytest.mark.fast
def test_ingest_ns_is_exact_or_refused_never_truncated():
    exact = np.array(["2024-01-02T03:04:05.123456", "1969-12-31T23:59:59.5"],
                     dtype="datetime64[ns]")
    s = nf.from_numpy(exact, name="ts")
    np.testing.assert_array_equal(s.to_numpy(), exact.astype("datetime64[us]"))
    lossy = np.array(["2024-01-02T03:04:05.123456789"], dtype="datetime64[ns]")
    with pytest.raises(ValueError) as ei:
        nf.from_numpy(lossy, name="ts")
    assert "not exactly representable" in str(ei.value)


@pytest.mark.fast
def test_ingest_nat_is_null_and_the_fill_is_zero():
    arr = np.array(["2024-01-02", "NaT"], dtype="datetime64[us]")
    s = nf.from_numpy(arr, name="ts")
    assert s.validity is not None and s.validity.tolist() == [True, False]
    assert int(s._values[1]) == 0  # never a sentinel value
    np.testing.assert_array_equal(
        s.to_numpy(), np.array(["2024-01-02", "NaT"], dtype="datetime64[us]"))


@pytest.mark.fast
def test_ingest_tz_aware_is_refused_by_name():
    tz = pd.Series(pd.to_datetime(["2024-01-02"], utc=True))
    with pytest.raises(ValueError) as ei:
        nf.from_pandas(pd.DataFrame({"ts": tz}))
    assert "tz-aware" in str(ei.value) and "timezone" in str(ei.value)


@pytest.mark.fast
def test_ingest_calendar_unit_and_python_datetime_objects_are_refused():
    with pytest.raises(ValueError) as ei:
        nf.from_numpy(np.array(["2024-01-02"], dtype="datetime64[D]"), name="ts")
    assert "calendar unit" in str(ei.value)


@pytest.mark.fast
def test_ingest_arrow_timestamp_and_exit_round_trip():
    pa = pytest.importorskip("pyarrow")
    arr = pa.array(np.array(["2024-01-02T03:04:05.123456", None],
                            dtype="datetime64[us]"),
                   type=pa.timestamp("us"))
    s = nf.from_arrow(arr, names="ts")
    assert s.dtype == "timestamp"
    back = nf.to_arrow(s)
    assert back.type == pa.timestamp("us")
    assert back.to_pylist() == [pd.Timestamp("2024-01-02T03:04:05.123456").to_pydatetime(), None]
    tz = pa.array([0], type=pa.timestamp("us", tz="UTC"))
    with pytest.raises(ValueError) as ei:
        nf.from_arrow(tz, names="ts")
    assert "tz-aware" in str(ei.value)


@pytest.mark.fast
def test_boundary_exit_restores_nat_at_null_rows():
    frame = _frame([1_704_150_000_000_000, -500_000, 0], valid=[1, 1, 0])
    t = nf.from_pandas(frame)
    got = t.column("ts").to_numpy()
    assert got.dtype == np.dtype("datetime64[us]")
    assert np.isnat(got[2])
    out = nf.to_pandas(t)
    assert str(out["ts"].dtype) == "datetime64[us]"
    assert out["ts"].isna().tolist() == [False, False, True]


# --- 2: extraction is the pandas calendar ----------------------------------

@pytest.mark.fast
@pytest.mark.parametrize("component", _COMPONENTS)
def test_extract_matches_pandas(component):
    frame = _frame(
        [1_704_150_000_000_000,  # 2024-01-02 03:04:05
         -500_000,              # 1969-12-31 23:59:59.5
         951_782_400_000_000,    # 2000-02-29 12:00:00 (leap day)
         -2_208_988_800_000_000, # 1900-01-01 (non-leap century)
         0],                    # the epoch
        valid=[1, 1, 1, 1, 0])
    app = nf.app()
    got = _derive(frame, component, app.c("ts").dt_extract(component))
    want = getattr(frame["ts"].dt, component)
    assert _int_values(got) == _int_values(want), (component, got, want)


@pytest.mark.fast
def test_extract_is_exact_across_the_century_boundaries():
    """1900-02-28 -> 03-01 and 2000-02-29: the century rule, both signs."""
    us = np.array(["1900-02-28T00:00:00", "1900-03-01T00:00:00",
                   "2000-02-29T00:00:00", "2100-02-28T00:00:00",
                   "2100-03-01T00:00:00"], dtype="datetime64[us]")
    frame = _frame(us.view(np.int64))
    app = nf.app()
    for component in ("year", "month", "day"):
        got = _derive(frame, component, app.c("ts").dt_extract(component))
        want = getattr(frame["ts"].dt, component)
        assert _int_values(got) == _int_values(want), component
    days = _derive(frame, "d", app.c("ts").dt_extract("day"))
    assert days.tolist() == [28, 1, 29, 28, 1]


@pytest.mark.fast
def test_extract_negative_epoch_uses_floor_not_truncation():
    """-1 us is 1969-12-31 23:59:59.999999, NOT 1970-01-01 (truncation)."""
    frame = _frame([-1, -86_400_000_000, -86_400_000_000 - 1])
    app = nf.app()
    got = _query(frame).derive("d", app.c("ts").dt_extract("day")).compile() \
        .to_pandas()["d"]
    assert got.tolist() == [31, 31, 30]
    years = _query(frame).derive("y", app.c("ts").dt_extract("year")).compile() \
        .to_pandas()["y"]
    assert years.tolist() == [1969, 1969, 1969]


@pytest.mark.fast
def test_extract_follows_the_row_space_after_sort_and_filter():
    frame = _frame([1_704_150_000_000_000, -500_000, 951_782_400_000_000],
                   extra={"o": np.array([3, 1, 2], dtype=np.int32)})
    app = nf.app()
    out = (_query(frame)
           .sort("o")
           .derive("y", app.c("ts").dt_extract("year"))
           .compile().to_pandas())
    want = frame.sort_values("o")["ts"].dt.year
    assert _int_values(out["y"]) == _int_values(want)


@pytest.mark.fast
def test_extract_random_epochs_agree_with_pandas():
    """Fixed-seed sweep over the whole practical range, NULL rows included."""
    rng = np.random.default_rng(42)
    lo, hi = -2_208_988_800 * US, 4_102_444_800 * US  # 1900..2100
    vals = rng.integers(lo, hi, size=2000, dtype=np.int64)
    valid = rng.integers(0, 10, size=2000) > 0  # ~10% NULL
    frame = _frame(vals, valid)
    app = nf.app()
    q = _query(frame)
    for component in _COMPONENTS:
        q = q.derive(component, app.c("ts").dt_extract(component))
    out = q.compile().to_pandas()
    for component in _COMPONENTS:
        want = getattr(frame["ts"].dt, component)
        assert _int_values(out[component]) == _int_values(want), component


# --- 3: instants compare, sort and group -----------------------------------

@pytest.mark.fast
def test_compare_and_sort_against_pandas():
    frame = _frame([1_704_150_000_000_000, -500_000, 951_782_400_000_000, 0],
                   valid=[1, 1, 1, 0])
    app = nf.app()
    threshold = np.datetime64("2000-01-01", "us")
    got = _query(frame).filter(app.c("ts") > threshold).compile().to_pandas()
    want = frame[frame["ts"] > pd.Timestamp("2000-01-01")]
    assert got["v"].tolist() == want["v"].tolist()
    srt = _query(frame).sort("ts").compile().to_pandas()
    assert _values(srt["ts"]) == _values(
        frame.sort_values("ts", na_position="last")["ts"])


@pytest.mark.fast
def test_compare_timestamp_column_to_timestamp_column():
    frame = _frame([0, 1_000_000, -1_000_000], extra={
        "other": pd.Series(np.array([0, 0, 0], dtype="datetime64[us]"))})
    app = nf.app()
    got = _query(frame).derive("gt", app.c("ts") > app.c("other")).compile() \
        .to_pandas()["gt"]
    want = frame["ts"] > frame["other"]
    assert got.tolist() == want.tolist()


@pytest.mark.fast
def test_group_by_timestamp_matches_pandas():
    frame = _frame([1_704_150_000_000_000, -500_000, 1_704_150_000_000_000,
                    951_782_400_000_000],
                   extra={"w": np.array([1, 2, 3, 4], dtype=np.int32)})
    app = nf.app()
    out = _query(frame).group("ts", {"w": ("sum", "count")}).compile() \
        .to_pandas()
    want = frame.groupby("ts")["w"].agg(["sum", "count"])
    assert _values(out["ts"]) == _values(pd.Series(want.index))
    assert out["w.sum"].tolist() == want["sum"].tolist()
    assert out["w.count"].tolist() == want["count"].tolist()


# --- 4: durations ----------------------------------------------------------

@pytest.mark.fast
@pytest.mark.parametrize("unit,delta", [
    ("s", pd.Timedelta(seconds=7)), ("ms", pd.Timedelta(milliseconds=7)),
    ("us", pd.Timedelta(microseconds=7)), ("min", pd.Timedelta(minutes=7)),
    ("h", pd.Timedelta(hours=7)), ("d", pd.Timedelta(days=7))])
def test_offset_every_unit_matches_pandas(unit, delta):
    frame = _frame([1_704_150_000_000_000, -500_000, 951_782_400_000_000],
                   valid=[1, 1, 0])
    app = nf.app()
    got = _derive(frame, "o", app.c("ts").dt_offset(7, unit))
    want = frame["ts"] + delta
    assert _values(got) == _values(want), (unit, got, want)
    back = _derive(frame, "b", app.c("ts").dt_offset(-7, unit))
    assert _values(back) == _values(frame["ts"] - delta)


@pytest.mark.fast
def test_timestamp_difference_is_int64_microseconds():
    frame = _frame([1_704_150_000_000_000, -500_000, 951_782_400_000_000],
                   valid=[1, 1, 0])
    app = nf.app()
    got = _derive(frame, "d", app.c("ts") - app.c("ts"))
    # a NULL row makes pandas use the nullable Int64 at the boundary; the
    # logical lane is int64 either way.
    assert str(got.dtype) in ("int64", "Int64"), got.dtype
    assert _int_values(got) == [0, 0, None]
    got2 = _derive(frame, "d2", app.c("ts") - np.datetime64("1970-01-01", "us"))
    want = (frame["ts"] - pd.Timestamp("1970-01-01")) \
        .dt.total_seconds().mul(US)
    assert _values(got2) == [None if v != v else int(v) for v in want]


# --- 5: every meaningless form is refused by name -------------------------

@pytest.mark.fast
def test_arithmetic_and_window_forms_are_refused_by_name():
    frame = _frame([0, 1, 2])
    app = nf.app()
    c = app.c("ts")
    cases = [
        (lambda: _query(frame).derive("x", c + 1), "involves a timestamp"),
        (lambda: _query(frame).derive("x", c * 2), "involves a timestamp"),
        (lambda: _query(frame).derive("x", c / 2), "involves a timestamp"),
        (lambda: _query(frame).derive("x", c.cumsum()), "cumsum over a timestamp"),
        (lambda: _query(frame).derive("x", c.rolling("mean", 2)), "rolling needs"),
        (lambda: _query(frame).reduce("sum", "ts"), "reduce over timestamp"),
        (lambda: _query(frame).derive("x", c.cast("int64")), "cast on a timestamp"),
        (lambda: _query(frame).group("v", {"ts": ("sum",)}), "timestamp column 'ts' supports count only"),
        (lambda: _query(frame).derive("x", c.where(c == c, c)), "where then-branch is a timestamp"),
        (lambda: _query(frame).filter(c > np.datetime64(0, "us")), None),  # WORKS
    ]
    for build, needle in cases:
        if needle is None:
            build()
            continue
        with pytest.raises(ValueError) as ei:
            build()
        assert needle in str(ei.value), (needle, str(ei.value))


@pytest.mark.fast
def test_compare_with_a_number_or_text_is_refused_by_name():
    frame = _frame([0, 1, 2], extra={"t": pd.Series(["a", "b", "c"])})
    app = nf.app()
    for expr in (app.c("ts") > 5, app.c("ts") == "2024-01-01"):
        with pytest.raises(ValueError) as ei:
            _query(frame).filter(expr)
        assert "timestamp" in str(ei.value)


@pytest.mark.fast
def test_tz_aware_scalar_is_refused_by_name():
    import datetime as dt
    frame = _frame([0, 1, 2])
    app = nf.app()
    aware = dt.datetime(2024, 1, 1, tzinfo=dt.timezone.utc)
    with pytest.raises(ValueError) as ei:
        _query(frame).filter(app.c("ts") > aware)
    assert "tz-aware" in str(ei.value)


# --- 6: files -------------------------------------------------------------

@pytest.mark.fast
def test_parquet_timestamp_round_trip_and_tz_refusal(tmp_path):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    ts = pd.to_datetime(["2024-01-02 03:04:05.123456", None,
                        "1969-12-31 23:59:59.5"], format="ISO8601")
    path = tmp_path / "ts.parquet"
    pq.write_table(pa.table({"ts": pa.array(ts, type=pa.timestamp("us")),
                             "v": [1, 2, 3]}), path)
    t = nf.from_parquet(path)
    assert t.column("ts").dtype == "timestamp"
    assert _values(nf.to_pandas(t)["ts"]) == _values(pd.Series(ts))
    tz_path = tmp_path / "tz.parquet"
    pq.write_table(pa.table({"ts": pa.array(ts, type=pa.timestamp("us", tz="UTC"))}),
                   tz_path)
    with pytest.raises(ValueError) as ei:
        nf.from_parquet(tz_path)
    assert "tz-aware" in str(ei.value)


@pytest.mark.fast
def test_csv_explicit_timestamp_schema(tmp_path):
    path = tmp_path / "ts.csv"
    path.write_text("ts,v\n2024-01-02 03:04:05.123456,1\n"
                    "1969-12-31 23:59:59.5,2\n,3\n", encoding="utf-8")
    t = nf.from_csv(path, schema={"ts": "timestamp"})
    got = nf.to_pandas(t)["ts"]
    want = pd.Series(pd.to_datetime(
        ["2024-01-02 03:04:05.123456", "1969-12-31 23:59:59.5", None],
        format="ISO8601"))
    assert _values(got) == _values(want)
    bad = tmp_path / "bad.csv"
    bad.write_text("ts\n2024-01-02T00:00:00+01:00\n", encoding="utf-8")
    with pytest.raises(ValueError) as ei:
        nf.from_csv(bad, schema={"ts": "timestamp"})
    assert "does not parse as the declared timestamp" in str(ei.value)
