# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""S25 shared helpers: 20 reproducible dataset profiles + measurement plumbing.

Every dataset is a plain column-record table (the shape the ColumnarIO
readers return) built from a fixed seed, so a profile is reproducible on any
machine. The 20 profiles cover the cases the task names: narrow/wide numeric
ranges, low/high cardinality TEXT (both carriers), repetitive data,
timestamps regular and irregular, nullable columns, mixed types, skewed
distributions, monotonic values, wide tables, probable dimension/fact
relationships and duplicate rows.
"""

import json
import os
import platform
import statistics
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
REPO = HERE.parents[1]
SEED = 42
N_DEFAULT = 20_000


def now():
    return time.perf_counter()


def ms(t0):
    return (time.perf_counter() - t0) * 1000.0


def tmp_root():
    base = os.environ.get("S25_TMP")
    p = Path(base) if base else Path(tempfile.gettempdir()) / "s25_data_intelligence"
    p.mkdir(parents=True, exist_ok=True)
    return p


def env_meta():
    meta = {"platform": platform.platform(), "python":
            platform.python_version(), "machine": platform.machine(),
            "processor": platform.processor(), "numfast":
            _numfast_version(), "numpy": np.__version__, "seed": SEED}
    try:
        import pandas
        meta["pandas"] = pandas.__version__
    except Exception:  # noqa: BLE001
        pass
    try:
        import pyarrow
        meta["pyarrow"] = pyarrow.__version__
    except Exception:  # noqa: BLE001
        pass
    return meta


def _numfast_version():
    try:
        sys.path.insert(0, str(REPO / "src"))
        import numfast
        return getattr(numfast, "__version__", "?")
    except Exception:  # noqa: BLE001
        return "?"


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, sort_keys=True,
                               allow_nan=False) + "\n", encoding="utf-8")
    return path


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def median(xs):
    return statistics.median(xs) if xs else None


# -- dataset builders --------------------------------------------------------
# Each returns {"columns": {name: record}, "row_count": n}. TEXT is built in
# both carriers: raw object strings (foreign UTF-8) and int32 codes + a
# sorted-unique dictionary (NumFast TEXT).

def _col(name, values, *, validity=None, logical=None, dictionary=None):
    rec = {"name": name, "values": np.asarray(values),
           "validity": None if validity is None else np.asarray(validity,
                                                                bool)}
    if logical is not None:
        rec["logical"] = logical
    if dictionary is not None:
        rec["dictionary"] = dictionary
    return rec


def _table(cols, n):
    return {"columns": {c["name"]: c for c in cols}, "row_count": int(n)}


def ds_narrow_int_range(n, rng):
    return _table([_col("v", rng.integers(0, 100, n).astype(np.int32),
                       logical="int32"),
                   _col("flag", rng.integers(0, 2, n).astype(bool),
                        logical="bool")], n)


def ds_wide_int_range(n, rng):
    base = 1_000_000_000_000
    return _table([_col("v", (base + rng.integers(-10 ** 9, 10 ** 9, n))
                       .astype(np.int64), logical="int64"),
                   _col("neg", rng.integers(-(2 ** 40), 2 ** 40, n)
                       .astype(np.int64), logical="int64")], n)


def ds_low_card_text(n, rng):
    cats = ["alpha", "beta", "gamma", "delta", "epsilon"]
    codes = rng.integers(0, len(cats), n).astype(np.int32)
    return _table([_col("cat", codes, logical="text", dictionary=cats),
                   _col("raw", np.array(cats, dtype=object)[codes],
                        logical="text")], n)


def ds_high_card_text(n, rng):
    vals = np.array([f"user-{i:08d}-{'x' * (i % 13)}" for i in range(n)],
                    dtype=object)
    return _table([_col("uid", vals, logical="text"),
                   _col("code", np.arange(n).astype(np.int32),
                        logical="int32")], n)


def ds_repetitive_text(n, rng):
    vals = np.repeat(np.array(["zone-A", "zone-B", "zone-C", "idle"],
                              dtype=object), max(1, n // 4))
    vals = np.tile(vals, n // vals.size + 1)[:n]
    return _table([_col("state", vals, logical="text"),
                   _col("runlen", np.arange(n, dtype=np.int64) // 4,
                        logical="int64")], n)


def ds_regular_timestamps(n, rng):
    start = 1_700_000_000_000_000
    return _table([_col("ts", start + np.arange(n, dtype=np.int64) * 60_000_000,
                       logical="timestamp"),
                   _col("x", rng.normal(size=n), logical="float64")], n)


def ds_irregular_timestamps(n, rng):
    start = 1_700_000_000_000_000
    steps = rng.integers(1, 5000, n).astype(np.int64) * 1_000_000
    ts = start + np.cumsum(steps)
    ts[rng.integers(0, n, max(1, n // 100))] = ts[0]
    return _table([_col("ts", ts, logical="timestamp"),
                   _col("x", rng.normal(size=n), logical="float64")], n)


def ds_nullable_columns(n, rng):
    v = np.ones(n, bool)
    v[rng.integers(0, n, n // 5)] = False
    vi = np.ones(n, bool)
    vi[rng.integers(0, n, n // 3)] = False
    text = np.array(["a", "bb", "ccc"], dtype=object)[rng.integers(0, 3, n)]
    return _table([_col("i", rng.integers(0, 50, n).astype(np.int32),
                        validity=vi, logical="int32"),
                   _col("f", rng.normal(size=n), validity=v,
                        logical="float64"),
                   _col("t", text, validity=v, logical="text")], n)


def ds_mixed_types(n, rng):
    return _table([_col("i", rng.integers(0, 1000, n).astype(np.int32),
                        logical="int32"),
                   _col("f", rng.normal(size=n), logical="float64"),
                   _col("b", rng.integers(0, 2, n).astype(bool),
                        logical="bool"),
                   _col("t", np.array(["red", "green", "blue"], dtype=object)[
                       rng.integers(0, 3, n)], logical="text"),
                   _col("ts", 1_700_000_000_000_000 + np.arange(
                       n, dtype=np.int64) * 1_000_000, logical="timestamp")], n)


def ds_skewed_distribution(n, rng):
    vals = (rng.zipf(1.6, n) % 1000).astype(np.int64)
    return _table([_col("zipf", vals, logical="int64"),
                   _col("w", rng.pareto(2.0, n), logical="float64")], n)


def ds_monotonic_increasing(n, rng):
    gaps = rng.integers(0, 3, n).astype(np.int64)
    return _table([_col("seq", np.cumsum(gaps), logical="int64"),
                   _col("counter", np.arange(n, dtype=np.int64),
                        logical="int64")], n)


def ds_wide_table(n, rng):
    cols = [ _col(f"c{i}", rng.normal(size=n), logical="float64")
             for i in range(48)]
    cols += [_col(f"k{i}", rng.integers(0, 7, n).astype(np.int32),
                  logical="int32") for i in range(16)]
    return _table(cols, n)


def ds_dimension_table(n, rng):
    m = min(n, 500)
    countries = np.array(["US", "DE", "JP", "BR", "IN"], dtype=object)
    return _table([_col("customer_id", np.arange(m, dtype=np.int64),
                        logical="int64"),
                   _col("country", countries[np.arange(m) % 5],
                        logical="text"),
                   _col("segment", np.array(["smb", "ent"], dtype=object)[
                       np.arange(m) % 2], logical="text")], m)


def ds_fact_table(n, rng):
    return _table([_col("order_id", np.arange(n, dtype=np.int64),
                        logical="int64"),
                   _col("customer_id", rng.integers(0, 500, n).astype(
                       np.int64), logical="int64"),
                   _col("amount", rng.normal(100, 25, n), logical="float64"),
                   _col("qty", rng.integers(1, 10, n).astype(np.int32),
                        logical="int32")], n)


def ds_sorted_time_series(n, rng):
    start = 1_600_000_000_000_000
    ts = start + np.arange(n, dtype=np.int64) * 60_000_000
    price = 100 + np.cumsum(rng.normal(0, 0.5, n))
    return _table([_col("ts", ts, logical="timestamp"),
                   _col("price", price, logical="float64"),
                   _col("volume", rng.integers(0, 1000, n).astype(np.int32),
                        logical="int32")], n)


def ds_unsorted_time_series(n, rng):
    start = 1_600_000_000_000_000
    ts = start + np.arange(n, dtype=np.int64) * 60_000_000
    perm = rng.permutation(n)
    return _table([_col("ts", ts[perm], logical="timestamp"),
                   _col("price", 100 + np.cumsum(rng.normal(0, 0.5, n))[perm],
                        logical="float64")], n)


def ds_float_rounded_decimals(n, rng):
    vals = np.round(rng.normal(50, 10, n), 2)
    return _table([_col("money", vals, logical="float64")], n)


def ds_float_noisy(n, rng):
    return _table([_col("noise", rng.normal(size=n) * 1e-3,
                        logical="float64")], n)


def ds_boolean_flags(n, rng):
    return _table([_col(f"b{i}", rng.integers(0, 2, n).astype(bool),
                        logical="bool") for i in range(8)], n)


def ds_duplicate_rows(n, rng):
    base = rng.integers(0, 100, n // 2).astype(np.int64)
    vals = np.concatenate([base, base])
    return _table([_col("k", vals, logical="int64"),
                   _col("payload", rng.normal(size=vals.size),
                        logical="float64")], vals.size)


DATASETS = {
    "narrow_int_range": ds_narrow_int_range,
    "wide_int_range": ds_wide_int_range,
    "low_card_text": ds_low_card_text,
    "high_card_text": ds_high_card_text,
    "repetitive_text": ds_repetitive_text,
    "regular_timestamps": ds_regular_timestamps,
    "irregular_timestamps": ds_irregular_timestamps,
    "nullable_columns": ds_nullable_columns,
    "mixed_types": ds_mixed_types,
    "skewed_distribution": ds_skewed_distribution,
    "monotonic_increasing": ds_monotonic_increasing,
    "wide_table": ds_wide_table,
    "dimension_table": ds_dimension_table,
    "fact_table": ds_fact_table,
    "sorted_time_series": ds_sorted_time_series,
    "unsorted_time_series": ds_unsorted_time_series,
    "float_rounded_decimals": ds_float_rounded_decimals,
    "float_noisy": ds_float_noisy,
    "boolean_flags": ds_boolean_flags,
    "duplicate_rows": ds_duplicate_rows,
}


def build(name, *, n=N_DEFAULT, seed=SEED):
    rng = np.random.default_rng(seed)
    return DATASETS[name](n, rng)


def dataset_profiles():
    """The declared profile of each dataset (what it is meant to exercise)."""
    return {
        "narrow_int_range": "narrow numeric range, low entropy",
        "wide_int_range": "wide signed int64 range",
        "low_card_text": "low-cardinality TEXT, dictionary and raw carriers",
        "high_card_text": "high-cardinality TEXT",
        "repetitive_text": "highly repetitive TEXT",
        "regular_timestamps": "sorted, perfectly regular timestamps",
        "irregular_timestamps": "irregular timestamps with duplicates",
        "nullable_columns": "nullable int/float/text columns",
        "mixed_types": "mixed column types",
        "skewed_distribution": "skewed (Zipf/Pareto) distributions",
        "monotonic_increasing": "monotonically increasing values",
        "wide_table": "64-column wide table",
        "dimension_table": "dimension/lookup shape with a unique key",
        "fact_table": "fact shape with an FK-like column",
        "sorted_time_series": "sorted time series",
        "unsorted_time_series": "unsorted time series",
        "float_rounded_decimals": "two-decimal floats (fixed-point candidate)",
        "float_noisy": "full-precision noisy floats",
        "boolean_flags": "all-boolean columns",
        "duplicate_rows": "many duplicate rows",
    }


__all__ = ["HERE", "RESULTS", "REPO", "SEED", "N_DEFAULT", "now", "ms",
           "tmp_root", "env_meta", "write_json", "read_json", "median",
           "DATASETS", "build", "dataset_profiles"]
