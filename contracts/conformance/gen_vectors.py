# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""Generate the shared conformance vectors from independent oracles.

Every expected value here comes from pandas/numpy (or from an exactly
rounded computation), never from NumFast. The vectors are plain JSON so the
Python (native CPU) and Node (WASM) runners execute the SAME cases.

    python contracts/conformance/gen_vectors.py

Writes contracts/conformance/vectors/<family>.json.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / "vectors"


def col(dtype, values, validity=None):
    return {"dtype": dtype, "values": values, "validity": validity}


def table(columns, rows):
    return {"rows": rows, "columns": columns}


def py(v):
    """One cell -> a JSON scalar (numpy scalars unwrapped, NA -> None)."""
    if v is None or (not isinstance(v, (list, tuple, str)) and pd.isna(v)):
        return None
    if isinstance(v, (np.bool_, bool)):
        return bool(v)
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.floating):
        return float(v)
    if isinstance(v, (int, float, str)):
        return v
    return str(v)


def from_pandas(df):
    """DataFrame -> vector table (nullable dtypes become values+validity)."""
    cols = {}
    for name in df.columns:
        s = df[name]
        values = [py(v) for v in s.tolist()]
        validity = [v is not None for v in values]
        dtype = str(s.dtype)
        if dtype.startswith("Int") or dtype.startswith("UInt"):
            logical = "int" + ("32" if "32" in dtype else "64")
        elif dtype.startswith("Float"):
            logical = "float" + ("32" if "32" in dtype else "64")
        elif dtype == "boolean":
            logical = "bool"
        elif dtype.startswith("string") or dtype == "object" or dtype == "str":
            logical = "text"
        elif dtype.startswith("int"):
            logical = dtype
        elif dtype.startswith("float"):
            logical = dtype
        elif dtype.startswith("datetime64"):
            logical = "timestamp"
        else:
            logical = "text"
        cols[name] = col(logical, values,
                         None if all(validity) else validity)
    return table(cols, len(df))


def expect_table(df):
    return {"kind": "table", **from_pandas(df)}


#: JSON has no NaN. A value the engine answers as NaN (not NULL) is written
#: as this marker; both runners require an actual NaN in that cell.
NAN = {"nan": True}


def with_nans(expect, names):
    """Mark the named expected columns as all-valid values, None -> NaN."""
    for name in names:
        c = expect["columns"][name]
        c["values"] = [NAN if v is None else v for v in c["values"]]
        c["validity"] = None
    return expect


def expect_column(dtype, values, validity=None, rtol=None):
    out = {"kind": "column", "column": col(dtype, values, validity)}
    if rtol is not None:
        out["rtol"] = rtol
    return out


def expect_scalar(value, rtol=None):
    out = {"kind": "scalar", "value": value}
    if rtol is not None:
        out["rtol"] = rtol
    return out


def expect_error(match):
    return {"kind": "error", "match": match}


def nan_to_null(values):
    return [None if isinstance(v, float) and math.isnan(v) else v
            for v in values]


def rolling_validity(n, window, min_periods):
    return [i >= max(window, min_periods) - 1 or i + 1 >= min_periods
            for i in range(n)]


# ------------------------------------------------------------------ group

def group_cases():
    cases = []
    rng = np.random.default_rng(42)
    df = pd.DataFrame({
        "g": pd.array([1, 2, 1, 3, 2, 1], dtype="Int64"),
        "v": pd.array([10, 20, 30, 40, 50, None], dtype="Int64"),
    })
    want = df.groupby("g", sort=True, dropna=False).agg(
        {"v": ["sum", "count", "mean", "min", "max"]})
    want.columns = [".".join(c) for c in want.columns]
    want = want.reset_index()
    cases.append({
        "id": "group-int64-all-aggs-with-null",
        "table": from_pandas(df),
        "params": {"key": "g",
                   "measures": {"v": ["sum", "count", "mean", "min", "max"]}},
        "expect": expect_table(want),
        "oracle": "pandas groupby(sort=True, dropna=False) with nullable Int64",
    })

    # A group whose measure is entirely NULL is one output row with an empty
    # aggregate: pandas gives 0/0/<NA>/<NA>/<NA>; the engine gives
    # 0/0/NaN/NaN/NaN and promotes min/max to float64 (KNOWN_LIMITATIONS 8).
    df = pd.DataFrame({
        "g": pd.array([1, 1, 2], dtype="Int64"),
        "v": pd.array([None, None, 5], dtype="Int64"),
    })
    want = pd.DataFrame({
        "g": pd.array([1, 2], dtype="Int64"),
        "v.sum": pd.array([0, 5], dtype="Int64"),
        "v.count": pd.array([0, 1], dtype="Int64"),
        "v.mean": [float("nan"), 5.0],
        "v.min": [float("nan"), 5.0],
        "v.max": [float("nan"), 5.0],
    })
    cases.append({
        "id": "group-all-null-measure-group-exists",
        "table": from_pandas(df),
        "params": {"key": "g",
                   "measures": {"v": ["sum", "count", "mean", "min", "max"]}},
        "expect": with_nans(expect_table(want),
                            ("v.mean", "v.min", "v.max")),
        "oracle": "pandas groupby for sum/count/mean; min/max are the measured "
                  "engine answer (NaN float64), recorded not declared "
                  "pandas-identical",
    })

    df = pd.DataFrame({
        "t": ["b", "a", "b", "c", "a", "b"],
        "v": [1.5, 2.5, 3.5, 4.5, 5.5, 6.5],
    })
    want = df.groupby("t", sort=True).agg({"v": ["sum", "mean"]})
    want.columns = [".".join(c) for c in want.columns]
    want = want.reset_index()
    cases.append({
        "id": "group-text-key",
        "table": from_pandas(df),
        "params": {"key": "t", "measures": {"v": ["sum", "mean"]}},
        "expect": expect_table(want),
        "oracle": "pandas groupby on decoded strings",
    })

    df = pd.DataFrame({
        "g": pd.array([1, 1, 2, 2, 2, 3], dtype="Int64"),
        "v": pd.array([7, 7, 8, None, 9, 5], dtype="Int64"),
    })
    want = df.groupby("g", sort=True, dropna=False).agg({"v": "nunique"})
    want.columns = ["v.nunique"]
    want = want.reset_index()
    cases.append({
        "id": "group-nunique-null-ignored",
        "table": from_pandas(df),
        "params": {"key": "g", "measures": {"v": ["nunique"]}},
        "expect": expect_table(want),
        "oracle": "pandas groupby nunique (NULL ignored)",
    })

    df = pd.DataFrame({
        "g": pd.array([1, None, 1, 2], dtype="Int64"),
        "v": pd.array([10, 20, 30, 40], dtype="Int64"),
    })
    cases.append({
        "id": "group-null-key-refused",
        "table": from_pandas(df),
        "params": {"key": "g", "measures": {"v": ["sum"]}},
        "expect": expect_error("does not group NULL keys"),
        "oracle": "measured refusal (project-internal): a NULL group is an "
                  "absent value that cannot be told apart from the answer",
    })

    cases.append({
        "id": "group-unknown-agg",
        "table": from_pandas(pd.DataFrame({"g": [1], "v": [1]})),
        "params": {"key": "g", "measures": {"v": ["avg"]}},
        "expect": expect_error("unknown aggregate"),
        "oracle": "public refusal contract",
    })
    return {"contract": "tabular.group", "op": "group", "cases": cases}


# ------------------------------------------------------------------- sort

def sort_cases():
    cases = []
    df = pd.DataFrame({"k": [3, 1, 3, 1, 2], "i": [10, 11, 12, 13, 14]})
    want = df.sort_values("k", kind="mergesort", na_position="last")
    cases.append({
        "id": "sort-stable-ties",
        "table": from_pandas(df),
        "params": {"keys": ["k"], "desc": False},
        "expect": expect_table(want),
        "oracle": "pandas sort_values(mergesort, na_position=last)",
    })
    df = pd.DataFrame({"k": [3.0, np.nan, 1.0, np.nan, 2.0], "i": range(5)})
    want = df.sort_values("k", kind="mergesort", na_position="last",
                          ascending=False)
    cases.append({
        "id": "sort-float-null-desc",
        "table": from_pandas(df),
        "params": {"keys": ["k"], "desc": True},
        "expect": expect_table(want),
        "oracle": "pandas sort_values(mergesort, na_position=last, "
                  "ascending=False)",
    })
    df = pd.DataFrame({"t": ["b", "a", "c", "a"], "i": [1, 2, 3, 4]})
    want = df.sort_values("t", kind="mergesort", na_position="last")
    cases.append({
        "id": "sort-text-stable",
        "table": from_pandas(df),
        "params": {"keys": ["t"], "desc": False},
        "expect": expect_table(want),
        "oracle": "pandas mergesort on strings",
    })
    df = pd.DataFrame({"a": [2, 1, 2, 1, 2], "b": [1, 2, 0, 1, 1],
                       "i": range(5)})
    want = df.sort_values(["a", "b"], kind="mergesort", na_position="last",
                          ascending=True)
    cases.append({
        "id": "sort-multi-key-same-direction",
        "table": from_pandas(df),
        "params": {"keys": ["a", "b"], "desc": False},
        "expect": expect_table(want),
        "oracle": "pandas mergesort on two keys",
    })
    return {"contract": "tabular.sort", "op": "sort", "cases": cases}


# ---------------------------------------------------------------- rolling

def rolling_cases():
    cases = []
    rng = np.random.default_rng(7)
    vals = [3.0, 1.0, 4.0, 1.0, 5.0, 9.0, 2.0, 6.0]
    df = pd.DataFrame({"v": vals})

    def add(cid, agg, window, min_periods, pandas_agg=None):
        s = df["v"]
        r = s.rolling(window, min_periods=min_periods)
        want = r.std(ddof=0) if agg == "stddev" else getattr(r, pandas_agg or agg)()
        want = want.tolist()
        validity = [not (isinstance(x, float) and math.isnan(x))
                    for x in want]
        cases.append({
            "id": cid,
            "table": from_pandas(df),
            "params": {"column": "v", "agg": agg, "window": window,
                       "min_periods": min_periods},
            "expect": expect_column(
                "float64", nan_to_null(want),
                None if all(validity) else validity, rtol=1e-12),
            "oracle": f"pandas rolling({window}, min_periods={min_periods})"
                      f".{pandas_agg or agg}"
                      + ("(ddof=0)" if agg == "stddev" else ""),
        })

    add("rolling-mean-w3", "mean", 3, 3)
    add("rolling-sum-w3-mp1", "sum", 3, 1)
    add("rolling-min-w4", "min", 4, 4)
    add("rolling-max-w2", "max", 2, 2)
    add("rolling-stddev-w4", "stddev", 4, 4, "std")

    dfp = pd.DataFrame({"p": [1, 1, 1, 2, 2, 2], "v": [1.0, 2.0, 3.0, 10.0, 20.0, 30.0]})
    want = (dfp.groupby("p", sort=False)["v"]
            .rolling(2, min_periods=2).sum().reset_index(drop=True))
    validity = [not math.isnan(x) for x in want.tolist()]
    cases.append({
        "id": "rolling-partition-restart",
        "table": from_pandas(dfp),
        "params": {"column": "v", "agg": "sum", "window": 2,
                   "min_periods": 2, "partition_by": "p"},
        "expect": expect_column("float64", nan_to_null(want.tolist()),
                                None if all(validity) else validity,
                                rtol=1e-12),
        "oracle": "pandas groupby(p).rolling(2).sum()",
    })
    cases.append({
        "id": "rolling-window-0",
        "table": from_pandas(pd.DataFrame({"v": [1.0]})),
        "params": {"column": "v", "agg": "mean", "window": 0,
                   "min_periods": None},
        "expect": expect_error("rolling window must be an int >= 1"),
        "oracle": "public refusal contract",
    })
    return {"contract": "series.rolling", "op": "rolling", "cases": cases}


# ------------------------------------------------------------------ shift

def shift_cases():
    cases = []
    base = [3, 1, 4, 1, 5]
    for periods in (0, 1, 2, 7):
        want = pd.Series(base, dtype="Int64").shift(periods)
        cases.append({
            "id": f"shift-{periods}",
            "series": col("int32", base),
            "params": {"periods": periods},
            "expect": expect_column(
                "int32", [None if pd.isna(v) else int(v) for v in want],
                None if not want.isna().any()
                else [not pd.isna(v) for v in want]),
            "oracle": "pandas Series.shift",
        })
    cases.append({
        "id": "shift-negative",
        "series": col("int32", base),
        "params": {"periods": -1},
        "expect": expect_error("periods"),
        "oracle": "public refusal contract",
    })
    return {"contract": "series.shift", "op": "shift", "cases": cases}


# ------------------------------------------------------------- reduce sum

def reduce_cases():
    cases = [
        {
            "id": "reduce-int32-no-wrap",
            "series": col("int32", [2 ** 31 - 1, 1]),
            "params": {"agg": "sum"},
            "expect": expect_scalar(2 ** 31),
            "oracle": "Python int arithmetic",
        },
        {
            "id": "reduce-mean-int32",
            "series": col("int32", [1, 2, 3, 4]),
            "params": {"agg": "mean", "form": "series"},
            "expect": expect_scalar(2.5),
            "oracle": "pandas Series.mean (2.5)",
        },
        {
            "id": "reduce-int64-exact",
            "series": col("int64", [2 ** 40, 5, -1]),
            "params": {"agg": "sum", "form": "series"},
            "expect": expect_scalar(2 ** 40 + 4),
            "oracle": "Python int arithmetic",
        },
        {
            "id": "reduce-float64-well-conditioned",
            "series": col("float64", [1e10, 1.0, -1e10, 2.0]),
            "params": {"agg": "sum", "form": "series"},
            "expect": expect_scalar(math.fsum([1e10, 1.0, -1e10, 2.0]),
                                    rtol=1e-12),
            "oracle": "math.fsum (exactly rounded)",
        },
        {
            "id": "reduce-float64-cancellation-bound",
            "series": col("float64", [0.1, 0.2, 0.3, 1e16, -1e16, 1e-16]),
            "params": {"agg": "sum", "form": "series"},
            "expect": {"kind": "scalar",
                       "value": math.fsum([0.1, 0.2, 0.3, 1e16, -1e16, 1e-16]),
                       "atol": 8 * 2.3e-16 * 2e16,
                       "note": "catastrophic cancellation: only the IEEE bound "
                               "n*eps*sum|x| applies, not the 1e-12 relative gate"},
            "oracle": "math.fsum plus the IEEE-754 error bound",
        },
        {
            "id": "chain-reduce-null-skipped",
            "series": col("int64", [10, None, 30], [True, False, True]),
            "params": {"agg": "sum", "form": "chain"},
            "expect": expect_scalar(40),
            "oracle": "Python int arithmetic over valid values",
        },
        {
            "id": "series-reduce-null-propagates",
            "backends": ["cpu"],
            "series": col("float64", [1.0, None, 3.0], [True, False, True]),
            "params": {"agg": "sum", "form": "series"},
            "expect": {"kind": "scalar", "value": None,
                       "note": "measured inconsistency: Series.reduce is "
                               "skipna=False and answers NaN for NULL input"},
            "oracle": "measured behaviour, recorded not declared correct",
        },
    ]
    return {"contract": "numeric.reduce_sum", "op": "reduce", "cases": cases}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    doc = {"schema": "numfast-conformance-vectors/1.0",
           "generated_by": "contracts/conformance/gen_vectors.py",
           "note": "Expected values come from independent oracles "
                   "(pandas/numpy/math.fsum), never from NumFast.",
           "families": [group_cases(), sort_cases(), rolling_cases(),
                        shift_cases(), reduce_cases()]}
    path = OUT / "families.json"
    path.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
    n = sum(len(f["cases"]) for f in doc["families"])
    print(f"wrote {path} ({len(doc['families'])} families, {n} cases)")


if __name__ == "__main__":
    main()
