# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""Run the shared conformance vectors on the native CPU backend (Python).

    python contracts/conformance/run_python.py [--out results_cpu.json]

Every case comes from vectors/families.json (generated from independent
oracles). A refusal that the contract states is an expected result; a
backend that cannot serve an operation is UNSUPPORTED, never a hidden
fallback. Writes one entry per case; merge_status.py folds the entries into
the status matrix.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa

import numfast as nf

HERE = Path(__file__).resolve().parent
VECTORS = HERE / "vectors" / "families.json"

PA_TYPE = {"int32": pa.int32(), "int64": pa.int64(),
           "float32": pa.float32(), "float64": pa.float64(),
           "bool": pa.bool_(), "text": pa.string(),
           "timestamp": pa.timestamp("us")}


def arrow_col(spec):
    values = spec["values"]
    validity = spec.get("validity")
    if validity is not None:
        values = [v if ok else None for v, ok in zip(values, validity)]
    return pa.array(values, type=PA_TYPE[spec["dtype"]])


def table_of(spec):
    """Vector table -> nf.Table through the Arrow boundary (exact lanes)."""
    arrays = {name: arrow_col(c) for name, c in spec["columns"].items()}
    return nf.from_arrow(pa.table(arrays))


def series_of(spec):
    return table_of({"columns": {"v": spec}}).column("v")


def run_case(fam, case):
    op = fam["op"]
    params = case.get("params", {})
    t = table_of(case["table"]) if "table" in case else None
    if op == "group":
        out = t.query().group(params["key"], params["measures"]).compile()
        return "table", out
    if op == "sort":
        out = t.query().sort(*params["keys"], desc=params["desc"]).compile()
        return "table", out
    if op == "rolling":
        e = nf.app().c(params["column"]).rolling(
            params["agg"], params["window"],
            min_periods=params["min_periods"],
            partition_by=params.get("partition_by"))
        out = t.query().derive("r", e).compile()
        return "column", out.column("r")
    if op == "shift":
        return "column", nf.shift(series_of(case["series"]),
                                  params["periods"])
    if op == "reduce":
        if params.get("form") == "chain":
            tt = table_of({"columns": {"v": case["series"]}})
            return "scalar", tt.query().reduce(params["agg"], "v")
        return "scalar", series_of(case["series"]).reduce(params["agg"])
    raise ValueError(f"unknown op {op}")


def lane_of(s):
    return s.dtype


def values_of(s):
    """(values as JSON scalars, validity) through the logical null contract."""
    arr = nf.to_arrow(s)
    values = [py(v) for v in arr.to_pylist()]
    validity = [v is not None for v in values]
    return values, (None if all(validity) else validity)


def py(v):
    if v is None:
        return None
    if isinstance(v, (np.bool_, bool)):
        return bool(v)
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.floating):
        return float(v)
    if isinstance(v, (int, float, str)):
        return v
    if hasattr(v, "item"):
        return py(v.item())
    return str(v)


def check_scalar(got, exp, rtol):
    if exp["value"] is None:
        return got is None or (isinstance(got, float) and math.isnan(got))
    if isinstance(exp["value"], str):
        return got == exp["value"]
    delta = abs(got - exp["value"])
    if exp.get("atol") is not None:
        return delta <= exp["atol"]
    if rtol is None:
        return got == exp["value"]
    if exp["value"] == 0:
        return delta <= rtol
    return delta / abs(exp["value"]) <= rtol


def check_column(got, exp, rtol):
    want = exp["column"]
    values, validity = values_of(got)
    want_valid = want.get("validity") or [True] * len(want["values"])
    got_valid = validity or [True] * len(values)
    if got_valid != want_valid:
        return f"validity {got_valid[:8]} != {want_valid[:8]}"
    if len(values) != len(want["values"]):
        return f"length {len(values)} != {len(want['values'])}"
    for i, (g, w) in enumerate(zip(values, want["values"])):
        if not want_valid[i]:
            continue
        if isinstance(w, dict):
            if w.get("nan"):
                if not (isinstance(g, float) and math.isnan(g)):
                    return f"row {i}: {g!r} is not NaN"
                continue
            return f"row {i}: unknown expected marker {w!r}"
        if w is None:
            continue
        if isinstance(w, str) or isinstance(w, bool):
            if g != w:
                return f"row {i}: {g!r} != {w!r}"
        elif rtol is None:
            if g != w:
                return f"row {i}: {g!r} != {w!r}"
        elif abs(g - w) > rtol * max(1.0, abs(w)):
            return f"row {i}: {g!r} != {w!r} (rtol {rtol})"
    if got.dtype not in (want["dtype"], "int64" if want["dtype"] == "int32"
                        else want["dtype"]):
        # A narrower integer lane is lossless when every value already matched
        # exactly (the package narrows to int32 when values fit, by policy).
        if not (got.dtype in ("int32", "int64")
                and want["dtype"] in ("int32", "int64")):
            return f"dtype {got.dtype} != {want['dtype']}"
    return None


def check_table(got, exp, rtol):
    want = exp
    if sorted(got.names) != sorted(want["columns"]):
        return f"columns {got.names} != {sorted(want['columns'])}"
    for name in want["columns"]:
        problem = check_column(got.column(name),
                               {"column": want["columns"][name]}, rtol)
        if problem:
            return f"{name}: {problem}"
    return None


def run_all(vectors=VECTORS):
    """Run every vector case; returns one entry per case."""
    doc = json.loads(Path(vectors).read_text(encoding="utf-8"))
    entries = []
    for fam in doc["families"]:
        for case in fam["cases"]:
            entry = {"contract": fam["contract"], "case": case["id"],
                     "backend": "cpu"}
            expect = case["expect"]
            try:
                kind, got = run_case(fam, case)
                if expect["kind"] == "error":
                    entry.update(status="FAIL",
                                 detail="expected a refusal, got a result")
                elif kind == "table":
                    problem = check_table(got, expect, expect.get("rtol"))
                    entry.update(status="FAIL" if problem else "PASS",
                                 detail=problem or "")
                elif kind == "column":
                    problem = check_column(got, expect, expect.get("rtol"))
                    entry.update(status="FAIL" if problem else "PASS",
                                 detail=problem or "")
                else:
                    ok = check_scalar(got, expect, expect.get("rtol"))
                    entry.update(status="PASS" if ok else "FAIL",
                                 detail="" if ok else f"got {got!r}")
            except Exception as e:  # noqa: BLE001
                msg = f"{type(e).__name__}: {e}"
                if expect["kind"] == "error" and \
                        expect["match"].lower() in msg.lower():
                    entry.update(status="PASS", detail="refused as specified")
                else:
                    entry.update(status="FAIL", detail=msg[:300])
            entries.append(entry)
    return entries


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(HERE / "results_cpu.json"))
    args = ap.parse_args()
    entries = run_all()
    Path(args.out).write_text(json.dumps(entries, indent=1) + "\n",
                              encoding="utf-8")
    passed = sum(1 for e in entries if e["status"] == "PASS")
    print(f"cpu: {passed}/{len(entries)} cases pass -> {args.out}")
    for e in entries:
        if e["status"] != "PASS":
            print(f"  {e['case']}: {e['status']} {e['detail']}")


if __name__ == "__main__":
    main()
