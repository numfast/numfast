# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""Prepare the shared H2O fixture for the Node and Browser workloads.

The Python workload reads the original CSV. The Node and Browser runtimes do
not have pandas, so this script exports the same 1e6 rows once into raw
little-endian typed arrays plus a JSON manifest, together with the pandas
oracle answers of Q1..Q5. Every file is hashed into the manifest.

    python prepare_h2o.py --csv <G1_1e6_1e2_0_0.csv> [--out data]

Layout (all under ``data/h2o_1e6/``):

  {col}.i32.bin   int32 codes for id1-id3 (text), raw values for id4-id6
  {col}.f64.bin   float64 values for v1-v3
  columns.json    column table: name, lane, file, dictionary (text only)
  oracle.json     Q1..Q5: key codes (sorted), aggregate names and values
  manifest.json   source csv sha256, row count, per-file sha256, versions
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from common import DATA, env_meta, sha256_file, write_json  # noqa: E402

# No machine-specific default: pass --csv or set H2O_CSV.
DEFAULT_CSV = os.environ.get("H2O_CSV")
DEFAULT_OUT = DATA / "h2o_1e6"

QUERIES = {
    "Q1": ("id1", {"v1": ("sum", "count")}),
    "Q2": ("id2", {"v2": ("mean", "min", "max")}),
    "Q3": ("id3", {"v1": ("sum",), "v3": ("mean",)}),
    "Q4": ("id4", {"v1": ("mean",), "v3": ("mean",)}),
    "Q5": ("id6", {"v1": ("sum",), "v3": ("mean",)}),
}
VALUES = {"v1": "float64", "v2": "float64", "v3": "float64"}
TEXT_IDS = ("id1", "id2", "id3")
INT_IDS = ("id4", "id5", "id6")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--csv", default=DEFAULT_CSV)
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    args = ap.parse_args()
    if not args.csv:
        ap.error("--csv or H2O_CSV is required")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.csv, engine="pyarrow", dtype=VALUES)
    files = {}

    columns = []
    for name in df.columns:
        if name in TEXT_IDS:
            codes, uniques = pd.factorize(df[name], sort=True)
            arr = codes.astype(np.int32)
            fn = f"{name}.i32.bin"
            arr.tofile(out / fn)
            columns.append({"name": name, "lane": "int32", "file": fn,
                            "text": True,
                            "dictionary": [str(u) for u in uniques]})
        elif name in INT_IDS:
            arr = df[name].to_numpy(np.int32)
            fn = f"{name}.i32.bin"
            arr.tofile(out / fn)
            columns.append({"name": name, "lane": "int32", "file": fn,
                            "text": False})
        else:
            arr = df[name].to_numpy(np.float64)
            fn = f"{name}.f64.bin"
            arr.tofile(out / fn)
            columns.append({"name": name, "lane": "float64", "file": fn})
        files[fn] = sha256_file(out / fn)

    # Oracle: pandas groupby answers, keys in the engine's sorted order.
    oracle = {}
    for qname, (key, aggs) in QUERIES.items():
        res = df.groupby(key, sort=True)[list(aggs)].agg(
            {c: list(v) for c, v in aggs.items()})
        if key in TEXT_IDS:
            dictcol = next(c for c in columns if c["name"] == key)
            lookup = {v: i for i, v in enumerate(dictcol["dictionary"])}
            keys = [lookup[str(k)] for k in res.index]
        else:
            keys = [int(k) for k in res.index]
        cols = {}
        for c in res.columns:
            label = ".".join(map(str, c)) if isinstance(c, tuple) else str(c)
            col = res[c]
            if col.dtype.kind in "iu":
                cols[label] = [int(x) for x in col]
            else:
                cols[label] = [float(x) for x in col]
        oracle[qname] = {"key": key, "keys": keys, "columns": cols,
                         "rows": int(len(res))}
    write_json(out / "oracle.json", oracle)
    files["oracle.json"] = sha256_file(out / "oracle.json")

    write_json(out / "columns.json", columns)
    files["columns.json"] = sha256_file(out / "columns.json")

    manifest = {
        "source_csv_name": Path(args.csv).name,
        "source_csv_sha256": sha256_file(args.csv),
        "rows": int(len(df)),
        "columns": list(df.columns),
        "queries": {k: {"key": v[0],
                        "aggs": {m: list(o) for m, o in v[1].items()}}
                    for k, v in QUERIES.items()},
        "files_sha256": files,
        "env": env_meta(),
    }
    write_json(out / "manifest.json", manifest)
    print(f"prepared {len(df)} rows -> {out}")
    print(f"source sha256 {manifest['source_csv_sha256']}")


if __name__ == "__main__":
    main()
