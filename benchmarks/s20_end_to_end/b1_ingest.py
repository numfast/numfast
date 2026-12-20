# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""S20/B1: Python cold start and CSV ingest, stage by stage.

The S19 W1 scenario (same CSV, same five queries, same engines) is the
end-to-end baseline; this script decomposes it, each stage in its own fresh
process so one engine's memory never inflates another's number:

  cold start   nf.get_kernel() in a fresh process: import + Extension
               assembly + native DLL load (the import-guard AST check is
               cached by content hash, so a second process skips it)
  from_csv     nf.from_csv total, split into the raw column read (the
               ColumnarIO kernel alias alone) and the Table conversion
               (dictionary encode of text columns, Series/Table build)
  from_pandas  pandas.read_csv + nf.from_pandas (the other ingest path)
  first query  one group query on the freshly ingested Table
  warm pass    Q1..Q5 after warmup, one measured interval
  competitors  pandas / polars / duckdb reading the same file

    python b1_ingest.py --csv <G1_1e6_1e2_0_0.csv> [--repeats 5]

Writes results/b1_ingest.json. No machine-specific default for --csv:
pass it or set H2O_CSV.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
S19 = HERE.parent / "s19_real_workloads"
sys.path.insert(0, str(S19))

from common import (env_meta, median_iqr, ms, now, peak_rss_mb,  # noqa: E402
                    run_child, sha256_file, write_json)

SCHEMA = {"id1": "text", "id2": "text", "id3": "text",
          "id4": "int64", "id5": "int64", "id6": "int64",
          "v1": "float64", "v2": "float64", "v3": "float64"}


def _repeats(fn, n):
    xs = []
    for _ in range(n):
        t = now()
        fn()
        xs.append(ms(t))
    med, iqr, lo, hi = median_iqr(xs)
    return {"median_ms": med, "iqr_ms": iqr, "min_ms": lo, "max_ms": hi,
            "repeats_ms": xs}


def stage_numfast(csv, repeats):
    """Fresh process: cold start, CSV ingest, first query, warm pass."""
    import numfast as nf

    t0 = now()
    nf.get_kernel()
    out = {"cold_start_ms": ms(t0)}
    out["pandas_imported_at_cold_start"] = "pandas" in sys.modules

    read_csv = nf.get_kernel().alias["read_csv"]
    out["read_csv_columns"] = _repeats(lambda: read_csv(csv, None, SCHEMA),
                                      repeats)
    out["from_csv_table"] = _repeats(lambda: nf.from_csv(csv, schema=SCHEMA),
                                    repeats)
    out["pandas_imported_after_csv"] = "pandas" in sys.modules

    from w1_h2o_python import QUERIES, VALUES

    import pandas as pd
    values = dict(VALUES)

    def pandas_load():
        df = pd.read_csv(csv, engine="pyarrow", dtype=values)
        nf.from_pandas(df)

    out["pandas_read_from_pandas"] = _repeats(pandas_load, repeats)

    tbl = nf.from_csv(csv, schema=SCHEMA)
    key, aggs = QUERIES["Q1"]
    t0 = now()
    res = tbl.query().group(key, aggs).compile()
    out["first_query_ms"] = ms(t0)
    t0 = now()
    res.to_pandas()
    out["first_query_materialize_ms"] = ms(t0)

    def warm_pass():
        for name in QUERIES:
            k, a = QUERIES[name]
            tbl.query().group(k, a).compile().to_pandas()

    warm_pass()  # warmup, not measured
    t0 = now()
    warm_pass()
    out["warm_query_pass_ms"] = ms(t0)
    out["rows"] = tbl.ncols and len(tbl.column(tbl.names[0]))
    out["peak_rss_mb"] = peak_rss_mb()
    print(json.dumps(out))


def stage_others(csv, repeats):
    """Fresh process: the competitor ingest of the same file."""
    from w1_h2o_python import VALUES

    import pandas as pd
    out = {"pandas_read_csv": _repeats(
        lambda: pd.read_csv(csv, engine="pyarrow", dtype=VALUES), repeats)}

    import polars as pl
    out["polars_read_csv"] = _repeats(
        lambda: pl.read_csv(csv, schema_overrides={c: pl.Float64
                                                  for c in VALUES}), repeats)

    import duckdb
    con = duckdb.connect()

    def duck_load():
        con.execute("drop table if exists t")
        con.execute("create table t as select * from read_csv_auto(?)", [csv])

    out["duckdb_load"] = _repeats(duck_load, repeats)
    out["peak_rss_mb"] = peak_rss_mb()
    print(json.dumps(out))


STAGES = {"numfast": stage_numfast, "others": stage_others}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--csv", default=os.environ.get("H2O_CSV"))
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--stage", choices=sorted(STAGES))
    ap.add_argument("--out", default=str(HERE / "results" / "b1_ingest.json"))
    args = ap.parse_args()
    if not args.csv or not Path(args.csv).exists():
        ap.error("--csv is required (or set H2O_CSV) and must exist")
    csv = str(Path(args.csv).resolve())
    if args.stage:
        STAGES[args.stage](csv, args.repeats)
        return
    out = {"csv_name": Path(csv).name, "csv_sha256": sha256_file(csv),
           "repeats": args.repeats, "stages": {}, "env": env_meta()}
    for name in ("numfast", "others"):
        out["stages"][name] = run_child(
            [str(HERE / "b1_ingest.py"), "--csv", csv, "--stage", name,
             "--repeats", str(args.repeats)])
    write_json(args.out, out)
    for name, st in out["stages"].items():
        print(f"[{name}]", {k: (round(v["median_ms"], 1) if isinstance(v, dict)
                                and "median_ms" in v else v)
                            for k, v in st.items() if not k.startswith("log")})
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
