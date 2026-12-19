# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""W1: the H2O groupby-1e6 workload through NumFast and three strong engines.

One full applied workflow: read an H2O.ai db-benchmark CSV once, then run
five groupby queries in the spirit of that benchmark (Q1..Q5 below are
inspired by it; the official db-benchmark queries have different keys and
measures) and materialise every answer.

    python w1_h2o_python.py --all --csv <G1_1e6_1e2_0_0.csv>
    python w1_h2o_python.py --engine numfast --csv <...>   # one engine, JSON

Engines: numfast (CSV -> pandas -> nf.from_pandas), numfast_csv (nf.from_csv),
pandas, polars, duckdb. Every engine runs in its own process so peak RSS is
that engine's own. Timed stages:

  init        one-time runtime start (NumFast kernel/native init; 0 elsewhere)
  load        CSV -> engine-native in-memory table
  cold_pass   the first pass over Q1..Q5, in order, before any warmup
  compute     per query, repeated: call -> lazy/compiled result
  materialize per query, repeated: pull the answer into a host object
  sum_of_stage_medians         init + load + median of every query (a sum of
                              medians, NOT a wall clock)
  sum_of_stage_medians_session load + medians, one-time init excluded
  e2e_cold_wall_ms            one measured interval: engine start -> load ->
                              first full pass over Q1..Q5, results materialised
  warm_query_pass_wall_ms     one measured interval: a full pass over Q1..Q5
                              after warmup (no load)

Typing per path (keys and values are NOT all float64):
  numfast (pandas -> from_pandas)  PyArrow inference on this file: id1-id3 str,
                                  id4-id6 int64, v1/v2 int64 (the values are
                                  integral), v3 float64
  numfast_csv (from_csv)          explicit schema: id1-id3 text, id4-id6 int64,
                                  v1-v3 float64
  pandas / polars / duckdb        v1-v3 forced float64; id1-id3 str; id4-id6
                                  int64 (pandas, polars Int64) / BIGINT (duckdb)
  Node/Browser fixture (W2/W3)     id1-id3 int32 dictionary codes, id4-id6 int32,
                                  v1-v3 float64
  --values-float64 forces v1-v3 float64 on the numfast read path, for the
  like-for-like typing check.

The correctness oracle is pandas groupby on the same DataFrame, computed
after the cold pass so it cannot warm the engine under test; answers are
compared per query (sorted by key): integer sums/counts/min/max exactly,
means with a relative tolerance whose measured value is reported.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from common import (RESULTS, env_meta, median_iqr, ms, now,  # noqa: E402
                    peak_rss_mb, rss_mb, sha256_file, write_json)

# No machine-specific default: pass --csv or set H2O_CSV.
DEFAULT_CSV = os.environ.get("H2O_CSV")

# The five H2O db-benchmark groupby questions: key -> {measure: (aggs...)}.
QUERIES = {
    "Q1": ("id1", {"v1": ("sum", "count")}),
    "Q2": ("id2", {"v2": ("mean", "min", "max")}),
    "Q3": ("id3", {"v1": ("sum",), "v3": ("mean",)}),
    "Q4": ("id4", {"v1": ("mean",), "v3": ("mean",)}),
    "Q5": ("id6", {"v1": ("sum",), "v3": ("mean",)}),
}

SQL = {
    "Q1": 'select id1, sum(v1) as "v1.sum", count(v1) as "v1.count" from t group by id1',
    "Q2": ('select id2, avg(v2) as "v2.mean", min(v2) as "v2.min", '
           'max(v2) as "v2.max" from t group by id2'),
    "Q3": 'select id3, sum(v1) as "v1.sum", avg(v3) as "v3.mean" from t group by id3',
    "Q4": 'select id4, avg(v1) as "v1.mean", avg(v3) as "v3.mean" from t group by id4',
    "Q5": 'select id6, sum(v1) as "v1.sum", avg(v3) as "v3.mean" from t group by id6',
}

# Canonical schema for the value columns: the H2O generator writes doubles
# and the official benchmark reads them as doubles. Fixing it for every
# engine keeps the comparison like-for-like (pandas would otherwise infer
# int64 from the integral values and change sum/mean semantics).
VALUES = {"v1": "float64", "v2": "float64", "v3": "float64"}

# Relative tolerance for float aggregates (different summation order); the
# measured max relative difference is reported next to it.
RTOL = 1e-9


def oracle(df):
    """pandas groupby answers, per query, as sorted frames."""
    out = {}
    for name, (key, aggs) in QUERIES.items():
        g = df.groupby(key, sort=True)[list(aggs)]
        out[name] = g.agg({c: list(v) for c, v in aggs.items()})
    return out


def compare(got, want):
    """Compare an engine answer with the pandas oracle. Returns a check dict."""
    got = got.sort_index().copy()
    want = want.sort_index().copy()
    got.columns = [".".join(map(str, c)) if isinstance(c, tuple) else str(c)
                   for c in got.columns]
    want.columns = [".".join(map(str, c)) if isinstance(c, tuple) else str(c)
                    for c in want.columns]
    if len(got) != len(want):
        return {"ok": False, "why": f"rows {len(got)} != {len(want)}"}
    checks = {}
    ok = True
    for col in want.columns:
        label = str(col)
        if col not in got.columns:
            checks[label] = {"ok": False, "why": "missing column"}
            ok = False
            continue
        g = got[col].to_numpy()
        w = want[col].to_numpy()
        if w.dtype.kind in "iu":
            same = bool((g.astype("int64") == w.astype("int64")).all())
            checks[label] = {"ok": same, "kind": "exact"}
            ok &= same
        else:
            g = g.astype("float64")
            w = w.astype("float64")
            denom = max(1e-300, float(abs(w).max()))
            maxrel = float(abs(g - w).max() / denom)
            good = maxrel <= RTOL
            checks[label] = {"ok": bool(good), "kind": "float",
                             "max_rel": maxrel}
            ok &= bool(good)
    return {"ok": bool(ok), "columns": checks}


def timed(fn):
    t0 = now()
    out = fn()
    return out, ms(t0)


# --------------------------------------------------------------------------
# engines: each returns (init_ms, load_ms, run(name) -> (frame, compute_ms,
# materialize_ms), meta)
# --------------------------------------------------------------------------

def engine_pandas(csv):
    import pandas as pd
    df, load_ms = timed(lambda: pd.read_csv(csv, engine="pyarrow", dtype=VALUES))

    def run(name):
        key, aggs = QUERIES[name]
        t0 = now()
        res = df.groupby(key, sort=True)[list(aggs)].agg(
            {c: list(v) for c, v in aggs.items()})
        compute = ms(t0)
        t0 = now()
        res = res.reset_index().set_index(key)
        mat = ms(t0)
        return res, compute, mat, {}

    return 0.0, load_ms, run, {"rows": len(df), "cols": df.shape[1]}


def engine_polars(csv):
    import polars as pl
    overrides = {c: pl.Float64 for c in VALUES}
    pdf, load_ms = timed(lambda: pl.read_csv(csv, schema_overrides=overrides))
    meta = {"rows": pdf.height, "cols": pdf.width,
            "thread_pool": pl.thread_pool_size()}

    def run(name):
        key, aggs = QUERIES[name]
        exprs = [getattr(pl.col(c), op)().alias(f"{c}.{op}")
                 for c, ops in aggs.items() for op in ops]
        t0 = now()
        out = pdf.group_by(key).agg(exprs)
        compute = ms(t0)
        t0 = now()
        frame = out.to_pandas().set_index(key)
        mat = ms(t0)
        return frame, compute, mat, {}

    return 0.0, load_ms, run, meta


def engine_duckdb(csv):
    import duckdb
    import pandas as pd
    con = duckdb.connect()
    t0 = now()
    con.execute(f"""create table t as select id1, id2, id3, id4, id5, id6,
                    cast(v1 as double) v1, cast(v2 as double) v2,
                    cast(v3 as double) v3 from read_csv_auto('{csv}')""")
    load_ms = ms(t0)
    meta = {"rows": con.execute("select count(*) from t").fetchone()[0],
            "threads": con.execute(
                "select current_setting('threads')").fetchone()[0]}

    def run(name):
        t0 = now()
        rel = con.execute(SQL[name])
        compute = ms(t0)
        t0 = now()
        rows = rel.fetchall()
        cols = [d[0] for d in rel.description]
        frame = pd.DataFrame(rows, columns=cols).set_index(QUERIES[name][0])
        mat = ms(t0)
        return frame, compute, mat, {}

    return 0.0, load_ms, run, meta


def engine_numfast(csv, direct_csv=False, values_float64=False):
    import pandas as pd
    import numfast as nf

    t0 = now()
    nf.get_kernel()
    init_ms = ms(t0)
    if direct_csv:
        # id1-id3 are 'idNNN' text; id4-id6 are integers in the H2O file
        schema = {"id1": "text", "id2": "text", "id3": "text",
                  "id4": "int64", "id5": "int64", "id6": "int64", **VALUES}
        tbl, load_ms = timed(lambda: nf.from_csv(csv, schema=schema))
        meta = {"source": "from_csv", "cols": len(tbl.names)}
    else:
        # PyArrow inference (no dtype): v1/v2 are int64 in this file, v3
        # float64. --values-float64 forces v1-v3 to float64 for the check.
        dtype = VALUES if values_float64 else None
        df, read_ms = timed(lambda: pd.read_csv(csv, engine="pyarrow",
                                               dtype=dtype))
        tbl, conv_ms = timed(lambda: nf.from_pandas(df))
        load_ms = read_ms + conv_ms
        meta = {"source": "pandas->from_pandas", "rows": len(df),
                "cols": df.shape[1], "read_csv_ms": read_ms,
                "from_pandas_ms": conv_ms,
                "values_forced_float64": values_float64,
                "pandas_dtypes": {c: str(t) for c, t in df.dtypes.items()}}
        del df

    def run(name):
        key, aggs = QUERIES[name]
        t0 = now()
        chain = tbl.query().group(key, aggs)
        diag = chain.group_diagnostic
        out = chain.compile()
        compute = ms(t0)
        t0 = now()
        frame = out.to_pandas().set_index(key)
        mat = ms(t0)
        extra = {"backend": diag.get("backend"),
                 "strategy": diag.get("strategy"),
                 "threads": diag.get("threads")}
        return frame, compute, mat, extra

    return init_ms, load_ms, run, meta


ENGINES = {
    "numfast": lambda csv: engine_numfast(csv, direct_csv=False),
    "numfast_csv": lambda csv: engine_numfast(csv, direct_csv=True),
    "pandas": engine_pandas,
    "polars": engine_polars,
    "duckdb": engine_duckdb,
}


def run_engine(engine, csv, repeats, oracle_path=None, values_float64=False):
    import pandas as pd
    rss0 = rss_mb()
    e2e_t0 = now()  # one interval: engine start -> load -> first full pass
    if engine == "numfast":
        init_ms, load_ms, run, meta = engine_numfast(
            csv, direct_csv=False, values_float64=values_float64)
    elif engine == "numfast_csv":
        init_ms, load_ms, run, meta = engine_numfast(csv, direct_csv=True)
    else:
        init_ms, load_ms, run, meta = ENGINES[engine](csv)
    rss_load = rss_mb()

    # 1. cold pass: first touch of every query, in order, untimed by repeats
    cold = {}
    t0 = now()
    for name in QUERIES:
        _, comp, mat, _ = run(name)
        cold[name] = comp + mat
    cold_total_ms = ms(t0)
    e2e_cold_wall_ms = ms(e2e_t0)

    # 2. oracle AFTER the cold pass so the engine under test is never warmed
    #    by the reference computation. In --all mode the parent computes it
    #    once in its own process and every engine child loads the pickle, so
    #    the reference frame never inflates an engine's peak RSS.
    if oracle_path is not None:
        want = pd.read_pickle(oracle_path)
        df_oracle = None
    else:
        df_oracle = pd.read_csv(csv, engine="pyarrow")
        want = oracle(df_oracle)

    # 3. warm repeats
    queries = {}
    for name in QUERIES:
        vals = []
        last = None
        for _ in range(repeats):
            res, comp, mat, extra = run(name)
            vals.append({"compute_ms": comp, "materialize_ms": mat})
            last = res
        comp = median_iqr([v["compute_ms"] for v in vals])
        mat = median_iqr([v["materialize_ms"] for v in vals])
        queries[name] = {
            "compute_ms": comp[0], "compute_iqr": comp[1],
            "materialize_ms": mat[0], "materialize_iqr": mat[1],
            "total_ms": comp[0] + mat[0],
            "cold_ms": cold[name],
            "extra": extra,
            "rows": int(len(last)),
            "check": compare(last, want[name]),
            "repeats": vals,
        }
        del last

    queries_total = sum(q["total_ms"] for q in queries.values())

    # 3b. one full warm pass over Q1..Q5 in one measured interval - the
    #     steady-state wall clock, separate from the sum of medians above.
    t0 = now()
    for name in QUERIES:
        run(name)
    warm_query_pass_wall_ms = ms(t0)

    # 4. concurrent pass: all five queries at once on a thread pool. Every
    #    answer is re-checked against the oracle; wall vs the slowest single
    #    query is the degradation measure.
    from concurrent.futures import ThreadPoolExecutor
    try:
        t0 = now()
        with ThreadPoolExecutor(max_workers=len(QUERIES)) as ex:
            futs = {name: ex.submit(run, name) for name in QUERIES}
            conc = {name: f.result() for name, f in futs.items()}
        conc_wall = ms(t0)
        conc_checks = {name: compare(conc[name][0], want[name])
                       for name in QUERIES}
        concurrent = {
            "wall_ms": conc_wall,
            "ok": all(c["ok"] for c in conc_checks.values()),
            "compute_ms": {name: conc[name][1] for name in QUERIES},
            "slowest_single_ms": max(q["compute_ms"] for q in queries.values()),
        }
    except Exception as exc:  # an engine whose connection is not shareable
        concurrent = {"ok": None, "error": f"{type(exc).__name__}: {exc}"[:300]}

    # 5. repeat probe: the same query 10 more times, RSS before/after - a
    #    retained buffer shows up as growth, not as a slower query.
    rss_before = rss_mb()
    for _ in range(10):
        run("Q3")
    rss_after = rss_mb()
    leak = {"rss_before_mb": rss_before, "rss_after_mb": rss_after,
            "growth_mb": rss_after - rss_before}
    del df_oracle, want
    out = {
        "engine": engine,
        "csv_name": Path(csv).name,
        "csv_sha256": sha256_file(csv),
        "meta": meta,
        "init_ms": init_ms,
        "load_ms": load_ms,
        "cold_pass_ms": cold_total_ms,
        "queries": queries,
        "queries_total_ms": queries_total,
        "sum_of_stage_medians_ms": init_ms + load_ms + queries_total,
        "sum_of_stage_medians_session_ms": load_ms + queries_total,
        "e2e_cold_wall_ms": e2e_cold_wall_ms,
        "warm_query_pass_wall_ms": warm_query_pass_wall_ms,
        "concurrent": concurrent,
        "leak_probe": leak,
        "rss_after_load_mb": rss_load,
        "rss_end_mb": rss_mb(),
        "peak_rss_mb": peak_rss_mb(),
        "rss_import_mb": rss0,
        "env": env_meta(),
        "correct": all(q["check"]["ok"] for q in queries.values()),
    }
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--csv", default=DEFAULT_CSV)
    ap.add_argument("--engine", default=None)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--out", default=None)
    ap.add_argument("--oracle", default=None,
                    help="pickled oracle frames (from --oracle-only)")
    ap.add_argument("--oracle-only", action="store_true")
    ap.add_argument("--tag", default="")
    ap.add_argument("--values-float64", action="store_true",
                    help="force v1-v3 float64 on the numfast read path "
                         "(like-for-like typing check)")
    args = ap.parse_args()
    if not args.csv:
        ap.error("--csv or H2O_CSV is required")

    engines = list(ENGINES) if args.all else [args.engine]

    if args.oracle_only:
        import pandas as pd
        want = oracle(pd.read_csv(args.csv, engine="pyarrow"))
        pd.to_pickle(want, args.out)
        print(json.dumps({"oracle": str(args.out), "queries": list(want)}))
        return

    if engines == [None]:
        ap.error("--engine or --all is required")

    if len(engines) == 1:
        out = run_engine(engines[0], args.csv, args.repeats,
                         oracle_path=args.oracle,
                         values_float64=args.values_float64)
        print(json.dumps(out))
        if args.out:
            write_json(args.out, out)
        return

    # Pre-read the file once: every engine then sees a warm page cache.
    with open(args.csv, "rb") as f:
        f.read(1 << 20)

    from common import run_child
    import tempfile
    oracle_path = str(Path(tempfile.gettempdir()) / "s19_w1_oracle.pkl")
    run_child([str(HERE / "w1_h2o_python.py"), "--csv", args.csv,
               "--oracle-only", "--out", oracle_path])
    summary = {}
    for eng in engines:
        child_args = [str(HERE / "w1_h2o_python.py"), "--csv", args.csv,
                      "--engine", eng, "--repeats", str(args.repeats),
                      "--oracle", oracle_path]
        child = run_child(child_args)
        summary[eng] = child
        print(f"[{eng}] init={child['init_ms']:.0f} load={child['load_ms']:.0f} "
              f"queries={child['queries_total_ms']:.0f} "
              f"e2e_sum_med={child['sum_of_stage_medians_ms']:.0f} "
              f"e2e_wall={child['e2e_cold_wall_ms']:.0f} "
              f"peak={child['peak_rss_mb']:.0f}MB "
              f"correct={child['correct']}", flush=True)
        for name, q in child["queries"].items():
            print(f"    {name}: compute={q['compute_ms']:.1f}ms "
                  f"mat={q['materialize_ms']:.1f}ms rows={q['rows']} "
                  f"ok={q['check']['ok']}", flush=True)
    out_path = args.out or (RESULTS / f"w1_h2o_python{args.tag}.json")
    write_json(out_path, {"csv_name": Path(args.csv).name,
                          "csv_sha256": sha256_file(args.csv),
                          "repeats": args.repeats, "engines": summary,
                          "env": env_meta()})
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
