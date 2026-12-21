# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""S24 cost measurements: the empirical numbers the adaptive planner uses.

Every estimate is a measured point list ``[x, median_ms, spread_ms]`` with
its sizes, repeats, conditions and provenance -- never a hand-picked
constant. Groups:

  ops       per-IR-op compute at several row counts (warm process, reps)
  cache     persistent stage-cache write and read per MB (miss then hit)
  blocks    block-executor overhead per block (same chain, several block
            sizes, no cache)
  source    opening the same data as CSV / prepared NFS / prepared cache
            entry / resident table (fresh process, so import is not counted)

Usage:
  python measure_ops.py --case ops [--rows 1000000,4000000] [--reps 3]
  python measure_ops.py --case source
  python measure_ops.py --all            # runs each group in its own process
"""
import argparse
import json
import os
import shutil
import sys

import numpy as np

import common as C


def _rows_list(text):
    return [int(x) for x in str(text).split(",") if str(x).strip()]


def _median(xs):
    return C.median(xs)


def _spread(xs):
    xs = [float(x) for x in xs]
    return round(max(xs) - min(xs), 3) if len(xs) > 1 else 0.0


def _time_reps(fn, reps, warmup=1):
    """Time `reps` calls of fn(); fn must build a FRESH chain each call.

    A Chain memoizes its buffers, so timing a second compile of the same
    object would time a dict lookup, not the work. Each rep therefore
    rebuilds the chain (the DAG construction is part of the measured cost,
    the same convention as the S23 harness).
    """
    for _ in range(warmup):
        fn()
    out = []
    for _ in range(reps):
        ms, res = C.time_call(fn)
        out.append((ms, res))
    return out


def _ticks(rows):
    """(DataFrame, Table) of `rows` deterministic ticks rows."""
    import numfast as nf
    df = C.ticks_frame(rows)
    return df, nf.from_pandas(df)


def _tables(rows_list):
    """One Table per requested prefix size, built from the largest frame."""
    import numfast as nf
    max_rows = max(rows_list)
    df = C.ticks_frame(max_rows)
    return df, {r: nf.from_pandas(df.iloc[:r]) for r in rows_list if r <= len(df)}


def _chain_op(t, name, agg=None, param=None):
    """One-stage chain for `name`; returns the chain."""
    import numfast as nf
    a = nf.app()
    q = t.query()
    if name == "rolling_agg":
        q = q.derive("r", a.c("price").rolling(agg or "mean", param))
    elif name == "rolling_sum":
        q = q.derive("r", a.c("price").rolling("sum", param))
    elif name == "ewm_agg":
        q = q.derive("r", a.c("price").ewm(alpha=0.25, adjust=False))
    elif name == "shift":
        q = q.derive("r", a.c("price").shift(param))
    elif name == "filter":
        q = q.filter(a.c("price") > 100.0)
    elif name == "groupby":
        q = q.group("symbol", {"price": ("mean",)})
    elif name == "sort":
        q = q.sort("ts")
    elif name == "mul":
        q = q.derive("r", a.c("price") * a.c("volume"))
    elif name == "sub":
        q = q.derive("r", a.c("price") - a.c("volume"))
    elif name == "map":
        if param == "mul":
            q = q.derive("r", a.c("price") * a.c("volume"))
        elif param == "sub":
            q = q.derive("r", a.c("price") - a.c("volume"))
        else:
            raise ValueError(param)
    else:
        raise ValueError(name)
    return q


#: (IR op name, rolling agg, parameter, label). Several variants of ONE IR
#: op stay under that op name: the profile keeps the worst measured variant,
#: because an optimistic estimate would enable an unprofitable optimisation.
OP_CASES = (
    ("rolling_agg", "mean", 20, "rolling_agg@mean20"),
    ("rolling_agg", "mean", 200, "rolling_agg@mean200"),
    ("rolling_agg", "stddev", 50, "rolling_agg@stddev50"),
    ("rolling_sum", None, 100, "rolling_sum@100"),
    ("ewm_agg", None, None, "ewm_agg"),
    ("shift", None, 10, "shift@10"),
    ("filter", None, None, "filter"),
    ("groupby", None, None, "groupby"),
    ("sort", None, None, "sort"),
    ("map", "mul", "mul", "map@mul"),
    ("map", "sub", "sub", "map@sub"),
)


def measure_ops(args):
    rows_list = _rows_list(args.rows)
    df, tables = _tables(rows_list)
    n_full = len(df)
    out = {"measurement": "op_costs", "env": C.env_meta(),
           "reps": args.reps, "warmup": 1,
           "conditions": ("warm process, warm OS file cache, seed 42, "
                          "one prepared Table sliced by prefix; spread = "
                          "max-min over the timed reps"),
           "baseline_ms": [], "cases": []}
    base = {}
    for rows in rows_list:
        if rows > n_full:
            continue
        t = tables[rows]
        runs = _time_reps(lambda: t.query().compile(), args.reps)
        ms = [r[0] for r in runs]
        base[rows] = _median(ms)
        out["baseline_ms"].append([rows, round(_median(ms), 3),
                                   _spread(ms), args.reps])
    for name, agg, param, label in OP_CASES:
        points = []
        for rows in rows_list:
            if rows not in tables:
                continue
            t = tables[rows]
            runs = _time_reps(
                lambda: _chain_op(t, name, agg, param).compile(), args.reps)
            ms = [r[0] - base[rows] for r in runs]
            points.append([rows, round(_median(ms), 3), _spread(ms),
                           args.reps])
        out["cases"].append({
            "category": "op", "name": name, "label": label,
            "dtype": ("float64" if name not in ("filter", "sort", "groupby")
                      else None),
            "variant": {"agg": agg, "param": param}, "points": points,
            "source": "benchmarks/s24_adaptive_planner/measure_ops.py",
            "workload": "ticks 1M/4M, synthetic seed 42",
            "note": "compute minus the empty-query baseline of the same size",
        })
    return out


def measure_cache(args):
    """Write/read cost of a stage-cache plan with 1, 2 and 4 entries.

    The per-entry overhead (manifest lookup, payload open, fsync) is a real
    part of the cost, so the curve is measured over TOTAL payload MB for
    plans with several entries instead of one entry scaled up.
    """
    rows_list = _rows_list(args.rows)
    df, tables = _tables(rows_list)
    out = {"measurement": "cache_costs", "env": C.env_meta(),
           "reps": args.reps,
           "conditions": ("warm process; write = cached run 1 minus compute-"
                          "only of the same chain; read = cached run 2 minus "
                          "the same baseline; bytes = rows*8*k from the "
                          "payload layout; k = materialized stages"),
           "cases": []}
    stages = ("r20", "r100", "sd50", "e")
    for rows in rows_list:
        if rows not in tables:
            continue
        t = tables[rows]
        for k in (1, 2, 4):
            marks = stages[:k]
            cache = C.tmp_root() / f"measure_cache_{rows}_{k}"
            shutil.rmtree(cache, ignore_errors=True)

            def plain():
                q = _w2_chain(t)
                q.materialize(*marks)
                return q.compile()

            compute = _median([r[0] for r in _time_reps(plain, args.reps)])

            def cached():
                q = _w2_chain(t)
                q.materialize(*marks)
                out_t = q.compile(cache=str(cache), policy="explicit")
                return q, out_t

            first, second = [], []
            ms1, (q1, _) = C.time_call(cached)
            first.append(ms1)
            ph1 = (q1.cache_report() or {}).get("elapsed_ms") or {}
            for _ in range(args.reps):
                ms2, (q2, _) = C.time_call(cached)
                second.append(ms2)
                ph2 = (q2.cache_report() or {}).get("elapsed_ms") or {}
            # The engine's own phase split is the read/write measurement:
            # subtracting a whole-chain compute baseline is wrong as soon
            # as most of the chain is cached (it produced negative reads).
            out["cases"].append({
                "rows": rows, "entries": k, "compute_ms": round(compute, 3),
                "wall_first_ms": round(_median(first), 3),
                "wall_second_ms": round(_median(second), 3),
                "phases_first": {kk: ph1.get(kk) for kk in
                                 ("identity", "lookup", "read", "write",
                                  "execute")},
                "phases_second": {kk: ph2.get(kk) for kk in
                                  ("identity", "lookup", "read", "write",
                                   "execute")},
                "bytes": rows * 8 * k,
            })
            shutil.rmtree(cache, ignore_errors=True)
    return out


def measure_blocks(args):
    rows = _rows_list(args.rows)[0]
    df, t = _ticks(rows)
    out = {"measurement": "block_costs", "env": C.env_meta(),
           "rows": rows, "conditions": "warm process, no cache",
           "cases": []}
    full = [r[0] for r in _time_reps(lambda: _w2_chain(t).compile(),
                                    args.reps)]
    full_ms = _median(full)
    out["full_ms"] = round(full_ms, 3)
    for br in (16384, 32768, 131072, 524288):
        holder = {}

        def run_blocks(br=br, holder=holder):
            qb = _w2_chain(t)
            out_tbl = qb.compile(block_rows=br)
            holder["q"] = qb
            return out_tbl

        runs = _time_reps(run_blocks, args.reps)
        ms = [r[0] for r in runs]
        rep = holder["q"].block_report() or {}
        out["cases"].append({
            "block_rows": br, "blocks": rep.get("blocks"),
            "blocked_ms": round(_median(ms), 3), "spread": _spread(ms),
            "extra_ms": round(_median(ms) - full_ms, 3),
            "reps": args.reps})
    return out


def _w2_chain(t):
    import numfast as nf
    a = nf.app()
    q = t.query()
    q = q.derive("r20", a.c("price").rolling("mean", 20))
    q = q.derive("r100", a.c("price").rolling("sum", 100))
    q = q.derive("sd50", a.c("price").rolling("stddev", 50))
    q = q.derive("e", a.c("price").ewm(alpha=0.25, adjust=False))
    q = q.derive("sh", a.c("price").shift(10))
    return q


def measure_source(args):
    rows_list = _rows_list(args.rows)
    out = {"measurement": "source_costs", "env": C.env_meta(),
           "reps": args.reps,
           "conditions": ("fresh process per point is NOT used; each format "
                          "is opened `reps` times after one warmup in this "
                          "process; OS file cache warm; no cold-disk claim"),
           "cases": []}
    import pandas as pd
    import numfast as nf
    for rows in rows_list:
        p = C.artifacts("w2_src", rows)
        csv, nfs = p["csv"], p["nfs"]
        cache = p["cache"]
        shutil.rmtree(cache, ignore_errors=True)
        # NFS prepared open
        runs = _time_reps(lambda: nf.open(str(nfs)), args.reps)
        nfs_ms = [r[0] for r in runs]
        # CSV import
        runs = _time_reps(
            lambda: nf.from_pandas(pd.read_csv(csv, parse_dates=["ts"])),
            args.reps)
        csv_ms = [r[0] for r in runs]
        # prepared representation (build once, then open). The ts column is
        # declared: the strict CSV reader refuses to guess a datetime.
        ip = {"schema": {"ts": "timestamp", "price": "float64",
                          "volume": "float64", "symbol": "int32"}}
        nf.prepare(str(csv), import_params=ip, cache_dir=str(cache))
        runs = _time_reps(
            lambda: nf.cache_open(str(csv), import_params=ip,
                                  cache_dir=str(cache)), args.reps)
        prep_ms = [r[0] for r in runs]
        df = pd.read_csv(csv, parse_dates=["ts"])
        runs = _time_reps(lambda: nf.from_pandas(df), args.reps)
        mem_ms = [r[0] for r in runs]
        out["cases"].append({
            "rows": rows,
            # The logical source size the x-axis of the source curve uses:
            # the real CSV bytes, not an assumed bytes-per-row.
            "csv_bytes": os.path.getsize(csv),
            "source": {
                "nfs": [round(_median(nfs_ms), 3), _spread(nfs_ms)],
                "csv": [round(_median(csv_ms), 3), _spread(csv_ms)],
                "prepared": [round(_median(prep_ms), 3), _spread(prep_ms)],
                "memory": [round(_median(mem_ms), 3), _spread(mem_ms)],
            },
            "reps": args.reps,
        })
        shutil.rmtree(cache, ignore_errors=True)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--case", default=None,
                    choices=("ops", "cache", "blocks", "source"))
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--rows", default="1000000,4000000")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    groups = {"ops": measure_ops, "cache": measure_cache,
              "blocks": measure_blocks, "source": measure_source}
    if a.case:
        res = groups[a.case](a)
    elif a.all:
        res = {"measurement": "all", "env": C.env_meta(),
               "groups": {}}
        import subprocess
        for name in groups:
            proc = subprocess.run(
                [sys.executable, __file__, "--case", name,
                 "--rows", a.rows, "--reps", str(a.reps)],
                capture_output=True, text=True,
                env=dict(__import__("os").environ))
            if proc.returncode != 0:
                raise SystemExit(f"group {name} failed:\n{proc.stderr[-3000:]}")
            res["groups"][name] = json.loads(proc.stdout.splitlines()[-1])
    else:
        ap.error("pass --case or --all")
        return
    text = json.dumps(res, indent=1, sort_keys=True, default=str)
    if a.out:
        C.write_json(a.out, res)
    print(text)


if __name__ == "__main__":
    main()
