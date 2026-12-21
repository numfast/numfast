# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""W1 -- Large time series, repeated analytics: which layer removes what?

The same end-to-end analytical chain is run in fresh processes under four
setups, each repeated 1/2/5/10/20 times:

  csv_plain          read the CSV and compute every run
  nfs_prepared       open the prepared NFS file (nf.save once) and compute
  nfs_compute_cache  open NFS and compute with the persistent stage cache
                     (run 1 builds it, later runs reuse the window stages)
  nfs_blocked        open NFS, execute in blocks with the stage cache

The metric is the FULL time to the final answer, including the first compute
and the cost of saving intermediates. The OS file cache is warm in every
case (never dropped -- no cold-disk claim); what differs is which layers
above it do work. Break-even N* is computed against both baselines.
"""
import os
import shutil
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C

import pandas as pd


DAY = 24 * 3600 * 1_000_000
T0 = pd.Timestamp(0)
T1 = pd.Timestamp(0) + pd.Timedelta(days=90)


def _tables():
    """Paths of the W1 artifacts (created by the parent once)."""
    d = C.tmp_root() / "w1"
    return {"dir": d, "csv": d / "ticks.csv", "nfs": d / "ticks.nfs",
            "cache": d / "cache"}


def _chain(t, use_cache_spec=False):
    import numfast as nf
    a = nf.app()
    q = t.query()
    q = q.filter(a.c("ts") >= T0).filter(a.c("ts") < T1)
    q = q.sort("ts")
    q = q.derive("r50", a.c("price").rolling("mean", 50))
    q = q.materialize("r50")
    q = q.derive("sd100", a.c("price").rolling("stddev", 100))
    q = q.materialize("sd100")
    q = q.derive("mx100", a.c("price").rolling("max", 100))
    q = q.materialize("mx100")
    q = q.derive("e", a.c("price").ewm(alpha=0.2, adjust=True))
    q = q.materialize("e")
    q = q.derive("v50", a.c("volume").rolling("sum", 50))
    q = q.materialize("v50")
    q = q.derive("lag", a.c("price").shift(10))
    q = q.derive("day", a.c("ts").dt_extract("day"))
    return q


def _load(kind):
    import numfast as nf
    p = _tables()
    t0 = time.perf_counter()
    if kind == "csv":
        df = __import__("pandas").read_csv(p["csv"], parse_dates=["ts"])
        t = nf.from_pandas(df)
    else:
        t = nf.open(str(p["nfs"]))
    return t, (time.perf_counter() - t0) * 1000.0


def run_case(case, args):
    t_import = time.perf_counter()
    import numfast as nf
    import_ms = (time.perf_counter() - t_import) * 1000.0
    p = _tables()
    kind = "csv" if case == "csv_plain" else "nfs"
    t, source_ms = _load(kind)
    a = nf.app()
    q = _chain(t)
    if case in ("nfs_compute_cache", "nfs_compute_verify"):
        q = q.using_cache(str(p["cache"]), min_rows=4096, min_bytes=4096)
    if case == "nfs_compute_verify":
        t_b = time.perf_counter()
        out = q.compile(verify="payload")
        compile_ms = (time.perf_counter() - t_b) * 1000.0
    else:
        t_b = time.perf_counter()
        out = q.compile()
        compile_ms = (time.perf_counter() - t_b) * 1000.0
    # final aggregation on the produced chain (eager, always executed)
    t_g = time.perf_counter()
    agg = q.group(["day"], {"r50": ("mean",), "v50": ("sum",)}).compile()
    group_ms = (time.perf_counter() - t_g) * 1000.0
    rep = q.cache_report() or {}
    counts = rep.get("counts") or {}
    C.child_emit({
        "case": case,
        "import_ms": round(import_ms, 1),
        "source_ms": round(source_ms, 1),
        "compile_ms": round(compile_ms, 1),
        "group_ms": round(group_ms, 1),
        "work_ms": round(source_ms + compile_ms + group_ms, 1),
        "peak_rss_mb": round(C.peak_rss_mb(), 1),
        "answer": C.answer_sha(agg.to_pandas()),
        "nfs": C.nfs_stats(t),
        "cache_hits": counts.get("hits", 0),
        "cache_misses": counts.get("misses", 0),
        "jobs_skipped": counts.get("jobs_skipped", 0),
        "cache_bytes_written": rep.get("bytes_written", 0),
        "cache_bytes_read": rep.get("bytes_read", 0),
    })


CASES = ("csv_plain", "nfs_prepared", "nfs_compute_cache",
         "nfs_compute_verify")


def run_all(args):
    p = C.artifacts("w1", args.rows)
    shutil.rmtree(p["cache"], ignore_errors=True)
    points = C.parse_repeats(args.repeats)
    runs = max(points)
    out = {"workload": "W1", "rows": args.rows,
           "input_sha256": p["csv_sha256"],
           "nfs_sha256": C.sha256_file(p["nfs"]),
           "env": C.env_meta(), "repeats_requested": points, "cases": {}}
    script = os.path.abspath(__file__)
    for case in CASES:
        res = []
        for i in range(runs):
            r = C.run_child(script, case)
            r["run"] = i + 1
            res.append(r)
            print(f"  {case} run {i + 1}/{runs}: {r['work_ms']:.0f} ms",
                  flush=True)
        work = [r["work_ms"] for r in res]
        warm = work[1:] or work
        answers = {r["answer"] for r in res}
        out["cases"][case] = {
            "runs": res,
            "work_ms_median": C.median_at(work, points),
            "warm_ms_median": C.median_at(warm, [n - 1 for n in points
                                                if n > 1]),
            "rss_mb_median": C.median_at([r["peak_rss_mb"] for r in res],
                                         points),
            "answer_digests": sorted(answers),
            "answer_stable": len(answers) == 1,
        }
    all_answers = {a for c in out["cases"].values()
                   for a in c["answer_digests"]}
    out["cases_agree"] = len(all_answers) == 1
    out["answer"] = sorted(all_answers)[0] if len(all_answers) == 1 else None
    for case in CASES:
        c = out["cases"][case]
        c["break_even_vs_csv"] = _breakeven(
            out["cases"]["csv_plain"], c)
        c["break_even_vs_nfs"] = _breakeven(
            out["cases"]["nfs_prepared"], c)
    out["layers"] = {
        "os_file_cache": "warm for every case (files were just written); "
                         "no case is a cold-disk read",
        "nfs_page_cache": "per handle, see the nfs counters of each run",
        "dataset_cache": "not used in W1 (the NFS file is opened directly)",
        "compute_cache": "nfs_compute_cache / nfs_blocked only",
        "ram_buffers": "peak RSS per run",
    }
    C.write_json(C.ROOT / "results" / "w1_repeated_analytics.json", out)
    print(C.table_markdown(
        [{"case": c, "work": out["cases"][c]["work_ms_median"]
          [str(max(points))], "rss": out["cases"][c]["rss_mb_median"]
          [str(max(points))], "N_csv": out["cases"][c]["break_even_vs_csv"]}
         for c in CASES], ["case", "work", "rss", "N_csv"]))
    return out


def _breakeven(base, case):
    """Reuses until the initial build is paid back (rounded up, >=1)."""
    try:
        import math
        base_ms = min(base["work_ms_median"].values())
        case_ms = min(case["work_ms_median"].values())
        first = case["runs"][0]["work_ms"]
        save = base_ms - case_ms
        if save <= 0:
            return None
        return int(math.ceil(first / save))
    except (KeyError, IndexError):
        return None


if __name__ == "__main__":
    args = C.case_parser("W1 repeated analytics").parse_args()
    if args.case:
        run_case(args.case, args)
    else:
        run_all(args)
