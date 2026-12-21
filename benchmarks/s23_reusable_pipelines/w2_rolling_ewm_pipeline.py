# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""W2 -- Rolling/EWM pipeline: several sequential window ops on one source.

One source, five dependent stages, the same chain executed in fresh processes
under different strategies:

  full            whole array, no cache
  cached          whole array + stage cache (run 1 builds, later runs reuse)
  param_changed   one window parameter changed: only that stage may miss
  blocked         block execution (bounded intermediates), no cache
  blocked_cached  block execution + per-block stage cache

Every case must produce the same answer digest; the JSON records hits,
misses, pruned jobs, bytes and peak RSS per run.
"""
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C


def _paths():
    return C.artifacts("w2", 1_000_000)


def _chain(t, window=100, cache=None):
    import numfast as nf
    a = nf.app()
    if cache is not None:
        q = t.query().using_cache(cache, min_rows=4096, min_bytes=4096)
    else:
        q = t.query()
    q = q.derive("r20", a.c("price").rolling("mean", 20))
    q = q.materialize("r20")
    q = q.derive("r100", a.c("price").rolling("sum", window))
    q = q.materialize("r100")
    q = q.derive("sd50", a.c("price").rolling("stddev", 50))
    q = q.materialize("sd50")
    q = q.derive("e", a.c("price").ewm(alpha=0.25, adjust=False))
    q = q.materialize("e")
    q = q.derive("sh", a.c("price").shift(10))
    return q


def run_case(case, args):
    t_import = C.time_call(lambda: __import__("numfast"))
    import_ms = t_import[0]
    import numfast as nf
    p = _paths()
    source_ms, t = C.time_call(lambda: nf.open(str(p["nfs"])))
    window = 101 if case == "param_changed" else 100
    cache = (str(p["cache"])
             if case in ("cached", "param_changed", "blocked_cached")
             else None)
    q = _chain(t, window=window, cache=cache)
    if case in ("blocked", "blocked_cached"):
        ms, out = C.time_call(lambda: q.compile(block_rows=32768))
    else:
        ms, out = C.time_call(lambda: q.compile())
    rep = q.cache_report() or {}
    counts = rep.get("counts") or {}
    brep = q.block_report() or {}
    frame = out.to_pandas()
    C.child_emit({
        "case": case,
        "import_ms": round(import_ms, 1),
        "source_ms": round(source_ms, 1),
        "compute_ms": round(ms, 1),
        "work_ms": round(source_ms + ms, 1),
        "peak_rss_mb": round(C.peak_rss_mb(), 1),
        "answer": C.answer_sha(frame),
        "nfs": C.nfs_stats(t),
        "cache_hits": counts.get("hits", 0),
        "cache_misses": counts.get("misses", 0),
        "jobs_skipped": counts.get("jobs_skipped", 0),
        "cache_bytes_read": rep.get("bytes_read", 0),
        "cache_bytes_written": rep.get("bytes_written", 0),
        "stage_states": {s["out"]: s["state"] for s in rep.get("stages", [])},
        "blocks": brep.get("blocks"),
        "block_hits": brep.get("hits"),
        "block_misses": brep.get("misses"),
        "block_rows_executed": brep.get("rows"),
    })


CASES = ("full", "cached", "param_changed", "blocked", "blocked_cached")


def run_all(args):
    p = _paths()
    shutil.rmtree(p["cache"], ignore_errors=True)
    points = C.parse_repeats(args.repeats)
    runs = max(points)
    out = {"workload": "W2", "rows": args.rows,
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
        answers = {r["answer"] for r in res}
        out["cases"][case] = {
            "runs": res,
            "work_ms_median": C.median_at(work, points),
            "warm_ms_median": C.median_at(work[1:],
                                          [n - 1 for n in points if n > 1]),
            "rss_mb_median": C.median_at([r["peak_rss_mb"] for r in res],
                                         points),
            "answer_digests": sorted(answers),
            "answer_stable": len(answers) == 1,
        }
    comparable = [c for c in CASES if c != "param_changed"]
    all_answers = {a for c in comparable
                   for a in out["cases"][c]["answer_digests"]}
    out["cases_agree"] = len(all_answers) == 1
    out["answer"] = sorted(all_answers)[0] if len(all_answers) == 1 else None
    out["param_changed_answer_differs"] = (
        out["cases"]["param_changed"]["answer_digests"] != sorted(all_answers))
    pc = out["cases"]["param_changed"]["runs"][0]
    out["param_change"] = {
        "hits": pc["cache_hits"], "misses": pc["cache_misses"],
        "states": pc["stage_states"],
        "note": "only the r100 stage may miss: everything else shares its "
                "identity with the unchanged pipeline",
    }
    C.write_json(C.ROOT / "results" / "w2_rolling_ewm_pipeline.json", out)
    print(C.table_markdown(
        [{"case": c, "work": out["cases"][c]["work_ms_median"][str(max(points))],
          "rss": out["cases"][c]["rss_mb_median"][str(max(points))]}
         for c in CASES], ["case", "work", "rss"]))
    return out


if __name__ == "__main__":
    args = C.case_parser("W2 rolling/EWM pipeline").parse_args()
    if args.case:
        run_case(args.case, args)
    else:
        run_all(args)
