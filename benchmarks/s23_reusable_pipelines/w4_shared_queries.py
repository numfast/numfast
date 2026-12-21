# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""W4 -- Shared dataset, multiple queries.

One 1M-row table is used by six independent analytical queries (five window
chains over different columns plus one grouped aggregate). Three strategies:

  separate        every query re-ingests the DataFrame (from_pandas again:
                  dictionary, validity and column copies rebuilt each time)
  shared          one Table, six query chains over it
  shared_cached   one Table, six chains with the stage cache, so a stage
                  another query already materialized is reused

Total time, per-query time and peak RSS are recorded; every query's answer
digest must be identical across strategies.
"""
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C

QUERIES = ("Q1", "Q2", "Q3", "Q4", "Q5", "Q6")


def _paths():
    return C.artifacts("w4", 1_000_000)


def _one(nf, t, name, cache=None):
    """Build and run query `name` on table `t`; returns (ms, digest)."""
    a = nf.app()

    def build_and_run():
        q = t.query()
        if cache is not None:
            q = q.using_cache(cache, min_rows=4096, min_bytes=4096)
        if name == "Q1":
            q = q.derive("r", a.c("price").rolling("mean", 20))
            q = q.materialize("r")
            agg = q.group("symbol", {"r": ("mean",)})
        elif name == "Q2":
            q = q.derive("r", a.c("price").rolling("sum", 100))
            q = q.materialize("r")
            agg = q
        elif name == "Q3":
            q = q.derive("r", a.c("price").ewm(alpha=0.2, adjust=False))
            q = q.materialize("r")
            agg = q
        elif name == "Q4":
            q = q.derive("r", a.c("price").rolling("stddev", 50))
            q = q.materialize("r")
            agg = q
        elif name == "Q5":
            q = q.derive("r", a.c("volume").rolling("mean", 50))
            q = q.materialize("r")
            agg = q.group("symbol", {"r": ("sum", "count")})
        else:
            q = q.derive("r", a.c("price").rolling("max", 200))
            q = q.materialize("r")
            agg = q
        return agg.compile()

    ms, out = C.time_call(build_and_run)
    return ms, C.answer_sha(out.to_pandas())


def run_case(case, args):
    import_ms, _ = C.time_call(lambda: __import__("numfast"))
    import numfast as nf
    import pandas as pd
    p = _paths()
    df = pd.read_csv(p["csv"], parse_dates=["ts"])
    cache = str(p["cache"]) if case == "shared_cached" else None
    per = {}
    answers = {}
    if case == "separate":
        total_ingest = 0.0
        for name in QUERIES:
            ims, t = C.time_call(lambda: nf.from_pandas(df))
            total_ingest += ims
            ms, ans = _one(nf, t, name, None)
            per[name] = ms
            answers[name] = ans
        ingest_ms = total_ingest
    else:
        ingest_ms, t = C.time_call(lambda: nf.from_pandas(df))
        for name in QUERIES:
            ms, ans = _one(nf, t, name, cache)
            per[name] = ms
            answers[name] = ans
    C.child_emit({
        "case": case,
        "import_ms": round(import_ms, 1),
        "ingest_ms": round(ingest_ms, 1),
        "query_ms": {k: round(v, 1) for k, v in per.items()},
        "work_ms": round(ingest_ms + sum(per.values()), 1),
        "peak_rss_mb": round(C.peak_rss_mb(), 1),
        "answers": answers,
    })


CASES = ("separate", "shared", "shared_cached")


def run_all(args):
    p = _paths()
    shutil.rmtree(p["cache"], ignore_errors=True)
    out = {"workload": "W4", "rows": args.rows, "queries": list(QUERIES),
           "input_sha256": p["csv_sha256"], "env": C.env_meta(), "cases": {}}
    script = os.path.abspath(__file__)
    for case in CASES:
        res = []
        for i in range(3):
            r = C.run_child(script, case)
            r["run"] = i + 1
            res.append(r)
            print(f"  {case} run {i + 1}/3: {r['work_ms']:.0f} ms",
                  flush=True)
        work = [r["work_ms"] for r in res]
        answers = res[-1]["answers"]
        out["cases"][case] = {
            "runs": res,
            "work_ms_median": C.median(work),
            "ingest_ms": res[-1]["ingest_ms"],
            "query_ms": res[-1]["query_ms"],
            "rss_mb_median": C.median([r["peak_rss_mb"] for r in res]),
            "answers": answers,
        }
    digests = [{k: v for k, v in c["answers"].items()}
               for c in out["cases"].values()]
    out["answers_agree"] = all(d == digests[0] for d in digests)
    base = out["cases"]["separate"]["work_ms_median"]
    for case in CASES:
        w = out["cases"][case]["work_ms_median"]
        out["cases"][case]["speedup_vs_separate"] = (
            round(base / w, 3) if w else None)
    C.write_json(C.ROOT / "results" / "w4_shared_queries.json", out)
    print(C.table_markdown(
        [{"case": c, "work": out["cases"][c]["work_ms_median"],
          "rss": out["cases"][c]["rss_mb_median"],
          "speedup": out["cases"][c]["speedup_vs_separate"]}
         for c in CASES], ["case", "work", "rss", "speedup"]))
    return out


if __name__ == "__main__":
    args = C.case_parser("W4 shared dataset queries").parse_args()
    if args.case:
        run_case(args.case, args)
    else:
        run_all(args)
