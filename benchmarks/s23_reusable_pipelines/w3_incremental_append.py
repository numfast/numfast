# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""W3 -- Incremental append: full rebuild vs incremental vs cache reuse.

A prepared series grows by appends of 200k rows (prefix-stable: the appended
frame is a true extension of the previous one). For every step the same chain
runs twice:

  full    a fresh chain over the whole prefix, no cache (what a rebuild costs)
  incr    block execution with the per-block stage cache, so only blocks whose
          slice (or carried state) changed are recomputed

The JSON records the per-step block accounting: blocks executed, blocks
reused, rows recomputed and rows reused. The answer of every incremental run
is compared with the full rebuild of the same prefix, exactly.
"""
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C

BASE = 1_000_000
STEP = 200_000
STEPS = 2
BLOCK = 262144
STAGES = 1


def _paths():
    return C.artifacts("w3", BASE + STEP * STEPS)


def _chain(t, materialize=("sd500",)):
    import numfast as nf
    a = nf.app()
    q = t.query()
    q = q.derive("r50", a.c("price").rolling("mean", 50))
    q = q.derive("sd500", a.c("price").rolling("stddev", 500))
    q = q.derive("r200", a.c("price").rolling("sum", 200))
    q = q.derive("e", a.c("price").ewm(alpha=0.2, adjust=False))
    q = q.derive("sh", a.c("price").shift(5))
    return q.materialize(*materialize)


def run_case(case, args):
    import_ms, _ = C.time_call(lambda: __import__("numfast"))
    import numfast as nf
    import pandas as pd
    p = _paths()
    df = pd.read_csv(p["csv"], parse_dates=["ts"])
    out = {"case": case, "import_ms": round(import_ms, 1), "steps": []}
    nfs_path = str(p["nfs"])
    full_nfs = nf.open(nfs_path)
    for step in range(STEPS + 1):
        rows = BASE + step * STEP
        sub = df.iloc[:rows]
        t = nf.from_pandas(sub)
        # 1) full rebuild of this prefix (no cache)
        qf = _chain(t)
        full_ms, full_out = C.time_call(lambda: qf.compile())
        full_answer = C.answer_sha(full_out.to_pandas())
        # 2) incremental, if this case keeps the cache
        inc = None
        if case in ("incr", "repeat"):
            q = _chain(t).using_cache(str(p["cache"]), min_rows=4096,
                                     min_bytes=4096, policy="explicit")
            inc_ms, inc_out = C.time_call(
                lambda: q.compile(block_rows=BLOCK))
            rep = q.block_report()
            per = rep["per_block"]
            recomputed = [b for b in per if b["cache_hits"] < STAGES]
            inc = {
                "ms": round(inc_ms, 1),
                "blocks": rep["blocks"],
                "blocks_recomputed": len(recomputed),
                "blocks_reused": rep["blocks"] - len(recomputed),
                "rows_recomputed": sum(b["rows"] for b in recomputed),
                "rows_reused": rows - sum(b["rows"] for b in recomputed),
                "hits": rep["hits"], "misses": rep["misses"],
                "written": rep["written"],
                "bytes_read": rep["bytes_read"],
                "bytes_written": rep["bytes_written"],
                "answer_matches_full": C.answer_sha(
                    inc_out.to_pandas()) == full_answer,
            }
        out["steps"].append({
            "rows": rows,
            "full_ms": round(full_ms, 1),
            "full_answer": full_answer,
            "incremental": inc,
            "nfs": C.nfs_stats(full_nfs) if step == 0 else {},
        })
        print(f"  step {rows}: full {full_ms:.0f} ms"
              + (f", incr {inc['ms']} ms ({inc['blocks_recomputed']} blocks)"
                 if inc else ""), flush=True)
    out["peak_rss_mb"] = round(C.peak_rss_mb(), 1)
    C.child_emit(out)


def run_all(args):
    p = _paths()
    shutil.rmtree(p["cache"], ignore_errors=True)
    out = {"workload": "W3", "base_rows": BASE, "append_rows": STEP,
           "appends": STEPS, "block_rows": BLOCK,
           "input_sha256": p["csv_sha256"],
           "env": C.env_meta(), "cases": {}}
    script = os.path.abspath(__file__)
    for case in ("full", "incr", "repeat"):
        out["cases"][case] = C.run_child(script, case)
        if case == "full":
            # a full-rebuild-only case writes nothing; the cache is empty
            pass
    # answers: every incremental step must equal the full rebuild
    checks = []
    incr = out["cases"]["incr"]["steps"]
    for st in incr:
        if st["incremental"] is not None:
            checks.append(st["incremental"]["answer_matches_full"])
    out["incremental_equals_full"] = all(checks) and bool(checks)
    incr_ms = [st["incremental"]["ms"] for st in incr
               if st["incremental"] is not None]
    full_ms = [st["full_ms"] for st in incr]
    out["totals"] = {
        "full_ms": round(sum(full_ms), 1),
        "incremental_ms": round(sum(incr_ms), 1),
        "saved_pct": (round(100.0 * (1 - sum(incr_ms) / sum(full_ms)), 1)
                      if sum(full_ms) else None),
    }
    C.write_json(C.ROOT / "results" / "w3_incremental_append.json", out)
    print(C.table_markdown(
        [{"rows": st["rows"], "full": st["full_ms"],
          "incr": (st["incremental"] or {}).get("ms"),
          "blocks_recomputed": (st["incremental"] or {}).get(
              "blocks_recomputed")}
         for st in incr], ["rows", "full", "incr", "blocks_recomputed"]))
    return out


if __name__ == "__main__":
    args = C.case_parser("W3 incremental append").parse_args()
    if args.case:
        run_case(args.case, args)
    else:
        run_all(args)
