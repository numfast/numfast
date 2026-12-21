# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""W3 -- append: incremental block reuse vs a full rebuild, with the cost rule.

A 1M-row chain is built once under the per-block stage cache, then rows are
appended four times. At every step:

  full      whole-array execution, no cache (the rebuild baseline)
  incr      block execution against the cache built by earlier steps
            (unchanged prefix blocks hit; the changed tail recomputes)

The adaptive rule (``adaptive_incremental``) predicts, from the measured cost
model, which one is cheaper BEFORE either runs; the artifact records the
prediction and the actual winner. The point S23 established and this file
re-measures is that "fewer rows recomputed" is not a speedup: the per-block
entry writes and the republish can cost more than the rebuild.
"""
import os
import shutil
import sys

import numpy as np
import pandas as pd

import common as C

BASE_ROWS = 1_000_000
APPEND_ROWS = 200_000
APPENDS = 4
BLOCK_ROWS = 262144


def _df(rows, seed=42):
    rng = np.random.default_rng(seed)
    x = rng.random(rows)
    x[rng.random(rows) < 0.05] = np.nan
    return pd.DataFrame({"x": x,
                         "k": rng.integers(0, 8, rows).astype(np.int32)})


def _chain(t, marks=False):
    import numfast as nf
    a = nf.app()
    q = t.query()
    q = q.derive("r20", a.c("x").rolling("mean", 20))
    q = q.derive("e", a.c("x").ewm(alpha=0.25, adjust=False))
    q = q.derive("s", a.c("x").rolling("sum", 50))
    if marks:
        # The incremental run is a CACHED blocked run: without targets an
        # explicit policy would neither read nor write anything.
        q = q.materialize("r20", "e", "s")
    return q


def run_case(case, args):
    import_ms, _ = C.time_call(lambda: __import__("numfast"))
    import numfast as nf
    cache = str(C.tmp_root() / "w3_cache")
    shutil.rmtree(cache, ignore_errors=True)
    df = _df(BASE_ROWS)
    t = nf.from_pandas(df)
    steps = []
    for k in range(APPENDS + 1):
        if k:
            add = _df(APPEND_ROWS, seed=100 + k)
            df = pd.concat([df, add], ignore_index=True)
            t = nf.from_pandas(df)
        nrows = len(df)
        # The decision BEFORE execution, from the cost model only.
        q_dec = _chain(t)
        decision = nf.get_kernel().alias["adaptive_incremental"](
            q_dec.jobs(), nrows, BLOCK_ROWS,
            appended_rows=(0 if k == 0 else APPEND_ROWS),
            changed_block=(None if k == 0 else
                           (nrows - APPEND_ROWS) // BLOCK_ROWS),
            cache_dir=cache)
        full_ms, full_out = C.time_call(lambda: _chain(t).compile())
        q = _chain(t, marks=True)
        incr_ms, incr_out = C.time_call(
            lambda: q.compile(cache=cache, policy="explicit",
                              block_rows=BLOCK_ROWS))
        brep = q.block_report() or {}
        rep = q.cache_report() or {}
        counts = rep.get("counts") or {}
        # pandas equality treats NaN as equal and compares dtypes exactly
        eq = full_out.to_pandas().equals(incr_out.to_pandas())
        steps.append({
            "rows": nrows, "appended": (0 if k == 0 else APPEND_ROWS),
            "full_ms": round(full_ms, 3),
            "incremental_ms": round(incr_ms, 3),
            "actual_winner": ("incremental" if incr_ms < full_ms else "full"),
            "predicted": decision.get("chosen"),
            "predicted_winner": {"recompute": "full",
                                 "incremental": "incremental"}.get(
                                     decision.get("chosen")),
            "predicted_known": decision.get("known"),
            "predicted_incremental_ms": decision.get("incremental_ms"),
            "predicted_full_ms": decision.get("full_ms"),
            "predicted_breakdown": decision.get("breakdown"),
            "predicted_reason": decision.get("reason"),
            "block_hits": brep.get("hits"), "block_misses": brep.get("misses"),
            "blocks": brep.get("blocks"),
            "cache_hits": counts.get("hits"),
            "cache_misses": counts.get("misses"),
            "bytes_written": rep.get("bytes_written"),
            "answers_equal": bool(eq),
        })
        print(f"  step {k}: rows={nrows} full={full_ms:.0f} "
              f"incr={incr_ms:.0f} predicted={decision.get('chosen')} "
              f"actual={steps[-1]['actual_winner']}", flush=True)
    C.child_emit({
        "case": "append", "import_ms": round(import_ms, 1),
        "peak_rss_mb": round(C.peak_rss_mb(), 1),
        "base_rows": BASE_ROWS, "append_rows": APPEND_ROWS,
        "appends": APPENDS, "block_rows": BLOCK_ROWS,
        "steps": steps,
        "all_answers_equal": all(s["answers_equal"] for s in steps),
        "totals": {
            "full_ms": round(sum(s["full_ms"] for s in steps), 3),
            "incremental_ms": round(sum(s["incremental_ms"]
                                       for s in steps), 3),
            # The rule speaks "recompute/incremental", the measurement
            # speaks "full/incremental": compare the WINNERS, not the words
            # (comparing "recompute" with "full" scored every hit as wrong).
            "prediction_correct": sum(1 for s in steps
                                      if s["predicted_winner"]
                                      == s["actual_winner"]),
            "prediction_known": sum(1 for s in steps
                                    if s["predicted_known"]),
            "steps": len(steps),
        },
    })


def run_all(args):
    script = os.path.abspath(__file__)
    out = {"workload": "W3-append", "env": C.env_meta(),
           "base_rows": BASE_ROWS, "append_rows": APPEND_ROWS,
           "appends": APPENDS, "block_rows": BLOCK_ROWS, "cases": {}}
    r = C.run_child(script, "append")
    out["cases"]["append"] = r
    out["all_answers_equal"] = r["all_answers_equal"]
    out["totals"] = r["totals"]
    C.write_json(C.ROOT / "results" / "w3_incremental_append.json", out)
    print(C.table_markdown(
        [{"rows": s["rows"], "full": s["full_ms"],
          "incr": s["incremental_ms"], "predicted": s["predicted"],
          "actual": s["actual_winner"]} for s in r["steps"]],
        ["rows", "full", "incr", "predicted", "actual"]))
    return out


if __name__ == "__main__":
    ap = C.case_parser("W3 append: incremental vs rebuild")
    a = ap.parse_args()
    if a.case:
        run_case(a.case, a)
    else:
        run_all(a)
