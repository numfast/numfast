# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""W1 -- large time-series pipeline: rerun, parameter change, six strategies.

The S23 W2 workload (1M-row ticks, prepared NFS source, a rolling/EWM chain of
five stages) driven by one deterministic 20-step script, executed once per
strategy in a fresh process:

  step  1-5   the same pipeline (window 100)
  step  6-10  one window parameter changed (100 -> 101)
  step 11-15  back to 100 (another invalidation)
  step 16-20  the same pipeline

Strategies, all producing the SAME answer digest at every step:

  recompute        no cache, whole array
  materialize      stage cache, every marked stage explicitly materialized
  fixed            the S23 fixed planner (policy auto, min_rows/min_bytes)
  chunked          block execution, no cache
  chunked_cached   block execution + per-block stage cache
  adaptive         `compile(adaptive=...)`: the planner alone decides
                   (the chain is built without materialize() marks)

The run is recorded step by step; totals at 1/2/5/10/20 runs are prefix
sums of the same run, so every strategy is compared at equal N. The adaptive
strategy is told the horizon of the whole script (20) as an explicit
instruction -- regret at earlier prefixes then shows exactly what an
over-materialized early choice costs, instead of hiding it.

Held-out: this pipeline is NOT used to build the cost profile (that is
measure_ops.py's micro-measurements); `--rows` other than the default
demonstrates behaviour at a size the op measurements interpolate.
"""
import argparse
import json
import os
import shutil
import sys

import numpy as np

import common as C

STEPS = 20
PARAM_STEPS = {6: 101, 11: 100}   # step -> window after that step
CACHE_CASES = ("materialize", "fixed", "chunked_cached", "adaptive")
CASES = ("recompute", "materialize", "fixed", "chunked", "chunked_cached",
         "adaptive")


def _paths(rows):
    return C.artifacts("w1_s24", rows)


def _window_at(step):
    w = 100
    for s in sorted(PARAM_STEPS):
        if step >= s:
            w = PARAM_STEPS[s]
    return w


def _chain(t, window, marks):
    import numfast as nf
    a = nf.app()
    q = t.query()
    q = q.derive("r20", a.c("price").rolling("mean", 20))
    if marks:
        q = q.materialize("r20")
    q = q.derive("r100", a.c("price").rolling("sum", window))
    if marks:
        q = q.materialize("r100")
    q = q.derive("sd50", a.c("price").rolling("stddev", 50))
    if marks:
        q = q.materialize("sd50")
    q = q.derive("e", a.c("price").ewm(alpha=0.25, adjust=False))
    if marks:
        q = q.materialize("e")
    q = q.derive("sh", a.c("price").shift(10))
    return q


def _run_step(case, step, t, cache):
    import numfast as nf
    window = _window_at(step)
    marks = case in ("materialize", "fixed", "chunked_cached")
    q = _chain(t, window, marks)
    rec = {"step": step, "window": window}
    if case == "recompute":
        ms, out = C.time_call(lambda: q.compile())
    elif case == "materialize":
        ms, out = C.time_call(
            lambda: q.compile(cache=cache, policy="explicit"))
    elif case == "fixed":
        ms, out = C.time_call(
            lambda: q.compile(cache=cache, policy="auto", min_rows=4096,
                              min_bytes=4096))
    elif case == "chunked":
        ms, out = C.time_call(lambda: q.compile(block_rows=32768))
    elif case == "chunked_cached":
        ms, out = C.time_call(
            lambda: q.compile(cache=cache, policy="explicit",
                              block_rows=32768))
    elif case == "adaptive":
        ms, out = C.time_call(
            lambda: q.compile(adaptive={"expected_runs": STEPS,
                                        "ram_budget_mb": 4096},
                              cache_dir=cache))
    else:
        raise ValueError(case)
    rec["wall_ms"] = round(ms, 3)
    rec["answer"] = C.answer_sha(out.to_pandas())
    rep = q.cache_report() or {}
    counts = rep.get("counts") or {}
    if case == "adaptive":
        ad = q.adaptive_report() or {}
        pl = ad.get("pipeline") or {}
        wrote = int(rep.get("bytes_written") or 0) > 0
        # Predicted cost of THIS run, not of the whole horizon: a run that
        # writes pays the build, a run that hits pays the read. Comparing a
        # 20-run total with one run's wall time was the old error.
        pred_run = pl.get("first_run_ms") if wrote else pl.get("later_run_ms")
        if pred_run is None:
            pred_run = pl.get("chosen_ms")
        rec["adaptive"] = {
            "predicted_ms": pl.get("chosen_ms"),
            "predicted_run_ms": pred_run,
            "wrote": wrote,
            "mode": (ad.get("chunking") or {}).get("mode"),
            "policy": (ad.get("knobs") or {}).get("policy"),
            "chosen": ad.get("plan"),
            "gain_ms": pl.get("gain_ms"),
            "unknown": len(ad.get("unknown") or ()),
            "explain_known": bool((ad.get("profile") or {}).get("known")),
            "ram_estimate_bytes": (ad.get("budget") or {}).get(
                "ram_estimate_bytes"),
        }
        rec["prediction_error_pct"] = (
            None if rec["adaptive"]["predicted_run_ms"] in (None, 0)
            else round(100.0 * (ms - rec["adaptive"]["predicted_run_ms"])
                       / rec["adaptive"]["predicted_run_ms"], 2))
    rec.update({
        "hits": counts.get("hits"), "misses": counts.get("misses"),
        "jobs_skipped": counts.get("jobs_skipped"),
        "bytes_read": rep.get("bytes_read"),
        "bytes_written": rep.get("bytes_written"),
        "phases_ms": rep.get("elapsed_ms"),
        "stage_states": {s["out"]: (s.get("state") or s.get("states"))
                         for s in rep.get("stages", [])},
    })
    brep = q.block_report() or {}
    rec.update({"blocks": brep.get("blocks"), "block_hits": brep.get("hits"),
                "block_misses": brep.get("misses"),
                "block_ms": (brep.get("elapsed_ms") or {}).get("total")})
    return rec


def run_case(case, args):
    import_ms, _ = C.time_call(lambda: __import__("numfast"))
    import numfast as nf
    p = _paths(args.rows)
    cache = str(p["cache"])
    source_ms, t = C.time_call(lambda: nf.open(str(p["nfs"])))
    steps = []
    for step in range(1, STEPS + 1):
        steps.append(_run_step(case, step, t, cache))
    walls = [s["wall_ms"] for s in steps]
    points = [1, 2, 5, 10, 20]
    C.child_emit({
        "case": case, "rows": args.rows,
        "input_sha256": p["csv_sha256"],
        "import_ms": round(import_ms, 1),
        "source_ms": round(source_ms, 1),
        "peak_rss_mb": round(C.peak_rss_mb(), 1),
        "steps": steps,
        "prefix_ms": {str(k): round(float(sum(walls[:k])), 3)
                      for k in points},
        "answers": [s["answer"] for s in steps],
    })


def run_all(args):
    p = _paths(args.rows)
    shutil.rmtree(p["cache"], ignore_errors=True)
    out = {"workload": "W1-time-series", "rows": args.rows,
           "steps": STEPS, "param_steps": {str(k): v for k, v in
                                          PARAM_STEPS.items()},
           "input_sha256": p["csv_sha256"],
           "nfs_sha256": C.sha256_file(p["nfs"]),
           "env": C.env_meta(), "cases": {}}
    script = os.path.abspath(__file__)
    for case in CASES:
        shutil.rmtree(p["cache"], ignore_errors=True)
        out["cases"][case] = C.run_child(script, case,
                                        extra=["--rows", str(args.rows)])
    # Regret needs the FULL competitor set: computed while the cases run one
    # by one it compares against whoever happened to finish already.
    for case, r in out["cases"].items():
        best = {k: min(c["prefix_ms"][str(k)] for c in out["cases"].values())
                for k in (1, 2, 5, 10, 20)}
        r["regret"] = {str(k): (round((r["prefix_ms"][str(k)] - best[k])
                                     / best[k], 4) if best[k] else None)
                       for k in (1, 2, 5, 10, 20)}
        print(f"  {case}: " + ", ".join(
            f"N={k} {r['prefix_ms'][str(k)]:.0f} ms" for k in (1, 2, 5, 10, 20)),
            flush=True)
    # Predicted vs actual for the adaptive case, per step: the predicted
    # cost of THAT run next to its wall time.
    steps = out["cases"]["adaptive"]["steps"]
    pairs = [{"step": s["step"],
              "predicted_run_ms": (s.get("adaptive") or {}).get(
                  "predicted_run_ms"),
              "wall_ms": s["wall_ms"],
              "error_pct": s.get("prediction_error_pct")}
             for s in steps]
    errs = [abs(p["error_pct"]) for p in pairs if p["error_pct"] is not None]
    out["adaptive_prediction"] = {
        "pairs": pairs,
        "runs": len(pairs),
        "mean_abs_error_pct": (round(sum(errs) / len(errs), 2) if errs
                               else None),
        "note": ("predicted run = first_run_ms when the run wrote, else "
                 "later_run_ms; the horizon total is kept separately as "
                 "predicted_ms"),
    }
    # The same 20 answers in every strategy: a fast wrong answer is not a plan.
    digests = {a for c in out["cases"].values() for a in c["answers"]}
    per_step = []
    for i in range(STEPS):
        s = {c["answers"][i] for c in out["cases"].values()}
        per_step.append(len(s) == 1)
    out["all_answers_agree_per_step"] = all(per_step)
    out["distinct_answers"] = len(digests)
    # The parameter change really changes the answer (a negative control).
    out["param_change_changes_answer"] = (
        out["cases"]["recompute"]["answers"][0]
        != out["cases"]["recompute"]["answers"][5])
    best_at = {}
    for k in (1, 2, 5, 10, 20):
        vals = {c: out["cases"][c]["prefix_ms"][str(k)] for c in CASES}
        best_at[str(k)] = min(vals, key=vals.get)
    out["best_strategy"] = best_at
    C.write_json(C.ROOT / "results" / f"w1_time_series_{args.rows}.json", out)
    return out


if __name__ == "__main__":
    ap = C.case_parser("W1 adaptive time-series pipeline")
    a = ap.parse_args()
    if a.case:
        run_case(a.case, a)
    else:
        run_all(a)
