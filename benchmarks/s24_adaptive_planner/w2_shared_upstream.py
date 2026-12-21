# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""W2 -- tabular workload with one shared upstream stage.

One 1M-row table, one chain in which a single expensive stage ``u``
(rolling mean over price) is consumed by four downstream stages and by a
grouped aggregate. The whole-DAG cost is not the sum of the local choices:
``u`` is computed once per run no matter how many consumers it has, and
materializing it prunes the entire upstream subgraph for every consumer.

Strategies, rerun 20 times in one process (the cache persists between the
runs):

  recompute      no cache
  fixed          S23 fixed planner (policy auto, min_rows/min_bytes 4096)
  materialize_u  only the shared stage is marked
  materialize_all every stage is marked
  adaptive       no marks: the planner decides from the measured cost model

Every strategy must produce the same grouped answer at every run.
"""
import argparse
import os
import shutil
import sys

import common as C

STEPS = 20
CASES = ("recompute", "fixed", "materialize_u", "materialize_all", "adaptive")
CACHE_CASES = ("fixed", "materialize_u", "materialize_all", "adaptive")


def _paths():
    return C.artifacts("w2_s24", 1_000_000)


def _upstream(t, marks, cache=None, adaptive=None):
    """The chain BEFORE group(), with the cache spec installed first.

    group() executes eagerly, so a cache spec installed after it cannot
    reuse anything: both using_cache() and using_adaptive() must precede
    the group. The derives come first too: using_adaptive() plans the DAG
    that exists at that moment, and planning an empty chain is a no-op
    (every alternative 0.0 ms, nothing chosen).
    """
    import numfast as nf
    a = nf.app()
    q = t.query()
    q = q.derive("u", a.c("price").rolling("mean", 50))
    if "u" in marks:
        q = q.materialize("u")
    q = q.derive("a", a.c("u") * a.c("volume"))
    if "a" in marks:
        q = q.materialize("a")
    q = q.derive("b", a.c("u").rolling("sum", 100))
    if "b" in marks:
        q = q.materialize("b")
    q = q.derive("c", a.c("price") - a.c("u"))
    if "c" in marks:
        q = q.materialize("c")
    q = q.derive("d", a.c("u").shift(5))
    if "d" in marks:
        q = q.materialize("d")
    ledger = None
    if adaptive is not None:
        q = q.using_adaptive(adaptive, cache_dir=cache)
        # The ledger lives on this object; later derives spawn new chains
        # that do not inherit a diagnostic report.
        ledger = q.adaptive_report()
    elif cache is not None:
        q = q.using_cache(cache, policy=("explicit" if marks else "auto"),
                          min_rows=4096, min_bytes=4096)
    return q, ledger


def _run_step(case, t, cache):
    holder = {}

    def run():
        marks = {"u"} if case == "materialize_u" else (
            {"u", "a", "b", "c", "d"} if case == "materialize_all" else ())
        adaptive = ({"expected_runs": STEPS, "ram_budget_mb": 4096}
                    if case == "adaptive" else None)
        q, ledger = _upstream(t, marks,
                             cache=(None if case == "recompute" else cache),
                             adaptive=adaptive)
        holder["adaptive"] = ledger
        holder["q"] = q
        return q.group("symbol", {"u": ("mean",), "a": ("sum",),
                                  "b": ("max",)}).compile()

    # group() executes its own graph while the chain is built, so the build
    # is part of the measured work here (unlike W1, which has no eager op).
    ms, out = C.time_call(run)
    q = holder["q"]
    rec = {}
    if case == "adaptive":
        ad = holder.get("adaptive") or {}
        pl = ad.get("pipeline") or {}
        rec["adaptive"] = {
            "predicted_ms": pl.get("chosen_ms"),
            "predicted_first_run_ms": pl.get("first_run_ms"),
            "predicted_later_run_ms": pl.get("later_run_ms"),
            "mode": (ad.get("chunking") or {}).get("mode"),
            "policy": (ad.get("knobs") or {}).get("policy"),
            "plan": ad.get("plan"),
            "hits": len((ad.get("plan") or {}).get("hits") or ()),
            "writes": len((ad.get("plan") or {}).get("writes") or ()),
            "stages": len(ad.get("stages") or ()),
            "unknown": len(ad.get("unknown") or ()),
            "gain_ms": pl.get("gain_ms"),
            "ram_estimate_bytes": (ad.get("budget") or {}).get(
                "ram_estimate_bytes"),
            "alternatives": {x["name"]: x.get("ms")
                             for x in pl.get("alternatives") or []},
        }
        pred_run = (rec["adaptive"]["predicted_first_run_ms"]
                    if rec["adaptive"]["writes"]
                    else rec["adaptive"]["predicted_later_run_ms"])
        rec["predicted_run_ms"] = pred_run
        rec["prediction_error_pct"] = (
            None if pred_run in (None, 0)
            else round(100.0 * (ms - pred_run) / pred_run, 2))
    rec["wall_ms"] = round(ms, 3)
    rec["answer"] = C.answer_sha(out.to_pandas())
    rep = q.cache_report() or {}
    counts = rep.get("counts") or {}
    rec.update({"hits": counts.get("hits"), "misses": counts.get("misses"),
                "jobs_skipped": counts.get("jobs_skipped"),
                "bytes_read": rep.get("bytes_read"),
                "bytes_written": rep.get("bytes_written")})
    return rec


def run_case(case, args):
    import_ms, _ = C.time_call(lambda: __import__("numfast"))
    import numfast as nf
    p = _paths()
    source_ms, t = C.time_call(lambda: nf.open(str(p["nfs"])))
    cache = str(p["cache"])
    steps = [_run_step(case, t, cache) for _ in range(STEPS)]
    walls = [s["wall_ms"] for s in steps]
    points = [1, 2, 5, 10, 20]
    C.child_emit({
        "case": case, "import_ms": round(import_ms, 1),
        "source_ms": round(source_ms, 1),
        "peak_rss_mb": round(C.peak_rss_mb(), 1),
        "steps": steps,
        "prefix_ms": {str(k): round(float(sum(walls[:k])), 3)
                      for k in points},
        "answers": [s["answer"] for s in steps],
    })


def run_all(args):
    p = _paths()
    shutil.rmtree(p["cache"], ignore_errors=True)
    out = {"workload": "W2-shared-upstream", "rows": 1_000_000,
           "steps": STEPS, "env": C.env_meta(), "cases": {}}
    script = os.path.abspath(__file__)
    for case in CASES:
        shutil.rmtree(p["cache"], ignore_errors=True)
        out["cases"][case] = C.run_child(script, case)
    # Regret needs the FULL competitor set: computing it while the cases run
    # one by one compares against whoever happened to run already.
    for case, r in out["cases"].items():
        r["regret"] = {
            str(k): round(
                (r["prefix_ms"][str(k)]
                 - min(c["prefix_ms"][str(k)]
                       for c in out["cases"].values()))
                / min(c["prefix_ms"][str(k)]
                      for c in out["cases"].values()), 4)
            for k in (1, 2, 5, 10, 20)}
        print(f"  {case}: " + ", ".join(
            f"N={k} {r['prefix_ms'][str(k)]:.0f} ms" for k in (1, 2, 5, 10, 20)),
            flush=True)
    same = all(len({c["answers"][i] for c in out["cases"].values()}) == 1
               for i in range(STEPS))
    out["all_answers_agree_per_step"] = same
    out["best_strategy"] = {
        str(k): min((c for c in CASES),
                    key=lambda c: out["cases"][c]["prefix_ms"][str(k)])
        for k in (1, 2, 5, 10, 20)}
    # Planner's RAM estimate vs the process peak RSS it actually used: an
    # estimate is a working-set bound, not RSS, so both are recorded.
    ad = out["cases"]["adaptive"]
    est = [s["adaptive"].get("ram_estimate_bytes")
           for s in ad["steps"] if s.get("adaptive")]
    out["ram_estimate_vs_peak_rss"] = {
        "planner_ram_estimate_bytes": max([e for e in est if e] or [0]),
        "process_peak_rss_mb": ad.get("peak_rss_mb"),
        "note": ("the planner's estimate is the estimated working set of the "
                 "plan; peak RSS also includes the interpreter, the source "
                 "table and the cache buffers"),
    }
    C.write_json(C.ROOT / "results" / "w2_shared_upstream.json", out)
    return out


if __name__ == "__main__":
    ap = C.case_parser("W2 shared upstream")
    a = ap.parse_args()
    if a.case:
        run_case(a.case, a)
    else:
        run_all(a)
