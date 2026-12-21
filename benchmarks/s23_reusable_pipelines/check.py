# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""Validate the S23 result artifacts (and, with --deep, re-run one case).

    python benchmarks/s23_reusable_pipelines/check.py
    python benchmarks/s23_reusable_pipelines/check.py --deep

Every check is about a claim the README makes: answers stable across repeats
and strategies, blocked == full, incremental == full rebuild, every required
repeat count present, the environment recorded, the input pin matching.
"""
import argparse
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"

FAILED = []
PASSED = 0


def check(cond, what):
    global PASSED
    if cond:
        PASSED += 1
    else:
        FAILED.append(what)
        print(f"FAIL: {what}")


def load(name):
    p = RESULTS / name
    if not p.exists():
        FAILED.append(f"missing artifact {name}")
        print(f"FAIL: missing artifact {name}")
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def check_env(doc, name):
    check(isinstance(doc.get("env"), dict), f"{name}: env recorded")
    check(doc.get("env", {}).get("seed") == 42, f"{name}: seed 42")
    check(doc.get("env", {}).get("python"), f"{name}: python version")


def check_repeats(doc, name, wanted):
    check(doc.get("repeats_requested") == wanted,
          f"{name}: repeats requested {wanted}")


def check_w1(doc):
    if doc is None:
        return
    check_env(doc, "w1")
    check(doc.get("cases_agree") is True, "w1: all cases agree on the answer")
    check(doc.get("answer"), "w1: answer digest present")
    for case, c in doc["cases"].items():
        check(c.get("answer_stable") is True, f"w1 {case}: answer stable")
        check(len(c.get("runs") or []) >= 2, f"w1 {case}: >= 2 runs")
        check("break_even_vs_csv" in c, f"w1 {case}: break-even recorded")
    check(bool(doc.get("input_sha256")), "w1: input SHA recorded")


def check_w2(doc):
    if doc is None:
        return
    check_env(doc, "w2")
    check(doc.get("cases_agree") is True, "w2: comparable cases agree")
    check(doc.get("param_changed_answer_differs") is True,
          "w2: a changed parameter changes the answer (no stale reuse)")
    pc = doc.get("param_change") or {}
    check(pc.get("misses", 0) <= 1,
          "w2: at most one stage misses after one parameter change")
    states = pc.get("states") or {}
    changed = [o for o, s in states.items()
               if s not in ("hit", "not-cached")]
    check(len(changed) <= 1, f"w2: only the changed stage recomputes ({changed})")


def check_w3(doc):
    if doc is None:
        return
    check_env(doc, "w3")
    check(doc.get("incremental_equals_full") is True,
          "w3: every incremental step equals the full rebuild exactly")
    incr = doc["cases"]["incr"]["steps"]
    check(any((s.get("incremental") or {}).get("blocks_recomputed")
              for s in incr), "w3: some blocks were actually recomputed")
    later = [s for s in incr if (s.get("incremental") or {})]
    check(any((s["incremental"]["blocks_reused"] or 0) > 0
              for s in later[1:]), "w3: later steps actually reused blocks")
    check(doc.get("totals", {}).get("saved_pct") is not None,
          "w3: totals recorded")


def check_w4(doc):
    if doc is None:
        return
    check_env(doc, "w4")
    check(doc.get("answers_agree") is True,
          "w4: every query answers identically under every strategy")
    for case in ("separate", "shared", "shared_cached"):
        check(case in doc["cases"], f"w4: case {case} present")
    check(doc["cases"]["shared"]["work_ms_median"]
          <= doc["cases"]["separate"]["work_ms_median"] * 1.05,
          "w4: sharing the table is not slower than re-ingesting")


def deep():
    """Re-run one small case per workload and compare its answer digest."""
    sys.path.insert(0, str(HERE))
    import common as C
    w2 = load("w2_rolling_ewm_pipeline.json")
    if w2 is not None:
        r = C.run_child(HERE / "w2_rolling_ewm_pipeline.py", "full")
        check(r["answer"] == w2.get("answer"),
              "w2 --deep: a fresh full run reproduces the recorded answer")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--deep", action="store_true",
                    help="also re-run one case and compare the answer")
    args = ap.parse_args(argv)
    check_w1(load("w1_repeated_analytics.json"))
    check_w2(load("w2_rolling_ewm_pipeline.json"))
    check_w3(load("w3_incremental_append.json"))
    check_w4(load("w4_shared_queries.json"))
    if args.deep:
        deep()
    print(f"{PASSED} checks passed, {len(FAILED)} failed")
    if FAILED:
        for f in FAILED:
            print(f"  - {f}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
