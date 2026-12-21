# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""Validate every S24 artifact: shapes, agreement, provenance, honesty.

Exit code 0 only when all checks pass. Nothing here re-runs a workload; the
``--deep`` flag additionally re-extracts the cost profile from the raw
measurement artifacts and compares it with the shipped one (a shipped
profile that no longer matches its measurements is an error).
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
RESULTS = HERE / "results"
PROFILE = (REPO / "src" / "Semantic" / "AdaptivePlanner" / "_lib"
           / "profiles" / "s24_measured_v1.json")
POINTS = ("1", "2", "5", "10", "20")

checks = []


def check(name, ok, detail=""):
    checks.append((name, bool(ok), detail))
    print(("OK   " if ok else "FAIL ") + name + (f"  [{detail}]" if detail
                                                and not ok else ""))


def load(p):
    with open(p, encoding="utf-8") as fh:
        return json.load(fh)


def profile_measured_at(prof):
    """The single measured_at date of a profile, or None.

    ``--deep`` re-extracts the profile; the extraction stamps today's date
    unless it is frozen. Passing the shipped date makes the comparison
    independent of the day the check runs.
    """
    dates = sorted({str(r.get("measured_at"))
                    for r in (prof.get("estimates") or {}).values()
                    if r.get("measured_at")})
    return dates[0] if len(dates) == 1 else None


def curve_points(rec):
    """Every point that can feed a lookup: base, details and variants."""
    pts = list(rec.get("points") or ())
    for group in ("details", "variants"):
        for p in (rec.get(group) or {}).values():
            pts.extend(p)
    return pts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--deep", action="store_true")
    a = ap.parse_args()

    # -- cost profile ------------------------------------------------------
    check("cost profile exists", PROFILE.exists(), str(PROFILE))
    prof = load(PROFILE) if PROFILE.exists() else {}
    check("profile schema", prof.get("schema") == "nf-adaptive-cost-v1")
    est = prof.get("estimates") or {}
    check("profile has estimates", len(est) >= 10, str(len(est)))
    for group in ("op", "cache", "block", "source"):
        check(f"profile group {group}",
              any(k.startswith(group + ".") for k in est))
    for k, rec in est.items():
        pts = rec.get("points") or []
        check(f"{k}: points+provenance",
              bool(pts) and rec.get("source") and rec.get("unit")
              and rec.get("confidence") in ("high", "medium", "low"),
              k)
        # A TOTAL cost is non-negative by construction; a non-positive point
        # is measurement overhead and must never enter the curve.
        check(f"{k}: every curve point is physical",
              all(float(p[1]) > 0 for p in curve_points(rec)), k)
        bad = rec.get("invalid_points") or ()
        curve = {(p[0], p[1]) for p in curve_points(rec)}
        check(f"{k}: invalid points are marked and excluded",
              all(float(b.get("ms") or 0) <= 0 and b.get("reason")
                  and b.get("label") and (b.get("x"), b.get("ms"))
                  not in curve for b in bad),
              str(bad[:1]))
        check(f"{k}: every measured point is either in the curve or marked",
              all((p[0], p[1]) in curve or any(
                  b.get("x") == p[0] and b.get("ms") == p[1] for b in bad)
                  for p in pts), k)
    check("profile records the engine version",
          bool(prof.get("numfast_version")))
    check("profile records hardware", bool(prof.get("hardware")))

    # -- W1 ---------------------------------------------------------------
    w1 = sorted(RESULTS.glob("w1_time_series_*.json"))
    check("w1 artifact exists", bool(w1))
    for p in w1:
        d = load(p)
        cases = d.get("cases") or {}
        check(f"{p.name}: six strategies", len(cases) == 6, str(sorted(cases)))
        check(f"{p.name}: answers agree per step",
              d.get("all_answers_agree_per_step") is True)
        check(f"{p.name}: parameter change changes the answer",
              d.get("param_change_changes_answer") is True)
        for name, c in cases.items():
            pref = c.get("prefix_ms") or {}
            check(f"{p.name}/{name}: all repeat points", all(
                k in pref for k in POINTS))
            vals = [pref[k] for k in POINTS if k in pref]
            check(f"{p.name}/{name}: prefix totals grow",
                  all(b >= a for a, b in zip(vals, vals[1:])))
            check(f"{p.name}/{name}: regret recorded",
                  set(c.get("regret") or {}) == set(POINTS))
            # Regret must be against the FULL competitor set, not whoever
            # ran first: recompute it from the artifact's own prefix totals.
            best = {k: min(x["prefix_ms"][k] for x in cases.values())
                    for k in POINTS}
            check(f"{p.name}/{name}: regret is against all strategies",
                  all(abs((c["regret"][k] or 0)
                          - ((pref[k] - best[k]) / best[k])) < 1e-3
                      for k in POINTS))
            if name == "adaptive":
                check(f"{p.name}: adaptive predicted the horizon",
                      all(s.get("adaptive", {}).get("predicted_ms")
                          is not None for s in c["steps"][:1]))
                check(f"{p.name}: adaptive run prediction is per run",
                      all(s.get("adaptive", {}).get("predicted_run_ms")
                          is not None for s in c["steps"]))
        pred = d.get("adaptive_prediction") or {}
        check(f"{p.name}: prediction error recomputed",
              all(abs(((q["wall_ms"] - q["predicted_run_ms"])
                       / q["predicted_run_ms"] * 100) - q["error_pct"]) < 1e-2
                  for q in pred.get("pairs") or ()
                  if q.get("predicted_run_ms")))

    # -- W2 ---------------------------------------------------------------
    p2 = RESULTS / "w2_shared_upstream.json"
    check("w2 artifact exists", p2.exists())
    if p2.exists():
        d = load(p2)
        check("w2: five strategies", len(d.get("cases") or {}) == 5)
        check("w2: answers agree per step",
              d.get("all_answers_agree_per_step") is True)
        check("w2: best strategy per point", bool(d.get("best_strategy")))
        steps = (d.get("cases") or {}).get("adaptive", {}).get("steps") or []
        check("w2: the adaptive planner saw a real DAG",
              bool(steps) and all(s["adaptive"].get("stages", 0) > 0
                                  for s in steps),
              str([s.get("adaptive", {}).get("stages") for s in steps[:3]]))
        check("w2: alternatives are priced, not all zero",
              bool(steps) and any(
                  len({v for v in s["adaptive"].get("alternatives", {}).values()
                       if v}) > 1 for s in steps))
        check("w2: the chosen plan is recorded",
              bool(steps) and all(
                  s["adaptive"].get("plan") is not None for s in steps))
        check("w2: RAM estimate vs peak RSS recorded",
              bool(d.get("ram_estimate_vs_peak_rss")))

    # -- W3 ---------------------------------------------------------------
    p3 = RESULTS / "w3_incremental_append.json"
    check("w3 artifact exists", p3.exists())
    if p3.exists():
        d = load(p3)
        steps = (d.get("cases") or {}).get("append", {}).get("steps") or []
        check("w3: one record per append state", len(steps) == 5,
              str(len(steps)))
        check("w3: incremental == full at every step",
              all(s.get("answers_equal") for s in steps))
        check("w3: a decision was predicted before each run",
              all(s.get("predicted") in ("incremental", "recompute")
                  for s in steps))
        check("w3: the predicted cost is KNOWN (full sum exercised)",
              all(s.get("predicted_known") for s in steps),
              str([s.get("predicted_reason") for s in steps
                   if not s.get("predicted_known")][:2]))
        check("w3: actual winner recorded",
              all(s.get("actual_winner") in ("incremental", "full")
                  for s in steps))
        check("w3: prediction correctness counts winners",
              (d.get("totals") or {}).get("prediction_correct")
              == sum(1 for s in steps
                     if s.get("predicted_winner") == s.get("actual_winner")))

    # -- W4 ---------------------------------------------------------------
    p4 = RESULTS / "w4_source_choice.json"
    check("w4 artifact exists", p4.exists())
    if p4.exists():
        d = load(p4)
        for c in d.get("cases") or ():
            check(f"w4/{c.get('rows')}: a source was chosen",
                  c.get("chosen") in ("csv", "nfs", "prepared", "memory"))
            check(f"w4/{c.get('rows')}: every option recorded",
                  len(c.get("options") or ()) == 4)
            check(f"w4/{c.get('rows')}: values agree within CSV rounding",
                  c.get("values_agree_within_few_ulps") is True,
                  str(c.get("max_ulp_error_vs_memory")))
            check(f"w4/{c.get('rows')}: actual cost of the choice recorded",
                  c.get("actual_chosen_ms") is not None)

    # -- deep: the shipped profile equals a fresh extraction --------------
    if a.deep:
        import tempfile
        out = Path(tempfile.mkdtemp()) / "profile.json"
        frozen = profile_measured_at(prof)
        check("deep: one measurement date to freeze", frozen is not None,
              str(sorted({r.get("measured_at") for r in est.values()})))
        cmd = [sys.executable, str(HERE / "extract_costs.py"),
               "--out", str(out)]
        if frozen:
            cmd += ["--date", frozen]
        proc = subprocess.run(
            cmd, capture_output=True, text=True,
            env={**__import__("os").environ, "PYTHONPATH": ""})
        check("deep: extract_costs runs", proc.returncode == 0,
              proc.stderr[-500:])
        if proc.returncode == 0:
            fresh = load(out)
            same = (fresh.get("estimates") == prof.get("estimates"))
            check("deep: shipped profile matches its measurements", same)
            check("deep: extraction is reproducible (date frozen)",
                  frozen is None or fresh.get("generated")
                  == f"{frozen}T00:00:00+00:00", str(fresh.get("generated")))

    failed = [c for c in checks if not c[1]]
    print(f"\n{len(checks)} checks, {len(failed)} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
