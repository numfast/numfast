# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""Reading a Data Profile without over-claiming.

The profile separates facts (``exact``), sample estimates (``sampled``) and
unknowns. This module turns one profile into an interpretation record an
agent can consume, and checks the four mistakes an AI makes when reading it:

* presenting a sample as a full investigation;
* treating a hypothesis as an established fact;
* enabling full profiling automatically without its cost;
* calling an encoding "optimal" because its file is smaller, ignoring the
  downstream workload and precision.

Nothing here re-profiles data or invents a statistic.
"""

from __future__ import annotations

from . import security

MODES = ("fast", "full", "streaming")


def _buckets(profile):
    facts, estimates, unknowns = [], [], []
    for col in profile.get("columns") or []:
        for name, rec in (col.get("stats") or {}).items():
            item = {"column": col.get("name"), "stat": name,
                    "value": rec.get("value"),
                    "confidence": rec.get("confidence"),
                    "algorithm": rec.get("algorithm")}
            acc = rec.get("accuracy")
            if acc == "exact":
                facts.append(item)
            elif acc == "sampled":
                estimates.append(item)
            else:
                unknowns.append(dict(item, why="accuracy is not exact and "
                                               "not sampled"))
    return facts, estimates, unknowns


def interpret(profile, schema_advice=None, encoding_advice=None,
               numeric_advice=None, workload=None):
    """One profile -> what is known, estimated, hypothesised and unknown."""
    if not isinstance(profile, dict) or not profile.get("columns"):
        security.refuse("NO_PROFILE", "interpret needs a Data Profile")
    mode = profile.get("mode")
    exactness = profile.get("exactness")
    rows = profile.get("row_count")
    profiled = profile.get("rows_profiled")
    sample_based = bool(rows and profiled is not None and profiled < rows) or \
        exactness not in ("exact",)
    facts, estimates, unknowns = _buckets(profile)
    sa = schema_advice or {}
    confirmed = sa.get("confirmed") or {}
    hypotheses = sa.get("hypotheses") or []
    timing = profile.get("timing") or {}
    provenance = profile.get("provenance") or {}
    transforms, enc_notes = [], []
    for col in (numeric_advice or {}).get("columns") or []:
        for t in col.get("transforms") or []:
            transforms.append({
                "column": col.get("column"),
                "transform": t.get("transform"),
                "reversible": t.get("reversible"),
                "requires_tolerance": t.get("requires_tolerance"),
                "status": t.get("status"),
                "applied": t.get("applied"),
                "error": t.get("error"),
                "why_not_applied": t.get("why_not_applied"),
            })
            if t.get("status") == "recommended" and t.get("requires_tolerance") \
                    and not t.get("reversible"):
                enc_notes.append({
                    "code": "LOSSY_TRANSFORM_RECOMMENDED",
                    "column": col.get("column"),
                    "message": "a lossy transform is recommended: applying "
                               "it needs an explicit tolerance and a "
                               "verifiable contract",
                })
    for col in (encoding_advice or {}).get("columns") or []:
        cands = sorted(col.get("candidates") or [],
                       key=lambda c: c.get("estimated_bytes") or 0)
        if not cands:
            continue
        best = cands[0]
        note = best.get("note") or ""
        if "advisory" in note or "restore path" in note:
            enc_notes.append({
                "code": "ENCODING_IS_ADVISORY_ONLY",
                "column": col.get("column"),
                "message": f"smallest candidate {best.get('encoding')!r} "
                           "cannot be written by the current restore path; "
                           "the plan writes what the writer can produce",
            })
        if col.get("logical") in ("float32", "float64") and any(
                "precision" in (c.get("encoding") or "") for c in cands):
            enc_notes.append({
                "code": "PRECISION_CANDIDATE",
                "column": col.get("column"),
                "message": "a reduced-precision candidate exists: its error "
                           "must be measured against the downstream workload "
                           "before it is chosen",
            })
    checks = [
        {"check": "exact-vs-sample", "ok": not (sample_based and facts and
                                               exactness == "exact"),
         "why": "a sampled run is never labelled exact; an exact run may "
                "still contain sampled statistics individually"},
        {"check": "sample-is-disclosed", "ok": exactness in ("exact",
                                                            "sampled",
                                                            "mixed",
                                                            "unknown"),
         "why": "the profile states its exactness"},
        {"check": "provenance-present",
         "ok": all(isinstance(v, dict) and "accuracy" in v
                   for col in profile.get("columns") or []
                   for v in (col.get("stats") or {}).values()),
         "why": "every statistic carries accuracy and confidence"},
        {"check": "profiling-cost-recorded",
         "ok": bool(timing) or bool(provenance.get("options")),
         "why": "the profile records what it cost"},
        {"check": "hypotheses-not-facts",
         "ok": not (sample_based and confirmed.get("candidate_keys")),
         "why": "a sample confirms no candidate key"},
        {"check": "transforms-are-not-applied",
         "ok": all(not t["applied"] for t in transforms),
         "why": "the restore path does not invert storage transforms"},
    ]
    return {
        "interpretation_version": "data-interpretation-v1",
        "mode": mode,
        "exactness": exactness,
        "sample_based": sample_based,
        "rows": rows,
        "rows_profiled": profiled,
        "coverage": (None if not rows or profiled is None
                     else round(profiled / rows, 6)),
        "facts": facts,
        "estimates": estimates,
        "unknowns": unknowns,
        "hypotheses": hypotheses,
        "confirmed": confirmed,
        "counts": {"facts": len(facts), "estimates": len(estimates),
                   "unknowns": len(unknowns),
                   "hypotheses": len(hypotheses)},
        "provenance": {
            "profile": profile.get("provenance"),
            "per_stat": provenance.get("per_stat"),
            "rule": "exact = every row; sampled = inference from a sample; "
                    "unknown = could not be computed reliably",
        },
        "cost": {"timing": timing,
                 "bytes_read": (profile.get("source") or {}).get("bytes"),
                 "fused_with_ingest": bool(profile.get("source"))},
        "transforms": transforms,
        "encoding_notes": enc_notes,
        "checks": checks,
        "warnings": [
            {"code": "SAMPLE_NOT_FULL", "message":
             f"only {profiled} of {rows} rows were profiled: treat the "
             f"sampled statistics as estimates, not as a full investigation"}
        ] if sample_based else [],
        "workload": workload,
    }


def choose_profile_mode(policy="auto", *, explicit=None, expected_gain_ms=None,
                        profiling_cost_ms=None, cached_full=False,
                        policy_allowed=None):
    """Decide fast vs full profiling, with the cost of full in the open.

    ``policy`` is one of off/read/explicit/auto/all (the S24 vocabulary):
    off/read never run a fresh full profile; explicit runs it only when the
    caller asked; auto runs it only when a cached full profile exists or the
    expected downstream gain is a measured number above its measured cost;
    all runs it. The S25 result is the default: full profiling did not pay on
    18 of 20 datasets, so ``auto`` with no measured gain stays fast.
    """
    if policy not in ("off", "read", "explicit", "auto", "all"):
        security.refuse("BAD_PROFILE_POLICY",
                        f"policy must be off/read/explicit/auto/all, got "
                        f"{policy!r}")
    allowed = set(policy_allowed or MODES)
    why = None
    mode = "fast"
    if policy == "all":
        mode, why = "full", "policy 'all': the caller asked for a full profile"
    elif policy == "explicit":
        if explicit == "full":
            mode, why = "full", "policy 'explicit' and the caller named full"
        else:
            why = "policy 'explicit': full was not requested"
    elif policy == "read":
        if cached_full:
            mode, why = "full", "policy 'read': a cached full profile exists"
        else:
            why = "policy 'read': no cached full profile"
    elif policy == "off":
        why = "policy 'off': no full profiling"
    else:  # auto
        if cached_full:
            mode, why = "full", "a full profile is already cached: reuse " \
                                "costs no re-read"
        elif expected_gain_ms is not None and profiling_cost_ms is not None \
                and expected_gain_ms > profiling_cost_ms:
            mode, why = "full", (
                f"expected downstream gain {expected_gain_ms:.1f} ms exceeds "
                f"the measured extra profiling cost {profiling_cost_ms:.1f} ms")
        elif expected_gain_ms is not None and profiling_cost_ms is None:
            mode, why = "fast", (
                "a gain was claimed but the cost of full profiling is "
                "unknown: unknown cost never enables an optimisation")
        else:
            mode, why = "fast", (
                "no measured gain: S25 found full profiling did not pay on "
                "18 of 20 datasets")
    if mode not in allowed:
        mode, why = "fast", f"{mode} is not allowed here ({sorted(allowed)}); " + why
    return {
        "mode": mode,
        "policy": policy,
        "why": why,
        "cost": {"extra_full_profile_ms": profiling_cost_ms,
                 "basis": ("measured" if profiling_cost_ms is not None
                           else "unknown"),
                 "expected_gain_ms": expected_gain_ms},
        "cached_full": bool(cached_full),
        "note": "the decision is deterministic; an AI may request full "
                "explicitly but never enables it silently",
    }
