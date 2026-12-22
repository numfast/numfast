# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""Full-cost planning for an AI workflow, on top of the AdaptivePlanner.

The S24 planner prices the compute DAG. An agent's decision is wider: it also
pays for profiling, ingestion, conversion, storage, backend initialisation,
transfer, validation and materialisation. This module assembles those stages
into one ledger, labels every estimate with its BASIS (measured /
interpolated / extrapolated / unknown) and its confidence -- the explicit
``extrapolated`` label S24 deferred -- and never invents an unknown cost.

The decision rules are the S24 ones, reused through the kernel aliases
(``adaptive_source``, ``adaptive_incremental_decision``, ``adaptive_cost``):
an option with an unknown cost never displaces the simplest working path.
"""

from __future__ import annotations

from . import context, security

POLICIES = ("off", "read", "explicit", "auto", "all")


def _est(category, name, x=0.0, dtype=None, detail=None):
    """One labelled estimate from the measured cost model."""
    try:
        prof = context.a("adaptive_profile")()
        e = context.a("adaptive_cost")(prof, category, name, x=x,
                                       dtype=dtype, detail=detail)
    except (KeyError, AttributeError, TypeError) as exc:
        return {"category": category, "name": name, "known": False,
                "basis": "unknown",
                "why": f"cost model unavailable: {type(exc).__name__}"}
    if not e.get("known"):
        return {"category": category, "name": name, "known": False,
                "basis": "unknown", "why": e.get("reason"),
                "confidence": e.get("confidence")}
    basis = ("extrapolated" if e.get("extrapolated")
             else "interpolated" if e.get("inside_span") is not None
             else "measured")
    if e.get("inside_span") is True and e.get("extrapolated") is not True:
        basis = "interpolated"
    return {"category": category, "name": name, "known": True,
            "ms": float(e["value"]), "spread": e.get("spread"),
            "basis": basis, "confidence": e.get("confidence"),
            "source": e.get("source"), "unit": e.get("unit"),
            "dtype": dtype, "x": x}


def _sum(stages):
    known = [s for s in stages if s.get("known")]
    unknown = [s for s in stages if not s.get("known")]
    return {
        "total_ms": (sum(s["ms"] for s in known) if not unknown
                     else sum(s["ms"] for s in known)),
        "complete": not unknown,
        "unknown_stages": [f"{s['category']}.{s['name']}" for s in unknown],
        "has_extrapolated": any(s.get("basis") == "extrapolated"
                                for s in known),
        "min_confidence": min((s.get("confidence") or "low" for s in known),
                              default=None),
    }


def _option(name, stages, *, available=True, why=None, storage_bytes=None):
    s = _sum(stages)
    return {
        "option": name,
        "available": available,
        "why": why,
        "stages": stages,
        "total_ms": s["total_ms"],
        "complete": s["complete"],
        "unknown_stages": s["unknown_stages"],
        "has_extrapolated": s["has_extrapolated"],
        "min_confidence": s["min_confidence"],
        "storage_bytes": storage_bytes,
        "basis": ("measured" if s["complete"] and not s["has_extrapolated"]
                  else "mixed" if s["complete"] else "incomplete"),
    }


def plan(*, rows, columns=1, source_mb=0.0, ops=(), policy="auto",
         profile_cost_ms=None, ingest_cost_ms=None, open_cost_ms=None,
         cache_hit=False, cache_read_ms=None, validation_ms=None,
         memory_budget_bytes=None, devices=("cpu",), block_rows=None,
         incremental=None, storage_bytes=None, explicit_options=None,
         warm_backends=()):
    """Compare the real paths by their FULL labelled cost.

    ``ops`` are ``{"op": <capability op>, "calls": n, "backend": "cpu"}``.
    Every numeric input is a MEASUREMENT supplied by the caller; a stage
    without one is unknown, not zero.
    """
    if policy not in POLICIES:
        security.refuse("BAD_POLICY", f"policy must be one of {POLICIES}")
    rows = int(rows)
    mb = max(0.0, float(source_mb))
    compute_stages = []
    for o in ops or ():
        name = o.get("op")
        calls = int(o.get("calls") or 1)
        e = _est("op", name, x=rows)
        if e.get("known"):
            e = dict(e, ms=e["ms"] * calls, calls=calls,
                     backend=o.get("backend", "cpu"))
        compute_stages.append(e)
    init_stages = []
    for b in devices:
        if b in warm_backends:
            continue
        if b == "webgpu":
            init_stages.append({"category": "backend", "name": "webgpu_init",
                                "known": True, "ms": 2100.0,
                                "basis": "measured", "confidence": "medium",
                                "source": "S20 b4_gpu_cold: adapter + device"})
        else:
            init_stages.append({"category": "backend", "name": f"{b}_init",
                                "known": True, "ms": 0.0,
                                "basis": "measured", "confidence": "high",
                                "source": "in-process runtime"})
    validation_stage = ({"category": "validation", "name": "result",
                         "known": True, "ms": float(validation_ms),
                         "basis": "measured", "confidence": "medium"}
                        if validation_ms is not None else
                        {"category": "validation", "name": "result",
                         "known": False, "basis": "unknown",
                         "why": "no measurement of the validation pass"})
    prof_stage = ({"category": "profiling", "name": "data-profile",
                   "known": True, "ms": float(profile_cost_ms),
                   "basis": "measured", "confidence": "high"}
                  if profile_cost_ms is not None else
                  {"category": "profiling", "name": "data-profile",
                   "known": False, "basis": "unknown",
                   "why": "no measurement of profiling"})
    ingest_stage = ({"category": "ingest", "name": "ingest+write",
                     "known": True, "ms": float(ingest_cost_ms),
                     "basis": "measured", "confidence": "high"}
                    if ingest_cost_ms is not None else
                    {"category": "ingest", "name": "ingest+write",
                     "known": False, "basis": "unknown",
                     "why": "no measurement of ingestion"})
    conv_stage = _est("source", "nfs", x=mb)
    if open_cost_ms is not None:
        conv_stage = {"category": "conversion", "name": "open",
                      "known": True, "ms": float(open_cost_ms),
                      "basis": "measured", "confidence": "high"}
    cache_stage = ({"category": "cache", "name": "read", "known": True,
                    "ms": float(cache_read_ms), "basis": "measured",
                    "confidence": "high"} if cache_read_ms is not None
                   else _est("cache", "read", x=mb))
    materialize_stage = _est("cache", "write", x=mb)
    options = []
    if policy in ("auto", "all", "explicit") or "memory-source" in (
            explicit_options or ()):
        options.append(_option(
            "memory-source",
            [prof_stage, ingest_stage, conv_stage] + compute_stages +
            [validation_stage],
            why="read and convert the source with no prepared dataset"))
    nfs_ok = storage_bytes is not None or open_cost_ms is not None
    if policy != "off":
        options.append(_option(
            "prepared-nfs",
            [conv_stage] + init_stages + compute_stages + [validation_stage],
            available=nfs_ok,
            why=None if nfs_ok else "no prepared NFS dataset in this request",
            storage_bytes=storage_bytes))
    if cache_hit and policy in ("read", "auto", "all", "explicit"):
        options.append(_option(
            "persistent-cache",
            [cache_stage, conv_stage] + init_stages + compute_stages +
            [validation_stage],
            why="the prepared entry already exists", storage_bytes=storage_bytes))
    options.append(_option(
        "recompute", compute_stages + [validation_stage],
        why="everything is already resident: only compute is paid"))
    if block_rows and policy in ("auto", "all", "explicit"):
        blocked = [dict(s) for s in compute_stages]
        options.append(_option(
            "chunked", blocked + [validation_stage],
            why=f"blocked execution at {block_rows} rows bounds memory; the "
                 "per-block cost is not measured separately, so only the "
                 "same op estimates are shown"))
    if incremental and policy in ("auto", "all", "explicit"):
        dec = incremental
        stages = [{"category": "incremental", "name": dec.get("chosen") or "?",
                   "known": bool(dec.get("known")),
                   "ms": (dec.get("incremental_ms")
                          if dec.get("chosen") == "incremental"
                          else dec.get("full_ms")),
                   "basis": "measured" if dec.get("known") else "unknown",
                   "confidence": "medium" if dec.get("known") else None,
                   "why": dec.get("reason")}]
        options.append(_option("incremental", stages,
                               why="the S23 invalidation rules, priced by the "
                                   "AdaptivePlanner"))
    if materialize_stage.get("known") and policy in ("auto", "all"):
        options.append(_option(
            "materialize", [materialize_stage] + compute_stages +
            [validation_stage],
            why="write one intermediate once and read it on later runs"))
    for o in explicit_options or ():
        if o not in {x["option"] for x in options}:
            options.append(_option(str(o), [], available=False,
                                   why="named but not priced here"))
    baseline_name = "prepared-nfs" if nfs_ok else "memory-source"
    baseline = next((o for o in options if o["option"] == baseline_name),
                    options[0] if options else None)
    optimisations = [o for o in options
                     if o["option"] not in (baseline_name, "recompute")]
    chosen = baseline
    reason = f"{baseline_name} is the simplest working path"
    if baseline is not None:
        for o in sorted(optimisations, key=lambda x: x["total_ms"]):
            if not o["complete"] or not baseline["complete"]:
                continue
            if o["total_ms"] < baseline["total_ms"]:
                chosen, reason = o, (
                    f"{o['option']} is cheaper on the full known cost "
                    f"({o['total_ms']:.2f} ms < {baseline['total_ms']:.2f} ms)")
                break
    ranked = sorted(options, key=lambda o: (not o["complete"],
                                           o["total_ms"]))
    return {
        "plan_version": "s26-full-cost-v1",
        "policy": policy,
        "rows": rows,
        "columns": columns,
        "chosen": chosen["option"] if chosen else None,
        "chosen_total_ms": chosen["total_ms"] if chosen else None,
        "reason": reason,
        "baseline": baseline_name,
        "options": options,
        "ranked": [{"option": o["option"], "total_ms": o["total_ms"],
                    "complete": o["complete"], "basis": o["basis"]}
                   for o in ranked],
        "labels": {
            "measured": "the exact size was measured",
            "interpolated": "inside the measured span, between points",
            "extrapolated": "outside the measured span: low-confidence "
                            "label, never a certainty",
            "unknown": "never measured: not zero and never enabling a win",
        },
        "deferred": sorted({s["name"] for o in options
                            for s in o["stages"] if not s.get("known")}),
        "memory_budget_bytes": memory_budget_bytes,
        "warning": ("the plan is a lower bound when stages are unknown; "
                    "unknown cost never enables an optimisation"),
    }


def choose_source(options, profile=None):
    """Reuse the AdaptivePlanner's measured source choice."""
    try:
        return context.a("adaptive_source")(options, profile)
    except (KeyError, AttributeError, TypeError) as exc:
        return {"chosen": None, "reason": f"source planner unavailable: "
                                         f"{type(exc).__name__}: {exc}",
                "options": options}
