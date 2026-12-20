# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""Execution planner: choose a backend by the estimated path cost, not the kernel.

Kernel speed alone is not application speed (S19/S20: the Wigner kernel runs
in 0.8 ms after a 2.1 s device bring-up; a group query is 25 ms of compute
after 48 MB of Worker transfer). The planner estimates, per candidate backend:

    backend init + transfer in + compute

and keeps the cheapest, with the reasons written out. Ingest, conversion and
materialization are NOT in the model: no measured per-row constants exist for
them, so a plan is a lower bound on the full path rather than "the whole
path". (CSV ingest is planned separately by `ingest_plan.plan_csv`, which does
drive `read_csv`.) The planner is a decision helper with transparent
diagnostics - not a dynamic scheduler and not wired into the GPU or Worker
dispatch: it plans one operation at a time from the measured constants in
`numfast._lib.capabilities` and says "unknown" where a cost was never
measured instead of inventing one.

Locality is a hard rule in the estimate: work stays where its data already is
unless another backend is cheaper by the estimated path.
"""
from __future__ import annotations

from .capabilities import BACKENDS, OPS

#: Cost of moving one MB across a backend boundary, when measured.
#: worker: structured clone of a table message (S20 W3: the per-query cost
#: of re-sending 48 MB fell from ~86 ms to ~0 after table residency, so the
#: copy itself is tens of ms); webgpu: host->device write + readback.
TRANSFER_MS_PER_MB = {"worker": 1.0, "webgpu": 0.05}


def _cost(backend, *, op, rows, location, calls, warm):
    """-> (ms, stages, unknowns) for one backend, or None if unsupported."""
    cap = OPS[op]["backends"].get(backend)
    if cap is None or cap["status"] in ("UNSUPPORTED", "NOT_VERIFIED"):
        return None
    stages = []
    unknown = []
    total = 0.0
    if backend not in warm:
        init = BACKENDS[backend]["init_cost_ms"]
        total += init
        stages.append({"stage": "backend_init", "ms": init})
    mb = max(0.0, rows * 8.0 / 2 ** 20)  # one int64/float64 column per row
    if location != backend:
        per_mb = TRANSFER_MS_PER_MB.get(backend)
        if per_mb is None:
            unknown.append(f"transfer to {backend} was never measured")
        else:
            t = mb * per_mb
            total += t
            stages.append({"stage": "transfer_in", "ms": t})
    cost = cap.get("cost_ms") or {}
    per = (cost.get("per_1e6_rows_dense") or cost.get("per_1e6_rows"))
    if per is None:
        unknown.append(f"compute cost on {backend} was never measured")
    else:
        c = per * rows / 1e6 * calls
        total += c
        stages.append({"stage": "compute", "ms": c})
    return total, stages, unknown


def plan(op, *, rows, location="host", calls=1, warm=()):
    """Plan one operation.

    op        a capability-registry operation name
    rows      number of input rows
    location  where the data already is: "cpu"/"wasm"/"worker"/"webgpu"
              ("host" means ordinary Python memory, served by cpu)
    calls     how many times the operation will run on the same data
              (backend init amortizes over calls)
    warm      backends whose init cost is already paid in this process

    -> {"op", "backend", "reason", "stages", "alternatives", "unknowns"}
    """
    if op not in OPS:
        raise KeyError(f"no capability entry for operation {op!r}")
    here = "cpu" if location == "host" else location
    warm = set(warm)
    candidates = {}
    for backend in OPS[op]["backends"]:
        c = _cost(backend, op=op, rows=rows, location=here, calls=calls,
                  warm=warm)
        if c is not None:
            candidates[backend] = c
    if not candidates:
        return {"op": op, "backend": None,
                "reason": "no backend serves this operation",
                "stages": [], "alternatives": {}, "unknowns": []}
    # Decision rule, in order:
    #  1. never MOVE data on an unmeasured cost: only fully-known candidates
    #     can displace the backend that already holds the data;
    #  2. if the in-place backend still has an unmeasured cost, keep it and
    #     say so - a move cannot be shown cheaper;
    #  3. otherwise the cheapest fully-known candidate wins, locality on ties.
    here_cost = candidates.get(here)
    known = {b: v for b, v in candidates.items() if not v[2]}
    if here_cost is not None and (here_cost[2] or here not in known):
        backend = here
        total, stages, unknown = here_cost
        reason = (f"data is already in {here}; its own cost is not fully "
                  f"measured, so no move is claimed cheaper")
    elif known:
        backend, (total, stages, unknown) = sorted(
            known.items(),
            key=lambda kv: (kv[1][0], 0 if kv[0] == here else 1, kv[0]))[0]
        if backend == here:
            reason = (f"data is already in {here}: no transfer, and it is the "
                      f"cheapest fully measured path")
        else:
            reason = (f"{backend} is the cheapest fully measured path at "
                      f"{total:.1f} ms (transfer + init + compute), not just "
                      f"the fastest kernel")
    else:
        backend, (total, stages, unknown) = sorted(
            candidates.items(), key=lambda kv: (len(kv[1][2]), kv[1][0]))[0]
        reason = (f"no fully measured candidate; {backend} has the fewest "
                  f"unknowns")
    return {
        "op": op,
        "backend": backend,
        "reason": reason,
        "stages": stages,
        "alternatives": {b: {"estimate_ms": v[0], "stages": v[1],
                             "unknowns": v[2]}
                         for b, v in candidates.items()},
        "unknowns": unknown,
    }


__all__ = ["plan", "TRANSFER_MS_PER_MB"]
