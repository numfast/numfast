# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""Whole-pipeline cost of one reuse plan, over a horizon of N runs.

A per-stage decision is not the pipeline decision: a shared upstream node is
recomputed once for several roots, and materializing one stage prunes its
whole upstream subgraph only while that subgraph is not needed elsewhere.
This module therefore evaluates a PLAN on the DAG, not a sum of local
choices.

Cost of one run, given the entries that exist before it and the writes that
run performs:

* a node served from an existing entry: one cache read;
* a node that misses: its own op cost plus the cost of its inputs, each
  resolved once (shared upstream is counted once);
* a node written by this run: its op cost plus the write; later runs read it.

Over N runs the first run builds and the remaining N-1 runs read, which is
the materialization formula ``build + write + (N-1) * read`` generalized to
a DAG. Unreachable jobs are never priced: they do not execute.

All costs come from the caller (the measured cost model); an unknown cost is
propagated as ``known: False`` and is never silently replaced by zero in a
decision -- zero only appears in the partial sum used for reporting.
"""

from __future__ import annotations

EPS = 1e-6


def _nodes(jobs):
    return {str(j["out"]): j for j in jobs}


def descriptor(jobs, roots, dtypes=None):
    """JSON-safe DAG descriptor from the chain's own ``jobs[]``.

    ``rows`` is the node's declared row count when the job carries one
    (``nrows``) -- window/filter stages can change it and the chain records
    it; otherwise the caller's chain length is used by the planner.
    """
    dtypes = dtypes or {}
    out = []
    for j in jobs:
        out.append({
            "out": str(j["out"]),
            "op": str(j["op"]),
            "inputs": [str(i) for i in (j.get("inputs") or ())],
            "rows": (None if j.get("nrows") is None else int(j["nrows"])),
            "dtype": dtypes.get(str(j["out"])),
        })
    return {"nodes": out, "roots": [str(r) for r in roots]}


def reachable(desc, starts):
    """Nodes reachable upstream of ``starts`` (inclusive), in DAG order."""
    by_out = {n["out"]: n for n in desc["nodes"]}
    seen = set()
    stack = [s for s in starts if s in by_out]
    while stack:
        name = stack.pop()
        if name in seen:
            continue
        seen.add(name)
        for i in by_out[name]["inputs"]:
            if i in by_out:
                stack.append(i)
    return [n["out"] for n in desc["nodes"] if n["out"] in seen]


def eval_run(desc, costs, hits=(), writes=()):
    """Cost of ONE run.

    ``costs``: ``{out: {"op_ms", "read_ms", "write_ms"}}`` -- each may be
    None (unknown). ``hits``/``writes`` are node names.

    Every reachable node contributes its OWN cost exactly once, so a shared
    upstream node is never double counted and an unreachable job is free.
    """
    by_out = {n["out"]: n for n in desc["nodes"]}
    hit_set, write_set = set(hits), set(writes)
    memo = {}
    executed, reused, written, unknown = [], [], [], []
    total = [0.0]

    def resolve(name):
        if name in memo:
            return memo[name]
        node = by_out.get(name)
        if node is None:
            memo[name] = 0.0
            return 0.0
        c = costs.get(name) or {}
        if name in hit_set:
            rd = c.get("read_ms")
            if rd is None:
                unknown.append((name, "cache read"))
                rd = 0.0
            reused.append(name)
            memo[name] = float(rd)
            total[0] += float(rd)
            return memo[name]
        for i in node["inputs"]:
            if i in by_out:
                resolve(i)
        own = 0.0
        op_ms = c.get("op_ms")
        if node["op"] != "series":
            if op_ms is None:
                unknown.append((name, "op compute"))
                op_ms = 0.0
            executed.append(name)
            own += float(op_ms)
        if name in write_set:
            w = c.get("write_ms")
            if w is None:
                unknown.append((name, "cache write"))
                w = 0.0
            written.append(name)
            own += float(w)
        memo[name] = own
        total[0] += own
        return own

    for r in desc["roots"]:
        resolve(r)
    return {"ms": round(total[0], 6),
            "known": not unknown, "executed": executed, "reused": reused,
            "written": written,
            "unknown": [{"out": n, "what": w} for n, w in unknown]}


def eval_horizon(desc, costs, plan, repeats=1):
    """Total cost of a plan over ``repeats`` runs: build once, then read."""
    n = max(1, int(repeats))
    hits = tuple(plan.get("hits") or ())
    writes = tuple(plan.get("writes") or ())
    first = eval_run(desc, costs, hits=hits, writes=writes)
    if n == 1:
        total = first
    else:
        later = eval_run(desc, costs, hits=tuple(set(hits) | set(writes)),
                         writes=())
        total = {
            "ms": round(first["ms"] + (n - 1) * later["ms"], 6),
            "known": first["known"] and later["known"],
            "executed": first["executed"] + later["executed"],
            "reused": first["reused"] + later["reused"],
            "written": first["written"],
            "unknown": _uniq(first["unknown"] + later["unknown"]),
            "first_run_ms": first["ms"], "later_run_ms": later["ms"],
        }
    total["repeats"] = n
    total["plan"] = {"hits": sorted(hits), "writes": sorted(writes)}
    return total


def _uniq(items):
    seen, out = set(), []
    for it in items:
        k = (it.get("out"), it.get("what"))
        if k not in seen:
            seen.add(k)
            out.append(it)
    return out


def choose_writes(desc, costs, base_hits=(), repeats=1, candidates=(),
                  max_steps=None):
    """Greedy whole-DAG choice of which misses to materialize.

    Start from the profitable hits, then add the write with the best total
    improvement, one at a time, only while the whole-pipeline cost really
    drops. Deterministic: candidates are tried in sorted order and a tie
    never replaces an earlier choice. This is a heuristic, not an optimum,
    and it says so in the returned ledger.
    """
    n = max(1, int(repeats))
    plan = {"hits": tuple(base_hits), "writes": ()}
    base = eval_horizon(desc, costs, plan, n)
    steps = []
    remaining = sorted(set(candidates) - set(plan["writes"]))
    limit = max_steps if max_steps is not None else len(remaining)
    for _ in range(limit):
        best = None
        for name in remaining:
            trial = {"hits": plan["hits"],
                     "writes": tuple(plan["writes"]) + (name,)}
            ev = eval_horizon(desc, costs, trial, n)
            if not ev["known"] or not base["known"]:
                continue
            delta = ev["ms"] - base["ms"]
            if best is None or delta < best[0] - EPS:
                best = (delta, name, ev)
        if best is None or best[0] >= -EPS:
            break
        delta, name, ev = best
        plan = {"hits": plan["hits"], "writes": tuple(plan["writes"]) + (name,)}
        base = ev
        remaining.remove(name)
        steps.append({"write": name, "delta_ms": round(delta, 6),
                      "total_ms": ev["ms"]})
    return {"plan": {"hits": sorted(plan["hits"]),
                     "writes": sorted(plan["writes"])},
            "cost": base, "steps": steps,
            "method": "greedy-first-improvement over whole-DAG horizon cost"}


def choose_hits(desc, costs, states, repeats=1):
    """Keep a hit only when reading it beats recomputing its subgraph."""
    n = max(1, int(repeats))
    hits = [name for name in sorted(states) if states[name] == "hit"]
    plan = {"hits": tuple(hits), "writes": ()}
    base = eval_horizon(desc, costs, plan, n)
    dropped = []
    for name in list(hits):
        trial_hits = tuple(h for h in hits if h != name)
        ev = eval_horizon(desc, costs,
                          {"hits": trial_hits, "writes": ()}, n)
        if ev["known"] and base["known"] and ev["ms"] < base["ms"] - EPS:
            delta = ev["ms"] - base["ms"]
            hits = list(trial_hits)
            base = ev
            dropped.append({"hit": name,
                            "why": "recompute is cheaper than the cache read",
                            "delta_ms": round(delta, 6)})
    return {"hits": sorted(hits), "cost": base, "dropped": dropped}


def peak_bytes(desc, sizes, plan, block_rows=None, row_bytes=None):
    """Estimated peak working set of a plan (an upper bound, not RSS).

    Full execution: every executed intermediate is live until the roots
    finish, so the bound is their sum. Blocked: one block's inputs plus the
    halo, and the final result buffers.
    """
    hits = set(plan.get("hits") or ())
    writes = set(plan.get("writes") or ())
    total = 0
    for n in desc["nodes"]:
        name = n["out"]
        b = int(sizes.get(name) or 0)
        if name in hits:
            total += b           # the injected buffer is live
        else:
            total += b           # every executed output is live (bound)
        if name in writes:
            total += b           # transient during publication (bound)
    if block_rows is not None and row_bytes:
        # Blocked execution keeps one block's row slice plus halo alive per
        # live lane; the final buffers are the roots only.
        roots = set(desc["roots"])
        root_bytes = sum(int(sizes.get(r) or 0) for r in roots)
        lanes = max(1, len([n for n in desc["nodes"] if n["op"] != "series"]))
        total = min(total, root_bytes + int(block_rows) * int(row_bytes)
                    * lanes)
    return int(total)
