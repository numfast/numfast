# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""Adaptive execution planning: measured costs in, execution knobs out.

This is a DECISION layer, not a second engine. It reads the same ``jobs[]``
IR, the same StageCache entries (through a dry ``stage_plan``) and the same
block plan, prices the alternatives with the measured cost model, and
returns the knobs the existing executor already accepts:

* the stage-cache spec (policy, read/write, materialized targets, bound);
* the block size (or none);
* the source option (prepared NFS / prepared representation / CSV / memory)
  when the caller offers measured options.

The three principles:

1. lowest expected FULL cost, not "a hit is faster than the op";
2. exact result semantics always: the planner only selects among executions
   that produce the same bits, and a wrong estimate can only make a choice
   unprofitable, never wrong;
3. unknown cost never enables an optimisation -- the conservative fallback
   is recompute without extra materialization.
"""

from __future__ import annotations

import math
import os
import time

from . import cost_model, dag, decide, learn as learn_mod

ADAPTIVE_VERSION = "adaptive-plan-v1"

_box = {}


def set_kernel(kernel):
    _box["kernel"] = kernel


def kernel():
    k = _box.get("kernel")
    if k is None:
        import numfast as nf
        k = _box["kernel"] = nf.get_kernel()
    return k


def _a(name):
    return kernel().alias[name]


#: Upper-bound row propagation of IR ops whose output size is data
#: dependent. A filter keeps at most its input; reduce returns one row. These
#: are bounds, not measurements, and the ledger says so.
_ROW_BOUND = {"filter": "at most n_in", "reduce": "one row",
              "groupby": "at most n_in"}


#: Operation-specific shape that changes an op's cost measurably (e.g. the
#: aggregate of a rolling window). Only measured details are used; a missing
#: one falls back to the op-level estimate and says so.
def _node_detail(job):
    op = str(job.get("op"))
    params = job.get("params") or {}
    if op == "rolling_agg":
        return str(params.get("agg") or "mean")
    if op in ("groupby", "groupby_multi"):
        return "sorted" if params.get("sorted") else "hash"
    if op == "map":
        return str(params.get("fn") or "?")
    return None


def _node_rows(jobs, nrows):
    """Row estimate per node: an exact count where the IR knows one, else an
    upper bound with its reason (never an invented selectivity)."""
    by_out = {str(j["out"]): j for j in jobs}
    rows, note = {}, {}

    def resolve(name, seen=None):
        if name in rows:
            return rows[name]
        j = by_out.get(name)
        if j is None:
            return int(nrows)
        op = str(j["op"])
        if op == "series":
            vals = (j.get("params") or {}).get("values")
            try:
                rows[name] = int(len(vals))
            except TypeError:
                rows[name] = int(nrows)
                note[name] = "source length unknown: chain length"
            return rows[name]
        ins = [resolve(i) for i in (j.get("inputs") or ())]
        n_in = max(ins) if ins else int(nrows)
        if op == "reduce":
            rows[name] = 1
            note[name] = _ROW_BOUND["reduce"]
        elif op in _ROW_BOUND:
            rows[name] = n_in
            note[name] = _ROW_BOUND[op]
        else:
            rows[name] = n_in
        return rows[name]

    for name in by_out:
        resolve(name)
    return rows, note


def _factor(key, learn, learn_path, model_version):
    if not learn:
        return 1.0, {"why": "calibration disabled"}
    return learn_mod.factor(key, path=learn_path, model_version=model_version)


def _ms(est, factor=1.0):
    if not est.get("known"):
        return None
    return round(float(est["value"]) * float(factor), 6)


def _stage_costs(profile, desc, states, dtypes, sizes, learn, learn_path,
                 model_version):
    """Per-node {op_ms, read_ms, write_ms, evidence} from the cost model."""
    costs, evidence, unknown = {}, {}, []
    for node in desc["nodes"]:
        name, op = node["out"], node["op"]
        rows = int(node["rows"] or 0)
        dt = node["dtype"]
        rec = {"op_ms": 0.0, "read_ms": None, "write_ms": None, "raw": {}}
        ev = {}
        if op == "series":
            # Ingest view: its bytes ride the source open, which is a
            # separate decision. Structural zero, not a measured constant.
            ev["op_ms"] = {"known": True, "why": "source view; priced by the "
                                                 "source option"}
            rec["raw"]["op_ms"] = 0.0
        else:
            f, finfo = _factor(f"op.{op}", learn, learn_path, model_version)
            est = cost_model.estimate(profile, "op", op, x=rows, dtype=dt,
                                      detail=node.get("detail"))
            rec["raw"]["op_ms"] = _ms(est)
            rec["op_ms"] = _ms(est, f)
            ev["op_ms"] = {"known": est.get("known"),
                           "confidence": est.get("confidence"),
                           "source": est.get("source"),
                           "reason": est.get("reason"),
                           "calibration": (finfo if f != 1.0 else None)}
            if rec["op_ms"] is None:
                unknown.append({"out": name, "what": "op compute",
                                "reason": est.get("reason")})
        mb = cost_model.mb(sizes.get(name) or 0)
        f, _ = _factor("cache.read", learn, learn_path, model_version)
        est = cost_model.estimate(profile, "cache", "read", x=mb)
        rec["raw"]["read_ms"] = _ms(est)
        rec["read_ms"] = _ms(est, f)
        ev["read_ms"] = {"known": est.get("known"),
                         "source": est.get("source"),
                         "reason": est.get("reason"),
                         "state": states.get(name)}
        f, _ = _factor("cache.write", learn, learn_path, model_version)
        est = cost_model.estimate(profile, "cache", "write", x=mb)
        rec["raw"]["write_ms"] = _ms(est)
        rec["write_ms"] = _ms(est, f)
        ev["write_ms"] = {"known": est.get("known"),
                          "source": est.get("source"),
                          "reason": est.get("reason")}
        costs[name] = rec
        evidence[name] = ev
    return costs, evidence, unknown


def _sizes(desc, dtypes):
    out = {}
    for node in desc["nodes"]:
        dt = node["dtype"] or dtypes.get(node["out"])
        rows = int(node["rows"] or 0)
        out[node["out"]] = cost_model.bytes_for(rows, dt) if dt else None
    return out


def _shared_uses(desc):
    """How many roots reach each node (in-process reuse evidence)."""
    by_out = {n["out"]: n for n in desc["nodes"]}
    count = {}
    for root in desc["roots"]:
        seen = set()
        stack = [root]
        while stack:
            name = stack.pop()
            if name in seen:
                continue
            seen.add(name)
            count[name] = count.get(name, 0) + 1
            stack.extend(i for i in by_out.get(name, {}).get("inputs", ())
                         if i in by_out)
    return count


def _history(repeats, learn, learn_path, model_version, shared_uses=1):
    """Explicit instruction, else real usage history, else shared upstream."""
    if repeats is not None:
        return decide.forecast_repeats(explicit=repeats)
    if learn:
        data, _ = learn_mod.load(learn_path)
        # Same read-side guards as a factor: foreign hardware / NumFast /
        # cost-model version and stale entries are discarded.
        entries, _why = learn_mod.readable(data, model_version=model_version)
        if entries:
            runs = max(int(e.get("n") or 0) for e in entries.values()
                       if isinstance(e, dict))
            return decide.forecast_repeats(
                history={"observations": len(entries), "runs": runs},
                shared_uses=shared_uses)
    return decide.forecast_repeats(shared_uses=shared_uses)


def _block_options(jobs, nrows, dtypes, sizes, desc, costs, profile,
                   block_rows_options, planned_hits, planned_writes):
    """Blocked-execution alternatives, priced from the block plan."""
    options, refusals = [], {}
    row_bytes = 0
    for name in desc["roots"]:
        dt = dtypes.get(name)
        row_bytes += cost_model.itemsize(dt) or 0
    for br in block_rows_options:
        br = int(br)
        try:
            bp = _a("stage_block_plan")(jobs, int(nrows), br)
        except Exception as e:  # noqa: BLE001 - a refusal is a fact to report
            refusals[str(br)] = str(e).splitlines()[0]
            continue
        blocks = int(bp["blocks"])
        halo = int(bp["halo_before"])
        # Per-row compute over the block plus its halo, once per block.
        op_ms_per_row = None
        total_op_ms = 0.0
        known = True
        for name, c in costs.items():
            if c.get("op_ms") is None:
                known = False
                break
            total_op_ms += float(c["op_ms"])
        rows_total = max(1, int(nrows))
        if known:
            op_ms_per_row = total_op_ms / rows_total
        overhead = cost_model.estimate(profile, "block", "overhead_ms",
                                       x=blocks)
        ov_ms = (float(overhead["value"]) if overhead.get("known") else None)
        ms = None
        if op_ms_per_row is not None and ov_ms is not None:
            ms = (op_ms_per_row * (rows_total + halo * blocks)
                  + ov_ms * blocks)
        # Per-block cache work under a stage-cache plan: one entry per cached
        # stage per block, each with its own read or write.
        per_block_cache = 0.0
        cache_known = True
        for name in list(planned_hits) + list(planned_writes):
            mb = cost_model.mb(br * (cost_model.itemsize(dtypes.get(name))
                                     or 0))
            which = "read" if name in planned_hits else "write"
            est = cost_model.estimate(profile, "cache", which, x=mb)
            if not est.get("known"):
                cache_known = False
                break
            per_block_cache += float(est["value"]) * blocks
        if per_block_cache and cache_known and ms is not None:
            ms += per_block_cache
        peak = 0
        for node in desc["nodes"]:
            if node["op"] == "series":
                continue
            dt = node["dtype"] or dtypes.get(node["out"])
            peak += (cost_model.itemsize(dt) or 0) * min(br, int(nrows))
        for name in desc["roots"]:
            dt = dtypes.get(name)
            peak += (cost_model.itemsize(dt) or 0) * min(br, int(nrows))
        options.append({"block_rows": br, "blocks": blocks,
                        "halo_rows": halo, "ms": (None if ms is None
                                                  else round(ms, 3)),
                        "peak_bytes": peak, "known": ms is not None,
                        "per_block_cache_ms": round(per_block_cache, 3)
                        if cache_known else None})
    return options, refusals, row_bytes


def plan(jobs, roots, targets=(), dtypes=None, nrows=0, cache_dir=None,
         policy="auto", repeats=None, ram_budget_mb=None, block_rows=None,
         block_rows_options=None, source=None, learn=False, learn_path=None,
         profile=None, verify_data=False, max_bytes=None,
         min_rows=None, min_bytes=None, appended_rows=0, changed_block=None):
    """Decide the execution of one chain; see the module docstring.

    ``repeats`` is the expected rerun count (an explicit instruction). It is
    never invented: without it (and without learned history) the horizon is
    1 and auto stays conservative. ``ram_budget_mb`` is a hard limit for the
    ESTIMATED peak (decimal MB, the same unit as the profile); the actual
    peak RSS is measured after execution and is reported separately.
    ``source`` is an optional list of measured source options
    (``{"kind", "ms", "bytes", "available"}``). ``appended_rows`` /
    ``changed_block`` describe an append so the incremental rule can be
    consulted for the real execution.
    """
    t0 = time.perf_counter()
    if isinstance(profile, (str, os.PathLike)):
        profile = cost_model.load_profile(str(profile))
    prof = profile if profile is not None else cost_model.load_profile()
    pinfo = cost_model.profile_info(prof)
    model_version = (prof or {}).get("model_version") or cost_model.SCHEMA
    stale, stale_reasons, _ = cost_model.staleness(prof)

    roots = [str(r) for r in roots]
    targets = [str(t) for t in targets]
    dtypes = {str(k): str(v) for k, v in (dtypes or {}).items() if v}
    if policy not in ("off", "read", "explicit", "auto", "all"):
        raise ValueError(f"unknown stage policy {policy!r}")

    # 1. Cache state of every cacheable stage, read-only and dry (no payload
    #    read, no usage touch, no write on a miss). The caller's policy is the
    #    one used here: `off` never looks, `read` only reuses, `explicit`
    #    only considers marked targets, `auto` marked+heavy, `all` every
    #    cacheable op.
    states, stage_meta, entry_reasons = {}, {}, {}
    if cache_dir is not None or policy != "off":
        try:
            dry = _a("stage_plan")(
                jobs, roots=roots, targets=targets, dtypes=dtypes,
                nrows=int(nrows), cache_dir=cache_dir, policy=policy,
                read=True, write=False, dry=True,
                min_rows=(0 if min_rows is None else int(min_rows)),
                min_bytes=(0 if min_bytes is None else int(min_bytes)))
            for st in dry.get("stages", []):
                state = ("hit" if st["state"] in ("hit", "hit-manifest")
                         else ("miss" if st["candidate"] else "not-cached"))
                states[st["out"]] = state
                stage_meta[st["out"]] = {
                    "key": st.get("key"), "entry_key": st.get("entry_key"),
                    "reason": st.get("reason"), "explicit":
                    bool(st.get("explicit")), "rows": st.get("rows")}
                entry_reasons[st["out"]] = st.get("reason")
        except Exception as e:  # noqa: BLE001 - a dry lookup must not fail a plan
            entry_reasons["_error"] = str(e)

    # 2. The DAG and its row/size facts.
    desc = dag.descriptor(jobs, roots, dtypes)
    details = {str(j["out"]): _node_detail(j) for j in jobs}
    for node in desc["nodes"]:
        node["detail"] = details.get(node["out"])
    rows_by_out, row_notes = _node_rows(jobs, int(nrows))
    for node in desc["nodes"]:
        node["rows"] = rows_by_out.get(node["out"], node["rows"])
        node["rows_note"] = row_notes.get(node["out"])
    sizes = _sizes(desc, dtypes)
    shared = _shared_uses(desc)

    # 3. Measured costs per node.
    costs, evidence, unknown = _stage_costs(
        prof, desc, states, dtypes, sizes, learn, learn_path, model_version)

    # 4. Horizon forecast (never invented). Shared upstream uses are evidence
    #    of in-process reuse; a source view shared by every root is not (it is
    #    read once and saves no compute), so only computed stages count.
    shared_compute = max((shared.get(n["out"], 0) for n in desc["nodes"]
                          if n["op"] != "series"), default=0)
    forecast = _history(repeats, learn, learn_path, model_version,
                        shared_uses=max(1, shared_compute))
    horizon = int(forecast["repeats"])

    # 5. Whole-DAG plan: keep a hit only if it beats recomputation, then add
    #    writes one at a time while the horizon cost really drops.
    hit_choice = dag.choose_hits(desc, costs, states, repeats=horizon)
    cands = [n for n in states if states[n] == "miss"]
    write_choice = dag.choose_writes(
        desc, costs, base_hits=hit_choice["hits"], repeats=horizon,
        candidates=cands)
    chosen_plan = write_choice["plan"]
    # The policy is a real constraint on the decision, not a label:
    # `read` never writes, `off` does neither, and `explicit`/`auto`/`all`
    # already shaped which stages were candidates in the dry lookup.
    if policy == "read" and chosen_plan["writes"]:
        chosen_plan = {"hits": chosen_plan["hits"], "writes": ()}
        write_choice = {**write_choice, "plan": chosen_plan,
                        "method": write_choice["method"]
                        + "; writes dropped by policy=read"}
    elif policy == "off":
        chosen_plan = {"hits": (), "writes": ()}
        write_choice = {**write_choice, "plan": chosen_plan,
                        "method": write_choice["method"]
                        + "; no reuse under policy=off"}

    # 6. Per-stage ledger: the local break-even next to the DAG choice, so a
    #    disagreement (shared upstream!) is visible instead of hidden.
    stages = []
    for name in sorted(states):
        meta = stage_meta.get(name) or {}
        c = costs.get(name) or {}
        rows = int(rows_by_out.get(name) or 0)
        local = decide.decide_stage({
            "recompute": {"ms": (None if c.get("op_ms") is None
                                 else c["op_ms"] * horizon)},
            "reuse": ({"ms": (None if c.get("read_ms") is None
                              else c["read_ms"] * horizon)}
                      if states[name] == "hit" else
                      {"ms": None, "admissible": False,
                       "why": "no entry for this stage"}),
            "materialize": ({"ms": (None if None in (c.get("op_ms"),
                                                    c.get("write_ms"),
                                                    c.get("read_ms"))
                                    else c["op_ms"] + c["write_ms"]
                                    + (horizon - 1) * c["read_ms"])}
                            if states[name] == "miss" else
                            {"ms": None, "admissible": False,
                             "why": "already an entry (reuse instead)"}),
        }, repeats=horizon, policy=policy)
        be = decide.materialization_break_even(
            c.get("op_ms"), c.get("read_ms"), c.get("write_ms"))
        if name in chosen_plan["writes"]:
            chosen = "materialize"
        elif name in chosen_plan["hits"]:
            chosen = "reuse"
        else:
            chosen = "recompute"
        rejected = dict(local.get("rejected") or {})
        if local["chosen"] != chosen:
            rejected["local-choice"] = (
                f"local rule wanted {local['chosen']!r}; the whole-DAG cost "
                f"chose {chosen!r}")
        stages.append({
            "out": name, "op": next(n["op"] for n in desc["nodes"]
                                    if n["out"] == name),
            "dtype": dtypes.get(name), "rows": rows,
            "bytes": sizes.get(name), "state": states[name],
            "entry_key": meta.get("entry_key"),
            "shared_uses": shared.get(name, 0),
            "repeats": horizon,
            "ram_bytes": sizes.get(name),
            "disk_bytes": (sizes.get(name)
                           if chosen in ("reuse", "materialize") else 0),
            "costs": c, "evidence": evidence.get(name),
            "break_even": be, "local": local, "chosen": chosen,
            "why_rejected": rejected,
            "confidence": ("low" if stale else local.get("confidence")),
            "reason": meta.get("reason"),
        })

    # 7. Alternatives, all at the same horizon: recompute all, reuse hits
    #    only, materialize every candidate, adaptive.
    def _cost(pl):
        return dag.eval_horizon(desc, costs, pl, horizon)

    all_cands = sorted(states)
    alternatives = [
        {"name": "recompute-all", "cost": _cost({"hits": (), "writes": ()})},
        {"name": "reuse-only",
         "cost": _cost({"hits": hit_choice["hits"], "writes": ()})},
        {"name": "materialize-all",
         "cost": _cost({"hits": tuple(n for n in all_cands
                                      if states[n] == "hit"),
                        "writes": tuple(n for n in all_cands
                                        if states[n] == "miss")})},
        {"name": "adaptive", "cost": _cost(chosen_plan)},
    ]
    for alt in alternatives:
        alt["known"] = alt["cost"]["known"]
        # An unknown total is never reported as a number: the partial sum
        # is kept under its own name so the ledger still shows what is known.
        alt["ms"] = alt["cost"]["ms"] if alt["known"] else None
        if not alt["known"]:
            alt["partial_ms"] = alt["cost"]["ms"]
    best_alt = min((a for a in alternatives if a["known"]),
                   key=lambda a: a["ms"], default=None)

    # 8. Chunking: only when the chain can be blocked; never just because
    #    the array is big.
    ram_bytes = (None if ram_budget_mb is None
                 else cost_model.mb_bytes(ram_budget_mb))
    full_peak = dag.peak_bytes(desc, sizes, chosen_plan)
    chosen_cost = _cost(chosen_plan)
    # Chunking is a per-RUN decision: compare one run, not the horizon total
    # (the steady-state run when a first run pays the writes).
    full_run_ms = None
    if chosen_cost["known"]:
        full_run_ms = (chosen_cost.get("later_run_ms")
                       if horizon > 1 and chosen_cost.get("later_run_ms")
                       is not None else chosen_cost["ms"])
    chunk = decide.choose_chunked(
        full_ms=full_run_ms if chosen_cost["known"] else None,
        full_peak_bytes=full_peak,
        row_bytes=sum(cost_model.itemsize(dtypes.get(r)) or 0
                      for r in roots),
        ram_budget_bytes=ram_bytes, blocked_options=[])
    if block_rows is not None or block_rows_options is not None:
        options = ([int(block_rows)] if block_rows is not None
                   else [int(b) for b in block_rows_options])
        bopts, refusals, row_bytes = _block_options(
            jobs, nrows, dtypes, sizes, desc, costs, prof, options,
            chosen_plan["hits"], chosen_plan["writes"])
        chunk = decide.choose_chunked(
            full_ms=full_run_ms,
            full_peak_bytes=full_peak, row_bytes=row_bytes,
            ram_budget_bytes=ram_bytes, blocked_options=bopts)
        chunk["refusals"] = refusals
        if not bopts and refusals:
            chunk["reason"] = ("blocked execution refused by the block "
                               "planner: " + "; ".join(
                                   f"{k}: {v}" for k, v in refusals.items()))
    else:
        chunk["reason"] = chunk.get("reason") or "no block size offered"

    # 8b. Incremental rule, consulted for the REAL execution (not only by a
    #     benchmark): block reuse must beat the full rebuild on the full sum.
    incremental = None
    if block_rows is not None or block_rows_options is not None:
        incr_br = (int(block_rows) if block_rows is not None
                   else chunk.get("block_rows")
                   or (bopts[0]["block_rows"] if bopts else None))
        if incr_br:
            try:
                incremental = plan_incremental(
                    jobs, nrows, incr_br, appended_rows=appended_rows,
                    changed_block=changed_block, profile=prof,
                    cache_dir=cache_dir, repeats=horizon)
            except Exception as e:  # noqa: BLE001 - a refusal is a fact
                incremental = {"known": False, "chosen": "recompute",
                                "reason": f"incremental plan failed: {e}"}
            # Only a block size the PLANNER chose is overridable; an
            # explicit block_rows= is the caller's instruction.
            if (block_rows is None and chunk.get("mode") == "blocked"
                    and not chunk.get("memory_forced")
                    and incremental.get("known")
                    and incremental.get("chosen") == "recompute"):
                chunk = {**chunk, "mode": "full", "block_rows": None,
                         "reason": ("incremental rule: "
                                    + str(incremental.get("reason"))
                                    + "; the blocked execution is not applied"),
                         "overridden_by_incremental": True}

    # 9. Source option (prepared NFS / prepared representation / CSV / RAM).
    source_decision = None
    if source is not None:
        opts = []
        for o in source:
            mb = float(o.get("mb") or 0.0)
            kind = str(o.get("kind"))
            est = cost_model.estimate(prof, "source", kind, x=mb,
                                      dtype=o.get("dtype"))
            ms = o.get("ms")
            if ms is None:
                ms = _ms(est)
            opts.append({"kind": kind, "ms": ms, "mb": mb,
                         "available": bool(o.get("available", True)),
                         "bytes": o.get("bytes"),
                         "why": est.get("reason")})
        source_decision = decide.choose_source(opts)

    # 10. Budgets: RAM is hard for the ESTIMATE; the cache bound is disk.
    budget = {"ram_bytes": ram_bytes, "ram_estimate_bytes": full_peak,
             "ram_fits": (ram_bytes is None or full_peak <= ram_bytes),
             "disk_max_bytes": max_bytes,
             "note": "estimated working set, not measured RSS"}
    if chunk.get("mode") == "refuse":
        budget["admissible"] = False
        budget["error"] = ("no admissible plan under the RAM budget: "
                           + str(chunk.get("reason")))
    else:
        budget["admissible"] = True
    if chunk.get("mode") == "blocked":
        budget["ram_estimate_bytes"] = int(chunk.get("peak_bytes") or 0)
        budget["ram_fits"] = (ram_bytes is None
                              or budget["ram_estimate_bytes"] <= ram_bytes)

    # 11. Disk budget: drop the least beneficial writes until the chosen
    #     payloads fit the cache bound. Dropping a write never changes the
    #     result, only the reuse (the entries are optional by definition).
    dropped_writes = []
    if max_bytes is not None and chosen_plan["writes"]:
        def _write_bytes(names):
            return sum(int(sizes.get(n) or 0) for n in names)
        disk_cap = int(max_bytes)
        writes = list(chosen_plan["writes"])
        while writes and _write_bytes(writes) > disk_cap:
            order = [s["write"] for s in write_choice["steps"]]
            victim = next((w for w in reversed(order) if w in writes),
                          writes[-1])
            writes.remove(victim)
            dropped_writes.append({
                "out": victim,
                "why": (f"disk budget: {_write_bytes(chosen_plan['writes'])} B"
                        f" chosen > max_bytes={disk_cap} B")})
        chosen_plan = {"hits": chosen_plan["hits"],
                       "writes": sorted(writes)}

    # 12. The knobs the existing executor accepts.
    hits, writes = chosen_plan["hits"], chosen_plan["writes"]
    if not hits and not writes:
        cache_spec = {"enabled": False, "policy": "off",
                      "reason": "no profitable reuse or write"}
    else:
        cache_spec = {
            "enabled": True,
            # The requested policy is the executor's policy too: it shaped the
            # candidates above and it keeps its meaning below (read never
            # writes, auto keeps its thresholds, explicit only targets).
            "policy": policy,
            "targets": sorted(set(hits) | set(writes)),
            "read": True,
            "write": bool(writes) and policy != "read",
            "min_rows": min_rows, "min_bytes": min_bytes,
            "max_bytes": max_bytes,
            "reason": (f"{len(hits)} hit(s) reused, {len(writes)} "
                       "stage(s) materialized by the whole-DAG cost"),
        }
    knobs = {"cache": cache_spec,
             "policy": policy,
             "block_rows": (chunk.get("block_rows")
                            if chunk.get("mode") == "blocked" else None),
             "source": (source_decision or {}).get("chosen"),
             "source_decision": source_decision,
             "incremental": incremental}

    chosen_cost = _cost(chosen_plan)
    # Local calibration of the pipeline total: applied to the PREDICTION
    # (and to every alternative, so the reported numbers stay comparable).
    # It is one global multiplier, so it cannot reorder alternatives -- it
    # corrects the absolute estimate, not the choice.
    pl_factor, pl_info = _factor("pipeline", learn, learn_path, model_version)

    def _cal(v):
        return None if v is None else round(float(v) * pl_factor, 6)

    for alt in alternatives:
        if alt["known"]:
            alt["ms"] = _cal(alt["ms"])
    chosen_ms = _cal(chosen_cost["ms"]) if chosen_cost["known"] else None
    baseline_ms = (_cal(alternatives[0]["cost"]["ms"])
                   if alternatives[0]["cost"]["known"] else None)
    gain = (None if chosen_ms is None or baseline_ms is None
            else round(baseline_ms - chosen_ms, 6))
    first_run_ms = (_cal(chosen_cost.get("first_run_ms"))
                    if chosen_cost["known"] else None)
    later_run_ms = (_cal(chosen_cost.get("later_run_ms"))
                    if chosen_cost["known"] else None)
    return {
        "version": ADAPTIVE_VERSION,
        "profile": pinfo,
        "stale": stale, "stale_reasons": stale_reasons,
        "input": {"nrows": int(nrows), "stages": len(desc["nodes"]),
                  "cacheable": len(states),
                  "hits_available": sum(1 for s in states.values()
                                        if s == "hit"),
                  "roots": len(roots), "targets": len(targets)},
        "forecast": forecast, "horizon": horizon,
        "plan": chosen_plan,
        "stages": stages,
        "pipeline": {"baseline_ms": baseline_ms, "chosen_ms": chosen_ms,
                     "first_run_ms": first_run_ms,
                     "later_run_ms": later_run_ms,
                     # Uncalibrated values: learning must compare the actual
                     # against the raw prediction, or the applied factor
                     # feeds back into its own next observation.
                     "raw_chosen_ms": (chosen_cost["ms"]
                                       if chosen_cost["known"] else None),
                     "raw_first_run_ms": (chosen_cost.get("first_run_ms")
                                          if chosen_cost["known"] else None),
                     "raw_later_run_ms": (chosen_cost.get("later_run_ms")
                                          if chosen_cost["known"] else None),
                     "run_ms": (chosen_ms if horizon == 1 else None),
                     "gain_ms": gain, "repeats": horizon,
                     "alternatives": alternatives,
                     "best_alternative": (best_alt or {}).get("name"),
                     "method": write_choice["method"],
                     "steps": write_choice["steps"],
                     "dropped_hits": hit_choice["dropped"],
                     "calibration": (pl_info if pl_factor != 1.0 else None)},
        "chunking": chunk, "source": source_decision, "budget": budget,
        "unknown": unknown, "knobs": knobs, "dropped_writes": dropped_writes,
        "incremental": incremental,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
    }


def plan_incremental(jobs, nrows, block_rows, appended_rows=0,
                     changed_block=None, profile=None, cache_dir=None,
                     repeats=1):
    """Incremental (append) vs full rebuild for a blocked cached chain.

    Block invalidation reuses ONLY the proven S23 rules: a value change
    invalidates its block and the blocks whose halo reaches it for stateless
    ops, and every later block for ewm (unbounded memory); an append keeps
    every complete earlier block. Cost parts come from the measured profile;
    a missing measurement makes the decision unknown and it chooses the
    rebuild.
    """
    prof = profile if profile is not None else cost_model.load_profile()
    bp = _a("stage_block_plan")(jobs, int(nrows), int(block_rows))
    blocks = int(bp["blocks"])
    kinds = bp.get("kinds") or {}
    halo = int(bp["halo_before"])
    appended = int(appended_rows or 0)
    if changed_block is None and appended:
        changed_block = max(0, (int(nrows) - appended) // int(block_rows))
    changed = set()
    if changed_block is not None:
        k = int(changed_block)
        for name, kind in kinds.items():
            if kind == "ewm":
                changed.update(range(k, blocks))
            else:
                # the block plus every later block whose halo reaches it
                reach = k + int(math.ceil(halo / max(1, int(block_rows)))) + 1
                changed.update(range(k, min(blocks, reach)))
    else:
        changed = {blocks - 1} if appended else set()
    unchanged = blocks - len(changed)
    rows_total = max(1, int(nrows))
    # Per-block compute. The op costs are measured for the WHOLE chain at
    # rows_total (the profile span starts at 1M rows); a block of
    # block_rows rows has no measurement of its own, and concluding a
    # smaller size from a larger benchmark is exactly what the cost model
    # refuses (fixed overhead would be under-estimated). The measured total
    # is therefore ALLOCATED over the blocks -- including the halo work
    # each block re-executes -- instead of extrapolated downward.
    op_ms_total = 0.0
    known = True
    by_out = {str(j["out"]): j for j in jobs}
    for name, kind in kinds.items():
        if kind == "refused":
            continue
        op = str(by_out.get(name, {}).get("op") or "?")
        if op == "series":
            # Ingest view: no compute, priced by the source open.
            continue
        est = cost_model.estimate(prof, "op", op, x=rows_total)
        if not est.get("known"):
            known = False
            break
        op_ms_total += float(est["value"])
    op_ms_block = (op_ms_total * (int(block_rows) + halo) / rows_total
                   if known else None)
    mb = cost_model.mb(int(block_rows) * 8)
    rd = cost_model.estimate(prof, "cache", "read", x=mb)
    wr = cost_model.estimate(prof, "cache", "write", x=mb)
    res_mb = cost_model.mb(rows_total * 8)
    repub = cost_model.estimate(prof, "cache", "write", x=res_mb)
    # EWM state is a constant-size carry (one value per block boundary for
    # adjust=False), restored by a copy: a structural zero, not a measured
    # constant. The block planner refuses unbounded state, so no payload is
    # restored here.
    state_restore = 0.0
    parts = {
        "changed_blocks": len(changed),
        "unchanged_blocks": unchanged,
        "block_compute_ms": op_ms_block,
        "block_read_ms": (float(rd["value"]) if rd.get("known") else None),
        "block_write_ms": (float(wr["value"]) if wr.get("known") else None),
        "state_restore_ms": state_restore,
        "state_restore_note": ("no ewm state" if not bp.get("ewm_node")
                               else "constant-size adjust=False carry; the "
                                    "per-block compute already includes it"),
        "republish_ms": (float(repub["value"]) if repub.get("known")
                         else None),
    }
    full_ms = op_ms_total if known else None
    res = decide.choose_incremental(full_ms, parts)
    res["blocks"] = blocks
    res["changed_block_indices"] = sorted(changed)
    res["rules"] = "S23 invalidation table (stateless halo, ewm to the end, "\
                   "append keeps complete earlier blocks)"
    return res


def plan_source(options, profile=None):
    """Source-level choice among measured options (same rule as in plan())."""
    prof = profile if profile is not None else cost_model.load_profile()
    opts = []
    for o in options or []:
        est = cost_model.estimate(prof, "source", str(o.get("kind")),
                                  x=float(o.get("mb") or 0.0),
                                  dtype=o.get("dtype"))
        opts.append({"kind": o.get("kind"),
                     "ms": o.get("ms") if o.get("ms") is not None
                     else _ms(est),
                     "available": bool(o.get("available", True)),
                     "bytes": o.get("bytes"), "why": est.get("reason")})
    return decide.choose_source(opts)


def version_info():
    return {"adaptive": ADAPTIVE_VERSION,
            "cost_model": cost_model.COST_MODEL_VERSION,
            "learn": learn_mod.version_info(),
            "principles": ["lowest full cost", "exact semantics",
                           "unknown never enables an optimisation"]}
