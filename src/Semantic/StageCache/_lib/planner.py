# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""Reuse planning for one chain execution.

The plan is a pure function of the job DAG plus the entries that exist on
disk, and it answers four questions before anything is executed:

1. Which nodes may be reused (a content identity, a cacheable op, a declared
   logical dtype, a policy that wants it)?
2. Which of those already have a valid entry, and can its payload be read as
   the dtype the graph expects?
3. Which jobs become dead once a hit stops the backward walk at its inputs?
4. Which misses are worth writing after execution, and what did the whole
   decision cost in bytes and milliseconds?

The backward walk is the dependency invalidation: a node is reached only
through kept outputs, and a reused node stops the walk at itself, so its
producers are pruned -- unless another kept output still needs them, which
the shared `kept` set handles.

No expression language is added: the input is the chain's own ``jobs[]``
(the same list ``Chain.jobs()`` exposes) and the output is that list with
entries dropped and hit nodes replaced by source nodes.
"""

from __future__ import annotations

import time

import numpy as np

from . import identity, keys, registry, store

PLANNER_VERSION = "stage-plan-v1"

#: Policies. `off` and `read` never write; `auto` is the conservative default.
POLICIES = ("off", "explicit", "auto", "all", "read")

POLICY_HELP = {
    "off": "no reuse, no writes (the cache fields are ignored)",
    "read": "reuse existing entries only; never write",
    "explicit": "only stages marked with materialize()",
    "auto": "marked stages plus heavy ops above the row threshold",
    "all": "every cacheable op above the thresholds (experiments)",
}

#: Automatic policy thresholds: below these a write cannot pay for itself
#: (one page of metadata plus a lock is already milliseconds). The
#: benchmarks measure the real break-even; these are the conservative gate.
MIN_ROWS = 65536
MIN_BYTES = 1 << 20


#: Dtypes the v1 payload can carry: one NFS column, no dictionary sidecar.
CACHEABLE_DTYPES = ("int32", "int64", "float32", "float64", "bool",
                    "timestamp")


def _candidate(record, dtype, targets, policy, nrows, min_rows):
    """(bool, reason) -- may this node be persisted-and-reused at all?"""
    reg = registry.classify(record["op"])
    if record["key"] is None:
        return False, f"no content identity: {record['reason']}"
    if not reg["cacheable"]:
        return False, reg["reason"] or "op not cacheable"
    if dtype is None:
        return False, ("logical dtype unknown to the chain: v1 only caches "
                       "columns and explicitly marked stages")
    if dtype not in CACHEABLE_DTYPES:
        return False, (f"dtype {dtype!r} is not carried by the v1 payload "
                       f"({', '.join(CACHEABLE_DTYPES)})")
    explicit = record["out"] in targets
    if policy == "explicit" and not explicit:
        return False, "not marked (policy=explicit)"
    if policy == "auto" and not explicit:
        if not reg["heavy"]:
            return False, "light op (policy=auto)"
        if nrows < min_rows:
            return False, f"below row threshold ({nrows} < {min_rows})"
    return True, None


def _logical_ok(logical, physical, want):
    """Does a stored payload really carry the logical dtype the graph wants?"""
    if logical != want:
        return False
    if want == "timestamp":
        return str(physical) == "int64"
    return True


def plan(jobs, roots, targets=(), dtypes=None, nrows=0, cache_dir=None,
         policy="auto", verify_data=False, max_bytes=None, read=True,
         write=True, min_rows=MIN_ROWS, min_bytes=MIN_BYTES, touch=True,
         dry=False):
    """Decide reuse for one execution; see the module docstring.

    ``dry=True`` answers "what is reusable right now" without reading any
    payload, touching any entry or injecting anything: a manifest hit is
    reported as ``hit-manifest`` (the dtype check happens on a real open).

    ``read`` and ``write`` are independent knobs: a write-only run
    (``read=False, write=True``) never looks an entry up but still marks every
    candidate stage so ``commit`` publishes it; a read-only run
    (``write=False``) reuses without writing.
    """
    if policy not in POLICIES:
        raise ValueError(f"stage policy must be one of {POLICIES}, got "
                         f"{policy!r}")
    dtypes = {str(k): str(v) for k, v in (dtypes or {}).items() if v}
    targets = [str(t) for t in targets]
    roots = [str(r) for r in roots]
    target_set = set(targets)
    t0 = time.perf_counter()
    records = identity.node_records(jobs)
    t_identity = time.perf_counter() - t0
    by_out = {r["out"]: r for r in records}
    index = {r["out"]: i for i, r in enumerate(records)}

    stages = []
    kept = set()
    hits = {}
    lookup_s = 0.0
    read_s = 0.0
    stack = list(dict.fromkeys([*targets, *roots]))
    while stack:
        name = stack.pop()
        if name in kept:
            continue
        kept.add(name)
        rec = by_out.get(name)
        if rec is None:
            continue
        dtype = dtypes.get(name)
        st = {"out": name, "op": rec["op"], "key": rec["key"],
              "dtype": dtype, "explicit": name in target_set,
              "candidate": False, "state": "not-cached", "reason": None,
              "key_fields": None, "bytes_read": 0, "rows": rec["nrows"],
              "payload": None, "entry_dir": None, "entry_key": None}
        ok, why = _candidate(rec, dtype, target_set, policy, int(nrows),
                             int(min_rows))
        if ok:
            # `read` and `write` are independent knobs: a write-only run
            # (read=False, write=True) still marks the stage as a candidate so
            # commit() publishes it; it simply never looks an entry up. The
            # key is computed either way -- it is what a write records.
            st["candidate"] = True
            kf = keys.key_fields(store.kernel(), rec, dtype)
            st["key_fields"] = kf
            if read:
                t1 = time.perf_counter()
                res = store.check(kf, cache_dir, verify_data=verify_data,
                                  touch=touch and not dry)
                lookup_s += time.perf_counter() - t1
                # The cache ENTRY key (digest of the key fields), not the node
                # identity: it is what eviction protects.
                st["entry_key"] = res.get("key")
                st["entry_dir"] = res.get("entry_dir")
                if res.get("hit") and dry:
                    st["state"] = "hit-manifest"
                    stages.append(st)
                    continue
                if res.get("hit"):
                    t2 = time.perf_counter()
                    try:
                        values, validity, logical = store.read_stage(
                            res["payload"])
                    except Exception as e:  # noqa: BLE001 - a bad payload is a miss
                        st["reason"] = f"payload unreadable: {e}"
                    else:
                        physical = str(values.dtype)
                        if not _logical_ok(logical, physical, dtype):
                            st["reason"] = (f"payload dtype {logical}/{physical} "
                                            f"does not match {dtype}")
                        else:
                            st["state"] = "hit"
                            st["bytes_read"] = int(values.nbytes)
                            st["payload"] = {
                                "values": values, "validity": validity,
                                "dtype": logical, "physical": physical,
                                "rows": int(len(values)),
                                "null_rows": (0 if validity is None else
                                              int((~validity).sum()))}
                            stages.append(st)
                            hits[name] = len(stages) - 1
                            read_s += time.perf_counter() - t2
                            continue
                else:
                    st["reason"] = f"miss: {res.get('reason')}"
                st["state"] = "miss"
            else:
                st["state"] = "miss" if write else "not-cached"
                st["reason"] = ("read disabled: write-only run"
                                if write else "read and write disabled")
        else:
            st["reason"] = why
        stages.append(st)
        for i in rec["inputs"]:
            if i in by_out:
                stack.append(i)

    # Dependency pruning. Only jobs that a reused stage makes DEAD are
    # dropped: everything upstream of a hit that no kept output still needs.
    # A job that is simply not reachable from the roots (a reduce node read
    # directly, a groupby carry read through a side buffer) is kept -- pruning
    # by reachability alone would silently delete buffers the chain reads
    # outside the DAG.
    dead = set()
    seen = set()
    stack = [i for name in hits for i in by_out[name]["inputs"]]
    while stack:
        x = stack.pop()
        if x in seen:
            continue
        seen.add(x)
        if x not in kept:
            dead.add(x)
        stack.extend(by_out[x]["inputs"])
    keep_idx = [i for i, j in enumerate(jobs)
                if j["out"] not in dead and j["out"] not in hits]
    injections = []
    for name, si in hits.items():
        pl = stages[si]["payload"]
        injections.append({"index": index[name], "out": name,
                           "values": pl["values"],
                           "validity": pl["validity"],
                           "dtype": pl["dtype"],
                           "physical": pl["physical"]})
    hit_count = sum(1 for s in stages if s["state"] in ("hit", "hit-manifest"))
    miss_count = sum(1 for s in stages
                     if s["candidate"]
                     and s["state"] not in ("hit", "hit-manifest"))
    counts = {
        "jobs_before": len(jobs),
        "jobs_after": len(keep_idx),
        "jobs_skipped": len(jobs) - len(keep_idx),
        "stages": len(stages),
        "hits": hit_count,
        "misses": miss_count,
        "not_cached": sum(1 for s in stages if not s["candidate"]),
        "injected": len(injections),
    }
    return {
        "version": PLANNER_VERSION,
        "policy": policy,
        "cache_dir": (str(store.root(cache_dir)) if read or write else None),
        "keep": keep_idx,
        "injections": injections,
        "stages": stages,
        "hits": hits,
        "counts": counts,
        "read": bool(read),
        "write": bool(write),
        "max_bytes": max_bytes,
        "min_bytes": int(min_bytes),
        "dry": bool(dry),
        "verify_data": bool(verify_data),
        "identity_version": identity.IDENTITY_VERSION,
        "registry_version": registry.REGISTRY_VERSION,
        "elapsed_ms": {"identity": round(t_identity * 1000.0, 3),
                       "lookup": round(lookup_s * 1000.0, 3),
                       "read": round(read_s * 1000.0, 3)},
    }


def commit(plan, buffers, cache_dir=None, max_bytes=None):
    """Write the executed misses that the plan selected. Never raises.

    A cache write failure must never fail a query that already produced its
    result: the error is recorded in the report and the result is returned.

    ``max_bytes`` is also honoured on a run that only READ hits (nothing was
    written, so publication never ran its eviction): the entry the run just
    used is protected. The block executor passes the bound once, on its last
    block, so a blocked run does not sweep the root per block.
    """
    out = {"written": [], "bytes_written": 0, "errors": [],
           "concurrent": [], "evicted": None, "elapsed_ms": 0.0}
    t0 = time.perf_counter()
    writing = bool(plan.get("write")) and plan.get("policy") != "read"
    if writing:
        for st in plan["stages"]:
            if st["state"] != "miss" or not st["candidate"]:
                continue
            name = st["out"]
            if name not in buffers:
                st["state"] = "dropped"
                st["reason"] = st["reason"] or "result not in buffers"
                continue
            values = buffers[name]
            validity = buffers.get(name + "#validity")
            if validity is not None:
                validity = _as_validity(validity)
            raw_bytes = int(np.asarray(values).nbytes) + (
                0 if validity is None else int(validity.nbytes))
            if (plan.get("policy") == "auto" and not st["explicit"]
                    and raw_bytes < int(plan.get("min_bytes") or 0)):
                st["state"] = "skipped-cheap"
                st["reason"] = (f"write would cost more than it saves "
                                f"({raw_bytes} B < {plan['min_bytes']} B, "
                                "policy=auto)")
                continue
            try:
                man, hit = store.publish(
                    st["key_fields"], values, validity, st["dtype"], st["op"],
                    cache_dir=cache_dir,
                    max_bytes=max_bytes if max_bytes is not None
                    else plan.get("max_bytes"))
            except Exception as e:  # noqa: BLE001 - never fail a finished query
                st["state"] = "write-failed"
                st["reason"] = f"write failed: {e}"
                out["errors"].append({"out": name, "error": str(e)})
                continue
            if hit:
                st["state"] = "reused-concurrent"
                out["concurrent"].append({"out": name, "key": st["key"]})
            else:
                st["state"] = "written"
                size = int((man.get("prepared") or {}).get("data_bytes") or 0)
                st["bytes_written"] = size
                out["bytes_written"] += size
                out["written"].append({"out": name, "key": st["key"],
                                       "bytes": size})
    hit_keys = [st["entry_key"] for st in plan["stages"]
                if st["state"] == "hit" and st.get("entry_key")]
    if max_bytes is not None and hit_keys and not out["written"]:
        out["evicted"] = store.evict_after_hit(hit_keys[0], int(max_bytes),
                                              cache_dir)
    out["elapsed_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
    return out


def _as_validity(v):
    try:
        return np.ascontiguousarray(np.asarray(v, dtype=bool))
    except Exception:  # noqa: BLE001
        return None


def report(plan, commit_result=None):
    """JSON-safe diagnostic report of one cached execution."""
    rep = {
        "version": PLANNER_VERSION,
        "policy": plan["policy"],
        "cache_dir": plan.get("cache_dir"),
        "counts": dict(plan["counts"]),
        "stages": [],
        "elapsed_ms": dict(plan.get("elapsed_ms") or {}),
        "bytes_read": sum(int(s["bytes_read"]) for s in plan["stages"]),
        "bytes_written": 0,
        "injections": [{"out": i["out"], "index": i["index"],
                        "dtype": i["dtype"]} for i in plan["injections"]],
        "keep_jobs": len(plan["keep"]),
    }
    for st in plan["stages"]:
        kf = st.get("key_fields") or {}
        rep["stages"].append({
            "out": st["out"], "op": st["op"],
            "key": (st["key"] or "")[:16] or None,
            "key_full": st["key"],
            "dtype": st["dtype"], "explicit": st["explicit"],
            "candidate": st["candidate"], "state": st["state"],
            "reason": st["reason"], "rows": st["rows"],
            "bytes_read": int(st["bytes_read"]),
            "bytes_written": int(st.get("bytes_written") or 0),
            "contract": kf.get("contract"),
        })
    if commit_result is not None:
        rep["bytes_written"] = int(commit_result["bytes_written"])
        rep["write_errors"] = list(commit_result["errors"])
        rep["concurrent_writers"] = list(commit_result["concurrent"])
        ev = commit_result.get("evicted")
        rep["evicted"] = None if ev is None else {
            "max_bytes": ev.get("max_bytes"),
            "bytes_before": ev.get("bytes_before"),
            "bytes_after": ev.get("bytes_after"),
            "entries": len(ev.get("evicted") or []),
            "skipped_locked": len(ev.get("skipped_locked") or []),
        }
        rep["elapsed_ms"]["write"] = commit_result["elapsed_ms"]
    return rep


def explain(rep):
    """Human-readable rendering of ``report()`` (which stages ran, why)."""
    lines = []
    c = rep["counts"]
    blocked = rep.get("mode") == "blocked"
    head = ("stage cache (blocked): " if blocked else "stage cache: ")
    lines.append(
        f"{head}policy={rep['policy']} dir={rep['cache_dir'] or '-'}"
        + (f" blocks={rep['blocks']}" if blocked else ""))
    lines.append(
        f"  jobs {c['jobs_before']} -> {c['jobs_after']} "
        f"({c['jobs_skipped']} skipped), stages {c['stages']}: "
        f"{c['hits']} reused, {c['misses']} computed"
        + (f", {c['not_cached']} not cacheable" if c['not_cached'] else ""))
    lines.append(
        f"  bytes read {rep['bytes_read']:,}, written "
        f"{rep['bytes_written']:,}; ms "
        + ", ".join(f"{k}={v}" for k, v in rep["elapsed_ms"].items()))
    if rep.get("evicted"):
        ev = rep["evicted"]
        lines.append(f"  evicted {ev['entries']} entries after a read-only "
                     f"run ({ev['bytes_before']} -> {ev['bytes_after']} B, "
                     f"max {ev['max_bytes']})")
    if blocked:
        # One row per (stage, key): a stage whose identity changed across
        # blocks appears twice, which is the invalidation evidence.
        for st in rep["stages"]:
            states = ", ".join(f"{k} x{v}" for k, v in st["states"].items())
            cost = []
            if st["bytes_read"]:
                cost.append(f"{st['bytes_read']} B read")
            if st["bytes_written"]:
                cost.append(f"{st['bytes_written']} B written")
            why = f" ({'; '.join(st['reasons'])})" if st["reasons"] else ""
            lines.append(f"  - {st['out']} [{st['op']}] {states}"
                         + (f", {', '.join(cost)}" if cost else "") + why)
        return "\n".join(lines)
    for st in rep["stages"]:
        tag = st["state"]
        why = f" ({st['reason']})" if st["reason"] else ""
        lines.append(f"  - {st['out']} [{st['op']}] {tag}{why}")
    return "\n".join(lines)
