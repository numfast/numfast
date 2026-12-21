# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""Blocked execution of row-aligned time-series chains.

WHY A HALO, NOT INDEPENDENT BLOCKS. A trailing window at the first row of a
block needs the rows before it. Executing each block as an independent
array would silently change the answer at every boundary. This executor
therefore gives each block the rows its operations actually need:

* halo_before / halo_after are propagated backwards over the DAG: a
  rolling(window=W) needs W-1 preceding rows, shift(n) needs |n| on one
  side, and a chain rolling -> shift adds both along the path (a fixed
  point over the job list, not a single op's guess).
* only the interior of the block is kept; halo rows are trimmed.
* partition_by windows are REFUSED: the preceding W-1 members of a
  partition may be arbitrarily far back in row distance, so a fixed row
  halo is not exact. ``block_plan`` raises before executing anything.

EWM CARRIES STATE. ``ewm(adjust=False)`` is a recurrence; a block boundary
would restart it. The executor prepends a synthetic prefix: one observation
row carrying the previous block's last EWM value, followed by as many
missing rows as there were trailing missing observations before the slice.
The kernel's own recurrence then produces EXACTLY the whole-series state --
the prefix rows are trimmed from the result. This is exact, not an
approximation, and it is validated bit-for-bit against the full array.
``ewm(adjust=True)`` normalises by a history-dependent denominator that one
prefix row cannot reproduce, so it is REFUSED by name rather than
approximated.

MERGEABLE AGGREGATES. ``reduce`` over the whole column is merged from
per-block reductions only for ops whose merge is exact: ``count``, ``sum``
on a provably integer lane, and ``min``/``max`` on any lane. The merge is
the full reduce's, not an approximation:

* a block with no valid observation answers NaN for sum/min/max (the
  kernel's all-NA rule), so NaN partials are SKIPPED -- a NaN partial never
  poisons a merge although the reduce contract is skipna=True, and an
  all-missing column still merges to NaN;
* min/max apply the IEEE zero rule (min prefers -0.0, max +0.0), which is
  what the kernel's minNum/maxNum answers;
* ``sum`` over a float lane is REFUSED: block partials add in another
  association than the whole-array scan, so the last bit can differ. The
  lane must be provably integer (a conservative static walk; an unknown
  lane is refused, never merged on a guess).

mean/var/std/median are refused: their partial statistics are not
recoverable from a block's final value.

WHAT IS REFUSED, BY NAME: any op that changes the row space (filter, sort,
gather, slice, group, join), prefix-dependent windows (expanding), and
TEXT/RNG stages. A source the slicer cannot slice (anything but a 1-D numpy
values array of the chain's length) is refused too: passing it whole to
every block would be a wrong result from row 0. ``block_plan`` raises
before any execution, never in the middle of a result.

PER-BLOCK STAGE CACHE. Each block is a normal execution with its own content
identity (the slice plus the carried state), so the StageCache plan runs per
block: an append leaves earlier blocks' identities untouched and only the
tail recomputes -- incremental execution falls out of the same mechanism,
not a second one.
"""

from __future__ import annotations

import math
import time

import numpy as np

from . import planner as _planner
from . import store

BLOCK_VERSION = "stage-blocks-v1"

#: Ops that are row-local: the result of row i depends on row i only.
ALIGNED = frozenset({
    "map", "compare", "mask", "where", "cast", "is_null", "map_round",
    "datetime_extract", "lookup", "isin", "pack_keys",
})

#: Trailing-window ops: halo = window - 1.
WINDOW = frozenset({"rolling_sum", "rolling_agg"})

#: Ops the executor understands beyond ALIGNED/WINDOW.
POSITIONAL = frozenset({"shift"})
EWM = frozenset({"ewm_agg"})
MERGE_REDUCE = frozenset({"reduce"})

#: Reduce ops whose block partials merge exactly (per lane rule below).
MERGEABLE_REDUCE_OPS = ("sum", "count", "min", "max")

#: Lanes whose reduce(sum) partials are exact integers (no re-association
#: rounding). `sum` over any other lane is refused by name.
_INT_LANES = ("int32", "int64", "bool", "timestamp")

#: rolling agg codes that preserve an integer lane: sum, min, max.
_ROLLING_INT_PRESERVING = (0, 2, 3)


def _kernel():
    return store.kernel()


def _a(name):
    return _kernel().alias[name]


def _fail(what, fix):
    return ValueError(f"blocks: {what} Fix: {fix}.")


def _execute(jobs):
    """Run jobs[] through the same compiler/planner/CPU executor as a chain."""
    a = _a
    graph = a("optimize")(a("compile")(jobs))
    return a("cpu_execute")(graph["nodes"])


def _check_leaf(job, nrows):
    """Refuse a source column the block slicer cannot slice exactly.

    ``_slice_jobs`` slices a 1-D numpy values array by position. Anything
    else (a Python list, a 2-D array, a scalar) would be handed WHOLE to
    every block while the other columns are sliced, which is a wrong
    result from row 0 with the right shape -- the one failure this check
    exists to make impossible.
    """
    params = job.get("params") or {}
    vals = params.get("values")
    if isinstance(vals, np.ma.MaskedArray):
        raise _fail(
            f"source column {job['out']!r} carries a masked array: the "
            "block slicer would drop the mask silently",
            "pass data and a validity mask separately")
    if not isinstance(vals, np.ndarray) or vals.ndim != 1:
        raise _fail(
            f"source column {job['out']!r} carries "
            f"{type(vals).__name__} values, which the block slicer cannot "
            "slice (only a 1-D numpy array is sliced; anything else would "
            "be passed whole to every block)",
            "wrap the column in a 1-D numpy array before blocking")
    if len(vals) != nrows:
        raise _fail(
            f"source column {job['out']!r} has {len(vals)} rows but the "
            f"chain has {nrows}: a row-space changing op is in the chain",
            "run the row-space change before/after the blocked part")
    valid = params.get("validity")
    if valid is not None:
        va = np.asarray(valid)
        if va.ndim != 1 or len(va) != nrows:
            raise _fail(
                f"validity of source column {job['out']!r} has shape "
                f"{va.shape}, not ({nrows},): it cannot be sliced with the "
                "values",
                "pass a 1-D validity mask aligned with the column")


def _int_lane(by_out, memo, name):
    """True only when the node's value lane is provably integer-like.

    Conservative by construction: an op (or a param) that could produce a
    float answers False, and a blocked ``reduce(sum)`` over it is refused by
    name instead of merged on a guess. The whitelist below is exactly the
    integer-preserving part of the blocked op set.
    """
    if name in memo:
        return memo[name]
    job = by_out.get(name)
    if job is None:
        memo[name] = False
        return False
    op = job["op"]
    p = job.get("params") or {}
    if op == "series":
        ok = p.get("dtype") in _INT_LANES
    elif op in ("compare", "mask", "is_null", "isin", "datetime_extract",
                "pack_keys"):
        ok = True
    elif op == "cast":
        ok = p.get("dtype") in _INT_LANES
    elif op in ("shift", "cumsum", "rolling_sum"):
        ok = _int_lane(by_out, memo, job["inputs"][0])
    elif op == "rolling_agg":
        ok = (int(p.get("agg", -1)) in _ROLLING_INT_PRESERVING
              and _int_lane(by_out, memo, job["inputs"][0]))
    elif op == "map":
        ok = (p.get("fn") != "div"
              and not isinstance(p.get("value"), float)
              and _int_lane(by_out, memo, job["inputs"][0]))
    else:
        ok = False
    memo[name] = ok
    return ok


# -- static analysis ---------------------------------------------------------

def _classify(job):
    op = job["op"]
    if op == "series":
        return "leaf"
    if op in ALIGNED:
        return "aligned"
    if op in WINDOW:
        return "window"
    if op in POSITIONAL:
        return "positional"
    if op in EWM:
        return "ewm"
    if op in MERGE_REDUCE:
        return "reduce"
    return "refused"


def _halo_of(job):
    """(before, after) extra rows this op needs from its neighbours."""
    kind = _classify(job)
    p = job.get("params") or {}
    if kind == "window":
        w = int(p.get("window") or 1)
        return max(0, w - 1), 0
    if kind == "positional":
        n = int(p.get("periods") or 0)
        return (n, 0) if n >= 0 else (0, -n)
    return 0, 0


def block_plan(jobs, nrows, block_rows):
    """Static analysis of a chain for blocked execution.

    Returns a record with the per-node requirements, the block size and the
    ops involved. Raises a named ValueError when the chain is not
    block-executable. Reads nothing.
    """
    nrows = int(nrows)
    block_rows = int(block_rows)
    if block_rows < 1:
        raise _fail(f"block_rows must be >= 1, got {block_rows}",
                    "pass a positive block size")
    leaves = [j for j in jobs if j["op"] == "series"]
    if not leaves:
        raise _fail("no source column to slice", "start the chain from a table")
    for j in leaves:
        _check_leaf(j, nrows)
    by_out = {j["out"]: j for j in jobs}
    req_before = {}
    req_after = {}
    kinds = {}
    ewm_nodes = []
    reduce_nodes = []
    for j in jobs:
        kinds[j["out"]] = _classify(j)
        if kinds[j["out"]] == "refused":
            raise _fail(
                f"op {j['op']!r} at node {j['out']!r} has no blocked "
                "semantics in v1 (it is not row-local, a trailing window, "
                "shift, ewm(adjust=False) or a mergeable reduce)",
                "execute it as a whole array, or split the chain")
        if kinds[j["out"]] == "window" and (j.get("params") or {}).get(
                "partition"):
            raise _fail(
                "a partition_by window cannot be blocked in v1: the preceding "
                "W-1 members of a partition may be arbitrarily far back in "
                "row distance, so a fixed row halo is not exact",
                "run the partitioned window on the whole array")
        if kinds[j["out"]] == "ewm":
            ewm_nodes.append(j["out"])
            if (j.get("params") or {}).get("adjust", True):
                raise _fail(
                    "ewm(adjust=True) cannot be carried across blocks "
                    "exactly: its normalisation depends on the whole "
                    "history, which one prefix row cannot reproduce",
                    "use adjust=False, or run ewm(adjust=True) on the whole "
                    "array")
            if int((j.get("params") or {}).get("min_periods") or 0) > 1:
                raise _fail(
                    "ewm(min_periods>1) cannot be carried across blocks: the "
                    "prefix row cannot represent the observation count",
                    "use min_periods<=1, or run ewm on the whole array")
        if kinds[j["out"]] == "reduce":
            reduce_nodes.append(j)
            op = (j.get("params") or {}).get("op")
            if op not in MERGEABLE_REDUCE_OPS:
                raise _fail(
                    f"reduce({op!r}) does not merge exactly from block "
                    "partials (mergeable: count, min/max on any lane, sum on "
                    "an integer lane)",
                    "reduce the whole column, or use a mergeable op")
            if op == "sum" and not _int_lane(by_out, {}, j["inputs"][0]):
                raise _fail(
                    f"reduce(sum) at {j['out']!r} reads "
                    f"{j['inputs'][0]!r}, whose value lane is not provably "
                    "integer: float block partials add in another "
                    "association than the whole-array scan, so the last bit "
                    "can differ",
                    "cast the column to int64 before the reduce, or reduce "
                    "the whole column")
    if len(ewm_nodes) > 1:
        raise _fail(
            f"chain has {len(ewm_nodes)} ewm stages: v1 carries at most one",
            "compute one ewm per blocked chain")
    # Backward fixed point: requirement of every node's own output.
    for j in reversed(jobs):
        base_b = req_before.get(j["out"], 0)
        base_a = req_after.get(j["out"], 0)
        hb, ha = _halo_of(j)
        for inp in j["inputs"]:
            req_before[inp] = max(req_before.get(inp, 0), base_b + hb)
            req_after[inp] = max(req_after.get(inp, 0), base_a + ha)
    halo_before = max([req_before.get(j["out"], 0) for j in leaves] or [0])
    halo_after = max([req_after.get(j["out"], 0) for j in leaves] or [0])
    if block_rows <= halo_before:
        # A block must be longer than its halo, otherwise the state slice of
        # the next block would start inside the previous block.
        raise _fail(
            f"block_rows={block_rows} <= halo {halo_before}",
            f"use block_rows > {halo_before} (e.g. {2 * (halo_before + 1)})")
    ewm = ewm_nodes[0] if ewm_nodes else None
    if ewm is not None:
        inp = next(i for i in next(j for j in jobs
                                  if j["out"] == ewm)["inputs"])
        src = next((j for j in jobs if j["out"] == inp), None)
        if src is None or src["op"] != "series":
            raise _fail(
                f"ewm node {ewm!r} reads {inp!r}, which is not a source "
                "column: the state carry needs the input's validity before "
                "the block, which only a resident source has",
                "apply ewm directly to an ingested column")
    return {
        "version": BLOCK_VERSION,
        "nrows": nrows,
        "block_rows": block_rows,
        "blocks": (nrows + block_rows - 1) // block_rows if nrows else 0,
        "halo_before": int(halo_before),
        "halo_after": int(halo_after),
        "ewm_node": ewm,
        "ewm_input": (None if ewm is None
                      else next(j for j in jobs
                                if j["out"] == ewm)["inputs"][0]),
        "reduce_nodes": [j["out"] for j in reduce_nodes],
        "kinds": dict(kinds),
        "req_before": dict(req_before),
        "req_after": dict(req_after),
    }


# -- slicing -----------------------------------------------------------------

def _slice_jobs(jobs, lo, hi, n, prefix=None, ewm_input=None, ewm_value=None):
    """Jobs with every source column sliced to [lo, hi) plus a prefix.

    ``prefix`` is the number of synthetic rows prepended to EVERY source
    column (row space must stay aligned). The EWM input's prefix is one
    observation carrying ``ewm_value`` followed by invalid rows; every other
    column's prefix rows are invalid with a zero value.
    """
    m = 0 if prefix is None else int(prefix)
    out = []
    for j in jobs:
        if j["op"] != "series":
            out.append(j)
            continue
        params = dict(j["params"])
        vals = params.get("values")
        if not isinstance(vals, np.ndarray) or vals.ndim != 1 or len(vals) != n:
            raise _fail(
                f"source column {j['out']!r} carries values the block "
                "slicer cannot slice (only a 1-D numpy array of the chain's "
                "length is sliced)",
                "wrap the column in a 1-D numpy array before blocking")
        part = np.ascontiguousarray(vals[lo:hi])
        if m:
            head = np.zeros(m, dtype=vals.dtype)
            if j["out"] == ewm_input and ewm_value is not None:
                head[0] = vals.dtype.type(ewm_value)
            part = np.concatenate([head, part])
        params["values"] = part
        valid = params.get("validity")
        if m:
            # The prefix rows are synthetic history, not data: every column is
            # invalid there, except the single EWM state row. A column that had
            # no validity sidecar gets one, so a prefix row can never count as
            # an observation (a reduce or a window would otherwise see it).
            tail = (np.ones(hi - lo, dtype=bool) if valid is None
                    else np.ascontiguousarray(valid[lo:hi]).astype(bool,
                                                               copy=False))
            head = np.zeros(m, dtype=bool)
            if j["out"] == ewm_input and ewm_value is not None:
                head[0] = True
            params["validity"] = np.concatenate([head, tail])
        elif valid is not None:
            params["validity"] = np.asarray(valid)[lo:hi]
        out.append({**j, "params": params})
    return out


# -- execution ---------------------------------------------------------------

def _spec(cache):
    """Normalize a cache spec (None/dict) for the per-block planner."""
    if not cache:
        return None
    return {
        "dir": cache.get("dir"),
        "policy": cache.get("policy", "auto"),
        "verify": cache.get("verify", "manifest"),
        "max_bytes": cache.get("max_bytes"),
        "read": bool(cache.get("read", True)),
        "write": bool(cache.get("write", True)),
        "min_rows": int(cache.get("min_rows", _planner.MIN_ROWS)),
        "min_bytes": int(cache.get("min_bytes", _planner.MIN_BYTES)),
    }


def execute(jobs, nrows, block_rows, roots, dtypes, targets=(),
            cache=None, on_block=None):
    """Execute jobs[] block by block.

    Returns ``(results, report)`` where ``results`` maps every root to
    ``(values, validity)`` -- or is None when ``on_block`` consumes the
    blocks (streaming). ``on_block(index, buffers)`` receives the trimmed
    block buffers; the caller must not keep them beyond the call unless it
    copies.
    """
    info = block_plan(jobs, nrows, block_rows)
    n = info["nrows"]
    B = info["block_rows"]
    hb = info["halo_before"]
    ha = info["halo_after"]
    spec = _spec(cache)
    roots = [str(r) for r in roots]
    targets = [str(t) for t in targets]
    ewm = info["ewm_node"]
    ewm_in = info["ewm_input"]
    ewm_src = None
    ewm_vals = None
    ewm_valid = None
    if ewm is not None:
        ewm_src = next(j for j in jobs if j["out"] == ewm_in)
        ewm_valid = (ewm_src.get("params") or {}).get("validity")
        if ewm_valid is not None:
            ewm_valid = np.ascontiguousarray(np.asarray(ewm_valid, dtype=bool))
        ewm_vals = np.asarray((ewm_src.get("params") or {}).get("values"))

    def missing(i):
        """A row the ewm kernel treats as missing: invalid, or a NaN value."""
        if ewm_valid is not None and not bool(ewm_valid[i]):
            return True
        try:
            return bool(np.isnan(ewm_vals[i]))
        except (TypeError, ValueError):
            return False

    #: Indices of the ewm source's observations. The trailing missing run
    #: before a block start is then one binary search instead of a rescan per
    #: block: a long gap spanning many blocks would otherwise be walked once
    #: per block (O(gap * blocks)). The mask is built once, in O(n).
    ewm_obs = None
    if ewm is not None:
        if ewm_vals.dtype.kind == "f":
            _miss = np.isnan(ewm_vals)
        elif ewm_vals.dtype.kind in "iub":
            _miss = np.zeros(n, dtype=bool)
        else:
            _miss = np.fromiter((missing(i) for i in range(n)), dtype=bool,
                                count=n)
        if ewm_valid is not None:
            _miss = _miss | ~ewm_valid
        ewm_obs = np.flatnonzero(~_miss)
    reduce_state = {}
    cache_reports = []
    accum = {r: [] for r in roots}
    report = {
        "version": BLOCK_VERSION,
        "block_rows": B,
        "blocks": 0,
        "rows": n,
        "halo_before": hb,
        "halo_after": ha,
        "ewm_state_carry": ewm is not None,
        "cache": spec is not None,
        "hits": 0, "misses": 0, "written": 0, "bytes_read": 0,
        "bytes_written": 0, "jobs_before": len(jobs), "jobs_executed": 0,
        "per_block": [],
        "elapsed_ms": {"total": 0.0, "execute": 0.0, "cache": 0.0},
    }
    t_all = time.perf_counter()
    exec_roots = list(dict.fromkeys([*roots, *info["reduce_nodes"]]))
    prev = {"lo": 0, "bufs": None}
    for index, start in enumerate(range(0, n, B)):
        end = min(n, start + B)
        lo = max(0, start - hb)
        hi = min(n, end + ha)
        prefix = 0
        ewm_value = None
        if ewm is not None and start > 0:
            # State at lo-1 comes from the previous block's own output.
            if lo - 1 < prev["lo"]:
                raise _fail(
                    f"state row {lo - 1} lies before the previous block "
                    f"({prev['lo']})", "increase block_rows")
            prev_vals, prev_valid = prev["bufs"][ewm]
            pos = lo - 1 - prev["lo"]
            if prev_valid is not None and not bool(prev_valid[pos]):
                ewm_value = None
            else:
                ewm_value = np.asarray(prev_vals).reshape(-1)[pos]
            if ewm_value is not None:
                # Trailing missing observations ending at lo-1: the kernel
                # reaches the same weight state from [one observation] + k
                # missing rows as from the real history.
                pos = int(np.searchsorted(ewm_obs, lo - 1, side="right"))
                k = (lo - 1 - int(ewm_obs[pos - 1])) if pos else lo
                prefix = 1 + k
                # The prefix row lives in the SOURCE column's dtype. EWM's
                # state is float64; carrying it into a narrower source would
                # round it silently, so only an exactly representable value
                # is accepted.
                typed = ewm_vals.dtype.type(ewm_value)
                if float(typed) != float(ewm_value):
                    raise _fail(
                        f"ewm state {ewm_value!r} is not representable in the "
                        f"source dtype {ewm_vals.dtype}",
                        "cast the ewm source column to float64 first")
        sliced = _slice_jobs(jobs, lo, hi, n, prefix=prefix,
                             ewm_input=ewm_in, ewm_value=ewm_value)
        trim = prefix + (start - lo)
        rows = end - start
        t_exec0 = time.perf_counter()
        if spec is not None:
            res = _planner.plan(
                sliced, roots=exec_roots, targets=targets, dtypes=dtypes,
                nrows=hi - lo + prefix, cache_dir=spec["dir"],
                policy=spec["policy"],
                verify_data=spec["verify"] == "payload",
                max_bytes=spec["max_bytes"], read=spec["read"],
                write=spec["write"], min_rows=spec["min_rows"],
                min_bytes=spec["min_bytes"])
            inj_at = {inj["index"]: inj for inj in res["injections"]}
            keep_set = set(res["keep"])
            kept = []
            for i, job in enumerate(sliced):
                inj = inj_at.get(i)
                if inj is not None:
                    kept.append(_a("ir_series")(inj["out"], inj["values"],
                                                inj["dtype"],
                                                inj["validity"]))
                elif i in keep_set:
                    kept.append(job)
            bufs = _execute(kept) if kept else {}
            for inj in res["injections"]:
                bufs[inj["out"]] = inj["values"]
                if inj["validity"] is not None:
                    bufs[inj["out"] + "#validity"] = inj["validity"]
            commit = _planner.commit(
                res, bufs, cache_dir=spec["dir"],
                max_bytes=(spec["max_bytes"] if end == n else None))
            rep = _planner.report(res, commit)
            cache_reports.append(rep)
            report["hits"] += rep["counts"]["hits"]
            report["misses"] += rep["counts"]["misses"]
            report["written"] += len(commit["written"])
            report["bytes_read"] += rep["bytes_read"]
            report["bytes_written"] += rep["bytes_written"]
            block_hits = rep["counts"]["hits"]
        else:
            bufs = _execute(sliced)
            block_hits = 0
        report["elapsed_ms"]["execute"] += round(
            (time.perf_counter() - t_exec0) * 1000.0, 3)
        report["jobs_executed"] += len(sliced)
        report["blocks"] += 1
        # Trim to the block and hand over. A reduce root is a scalar, not a
        # per-row column: it has nothing to trim.
        reduce_set = set(info["reduce_nodes"])
        block = {}
        for r in roots:
            if r in reduce_set:
                block[r] = (np.asarray(bufs[r]).reshape(-1), None)
                continue
            vals = np.asarray(bufs[r])[trim:trim + rows]
            valid = bufs.get(r + "#validity")
            valid = None if valid is None else np.asarray(valid)[trim:trim + rows]
            block[r] = (np.ascontiguousarray(vals),
                        None if valid is None else np.ascontiguousarray(valid))
        for j in info["reduce_nodes"]:
            vals = np.asarray(bufs[j]).reshape(-1)
            vv = bufs.get(j + "#validity")
            vv = None if vv is None else np.asarray(vv).reshape(-1)
            if vv is not None and vv.size and not bool(vv[0]):
                raise _fail(f"reduce {j!r} is NULL in this block",
                            "drop NULL rows before a blocked reduce")
            reduce_state.setdefault(j, []).append(
                None if vals.size == 0 else vals[0].item())
        prev = {"lo": start, "bufs": None}
        if ewm is not None:
            ev = np.asarray(bufs[ewm])[trim:trim + rows]
            evv = bufs.get(ewm + "#validity")
            evv = (None if evv is None
                   else np.asarray(evv)[trim:trim + rows])
            prev["bufs"] = {ewm: (ev, evv)}
        report["per_block"].append({"index": index, "rows": rows,
                                    "source_rows": hi - lo,
                                    "prefix_rows": prefix,
                                    "cache_hits": block_hits})
        if on_block is not None:
            on_block(index, block)
        else:
            for r in roots:
                accum[r].append(block[r])
    results = None
    # Which roots descend from a source that carries a validity sidecar: those
    # roots must keep an all-True mask (the full run would have one), the
    # others must drop it (the full run has none -- the mask here exists only
    # because the state prefix is invalid by construction).
    valid_sources = _valid_source_ancestry(jobs, roots)
    if on_block is None:
        results = {}
        for r in roots:
            parts = accum[r]
            vals = np.concatenate([p[0] for p in parts]) if parts else None
            if any(p[1] is not None for p in parts):
                valids = [p[1] if p[1] is not None
                          else np.ones(len(p[0]), dtype=bool) for p in parts]
                valid = np.concatenate(valids) if parts else None
                if (valid is not None and not valid_sources.get(r)
                        and bool(valid.all())):
                    valid = None
            else:
                valid = None
            results[r] = (vals, valid)
    # Merged reduce outputs are scalars in the buffer dict the chain reads.
    if reduce_state:
        merged = {}
        for j, parts in reduce_state.items():
            job = next(x for x in jobs if x["out"] == j)
            op = (job.get("params") or {}).get("op")
            merged[j] = _merge_reduce(op, parts)
        report["reduce_merged"] = {k: _jsonable(v) for k, v in merged.items()}
        if results is not None:
            for j, v in merged.items():
                results[j] = (np.asarray([v]), None)
    if cache_reports:
        report["cache_report"] = _aggregate_cache(cache_reports, spec,
                                                  report["blocks"])
    report["elapsed_ms"]["total"] = round(
        (time.perf_counter() - t_all) * 1000.0, 3)
    return results, report


def _is_nan(v):
    return isinstance(v, float) and math.isnan(v)


def _merge_reduce(op, parts):
    """One merged reduce value from block partials, exactly like the full run.

    A NaN partial is a block with no valid observation (the kernel's all-NA
    answer for sum/min/max), so it is SKIPPED: the reduce contract is
    skipna=True, and letting a NaN poison the merge would disagree with the
    whole-array result. An all-missing column still merges to NaN.

    min/max also apply the IEEE zero rule (min prefers -0.0, max +0.0), which
    is what the kernel's minNum/maxNum answers; a plain Python min/max returns
    whichever zero came first.

    Integer sum/count partials add exactly. A non-NaN float partial under sum
    is a float lane, which ``block_plan`` refuses statically; raising here is
    the runtime backstop that keeps a wrong last bit impossible.
    """
    vals = [p for p in parts if p is not None]
    if op in ("sum", "count"):
        if op == "sum" and any(isinstance(v, float) and not _is_nan(v)
                              for v in vals):
            raise _fail("reduce(sum) merged a float partial",
                        "cast the column to int64 before the reduce")
        xs = [v for v in vals if not _is_nan(v)]
        return sum(xs) if xs else float("nan")
    xs = [v for v in vals if not _is_nan(v)]
    if not xs:
        return float("nan")
    m = min(xs) if op == "min" else max(xs)
    if isinstance(m, float) and m == 0.0:
        want = -0.0 if op == "min" else 0.0
        sign = math.copysign(1.0, want)
        if any(isinstance(v, float) and v == 0.0
               and math.copysign(1.0, v) == sign for v in xs):
            m = want
    return m


def _aggregate_cache(reps, spec, blocks):
    """One stage-level cache report over every block's planner report.

    The block executor plans each block separately, so a stage appears once
    per block. This groups by (out, key): a stage whose identity changed
    (an invalidation) is a SECOND row, not a merged count, and each row keeps
    its states with counts, its reasons and its read/write bytes.
    """
    counts = {}
    elapsed = {}
    injections = {}
    by = {}
    order = []
    for rep in reps:
        for name, val in rep["counts"].items():
            counts[name] = counts.get(name, 0) + int(val)
        for name, val in (rep.get("elapsed_ms") or {}).items():
            elapsed[name] = round(elapsed.get(name, 0.0) + float(val), 3)
        for st in rep["stages"]:
            ident = (st["out"], st.get("key_full") or st["key"] or "")
            row = by.get(ident)
            if row is None:
                row = by[ident] = {
                    "out": st["out"], "op": st["op"], "key": st["key"],
                    "dtype": st["dtype"], "explicit": bool(st["explicit"]),
                    "candidate": bool(st["candidate"]),
                    "states": {}, "reasons": [], "rows": st["rows"],
                    "bytes_read": 0, "bytes_written": 0,
                }
                order.append(ident)
            row["states"][st["state"]] = row["states"].get(st["state"], 0) + 1
            reason = st["reason"]
            if reason and reason not in row["reasons"]:
                row["reasons"].append(reason)
            row["bytes_read"] += int(st["bytes_read"])
            row["bytes_written"] += int(st["bytes_written"])
        for inj in rep["injections"]:
            injections[(inj["out"], int(inj["index"]))] = inj["dtype"]
    stages = []
    for ident in order:
        row = by[ident]
        row["hits"] = int(row["states"].get("hit", 0))
        row["misses"] = (sum(v for s, v in row["states"].items()
                             if s not in ("hit", "hit-manifest"))
                         if row["candidate"] else 0)
        row["states"] = dict(sorted(row["states"].items()))
        stages.append(row)
    return {
        "version": reps[0]["version"],
        "mode": "blocked",
        "blocks": int(blocks),
        "policy": spec["policy"],
        "cache_dir": reps[0].get("cache_dir"),
        "read": bool(spec["read"]),
        "write": bool(spec["write"]),
        "counts": counts,
        "stages": stages,
        "keep_jobs": sum(int(r.get("keep_jobs") or 0) for r in reps),
        "injections": [{"out": o, "index": i, "dtype": d}
                       for (o, i), d in sorted(injections.items())],
        "bytes_read": sum(int(r["bytes_read"]) for r in reps),
        "bytes_written": sum(int(r["bytes_written"]) for r in reps),
        "elapsed_ms": elapsed,
    }


def _jsonable(v):
    try:
        return v.item()
    except AttributeError:
        return v


def _valid_source_ancestry(jobs, roots):
    """{root: True iff some source leaf in its ancestry is nullable}."""
    by_out = {j["out"]: j for j in jobs}
    memo = {}

    def walk(name):
        if name in memo:
            return memo[name]
        j = by_out.get(name)
        if j is None:
            out = False
        elif j["op"] == "series":
            out = (j.get("params") or {}).get("validity") is not None
        else:
            out = any(walk(i) for i in j["inputs"])
        memo[name] = out
        return out

    return {r: walk(r) for r in roots}


def version_info():
    return {"block_version": BLOCK_VERSION,
            "aligned_ops": sorted(ALIGNED),
            "window_ops": sorted(WINDOW),
            "positional_ops": sorted(POSITIONAL),
            "ewm_ops": sorted(EWM),
            "mergeable_reduce": list(MERGEABLE_REDUCE_OPS),
            "mergeable_reduce_lanes": {
                "count": "any lane (exact integer)",
                "sum": "provably integer lane only (a float sum is refused: "
                       "block partials re-associate)",
                "min/max": "any lane (NaN partials skipped, IEEE zero rule)"},
            "ewm_state": "exact prefix carry for adjust=False; adjust=True "
                         "refused",
            "halo": "propagated backwards over the DAG (fixed point)"}
