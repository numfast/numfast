# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""Pure decision rules: given measured costs, which execution option wins?

Every function here is deterministic, side-effect free and JSON-in /
JSON-out, so a rule can be unit-tested with exact numbers and fuzzed for the
property that matters most: a WRONG cost estimate may change the choice but
must never change the result semantics (the chosen plan still goes through
the same exact executor and the same content-addressed cache keys).

The rules encode one principle: an optimisation is chosen only when the
MEASURED full cost of the whole work is lower than the alternative, at the
expected horizon. A hit being faster than an operation is not enough; fewer
recomputed rows is not a speedup; a large array is not a reason to stream.
"""

from __future__ import annotations

#: A write/enable is only profitable when it wins by more than rounding.
EPS_MS = 1e-6

#: Options in tie-break order: the least stateful wins a tie (no write, no
#: extra disk, no block machinery).
TIE_ORDER = ("recompute", "reuse", "materialize", "incremental", "blocked")


def _num(v):
    return v if isinstance(v, (int, float)) and v == v else None


def materialization_break_even(recompute_ms, read_ms, write_ms):
    """Break-even horizon of materializing one stage.

    ``baseline(N) = N * recompute_ms``
    ``cached(N)   = recompute_ms + write_ms + (N - 1) * read_ms``

    Equal at ``N* = (recompute + write - read) / (recompute - read)``. With
    ``read >= recompute`` the cache never pays: a hit costs at least the
    recompute. Any unknown input makes the break-even unknown, and an
    unknown break-even never turns the optimisation on.
    """
    r, rd, w = _num(recompute_ms), _num(read_ms), _num(write_ms)
    out = {"known": False, "recompute_ms": r, "read_ms": rd,
           "write_ms": w, "break_even_runs": None, "reason": None,
           "baseline": {}, "cached": {}}
    if r is None or rd is None or w is None:
        out["reason"] = "cost unknown (recompute, cache read or write)"
        return out
    if r <= rd:
        out["reason"] = (f"a cache hit ({rd:.3f} ms) costs at least the "
                         f"recompute ({r:.3f} ms): never profitable")
        out["break_even_runs"] = None
        return out
    n_star = (r + w - rd) / (r - rd)
    out.update(known=True, break_even_runs=round(n_star, 3))
    for n in (1, 2, 5, 10, 20):
        out["baseline"][str(n)] = round(n * r, 3)
        out["cached"][str(n)] = round(r + w + (n - 1) * rd, 3)
    return out


def forecast_repeats(explicit=None, history=None, shared_uses=1,
                     min_observations=2):
    """Expected rerun count, with the evidence that produced it.

    Evidence order: an explicit instruction; real usage history (a stage key
    that really ran N times); shared upstream stages consumed by several
    roots in one run (in-process reuse, not a persistent rerun). Without
    evidence the answer is 1 -- never an invented frequency.
    """
    if explicit is not None:
        try:
            n = max(1, int(explicit))
        except (TypeError, ValueError):
            n = 1
        return {"repeats": n, "evidence": "explicit", "confidence": "high"}
    hist = history or {}
    obs = int(hist.get("observations") or 0)
    runs = int(hist.get("runs") or 0)
    if obs >= int(min_observations) and runs >= 1:
        return {"repeats": max(1, runs), "evidence": "usage-history",
                "confidence": "medium", "observations": obs}
    share = max(1, int(shared_uses or 1))
    if share > 1:
        return {"repeats": share, "evidence": "shared-upstream",
                "confidence": "low", "shared_uses": share,
                "note": "in-process reuse, not a persistent rerun"}
    return {"repeats": 1, "evidence": "none",
            "confidence": "low",
            "note": "no frequency evidence: the conservative horizon is 1"}


def decide_stage(options, repeats=1, policy="auto", min_gain=EPS_MS):
    """Choose one option for one stage over ``repeats`` runs.

    ``options`` maps an option name to a dict with ``ms`` (cost of the option
    over the horizon, or None when unknown), ``admissible`` (default True),
    and free-form ``why`` facts. Unknown cost is inadmissible for enabling an
    optimisation; the always-available fallback is recompute.
    """
    n = max(1, int(repeats))
    rows = []
    for name in TIE_ORDER:
        if name not in options:
            continue
        opt = options[name] or {}
        ms = _num(opt.get("ms"))
        adm = bool(opt.get("admissible", True))
        rows.append({"option": name, "ms": ms, "admissible": adm,
                     "known": ms is not None,
                     "why": opt.get("why")})
    if not rows:
        return {"chosen": None, "reason": "no options", "options": []}
    by_name = {r["option"]: r for r in rows}
    base = by_name.get("recompute")
    # An optimisation is only eligible with a known cost AND a known
    # baseline: "2 ms cheaper" against an unknown baseline is not a fact.
    eligible = [r for r in rows
                if r["admissible"] and r["known"]
                and (r["option"] == "recompute" or (base and base["known"]))]
    if not eligible:
        chosen = "recompute" if "recompute" in by_name else rows[0]["option"]
        reason = ("cost unknown: no optimisation is enabled without a "
                  "measurement")
        best_ms = None
    else:
        # min by cost, ties by TIE_ORDER (the list is already in that order)
        best = min(eligible, key=lambda r: (r["ms"], TIE_ORDER.index(r["option"])))
        chosen = best["option"]
        best_ms = best["ms"]
        reason = None
    rejected = {}
    for r in rows:
        if r["option"] == chosen:
            continue
        if not r["admissible"]:
            rejected[r["option"]] = r["why"] or "not admissible"
        elif not r["known"]:
            rejected[r["option"]] = "cost unknown"
        elif best_ms is not None:
            rejected[r["option"]] = (
                f"costs {r['ms']:.3f} ms vs {best_ms:.3f} ms "
                f"(+{r['ms'] - best_ms:.3f} ms over {n} runs)")
        else:
            rejected[r["option"]] = "no measured baseline"
    non_opt = {"recompute", "reuse"}
    if chosen not in non_opt and best_ms is not None and base is not None \
            and base.get("known"):
        gain = base["ms"] - best_ms
        if gain <= min_gain:
            chosen = "recompute"
            rejected["materialize"] = rejected.get(
                "materialize", f"gain {gain:.6f} ms is not above noise")
    chosen_row = by_name.get(chosen, {})
    return {"chosen": chosen, "chosen_ms": chosen_row.get("ms"),
            "repeats": n, "policy": policy, "reason": reason,
            "options": rows, "rejected": rejected,
            "confidence": _confidence(chosen_row, by_name)}


def _confidence(chosen, by_name):
    if not chosen or not chosen.get("known"):
        return "unknown"
    others = [r for r in by_name.values()
              if r["option"] != chosen["option"] and r["known"]]
    if not others:
        return "medium"
    margin = min(r["ms"] for r in others) - chosen["ms"]
    rel = margin / max(chosen["ms"], 1e-9)
    return "high" if rel >= 0.25 else ("medium" if rel >= 0.05 else "low")


def choose_chunked(full_ms, full_peak_bytes, row_bytes, ram_budget_bytes=None,
                   blocked_options=None):
    """Full vs blocked execution, under an optional RAM budget.

    ``blocked_options`` is a list of ``{"block_rows", "ms", "peak_bytes",
    "blocks", "halo_rows", "known"}``; the caller built it from the block plan
    and the cost profile. Chunking is never chosen just because the array is
    big: without a memory limit the full plan wins unless it does not fit.
    """
    full_peak = int(full_peak_bytes or 0)
    budget = None if ram_budget_bytes is None else int(ram_budget_bytes)
    fits = budget is None or full_peak <= budget
    opts = []
    for o in blocked_options or []:
        ms = _num(o.get("ms"))
        peak = int(o.get("peak_bytes") or 0)
        admissible = budget is None or peak <= budget
        opts.append({"option": "blocked", "block_rows": o.get("block_rows"),
                     "ms": ms, "known": ms is not None,
                     "peak_bytes": peak, "blocks": o.get("blocks"),
                     "admissible": admissible,
                     "why": (None if admissible
                             else f"peak {peak} B exceeds budget {budget} B")})
    base = {"option": "recompute", "ms": _num(full_ms),
            "known": _num(full_ms) is not None, "peak_bytes": full_peak,
            "admissible": fits,
            "why": (None if fits
                    else f"full peak {full_peak} B exceeds budget {budget} B")}
    if fits:
        # No memory pressure: streaming must beat the full path on MEASURED
        # time to be chosen, and a blocked+cached loss is never imposed.
        cands = [o for o in opts if o["known"] and o["admissible"]
                 and base["known"] and o["ms"] < base["ms"]]
        if cands:
            best = min(cands, key=lambda o: (o["ms"], o["block_rows"]))
            return {"mode": "blocked", "block_rows": best["block_rows"],
                    "reason": "measured faster than the full path",
                    "full_ms": full_ms, "blocked_ms": best["ms"],
                    "peak_bytes": best["peak_bytes"], "budget": budget,
                    "options": [base] + opts, "memory_forced": False,
                    "confidence": "medium"}
        return {"mode": "full", "block_rows": None,
                "reason": ("no measured time advantage for chunking; "
                           "memory fits" if budget is not None
                           else "no RAM limit and no measured advantage"),
                "full_ms": full_ms, "blocked_ms": None,
                "peak_bytes": full_peak, "budget": budget,
                "options": [base] + opts, "memory_forced": False,
                "confidence": ("medium" if base["known"] else "unknown")}
    fitting = [o for o in opts if o["admissible"] and o["peak_bytes"] > 0]
    if not fitting:
        return {"mode": "refuse", "block_rows": None,
                "reason": (f"no admissible plan: full peak {full_peak} B and "
                           f"every block option exceed the RAM budget "
                           f"{budget} B"),
                "full_ms": full_ms, "budget": budget,
                "options": [base] + opts, "memory_forced": True,
                "confidence": "low"}
    # Memory-forced: pick the largest block that fits (fewest blocks, least
    # overhead); report the time penalty instead of hiding it.
    best = max(fitting, key=lambda o: (o["block_rows"], -(o["ms"] or 0)))
    penalty = (None if best["ms"] is None or full_ms is None
               else round(best["ms"] - full_ms, 3))
    return {"mode": "blocked", "block_rows": best["block_rows"],
            "reason": (f"full path exceeds the RAM budget ({full_peak} > "
                       f"{budget} B); blocked is the cheapest admissible plan"),
            "full_ms": full_ms, "blocked_ms": best["ms"],
            "time_penalty_ms": penalty,
            "peak_bytes": best["peak_bytes"], "budget": budget,
            "options": [base] + opts, "memory_forced": True,
            "confidence": ("medium" if (best["known"] and base["known"])
                           else "low")}


def choose_incremental(full_ms, parts):
    """Incremental execution vs full rebuild, from MEASURED parts.

    ``parts``: ``{"changed_blocks", "unchanged_blocks", "block_compute_ms",
    "block_read_ms", "block_write_ms", "state_restore_ms", "republish_ms",
    "overlap_rows", "overlap_ms"`` -- any value may be None. Fewer recomputed
    rows is not a speedup: the full sum, including writes and republish, must
    be below the rebuild.
    """
    f = _num(full_ms)
    p = {k: _num(v) for k, v in (parts or {}).items()}
    need = ("changed_blocks", "unchanged_blocks", "block_compute_ms",
            "block_read_ms", "block_write_ms", "republish_ms")
    missing = [k for k in need if p.get(k) is None]
    out = {"known": False, "full_ms": f, "incremental_ms": None,
           "chosen": "recompute", "reason": None,
           "breakdown": dict(p)}
    if f is None or missing:
        out["reason"] = ("cost unknown: " + ", ".join(missing)
                         if missing else "full rebuild cost unknown")
        return out
    incr = (p["changed_blocks"] * p["block_compute_ms"]
            + p["unchanged_blocks"] * p["block_read_ms"]
            + p["changed_blocks"] * p["block_write_ms"]
            + (p.get("state_restore_ms") or 0.0)
            + (p.get("republish_ms") or 0.0)
            + (p.get("overlap_ms") or 0.0))
    out["incremental_ms"] = round(incr, 3)
    out["known"] = True
    if incr < f - EPS_MS:
        out["chosen"] = "incremental"
        out["reason"] = (f"incremental {incr:.3f} ms < rebuild {f:.3f} ms "
                         f"({p['changed_blocks']} changed of "
                         f"{p['changed_blocks'] + p['unchanged_blocks']} "
                         "blocks)")
    else:
        out["reason"] = (f"incremental {incr:.3f} ms >= rebuild {f:.3f} ms: "
                         "the unchanged-block reads and the republish do not "
                         "pay for themselves")
    return out


def choose_source(options):
    """Cheapest known way to get the source: csv / nfs / prepared / memory.

    ``options``: list of ``{"kind", "ms", "bytes", "known", "available",
    "why"}``. An unavailable or unknown option is never chosen; when nothing
    is measurable the caller's default is kept and that is reported.
    """
    rows = [{"kind": o.get("kind"), "ms": _num(o.get("ms")),
             "known": _num(o.get("ms")) is not None,
             "available": bool(o.get("available", True)),
             "bytes": o.get("bytes"), "why": o.get("why")}
            for o in options or []]
    usable = [r for r in rows if r["available"] and r["known"]]
    if not usable:
        return {"chosen": None, "reason": "no measured source option",
                "options": rows, "confidence": "unknown"}
    best = min(usable, key=lambda r: (r["ms"], r["kind"]))
    return {"chosen": best["kind"], "chosen_ms": best["ms"],
            "reason": "lowest measured source cost",
            "rejected": {r["kind"]: ("unavailable" if not r["available"]
                                     else "cost unknown" if not r["known"]
                                     else f"{r['ms']:.1f} ms")
                         for r in rows if r is not best},
            "options": rows, "confidence": "medium"}
