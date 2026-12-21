# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""Rendering of an adaptive plan: every option, its cost, why it lost.

Nothing is hidden: a stage shows all the options the planner considered
(recompute, reuse, materialize), the predicted cost of each, the break-even
horizon, the expected repeat count and its evidence, cache status, estimated
RAM and disk, the chosen option, the rejection reason of the others, the
confidence and -- after execution -- the actual cost. An estimate that does
not exist is printed as ``unknown``; it is never filled with a made-up
number and never omitted from the list.
"""

from __future__ import annotations


def _ms(v):
    return "unknown" if v is None else f"{float(v):.1f} ms"


def _mb(b):
    if b is None:
        return "unknown"
    return f"{float(b) / 1e6:.1f} MB"


def _opts(stage):
    rows = []
    for o in (stage.get("local") or {}).get("options") or []:
        rows.append(f"{o['option']} {_ms(o.get('ms'))}")
    return " | ".join(rows) if rows else "no options"


def stage_lines(stage):
    c = stage.get("costs") or {}
    be = stage.get("break_even") or {}
    out = [
        f"  - {stage.get('out')} [{stage.get('op')}] "
        f"{(int(stage.get('rows') or 0)):,} rows, "
        f"{_mb(stage.get('bytes'))}, "
        f"cache={stage.get('state')}"
        + (f", shared x{stage['shared_uses']}"
           if int(stage.get("shared_uses") or 0) > 1 else "")
        + (f", over {stage['repeats']} run(s)"
           if stage.get("repeats") not in (None, 1) else ""),
        f"      options: {_opts(stage)}",
        f"      RAM {_mb(stage.get('ram_bytes'))} (one live buffer), "
        f"disk {_mb(stage.get('disk_bytes'))} (entry payload)",
    ]
    if be.get("known"):
        out.append(f"      break-even: {be['break_even_runs']} runs "
                   f"(1 run {_ms(be['baseline'].get('1'))} vs cached "
                   f"{_ms(be['cached'].get('1'))}; 10 runs "
                   f"{_ms(be['baseline'].get('10'))} vs "
                   f"{_ms(be['cached'].get('10'))})")
    else:
        out.append(f"      break-even: unknown ({be.get('reason')})")
    ev = stage.get("evidence") or {}
    for what in ("op_ms", "read_ms", "write_ms"):
        e = ev.get(what) or {}
        if e:
            bits = [f"source={e.get('source') or 'unknown'}",
                    f"confidence={e.get('confidence') or 'unknown'}"]
            if e.get("reason"):
                bits.append(f"reason={e['reason']}")
            if e.get("calibration"):
                bits.append(f"calibration={e['calibration']}")
            out.append(f"      {what}: {_ms((c or {}).get(what))} "
                       f"({', '.join(bits)})")
    rej = stage.get("why_rejected") or {}
    if rej:
        out.append("      rejected: " + "; ".join(
            f"{k}: {v}" for k, v in sorted(rej.items())))
    out.append(f"      chosen: {stage.get('chosen')} "
               f"(confidence {stage.get('confidence')})")
    return out


def render(ledger):
    """Human-readable ledger (`Chain.adaptive_explain()`)."""
    if not ledger:
        return "adaptive plan: nothing planned"
    p = ledger.get("profile") or {}
    lines = [
        f"adaptive plan: profile {p.get('model_version') or 'none'}"
        + (f" ({p.get('entries')} estimates)" if p.get("known") else
           " (no cost profile: nothing is optimised)")
        + (f", STALE: {'; '.join(ledger.get('stale_reasons') or [])}"
           if ledger.get("stale") else ""),
        f"  horizon: {ledger.get('horizon')} run(s) -- evidence "
        f"{(ledger.get('forecast') or {}).get('evidence')}",
    ]
    pl = ledger.get("pipeline") or {}
    lines.append(
        f"  pipeline: chosen {_ms(pl.get('chosen_ms'))} vs "
        f"recompute-all {_ms(pl.get('baseline_ms'))} "
        f"(gain {_ms(pl.get('gain_ms'))}) over {pl.get('repeats')} run(s)"
        + (f"; first run {_ms(pl.get('first_run_ms'))}, later "
           f"{_ms(pl.get('later_run_ms'))}"
           if pl.get("first_run_ms") is not None else ""))
    if pl.get("calibration"):
        lines.append(f"    pipeline calibration applied: {pl['calibration']}")
    for alt in pl.get("alternatives") or []:
        lines.append(f"    {alt['name']}: {_ms(alt.get('ms'))}"
                     + ("" if alt.get("known")
                        else f" (unknown; partial {_ms(alt.get('partial_ms'))})"))
    for step in pl.get("steps") or []:
        lines.append(f"    write step: {step.get('write')} "
                     f"delta {_ms(step.get('delta_ms'))} "
                     f"-> {_ms(step.get('total_ms'))}")
    for dropped in pl.get("dropped_hits") or []:
        lines.append(f"    dropped hit: {dropped.get('hit')} "
                     f"({dropped.get('why')}, {_ms(dropped.get('delta_ms'))})")
    ch = ledger.get("chunking") or {}
    lines.append(f"  chunking: {ch.get('mode')} "
                 + (f"block_rows={ch['block_rows']} " if ch.get("block_rows")
                    else "")
                 + f"-- {ch.get('reason')}")
    for o in ch.get("options") or []:
        lines.append(f"    {o.get('option')} block_rows={o.get('block_rows')}"
                     f" {_ms(o.get('ms'))} peak {_mb(o.get('peak_bytes'))}"
                     + ("" if o.get("admissible", True) else " (over budget)"))
    if ch.get("refusals"):
        for k, v in sorted(ch["refusals"].items()):
            lines.append(f"    refused block_rows={k}: {v}")
    src = ledger.get("source")
    if src:
        lines.append(f"  source: {src.get('chosen')} -- {src.get('reason')}")
        for o in src.get("options") or []:
            lines.append(f"    {o['kind']}: {_ms(o.get('ms'))}"
                         + ("" if o.get("available", True)
                            else " (unavailable)"))
    b = ledger.get("budget") or {}
    lines.append(f"  budget: RAM estimate {_mb(b.get('ram_estimate_bytes'))}"
                 f" / {_mb(b.get('ram_bytes')) if b.get('ram_bytes') else '-'}"
                 f" fits={b.get('ram_fits')}; cache bound "
                 f"{_mb(b.get('disk_max_bytes')) if b.get('disk_max_bytes') else '-'}"
                 f"; admissible={b.get('admissible')}")
    inc = ledger.get("incremental") or None
    if inc:
        lines.append(f"  incremental: chosen {inc.get('chosen')} "
                     f"(incremental {_ms(inc.get('incremental_ms'))} vs "
                     f"rebuild {_ms(inc.get('full_ms'))}) -- {inc.get('reason')}")
    applied = ledger.get("applied") or {}
    if applied:
        cs = applied.get("cache") or {}
        cache_txt = ("disabled" if cs.get("enabled") is False else
                     f"policy={cs.get('policy')} targets={cs.get('targets')} "
                     f"read={cs.get('read')} write={cs.get('write')}")
        lines.append(f"  applied: cache {cache_txt}; "
                     f"block_rows={applied.get('block_rows')}; "
                     f"source={applied.get('source')}")
    actual = ledger.get("actual") or {}
    if actual:
        def _n(v):
            return "n/a" if v is None else v
        lines.append(
            f"  actual: wall {_ms(actual.get('wall_ms'))} vs predicted "
            f"{_ms(actual.get('predicted_ms'))} "
            f"(error {'unknown' if actual.get('error_pct') is None else str(actual.get('error_pct')) + '%'}; "
            f"horizon prediction {_ms(actual.get('predicted_horizon_ms'))})")
        lines.append(
            f"    phases: " + (", ".join(
                f"{k} {_ms(v)}" for k, v in (actual.get("phases_ms") or {}).items())
                or "none")
            + f"; hits {_n(actual.get('cache_hits'))}, misses "
              f"{_n(actual.get('cache_misses'))}, bytes read "
              f"{_n(actual.get('bytes_read'))}, written "
              f"{_n(actual.get('bytes_written'))}")
        if actual.get("blocks") is not None:
            lines.append(f"    blocks {actual.get('blocks')}: hits "
                         f"{actual.get('block_hits')}, misses "
                         f"{actual.get('block_misses')}")
    lines.append("  stages:")
    for st in ledger.get("stages") or []:
        lines.extend(stage_lines(st))
    if ledger.get("unknown"):
        lines.append("  unknown estimates (no optimisation is enabled on "
                     "these):")
        for u in ledger["unknown"]:
            lines.append(f"    - {u.get('out')} {u.get('what')}: "
                         f"{u.get('reason')}")
    lines.append(f"  decision time: {ledger.get('elapsed_ms')} ms")
    return "\n".join(lines)
