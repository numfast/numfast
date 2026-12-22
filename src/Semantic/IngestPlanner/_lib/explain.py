# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""Explain an Ingest Plan: every alternative, and why one was chosen.

Never omits a non-chosen option: the reader must be able to disagree with
the choice from the text alone.
"""


def _fmt_bytes(n):
    n = int(n or 0)
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.1f} {unit}" if unit != "B" else f"{n} B"
        n /= 1024.0
    return f"{n} B"


def render(plan, validation=None):
    """Plan -> a human-readable ledger (deterministic, no hidden option)."""
    lines = []
    pr = plan.get("profile_ref") or {}
    lines.append(f"IngestPlan {plan.get('plan_version')} digest "
                 f"{(plan.get('digest') or '')[:16]}")
    lines.append(f"source: {pr.get('source')}")
    lines.append(f"profile: mode={pr.get('mode')} exactness="
                 f"{pr.get('exactness')} rows={pr.get('row_count')} "
                 f"(profiled {pr.get('rows_profiled')})")
    mm = plan.get("memory_mode") or {}
    lines.append(f"memory mode: {mm.get('mode')} -- {mm.get('why')}")
    sp = plan.get("storage_profile") or {}
    lines.append(f"storage profile: {sp.get('name')} ({sp.get('decision')})"
                 f" -- {sp.get('why')}")
    sk = sp.get("sort_key") or []
    lines.append(f"sort key: {sk if sk else 'none (row order preserved)'}")
    lines.append("alternatives (all of them):")
    for alt in plan.get("alternatives") or []:
        meas = (f"{_fmt_bytes(alt['measured_bytes'])} measured"
                if alt.get("measured") else "unmeasured")
        mark = "*" if alt["profile"] == sp.get("name") else " "
        lines.append(f" {mark} {alt['profile']:<20} {meas:<20} "
                     f"{alt['why']}")
        for t in alt.get("tradeoffs") or []:
            lines.append(f"      - {t}")
    lines.append("fields:")
    for f in plan.get("fields") or []:
        codec = f.get("compression")
        tail = f"/{codec}" if codec not in (None, "none") else ""
        lines.append(
            f"  {f['source_column']}: {f['logical_type']} -> "
            f"{f['physical_type']} [{f['encoding']}{tail}]"
            f" nulls={f['null_count']} ({f['null_strategy']})")
        if f.get("dictionary"):
            d = f["dictionary"]
            lines.append(f"      dictionary D={d.get('d')} "
                         f"code_type={d.get('code_type')} "
                         f"offset_width={d.get('offset_width')} "
                         f"bytes={d.get('dictionary_bytes')}")
        ch = f.get("chunk") or {}
        lines.append(f"      chunk block_rows={ch.get('block_rows')} "
                     f"page_rows={ch.get('page_rows')} "
                     f"page_bytes={ch.get('page_bytes')} "
                     f"offsets_width={f.get('offsets_width')}")
        pv = f.get("provenance") or {}
        lines.append(f"      provenance {pv.get('accuracy')} "
                     f"confidence={pv.get('confidence')} "
                     f"basis={pv.get('encoding_basis')}")
        lines.append(
            f"      expected disk="
            f"{_fmt_bytes(f.get('expected_disk_bytes'))}"
            f" ({f.get('expected_disk_basis')})"
            f" memory={_fmt_bytes(f.get('expected_memory_bytes'))}")
        for t in f.get("transforms") or []:
            lines.append(f"      transform {t['transform']}: {t['status']}"
                         f" reversible={t['reversible']} applied="
                         f"{t['applied']} ({t['why']})")
    tot = plan.get("totals") or {}
    lines.append(f"totals: expected disk {_fmt_bytes(tot.get('expected_disk_bytes'))}"
                 f" of raw {_fmt_bytes(tot.get('raw_bytes_est'))}"
                 f" (ratio {tot.get('ratio')}), memory "
                 f"{_fmt_bytes(tot.get('expected_memory_bytes'))}")
    val = validation or plan.get("validation")
    if val:
        lines.append(f"validation: {val.get('checked')} checks, "
                     f"{len(val.get('errors') or [])} error(s), "
                     f"{len(val.get('warnings') or [])} warning(s) -> "
                     f"{'VALID' if val.get('valid') else 'INVALID'}")
        for e in val.get("errors") or []:
            lines.append(f"  ERROR {e['check']}: {e['why']}")
        for w in val.get("warnings") or []:
            lines.append(f"  WARN  {w['check']}: {w['why']}")
    return "\n".join(lines)


__all__ = ["render"]
