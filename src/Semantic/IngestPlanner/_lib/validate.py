# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""Validate an Ingest Plan before anything is written.

A plan is executed only after every field passed these checks. Each check
returns {check, ok, why}; errors block execution, warnings are recorded and
carried into the plan's validation record. The writer stays the final
authority on format limits -- validation catches what can be decided from the
plan and the profile, never pretends to replace the writer's own refusals.
"""

from . import context
from .plan import LOGICAL_PHYSICAL, ENCODINGS, PLAN_VERSION, digest

MAX_PAGE_BYTES = 2 ** 31 - 1
MAX_OFFSET32 = 2 ** 31 - 1


def _check(name, ok, why, *, warning=False):
    return {"check": name, "ok": bool(ok), "why": why,
            "level": "warning" if warning else ("info" if ok else "error")}


def validate_ingest_plan(plan, *, profile=None, available_codecs=None):
    """-> {"valid", "errors", "warnings", "checks"} for one plan."""
    checks = []

    def add(name, ok, why, warning=False):
        checks.append(_check(name, ok, why, warning=warning))

    add("plan-version", plan.get("plan_version") == PLAN_VERSION,
        f"plan_version is {plan.get('plan_version')!r}, expected "
        f"{PLAN_VERSION!r}")
    fields = plan.get("fields") or []
    add("fields-present", bool(fields), f"{len(fields)} field(s)")
    prof_cols = {}
    if profile is not None:
        prof_cols = {c.get("name"): c for c in profile.get("columns") or []}
    names = []
    for f in fields:
        nm = f.get("source_column")
        names.append(nm)
        if prof_cols:
            add(f"column-exists:{nm}", nm in prof_cols,
                "source column is in the profile" if nm in prof_cols else
                f"{nm!r} is not a profiled column")
        lg = f.get("logical_type")
        ph = f.get("physical_type")
        allowed = LOGICAL_PHYSICAL.get(lg)
        add(f"logical-type:{nm}", allowed is not None,
            f"logical {lg!r} is in the NFS v1 registry" if allowed else
            f"logical {lg!r} is not a NFS v1 type")
        add(f"physical-for-logical:{nm}",
            allowed is not None and ph in allowed,
            f"physical {ph!r} allowed for {lg!r}: "
            f"{allowed}" if allowed else "no logical type")
        add(f"encoding:{nm}", f.get("encoding") in ENCODINGS,
            f"encoding {f.get('encoding')!r} is a NFS v1 page encoding")
        nulls = int(f.get("null_count") or 0)
        want = "validity-bitmap" if nulls else "none"
        add(f"null-strategy:{nm}", f.get("null_strategy") == want,
            f"{nulls} null(s): strategy {f.get('null_strategy')!r}, "
            f"expected {want!r}")
        if f.get("encoding") == "dictionary":
            d = f.get("dictionary") or {}
            add(f"dictionary-code-type:{nm}",
                d.get("code_type") in ("int32", "int64"),
                f"code_type {d.get('code_type')!r}: NFS v1 text codes are "
                "int32/int64 (a narrower code is a wire change)")
            ow = d.get("offset_width")
            add(f"dictionary-offset-width:{nm}",
                ow == (4 if int(d.get("dictionary_bytes") or 0)
                       <= MAX_OFFSET32 else 8),
                f"offset_width {ow!r} for {d.get('dictionary_bytes')} "
                "dictionary bytes")
        f_ow = f.get("offsets_width")
        add(f"offsets-width:{nm}", f_ow in (4, 8),
            f"offsets_width {f_ow!r} is 4 or 8")
        chunk = f.get("chunk") or {}
        for k in ("block_rows", "page_rows"):
            v = chunk.get(k)
            add(f"chunk-{k}:{nm}", v is None or int(v) >= 1,
                f"{k}={v!r} (None means the writer default)")
        pb = chunk.get("page_bytes")
        add(f"chunk-page-bytes:{nm}", pb is None or 1 <= int(pb)
            <= MAX_PAGE_BYTES, f"page_bytes={pb!r}")
        for t in f.get("transforms") or []:
            add(f"transform-not-applied:{nm}:{t.get('transform')}",
                not t.get("applied"),
                "transforms are advisory: the restore path does not invert "
                "them" if not t.get("applied") else
                "an applied transform would change the value nf.open returns")
            if t.get("requires_tolerance") and plan.get("tolerance") is None:
                add(f"transform-tolerance:{nm}:{t.get('transform')}", False,
                    "lossy transform without a user tolerance")
        add(f"expected-bytes:{nm}",
            int(f.get("expected_disk_bytes") or 0) >= 0
            and int(f.get("expected_memory_bytes") or 0) >= 0,
            "expected disk/memory are non-negative")
    add("unique-column-names", len(set(names)) == len(names),
        "no source column appears twice")
    chunks = [f.get("chunk") for f in fields]
    add("chunk-consistent", all(c == chunks[0] for c in chunks) if chunks
        else True,
        "every field records the same chunk parameters execution will use")
    tot = plan.get("totals") or {}
    add("totals-non-negative",
        int(tot.get("expected_disk_bytes") or 0) >= 0
        and int(tot.get("expected_memory_bytes") or 0) >= 0,
        "plan totals are non-negative")
    add("totals-sum",
        int(tot.get("expected_disk_bytes") or 0) == sum(
            int(f.get("expected_disk_bytes") or 0) for f in fields),
        "the plan total equals the field sum")
    cps = available_codecs
    if cps is None and context.has_kernel():
        try:
            info = context.kernel().alias["nfs_snapshot_codec_info"]()
            cps = sorted(k for k, v in (info.get("available") or {}).items()
                         if v)
        except Exception:  # noqa: BLE001
            cps = None
    for f in fields:
        codec = f.get("compression")
        if codec in (None, "none"):
            continue
        add(f"codec-available:{f['source_column']}",
            cps is None or codec in cps,
            f"codec {codec!r} is available in this process"
            if cps is not None else
            f"codec {codec!r} availability could not be checked here",
            warning=cps is None)
    add("digest-matches", plan.get("digest") == digest(plan),
        "the canonical plan digest recomputes to the recorded value")
    alts = plan.get("alternatives") or []
    add("alternatives-listed", len(alts) >= 2,
        f"{len(alts)} storage alternative(s) recorded", warning=True)
    errors = [c for c in checks if not c["ok"] and c["level"] == "error"]
    warnings = [c for c in checks if not c["ok"] and c["level"] == "warning"]
    out = {"valid": not errors, "errors": errors, "warnings": warnings,
           "checks": checks, "checked": len(checks)}
    plan["validation"] = out
    return out


__all__ = ["validate_ingest_plan", "MAX_PAGE_BYTES"]
