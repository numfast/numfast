# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""The S26 AI-to-execution integration: one deterministic workflow.

Every stage is a real call into an existing component, and each returns the
artifact the next stage consumes:

    discover -> profile (+mode decision) -> recommend (schema/encoding/
    numeric advice + interpretation + logical schema artifact) -> plan_ingest
    (validated Ingest Plan) -> prepare (NFS v1 + round-trip identity) ->
    [cache registration at the package boundary] -> build_plan (Task
    Specification + full-cost ledger) -> execute (contract-aware, on the
    existing Chain) -> validate (structural/contract/differential/property)
    -> report (Execution Evidence Report).

The AI only interprets the request and chooses among the variants this
module prices; the analysis, statistics, encoding selection and schema
validation are algorithmic and reproducible with no language model.
"""

from __future__ import annotations

import os
import time

from . import (backends, contracts, context, discovery, evidence, execute as
               execute_mod, identity, interpret, planner_bridge,
               schema_artifact, security, spec as spec_mod)

WORKFLOW_VERSION = "s26-workflow-v1"


def versions():
    return {
        "workflow": WORKFLOW_VERSION,
        "contracts": contracts.CONTRACT_VERSION,
        "task_spec": spec_mod.SPEC_VERSION,
        "evidence": evidence.EVIDENCE_VERSION,
        "schema_artifact": schema_artifact.ARTIFACT_VERSION,
        "interpretation": "data-interpretation-v1",
        "full_cost": "s26-full-cost-v1",
        "backend_matrix": "s26-backend-matrix-v1",
    }


# ------------------------------------------------------------------ stage 1
def discover(source, format=None, allowed_roots=None, sample_rows=4096,
             delimiter=","):
    """Detect the source, hash it and (CSV) propose an explicit schema."""
    if isinstance(source, (str, os.PathLike)) and not allowed_roots:
        security.refuse(
            "PATH_POLICY_MISSING",
            "discover: a file source needs an explicit allowed_roots policy; "
            "the path inside the request is not a boundary")
    src = discovery.detect(source, format=format,
                           allowed_roots=allowed_roots)
    sniff = None
    warnings = list(src.get("warnings") or [])
    if src.get("kind") == "file" and src.get("format") == "csv":
        sniff = discovery.sniff_csv(src["path"], sample_rows=sample_rows,
                                    delimiter=delimiter,
                                    allowed_roots=allowed_roots)
        if sniff["accuracy"] == "sampled":
            warnings.append(
                {"code": "SCHEMA_IS_A_SAMPLE",
                 "message": f"{sniff['sampled_rows']} rows sampled: the "
                            "proposed lanes are estimates until the Data "
                            "Profile runs"})
    return {
        "stage": "discover",
        "source": src,
        "proposed_schema": (sniff or {}).get("schema"),
        "sniff": sniff,
        "warnings": warnings,
        "next": ("profile" if src.get("format") != "csv" or sniff
                 else "profile with an explicit schema"),
        "note": "no storage decision is taken before the Data Profile",
    }


# ------------------------------------------------------------------ stage 2
def profile_decision(policy="auto", explicit=None, expected_gain_ms=None,
                     profiling_cost_ms=None, cached_full=False):
    """Fast vs full profiling, deterministic and with full's cost in view."""
    return interpret.choose_profile_mode(
        policy, explicit=explicit, expected_gain_ms=expected_gain_ms,
        profiling_cost_ms=profiling_cost_ms, cached_full=cached_full)


# ------------------------------------------------------------------ stage 3
def recommend(profile, related_profiles=None, workload=None, plan=None,
              tolerance=None, sample=None):
    """Schema + physical + numeric advice, interpretation and schema artifact."""
    a = context.kernel().alias
    related = related_profiles
    codecs = []
    try:
        info = a["nfs_snapshot_codec_info"]()
        codecs = sorted(k for k, v in (info.get("available") or {}).items() if v)
    except (KeyError, TypeError):
        codecs = []
    sa = a["advise_schema"](profile, related=related, workload=workload)
    ea = a["advise_encoding"](profile, available_codecs=codecs)
    na = a["advise_numeric_transform"](profile, sample=sample,
                                       tolerance=tolerance)
    art = None
    if plan is not None:
        art = schema_artifact.build(profile, sa, ea, na, plan=plan,
                                    related=related, workload=workload)
    interp = interpret.interpret(profile, sa, ea, na, workload=workload)
    return {
        "stage": "recommend",
        "schema_advice": sa,
        "encoding_advice": ea,
        "numeric_advice": na,
        "interpretation": interp,
        "schema_artifact": art,
        "available_codecs": codecs,
        "warnings": [{"code": "SAMPLE_BASED", "message":
                      "advice from a sampled profile is a hypothesis, not a "
                      "confirmed schema"}] if profile.get("exactness") != \
            "exact" else [],
    }


# ------------------------------------------------------------------ stage 4
def plan_ingest(profile, schema_advice=None, encoding_advice=None,
                numeric_advice=None, workload=None, storage_profile=None,
                trials=None, tolerance=None):
    """Assemble, validate and explain the Ingest Plan (no write)."""
    a = context.kernel().alias
    plan = a["build_ingest_plan"](
        profile, schema_advice=schema_advice,
        encoding_advice=encoding_advice, numeric_advice=numeric_advice,
        workload=workload, storage_profile=storage_profile, trials=trials,
        tolerance=tolerance)
    try:
        info = a["nfs_snapshot_codec_info"]()
        available = sorted(k for k, v in (info.get("available") or {}).items()
                           if v)
    except (KeyError, TypeError):
        available = None
    val = a["validate_ingest_plan"](plan, profile=profile,
                                    available_codecs=available)
    plan["validation"] = val
    expl = a["explain_ingest_plan"](plan, val)
    return {
        "stage": "plan_ingest",
        "plan": plan,
        "plan_id": "sha256:" + str(plan.get("digest")),
        "validation": val,
        "explain": expl,
        "admissible": bool(val.get("valid")),
        "refusals": val.get("errors") or [],
    }


# ------------------------------------------------------------------ stage 5
def prepare(records, plan, out_path, *, schema=None, sort=True, source=None,
            source_sha256=None, source_format=None, profile_id=None,
            profile=None, rows=None, allowed_roots=None, overwrite=False):
    """Write the NFS v1 file from the VALIDATED plan and prove the round trip.

    ``records`` are the source's column records -- read once by the caller.
    No profile, schema or encoding function runs here: the plan is the
    decision, and this stage only executes it.

    The identities that were really used (source bytes, profile, schema
    artifact, plan) are written into the file's own metadata so a later
    ``execute`` can bind its references to this dataset; the path is checked
    again immediately before the write.
    """
    a = context.kernel().alias
    untyped = [f.get("source_column") for f in plan.get("fields") or []
               if f.get("logical_type") == "null"]
    if untyped:
        security.refuse(
            "UNTYPED_NULL_COLUMN",
            "the Ingest Plan encodes an all-NULL column as an untyped null "
            "column; nf.open refuses such a column, so the written dataset "
            "would be unreadable through the public API",
            columns=untyped,
            fixes=["exclude the column before planning",
                   "or give it a typed all-null representation (a logical "
                   "type with a validity bitmap) -- a reader-side default is "
                   "deliberately not guessed"])
    pairing = None
    if source is not None:
        if allowed_roots:
            source = security.check_path(source, allowed_roots=allowed_roots,
                                         must_exist=True, want_file=True)
        actual = discovery.sha256_file(source)
        if source_sha256 is not None and source_sha256 != actual:
            security.refuse(
                "SOURCE_IDENTITY_MISMATCH",
                "the supplied source hash is not the hash of the source "
                "bytes that are about to be written", path=source,
                given=source_sha256, actual=actual)
        source_sha256 = actual
    if schema is not None:
        pairing = schema_artifact.check_plan_pairing(
            schema, plan, actual_source=(source if source and
                                         os.path.exists(str(source))
                                         else None))
    if not allowed_roots:
        security.refuse(
            "PATH_POLICY_MISSING",
            "prepare writes a file: it needs an explicit allowed_roots "
            "policy from the caller (a path inside the request is not a "
            "boundary)")
    policy = security.PathPolicy(allowed_roots, overwrite=overwrite,
                                 label="prepare")
    transforms = [dict({"column": f.get("source_column")}, **t)
                  for f in plan.get("fields") or []
                  for t in f.get("transforms") or []]
    if profile is not None:
        # The id is recomputed from the profile itself; a caller-supplied id
        # that disagrees is refused, not trusted.
        computed = identity.profile_identity(profile)
        if profile_id is not None and profile_id != computed:
            security.refuse(
                "PROFILE_ID_MISMATCH",
                "the supplied profile id is not the id of the supplied "
                "profile", given=profile_id, computed=computed)
        profile_id = computed
        pref = plan.get("profile_ref") or {}
        bad = []
        for k in ("mode", "exactness", "rows_profiled", "row_count"):
            if profile.get(k) is not None and pref.get(k) is not None \
                    and profile[k] != pref[k]:
                bad.append({"binding": f"profile.{k}", "profile": profile[k],
                            "plan": pref[k]})
        psrc = profile.get("source") or {}
        rsrc = pref.get("source") or {}
        for k in ("kind", "path", "format", "sha256", "bytes"):
            if psrc.get(k) is not None and rsrc.get(k) is not None \
                    and psrc[k] != rsrc[k]:
                bad.append({"binding": f"profile.source.{k}",
                            "profile": psrc[k], "plan": rsrc[k]})
        if bad:
            security.refuse(
                "PROFILE_PLAN_MISMATCH",
                "the profile does not describe the source the Ingest Plan "
                f"was built from: {bad[0]}", mismatches=bad[:8])
    prov = identity.dataset_provenance(
        source=source, source_sha256=source_sha256,
        source_bytes=(os.path.getsize(source) if source and
                      os.path.exists(str(source)) else None),
        source_format=source_format,
        records_origin=("source-read" if source else "caller-supplied-records"),
        profile_id=profile_id, schema_id=(schema or {}).get("schema_id"),
        plan=plan, rows=rows,
        columns=[f.get("source_column") for f in plan.get("fields") or []],
        contract_registry_version=contracts.CONTRACT_VERSION,
        transforms=transforms)
    box = {}

    def _write(target):
        box["ex"] = a["execute_ingest_plan"](
            records, plan, target, sort=sort,
            metadata={identity.PROVENANCE_KEY: prov})

    path = policy.atomic_write(out_path, _write)
    ex = box["ex"]
    ex["path"] = path
    ex["atomic_write"] = {
        "policy": policy.audit(),
        "basis": "temp file in the target directory, target re-resolved "
                 "immediately before os.replace, then renamed",
        "symlink_after_write": os.path.islink(str(path)),
    }
    ident = {"path": path, "bytes": ex.get("bytes"),
             "sha256": discovery.sha256_file(path),
             "identity_basis": "content hash after the exact round trip"}
    return {
        "stage": "prepare",
        "execution": ex,
        "nfs_identity": ident,
        "dataset_id": "sha256:" + str(ident["sha256"]),
        "schema_pairing": (dict(pairing or {}, encoding_application=ex.get(
            "encoding_application")) if pairing else None),
        "provenance": prov,
        "encoding_application": ex.get("encoding_application"),
        "encoding_application_all_applied": ex.get(
            "encoding_application_all_applied"),
        "roundtrip_exact": bool((ex.get("verification") or {}).get("exact")),
        "plan_id": "sha256:" + str(plan.get("digest")),
        "no_reinference": "only the plan's types/encodings were used; no "
                          "advisor call runs in this stage",
    }


# ------------------------------------------------------------------ stage 6
def build_plan(table, task_spec, *, policy="auto", measured=None,
               devices=("cpu",), block_rows=None, incremental=None,
               storage_bytes=None, cache_hit=False, warm_backends=(),
               dataset_info=None):
    """Validate a Task Specification and price the full path (no execution).

    The lazy prefix of the operation chain is lowered onto the real Chain to
    obtain the existing IR nodes. ``group``/``reduce`` execute eagerly by
    design, so the graph stops before them and says so. ``table`` is the
    opened dataset (the adapter opens it read-only); with None only the
    specification-level plan is produced.
    """
    v = spec_mod.validate(task_spec)
    if not v["valid"]:
        return {"stage": "build_plan", "status": "refused",
                "code": "INVALID_TASK_SPEC", "errors": v["errors"],
                "validation": v}
    if table is not None:
        info = dict(dataset_info or {})
        info.setdefault("path", (task_spec.get("dataset") or {}).get(
            "nfs_path"))
        if not info.get("sha256") and info.get("path"):
            info["sha256"] = identity.sha256_file(info["path"])
        try:
            identity.check_dataset(task_spec, table, info)
        except security.Refusal as r:
            return {"stage": "build_plan", "status": "refused",
                    "code": r.code, "message": r.message,
                    "details": r.details, "validation": v}
    ops = task_spec.get("operations") or []
    lazy = []
    for op in ops:
        if op.get("kind") in ("group", "reduce"):
            break
        lazy.append(op)
    graph, why = None, None
    if table is not None and lazy:
        try:
            chain, _, nodes = execute_mod.apply_operations(table, lazy)
            graph = {"representation": "TableExpr Chain jobs[] (the existing "
                                       "compute IR)",
                     "nodes": execute_mod._jsonable(nodes),
                     "prefix_operations": [o.get("id") for o in lazy]}
        except Exception as exc:  # noqa: BLE001
            why = f"graph preview refused: {type(exc).__name__}: {exc}"
    elif table is None:
        why = "no dataset Table was supplied: the IR preview needs one"
    else:
        why = "the first operation is eager (group/reduce): its IR exists " \
              "only after execution"
    m = measured or {}
    cost = planner_bridge.plan(
        rows=m.get("rows", len(table) if table is not None else
                   (task_spec.get("dataset") or {}).get("rows", 0)),
        columns=len(table.names) if table is not None else
        len((task_spec.get("schema") or {}).get("fields") or {}),
        source_mb=m.get("source_mb", 0.0),
        ops=[{"op": {"filter": "filter", "derive": "map", "group": "groupby",
                     "reduce": "reduce", "sort": "sort",
                     "limit": "slice"}.get(o.get("kind"), o.get("kind")),
               "calls": 1, "backend": "cpu"} for o in ops],
        policy=policy,
        profile_cost_ms=m.get("profile_cost_ms"),
        ingest_cost_ms=m.get("ingest_cost_ms"),
        open_cost_ms=m.get("open_cost_ms"),
        cache_hit=cache_hit,
        cache_read_ms=m.get("cache_read_ms"),
        validation_ms=m.get("validation_ms"),
        memory_budget_bytes=(task_spec.get("compute") or {}).get(
            "memory_budget_bytes"),
        devices=devices, block_rows=block_rows, incremental=incremental,
        storage_bytes=storage_bytes, warm_backends=warm_backends)
    backend_choice = backends.select(
        "open_dataset", allowed=(task_spec.get("compute") or {}).get(
            "allowed_backends") or ["cpu"])
    return {
        "stage": "build_plan",
        "status": "ok",
        "validation": v,
        "graph": graph,
        "graph_note": why,
        "cost": cost,
        "backend": backend_choice,
        "backend_matrix": backends.matrix(),
        "profile_mode": profile_decision(
            policy=(task_spec.get("profile") or {}).get("mode_policy", "auto"),
            explicit=(task_spec.get("profile") or {}).get("mode"),
            profiling_cost_ms=m.get("profile_cost_ms"),
            cached_full=bool(m.get("cached_full"))),
        "next": "execute",
    }


# ------------------------------------------------------------------ stage 7
def inspect_contract(op_id, public_registry=None):
    """One contract by id/kind, from this executor or the public registry."""
    try:
        c = contracts.get(op_id)
        return {"found": True, "contract": c, "source": "AgentWorkflow"}
    except security.Refusal:
        pass
    if public_registry:
        for entry in public_registry.get("contracts") or []:
            if entry.get("id") == op_id or entry.get("path") == op_id:
                return {"found": True, "contract": entry,
                        "source": "contracts/registry.json",
                        "note": "a public API contract; its JSON document is "
                                "at contracts/<path>"}
    return {"found": False, "status": "refused", "code": "UNKNOWN_OPERATION",
            "message": f"{op_id!r} is not a known contract",
            "known": sorted(contracts.OPS) + sorted(
                c.get("id") for c in (public_registry or {}).get(
                    "contracts") or [])}


def backend_matrix(evidence=None):
    return backends.matrix(evidence=evidence)


def interpret_profile(profile, schema_advice=None, encoding_advice=None,
                      numeric_advice=None, workload=None):
    return interpret.interpret(profile, schema_advice, encoding_advice,
                               numeric_advice, workload=workload)


def schema_variants(profile, schema_advice, encoding_advice=None,
                    numeric_advice=None, plan=None, related_profiles=None,
                    workload=None):
    """The schema artifact's priced alternatives (wide / split / physical)."""
    art = schema_artifact.build(profile, schema_advice, encoding_advice,
                                numeric_advice, plan=plan,
                                related=related_profiles, workload=workload)
    return {"schema_artifact": art, "variants": art["variants"],
            "comparison": compare_variants(art),
            "validation": art["validation"]}


def compare_variants(schema_artifact):
    """Deterministic comparison, within one kind at a time.

    Logical alternatives (one wide table vs several related tables) are
    compared only against each other; physical encodings of the same logical
    schema are compared only against each other. A storage ratio is never
    computed across those two kinds -- that would not be a comparison.

    A split needs a known storage win and a workload that does not always
    need the group; a physical profile is chosen by the plan's own measured
    decision, never re-invented here.
    """
    variants = schema_artifact.get("variants") or []
    logical = [v for v in variants if v.get("kind") == "logical"]
    physical = [v for v in variants if v.get("kind") == "physical"]
    rows = [{"id": v.get("id"), "kind": v.get("kind"),
             "storage_bytes_est": v.get("storage_bytes_est"),
             "join_lookups_per_query": v.get("join_lookups_per_query"),
             "measured": bool(v.get("measured")),
             "tradeoffs": v.get("tradeoffs"),
             "validation_valid": (v.get("validation") or {}).get("valid")}
            for v in variants]
    wide = next((v for v in logical if v.get("id") == "wide"), None)
    splits = [v for v in logical if str(v.get("id")).startswith("split-")]
    decisions = []
    for s in splits:
        wb, sb = (wide or {}).get("storage_bytes_est"), s.get("storage_bytes_est")
        ratio = (wb / sb) if wb and sb else None
        decisions.append({
            "variant": s.get("id"),
            "kind": "logical",
            "storage_ratio_vs_wide": ratio,
            "join_lookups": s.get("join_lookups_per_query"),
            "chosen": bool(ratio is not None and ratio >= 2.0
                           and s.get("join_lookups_per_query") == 1),
            "why": ("split pays only with a known storage win >= 2x, one "
                    "join per query and a workload that does not always "
                    "need the group" if ratio is not None else
                    "storage cost is unknown: a split is never chosen on an "
                    "unknown win"),
        })
    measured_phys = [v for v in physical if v.get("measured")
                     and v.get("storage_bytes_est")]
    best_phys = (min(measured_phys,
                     key=lambda v: v["storage_bytes_est"]) if measured_phys
                 else None)
    return {
        "rows": rows,
        "decisions": decisions,
        "logical_comparison": {
            "comparable": [v.get("id") for v in logical],
            "winner": ("wide" if not any(d["chosen"] for d in decisions)
                       else next(d["variant"] for d in decisions
                                 if d["chosen"])),
            "why": ("wide stays the winner: no split has a known storage "
                    "win that pays for its join" if not any(
                        d["chosen"] for d in decisions) else
                    "a split has a known storage win"),
            "validated_alternatives": {
                v.get("id"): (v.get("validation") or {}).get("valid")
                for v in logical},
        },
        "physical_comparison":{
            "comparable": [v.get("id") for v in physical],
            "measured": [v.get("id") for v in measured_phys],
            "winner": (best_phys or {}).get("id"),
            "why": ("no physical alternative has a measured size: the plan's "
                    "own decision stands" if best_phys is None else
                    "smallest measured physical encoding"),
            "note": "physical variants encode the same logical schema; they "
                    "are never compared with the logical split",
        },
        "policy": "keep wide unless a measured win justifies a join; compare "
                  "only within one kind",
    }


# ------------------------------------------------------------------ validate
def validate(artifact, kind=None, limits=None):
    """Validate a Task Specification, Evidence Report or Schema Artifact."""
    target = artifact
    if not isinstance(target, dict):
        return {"valid": False, "errors": [{"code": "NOT_AN_OBJECT"}]}
    if kind == "task" or "spec_version" in target:
        return spec_mod.validate(target, limits=limits)
    if kind == "evidence" or "evidence_version" in target:
        return evidence.validate(target)
    if kind == "schema" or "artifact_version" in target:
        return schema_artifact.validate(target)
    return {"valid": False, "errors": [{"code": "UNKNOWN_ARTIFACT",
            "message": "the object names no known artifact version",
            "seen": sorted(target)[:12]}]}


def evidence_check(ev):
    return evidence.validate(ev)


def guard_json(value, limits=None):
    """Non-raising JSON guard for the protocol boundary."""
    try:
        security.check_json(value, limits=limits)
        return {"ok": True}
    except security.Refusal as r:
        return dict({"ok": False}, **r.as_dict())


def guard_path(path, allowed_roots=None, must_exist=False, want_file=False,
               want_dir=False):
    """Non-raising path guard: resolve + containment, returned as data."""
    try:
        real = security.check_path(path, allowed_roots=allowed_roots,
                                   must_exist=must_exist,
                                   want_file=want_file, want_dir=want_dir)
        return {"ok": True, "path": real}
    except security.Refusal as r:
        return dict({"ok": False}, **r.as_dict())


def explain_artifact(artifact):
    """Deterministic text plus facts for one S26/S25 decision artifact."""
    target = artifact
    if not isinstance(target, dict):
        security.refuse("NOT_AN_ARTIFACT", "explain expects a JSON object")
    lines, facts = [], {}
    if target.get("plan_version") == "ingest-plan-v1" and target.get("fields"):
        sp = target.get("storage_profile") or {}
        tot = target.get("totals") or {}
        lines.append(f"Ingest Plan {target.get('plan_version')} digest "
                     f"{str(target.get('digest'))[:16]}")
        lines.append(f"  storage profile: {sp.get('name')} "
                     f"({sp.get('decision')})")
        lines.append(f"  fields: {tot.get('fields')} expected disk "
                     f"{tot.get('expected_disk_bytes')} bytes, memory "
                     f"{tot.get('expected_memory_bytes')} bytes")
        for f in target.get("fields") or []:
            lines.append(f"  - {f.get('source_column')}: "
                         f"{f.get('logical_type')}/{f.get('physical_type')} "
                         f"{f.get('encoding')} {f.get('compression') or ''}"
                         f"{' dict' if f.get('dictionary') else ''}")
        for alt in target.get("alternatives") or []:
            lines.append(f"  alternative {alt.get('profile')}: "
                         f"{alt.get('why')} (measured={alt.get('measured')})")
        facts = {"storage_profile": sp.get("name"), "totals": tot}
    elif target.get("plan_version") == "s26-full-cost-v1":
        lines.append(f"Full-cost plan (policy {target.get('policy')}): chose "
                     f"{target.get('chosen')} -- {target.get('reason')}")
        for o in target.get("options") or []:
            basis = ", ".join(sorted({s.get("basis") for s in o.get("stages")
                                      or [] if s.get("basis")}))
            lines.append(f"  - {o['option']}: {o['total_ms']:.3f} ms "
                         f"[{o['basis']}; {basis}]"
                         f"{' INCOMPLETE: ' + ','.join(o['unknown_stages']) if not o['complete'] else ''}")
        facts = {"chosen": target.get("chosen"),
                 "ranked": target.get("ranked")}
    elif target.get("artifact_version") == schema_artifact.ARTIFACT_VERSION:
        lines.append(f"Logical Schema {target.get('schema_id')}")
        for t in target.get("tables") or []:
            lines.append(f"  table {t.get('name')} ({t.get('role')}): "
                         f"{len(t.get('fields') or [])} fields, "
                         f"{t.get('rows')} rows")
            for f in t.get("fields") or []:
                ph = f.get("physical") or {}
                lines.append(f"    - {f.get('name')}: {f.get('logical_type')}"
                             f" {f.get('role')} [{f.get('status')}] "
                             f"{ph.get('encoding') or 'unplanned'}")
        for v in target.get("variants") or []:
            lines.append(f"  variant {v.get('id')} ({v.get('kind')}): "
                         f"bytes={v.get('storage_bytes_est')} "
                         f"joins={v.get('join_lookups_per_query')}")
        facts = {"schema_id": target.get("schema_id"),
                 "validation": (target.get("validation") or {}).get("valid")}
    else:
        security.refuse("UNKNOWN_ARTIFACT",
                        "explain does not know this artifact",
                        seen=sorted(target)[:12])
    return {"kind": ("ingest-plan" if facts.get("storage_profile") else
                     "full-cost" if "ranked" in facts else "schema"),
            "lines": lines, "facts": facts}
