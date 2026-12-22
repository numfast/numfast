# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""The Logical Schema Artifact: a complete, machine-readable schema design.

Not a list of recommendations: one versioned JSON document that describes
every table, every field (type, role, nullability, statistics with their
accuracy, physical storage, description), the relations between tables and
the priced variants (wide / split / physical). The Ingest Plan is checked
against it and the ingestion stage consumes exactly that validated plan.

Everything here is deterministic and derived from the Data Profile and the
three advisors; no language model is involved in producing or validating the
artifact.
"""

from __future__ import annotations

import hashlib
import json

from . import discovery, security

ARTIFACT_VERSION = "logical-schema-v1"


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False)


def digest(obj):
    return "sha256:" + hashlib.sha256(canonical(obj).encode("utf-8")).hexdigest()


def _stat(col, name):
    rec = (col.get("stats") or {}).get(name) or {}
    return rec if rec.get("value") is not None else None


def _val(col, name, default=None):
    rec = _stat(col, name)
    return default if rec is None else rec.get("value")


def _acc(col, name):
    rec = _stat(col, name)
    return None if rec is None else rec.get("accuracy")


def _conf(col, name):
    rec = _stat(col, name)
    return None if rec is None else rec.get("confidence")


def _fmt(v):
    if isinstance(v, float):
        if v == int(v) and abs(v) < 1e15:
            return str(int(v)) if v.is_integer() else f"{v:.6g}"
        return f"{v:.6g}"
    return str(v)


def _description(field, col, advice):
    """One deterministic sentence per field, from measured facts only."""
    bits = [field["logical_type"], (field["role"] or "unclassified").replace(
        "-", " ")]
    rows = col.get("rows")
    if rows is not None:
        bits.append(f"{rows} rows")
    nc = field["null_count"]
    bits.append("no NULLs" if not nc else
                f"{nc} NULLs ({field['null_share']:.1%})")
    d = _val(col, "distinct_count")
    if d is not None:
        bits.append(f"distinct={_fmt(d)} ({_acc(col, 'distinct_count')})")
    lo, hi = _val(col, "min"), _val(col, "max")
    if lo is not None or hi is not None:
        bits.append(f"range [{_fmt(lo)}, {_fmt(hi)}]")
    mono = _val(col, "monotonic") or {}
    if mono.get("non_decreasing"):
        bits.append("monotonic non-decreasing")
    elif mono.get("non_increasing"):
        bits.append("monotonic non-increasing")
    if field["dictionary"]:
        bits.append(f"dictionary TEXT D={_fmt(field['dictionary'].get('size'))}")
    t = _val(col, "time_median_step")
    if t is not None:
        bits.append(f"median time step {_fmt(t)}")
    if advice.get("status") == "confirmed":
        bits.append("role confirmed")
    elif advice.get("status"):
        bits.append(f"role {advice['status']}")
    return "; ".join(bits) + "."


def _field(col, pos, advice, plan_field, profile):
    stats = {}
    for name, rec in (col.get("stats") or {}).items():
        if rec.get("value") is None:
            continue
        stats[name] = {"value": rec.get("value"),
                       "accuracy": rec.get("accuracy"),
                       "confidence": rec.get("confidence"),
                       "algorithm": rec.get("algorithm")}
    d = col.get("dictionary") or {}
    if isinstance(d, dict):
        d = {"size": d.get("size"), "bytes": d.get("bytes")}
    elif isinstance(d, (int, float)):
        d = {"id": d, "size": None, "bytes": None,
             "basis": "the column's dictionary identifier; the values live "
                      "in the column sidecar"}
    elif d:
        d = {"size": len(d), "bytes": None,
             "basis": "dictionary values carried by the column"}
    if not d and (col.get("storage") or {}).get("dictionary_bytes_est"):
        d = {"size": _val(col, "distinct_count"),
             "bytes": col["storage"]["dictionary_bytes_est"],
             "basis": "estimated from the measured text lengths"}
    f = {
        "name": col["name"],
        "position": pos,
        "logical_type": col.get("logical"),
        "observed_logical": (advice or {}).get("observed_logical"),
        "role": (advice or {}).get("role"),
        "status": (advice or {}).get("status", "hypothesis"),
        "nullable": bool(col.get("null_count")),
        "null_count": col.get("null_count", 0),
        "null_share": col.get("null_share", 0.0),
        "dictionary": ({"size": d.get("size"), "bytes": d.get("bytes")}
                       if d else None),
        "confidence": (advice or {}).get("evidence", [{}])[0].get("confidence")
        if (advice or {}).get("evidence") else None,
        "stats": stats,
        "physical": None,
    }
    if plan_field is not None:
        f["physical"] = {
            "physical_type": plan_field.get("physical_type"),
            "encoding": plan_field.get("encoding"),
            "compression": plan_field.get("compression"),
            "null_strategy": plan_field.get("null_strategy"),
            "offsets_width": plan_field.get("offsets_width"),
            "dictionary": plan_field.get("dictionary"),
            "chunk": plan_field.get("chunk"),
            "expected_disk_bytes": plan_field.get("expected_disk_bytes"),
            "expected_memory_bytes": plan_field.get("expected_memory_bytes"),
            "transforms": plan_field.get("transforms") or [],
            "provenance": plan_field.get("provenance"),
        }
        f["encoding"] = {
            "recommended_encoding": (plan_field.get("provenance") or {}).get(
                "encoding_advice_chosen"),
            "requested_encoding": plan_field.get("encoding"),
            "plan_encoding": plan_field.get("encoding"),
            "applied_encoding": None,
            "writer_supported": None,
            "fallback_reason": "only known after execution: read back from "
                               "prepare.encoding_application",
            "basis": "the Ingest Plan is a request; the NFS writer chooses "
                     "per page and the written file is the evidence",
        }
    f["description"] = _description(f, col, advice or {})
    return f


def _table(name, role, profile, schema_advice, plan):
    advice_by = {c["name"]: c for c in (schema_advice or {}).get("columns")
                 or []}
    plan_by = {c["source_column"]: c for c in (plan or {}).get("fields") or []}
    fields = [_field(c, i, advice_by.get(c["name"]), plan_by.get(c["name"]),
                     profile)
              for i, c in enumerate(profile.get("columns") or [])]
    keys = (profile.get("keys") or {})
    return {
        "name": name,
        "role": role,
        "rows": profile.get("row_count"),
        "columns": profile.get("column_count"),
        "fields": fields,
        "candidate_keys": [
            {"columns": k.get("columns"),
             "basis": "measured" if k.get("confirmed") else "hypothesis",
             "status": k.get("status"),
             "why": (k.get("why") or (
                 "confirmed by the profiler" if k.get("confirmed") else
                 "unique on the sample only: a hypothesis"))}
            for k in keys.get("candidate_keys") or []],
        "functional_dependencies": [
            {"determinant": f.get("determinant"),
             "dependent": f.get("dependent"),
             "basis": "measured" if f.get("confirmed") else "hypothesis",
             "accuracy": f.get("accuracy"), "status": f.get("status"),
             "why": f.get("why")}
            for f in keys.get("functional_dependencies") or []],
        "sort_key": ((plan or {}).get("storage_profile") or {}).get("sort_key"),
        "indexes": (schema_advice or {}).get("indexes") or [],
    }


def build(profile, schema_advice, encoding_advice=None, numeric_advice=None,
          plan=None, related=None, workload=None, name="main"):
    """Assemble one Logical Schema Artifact from the existing advisors."""
    if not profile:
        security.refuse("NO_PROFILE", "a schema artifact needs a Data Profile")
    tables = [_table(name, "source", profile, schema_advice, plan)]
    relations = list((schema_advice or {}).get("relations") or [])
    for rel_name, prof in (related or {}).items():
        tables.append(_table(rel_name, "related", prof, None, None))
    wide = (schema_advice or {}).get("wide_table") or {}
    variants = _variants(tables, plan, wide, workload, profile=profile)
    body = {
        "artifact_version": ARTIFACT_VERSION,
        "source": profile.get("source"),
        "profile": {
            "profile_version": profile.get("profile_version"),
            "mode": profile.get("mode"),
            "exactness": profile.get("exactness"),
            "rows_profiled": profile.get("rows_profiled"),
            "row_count": profile.get("row_count"),
        },
        "tables": tables,
        "relations": relations,
        "dimension_fact": (schema_advice or {}).get("dimension_fact"),
        "variants": variants,
        "policy": {
            "splitting": "never automatic; a split needs a measured storage "
                         "win and a workload that does not always need the "
                         "group",
            "transforms": "advisory only: the restore path does not invert "
                          "storage transforms",
            "llm": "none required: every field and variant is derived from "
                   "the profile deterministically",
        },
    }
    artifact = dict(body, schema_id=digest(body))
    artifact["validation"] = validate(artifact, profile=profile, plan=plan)
    return artifact


def _key_basis(profile, columns):
    """Why a candidate key is believed: measured confirmation or hypothesis."""
    keys = (profile or {}).get("keys") or {}
    for k in keys.get("candidate_keys") or []:
        if list(k.get("columns") or []) == list(columns):
            if k.get("confirmed"):
                return "measured", "the profiler confirmed uniqueness and " \
                                   "non-nullness on the profiled rows"
            return "hypothesis", (k.get("why") or
                                  "unique on the sample, not confirmed")
    return "hypothesis", "derived from a functional dependency, not a " \
                         "measured key"


def _field_entry(f, *, table, key_role=None, ref=None, moved_from=None):
    return {"name": f["name"], "logical_type": f.get("logical_type"),
            "table": table, "key_role": key_role, "ref": ref,
            "moved_from": moved_from}


def _wide_design(tables, profile):
    main = tables[0]
    fields = [_field_entry(f, table=main["name"]) for f in main["fields"]]
    keys = []
    for k in (profile.get("keys") or {}).get("candidate_keys") or []:
        cols = list(k.get("columns") or [])
        if not cols:
            continue
        basis, why = _key_basis(profile, cols)
        keys.append({"columns": cols, "basis": basis, "why": why,
                     "status": k.get("status")})
    return {"id": "wide", "kind": "logical",
            "description": "one table, every field kept together",
            "tables": [{"name": main["name"], "role": "wide",
                        "rows": main.get("rows"),
                        "fields": fields, "candidate_keys": keys}],
            "relations": [], "storage_bytes_est": None,
            "join_lookups_per_query": 0, "measured": False,
            "tradeoffs": ["no join", "widest rows", "one sort key only"]}


def _split_designs(tables, wide, profile):
    main = tables[0]
    out = []
    by_name = {f["name"]: f for f in main["fields"]}
    for i, option in enumerate(wide.get("options")
                                or wide.get("evaluated") or []):
        det = option.get("determinant")
        deps = [d for d in option.get("dependent_columns") or []
                if d in by_name and d != det]
        if not det or det not in by_name or not deps:
            continue
        dim_name = f"dim_{det}_{i}"
        moved = set(deps)
        dim_fields = ([_field_entry(by_name[det], table=dim_name,
                                    key_role="pk")]
                      + [_field_entry(by_name[d], table=dim_name,
                                      moved_from=main["name"])
                         for d in deps])
        child_fields = []
        for f in main["fields"]:
            if f["name"] in moved:
                continue
            if f["name"] == det:
                child_fields.append(_field_entry(
                    f, table=main["name"], key_role="fk",
                    ref={"table": dim_name, "field": det}))
            else:
                child_fields.append(_field_entry(f, table=main["name"]))
        fd_status = option.get("fd_status") or "hypothesis"
        basis, why = _key_basis(profile, [det])
        if fd_status == "hypothesis":
            basis, why = "hypothesis", "the functional dependency is a " \
                                       "hypothesis on the profile"
        relation = {
            "child": {"table": main["name"], "column": det},
            "parent": {"table": dim_name, "column": det},
            "status": ("hypothesis" if fd_status == "hypothesis" else
                       "checked"),
            "guaranteed": False,
            "basis": f"functional dependency {det} -> {sorted(deps)} "
                     f"({fd_status})",
            "note": "value containment would be checked on data; a "
                    "dependency is not a semantic foreign-key guarantee",
        }
        out.append({
            "id": "split-" + str(det),
            "kind": "logical",
            "description": f"normalize the dependent group {deps} into "
                           f"{dim_name}",
            "tables": [
                {"name": main["name"], "role": "fact",
                 "rows": main.get("rows"), "fields": child_fields,
                 "candidate_keys": []},
                {"name": dim_name, "role": "dimension",
                 "rows": option.get("split", {}).get("dimension_rows"),
                 "fields": dim_fields,
                 "candidate_keys": [{"columns": [det], "basis": basis,
                                     "why": why}]},
            ],
            "relations": [relation],
            "storage_bytes_est": option.get("split", {}).get("storage_bytes"),
            "join_lookups_per_query": option.get("split", {}).get(
                "joins_per_query"),
            "join_row_lookups": option.get("split", {}).get("join_row_lookups"),
            "measured": False,
            "tradeoffs": ["needs a join",
                          "dimension rows: " + str(option.get("split", {}).get(
                              "dimension_rows"))] +
                         (["workload always needs the group"]
                          if option.get("workload_always_needs_group") else []),
            "recommendation": (wide.get("recommended") if isinstance(
                wide.get("recommended"), str) else None),
            "saving_ratio": option.get("saving_ratio"),
        })
    return out


def _variants(tables, plan, wide, workload, profile=None):
    main = tables[0]
    total = sum((f.get("physical") or {}).get("expected_disk_bytes") or 0
                for f in main["fields"])
    profile = profile or {}
    wide_v = _wide_design(tables, profile)
    wide_v["storage_bytes_est"] = total
    out = [wide_v]
    out.extend(_split_designs(tables, wide, profile))
    for alt in ((plan or {}).get("alternatives") or []):
        out.append({
            "id": "physical-" + str(alt.get("profile")),
            "kind": "physical",
            "description": alt.get("why"),
            "tables": [{"name": main["name"], "role": "physical",
                        "rows": main.get("rows"),
                        "fields": [{"name": f["name"],
                                    "logical_type": f.get("logical_type"),
                                    "table": main["name"], "key_role": None,
                                    "ref": None, "moved_from": None}
                                   for f in main["fields"]],
                        "candidate_keys": []}],
            "relations": [],
            "storage_bytes_est": alt.get("measured_bytes"),
            "measured": bool(alt.get("measured")),
            "tradeoffs": alt.get("tradeoffs") or [],
            "physical_profile": alt.get("profile"),
        })
    for v in out:
        v["validation"] = validate_design(v, source_fields={
            f["name"]: f.get("logical_type") for f in main["fields"]},
            profile=profile)
    return out


def validate_design(variant, *, source_fields, profile=None,
                    measured_keys=None):
    """The same structural validation for EVERY logical alternative.

    A design is a set of tables with fields, candidate keys and relations.
    Every relation names existing tables and fields; every key column
    exists; a key claimed 'measured' must be backed by a confirmed profile
    key (or, when the profile is not at hand, by a measured key the artifact
    itself recorded); a hypothesis stays a hypothesis; every source field
    appears once (key columns may repeat as PK/FK with an explicit role).
    """
    errors = []
    tables = variant.get("tables") or []
    source_fields = source_fields or {}

    def err(code, message, **kw):
        errors.append(dict({"code": code, "message": message}, **kw))

    if not tables:
        err("VARIANT_NO_TABLES", "a variant has at least one table")
    by_table = {}
    seen_count = {}
    for t in tables:
        name = t.get("name")
        if not name or name in by_table:
            err("VARIANT_TABLE_NAME", f"table {name!r} is empty or repeated")
            continue
        by_table[name] = t
        if int(t.get("rows") or 0) < 0:
            err("VARIANT_NEGATIVE_ROWS", f"{name}: rows < 0")
        fields = t.get("fields") or []
        if not fields:
            err("VARIANT_EMPTY_TABLE", f"{name}: no fields")
        names = set()
        for f in fields:
            fn = f.get("name")
            if not fn:
                err("VARIANT_FIELD_NAME", f"{name}: a field has no name")
                continue
            if fn in names:
                err("VARIANT_FIELD_DUPLICATE", f"{name}.{fn}: repeated")
            names.add(fn)
            seen_count[fn] = seen_count.get(fn, 0) + 1
            if fn not in source_fields:
                err("VARIANT_UNKNOWN_FIELD", f"{name}.{fn}: not a source field",
                    known=sorted(source_fields))
            elif f.get("logical_type") != source_fields[fn]:
                err("VARIANT_FIELD_TYPE",
                    f"{name}.{fn}: {f.get('logical_type')!r} != source "
                    f"{source_fields[fn]!r}")
            if f.get("key_role") not in (None, "pk", "fk"):
                err("VARIANT_KEY_ROLE", f"{name}.{fn}: bad key_role")
    # every source field is represented
    for fn in source_fields:
        if seen_count.get(fn, 0) == 0:
            err("VARIANT_FIELD_MISSING", f"{fn}: not in any table")
    # a repeated field is a key column with a role and a relation
    for fn, n in seen_count.items():
        if n <= 1:
            continue
        roles = [f.get("key_role") for t in by_table.values()
                 for f in t.get("fields") or [] if f.get("name") == fn]
        if not all(roles):
            err("VARIANT_DUPLICATE_WITHOUT_ROLE",
                f"{fn} appears {n} times without a pk/fk role")
    # relations name existing tables and fields
    for rel in variant.get("relations") or []:
        child, parent = rel.get("child") or {}, rel.get("parent") or {}
        for side, ep in (("child", child), ("parent", parent)):
            t = by_table.get(ep.get("table"))
            if t is None:
                err("VARIANT_RELATION_TABLE",
                    f"{side} table {ep.get('table')!r} does not exist")
                continue
            if ep.get("column") not in {f.get("name") for f in
                                        t.get("fields") or []}:
                err("VARIANT_RELATION_FIELD",
                    f"{side} field {ep.get('column')!r} is not in "
                    f"{ep.get('table')!r}")
        if rel.get("guaranteed"):
            err("VARIANT_RELATION_OVERCLAIM",
                "a contained value set is not a guaranteed foreign key")
        if rel.get("status") == "hypothesis" and not rel.get("basis"):
            err("VARIANT_RELATION_NO_BASIS",
                "an unconfirmed relation says what it is based on")
    # candidate keys exist and are honest about their basis
    if measured_keys is not None:
        confirmed = {tuple(k) for k in measured_keys}
        enforce_basis = True
    else:
        confirmed = {tuple(k.get("columns") or [])
                     for k in ((profile or {}).get("keys") or {}).get(
                         "candidate_keys") or [] if k.get("confirmed")}
        enforce_basis = profile is not None
    for t in by_table.values():
        for k in t.get("candidate_keys") or []:
            cols = list(k.get("columns") or [])
            if not cols:
                err("VARIANT_KEY_EMPTY", f"{t['name']}: empty candidate key")
                continue
            missing = [c for c in cols if c not in
                       {f.get("name") for f in t.get("fields") or []}]
            if missing:
                err("VARIANT_KEY_FIELD", f"{t['name']}: key columns "
                    f"{missing} do not exist in the table")
            if k.get("basis") not in ("measured", "hypothesis"):
                err("VARIANT_KEY_BASIS", f"{t['name']}: basis "
                    f"{k.get('basis')!r} must be measured|hypothesis")
            elif (k["basis"] == "measured" and enforce_basis
                  and tuple(cols) not in confirmed):
                err("VARIANT_KEY_UNBACKED",
                    f"{t['name']}: {cols} is claimed measured but the "
                    "profile did not confirm it")
            if not k.get("why"):
                err("VARIANT_KEY_NO_WHY", f"{t['name']}: {cols} has no basis "
                    "sentence")
    return {"valid": not errors, "errors": errors,
            "tables": len(by_table),
            "fields": sum(len(t.get("fields") or [])
                          for t in by_table.values()),
            "relations": len(variant.get("relations") or [])}


def validate(artifact, *, profile=None, plan=None):
    """Machine check of one artifact; errors block, warnings are recorded."""
    errors, warnings, checks = [], [], []

    def check(name, ok, why, warning=False):
        checks.append({"check": name, "ok": bool(ok), "why": why,
                       "level": "warning" if warning and not ok else "error"})
        if not ok:
            (warnings if warning else errors).append(
                {"code": name, "message": why})

    check("artifact-version", artifact.get("artifact_version") ==
          ARTIFACT_VERSION,
          f"artifact_version is {artifact.get('artifact_version')!r}")
    body = {k: v for k, v in artifact.items()
            if k not in ("schema_id", "validation")}
    check("schema-id", artifact.get("schema_id") == digest(body),
          "schema_id recomputes over the deterministic body")
    tables = artifact.get("tables") or []
    check("has-tables", bool(tables), "at least one table")
    names = set()
    for t in tables:
        check(f"table-name:{t.get('name')}",
              bool(t.get("name")) and t["name"] not in names,
              "table names are non-empty and unique")
        names.add(t.get("name"))
        fields = t.get("fields") or []
        check(f"fields:{t.get('name')}", bool(fields),
              "a table has at least one field")
        seen = set()
        for f in fields:
            key = (t.get("name"), f.get("name"))
            check(f"field-unique:{key}", f.get("name") not in seen,
                  f"field {f.get('name')!r} appears once")
            seen.add(f.get("name"))
            check(f"field-type:{key}", bool(f.get("logical_type")),
                  "every field has a logical type")
            check(f"field-desc:{key}", bool(f.get("description")),
                  "every field has a description")
            check(f"field-stats:{key}", isinstance(f.get("stats"), dict),
                  "every field carries its statistic provenance")
    for rel in artifact.get("relations") or []:
        def _endpoint(ep):
            if isinstance(ep, dict):
                return ep.get("table")
            return ep
        main_name = (tables[0].get("name") if tables else "main")
        ok_ends = []
        for side in ("child", "parent"):
            tname = _endpoint(rel.get(side))
            ok_ends.append(tname in names or tname == "_self" or
                           tname == main_name)
        check(f"relation:{_endpoint(rel.get('child'))}->"
              f"{_endpoint(rel.get('parent'))}",
              all(ok_ends),
              "relation endpoints name real tables")
    # Every alternative -- wide and each split -- passes the SAME structural
    # validation. A variant that fails its own validator is an error here,
    # not a footnote in a benchmark.
    variants = artifact.get("variants") or []
    check("variants-present", bool(variants), "at least the wide variant")
    source_fields = {f.get("name"): f.get("logical_type")
                     for f in (tables[0].get("fields") if tables else [])}
    measured = [k.get("columns") for k in
                ((tables[0].get("candidate_keys") if tables else []) or [])
                if k.get("basis") == "measured"]
    for v in variants:
        if v.get("kind") != "logical":
            continue
        # Always re-validate the CONTENT: a stored verdict from build time
        # would bless a variant that was edited afterwards.
        dv = validate_design(v, source_fields=source_fields, profile=profile,
                             measured_keys=measured)
        check(f"variant-valid:{v.get('id')}", dv.get("valid"),
              f"{len(dv.get('errors') or [])} structural error(s): "
              f"{(dv.get('errors') or [])[:3]}")
    if profile is not None:
        main = tables[0] if tables else {}
        pcols = [c["name"] for c in profile.get("columns") or []]
        fcols = [f["name"] for f in main.get("fields") or []]
        check("main-fields-equal-profile", pcols == fcols,
              f"main fields {fcols} equal profile columns {pcols}")
        mode = profile.get("mode")
        if mode != "full" and profile.get("exactness") != "exact":
            confirmed = [f["name"] for f in main.get("fields") or []
                         if f.get("status") == "confirmed"]
            check("no-sample-confirmation", not confirmed,
                  "a sampled profile confirms no field role", warning=False)
    if plan is not None:
        plan_by = {c["source_column"]: c for c in plan.get("fields") or []}
        for f in (tables[0].get("fields") if tables else []):
            pf = plan_by.get(f["name"])
            check(f"plan-has-field:{f['name']}", pf is not None,
                  "every schema field is in the Ingest Plan")
            if pf is None:
                continue
            all_null_encoding = (pf.get("encoding") == "null" and
                                 pf.get("physical_type") == "null")
            check(f"plan-logical:{f['name']}",
                  pf.get("logical_type") == f.get("logical_type") or
                  all_null_encoding,
                  f"plan logical {pf.get('logical_type')} equals schema "
                  f"{f.get('logical_type')}"
                  + (" (an all-NULL column is encoded as null)"
                     if all_null_encoding else ""))
            check(f"plan-encoding:{f['name']}",
                  (f.get("physical") or {}).get("encoding")
                  == pf.get("encoding"),
                  "the physical encoding in the artifact is the plan's")
        for name in plan_by:
            check(f"schema-has-field:{name}",
                  any(f["name"] == name
                      for f in (tables[0].get("fields") if tables else [])),
                  "every plan field is described by the schema")
    return {"valid": not errors, "errors": errors, "warnings": warnings,
            "checked": len(checks), "checks": checks}


def check_plan_pairing(artifact, plan, *, actual_source=None):
    """The guard the ingestion stage runs: this plan is THIS artifact's.

    It compares the digest the plan was built from, the source identity and
    the profile identity on BOTH sides, and every field's logical and
    physical type. When ``actual_source`` is given (the file about to be
    read) its content hash must equal the artifact's recorded hash. A
    mismatch is a refusal, never a silent re-plan.
    """
    v = validate(artifact, plan=plan)
    if not v["valid"]:
        security.refuse(
            "SCHEMA_PLAN_MISMATCH",
            "the Ingest Plan does not match the validated schema artifact",
            errors=v["errors"][:8])
    a_src = artifact.get("source") or {}
    p_src = (plan.get("profile_ref") or {}).get("source") or {}
    mismatches = []
    for k in ("kind", "path", "format", "sha256", "bytes"):
        av, pv = a_src.get(k), p_src.get(k)
        if av is None and pv is None:
            continue
        if av != pv:
            mismatches.append({"binding": f"source.{k}", "artifact": av,
                               "plan": pv})
    a_prof = artifact.get("profile") or {}
    p_prof = plan.get("profile_ref") or {}
    for k in ("profile_version", "mode", "exactness", "rows_profiled",
              "row_count"):
        av, pv = a_prof.get(k), p_prof.get(k)
        if av is None and pv is None:
            continue
        if av != pv:
            mismatches.append({"binding": f"profile.{k}", "artifact": av,
                               "plan": pv})
    if not plan.get("digest"):
        mismatches.append({"binding": "plan.digest", "artifact": None,
                           "plan": None,
                           "why": "the plan carries no canonical digest"})
    pairing_warnings = []
    if actual_source is not None:
        if not a_src.get("sha256"):
            pairing_warnings.append({
                "code": "SOURCE_NOT_BOUND_BY_ARTIFACT",
                "message": "the schema artifact records no source hash (the "
                           "profile came from an in-memory table); the "
                           "dataset provenance still binds the source bytes"})
        else:
            got = discovery.sha256_file(actual_source)
            if got != a_src.get("sha256"):
                mismatches.append({"binding": "source.sha256 (actual file)",
                                   "artifact": a_src.get("sha256"),
                                   "plan": p_src.get("sha256"),
                                   "actual": got})
    if mismatches:
        security.refuse(
            "SCHEMA_PLAN_SOURCE_MISMATCH",
            "the Ingest Plan and the schema artifact do not describe the "
            f"same source/profile: {mismatches[0]}",
            mismatches=mismatches[:8])
    ids = {
        "schema_id": artifact.get("schema_id"),
        "plan_digest": plan.get("digest"),
        "plan_profile_ref": p_src,
        "artifact_source": a_src,
        "source_bound": bool(a_src.get("sha256") and p_src.get("sha256")),
        "actual_source_checked": bool(actual_source is not None and
                                      a_src.get("sha256")),
        "warnings": pairing_warnings,
    }
    return {"paired": True, "ids": ids, "checks": v["checked"],
            "warnings": pairing_warnings}
