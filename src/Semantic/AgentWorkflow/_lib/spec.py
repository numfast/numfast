# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""The Structured Task Specification (``numfast-task-spec-v1``).

One versioned, machine-checkable document that an agent fills in and the
executor consumes. It references the artifacts instead of copying them:
the source and its content identity, the Data Profile and its provenance,
the accepted logical schema, the Ingest Plan, the NFS dataset identity and
the operations with their contracts.

It is NOT a second compute IR: an operation names an existing TableExpr op
and its parameters; the executor lowers it onto the existing Chain, and the
Chain's own ``jobs()`` IR is what the evidence report records.

LLM-independent by construction: every field is JSON data validated by
rules in this module; nothing is interpreted by a model.
"""

from __future__ import annotations

import json
import re

from . import contracts, security

SPEC_VERSION = "numfast-task-spec-v1"
_TOP_KEYS = {"spec_version", "task_id", "source", "profile", "schema",
             "ingest_plan", "dataset", "operations", "compute", "semantics",
             "validation", "security", "metadata"}
_REQUIRED = {"spec_version", "task_id", "source", "profile", "schema",
             "ingest_plan", "dataset", "operations", "compute", "semantics",
             "validation", "security"}
_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_SHA = re.compile(r"^sha256:[0-9a-f]{64}$")
_ID = re.compile(r"^[A-Za-z][A-Za-z0-9_.-]{0,127}$")
_BACKENDS = ("cpu", "wasm", "worker", "webgpu")
_NULL_MODES = ("skip-null-measures", "propagate", "refuse")
_NAN_MODES = ("propagate", "skip", "refuse")
_REQUIREMENTS = ("structural", "contract", "differential", "property")
_FORMATS = ("csv", "parquet", "arrow-ipc", "nfs", "json", "memory")


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False)


def digest(obj):
    import hashlib
    return "sha256:" + hashlib.sha256(canonical(obj).encode("utf-8")).hexdigest()


def _err(errors, code, path, message, **extra):
    errors.append(dict({"code": code, "path": path, "message": message},
                       **extra))


def _sha_ok(v):
    return isinstance(v, str) and bool(_SHA.match(v))


def _hex_ok(v):
    return isinstance(v, str) and bool(_HEX64.match(v))


def build(*, task_id, source, profile, schema, ingest_plan, dataset,
          operations, compute=None, semantics=None, validation=None,
          security=None, metadata=None):
    """Assemble a full Task Specification from already-computed artifacts."""
    spec = {
        "spec_version": SPEC_VERSION,
        "task_id": task_id,
        "source": source,
        "profile": profile,
        "schema": schema,
        "ingest_plan": ingest_plan,
        "dataset": dataset,
        "operations": operations,
        "compute": compute or {
            "allowed_backends": ["cpu"],
            "backend_policy": "auto",
            "chosen_backend": None,
            "memory_budget_bytes": 1 << 30,
            "block_rows": None,
            "cache": {"policy": "auto", "dir": None, "expected_runs": None},
            "adaptive": {"enabled": True, "policy": "auto",
                         "expected_runs": None, "ram_budget_mb": None},
            "seed": 42,
        },
        "semantics": semantics or {
            "null": "skip-null-measures",
            "nan": "propagate",
            "precision": {"float": "float64", "tolerance": None,
                          "lossy_allowed": False},
        },
        "validation": validation or {"requirements": ["structural",
                                                      "contract"],
                                     "oracle": None, "properties": []},
        "security": security or {
            "allowed_roots": [],
            "operation_allowlist": sorted(contracts.OPS),
            "max_rows": security.LIMITS["max_rows"],
            "max_memory_bytes": security.LIMITS["max_memory_bytes"],
            "max_operations": security.LIMITS["max_operations"],
        },
        "metadata": metadata or {},
    }
    spec["digest"] = digest({k: v for k, v in spec.items() if k != "digest"})
    return spec


def _stage_columns(ops, source_columns):
    """Walk the operation chain and return per-op available/output columns."""
    env = dict(source_columns)
    stages = []
    for op in ops:
        kind = op.get("kind")
        params = op.get("params") or {}
        inp = dict(env)
        if kind == "filter" or kind == "sort" or kind == "limit":
            out = dict(env)
        elif kind == "derive":
            out = dict(env)
            out[params.get("name")] = "expr"
        elif kind == "group":
            out = {}
            for k in params.get("keys") or []:
                out[k] = env.get(k, "?")
            for col, aggs in (params.get("aggs") or {}).items():
                for agg in aggs:
                    out[f"{col}.{agg}"] = "agg"
        elif kind == "reduce":
            out = {"<reduce>": "agg"}
        else:
            out = dict(env)
        stages.append({"id": op.get("id"), "kind": kind, "input": list(inp),
                       "output": list(out)})
        env = out
    return stages, env


def _validate_operation(op, i, ids, deps_seen, columns, errors):
    path = f"$.operations[{i}]"
    if not isinstance(op, dict):
        _err(errors, "OP_NOT_AN_OBJECT", path, "an operation is an object")
        return
    oid = op.get("id")
    if not isinstance(oid, str) or not _ID.match(oid or ""):
        _err(errors, "OP_BAD_ID", f"{path}.id",
             "id must match [A-Za-z][A-Za-z0-9_.-]{0,127}")
    elif oid in ids:
        _err(errors, "OP_DUPLICATE_ID", f"{path}.id", f"{oid!r} is repeated")
    else:
        ids.add(oid)
    kind = op.get("kind")
    contract = contracts.OPS.get(kind)
    if contract is None:
        _err(errors, "UNKNOWN_OPERATION", f"{path}.kind",
             f"operation {kind!r} is not in the allowlist",
             known=sorted(contracts.OPS))
        return
    if op.get("contract") not in (None, contract["id"]):
        _err(errors, "OP_CONTRACT_MISMATCH", f"{path}.contract",
             f"{op.get('contract')!r} is not {contract['id']!r}")
    deps = op.get("depends_on") or []
    if not isinstance(deps, list) or any(d not in deps_seen for d in deps):
        _err(errors, "OP_BAD_DEPENDENCY", f"{path}.depends_on",
             f"depends_on {deps!r} must name earlier operations",
             earlier=sorted(deps_seen))
    if len(deps) > 1:
        _err(errors, "UNSUPPORTED_GRAPH_SHAPE", f"{path}.depends_on",
             "this executor runs a linear chain: an operation has at most "
             "one predecessor")
    params = op.get("params")
    if not isinstance(params, dict):
        _err(errors, "OP_BAD_PARAMS", f"{path}.params",
             "params must be an object")
        params = {}
    if kind == "filter" or kind == "derive":
        expr = params.get("expr")
        for e in contracts.validate_expr(expr, columns=columns):
            _err(errors, e["code"], f"{path}.params.{e['path'][2:]}",
                 e["message"])
        if kind == "derive":
            name = params.get("name")
            if not isinstance(name, str) or not name or "." in name:
                _err(errors, "OP_BAD_COLUMN_NAME", f"{path}.params.name",
                     "name must be a non-empty string without '.'")
    elif kind == "group":
        keys = params.get("keys")
        if not isinstance(keys, list) or not keys:
            _err(errors, "OP_BAD_KEYS", f"{path}.params.keys",
                 "keys must be a non-empty list")
        aggs = params.get("aggs")
        if not isinstance(aggs, dict) or not aggs:
            _err(errors, "OP_BAD_AGGS", f"{path}.params.aggs",
                 "aggs must be {column: [aggregate, ...]}")
        else:
            for col, names in aggs.items():
                if col not in columns:
                    _err(errors, "OP_UNKNOWN_COLUMN", f"{path}.params.aggs",
                         f"measure {col!r} is not in {sorted(columns)}")
                for a in names if isinstance(names, list) else [names]:
                    if a not in contracts.GROUP_AGGS:
                        _err(errors, "OP_BAD_AGGREGATE",
                             f"{path}.params.aggs.{col}",
                             f"{a!r} is not one of "
                             f"{list(contracts.GROUP_AGGS)}")
        for k in keys if isinstance(keys, list) else []:
            if k not in columns:
                _err(errors, "OP_UNKNOWN_COLUMN", f"{path}.params.keys",
                     f"key {k!r} is not in {sorted(columns)}")
    elif kind == "reduce":
        if params.get("op") not in contracts.REDUCE_OPS:
            _err(errors, "OP_BAD_AGGREGATE", f"{path}.params.op",
                 f"{params.get('op')!r} is not one of "
                 f"{list(contracts.REDUCE_OPS)}")
        if params.get("column") is not None and params["column"] not in columns:
            _err(errors, "OP_UNKNOWN_COLUMN", f"{path}.params.column",
                 f"{params['column']!r} is not in {sorted(columns)}")
    elif kind == "sort":
        for k in params.get("keys") or []:
            if k not in columns:
                _err(errors, "OP_UNKNOWN_COLUMN", f"{path}.params.keys",
                     f"{k!r} is not in {sorted(columns)}")
    elif kind == "limit":
        for f in ("n", "offset"):
            v = params.get(f)
            if v is not None and (not isinstance(v, int) or v < 0):
                _err(errors, "OP_BAD_LIMIT", f"{path}.params.{f}",
                     f"{f} must be an int >= 0")
    deps_seen.add(oid)


def validate(spec, *, limits=None, available_backends=None):
    """Machine check of one Task Specification.

    -> {"valid", "errors", "warnings", "digest", "digest_ok",
        "normalized_ops", "stage_columns", "backend_check"}
    """
    lim = dict(security.LIMITS)
    lim.update(limits or {})
    errors, warnings = [], []
    if not isinstance(spec, dict):
        return {"valid": False, "digest_ok": False,
                "errors": [{"code": "SPEC_NOT_AN_OBJECT", "path": "$",
                            "message": "the specification must be a JSON "
                                       "object"}],
                "warnings": []}
    try:
        security.check_json(spec, limits=lim)
    except security.Refusal as r:
        return {"valid": False, "digest_ok": False,
                "errors": [{"code": r.code, "path": "$",
                            "message": r.message}], "warnings": []}
    unknown = sorted(set(spec) - _TOP_KEYS - {"digest"})
    for k in unknown:
        _err(errors, "SPEC_UNKNOWN_FIELD", f"$.{k}",
             f"{k!r} is not a field of {SPEC_VERSION}")
    for k in sorted(_REQUIRED):
        if k not in spec:
            _err(errors, "SPEC_MISSING_FIELD", f"$.{k}", "required")
    if spec.get("spec_version") != SPEC_VERSION:
        _err(errors, "SPEC_VERSION", "$.spec_version",
             f"expected {SPEC_VERSION!r}, got {spec.get('spec_version')!r}")
    tid = spec.get("task_id")
    if not isinstance(tid, str) or not _ID.match(tid or ""):
        _err(errors, "SPEC_BAD_TASK_ID", "$.task_id",
             "task_id must match [A-Za-z][A-Za-z0-9_.-]{0,127}")
    digest_ok = False
    if "digest" in spec:
        body = {k: v for k, v in spec.items() if k != "digest"}
        digest_ok = spec["digest"] == digest(body)
        if not digest_ok:
            _err(errors, "SPEC_DIGEST_MISMATCH", "$.digest",
                 "the digest does not match the body: the spec was edited "
                 "after signing")
    # -- source -----------------------------------------------------------
    src = spec.get("source") or {}
    if not isinstance(src, dict):
        _err(errors, "SPEC_BAD_SOURCE", "$.source", "must be an object")
        src = {}
    if src.get("kind") not in ("file", "memory", "cache"):
        _err(errors, "SPEC_BAD_SOURCE_KIND", "$.source.kind",
             "kind must be file|memory|cache")
    if src.get("kind") == "file":
        if not isinstance(src.get("path"), str) or not src["path"]:
            _err(errors, "SPEC_BAD_SOURCE_PATH", "$.source.path",
                 "a file source needs a path")
        else:
            try:
                security.check_path(src["path"])
            except security.Refusal as r:
                _err(errors, r.code, "$.source.path", r.message)
        if not _hex_ok(src.get("sha256")):
            _err(errors, "SPEC_BAD_SHA", "$.source.sha256",
                 "a file source must carry its 64-hex content hash: identity "
                 "is checked, never assumed")
    if src.get("format") is not None and src["format"] not in _FORMATS:
        _err(errors, "SPEC_BAD_FORMAT", "$.source.format",
             f"format must be one of {_FORMATS}")
    # -- profile / schema / plan / dataset references ----------------------
    prof = spec.get("profile") or {}
    if not _sha_ok(prof.get("id")):
        _err(errors, "SPEC_BAD_PROFILE_ID", "$.profile.id",
             "profile.id must be sha256:<64 hex>")
    if prof.get("mode") not in ("fast", "full", "streaming", None):
        _err(errors, "SPEC_BAD_PROFILE_MODE", "$.profile.mode",
             "mode must be fast|full|streaming")
    if prof.get("exactness") not in ("exact", "sampled", "mixed", "unknown",
                                     None):
        _err(errors, "SPEC_BAD_EXACTNESS", "$.profile.exactness",
             "exactness must be exact|sampled|mixed|unknown")
    sch = spec.get("schema") or {}
    if not _sha_ok(sch.get("id")):
        _err(errors, "SPEC_BAD_SCHEMA_ID", "$.schema.id",
             "schema.id must be sha256:<64 hex>")
    fields = sch.get("fields")
    if not isinstance(fields, dict) or not fields:
        _err(errors, "SPEC_BAD_SCHEMA_FIELDS", "$.schema.fields",
             "fields must be a non-empty {column: logical type} map")
        fields = fields if isinstance(fields, dict) else {}
    if len(fields) > lim["max_columns"]:
        _err(errors, "SPEC_TOO_MANY_COLUMNS", "$.schema.fields",
             f"{len(fields)} > {lim['max_columns']}")
    ip = spec.get("ingest_plan") or {}
    if not _sha_ok(ip.get("id")):
        _err(errors, "SPEC_BAD_PLAN_ID", "$.ingest_plan.id",
             "ingest_plan.id must be sha256:<64 hex>")
    if not ip.get("plan_version"):
        _err(errors, "SPEC_BAD_PLAN_VERSION", "$.ingest_plan.plan_version",
             "plan_version is required")
    ds = spec.get("dataset") or {}
    if not isinstance(ds.get("nfs_path"), str) or not ds["nfs_path"]:
        _err(errors, "SPEC_BAD_DATASET", "$.dataset.nfs_path",
             "nfs_path is required")
    else:
        try:
            security.check_path(ds["nfs_path"])
        except security.Refusal as r:
            _err(errors, r.code, "$.dataset.nfs_path", r.message)
    if not _sha_ok(ds.get("dataset_id")):
        _err(errors, "SPEC_BAD_DATASET_ID", "$.dataset.dataset_id",
             "dataset_id must be sha256:<64 hex>: the content identity of "
             "the dataset is part of the specification")
    if ds.get("rows") is not None:
        try:
            security.check_budget(ds["rows"], name="dataset.rows",
                                  maximum=lim["max_rows"])
        except security.Refusal as r:
            _err(errors, r.code, "$.dataset.rows", r.message)
    # -- operations --------------------------------------------------------
    ops = spec.get("operations")
    if not isinstance(ops, list) or not ops:
        _err(errors, "SPEC_NO_OPERATIONS", "$.operations",
             "at least one operation is required")
        ops = []
    if len(ops) > lim["max_operations"]:
        _err(errors, "SPEC_TOO_MANY_OPERATIONS", "$.operations",
             f"{len(ops)} > {lim['max_operations']}")
    ids, deps_seen, columns = set(), set(), dict(fields)
    for i, op in enumerate(ops):
        _validate_operation(op, i, ids, deps_seen, columns, errors)
        # advance the column environment for the next operation
        if isinstance(op, dict):
            kind = op.get("kind")
            params = op.get("params") or {}
            if kind == "derive" and isinstance(params.get("name"), str):
                columns[params["name"]] = "expr"
            elif kind == "group":
                columns = {k: columns.get(k, "?")
                           for k in params.get("keys") or []}
                for col, aggs in (params.get("aggs") or {}).items():
                    for agg in (aggs if isinstance(aggs, list) else [aggs]):
                        columns[f"{col}.{agg}"] = "agg"
            elif kind == "reduce":
                columns = {"<reduce>": "agg"}
    stages, final = _stage_columns(ops, dict(fields)) if ops else ([], fields)
    edges = 0
    for i, op in enumerate(ops):
        if not isinstance(op, dict):
            continue
        edges += len(op.get("depends_on") or [])
        try:
            n = len(canonical(op.get("params") or {}).encode("utf-8"))
        except (TypeError, ValueError):
            n = 0
        if n > lim["max_parameter_bytes"]:
            _err(errors, "OP_PARAMS_TOO_LARGE", f"$.operations[{i}].params",
                 f"{n} bytes exceeds {lim['max_parameter_bytes']}")
    if edges > lim["max_graph_edges"]:
        _err(errors, "SPEC_GRAPH_TOO_LARGE", "$.operations",
             f"{edges} dependency edges exceeds {lim['max_graph_edges']}")
    for i, op in enumerate(ops):
        if isinstance(op, dict) and op.get("kind") == "reduce" \
                and i != len(ops) - 1:
            _err(errors, "REDUCE_MUST_BE_LAST", f"$.operations[{i}].kind",
                 "Chain.reduce is eager and returns a scalar: it must be the "
                 "last operation")
    # -- compute -----------------------------------------------------------
    comp = spec.get("compute") or {}
    allowed = comp.get("allowed_backends")
    if not isinstance(allowed, list) or not allowed:
        _err(errors, "SPEC_NO_BACKEND", "$.compute.allowed_backends",
             "at least one backend must be allowed")
        allowed = []
    for b in allowed:
        if b not in _BACKENDS:
            _err(errors, "SPEC_UNKNOWN_BACKEND", "$.compute.allowed_backends",
                 f"{b!r} is not one of {_BACKENDS}")
    policy = comp.get("backend_policy", "auto")
    if policy not in ("auto", "explicit"):
        _err(errors, "SPEC_BAD_BACKEND_POLICY", "$.compute.backend_policy",
             "backend_policy must be auto|explicit")
    chosen = comp.get("chosen_backend")
    if policy == "explicit" and chosen not in allowed:
        _err(errors, "SPEC_BACKEND_NOT_ALLOWED", "$.compute.chosen_backend",
             f"{chosen!r} is not in allowed_backends {allowed}")
    budget = comp.get("memory_budget_bytes")
    if budget is not None:
        try:
            security.check_budget(budget, name="memory_budget_bytes",
                                  maximum=lim["max_memory_bytes"])
        except security.Refusal as r:
            _err(errors, r.code, "$.compute.memory_budget_bytes", r.message)
    cache = comp.get("cache") or {}
    if cache.get("policy") not in (None, "off", "read", "explicit", "auto",
                                   "all"):
        _err(errors, "SPEC_BAD_CACHE_POLICY", "$.compute.cache.policy",
             "policy must be off|read|explicit|auto|all")
    adaptive = comp.get("adaptive") or {}
    if adaptive.get("policy") not in (None, "off", "read", "explicit", "auto",
                                      "all"):
        _err(errors, "SPEC_BAD_ADAPTIVE_POLICY",
             "$.compute.adaptive.policy",
             "policy must be off|read|explicit|auto|all")
    # -- semantics ---------------------------------------------------------
    sem = spec.get("semantics") or {}
    if sem.get("null") not in _NULL_MODES:
        _err(errors, "SPEC_BAD_NULL_MODE", "$.semantics.null",
             f"must be one of {_NULL_MODES}")
    if sem.get("nan") not in _NAN_MODES:
        _err(errors, "SPEC_BAD_NAN_MODE", "$.semantics.nan",
             f"must be one of {_NAN_MODES}")
    prec = sem.get("precision") or {}
    if prec.get("lossy_allowed") and prec.get("tolerance") is None:
        _err(errors, "SPEC_LOSSY_WITHOUT_TOLERANCE",
             "$.semantics.precision.tolerance",
             "a lossy representation needs an explicit tolerance")
    # -- validation requirements ------------------------------------------
    v = spec.get("validation") or {}
    reqs = v.get("requirements")
    if not isinstance(reqs, list) or not reqs:
        _err(errors, "SPEC_NO_VALIDATION", "$.validation.requirements",
             "at least one validation level is required")
        reqs = []
    for r in reqs:
        if r not in _REQUIREMENTS:
            _err(errors, "SPEC_UNKNOWN_VALIDATION", "$.validation.requirements",
                 f"{r!r} is not one of {_REQUIREMENTS}")
    oracle = v.get("oracle")
    if "differential" in reqs and not oracle:
        _err(errors, "SPEC_NO_ORACLE", "$.validation.oracle",
             "differential validation was requested but no oracle is named")
    if oracle:
        if oracle.get("kind") not in ("pandas-csv", "numpy-source",
                                      "expected-values"):
            _err(errors, "SPEC_BAD_ORACLE", "$.validation.oracle.kind",
                 "oracle kind must be pandas-csv|numpy-source|expected-values")
        if oracle.get("kind") in ("pandas-csv", "numpy-source") and \
                not oracle.get("source"):
            _err(errors, "SPEC_ORACLE_NO_SOURCE", "$.validation.oracle.source",
                 "this oracle kind needs a source")
        if oracle.get("kind") == "expected-values":
            vals = oracle.get("values")
            if isinstance(vals, list) and len(vals) > lim["max_expected_values"]:
                _err(errors, "ORACLE_TOO_MANY_VALUES",
                     "$.validation.oracle.values",
                     f"{len(vals)} rows exceeds {lim['max_expected_values']}")
            try:
                n = len(canonical(vals).encode("utf-8"))
            except (TypeError, ValueError):
                n = 0
            if n > lim["max_expected_result_bytes"]:
                _err(errors, "ORACLE_TOO_LARGE", "$.validation.oracle.values",
                     f"{n} bytes exceeds {lim['max_expected_result_bytes']}")
        for k in ("atol", "rtol"):
            if oracle.get(k) is not None and not (
                    isinstance(oracle[k], (int, float))
                    and 0 <= oracle[k] < float("inf")):
                _err(errors, "SPEC_BAD_ORACLE_TOLERANCE",
                     f"$.validation.oracle.{k}", "must be a finite >= 0")
    # -- security ----------------------------------------------------------
    sec = spec.get("security") or {}
    roots = sec.get("allowed_roots")
    if not isinstance(roots, list) or not roots:
        warnings.append({"code": "SPEC_NO_ALLOWED_ROOTS",
                         "path": "$.security.allowed_roots",
                         "message": "no allowed roots: path access will be "
                                    "refused at execution"})
    else:
        if len(roots) > lim["max_allowed_roots"]:
            _err(errors, "SPEC_TOO_MANY_ROOTS", "$.security.allowed_roots",
                 f"{len(roots)} > {lim['max_allowed_roots']}")
        for i, r in enumerate(roots):
            if not isinstance(r, str) or not r:
                _err(errors, "SPEC_BAD_ROOT", f"$.security.allowed_roots[{i}]",
                     "a root is a non-empty path string")
                continue
            try:
                security.check_path(r)
            except security.Refusal as ref:
                _err(errors, ref.code, f"$.security.allowed_roots[{i}]",
                     ref.message)
    allow = sec.get("operation_allowlist")
    if not isinstance(allow, list) or not allow:
        _err(errors, "SPEC_NO_ALLOWLIST", "$.security.operation_allowlist",
             "an operation allowlist is mandatory")
        allow = []
    for k in allow:
        if k not in contracts.OPS:
            _err(errors, "SPEC_ALLOWLIST_UNKNOWN",
                 "$.security.operation_allowlist",
                 f"{k!r} is not a known operation")
    for op in ops:
        if isinstance(op, dict) and op.get("kind") not in allow:
            _err(errors, "SPEC_OP_NOT_ALLOWED",
                 f"$.operations.{op.get('id')}.kind",
                 f"{op.get('kind')!r} is not in the allowlist")
    for k, maximum in (("max_rows", lim["max_rows"]),
                       ("max_memory_bytes", lim["max_memory_bytes"]),
                       ("max_operations", lim["max_operations"])):
        if sec.get(k) is not None:
            try:
                security.check_budget(sec[k], name=k, maximum=maximum)
            except security.Refusal as r:
                _err(errors, r.code, f"$.security.{k}", r.message)
    # -- backend availability ---------------------------------------------
    backend_check = []
    for op in ops:
        if not isinstance(op, dict):
            continue
        c = contracts.OPS.get(op.get("kind"))
        if not c:
            continue
        for b in allowed:
            st = c["backends"].get(b, "NOT_VERIFIED")
            backend_check.append({"operation": op.get("id"), "backend": b,
                                  "status": st})
    unavailable = [r for r in backend_check
                   if r["status"] in ("UNSUPPORTED", "NOT_VERIFIED")]
    if policy == "explicit":
        for r in unavailable:
            if r["backend"] == chosen:
                _err(errors, "SPEC_BACKEND_UNVERIFIED",
                     "$.compute.chosen_backend",
                     f"{r['operation']} is {r['status']} on {r['backend']}: "
                     "an unverified capability is never assumed")
    return {
        "valid": not errors,
        "errors": errors,
        "warnings": warnings,
        "digest": spec.get("digest"),
        "digest_ok": digest_ok,
        "stage_columns": stages,
        "final_columns": sorted(final),
        "backend_check": backend_check,
        "backend_warnings": unavailable if policy != "explicit" else [],
        "version": SPEC_VERSION,
    }
