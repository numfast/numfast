# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""The canonical AI-facing protocol: one registry, every operation.

An external agent has exactly one way in: ``nf.agent_workflow(op, payload)``
(or its identical CLI adapter). This module is the machine-readable
registry of that interface -- names, formal input/output formats, side
effects and where the handler lives. JSON Schemas and the MCP-compatible
tool manifest are GENERATED from it (benchmarks/s26_ai_execution), so there
is one list, not three drifting ones.

Choosing the protocol instead of three independent surfaces: the Python API
is the only implementation; the CLI is a stateless JSON adapter over the
same dispatch, with no logic of its own. The MCP-compatible tool manifest is
descriptors only -- this package ships no MCP protocol server. MCP is
optional and never a runtime dependency.
"""

from __future__ import annotations

from . import security

PROTOCOL_VERSION = "s26-agent-protocol-v1"

_S = {"type": "string"}
_I = {"type": "integer"}
_B = {"type": "boolean"}
_J = {"type": "object", "additionalProperties": True}
_ARR = {"type": "array", "items": {}}

#: The refusal shape every operation can return instead of its success
#: payload: a named code plus diagnostics, and none of the success-only
#: fields. ``status`` is the discriminator; ``code`` is always present.
_REFUSAL_SCHEMA = {
    "type": "object",
    "required": ["status", "code"],
    "properties": {
        "status": {"const": "refused",
                   "description": "the operation refused; no success "
                                  "payload is present"},
        "code": {"type": "string",
                 "description": "a NAMED refusal code (e.g. "
                                "PATH_POLICY_MISSING, INVALID_TASK_SPEC)"},
        "message": {"type": "string",
                    "description": "human-readable diagnostic"},
        "details": {"type": "object", "additionalProperties": True},
        "errors": _ARR,
        "ok": _B,
    },
    "additionalProperties": True,
}

#: A success payload is never a refusal: the discriminator must not match.
_REFUSAL_MARKER = {
    "required": ["status"],
    "properties": {"status": {"const": "refused"}},
}


def _result_contract(success):
    """Wrap an operation's success output into the two-form result contract.

    Every dispatch call returns exactly one of two shapes: the operation's
    success payload, or a refusal (``status == "refused"``) with a named
    code and diagnostics and none of the operation's success payload fields
    (for example ``prepare`` has no ``execution`` on refusal). A refusal
    may carry shared diagnostic fields such as ``message``, ``details``,
    ``errors``, ``known``, ``stages``, ``ok``, ``found`` or ``validation``;
    callers must check ``status == "refused"`` before reading any success
    field.
    """
    branch = dict(success)
    branch["not"] = _REFUSAL_MARKER
    return {
        "type": "object",
        "description": "One of two forms (see oneOf): the success payload "
                       "with this operation's fields, or a refusal "
                       "{status:'refused', code, message?, details?, ...} "
                       "without the operation's success payload (prepare has "
                       "no execution on refusal; refusals may carry shared "
                       "diagnostic fields such as errors/stages/ok/found). "
                       "Check status before reading any success field.",
        "oneOf": [branch, _REFUSAL_SCHEMA],
    }

OPERATIONS = {
    "discover": {
        "summary": "Identify a source, hash it, and (CSV) propose an explicit "
                   "schema from a bounded sample.",
        "handler": "extension:aw_discover",
        "side_effects": "reads the source prefix; writes nothing",
        "input": {
            "type": "object", "required": ["source"],
            "properties": {
                "source": {"type": "string",
                           "description": "file path or in-memory object"},
                "format": {"type": "string",
                           "enum": ["csv", "parquet", "arrow-ipc", "nfs",
                                    "json"]},
                "allowed_roots": {"type": "array",
                                  "items": {"type": "string"}},
                "sample_rows": {"type": "integer", "minimum": 1,
                                "default": 4096},
                "delimiter": {"type": "string", "default": ","},
            },
        },
        "output": {
            "type": "object",
            "required": ["stage", "source", "proposed_schema", "warnings"],
            "properties": {
                "stage": _S, "source": _J,
                "proposed_schema": {"type": ["object", "null"],
                                    "description": "{column: lane} for CSV, "
                                                   "null otherwise"},
                "sniff": {"type": ["object", "null"],
                          "description": "per-column sample evidence"},
                "warnings": _ARR, "next": _S, "note": _S,
            },
        },
    },
    "profile": {
        "summary": "Profile a source (fast by default; full only under an "
                   "explicit policy with its cost in view) and interpret it.",
        "handler": "adapter:profile",
        "side_effects": "reads the source once; may write a profile to the "
                        "managed cache",
        "input": {
            "type": "object", "required": ["source"],
            "properties": {
                "source": {"type": "string"},
                "format": {"type": "string"},
                "schema": {"type": "object",
                           "description": "{column: lane}"},
                "mode_policy": {"type": "string",
                                "enum": ["off", "read", "explicit", "auto",
                                         "all"], "default": "auto"},
                "mode": {"type": "string", "enum": ["fast", "full",
                                                   "streaming"]},
                "expected_gain_ms": {"type": "number"},
                "profiling_cost_ms": {"type": "number"},
                "cached_full": _B,
                "sample_rows": {"type": "integer", "default": 65536},
                "budget_bytes": {"type": "integer"},
                "cache_dir": {"type": "string"},
                "columns": {"type": "array", "items": {"type": "string"}},
                "interpret": {"type": "boolean", "default": True},
            },
        },
        "output": {
            "type": "object",
            "required": ["stage", "mode_decision", "profile", "profile_id"],
            "properties": {"stage": _S, "mode_decision": _J, "profile": _J,
                           "profile_id": _S, "interpretation": _J,
                           "timing_ms": {"type": "number"}},
        },
    },
    "recommend": {
        "summary": "Logical schema, physical encoding and numeric-transform "
                   "advice plus the interpretation record and (with a plan) "
                   "the complete logical schema artifact.",
        "handler": "extension:aw_recommend",
        "side_effects": "none",
        "input": {
            "type": "object", "required": ["profile"],
            "properties": {
                "profile": _J,
                "related_profiles": {"type": "object",
                                     "description": "{name: profile}"},
                "workload": _J,
                "plan": {"type": "object",
                         "description": "an Ingest Plan to bind the artifact"},
                "tolerance": {"type": "number"},
            },
        },
        "output": {
            "type": "object",
            "required": ["stage", "schema_advice", "encoding_advice",
                         "numeric_advice", "interpretation"],
            "properties": {"stage": _S, "schema_advice": _J,
                           "encoding_advice": _J, "numeric_advice": _J,
                           "interpretation": _J,
                           "schema_artifact": {"type": ["object", "null"]},
                           "available_codecs": _ARR, "warnings": _ARR},
        },
    },
    "plan_ingest": {
        "summary": "Assemble, validate and explain the Ingest Plan from a "
                   "profile and the advice (no write).",
        "handler": "extension:aw_plan_ingest",
        "side_effects": "none",
        "input": {
            "type": "object", "required": ["profile"],
            "properties": {
                "profile": _J, "schema_advice": _J,
                "encoding_advice": _J, "numeric_advice": _J,
                "workload": _J,
                "storage_profile": {"type": "string"},
                "trials": _J, "tolerance": {"type": "number"},
            },
        },
        "output": {
            "type": "object",
            "required": ["stage", "plan", "plan_id", "validation",
                         "admissible"],
            "properties": {"stage": _S, "plan": _J, "plan_id": _S,
                           "validation": _J, "explain": _S,
                           "admissible": _B, "refusals": _ARR},
        },
    },
    "prepare": {
        "summary": "Execute a VALIDATED Ingest Plan into an NFS v1 file and "
                   "prove the exact round trip; then register the dataset in "
                   "the persistent cache.",
        "handler": "adapter:prepare",
        "side_effects": "writes one NFS v1 file and one managed cache entry",
        "input": {
            "type": "object",
            "required": ["plan", "out_path"],
            "properties": {
                "plan": _J,
                "schema_artifact": _J,
                "out_path": {"type": "string"},
                "records": _J,
                "source": {"type": "string"},
                "format": {"type": "string"},
                "schema": {"type": "object"},
                "cache_dir": {"type": "string"},
                "register_cache": {"type": "boolean", "default": True},
                "sort": {"type": "boolean", "default": True},
                "profile_id": {"type": "string",
                               "description": "the Data Profile identity the "
                                              "plan was built from; recorded "
                                              "in the dataset provenance"},
                "profile": _J,
                "rows": {"type": "integer"},
                "allowed_roots": {"type": "array", "items": _S,
                                  "description": "caller path policy; the "
                                                 "spec's roots are also "
                                                 "enforced"},
                "overwrite": {"type": "boolean", "default": False,
                              "description": "an existing target is refused "
                                             "unless this is explicitly "
                                             "true"},
            },
        },
        "output": {
            "type": "object",
            "required": ["stage", "execution", "nfs_identity", "dataset_id",
                         "roundtrip_exact"],
            "properties": {"stage": _S, "execution": _J,
                           "nfs_identity": _J, "dataset_id": _S,
                           "schema_pairing": _J, "roundtrip_exact": _B,
                           "cache_registration": _J, "plan_id": _S,
                           "no_reinference": _S},
        },
    },
    "inspect_contract": {
        "summary": "Describe one operation contract (this executor or the "
                   "public API registry).",
        "handler": "extension:aw_inspect_contract",
        "side_effects": "none",
        "input": {"type": "object", "required": ["op_id"],
                  "properties": {"op_id": _S}},
        "output": {"type": "object",
                   "required": ["found"],
                   "properties": {"found": _B, "contract": _J,
                                  "source": _S, "note": _S, "known": _ARR,
                                  "status": _S, "code": _S,
                                  "message": _S}},
    },
    "build_plan": {
        "summary": "Validate a Task Specification, preview the existing IR, "
                   "choose the backend and price the full path (no execution).",
        "handler": "extension:aw_build_plan",
        "side_effects": "none (opens nothing; the caller supplies the Table)",
        "input": {
            "type": "object", "required": ["task_spec"],
            "properties": {
                "task_spec": _J,
                "policy": {"type": "string",
                           "enum": ["off", "read", "explicit", "auto", "all"]},
                "measured": _J,
                "devices": {"type": "array", "items": _S},
                "block_rows": {"type": "integer"},
                "incremental": _J,
                "storage_bytes": {"type": "integer"},
                "cache_hit": _B,
                "allowed_roots": {"type": "array", "items": _S},
            },
        },
        "output": {
            "type": "object",
            "required": ["stage", "status", "validation", "cost",
                         "backend"],
            "properties": {"stage": _S, "status": _S, "validation": _J,
                           "graph": {"type": ["object", "null"]},
                           "graph_note": {"type": ["string", "null"]},
                           "cost": _J, "backend": _J,
                           "backend_matrix": _J, "profile_mode": _J,
                           "next": _S, "code": _S, "errors": _ARR},
        },
    },
    "explain": {
        "summary": "Render a decision artifact (Ingest Plan, full-cost "
                   "ledger or schema artifact) as text plus its facts.",
        "handler": "extension:aw_explain",
        "side_effects": "none",
        "input": {"type": "object", "required": ["artifact"],
                  "properties": {"artifact": _J}},
        "output": {"type": "object",
                   "required": ["kind", "lines"],
                   "properties": {"kind": _S, "lines": _ARR,
                                  "facts": _J}},
    },
    "execute": {
        "summary": "Run a Task Specification against its NFS dataset: "
                   "contract-aware, on the existing Chain, with an Evidence "
                   "Report.",
        "handler": "adapter:execute",
        "side_effects": "reads the dataset; optionally writes the result NFS "
                        "file and compute-cache entries",
        "input": {
            "type": "object", "required": ["task_spec"],
            "properties": {
                "task_spec": _J,
                "cache_dir": {"type": "string"},
                "result_path": {"type": "string"},
                "save_result": {"type": "boolean", "default": False},
                "allowed_roots": {"type": "array", "items": _S,
                                  "description": "caller path policy, "
                                                 "enforced together with "
                                                 "the spec's roots"},
                "overwrite": {"type": "boolean", "default": False},
            },
        },
        "output": {
            "type": "object",
            "required": ["status", "result_summary", "evidence"],
            "properties": {"status": _S, "partial_reasons": _ARR,
                           "failed_levels": _ARR,
                           "result_summary": _J, "evidence": _J,
                           "evidence_check": _J, "stages": _ARR,
                           "timings": _J, "code": _S, "message": _S,
                           "errors": _ARR},
        },
    },
    "validate": {
        "summary": "Validate one artifact: Task Specification, Evidence "
                   "Report or Logical Schema Artifact.",
        "handler": "extension:aw_validate",
        "side_effects": "none",
        "input": {"type": "object", "required": ["artifact"],
                  "properties": {"artifact": _J,
                                 "kind": {"type": "string",
                                          "enum": ["task", "evidence",
                                                   "schema"]}}},
        "output": {"type": "object", "required": ["valid"],
                   "properties": {"valid": _B, "errors": _ARR,
                                  "warnings": _ARR}},
    },
    "report": {
        "summary": "Read back one Evidence Report (from disk or the payload) "
                   "and state what it actually confirms.",
        "handler": "adapter:report",
        "side_effects": "reads one JSON file",
        "input": {"type": "object",
                  "properties": {"path": {"type": "string"},
                                 "evidence": _J,
                                 "allowed_roots": {"type": "array",
                                                   "items": _S}}},
        "output": {"type": "object",
                   "required": ["found"],
                   "properties": {"found": _B, "evidence": _J,
                                  "check": _J, "summary": _J}},
    },
    "design_schema": {
        "summary": "Produce the complete machine-readable logical schema "
                   "artifact (tables, relations, every field) from a profile.",
        "handler": "extension:aw_schema_variants",
        "side_effects": "none",
        "input": {"type": "object",
                  "required": ["profile", "schema_advice"],
                  "properties": {"profile": _J, "schema_advice": _J,
                                 "encoding_advice": _J,
                                 "numeric_advice": _J, "plan": _J,
                                 "related_profiles": _J,
                                 "workload": _J}},
        "output": {"type": "object",
                   "required": ["schema_artifact", "variants", "comparison",
                                "validation"],
                   "properties": {"schema_artifact": _J, "variants": _ARR,
                                  "comparison": _J, "validation": _J}},
    },
    "compare_variants": {
        "summary": "Compare the schema variants (wide / split / physical) by "
                   "the costs that are actually known.",
        "handler": "extension:aw_compare_variants",
        "side_effects": "none",
        "input": {"type": "object", "required": ["schema_artifact"],
                  "properties": {"schema_artifact": _J}},
        "output": {"type": "object", "required": ["rows", "decisions"],
                   "properties": {"rows": _ARR, "decisions": _ARR,
                                  "policy": _S}},
    },
}

# Every operation can return a refusal: wrap every declared success output
# into the two-form (success | refusal) contract.
for _rec in OPERATIONS.values():
    _rec["output"] = _result_contract(_rec["output"])
del _rec


def describe(op=None):
    """The whole registry, or one operation (None for an unknown name)."""
    if op is None:
        return {"protocol_version": PROTOCOL_VERSION,
                "operations": OPERATIONS,
                "count": len(OPERATIONS),
                "limits": dict(security.LIMITS),
                "trust_boundaries": [
                    "the Python process and the modules it imports",
                    "the caller's OS identity and file permissions",
                    "the caller-supplied root policy is the real path "
                    "boundary; roots inside a specification are a request",
                    "the source bytes themselves: a parser bug is outside "
                    "this protocol's control",
                ]}
    rec = OPERATIONS.get(op)
    if rec is None:
        return None
    return {"protocol_version": PROTOCOL_VERSION, "operation": op, **rec}


def json_schema(op):
    """A JSON Schema document for one operation's input."""
    rec = OPERATIONS[op]
    return {"$schema": "https://json-schema.org/draft/2020-12/schema",
            "$id": f"numfast://s26/{op}/input",
            "title": f"numfast {op} input",
            "description": rec["summary"],
            **rec["input"]}


def output_schema(op):
    rec = OPERATIONS[op]
    return {"$schema": "https://json-schema.org/draft/2020-12/schema",
            "$id": f"numfast://s26/{op}/output",
            "title": f"numfast {op} output",
            "description": rec["summary"],
            **rec["output"]}


def mcp_tools():
    """MCP-compatible tool descriptors (a manifest, not a protocol server)."""
    return [{"name": f"numfast_{op}",
             "description": rec["summary"],
             "inputSchema": json_schema(op)}
            for op, rec in sorted(OPERATIONS.items())]
