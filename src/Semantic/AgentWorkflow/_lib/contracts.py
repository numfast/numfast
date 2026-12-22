# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""Operation contracts for declarative tasks.

Every operation a Task Specification may name is described here once:
parameters, input/output shape, preconditions, NULL semantics,
postconditions, backend availability and security notes. The executor reads
this table; the validator reads this table; the registry served to an agent
is this table. There is no second list to drift from.

Backend statuses use the conformance vocabulary (SUPPORTED / PARTIAL /
UNSUPPORTED / NOT_VERIFIED). They describe the engine's measured capability
for the operation, not a promise that this executor dispatches there: task
execution goes through the existing CPU TableExpr chain, and the evidence
report records both the chosen and the actually used backend.
"""

from __future__ import annotations

from . import security

CONTRACT_VERSION = "s26-contracts-v1"

#: Expression node kinds -> the existing Expr method they lower to. This is a
#: mapping, not an interpreter: every node becomes one call on the existing
#: builder, and an unknown node is a named refusal.
EXPR_OPS = {
    "col": {"lower": "ref", "arity": 0},
    "lit": {"lower": "literal", "arity": 0},
    "add": {"lower": "add", "arity": 2},
    "sub": {"lower": "sub", "arity": 2},
    "mul": {"lower": "mul", "arity": 2},
    "truediv": {"lower": "truediv", "arity": 2},
    "mod": {"lower": "mod", "arity": 2},
    "pow": {"lower": "pow", "arity": 2},
    "eq": {"lower": "eq", "arity": 2},
    "ne": {"lower": "ne", "arity": 2},
    "lt": {"lower": "lt", "arity": 2},
    "le": {"lower": "le", "arity": 2},
    "gt": {"lower": "gt", "arity": 2},
    "ge": {"lower": "ge", "arity": 2},
    "and": {"lower": "and_", "arity": 2},
    "or": {"lower": "or_", "arity": 2},
    "not": {"lower": "not_", "arity": 1},
    "is_null": {"lower": "is_null", "arity": 1},
    "cast": {"lower": "cast", "arity": 1},
    "rolling": {"lower": "rolling", "arity": 1},
    "expanding": {"lower": "expanding", "arity": 1},
    "ewm": {"lower": "ewm", "arity": 1},
}

#: IR operations an expression node may use on the GPU (measured capability
#: from the GPU driver's op list; a node missing here is CPU-only).
EXPR_GPU_OPS = {"col", "lit", "add", "sub", "mul", "truediv", "mod", "pow",
                "eq", "ne", "lt", "le", "gt", "ge", "and", "or", "not",
                "cast"}

_ROLLING_AGGS = ("sum", "mean", "min", "max", "std", "var", "count")

OPS = {
    "open_dataset": {
        "id": "numfast.open_dataset.v1",
        "kind": "open_dataset",
        "version": "1.0",
        "summary": "Open a prepared NFS v1 dataset as a Table, lazily.",
        "params": {
            "path": {"type": "path", "required": True,
                     "doc": "NFS v1 file inside an allowed root"},
            "columns": {"type": "list[str]", "required": False},
            "rows": {"type": "[int, int]", "required": False},
        },
        "output": {"name": "table", "type": "Table"},
        "preconditions": ["the path exists and is an NFS v1 file",
                          "the path is inside an allowed root"],
        "null": "the file's validity bitmaps are preserved exactly",
        "postconditions": ["the Table's columns and dtypes equal the file's "
                           "logical schema"],
        "backends": {"cpu": "SUPPORTED", "wasm": "NOT_VERIFIED",
                     "worker": "NOT_VERIFIED", "webgpu": "NOT_VERIFIED"},
        "backend_why": "NFS reading exists in the Python runtime; the TS "
                       "runtime was not verified for NFS v1 here",
    },
    "filter": {
        "id": "numfast.filter.v1",
        "kind": "filter",
        "version": "1.0",
        "summary": "Keep rows where a boolean expression is true (Kleene "
                   "3VL: an unknown predicate drops the row).",
        "params": {"expr": {"type": "expr", "required": True}},
        "output": {"name": "table", "type": "Table",
                   "rows": "0..n_in", "columns": "same as input"},
        "preconditions": ["expr references existing columns",
                          "expr is boolean after lowering"],
        "null": "Kleene: NULL predicate = not kept; the mask is 3-valued",
        "postconditions": ["row order preserved",
                           "no new column"],
        "backends": {"cpu": "SUPPORTED", "wasm": "NOT_VERIFIED",
                     "worker": "NOT_VERIFIED", "webgpu": "SUPPORTED"},
        "backend_why": "filter is in the GPU driver's measured op list; the "
                       "WASM path is exercised only by the S26 W4 fixture",
    },
    "derive": {
        "id": "numfast.derive.v1",
        "kind": "derive",
        "version": "1.0",
        "summary": "Add or replace one column from an expression.",
        "params": {"name": {"type": "str", "required": True},
                   "expr": {"type": "expr", "required": True}},
        "output": {"name": "table", "type": "Table",
                   "columns": "input + {name}"},
        "preconditions": ["expr references existing columns",
                          "name is a non-empty string without '.'"],
        "null": "expression-defined: propagates NULL unless the node says "
                "otherwise (is_null answers a hard bool)",
        "postconditions": ["rows unchanged", "new column dtype equals the "
                           "expression's lane"],
        "backends": {"cpu": "SUPPORTED", "wasm": "NOT_VERIFIED",
                     "worker": "NOT_VERIFIED", "webgpu": "PARTIAL"},
        "backend_why": "elementwise expression nodes are GPU-capable; rolling/"
                       "ewm/expanding are CPU-only in this kernel",
    },
    "group": {
        "id": "numfast.group.v1",
        "kind": "group",
        "version": "1.0",
        "summary": "Grouped aggregation over key columns.",
        "params": {"keys": {"type": "list[str]", "required": True},
                   "aggs": {"type": "{column: [agg, ...]}", "required": True},
                   "ddof": {"type": "int", "required": False}},
        "output": {"name": "table", "type": "Table",
                   "rows": "one per key group",
                   "columns": "keys + '<column>.<agg>'"},
        "preconditions": ["key columns exist and are not float",
                          "no NULL in a key column (the chain refuses)",
                          "every aggregate is supported",
                          "every measure column exists"],
        "null": "NULL measures are skipped by the aggregate; NULL keys are "
                "refused, never silently compacted",
        "postconditions": ["one row per distinct key", "keys ascending"],
        "backends": {"cpu": "SUPPORTED", "wasm": "SUPPORTED",
                     "worker": "PARTIAL", "webgpu": "SUPPORTED"},
        "backend_why": "group is measured on CPU, WASM and GPU; the Worker "
                       "path pays a table transfer",
    },
    "reduce": {
        "id": "numfast.reduce.v1",
        "kind": "reduce",
        "version": "1.0",
        "summary": "Whole-column reduction to one value (one-row Table).",
        "params": {"op": {"type": "str", "required": True},
                   "column": {"type": "str", "required": False},
                   "ddof": {"type": "int", "required": False}},
        "output": {"name": "table", "type": "Table", "rows": "1"},
        "preconditions": ["op is a supported reduction",
                          "column exists when named"],
        "null": "NULL values are skipped; an all-NULL column has a documented "
                "empty answer",
        "postconditions": ["exactly one row"],
        "backends": {"cpu": "SUPPORTED", "wasm": "SUPPORTED",
                     "worker": "PARTIAL", "webgpu": "SUPPORTED"},
        "backend_why": "reduce is in both measured op lists",
    },
    "sort": {
        "id": "numfast.sort.v1",
        "kind": "sort",
        "version": "1.0",
        "summary": "Stable multi-key sort of the Table.",
        "params": {"keys": {"type": "list[str]", "required": True},
                   "desc": {"type": "bool", "required": False}},
        "output": {"name": "table", "type": "Table", "rows": "n_in"},
        "preconditions": ["keys exist"],
        "null": "NULL keys sort last, in input order (measured behaviour)",
        "postconditions": ["row count unchanged", "order is the documented "
                           "stable order"],
        "backends": {"cpu": "SUPPORTED", "wasm": "SUPPORTED",
                     "worker": "PARTIAL", "webgpu": "SUPPORTED"},
        "backend_why": "sort is in both measured op lists",
    },
    "limit": {
        "id": "numfast.limit.v1",
        "kind": "limit",
        "version": "1.0",
        "summary": "Keep n rows after an offset.",
        "params": {"n": {"type": "int", "required": True},
                   "offset": {"type": "int", "required": False}},
        "output": {"name": "table", "type": "Table", "rows": "<= n"},
        "preconditions": ["n >= 0", "offset >= 0"],
        "null": "none: rows are selected, not evaluated",
        "postconditions": ["row order preserved"],
        "backends": {"cpu": "SUPPORTED", "wasm": "SUPPORTED",
                     "worker": "SUPPORTED", "webgpu": "SUPPORTED"},
        "backend_why": "slice is in both measured op lists",
    },
}

#: Exactly what the existing Chain accepts -- never a wider list.
GROUP_AGGS = ("sum", "count", "mean", "min", "max", "var", "std", "nunique")
REDUCE_OPS = ("sum", "count", "mean", "min", "max", "var", "std", "median")
AGG_OPS = tuple(sorted(set(GROUP_AGGS) | set(REDUCE_OPS)))

#: Operations whose output is a new row space (a later op re-binds).
ROW_SPACE_CHANGERS = ("filter", "group", "reduce", "sort", "limit")


def index():
    """{kind: contract} plus {contract_id: contract} in one record."""
    by_kind = dict(OPS)
    by_id = {c["id"]: c for c in OPS.values()}
    return {"contract_version": CONTRACT_VERSION,
            "by_kind": by_kind, "by_id": by_id,
            "expression_ops": dict(EXPR_OPS),
            "aggregates": list(AGG_OPS),
            "group_aggregates": list(GROUP_AGGS),
            "reduce_aggregates": list(REDUCE_OPS)}


def get(op_id):
    """One contract by kind or by id; an unknown id is a NAMED refusal."""
    if op_id in OPS:
        return OPS[op_id]
    for c in OPS.values():
        if c["id"] == op_id:
            return c
    security.refuse(
        "UNKNOWN_OPERATION",
        f"operation {op_id!r} is not in this executor's contract registry",
        known=sorted(OPS), known_contracts=sorted(c["id"] for c in OPS.values()))


def validate_expr(node, *, columns, depth=0, max_depth=16):
    """Validate the JSON expression AST; returns a flat list of errors.

    The AST lowers 1:1 onto the existing Expr builder. It is deliberately
    small: anything not listed in ``EXPR_OPS`` is refused by name, never
    evaluated.
    """
    errors = []
    if depth > max_depth:
        return [{"code": "EXPR_TOO_DEEP", "path": "$",
                 "message": f"expression nesting exceeds {max_depth}"}]
    if not isinstance(node, dict):
        return [{"code": "EXPR_NOT_AN_OBJECT", "path": "$",
                 "message": f"an expression node must be an object, got "
                            f"{type(node).__name__}"}]
    op = node.get("op")
    if op is None and "col" in node:
        op = "col"
    if op is None and "lit" in node:
        op = "lit"
    if op not in EXPR_OPS:
        return [{"code": "UNKNOWN_EXPRESSION_OP", "path": "$",
                 "message": f"expression op {op!r} is not allowed",
                 "known": sorted(EXPR_OPS)}]
    spec = EXPR_OPS[op]
    if op == "col":
        name = node.get("col")
        if not isinstance(name, str) or not name:
            errors.append({"code": "EXPR_BAD_COLUMN", "path": "$.col",
                           "message": "col must be a non-empty string"})
        elif name not in columns:
            errors.append({"code": "EXPR_UNKNOWN_COLUMN", "path": "$.col",
                           "message": f"column {name!r} is not in the "
                                      f"current table {sorted(columns)}"})
        return errors
    if op == "lit":
        v = node.get("lit")
        if not isinstance(v, (bool, int, float, str)) or (
                isinstance(v, float) and not (v == v and abs(v) != float("inf"))):
            errors.append({"code": "EXPR_BAD_LITERAL", "path": "$.lit",
                           "message": "literal must be a finite JSON scalar"})
        return errors
    args = node.get("args")
    if not isinstance(args, list) or len(args) != spec["arity"]:
        errors.append({"code": "EXPR_BAD_ARITY", "path": "$.args",
                       "message": f"{op} takes {spec['arity']} argument(s)"})
        return errors
    for i, arg in enumerate(args):
        for e in validate_expr(arg, columns=columns, depth=depth + 1,
                               max_depth=max_depth):
            e = dict(e)
            e["path"] = f"$.args[{i}]{e['path'][1:]}"
            errors.append(e)
    if op in ("rolling", "expanding", "ewm"):
        agg = node.get("agg")
        if op in ("rolling", "expanding") and agg not in _ROLLING_AGGS:
            errors.append({"code": "EXPR_BAD_AGG", "path": "$.agg",
                           "message": f"aggregate {agg!r} is not one of "
                                      f"{list(_ROLLING_AGGS)}"})
        if op == "rolling":
            w = node.get("window")
            if not isinstance(w, int) or isinstance(w, bool) or w < 1:
                errors.append({"code": "EXPR_BAD_WINDOW", "path": "$.window",
                               "message": "window must be an int >= 1"})
        if op == "ewm":
            if ("span" in node) == ("alpha" in node):
                errors.append({"code": "EXPR_BAD_EWM", "path": "$",
                               "message": "ewm needs exactly one of span/alpha"})
        if op in ("rolling", "expanding", "ewm"):
            mp = node.get("min_periods")
            if mp is not None and (not isinstance(mp, int) or mp < 0):
                errors.append({"code": "EXPR_BAD_MIN_PERIODS",
                               "path": "$.min_periods",
                               "message": "min_periods must be an int >= 0"})
    if op == "cast":
        dtype = node.get("dtype")
        if dtype not in ("int32", "int64", "float32", "float64", "bool",
                         "text", "timestamp"):
            errors.append({"code": "EXPR_BAD_DTYPE", "path": "$.dtype",
                           "message": f"unknown target dtype {dtype!r}"})
    return errors


def expr_backend_status(node):
    """Backend status of one expression tree from the measured op lists."""
    op = node.get("op") or ("col" if "col" in node else
                            "lit" if "lit" in node else None)
    statuses = ["SUPPORTED" if op in EXPR_GPU_OPS else "UNSUPPORTED"]
    for arg in node.get("args") or []:
        if isinstance(arg, dict):
            statuses.append(expr_backend_status(arg))
    if "UNSUPPORTED" in statuses:
        return "UNSUPPORTED"
    return "SUPPORTED"
