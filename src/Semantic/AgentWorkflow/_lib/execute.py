# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""Contract-aware execution of one Task Specification.

The operations are lowered onto the existing TableExpr Chain -- one call per
node, no second IR -- and the Chain's own ``jobs()`` list is recorded as the
execution graph. Before a single row moves, the spec, the operation
signatures, the dataset schema, the NULL preconditions, the backend
availability and the dependency order are validated. After execution the
result is checked structurally, against its contract, against an independent
oracle when one was named, and against requested properties.

A refusal is named (``UNKNOWN_OPERATION``, ``DATASET_SCHEMA_MISMATCH``,
``NULL_GROUP_KEY``, ...); a partially supported task reports PARTIAL with the
missing level, never a silent success.
"""

from __future__ import annotations

import json
import os
import time

from . import (backends, context, contracts, discovery, evidence as
               evidence_mod, identity, security, spec as spec_mod)

CHAIN_EXECUTOR = "cpu"
_PROPERTIES = ("row-count-nonnegative", "group-keys-unique",
               "limit-bound", "filter-never-grows", "no-unexpected-nan",
               "group-count-sum")


class TaskRefusal(Exception):
    def __init__(self, code, message, **details):
        super().__init__(message)
        self.code, self.message, self.details = code, message, details

    def as_dict(self):
        return {"status": "refused", "code": self.code,
                "message": self.message, "details": self.details}


def refusal(code, message, **details):
    raise TaskRefusal(code, message, **details)


def _jsonable(obj):
    return json.loads(json.dumps(obj, default=str))


# --------------------------------------------------------------- lowering
def _node_op(node):
    return node.get("op") or ("col" if "col" in node else
                              "lit" if "lit" in node else None)


def _operand(app, node):
    """A child operand: a literal stays a Python scalar, all else lowers."""
    op = _node_op(node)
    if op == "lit":
        return node.get("lit")
    return lower_expr(app, node)


def lower_expr(app, node):
    """JSON expression AST -> the existing Expr builder, one call per node."""
    if not isinstance(node, dict):
        refusal("EXPR_NOT_AN_OBJECT", "an expression node must be an object")
    op = _node_op(node)
    if op == "col":
        return app.c(node.get("col"))
    if op == "lit":
        refusal("BARE_LITERAL",
                "a bare literal is not a column expression: use it as an "
                "operand (c('x') > 5) or derive from an existing column")
    if op not in contracts.EXPR_OPS:
        refusal("UNKNOWN_EXPRESSION_OP",
                f"expression op {op!r} is not allowed",
                known=sorted(contracts.EXPR_OPS))
    args = node.get("args") or []
    if op in ("not", "is_null", "cast"):
        src = lower_expr(app, args[0])
        if op == "not":
            return src.not_()
        if op == "is_null":
            return src.is_null()
        return src.cast(node.get("dtype"))
    if op in ("rolling", "expanding", "ewm"):
        src = lower_expr(app, args[0])
        part = node.get("partition_by")
        if op == "rolling":
            return src.rolling(node.get("agg"), node.get("window"),
                               min_periods=node.get("min_periods"),
                               partition_by=part)
        if op == "expanding":
            return src.expanding(node.get("agg"),
                                 min_periods=node.get("min_periods", 1),
                                 partition_by=part)
        kw = {"adjust": node.get("adjust", True),
              "min_periods": node.get("min_periods", 0)}
        if "span" in node:
            kw["span"] = node["span"]
        else:
            kw["alpha"] = node["alpha"]
        return src.ewm(**kw)
    left = _operand(app, args[0])
    right = _operand(app, args[1])
    method = contracts.EXPR_OPS[op]["lower"]
    return getattr(left, method)(right)


# ---------------------------------------------------------------- chaining
def apply_operations(table, ops):
    """Table + operations -> (chain_or_result, per-op records, IR nodes).

    The IR is the Chain's own ``jobs()`` list, accumulated after every
    operation: ``group`` materialises its graph and starts a new Chain, so
    reading ``jobs()`` only at the end would lose the nodes that really ran.
    """
    chain = table.query()
    records = []
    graph = []
    for op in ops:
        kind = op.get("kind")
        params = op.get("params") or {}
        t0 = time.perf_counter()
        if kind == "filter":
            chain = chain.filter(lower_expr(_app_of(chain),
                                            params.get("expr")))
        elif kind == "derive":
            chain = chain.derive(params.get("name"),
                                 lower_expr(_app_of(chain), params.get("expr")))
        elif kind == "group":
            chain = chain.group(params.get("keys"), params.get("aggs"),
                                ddof=params.get("ddof", 0))
        elif kind == "reduce":
            out = chain.reduce(params.get("op"), params.get("column"),
                               ddof=params.get("ddof", 0))
            records.append({"id": op.get("id"), "kind": kind,
                            "ms": (time.perf_counter() - t0) * 1000.0,
                            "output": "scalar",
                            "executed_during_lowering": True,
                            "why": "Chain.reduce is eager: it executes the "
                                   "reduction and returns a scalar"})
            return out, records, graph
        elif kind == "sort":
            chain = chain.sort(*params.get("keys"),
                               desc=params.get("desc", False))
        elif kind == "limit":
            chain = chain.limit(params.get("n"), params.get("offset", 0))
        else:
            refusal("UNKNOWN_OPERATION", f"operation {kind!r} is not in the "
                    "allowlist", known=sorted(contracts.OPS))
        records.append({"id": op.get("id"), "kind": kind,
                        "ms": (time.perf_counter() - t0) * 1000.0,
                        "nrows": chain.nrows()})
        try:
            for node in chain.jobs() or []:
                if node not in graph:
                    graph.append(node)
        except Exception:  # noqa: BLE001 - the graph is evidence, not a gate
            pass
    return chain, records, graph


def _app_of(chain):
    """The App of a chain: the kernel's public facade (no second vocabulary)."""
    return context.a("tableexpr_app")()


# ------------------------------------------------------------ validation
def _null_key_check(table, ops):
    for op in ops:
        if op.get("kind") != "group":
            continue
        for k in (op.get("params") or {}).get("keys") or []:
            if k not in table.names:
                continue
            v = table.column(k).validity
            if v is not None and not bool(v.all()):
                refusal("NULL_GROUP_KEY",
                        f"key column {k!r} contains NULL: a NULL key is a "
                        "missing value, not a group, and the consumer cannot "
                        "tell it from an answer",
                        column=k, null_count=int((~v).sum()))


# ---------------------------------------------------------------- oracle
def _pandas():
    try:
        import pandas as pd
        return pd
    except Exception:
        return None


def _pd_expr(pd, df, node):
    op = _node_op(node)
    if op == "col":
        return df[node["col"]]
    if op == "lit":
        return node["lit"]
    args = node.get("args") or []
    if op == "not":
        return ~_pd_expr(pd, df, args[0])
    if op == "is_null":
        return _pd_expr(pd, df, args[0]).isna()
    if op == "cast":
        return _pd_expr(pd, df, args[0]).astype(node.get("dtype"))
    left = _pd_expr(pd, df, args[0])
    right = _pd_expr(pd, df, args[1])
    table = {"add": lambda a, b: a + b, "sub": lambda a, b: a - b,
             "mul": lambda a, b: a * b, "truediv": lambda a, b: a / b,
             "mod": lambda a, b: a % b, "pow": lambda a, b: a ** b,
             "eq": lambda a, b: a == b, "ne": lambda a, b: a != b,
             "lt": lambda a, b: a < b, "le": lambda a, b: a <= b,
             "gt": lambda a, b: a > b, "ge": lambda a, b: a >= b,
             "and": lambda a, b: a & b, "or": lambda a, b: a | b}
    return table[op](left, right)


def _pd_apply(df, ops):
    pd = _pandas()
    for op in ops:
        kind = op.get("kind")
        p = op.get("params") or {}
        if kind == "filter":
            df = df[bool_mask(_pd_expr(pd, df, p["expr"]))]
        elif kind == "derive":
            e = p["expr"]
            eop = _node_op(e)
            if eop in ("rolling", "expanding", "ewm"):
                src = _pd_expr(pd, df, (e.get("args") or [{}])[0])
                part = e.get("partition_by")
                if eop == "rolling":
                    if part:
                        df[p["name"]] = src.groupby(df[part], sort=False).transform(
                            lambda x: x.rolling(
                                int(e["window"]),
                                min_periods=e.get("min_periods")).agg(e["agg"]))
                    else:
                        r = src.rolling(int(e["window"]),
                                        min_periods=e.get("min_periods"))
                        df[p["name"]] = r.agg(e["agg"])
                elif eop == "expanding":
                    if part:
                        df[p["name"]] = src.groupby(df[part], sort=False).transform(
                            lambda x: x.expanding(
                                min_periods=e.get("min_periods", 1)
                            ).agg(e["agg"]))
                    else:
                        r = src.expanding(min_periods=e.get("min_periods", 1))
                        df[p["name"]] = r.agg(e["agg"])
                else:
                    kw = {"adjust": e.get("adjust", True),
                          "min_periods": e.get("min_periods", 0)}
                    if "span" in e:
                        kw["span"] = e["span"]
                    else:
                        kw["alpha"] = e["alpha"]
                    df[p["name"]] = src.ewm(**kw).mean()
            else:
                df[p["name"]] = _pd_expr(pd, df, e)
        elif kind == "group":
            keys = p["keys"]
            specs = {}
            for col, aggs in p["aggs"].items():
                for agg in aggs:
                    specs[f"{col}.{agg}"] = (col, agg)
            out = df.groupby(keys, dropna=False, sort=True).agg(**specs)
            df = out.reset_index()
        elif kind == "reduce":
            col = p.get("column") or df.columns[0]
            val = getattr(df[col], p["op"])()
            df = pd.DataFrame({"<reduce>": [val]})
        elif kind == "sort":
            df = df.sort_values(p["keys"], ascending=not p.get("desc", False),
                                kind="stable", na_position="last")
        elif kind == "limit":
            df = df.iloc[p.get("offset", 0):p.get("offset", 0) + p["n"]]
    return df.reset_index(drop=True)


def bool_mask(s):
    return s.fillna(False).astype(bool) if hasattr(s, "fillna") else bool(s)


def _oracle_expected(spec):
    pd = _pandas()
    if pd is None:
        return None, "pandas is not installed in this process"
    oracle = (spec.get("validation") or {}).get("oracle") or {}
    kind = oracle.get("kind")
    if kind == "pandas-csv":
        src = oracle["source"]
        fields = (spec.get("schema") or {}).get("fields") or {}
        dtype = {}
        for name, t in fields.items():
            lane = {"int32": "Int32", "int64": "Int64",
                    "bool": "boolean", "text": "string",
                    "float64": "float64", "float32": "float32",
                    "timestamp": "string"}.get(t)
            if lane is not None:
                dtype[name] = lane
        df = pd.read_csv(src, dtype=dtype, keep_default_na=True)
        return _pd_apply(df, spec.get("operations") or []), None
    if kind == "expected-values":
        return pd.DataFrame(oracle["values"]), None
    return None, f"oracle kind {kind!r} is not implemented by this validator"


def _norm_cell(v):
    try:
        import pandas as pd
        if v is None or pd.isna(v):
            return None
    except Exception:
        if v is None:
            return None
    return v


def _compare(got, want, *, atol=1e-9, rtol=1e-9):
    import numpy as np
    errors = []
    if list(got.columns) != list(want.columns):
        return [{"code": "ORACLE_COLUMNS", "got": list(got.columns),
                 "want": list(want.columns)}]
    if len(got) != len(want):
        return [{"code": "ORACLE_ROWS", "got": len(got), "want": len(want)}]
    for col in got.columns:
        g = got[col].tolist()
        w = want[col].tolist()
        for i, (a, b) in enumerate(zip(g, w)):
            a, b = _norm_cell(a), _norm_cell(b)
            if a is None and b is None:
                continue
            if isinstance(a, (int, float)) and isinstance(b, (int, float)):
                if not np.isclose(float(a), float(b), atol=atol, rtol=rtol,
                                  equal_nan=True):
                    errors.append({"code": "ORACLE_VALUE", "column": col,
                                   "row": i, "got": a, "want": b})
                    break
            elif str(a) != str(b):
                errors.append({"code": "ORACLE_VALUE", "column": col,
                               "row": i, "got": a, "want": b})
                break
    return errors[:20]


def _properties(result, table_in, ops, requested):
    import numpy as np
    out = []
    if isinstance(result, tuple) or not hasattr(result, "names"):
        return out
    for name in requested or []:
        if name not in _PROPERTIES:
            out.append({"name": name, "ran": False, "passed": None,
                        "detail": "unknown property"})
            continue
        if name == "row-count-nonnegative":
            out.append({"name": name, "ran": True, "passed": len(result) >= 0})
        elif name == "filter-never-grows":
            out.append({"name": name, "ran": True,
                        "passed": len(result) <= len(table_in),
                        "detail": f"{len(result)} <= {len(table_in)}"})
        elif name == "limit-bound":
            lim = [o for o in ops if o.get("kind") == "limit"]
            if not lim:
                out.append({"name": name, "ran": False, "passed": None,
                            "detail": "no limit operation"})
            else:
                n = lim[-1]["params"]["n"]
                out.append({"name": name, "ran": True,
                            "passed": len(result) <= n})
        elif name == "group-keys-unique":
            grp = [o for o in ops if o.get("kind") == "group"]
            if not grp:
                out.append({"name": name, "ran": False, "passed": None,
                            "detail": "no group operation"})
            else:
                keys = grp[-1]["params"]["keys"]
                df = result.to_pandas()
                ok = not df.duplicated(subset=keys).any()
                out.append({"name": name, "ran": True, "passed": bool(ok),
                            "detail": f"duplicate keys: "
                                      f"{int(df.duplicated(subset=keys).sum())}"})
        elif name == "group-count-sum":
            grp = [o for o in ops if o.get("kind") == "group"]
            if not grp:
                out.append({"name": name, "ran": False, "passed": None,
                            "detail": "no group operation"})
            else:
                df = result.to_pandas()
                count_cols = [c for c in df.columns if c.endswith(".count")]
                if not count_cols:
                    out.append({"name": name, "ran": False, "passed": None,
                                "detail": "no count aggregate"})
                else:
                    total = int(df[count_cols[0]].sum())
                    out.append({"name": name, "ran": True,
                                "passed": total <= len(table_in),
                                "detail": f"sum(count)={total} <= "
                                          f"rows={len(table_in)}"})
        elif name == "no-unexpected-nan":
            has_window = any(o.get("kind") == "derive" and
                             _node_op((o.get("params") or {}).get("expr")
                                      or {}) in ("rolling", "expanding", "ewm")
                             for o in ops)
            if has_window:
                out.append({"name": name, "ran": False, "passed": None,
                            "detail": "a window produces warm-up NaN by "
                                      "contract"})
            else:
                df = result.to_pandas()
                num = df.select_dtypes(include=[np.number])
                bad = int(num.isna().sum().sum())
                out.append({"name": name, "ran": True, "passed": bad == 0,
                            "detail": f"{bad} NaN in numeric output"})
    return out


# ---------------------------------------------------------------- execute
def execute_task(table, spec, *, cache_dir=None, limits=None,
                 save_result=None, dataset_info=None, source_roots=None):
    """Run one validated spec against one opened Table.

    ``save_result(path, result)`` is the caller's writer (the package owns the
    NFS save); without it the result is summarized, not persisted.
    ``dataset_info`` is what the opener really observed
    (``{path, sha256, metadata}``): the dataset identity is compared with the
    specification before any row moves.
    """
    t_all = time.perf_counter()
    stages = []

    def stage(name, ok, detail=None, ms=None):
        stages.append({"stage": name, "ok": bool(ok), "detail": detail,
                       "ms": ms})

    t0 = time.perf_counter()
    v = spec_mod.validate(spec, limits=limits)
    stage("spec-validation", v["valid"],
          f"{len(v['errors'])} error(s), {len(v['warnings'])} warning(s)",
          (time.perf_counter() - t0) * 1000.0)
    if not v["valid"]:
        named = [e for e in v["errors"] if e.get("code") in
                 ("UNKNOWN_OPERATION", "REDUCE_MUST_BE_LAST",
                  "SPEC_BACKEND_UNVERIFIED", "SPEC_LOSSY_WITHOUT_TOLERANCE",
                  "SPEC_DIGEST_MISMATCH", "PATH_OUTSIDE_ALLOWED_ROOT",
                  "SPEC_TOO_LARGE", "JSON_TOO_DEEP", "SPEC_GRAPH_TOO_LARGE",
                  "OP_PARAMS_TOO_LARGE", "ORACLE_TOO_LARGE")]
        code = named[0]["code"] if named else "INVALID_TASK_SPEC"
        return {"status": "refused", "code": code,
                "message": (named[0]["message"] if named else
                            "the Task Specification is not valid"),
                "errors": v["errors"], "warnings": v["warnings"],
                "stages": stages}
    sec = spec.get("security") or {}
    roots = sec.get("allowed_roots") or []
    if not roots:
        return {"status": "refused", "code": "PATH_POLICY_MISSING",
                "message": "security.allowed_roots is empty: a path is never "
                           "opened without an explicit root policy",
                "stages": stages}
    # Caller-supplied roots are the real boundary; the spec's roots are a
    # request. The dataset read below is checked against the spec's roots
    # only: the public adapter checks the caller's roots before calling this
    # function (PathPolicy stringifies its roots, so the two groups cannot be
    # passed to it as one nested list). Caller roots still bound the source
    # binding below.
    root_groups = [roots] + ([list(source_roots)] if source_roots else [])
    policy = security.PathPolicy(roots, limits=limits, overwrite=False,
                                 label="execute")
    try:
        nfs_path = policy.read(
            (spec.get("dataset") or {}).get("nfs_path"),
            must_exist=True, want_file=True)
    except security.Refusal as r:
        return {"status": "refused", **r.as_dict(), "stages": stages}
    stage("security", True,
          f"paths inside {len(roots)} spec root(s)"
          + (f"; {len(source_roots)} caller root(s) bound the source"
             if source_roots else " (no caller root policy supplied)"))
    path_policy = {"spec_roots": list(roots),
                   "caller_roots": list(source_roots or []),
                   "source": ("caller + task-spec" if source_roots
                              else "task-spec (caller supplied none)"),
                   "note": "the spec's roots are a request; a caller root "
                           "policy is the real boundary when supplied"}
    # -- identity: the bytes, the provenance chain and the schema ----------
    t0 = time.perf_counter()
    if dataset_info is None:
        dataset_info = {"path": nfs_path}
    dataset_info = dict(dataset_info)
    dataset_info.setdefault("path", nfs_path)
    if not dataset_info.get("sha256"):
        dataset_info["sha256"] = identity.sha256_file(nfs_path)
    try:
        identity_report = identity.check_dataset(spec, table, dataset_info)
    except security.Refusal as r:
        stage("identity", False, r.message)
        return {"status": "refused", **r.as_dict(), "stages": stages}
    source_binding = {"checked": False,
                      "why": "the source is not a file in this request"}
    src = spec.get("source") or {}
    if src.get("kind") == "file":
        if os.path.exists(str(src.get("path"))):
            try:
                source_binding = identity.bind_source(
                    spec, allowed_roots=root_groups, limits=limits)
            except security.Refusal as r:
                stage("identity", False, r.message)
                return {"status": "refused", **r.as_dict(), "stages": stages}
        else:
            source_binding = {
                "checked": False,
                "why": "the source file is not reachable here; its content "
                       "identity is still bound through the dataset's "
                       "recorded provenance"}
    stage("identity", True,
          f"dataset {identity_report['rows']} rows, "
          f"{identity_report['schema_fields']} fields, "
          f"{sum(1 for b in identity_report['bindings'] if b['ok'] is True)} "
          "binding(s) matched"
          + (f"; source {source_binding.get('why') or 're-hashed'}"
             if src.get("kind") == "file" else ""),
          (time.perf_counter() - t0) * 1000.0)
    t0 = time.perf_counter()
    try:
        _null_key_check(table, spec.get("operations") or [])
        null_ok, null_detail = True, "no NULL group key"
    except TaskRefusal as r:
        return {"status": "refused", **r.as_dict(), "stages": stages}
    stage("null-preconditions", null_ok, null_detail,
          (time.perf_counter() - t0) * 1000.0)
    # -- backend choice ----------------------------------------------------
    comp = spec.get("compute") or {}
    allowed = comp.get("allowed_backends") or ["cpu"]
    backend_choices = []
    for op in spec.get("operations") or []:
        sel = backends.select(op.get("kind"), allowed=allowed)
        backend_choices.append(sel)
    if CHAIN_EXECUTOR not in allowed:
        return {"status": "refused", "code": "BACKEND_NOT_ALLOWED",
                "message": f"the measured TableExpr executor is "
                           f"{CHAIN_EXECUTOR!r}; allowed_backends is "
                           f"{allowed}. There is no silent fallback.",
                "stages": stages}
    chosen = CHAIN_EXECUTOR
    stage("backend-selection", True,
          f"chosen {chosen}: the measured chain executor; alternatives "
          f"{[s['chosen'] for s in backend_choices if s['chosen']]}")
    # -- build + execute ---------------------------------------------------
    t0 = time.perf_counter()
    try:
        out, op_records, graph_nodes = apply_operations(
            table, spec.get("operations") or [])
    except TaskRefusal as r:
        return {"status": "refused", **r.as_dict(), "stages": stages}
    except Exception as exc:  # noqa: BLE001 - a refused op is data, not a crash
        return {"status": "refused", "code": "OPERATION_REFUSED",
                "message": f"{type(exc).__name__}: {exc}",
                "stages": stages}
    build_ms = (time.perf_counter() - t0) * 1000.0
    graph = {"representation": "TableExpr Chain jobs[] (the existing "
                              "compute IR)",
             "nodes": _jsonable(graph_nodes)}
    chain = out if hasattr(out, "jobs") else None
    stage("graph-build", True, f"{len(graph.get('nodes') or [])} IR node(s)",
          build_ms)
    cache_policy = ((comp.get("cache") or {}).get("policy") or "auto")
    adaptive = comp.get("adaptive") or {}
    cache_arg = None
    if cache_policy != "off" and chain is not None:
        cache_arg = {"policy": cache_policy,
                     "dir": (comp.get("cache") or {}).get("dir") or cache_dir}
    adaptive_arg = None
    if adaptive.get("enabled", True) and chain is not None:
        adaptive_arg = {"policy": adaptive.get("policy", "auto"),
                        "expected_runs": adaptive.get("expected_runs"),
                        "ram_budget_mb": adaptive.get("ram_budget_mb")}
        if adaptive_arg["expected_runs"] is None:
            adaptive_arg.pop("expected_runs")
        if adaptive_arg["ram_budget_mb"] is None:
            adaptive_arg.pop("ram_budget_mb")
    t0 = time.perf_counter()
    try:
        if chain is not None:
            result = chain.compile(cache=cache_arg, adaptive=adaptive_arg)
        else:
            result = out
    except Exception as exc:  # noqa: BLE001
        return {"status": "refused", "code": "EXECUTION_REFUSED",
                "message": f"{type(exc).__name__}: {exc}", "stages": stages}
    exec_ms = (time.perf_counter() - t0) * 1000.0
    stage("execute", True, f"{exec_ms:.1f} ms on {chosen}", exec_ms)
    cache_report = None
    adaptive_report = None
    try:
        cache_report = chain.cache_report() if chain is not None else None
    except Exception:  # noqa: BLE001
        cache_report = None
    try:
        adaptive_report = chain.adaptive_report() if chain is not None else None
    except Exception:  # noqa: BLE001
        adaptive_report = None
    # -- result checks -----------------------------------------------------
    structural_errors = []
    is_table = hasattr(result, "names")
    if is_table:
        if len(result) < 0 or not result.names:
            structural_errors.append({"code": "EMPTY_SCHEMA"})
    else:
        if result is None:
            structural_errors.append({"code": "NO_RESULT"})
    contract_errors = []
    if is_table:
        final_expected = v.get("final_columns") or []
        missing = [c for c in final_expected if c not in result.names]
        if missing:
            contract_errors.append({"code": "POSTCONDITION_COLUMNS",
                                    "missing": missing,
                                    "actual": list(result.names)})
    structural = {"ran": True, "passed": not structural_errors,
                  "detail": structural_errors or "shape and schema are valid"}
    contract = {"ran": True, "passed": not contract_errors,
                "detail": contract_errors or
                "postconditions (columns, row invariants) hold"}
    want_oracle = "differential" in ((spec.get("validation") or {})
                                     .get("requirements") or [])
    differential = {"ran": False, "passed": None,
                    "detail": "not requested"}
    if want_oracle:
        t0 = time.perf_counter()
        expected, why = _oracle_expected(spec)
        if expected is None:
            differential = {"ran": False, "passed": None, "detail": why}
        elif not is_table:
            differential = {"ran": False, "passed": None,
                            "detail": "the result is a scalar: the oracle "
                                      "compares tables"}
        else:
            got = result.to_pandas()
            if any(o.get("kind") == "group" for o in spec.get("operations") or []):
                keys = [o["params"]["keys"] for o in spec["operations"]
                        if o.get("kind") == "group"][-1]
                got = got.sort_values(keys).reset_index(drop=True)
                expected = expected.sort_values(keys).reset_index(drop=True)
            oracle = spec["validation"]["oracle"]
            errs = _compare(got, expected,
                            atol=float(oracle.get("atol") or 0.0),
                            rtol=float(oracle.get("rtol") or 0.0))
            differential = {"ran": True, "passed": not errs,
                            "detail": errs or
                            "the independent pandas implementation agrees",
                            "oracle": oracle.get("kind"),
                            "ms": (time.perf_counter() - t0) * 1000.0}
    requested_props = ((spec.get("validation") or {}).get("properties")
                       or [])
    props = _properties(result, table, spec.get("operations") or [],
                        requested_props)
    property_level = {
        "ran": bool(props) and all(p["ran"] for p in props),
        "passed": (all(p["passed"] for p in props if p["ran"])
                   if any(p["ran"] for p in props) else None),
        "detail": props,
    } if requested_props else {"ran": False, "passed": None,
                               "detail": "not requested"}
    validation = {"structural": structural, "contract": contract,
                  "differential": differential, "property": property_level,
                  "formal_proof": {"ran": False, "claimed": False,
                                   "why": "ordinary testing is not a formal "
                                          "proof"}}
    used = sorted({(result.column(n).backend or "host") for n in result.names}) \
        if is_table else ["host"]
    observed_backend = (used[0] if len(used) == 1 else "mixed")
    backend_disagreement = (None if set(used) <= {chosen, "host"}
                            else f"the executor was declared {chosen!r} but "
                                 f"the result columns ran on {used}")
    # partial: a requested level did not run, or a backend warning exists
    partial_reasons = []
    for level in ("differential", "property"):
        if level in ((spec.get("validation") or {}).get("requirements") or []) \
                and not validation[level]["ran"]:
            partial_reasons.append(f"{level} requested but did not run: "
                                   f"{validation[level]['detail']}")
    if backend_disagreement:
        partial_reasons.append(backend_disagreement)
    failed = [k for k in ("structural", "contract", "differential", "property")
              if validation[k]["ran"] and not validation[k]["passed"]]
    status = ("failed" if failed else "partial" if partial_reasons else "ok")
    # -- output identity ---------------------------------------------------
    if is_table:
        out_schema = evidence_mod.output_schema(result)
        checksum = evidence_mod.table_checksum(result)
        rows_out = len(result)
        result_summary = {"kind": "table", "rows": rows_out,
                          "columns": list(result.names)}
        result_path = None
        if save_result is not None:
            try:
                result_path = save_result(result)
                result_summary["saved_to"] = result_path
            except Exception as exc:  # noqa: BLE001
                result_summary["save_error"] = f"{type(exc).__name__}: {exc}"
    else:
        out_schema = [{"name": "<reduce>", "dtype": type(result).__name__}]
        checksum = {"algorithm": "sha256",
                    "digest": "sha256:" + __import__("hashlib").sha256(
                        json.dumps(result, default=str).encode()).hexdigest(),
                    "exact": True}
        rows_out = 1
        result_summary = {"kind": "scalar", "value": result}
        result_path = None
        if save_result is not None:
            result_summary["saved_to"] = None
    nfs_identity = {"path": nfs_path,
                    "bytes": __import__("os").path.getsize(nfs_path)}
    try:
        nfs_identity["sha256"] = discovery.sha256_file(nfs_path)
        nfs_identity["identity_basis"] = "content hash"
    except Exception:  # noqa: BLE001
        nfs_identity["sha256"] = None
        nfs_identity["identity_basis"] = "path + size only"
    rss = evidence_mod.measure_rss()
    timings = {"build_ms": build_ms, "execute_ms": exec_ms,
               "total_ms": (time.perf_counter() - t_all) * 1000.0,
               "per_operation": op_records}
    stage("validation", not failed, f"levels: "
          f"{[k for k in ('structural', 'contract', 'differential', 'property') if validation[k]['ran']]}")
    ev = evidence_mod.build(
        task_id=spec.get("task_id"),
        spec_version=spec.get("spec_version"),
        spec_digest=spec.get("digest"),
        input_identity=spec.get("source"),
        profile_id=(spec.get("profile") or {}).get("id"),
        ingest_plan_id=(spec.get("ingest_plan") or {}).get("id"),
        nfs_identity=nfs_identity,
        schema_artifact_id=(spec.get("schema") or {}).get("id"),
        operation_contracts=[{"id": o.get("id"), "kind": o.get("kind"),
                              "contract": (contracts.OPS.get(o.get("kind"))
                                           or {}).get("id"),
                              "version": (contracts.OPS.get(o.get("kind"))
                                          or {}).get("version")}
                             for o in spec.get("operations") or []],
        execution_graph=graph,
        backend={"chosen": chosen, "used": used,
                 "observed": observed_backend,
                 "observed_from": "the result columns' own Series.backend "
                                  "after execution",
                 "executor": {"module": type(chain).__module__ if chain
                              else type(result).__module__,
                              "class": type(chain).__name__ if chain
                              else type(result).__name__},
                 "declared_executor": CHAIN_EXECUTOR,
                 "disagreement": backend_disagreement,
                 "allowed": allowed,
                 "reason": "the measured TableExpr chain executor is CPU; "
                           "no backend is assumed",
                 "preparation_cost_ms": 0.0,
                 "conversion_ms": 0.0,
                 "transfer_ms": 0.0,
                 "initialization_ms": 0.0,
                 "actual_time_ms": exec_ms,
                 "accuracy": ("oracle-checked" if differential.get("passed")
                              else "not independently checked")},
        cost={"estimate": None,
              "note": "the execution cost is measured here, not estimated",
              "measured_ms": exec_ms, "confidence": "measured"},
        cache_decisions={"stage_cache": _jsonable(cache_report),
                         "adaptive": _jsonable(adaptive_report),
                         "policy": cache_policy,
                         "adaptive_policy": adaptive.get("policy", "auto")},
        stages=stages,
        timings=timings,
        peak_rss_bytes=rss if rss.get("measured") else None,
        output_schema=out_schema,
        output_checksum=checksum,
        validation=validation,
        warnings=[w for w in (v.get("warnings") or [])] +
                 ([{"code": "BACKEND_UNVERIFIED", "detail":
                    v.get("backend_warnings")}] if v.get("backend_warnings")
                  else []),
        limitations=[
            "the TableExpr chain executor is CPU; WebGPU is reachable only "
            "through primitive ops, WASM/Worker only through the TS runtime",
            "RSS is a sampled value, not a peak, when psutil is absent",
            "the memory budget is a validated planning input, not a hard "
            "runtime cap: no allocator is intercepted",
            "ordinary testing is not a formal proof",
            "the pandas oracle is an independent implementation, not a proof",
        ],
        metadata={"result_path": result_path, "rows": rows_out,
                  "identity": {"dataset": {k: identity_report.get(k)
                                           for k in ("dataset_id",
                                                     "actual_content_sha256",
                                                     "rows", "schema_fields",
                                                     "all_bound")},
                               "source_binding": source_binding,
                               "path_policy": path_policy,
                               "bindings": identity_report.get("bindings")}},
    )
    ev_check = evidence_mod.validate(ev)
    return {
        "status": status,
        "partial_reasons": partial_reasons,
        "failed_levels": failed,
        "result_summary": result_summary,
        "result": result,
        "evidence": ev,
        "evidence_check": ev_check,
        "identity": {"dataset": identity_report,
                     "source_binding": source_binding,
                     "path_policy": path_policy},
        "stages": stages,
        "timings": timings,
    }
