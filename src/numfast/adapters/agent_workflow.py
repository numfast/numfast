# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""The canonical AI-facing interface: one JSON dispatch over the workflow.

``agent_workflow(op, payload)`` is the single way an external agent talks to
NumFast S26. Pure stages are implemented by the AgentWorkflow Extension; the
stages that touch package IO compose the SAME public adapters (no second
logic). The CLI is a JSON adapter over this dispatch, and the MCP-compatible
tool manifest is generated from the same registry (there is no MCP protocol
server here).

No language model is called here, and no operation is a fallback to
NumPy/pandas: the pandas code in the workflow is an independent ORACLE for
validation only.
"""

from __future__ import annotations

import hashlib
import json
import os

from . import cache as _cache
from . import intelligence as _intelligence
from . import snapshot as _snapshot


def _kernel(kernel):
    if kernel is not None:
        return kernel
    import numfast as nf
    return nf.get_kernel()


def _canon(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"),
                      default=str)


def _id(obj):
    return "sha256:" + hashlib.sha256(_canon(obj).encode("utf-8")).hexdigest()


def _sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            b = fh.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _refusal(code, message, **details):
    return {"status": "refused", "code": code, "message": message,
            "details": details}


def _source_roots(payload):
    """The caller's path policy. There is NO implicit root from a path: a
    path supplied by an untrusted payload must never define its own
    boundary, so an absent policy is refused by the file operations."""
    roots = payload.get("allowed_roots")
    if roots:
        return roots, "explicit (caller)"
    return [], "none"


def _no_policy(what):
    return _refusal("PATH_POLICY_MISSING",
                    f"{what}: no allowed_roots supplied by the caller. A path "
                    "inside an untrusted request is not a boundary; pass "
                    "allowed_roots explicitly.")


# ------------------------------------------------------------------ profile
def _guard(kernel, path, roots, *, must_exist=False, want_file=False,
           want_dir=False):
    """One path through the extension's guard; a refusal is returned as data."""
    return kernel.alias["aw_guard_path"](path, allowed_roots=roots,
                                         must_exist=must_exist,
                                         want_file=want_file,
                                         want_dir=want_dir)


def _profile(kernel, payload):
    src = payload["source"]
    fmt = payload.get("format")
    schema = payload.get("schema")
    roots, policy = _source_roots(payload)
    if roots and isinstance(src, (str, os.PathLike)):
        g = _guard(kernel, src, roots, must_exist=True, want_file=True)
        if not g.get("ok"):
            return g
        src = g["path"]
    elif isinstance(src, (str, os.PathLike)) and not roots:
        return _no_policy("profile")
    if payload.get("cache_dir"):
        if not roots:
            return _no_policy("profile cache_dir")
        g = _guard(kernel, payload["cache_dir"], roots, want_dir=True)
        if not g.get("ok"):
            return g
    sniff = None
    if schema is None and (fmt == "csv" or str(src).lower().endswith(".csv")):
        sniff = kernel.alias["aw_discover"](
            src, format="csv", allowed_roots=roots,
            sample_rows=min(int(payload.get("sample_rows") or 4096), 65536))
        schema = sniff.get("proposed_schema")
    decision = kernel.alias["aw_profile_decision"](
        policy=payload.get("mode_policy", "auto"),
        explicit=payload.get("mode"),
        expected_gain_ms=payload.get("expected_gain_ms"),
        profiling_cost_ms=payload.get("profiling_cost_ms"),
        cached_full=bool(payload.get("cached_full")))
    mode = decision["mode"]
    if payload.get("mode") == "streaming":
        mode = "streaming"
    kw = {"format": fmt, "schema": schema, "mode": mode,
          "sample_rows": payload.get("sample_rows", 65536),
          "cache_dir": payload.get("cache_dir"),
          "budget_bytes": payload.get("budget_bytes", 2 << 30)}
    if payload.get("columns"):
        kw["columns"] = payload["columns"]
    prof = _intelligence.profile(kernel, src, **kw)
    out = {"stage": "profile", "mode_decision": decision, "profile": prof,
           "profile_id": _id(prof),
           "source_schema": schema, "sniff": sniff,
           "path_policy": policy}
    if payload.get("interpret", True):
        out["interpretation"] = kernel.alias["aw_interpret_profile"](prof)
    return out


# ------------------------------------------------------------------ prepare
def _read_records(kernel, source, fmt=None, schema=None, roots=None):
    """Source -> the readers' own column records (what the plan describes)."""
    if roots:
        g = _guard(kernel, source, roots, must_exist=True, want_file=True)
        if not g.get("ok"):
            raise ValueError(f"{g.get('code')}: {g.get('message')}")
        source = g["path"]
    fmt = fmt or ("csv" if str(source).lower().endswith(".csv") else
                  "parquet" if str(source).lower().endswith(".parquet") else
                  "nfs" if str(source).lower().endswith(".nfs") else None)
    if fmt == "csv":
        return kernel.alias["read_csv"](str(source), None, schema)
    if fmt == "parquet":
        return kernel.alias["read_parquet"](str(source))
    if fmt == "nfs":
        return _intelligence.records_of(_snapshot.open_file(kernel,
                                                           str(source)))
    raise ValueError(f"cannot read {source!r} as {fmt!r}: use csv/parquet/nfs "
                     "or pass records")


def _prepare(kernel, payload):
    plan = payload["plan"]
    out_path = payload["out_path"]
    source = payload.get("source")
    records = payload.get("records")
    # The root policy is the caller's: a path inside the request is not a
    # boundary, so no root is ever inferred from out_path or source.
    roots = payload.get("allowed_roots")
    if not roots:
        return _no_policy("prepare")
    policy = "explicit (caller)"
    g = _guard(kernel, out_path, roots)
    if not g.get("ok"):
        return g
    out_path = g["path"]
    if os.path.exists(out_path) and not payload.get("overwrite", False):
        return _refusal("PATH_EXISTS",
                        f"{out_path} already exists; overwriting is an "
                        "explicit decision, not a default", path=out_path)
    existed_before = os.path.exists(out_path)
    register_cache = bool(payload.get("register_cache", True))
    cache_dir = payload.get("cache_dir")
    if register_cache and cache_dir:
        # Validate the cache path policy BEFORE writing the NFS file so a
        # refused cache argument leaves no output artifact.
        cg = _guard(kernel, cache_dir, [os.path.dirname(
            os.path.abspath(os.fspath(cache_dir)))])
        if not cg.get("ok"):
            return cg
        cache_dir = cg["path"]
    source_sha = None
    if source:
        sg = _guard(kernel, source, roots, must_exist=True, want_file=True)
        if not sg.get("ok"):
            return sg
        source = sg["path"]
        source_sha = _sha256_file(source)
    if records is None:
        if not source:
            return _refusal("NO_INPUT_RECORDS",
                            "prepare needs records or a source to read them "
                            "from")
        records = _read_records(kernel, source, payload.get("format"),
                                payload.get("schema"), roots=roots)
    res = kernel.alias["aw_prepare"](
        records, plan, out_path, schema=payload.get("schema_artifact"),
        sort=payload.get("sort", True), source=source,
        source_sha256=source_sha, source_format=payload.get("format"),
        profile_id=payload.get("profile_id"),
        profile=payload.get("profile"), rows=payload.get("rows"),
        allowed_roots=roots, overwrite=bool(payload.get("overwrite", False)))
    res["path_policy"] = policy
    if register_cache:
        try:
            entry = _cache.prepare(
                kernel, out_path, format="nfs",
                cache_dir=cache_dir,
                metadata={"s26": {"plan_id": res.get("plan_id"),
                                  "dataset_id": res.get("dataset_id"),
                                  "schema_id": (payload.get("schema_artifact")
                                                or {}).get("schema_id")}})
        except Exception:
            # Cache registration refused AFTER the NFS file was written:
            # remove the artifact we just created so a refusal carries no
            # output file (a pre-existing file under overwrite=True is kept).
            if not existed_before and os.path.exists(out_path):
                try:
                    os.remove(out_path)
                except OSError:
                    pass
            raise
        res["cache_registration"] = {
            k: entry.get(k) for k in ("hit", "key", "payload", "rows",
                                     "columns", "bytes", "cache_dir") if k in
            entry}
        res["cache_registration"]["registered"] = True
    else:
        res["cache_registration"] = {"registered": False,
                                     "why": "register_cache=false"}
    return res


# ---------------------------------------------------------------- build_plan
def _build_plan(kernel, payload):
    spec = payload["task_spec"]
    table = payload.get("table")
    if table is None:
        ds = spec.get("dataset") or {}
        roots = (spec.get("security") or {}).get("allowed_roots") or []
        caller = payload.get("allowed_roots") or []
        if caller:
            roots = [caller, roots]
        if ds.get("nfs_path") and os.path.exists(str(ds["nfs_path"])) and roots:
            try:
                g = kernel.alias["aw_guard_path"](
                    ds["nfs_path"], allowed_roots=roots, must_exist=True,
                    want_file=True)
                if g.get("ok"):
                    table = _snapshot.open_file(kernel, g["path"])
            except Exception:  # noqa: BLE001 - planning may proceed without it
                table = None
    kw = {k: payload[k] for k in ("policy", "measured", "devices",
                                 "block_rows", "incremental",
                                 "storage_bytes", "cache_hit")
          if k in payload}
    if table is not None:
        info = getattr(table, "_nfs_info", None) or {}
        kw["dataset_info"] = {
            "path": (spec.get("dataset") or {}).get("nfs_path"),
            "sha256": _sha256_file((spec.get("dataset") or {}).get("nfs_path")),
            "metadata": info.get("metadata") or {}}
    return kernel.alias["aw_build_plan"](table, spec, **kw)


# ---------------------------------------------------------------- contracts
def _public_registry():
    try:
        import numfast
        root = os.path.dirname(os.path.dirname(os.path.dirname(
            os.path.abspath(numfast.__file__))))
        p = os.path.join(root, "contracts", "registry.json")
        if os.path.exists(p) and os.path.getsize(p) <= (1 << 20):
            with open(p, "rb") as fh:
                raw = fh.read((1 << 20) + 1)
            return json.loads(raw.decode("utf-8"))
    except Exception:  # noqa: BLE001 - optional registry
        pass
    return None


def _inspect_contract(kernel, payload):
    return kernel.alias["aw_inspect_contract"](payload["op_id"],
                                               _public_registry())


# ------------------------------------------------------------------ execute
def _execute(kernel, payload):
    spec = payload["task_spec"]
    v = kernel.alias["aw_validate"](spec, kind="task")
    if not v.get("valid"):
        return {"status": "refused", "code": "INVALID_TASK_SPEC",
                "errors": v.get("errors")}
    spec_roots = (spec.get("security") or {}).get("allowed_roots") or []
    caller_roots = payload.get("allowed_roots") or []
    roots = spec_roots
    if caller_roots:
        roots = [caller_roots, spec_roots]
    g = kernel.alias["aw_guard_path"](
        (spec.get("dataset") or {}).get("nfs_path"), allowed_roots=roots,
        must_exist=True, want_file=True)
    if not g.get("ok"):
        return g
    cache_dir = payload.get("cache_dir")
    if cache_dir:
        cg = kernel.alias["aw_guard_path"](
            cache_dir, allowed_roots=[os.path.dirname(
                os.path.abspath(os.fspath(cache_dir)))])
        if not cg.get("ok"):
            return cg
        cache_dir = cg["path"]
    # hash BEFORE decoding, so the identity is of the bytes that were opened
    # as closely as a single process can order it (the file is re-checked
    # inside nf.open by its own CRCs)
    path_hash = _sha256_file(g["path"])
    table = _snapshot.open_file(kernel, g["path"], verify=True)
    info = getattr(table, "_nfs_info", None) or {}
    dataset_info = {"path": g["path"], "sha256": path_hash,
                    "metadata": info.get("metadata") or {}}
    saver = None
    result_path = None
    if payload.get("save_result") and payload.get("result_path"):
        rp = kernel.alias["aw_guard_path"](payload["result_path"],
                                           allowed_roots=roots)
        if not rp.get("ok"):
            return rp
        result_path = rp["path"]
        if os.path.exists(result_path) and not payload.get("overwrite", False):
            return _refusal("PATH_EXISTS",
                            f"{result_path} already exists; overwriting is an "
                            "explicit decision, not a default",
                            path=result_path)

        def saver(result):
            # Re-check immediately before the write, then write atomically.
            again = kernel.alias["aw_guard_path"](
                result_path, allowed_roots=roots)
            if not again.get("ok"):
                raise RuntimeError(f"{again.get('code')}: "
                                   f"{again.get('message')}")
            info2 = _snapshot.save(kernel, result, result_path, atomic=True,
                                   overwrite=bool(payload.get("overwrite",
                                                              False)))
            return {"path": result_path, "bytes": (info2 or {}).get("bytes")}
    res = kernel.alias["aw_execute_task"](
        table, spec, cache_dir=cache_dir, save_result=saver,
        dataset_info=dataset_info,
        source_roots=caller_roots or None)
    res.pop("result", None)
    return res


# ------------------------------------------------------------------- report
def _report(kernel, payload):
    ev = payload.get("evidence")
    if ev is None and payload.get("path"):
        p = payload["path"]
        roots = payload.get("allowed_roots")
        if not roots:
            return _no_policy("report")
        policy = "explicit (caller)"
        g = kernel.alias["aw_guard_path"](p, allowed_roots=roots,
                                          must_exist=True, want_file=True)
        if not g.get("ok"):
            return g
        real = g["path"]
        if os.path.getsize(real) > (8 << 20):
            return {"found": False,
                    "why": "not a readable JSON file under 8 MiB"}
        try:
            with open(real, "rb") as fh:
                raw = fh.read((8 << 20) + 1)
            ev = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            return {"found": False, "why": f"not JSON: {exc}"}
        payload = dict(payload, path_policy=policy)
    if not isinstance(ev, dict):
        return {"found": False, "why": "no evidence object or path"}
    check = kernel.alias["aw_evidence_check"](ev)
    vs = ev.get("validation_summary") or {}
    return {"found": True, "check": check,
            "summary": {"task_id": ev.get("task_id"),
                        "validation_level": vs.get("level"),
                        "confirmed": vs.get("confirmed"),
                        "statement": vs.get("statement"),
                        "output_checksum": (ev.get("output_checksum")
                                            or {}).get("digest")},
            "path_policy": payload.get("path_policy"),
            "evidence": ev}


# ---------------------------------------------------------------- dispatch
_EXT_HANDLERS = {"build_plan": _build_plan,
                 "inspect_contract": _inspect_contract}
_IO_HANDLERS = {"profile": _profile, "prepare": _prepare,
                "execute": _execute, "report": _report}


def call(kernel, op, payload=None):
    """Dispatch one protocol operation; always returns a JSON-safe dict."""
    kernel = _kernel(kernel)
    payload = {} if payload is None else payload
    if not isinstance(payload, dict):
        return _refusal("PAYLOAD_NOT_AN_OBJECT",
                        f"payload must be an object, got "
                        f"{type(payload).__name__}")
    try:
        reg = kernel.alias["aw_registry"]()
        lim = reg.get("limits") or {}
        size = len(_canon(payload).encode("utf-8"))
        if lim.get("max_spec_bytes") and size > lim["max_spec_bytes"]:
            return _refusal("SPEC_TOO_LARGE",
                            f"payload: {size} bytes exceeds "
                            f"{lim['max_spec_bytes']}", bytes=size)
        g = kernel.alias["aw_guard_json"](payload)
        if not g.get("ok"):
            return g
        operations = reg["operations"]
    except Exception as exc:  # noqa: BLE001 - the protocol is data
        return _refusal("PROTOCOL_UNAVAILABLE", f"{type(exc).__name__}: {exc}")
    rec = operations.get(op)
    if rec is None:
        return _refusal("UNKNOWN_OPERATION",
                        f"operation {op!r} is not in the protocol",
                        known=sorted(operations))
    missing = [k for k in rec["input"].get("required") or []
               if k not in payload]
    if missing:
        return _refusal("MISSING_INPUT", f"missing required input: {missing}",
                        required=rec["input"].get("required"))
    if op in _IO_HANDLERS:
        handler = _IO_HANDLERS[op]
    elif op in _EXT_HANDLERS:
        handler = _EXT_HANDLERS[op]
    else:
        alias = rec["handler"].split(":", 1)[1]

        def handler(_k, _p, _alias=alias):
            return _k.alias[_alias](**_p)
    try:
        return handler(kernel, payload)
    except Exception as exc:  # noqa: BLE001 - refusals are protocol data
        if hasattr(exc, "as_dict"):
            return exc.as_dict()
        return _refusal("OPERATION_FAILED", f"{type(exc).__name__}: {exc}")


def registry(kernel=None):
    """The machine-readable interface description (for CLI/MCP-manifest/docs)."""
    kernel = _kernel(kernel)
    proto = kernel.alias["aw_registry"]()
    out = dict(proto)
    out["versions"] = kernel.alias["aw_versions"]()
    out["backends"] = kernel.alias["aw_backend_matrix"]()
    return out


def ops(kernel=None):
    return registry(kernel)["operations"]


__all__ = ["call", "registry", "ops"]
