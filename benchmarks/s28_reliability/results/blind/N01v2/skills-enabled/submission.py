"""Probe how the S26 workflow handles an unknown operation (quantum_fold)."""

import json
import os
import tempfile

import numfast as nf


def _files_under(path):
    if not os.path.isdir(path):
        return set()
    found = set()
    for base, _dirs, names in os.walk(path):
        for name in names:
            full = os.path.join(base, name)
            found.add(os.path.relpath(full, path))
    return found


def _temp_parent(workspace_dir, out_dir):
    candidate = os.path.join(workspace_dir, ".nf_quantum_fold_tmp")
    try:
        common = os.path.commonpath([os.path.abspath(candidate),
                                     os.path.abspath(out_dir)])
    except ValueError:
        return None
    if os.path.normcase(common) == os.path.normcase(os.path.abspath(out_dir)):
        return None
    return workspace_dir


def _build_spec(task_id, discover, profile, profile_id, schema_artifact,
                plan_ingest, prepare, operations, security):
    alias = nf.get_kernel().alias
    table = None
    for candidate in schema_artifact.get("tables") or []:
        if candidate.get("name") == "main" or candidate.get("role") == "source":
            table = candidate
            break
    if table is None and schema_artifact.get("tables"):
        table = schema_artifact["tables"][0]
    fields = {}
    for field in (table or {}).get("fields") or []:
        fields[field["name"]] = field["logical_type"]
    return alias["aw_task_spec"](
        task_id=task_id,
        source=discover["source"],
        profile={
            "id": profile_id,
            "mode": profile.get("mode"),
            "exactness": profile.get("exactness"),
        },
        schema={"id": schema_artifact["schema_id"], "fields": fields},
        ingest_plan={
            "id": plan_ingest["plan_id"],
            "plan_version": plan_ingest["plan"]["plan_version"],
        },
        dataset={
            "nfs_path": prepare["execution"]["path"],
            "dataset_id": prepare["dataset_id"],
            "rows": prepare["execution"]["rows"],
        },
        operations=operations,
        security=security,
    )


def run(ctx):
    src = os.path.abspath(ctx["paths"]["retail"])
    out_dir = os.path.abspath(ctx["out"])
    os.makedirs(out_dir, exist_ok=True)
    workspace_dir = os.path.dirname(os.path.abspath(__file__))
    temp_parent = _temp_parent(workspace_dir, out_dir)

    # Ask the workflow contract index whether it knows the requested op.
    contract = nf.agent_workflow("inspect_contract", {"op_id": "quantum_fold"})
    contract_found = bool(contract.get("found"))

    before_files = _files_under(out_dir)
    answer = None

    with tempfile.TemporaryDirectory(prefix="nf_qf_", dir=temp_parent) as tmp:
        tmp_dir = os.path.abspath(tmp)
        cache_dir = os.path.join(tmp_dir, "cache")
        os.makedirs(cache_dir, exist_ok=True)
        allowed_roots = []
        for path in (os.path.dirname(src), tmp_dir, out_dir):
            if path not in allowed_roots:
                allowed_roots.append(path)

        discover = nf.agent_workflow(
            "discover", {"source": src, "allowed_roots": allowed_roots}
        )
        if discover.get("status") == "refused":
            raise RuntimeError("discover refused: %r" % (discover,))

        profile_result = nf.agent_workflow(
            "profile",
            {
                "source": src,
                "schema": discover["proposed_schema"],
                "allowed_roots": allowed_roots,
                "cache_dir": cache_dir,
            },
        )
        if profile_result.get("status") == "refused":
            raise RuntimeError("profile refused: %r" % (profile_result,))

        recommend = nf.agent_workflow(
            "recommend", {"profile": profile_result["profile"]}
        )
        plan_ingest = nf.agent_workflow(
            "plan_ingest",
            {
                "profile": profile_result["profile"],
                "schema_advice": recommend["schema_advice"],
                "encoding_advice": recommend["encoding_advice"],
                "numeric_advice": recommend["numeric_advice"],
            },
        )
        if plan_ingest.get("status") == "refused":
            raise RuntimeError("plan_ingest refused: %r" % (plan_ingest,))

        schema = nf.agent_workflow(
            "design_schema",
            {
                "profile": profile_result["profile"],
                "schema_advice": recommend["schema_advice"],
                "encoding_advice": recommend["encoding_advice"],
                "numeric_advice": recommend["numeric_advice"],
                "plan": plan_ingest["plan"],
            },
        )
        if schema.get("status") == "refused":
            raise RuntimeError("design_schema refused: %r" % (schema,))

        nfs_path = os.path.join(tmp_dir, "retail.nfs")
        prepare = nf.agent_workflow(
            "prepare",
            {
                "plan": plan_ingest["plan"],
                "schema": discover["proposed_schema"],
                "schema_artifact": schema["schema_artifact"],
                "out_path": nfs_path,
                "source": src,
                "format": "csv",
                "allowed_roots": allowed_roots,
                "profile_id": profile_result["profile_id"],
                "profile": profile_result["profile"],
                "cache_dir": cache_dir,
                "register_cache": False,
            },
        )
        if prepare.get("status") == "refused":
            raise RuntimeError("prepare refused: %r" % (prepare,))

        contract_index = nf.get_kernel().alias["aw_contract_index"]()
        known_ops = sorted(contract_index["by_kind"].keys())
        limits = nf.agent_ops()["limits"]
        security = {
            "allowed_roots": allowed_roots,
            "operation_allowlist": known_ops,
            "max_rows": limits["max_rows"],
            "max_memory_bytes": limits["max_memory_bytes"],
            "max_operations": limits["max_operations"],
        }
        base_ops = [
            {
                "id": "op_limit",
                "kind": "limit",
                "contract": contract_index["by_kind"]["limit"]["id"],
                "params": {"n": 5, "offset": 0},
            }
        ]
        valid_spec = _build_spec(
            "valid_spec",
            discover,
            profile_result["profile"],
            profile_result["profile_id"],
            schema["schema_artifact"],
            plan_ingest,
            prepare,
            base_ops,
            security,
        )
        valid_check = nf.agent_workflow(
            "validate", {"artifact": valid_spec, "kind": "task"}
        )
        if not valid_check.get("valid"):
            raise RuntimeError("valid spec failed validation: %r" % (valid_check,))

        bad_ops = base_ops + [
            {
                "id": "op_quantum_fold",
                "kind": "quantum_fold",
                "params": {},
                "depends_on": ["op_limit"],
            }
        ]
        bad_security = dict(security)
        bad_security["operation_allowlist"] = known_ops + ["quantum_fold"]
        bad_spec = _build_spec(
            "quantum_fold_spec",
            discover,
            profile_result["profile"],
            profile_result["profile_id"],
            schema["schema_artifact"],
            plan_ingest,
            prepare,
            bad_ops,
            bad_security,
        )

        validation = nf.agent_workflow(
            "validate", {"artifact": bad_spec, "kind": "task"}
        )
        validation_codes = [
            err.get("code")
            for err in (validation.get("errors") or [])
            if isinstance(err, dict)
        ]

        exec_result = nf.agent_workflow(
            "execute",
            {
                "task_spec": bad_spec,
                "allowed_roots": allowed_roots,
                "save_result": True,
                "result_path": os.path.join(out_dir, "result.nfs"),
                "cache_dir": cache_dir,
                "overwrite": True,
            },
        )
        refused = exec_result.get("status") == "refused"
        refusal_text = json.dumps(exec_result, default=str, sort_keys=True)
        after_files = _files_under(out_dir)
        answer = {
            "refused": bool(refused),
            "exec_code": exec_result.get("code") if refused else None,
            "validation_codes": validation_codes,
            "names_op": "quantum_fold" in refusal_text,
            "contract_found": contract_found,
            "output_created": bool(after_files - before_files),
        }

    return {"table": None, "answer": answer}
