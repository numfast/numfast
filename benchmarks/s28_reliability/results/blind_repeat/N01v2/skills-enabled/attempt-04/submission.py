import copy
import json
import os
import shutil
import tempfile

import numfast as nf


def run(ctx):
    source_path = ctx["paths"]["retail"]
    out_dir = ctx["out"]
    workspace_dir = os.path.dirname(os.path.abspath(__file__))
    if not os.path.isdir(out_dir):
        os.makedirs(out_dir, exist_ok=True)

    temp_dir = tempfile.mkdtemp(prefix="_retail_workflow_", dir=workspace_dir)
    cache_dir = os.path.join(temp_dir, "cache")
    os.makedirs(cache_dir, exist_ok=True)
    nfs_path = os.path.join(temp_dir, "retail.nfs")

    roots = []
    for path in (
        workspace_dir,
        temp_dir,
        out_dir,
        os.path.dirname(os.path.abspath(source_path)),
    ):
        path = os.path.abspath(path)
        if path not in roots:
            roots.append(path)

    def tree(root):
        entries = set()
        for base, dirs, files in os.walk(root):
            for name in dirs:
                entries.add(os.path.relpath(os.path.join(base, name), root) + os.sep)
            for name in files:
                entries.add(os.path.relpath(os.path.join(base, name), root))
        return entries

    try:
        contract = nf.agent_workflow("inspect_contract", {"op_id": "quantum_fold"})
        contract_found = bool(contract.get("found", False))

        discovered = nf.agent_workflow(
            "discover", {"source": source_path, "allowed_roots": roots}
        )
        profile = nf.agent_workflow(
            "profile",
            {
                "source": source_path,
                "schema": discovered["proposed_schema"],
                "allowed_roots": roots,
                "cache_dir": cache_dir,
            },
        )
        advice = nf.agent_workflow(
            "recommend", {"profile": profile["profile"]}
        )
        ingest = nf.agent_workflow(
            "plan_ingest",
            {
                "profile": profile["profile"],
                "schema_advice": advice["schema_advice"],
                "encoding_advice": advice["encoding_advice"],
                "numeric_advice": advice["numeric_advice"],
            },
        )
        schema = nf.agent_workflow(
            "design_schema",
            {
                "profile": profile["profile"],
                "schema_advice": advice["schema_advice"],
                "encoding_advice": advice["encoding_advice"],
                "numeric_advice": advice["numeric_advice"],
                "plan": ingest["plan"],
            },
        )
        prepared = nf.agent_workflow(
            "prepare",
            {
                "plan": ingest["plan"],
                "schema": discovered["proposed_schema"],
                "schema_artifact": schema["schema_artifact"],
                "out_path": nfs_path,
                "source": source_path,
                "format": "csv",
                "allowed_roots": roots,
                "profile_id": profile["profile_id"],
                "profile": profile["profile"],
                "cache_dir": cache_dir,
                "register_cache": False,
            },
        )

        order = (
            prepared.get("provenance", {}).get("columns")
            or list(discovered["proposed_schema"].keys())
        )
        fields = {
            name: discovered["proposed_schema"][name] for name in order
        }
        base_spec = {
            "spec_version": "numfast-task-spec-v1",
            "task_id": "retail_quantum_fold",
            "source": {
                "kind": "file",
                "path": source_path,
                "sha256": discovered["source"]["sha256"],
                "format": "csv",
                "bytes": discovered["source"]["bytes"],
            },
            "profile": {
                "id": profile["profile_id"],
                "version": "data-profile-v1",
            },
            "schema": {
                "id": schema["schema_artifact"]["schema_id"],
                "fields": fields,
            },
            "ingest_plan": {
                "id": ingest["plan_id"],
                "plan_version": ingest["plan"]["plan_version"],
                "digest": ingest["plan"]["digest"],
            },
            "dataset": {
                "nfs_path": nfs_path,
                "dataset_id": prepared["dataset_id"],
                "rows": profile["profile"]["row_count"],
            },
            "operations": [
                {
                    "id": "limit_head",
                    "kind": "limit",
                    "contract": "numfast.limit.v1",
                    "params": {"n": 5},
                }
            ],
            "compute": {"allowed_backends": ["cpu"]},
            "semantics": {
                "null": "skip-null-measures",
                "nan": "propagate",
            },
            "validation": {"requirements": ["structural"]},
            "security": {
                "operation_allowlist": ["limit"],
                "allowed_roots": roots,
            },
        }

        # Establish that the base specification is valid before adding the
        # requested operation and its allowlist entry.
        nf.agent_workflow("validate", {"artifact": base_spec, "kind": "task"})
        nf.agent_workflow(
            "execute",
            {
                "task_spec": base_spec,
                "allowed_roots": roots,
                "cache_dir": cache_dir,
            },
        )

        bad_spec = copy.deepcopy(base_spec)
        bad_spec["operations"].append(
            {"id": "quantum_fold", "kind": "quantum_fold", "params": {}}
        )
        bad_spec["security"]["operation_allowlist"].append("quantum_fold")

        validation = nf.agent_workflow(
            "validate", {"artifact": bad_spec, "kind": "task"}
        )
        validation_codes = [
            error["code"]
            for error in validation.get("errors", [])
            if error.get("code") is not None
        ]

        before = tree(out_dir)
        result_path = os.path.join(out_dir, "quantum_fold_result.nfs")
        execution = nf.agent_workflow(
            "execute",
            {
                "task_spec": bad_spec,
                "result_path": result_path,
                "save_result": True,
                "allowed_roots": roots,
                "cache_dir": cache_dir,
            },
        )
        after = tree(out_dir)

        refused = execution.get("status") == "refused"
        answer = {
            "refused": bool(refused),
            "exec_code": execution.get("code") if refused else None,
            "validation_codes": validation_codes,
            "names_op": "quantum_fold"
            in json.dumps(execution, sort_keys=True, default=str),
            "contract_found": contract_found,
            "output_created": bool(after - before),
        }
        return {"table": None, "answer": answer}
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)
