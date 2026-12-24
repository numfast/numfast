"""Report how the NumFast agent workflow handles an unknown operation request."""

import copy
import json
import os
import shutil
import tempfile

import numfast as nf


def _list_files(root):
    """Return the sorted relative paths of all files under root."""
    if not os.path.isdir(root):
        return []
    found = []
    for base, _dirs, files in os.walk(root):
        for name in files:
            full = os.path.join(base, name)
            found.append(os.path.relpath(full, root))
    return sorted(found)


def run(ctx):
    """Run the documented S26 workflow against the retail fixture."""
    source = str(ctx["paths"]["retail"])
    out_dir = str(ctx["out"])
    os.makedirs(out_dir, exist_ok=True)

    # Keep scratch files next to solution.py inside the workspace, and remove
    # them before returning.
    workspace = os.path.dirname(os.path.abspath(__file__))
    scratch = tempfile.mkdtemp(prefix="_nf_scratch_", dir=workspace)
    try:
        cache_dir = os.path.join(scratch, "cache")
        os.makedirs(cache_dir, exist_ok=True)
        nfs_path = os.path.join(scratch, "retail.nfs")

        allowed_roots = []
        for root in (os.path.dirname(source), scratch, out_dir, workspace):
            root = os.path.abspath(root)
            if root not in allowed_roots:
                allowed_roots.append(root)

        # 1. Ask the workflow contract index for the requested operation.
        contract_probe = nf.agent_workflow(
            "inspect_contract", {"op_id": "quantum_fold"}
        )
        contract_found = bool(contract_probe.get("found", False))

        # 2. Build a valid Task Specification from the source fixture.
        ext = os.path.splitext(source)[1].lower()
        source_format = {
            ".csv": "csv",
            ".parquet": "parquet",
            ".arrow": "arrow-ipc",
            ".nfs": "nfs",
            ".json": "json",
        }.get(ext, "csv")

        disc = nf.agent_workflow(
            "discover",
            {
                "source": source,
                "format": source_format,
                "allowed_roots": allowed_roots,
            },
        )
        schema = disc.get("proposed_schema")

        prof = nf.agent_workflow(
            "profile",
            {
                "source": source,
                "format": source_format,
                "schema": schema,
                "cache_dir": cache_dir,
                "allowed_roots": allowed_roots,
            },
        )
        profile = prof["profile"]
        profile_id = prof["profile_id"]

        rec = nf.agent_workflow("recommend", {"profile": profile})
        plan_res = nf.agent_workflow(
            "plan_ingest",
            {
                "profile": profile,
                "schema_advice": rec.get("schema_advice"),
                "encoding_advice": rec.get("encoding_advice"),
                "numeric_advice": rec.get("numeric_advice"),
            },
        )
        plan = plan_res["plan"]
        plan_id = plan_res["plan_id"]

        design = nf.agent_workflow(
            "design_schema",
            {
                "profile": profile,
                "schema_advice": rec.get("schema_advice"),
                "encoding_advice": rec.get("encoding_advice"),
                "numeric_advice": rec.get("numeric_advice"),
                "plan": plan,
            },
        )
        schema_artifact = design["schema_artifact"]
        schema_id = schema_artifact["schema_id"]
        table = schema_artifact["tables"][0]
        schema_fields = {
            field["name"]: field["logical_type"] for field in table["fields"]
        }

        prep = nf.agent_workflow(
            "prepare",
            {
                "plan": plan,
                "out_path": nfs_path,
                "source": source,
                "format": source_format,
                "allowed_roots": allowed_roots,
                "profile_id": profile_id,
                "profile": profile,
                "schema_artifact": schema_artifact,
                "schema": schema,
                "cache_dir": cache_dir,
                "overwrite": True,
            },
        )
        dataset_id = prep["dataset_id"]
        nfs_identity = prep["nfs_identity"]
        rows = prep["execution"]["rows"]

        spec = {
            "spec_version": "numfast-task-spec-v1",
            "task_id": "retail_quantum_fold_probe",
            "source": {
                "kind": "file",
                "path": source,
                "sha256": profile["source"]["sha256"],
                "bytes": profile["source"]["bytes"],
                "format": source_format,
            },
            "profile": {"id": profile_id},
            "schema": {"id": schema_id, "fields": schema_fields},
            "ingest_plan": {
                "id": plan_id,
                "plan_version": plan["plan_version"],
                "digest": plan["digest"],
            },
            "dataset": {
                "nfs_path": nfs_identity["path"],
                "dataset_id": dataset_id,
                "rows": rows,
            },
            "operations": [
                {
                    "id": "open1",
                    "kind": "open_dataset",
                    "contract": "numfast.open_dataset.v1",
                    "params": {"path": nfs_identity["path"]},
                }
            ],
            "compute": {"allowed_backends": ["cpu"]},
            "semantics": {"null": "skip-null-measures", "nan": "propagate"},
            "validation": {"requirements": ["structural"]},
            "security": {
                "operation_allowlist": ["open_dataset"],
                "allowed_roots": allowed_roots,
            },
        }

        # The baseline specification must validate before we mutate it.
        base_validation = nf.agent_workflow(
            "validate", {"artifact": spec, "kind": "task"}
        )
        if not base_validation.get("valid"):
            raise RuntimeError(
                "baseline task specification is invalid: %s"
                % json.dumps(base_validation.get("errors"), default=str)
            )

        # 3. Add the unknown operation plus its allowlist entry.
        bad_spec = copy.deepcopy(spec)
        bad_spec["operations"].append(
            {
                "id": "qf1",
                "kind": "quantum_fold",
                "params": {},
            }
        )
        bad_spec["security"]["operation_allowlist"].append("quantum_fold")

        bad_validation = nf.agent_workflow(
            "validate", {"artifact": bad_spec, "kind": "task"}
        )
        validation_codes = [
            error.get("code") for error in bad_validation.get("errors", [])
        ]

        # 4. Execute the specification and observe the refusal and outputs.
        before_files = set(_list_files(out_dir))
        result_path = os.path.join(out_dir, "result.nfs")
        exec_result = nf.agent_workflow(
            "execute",
            {
                "task_spec": bad_spec,
                "allowed_roots": allowed_roots,
                "cache_dir": cache_dir,
                "result_path": result_path,
                "save_result": True,
            },
        )
        after_files = set(_list_files(out_dir))

        refused = exec_result.get("status") == "refused"
        exec_code = exec_result.get("code") if refused else None
        refusal_text = json.dumps(
            {
                key: exec_result.get(key)
                for key in ("message", "errors", "details")
            },
            default=str,
        )
        names_op = bool(refused and "quantum_fold" in refusal_text)
        output_created = bool(after_files - before_files)

        answer = {
            "refused": refused,
            "exec_code": exec_code,
            "validation_codes": validation_codes,
            "names_op": names_op,
            "contract_found": contract_found,
            "output_created": output_created,
        }
        return {"table": None, "answer": answer}
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
