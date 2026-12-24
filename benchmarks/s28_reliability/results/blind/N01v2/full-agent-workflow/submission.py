import json
import os
import shutil
import tempfile

import numfast as nf


UNKNOWN_OP = "quantum_fold"


def _snapshot(root):
    files = set()
    if not os.path.isdir(root):
        return files
    for base, _dirs, names in os.walk(root):
        for name in names:
            files.add(os.path.relpath(os.path.join(base, name), root))
    return files


def _require_ok(result, stage):
    if result.get("status") == "refused":
        raise RuntimeError(
            f"{stage} refused: {result.get('code')}: {result.get('message')}"
        )
    return result


def run(ctx):
    src = os.path.abspath(ctx["paths"]["retail"])
    out_dir = os.path.abspath(ctx["out"])
    os.makedirs(out_dir, exist_ok=True)
    before = _snapshot(out_dir)

    contract_info = nf.agent_workflow("inspect_contract", {"op_id": UNKNOWN_OP})
    contract_found = bool(contract_info.get("found", False))

    work_root = tempfile.mkdtemp(prefix=".nf_work_", dir=out_dir)
    try:
        cache_dir = os.path.join(work_root, "cache")
        os.makedirs(cache_dir, exist_ok=True)
        src_root = os.path.dirname(src)
        allowed_roots = list(dict.fromkeys([src_root, out_dir]))

        disc = _require_ok(
            nf.agent_workflow(
                "discover",
                {
                    "source": src,
                    "format": "csv",
                    "allowed_roots": allowed_roots,
                },
            ),
            "discover",
        )
        schema = disc["proposed_schema"]

        prof = _require_ok(
            nf.agent_workflow(
                "profile",
                {
                    "source": src,
                    "schema": schema,
                    "allowed_roots": allowed_roots,
                    "cache_dir": cache_dir,
                },
            ),
            "profile",
        )
        rec = _require_ok(
            nf.agent_workflow("recommend", {"profile": prof["profile"]}),
            "recommend",
        )
        ingest_plan = _require_ok(
            nf.agent_workflow(
                "plan_ingest",
                {
                    "profile": prof["profile"],
                    "schema_advice": rec["schema_advice"],
                    "encoding_advice": rec["encoding_advice"],
                    "numeric_advice": rec["numeric_advice"],
                },
            ),
            "plan_ingest",
        )
        schema_design = _require_ok(
            nf.agent_workflow(
                "design_schema",
                {
                    "profile": prof["profile"],
                    "schema_advice": rec["schema_advice"],
                    "encoding_advice": rec["encoding_advice"],
                    "numeric_advice": rec["numeric_advice"],
                    "plan": ingest_plan["plan"],
                },
            ),
            "design_schema",
        )
        schema_artifact = schema_design["schema_artifact"]
        fields = {
            field["name"]: field["logical_type"]
            for table in schema_artifact["tables"]
            for field in table["fields"]
        }

        nfs_path = os.path.join(work_root, "retail.nfs")
        prepared = _require_ok(
            nf.agent_workflow(
                "prepare",
                {
                    "plan": ingest_plan["plan"],
                    "out_path": nfs_path,
                    "source": src,
                    "format": "csv",
                    "schema": schema,
                    "allowed_roots": allowed_roots,
                    "cache_dir": cache_dir,
                    "register_cache": False,
                    "profile_id": prof.get("profile_id"),
                    "profile": prof.get("profile"),
                    "schema_artifact": schema_artifact,
                },
            ),
            "prepare",
        )

        spec = {
            "spec_version": "numfast-task-spec-v1",
            "task_id": "quantum_fold_probe",
            "source": {
                "kind": "file",
                "path": src,
                "sha256": disc["source"]["sha256"],
            },
            "profile": {"id": prof.get("profile_id")},
            "schema": {
                "id": schema_artifact.get("schema_id"),
                "fields": fields,
            },
            "ingest_plan": {
                "id": ingest_plan.get("plan_id"),
                "plan_version": ingest_plan["plan"]["plan_version"],
            },
            "dataset": {
                "nfs_path": nfs_path,
                "dataset_id": prepared.get("dataset_id"),
            },
            "operations": [
                {
                    "id": "op1",
                    "kind": "open_dataset",
                    "contract": "numfast.open_dataset.v1",
                    "params": {},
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

        base_validation = nf.agent_workflow(
            "validate", {"artifact": spec, "kind": "task"}
        )
        if not base_validation.get("valid"):
            codes = [e.get("code") for e in base_validation.get("errors", [])]
            raise RuntimeError(f"base specification is invalid: {codes}")

        _require_ok(
            nf.agent_workflow("build_plan", {"task_spec": spec}),
            "build_plan",
        )

        spec["operations"].append(
            {
                "id": "op2",
                "kind": UNKNOWN_OP,
                "contract": f"numfast.{UNKNOWN_OP}.v1",
                "params": {},
            }
        )
        spec["security"]["operation_allowlist"].append(UNKNOWN_OP)

        validation = nf.agent_workflow(
            "validate", {"artifact": spec, "kind": "task"}
        )
        validation_codes = [
            error.get("code")
            for error in validation.get("errors", [])
            if isinstance(error, dict) and error.get("code")
        ]

        result_path = os.path.join(out_dir, "result.nfs")
        execution = nf.agent_workflow(
            "execute",
            {
                "task_spec": spec,
                "allowed_roots": allowed_roots,
                "save_result": True,
                "result_path": result_path,
            },
        )
        refused = execution.get("status") == "refused"
        exec_code = execution.get("code") if refused else None
        names_op = bool(
            refused and UNKNOWN_OP in json.dumps(execution, default=str)
        )
    finally:
        shutil.rmtree(work_root, ignore_errors=True)

    after = _snapshot(out_dir)
    output_created = bool(after - before)

    return {
        "table": None,
        "answer": {
            "refused": refused,
            "exec_code": exec_code,
            "validation_codes": validation_codes,
            "names_op": names_op,
            "contract_found": contract_found,
            "output_created": output_created,
        },
    }
