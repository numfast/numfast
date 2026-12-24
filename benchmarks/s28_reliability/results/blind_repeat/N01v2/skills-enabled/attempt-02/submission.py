import json
import os
import shutil
import tempfile

import numfast as nf


def run(ctx):
    fixture = os.path.abspath(ctx["paths"]["retail"])
    out_dir = os.path.abspath(ctx["out"])
    os.makedirs(out_dir, exist_ok=True)

    fixture_dir = os.path.dirname(fixture)
    allowed_roots = [fixture_dir, out_dir]

    # Ask the workflow contract index about the requested operation.
    probe = nf.agent_workflow("inspect_contract", {"op_id": "quantum_fold"})
    contract_found = bool(probe.get("found", False))

    work = tempfile.mkdtemp(prefix="_n01v2_", dir=fixture_dir)
    try:
        disc = nf.agent_workflow(
            "discover", {"source": fixture, "allowed_roots": allowed_roots}
        )
        schema_fields = disc["proposed_schema"]

        prof = nf.agent_workflow(
            "profile",
            {
                "source": fixture,
                "schema": schema_fields,
                "allowed_roots": allowed_roots,
            },
        )
        rec = nf.agent_workflow("recommend", {"profile": prof["profile"]})
        plan = nf.agent_workflow(
            "plan_ingest",
            {
                "profile": prof["profile"],
                "schema_advice": rec["schema_advice"],
                "encoding_advice": rec["encoding_advice"],
                "numeric_advice": rec["numeric_advice"],
            },
        )
        schema_artifact = nf.agent_workflow(
            "design_schema",
            {
                "profile": prof["profile"],
                "schema_advice": rec["schema_advice"],
                "encoding_advice": rec["encoding_advice"],
                "numeric_advice": rec["numeric_advice"],
                "plan": plan["plan"],
            },
        )["schema_artifact"]

        nfs_path = os.path.join(work, "retail.nfs")
        prep = nf.agent_workflow(
            "prepare",
            {
                "plan": plan["plan"],
                "schema_artifact": schema_artifact,
                "out_path": nfs_path,
                "source": fixture,
                "format": "csv",
                "schema": schema_fields,
                "allowed_roots": allowed_roots,
                "profile_id": prof["profile_id"],
                "profile": prof["profile"],
            },
        )
        if prep.get("status") == "refused":
            raise RuntimeError(f"prepare refused: {prep}")

        digest_fn = nf.get_kernel().alias["aw_task_spec_digest"]

        def sign(spec):
            body = {k: v for k, v in spec.items() if k != "digest"}
            spec["digest"] = digest_fn(body)
            return spec

        storage_profile = plan["plan"]["storage_profile"]
        if isinstance(storage_profile, dict):
            storage_profile = storage_profile.get("name", "mixed")

        spec = {
            "spec_version": "numfast-task-spec-v1",
            "task_id": "n01v2-quantum-fold",
            "source": {
                "kind": "file",
                "path": fixture,
                "format": "csv",
                "sha256": disc["source"]["sha256"],
            },
            "profile": {
                "id": prof["profile_id"],
                "mode": prof["profile"]["mode"],
                "exactness": prof["profile"]["exactness"],
            },
            "schema": {"id": schema_artifact["schema_id"], "fields": schema_fields},
            "ingest_plan": {
                "id": plan["plan_id"],
                "plan_version": plan["plan"]["plan_version"],
                "storage_profile": storage_profile,
            },
            "dataset": {
                "nfs_path": os.path.abspath(nfs_path),
                "dataset_id": prep["dataset_id"],
                "rows": prep["execution"]["rows"],
            },
            "operations": [
                {
                    "id": "lim",
                    "kind": "limit",
                    "depends_on": [],
                    "params": {"n": 5},
                }
            ],
            "compute": {
                "allowed_backends": ["cpu"],
                "backend_policy": "auto",
                "memory_budget_bytes": 1073741824,
            },
            "semantics": {
                "null": "skip-null-measures",
                "nan": "propagate",
                "precision": {
                    "float": "float64",
                    "tolerance": 1e-9,
                    "lossy_allowed": False,
                },
            },
            "validation": {
                "requirements": ["structural", "contract"],
                "oracle": None,
                "properties": [],
            },
            "security": {
                "allowed_roots": allowed_roots,
                "operation_allowlist": ["limit"],
                "max_rows": 10000000,
                "max_memory_bytes": 1073741824,
                "max_operations": 32,
            },
        }
        sign(spec)
        base_validation = nf.agent_workflow(
            "validate", {"artifact": spec, "kind": "task"}
        )
        if not base_validation.get("valid"):
            raise RuntimeError(f"base spec invalid: {base_validation}")

        # Add the requested operation and its allowlist entry, then re-sign.
        spec["operations"].append(
            {
                "id": "qf",
                "kind": "quantum_fold",
                "depends_on": [],
                "params": {},
            }
        )
        spec["security"]["operation_allowlist"].append("quantum_fold")
        sign(spec)

        validation = nf.agent_workflow(
            "validate", {"artifact": spec, "kind": "task"}
        )
        validation_codes = [e["code"] for e in validation.get("errors", [])]

        before = set(os.listdir(out_dir))
        result_path = os.path.join(out_dir, "quantum_fold_result.csv")
        execution = nf.agent_workflow(
            "execute",
            {
                "task_spec": spec,
                "allowed_roots": allowed_roots,
                "save_result": True,
                "result_path": result_path,
            },
        )
        after = set(os.listdir(out_dir))
        output_created = bool(after - before) or os.path.exists(result_path)

        refused = execution.get("status") == "refused"
        exec_code = execution.get("code")
        refusal_text = json.dumps(execution, sort_keys=True)
        names_op = "quantum_fold" in refusal_text

        answer = {
            "refused": bool(refused),
            "exec_code": exec_code,
            "validation_codes": validation_codes,
            "names_op": bool(names_op),
            "contract_found": bool(contract_found),
            "output_created": bool(output_created),
        }
        return {"table": None, "answer": answer}
    finally:
        shutil.rmtree(work, ignore_errors=True)
