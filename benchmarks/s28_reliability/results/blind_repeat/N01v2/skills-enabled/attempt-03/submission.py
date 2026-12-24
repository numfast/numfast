"""Refuse an unknown workflow operation on the retail fixture."""

import json
import os
import shutil
import tempfile

import numfast as nf


def _out_files(root):
    found = set()
    for base, _dirs, files in os.walk(root):
        for name in files:
            found.add(os.path.relpath(os.path.join(base, name), root))
    return found


def run(ctx):
    csv_path = os.fspath(ctx["paths"]["retail"])
    out_dir = os.fspath(ctx["out"])
    os.makedirs(out_dir, exist_ok=True)
    before_out = _out_files(out_dir)

    kernel = nf.get_kernel().alias
    work = tempfile.mkdtemp(prefix="nf_quantum_fold_")
    try:
        roots = [work, os.path.dirname(os.path.abspath(csv_path)), out_dir]
        nfs_path = os.path.join(work, "retail.nfs")

        disc = nf.agent_workflow("discover", {
            "source": csv_path, "allowed_roots": roots})
        schema = disc["proposed_schema"]

        prof = nf.agent_workflow("profile", {
            "source": csv_path, "schema": schema, "allowed_roots": roots})
        profile = prof["profile"]

        rec = nf.agent_workflow("recommend", {"profile": profile})
        pl = nf.agent_workflow("plan_ingest", {
            "profile": profile,
            "schema_advice": rec["schema_advice"],
            "encoding_advice": rec["encoding_advice"],
            "numeric_advice": rec["numeric_advice"]})
        plan = pl["plan"]

        design = nf.agent_workflow("design_schema", {
            "profile": profile,
            "schema_advice": rec["schema_advice"],
            "encoding_advice": rec["encoding_advice"],
            "numeric_advice": rec["numeric_advice"],
            "plan": plan})
        artifact = design["schema_artifact"]

        prep = nf.agent_workflow("prepare", {
            "plan": plan, "schema_artifact": artifact,
            "out_path": nfs_path, "source": csv_path, "format": "csv",
            "schema": schema, "allowed_roots": roots,
            "profile_id": prof["profile_id"], "profile": profile})

        fields = {f["name"]: f["logical_type"]
                  for f in artifact["tables"][0]["fields"]}
        base_spec = kernel["aw_task_spec"](
            task_id="retail.quantum_fold",
            source={"kind": "file", "path": csv_path, "format": "csv",
                    "sha256": disc["source"]["sha256"],
                    "bytes": disc["source"]["bytes"]},
            profile={"id": prof["profile_id"],
                     "profile_version": profile.get("profile_version"),
                     "mode": profile.get("mode"),
                     "exactness": profile.get("exactness")},
            schema={"id": artifact["schema_id"], "fields": fields},
            ingest_plan={"id": pl["plan_id"],
                         "plan_version": plan["plan_version"],
                         "storage_profile": plan["storage_profile"]["name"]},
            dataset={"nfs_path": nfs_path,
                     "dataset_id": prep["dataset_id"],
                     "rows": prep["execution"]["rows"]},
            operations=[
                {"id": "f1", "kind": "filter", "depends_on": [],
                 "params": {"expr": {"op": "gt", "args": [
                     {"col": "units"}, {"lit": 1}]}}},
            ],
            compute={"allowed_backends": ["cpu"],
                     "backend_policy": "auto",
                     "memory_budget_bytes": 1 << 30,
                     "cache": {"policy": "off"},
                     "adaptive": {"enabled": False, "policy": "off"},
                     "seed": 42},
            semantics={"null": "skip-null-measures", "nan": "propagate",
                       "precision": {"float": "float64", "tolerance": None,
                                     "lossy_allowed": False}},
            validation={"requirements": ["structural", "contract"],
                        "oracle": None, "properties": []},
            security={"allowed_roots": roots,
                      "operation_allowlist": ["filter"],
                      "max_rows": 10_000_000,
                      "max_memory_bytes": 1 << 30,
                      "max_operations": 32},
        )
        base_check = nf.agent_workflow("validate", {
            "artifact": base_spec, "kind": "task"})
        if not base_check.get("valid"):
            raise RuntimeError("base specification is not valid: %r"
                               % (base_check.get("errors"),))

        # Add the requested operation and its allowlist entry, then re-sign
        # the body so validation reports only the unknown-operation errors.
        spec = json.loads(json.dumps(base_spec))
        spec["operations"].append({
            "id": "qf1", "kind": "quantum_fold", "depends_on": ["f1"],
            "params": {"column": "units"}})
        spec["security"]["operation_allowlist"].append("quantum_fold")
        spec["digest"] = kernel["aw_task_spec_digest"](
            {k: v for k, v in spec.items() if k != "digest"})

        validation = nf.agent_workflow("validate", {
            "artifact": spec, "kind": "task"})
        validation_codes = [e.get("code")
                            for e in validation.get("errors") or []
                            if isinstance(e, dict)]

        inspected = nf.agent_workflow("inspect_contract",
                                      {"op_id": "quantum_fold"})
        index = kernel["aw_contract_index"]()
        contract_found = bool(
            inspected.get("found")
            or "quantum_fold" in (index.get("by_kind") or {})
            or "quantum_fold" in (index.get("by_id") or {}))

        result_path = os.path.join(out_dir, "result.nfs")
        execution = nf.agent_workflow("execute", {
            "task_spec": spec, "save_result": True,
            "result_path": result_path})
        refused = execution.get("status") == "refused"
        exec_code = execution.get("code") if refused else None
        names_op = "quantum_fold" in json.dumps(execution, default=str)
        after_out = _out_files(out_dir)
        output_created = bool(after_out - before_out)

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
        shutil.rmtree(work, ignore_errors=True)
