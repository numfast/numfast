# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""AgentWorkflow Extension entry: the S26 AI-to-execution integration.

One deterministic workflow from an unknown source to a validated result:
Data Intelligence first, then the Ingest Plan, then the Structured Task
Specification, contract validation, the existing compute IR, the adaptive
planner, execution, independent validation and the Execution Evidence
Report. The AI interprets and chooses among the variants this layer prices;
the analysis itself needs no language model.

This module re-exports the _lib implementation and fills kernel.metadata.
"""
from _lib import backends as _backends
from _lib import contracts as _contracts
from _lib import evidence as _evidence
from _lib import execute as _execute
from _lib import interpret as _interpret
from _lib import planner_bridge as _planner_bridge
from _lib import protocol as _protocol
from _lib import schema_artifact as _schema_artifact
from _lib import security as _security
from _lib import spec as _spec
from _lib import workflow as _workflow

aw_registry = _protocol.describe
aw_protocol_schema = _protocol.json_schema
aw_protocol_output_schema = _protocol.output_schema
aw_mcp_tools = _protocol.mcp_tools
aw_discover = _workflow.discover
aw_profile_decision = _workflow.profile_decision
aw_recommend = _workflow.recommend
aw_plan_ingest = _workflow.plan_ingest
aw_prepare = _workflow.prepare
aw_build_plan = _workflow.build_plan
aw_explain = _workflow.explain_artifact
aw_inspect_contract = _workflow.inspect_contract
aw_backend_matrix = _workflow.backend_matrix
aw_interpret_profile = _workflow.interpret_profile
aw_schema_variants = _workflow.schema_variants
aw_compare_variants = _workflow.compare_variants
aw_validate = _workflow.validate
aw_evidence_check = _workflow.evidence_check
aw_guard_json = _workflow.guard_json
aw_guard_path = _workflow.guard_path
aw_parse_json = _security.parse_json
aw_versions = _workflow.versions
aw_execute_task = _execute.execute_task
aw_lower_expression = _execute.lower_expr
aw_apply_operations = _execute.apply_operations
aw_planner_cost = _planner_bridge.plan
aw_source_choice = _planner_bridge.choose_source
aw_task_spec = _spec.build
aw_task_spec_digest = _spec.digest
aw_schema_build = _schema_artifact.build
aw_schema_validate = _schema_artifact.validate
aw_contract_index = _contracts.index
aw_evidence_build = _evidence.build


def setup(kernel):
    md = kernel.metadata.setdefault("AgentWorkflow", {})
    md["version"] = _workflow.WORKFLOW_VERSION
    md["protocol"] = _protocol.PROTOCOL_VERSION
    md["task_spec"] = _spec.SPEC_VERSION
    md["evidence"] = _evidence.EVIDENCE_VERSION
    md["schema_artifact"] = _schema_artifact.ARTIFACT_VERSION
    md["principle"] = ("Data Intelligence before storage; every stage consumes "
                       "the previous artifact; LLM-independent and "
                       "deterministic")
    md["operations"] = sorted(_protocol.OPERATIONS)


PUBLIC = {
    "aw_registry": aw_registry,
    "aw_protocol_schema": aw_protocol_schema,
    "aw_protocol_output_schema": aw_protocol_output_schema,
    "aw_mcp_tools": aw_mcp_tools,
    "aw_discover": aw_discover,
    "aw_profile_decision": aw_profile_decision,
    "aw_recommend": aw_recommend,
    "aw_plan_ingest": aw_plan_ingest,
    "aw_prepare": aw_prepare,
    "aw_build_plan": aw_build_plan,
    "aw_explain": aw_explain,
    "aw_inspect_contract": aw_inspect_contract,
    "aw_backend_matrix": aw_backend_matrix,
    "aw_interpret_profile": aw_interpret_profile,
    "aw_schema_variants": aw_schema_variants,
    "aw_compare_variants": aw_compare_variants,
    "aw_validate": aw_validate,
    "aw_evidence_check": aw_evidence_check,
    "aw_guard_json": aw_guard_json,
    "aw_guard_path": aw_guard_path,
    "aw_parse_json": aw_parse_json,
    "aw_versions": aw_versions,
    "aw_execute_task": aw_execute_task,
    "aw_lower_expression": aw_lower_expression,
    "aw_apply_operations": aw_apply_operations,
    "aw_planner_cost": aw_planner_cost,
    "aw_source_choice": aw_source_choice,
    "aw_task_spec": aw_task_spec,
    "aw_task_spec_digest": aw_task_spec_digest,
    "aw_schema_build": aw_schema_build,
    "aw_schema_validate": aw_schema_validate,
    "aw_contract_index": aw_contract_index,
    "aw_evidence_build": aw_evidence_build,
}
