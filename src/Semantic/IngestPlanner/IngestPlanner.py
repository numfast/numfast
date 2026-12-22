# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""IngestPlanner Extension entry: the Ingest Plan and its preflight pipeline.

Ties the three separate responsibilities together without merging them:
the DataProfiler says WHAT the data is, the SchemaAdvisor says HOW to
organise it, the EncodingAdvisor says HOW to store it -- and this Extension
records the resulting per-field Ingest Plan, validates it, explains it,
executes it into NFS v1 and verifies the round trip. The AdaptivePlanner
keeps deciding HOW to compute it.

Public aliases: build_ingest_plan, validate_ingest_plan, explain_ingest_plan,
execute_ingest_plan, intelligence_pipeline, ingest_plan_versions.
"""
from _lib import context as _context
from _lib import execute as _execute
from _lib import explain as _explain
from _lib import pipeline as _pipeline
from _lib import plan as _plan
from _lib import validate as _validate

build_ingest_plan = _plan.build_ingest_plan
validate_ingest_plan = _validate.validate_ingest_plan
explain_ingest_plan = _explain.render
execute_ingest_plan = _execute.execute_ingest_plan
intelligence_pipeline = _pipeline.pipeline
ingest_plan_versions = _pipeline.version_info

PUBLIC = {
    "build_ingest_plan": build_ingest_plan,
    "validate_ingest_plan": validate_ingest_plan,
    "explain_ingest_plan": explain_ingest_plan,
    "execute_ingest_plan": execute_ingest_plan,
    "intelligence_pipeline": intelligence_pipeline,
    "ingest_plan_versions": ingest_plan_versions,
}


def setup(kernel):
    _context.set_kernel(kernel)
    md = kernel.metadata.setdefault("IngestPlanner", {})
    md["version"] = _plan.PLAN_VERSION
    md["pipeline"] = _pipeline.PIPELINE_VERSION
    md["answers"] = "the machine-readable Data Profile + Ingest Plan"
    md["principle"] = ("no invented type, encoding or compression parameter; "
                       "validated before execution and round-trip verified")
