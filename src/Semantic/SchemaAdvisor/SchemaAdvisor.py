# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""SchemaAdvisor Extension entry: HOW to organise the data.

Separate responsibility from the DataProfiler (WHAT it is) and the
Execution Planner (HOW to compute it). It proposes logical types, roles,
keys, relations, indexes and wide-table options from a profile, and separates
CONFIRMED facts from HYPOTHESES. It never changes data.

Public aliases: advise_schema, schema_advice_versions.
"""
from _lib import advice as _advice

advise_schema = _advice.advise_schema
schema_advice_versions = _advice.version_info

PUBLIC = {
    "advise_schema": advise_schema,
    "schema_advice_versions": schema_advice_versions,
}


def setup(kernel):
    md = kernel.metadata.setdefault("SchemaAdvisor", {})
    md["version"] = _advice.SCHEMA_ADVICE_VERSION
    md["answers"] = "HOW to organise the data (never what it is or how to " \
                    "compute it)"
    md["principle"] = ("confirmed facts and hypotheses are separate buckets; "
                       "a probable relation is never a guaranteed FK")
