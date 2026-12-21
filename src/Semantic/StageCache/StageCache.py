# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""StageCache Extension entry: reuse of expensive compute-stage results.

The persistent cache stores the RESULT of a deterministic IR stage, keyed by
its content identity plus the semantic contract, dtype, NULL rules,
precision and execution settings that can change the answer. It is built on
the existing NfsCache mechanics (same root, manifest, locks, publication,
eviction) and stores an ordinary NFS v1 payload: no second cache and no
second file format.

This module only re-exports the _lib implementation and fills
kernel.metadata; no business logic lives here.
"""
from _lib import blocks as _blocks
from _lib import identity as _identity
from _lib import keys as _keys
from _lib import planner as _planner
from _lib import registry as _registry
from _lib import store as _store

stage_identity = _identity.node_records
stage_key_fields = lambda record, dtype: _keys.key_fields(_store.kernel(),
                                                          record, dtype)
stage_plan = _planner.plan
stage_commit = _planner.commit
stage_report = _planner.report
stage_explain = _planner.explain
stage_registry = _registry.registry
stage_blocks = _blocks.execute
stage_block_plan = _blocks.block_plan
stage_blocks_version = _blocks.version_info
stage_policies = lambda: {"policies": list(_planner.POLICIES),
                          "help": dict(_planner.POLICY_HELP),
                          "min_rows": _planner.MIN_ROWS,
                          "min_bytes": _planner.MIN_BYTES}


def stage_version():
    return {
        "identity": _identity.version_info(),
        "key": _keys.version_info(),
        "registry": _registry.version_info(),
        "planner": _planner.PLANNER_VERSION,
        "blocks": _blocks.version_info(),
        "layout": _keys.LAYOUT,
    }


def setup(kernel):
    for mod in (_identity, _keys, _planner, _registry, _store):
        if hasattr(mod, "set_kernel"):
            mod.set_kernel(kernel)
    md = kernel.metadata.setdefault("StageCache", {})
    md["version"] = "0.1.0"
    md["layout"] = _keys.LAYOUT
    md["key"] = "content Merkle identity + contract + dtype + null/precision "\
                "rules + determinism + NFS format + package/logic versions"
    md["ownership"] = ("shared NfsCache root: same marker, locks, atomic "
                       "publication, LRU eviction and clear")
    md["payload"] = "NFS v1 series, one nullable column 'values'"
    md["policies"] = list(_planner.POLICIES)


PUBLIC = {
    "stage_identity": stage_identity,
    "stage_key_fields": stage_key_fields,
    "stage_plan": stage_plan,
    "stage_commit": stage_commit,
    "stage_report": stage_report,
    "stage_explain": stage_explain,
    "stage_registry": stage_registry,
    "stage_blocks": stage_blocks,
    "stage_block_plan": stage_block_plan,
    "stage_blocks_version": stage_blocks_version,
    "stage_policies": stage_policies,
    "stage_version": stage_version,
}
