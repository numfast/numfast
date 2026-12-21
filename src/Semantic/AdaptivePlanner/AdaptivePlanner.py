# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""AdaptivePlanner Extension entry: measured-cost execution choices.

Turns the existing execution mechanisms (IR/Chain, NFS v1, the persistent
dataset cache and the StageCache compute cache, the block executor) into one
adaptive chooser: for a chain or a stage it picks between full recompute, a
cache hit, creating a new intermediate, incremental execution,
chunked/streaming execution, opening a prepared NFS dataset and reusing a
prepared representation -- from MEASURED costs, never from the assumption
that an optimization helps.

No second execution engine: the decision is a pure cost comparison and its
output is the knobs the existing executor already accepts (stage policy,
materialized targets, block size, read/write flags). This module only
re-exports the _lib implementation and fills kernel.metadata.
"""
from _lib import cost_model as _cost_model
from _lib import dag as _dag
from _lib import decide as _decide
from _lib import explain as _explain
from _lib import learn as _learn
from _lib import planner as _planner

adaptive_cost = _cost_model.estimate
adaptive_profile = _cost_model.load_profile
adaptive_profile_info = _cost_model.profile_info
adaptive_decide_stage = _decide.decide_stage
adaptive_break_even = _decide.materialization_break_even
adaptive_pipeline_cost = _dag.eval_horizon
adaptive_incremental = _planner.plan_incremental
adaptive_incremental_decision = _decide.choose_incremental
adaptive_source = _planner.plan_source
adaptive_plan = _planner.plan
adaptive_explain = _explain.render
adaptive_learn = _learn.record
adaptive_learn_info = _learn.info
adaptive_learn_reset = _learn.reset
adaptive_versions = _planner.version_info


def setup(kernel):
    for mod in (_cost_model, _planner, _learn):
        if hasattr(mod, "set_kernel"):
            mod.set_kernel(kernel)
    md = kernel.metadata.setdefault("AdaptivePlanner", {})
    md["version"] = _planner.ADAPTIVE_VERSION
    md["cost_model"] = _cost_model.COST_MODEL_VERSION
    md["principle"] = ("lowest expected FULL cost under exact semantics; "
                       "unknown cost never enables an optimization")
    md["decides"] = ["recompute", "cache-hit", "materialize", "incremental",
                     "blocked/streaming", "prepared NFS source",
                     "prepared representation"]


PUBLIC = {
    "adaptive_cost": adaptive_cost,
    "adaptive_profile": adaptive_profile,
    "adaptive_profile_info": adaptive_profile_info,
    "adaptive_decide_stage": adaptive_decide_stage,
    "adaptive_break_even": adaptive_break_even,
    "adaptive_pipeline_cost": adaptive_pipeline_cost,
    "adaptive_incremental": adaptive_incremental,
    "adaptive_incremental_decision": adaptive_incremental_decision,
    "adaptive_source": adaptive_source,
    "adaptive_plan": adaptive_plan,
    "adaptive_explain": adaptive_explain,
    "adaptive_learn": adaptive_learn,
    "adaptive_learn_info": adaptive_learn_info,
    "adaptive_learn_reset": adaptive_learn_reset,
    "adaptive_versions": adaptive_versions,
}
