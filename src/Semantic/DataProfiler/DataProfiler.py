# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""DataProfiler Extension entry: WHAT the data is, with provenance.

Separate responsibility from the SchemaAdvisor (HOW to organise it) and the
AdaptivePlanner (HOW to compute it): this Extension only measures and
describes. It never changes a type, an encoding or a plan.

Public aliases: profile_records, profile_blocks, profile_source,
profile_memory_mode, profile_versions.

Depends on the readers (ColumnarIO), the storage format (NfsSnapshot) and the
managed cache (NfsCache) for profile reuse; it adds no format and no cache of
its own.
"""
from _lib import memory as _memory
from _lib import profile as _profile
from _lib import sampling as _sample

profile_records = _profile.profile_records
profile_blocks = _profile.profile_blocks
profile_source = _profile.profile_source
profile_memory_mode = _memory.classify_memory
profile_versions = _profile.version_info
profile_normalize = _profile.normalize_records
profile_sample_indices = _sample.stratified_indices

PUBLIC = {
    "profile_records": profile_records,
    "profile_blocks": profile_blocks,
    "profile_source": profile_source,
    "profile_memory_mode": profile_memory_mode,
    "profile_versions": profile_versions,
    "profile_normalize": profile_normalize,
    "profile_sample_indices": profile_sample_indices,
}


def setup(kernel):
    _profile.set_kernel(kernel)
    md = kernel.metadata.setdefault("DataProfiler", {})
    md["version"] = _profile.PROFILER_VERSION
    md["profile_version"] = _profile.PROFILE_VERSION
    md["modes"] = ["fast", "full", "streaming"]
    md["answers"] = "WHAT the data is (never how to organise or compute it)"
    md["principle"] = ("every statistic carries provenance; a sampled "
                       "inference is never presented as a full-row check")
