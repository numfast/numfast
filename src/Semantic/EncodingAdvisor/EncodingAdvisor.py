# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""EncodingAdvisor Extension entry: the physical representation layer.

Separate responsibility from the DataProfiler (WHAT) and the SchemaAdvisor
(HOW to organise logically): this answers HOW to store the bytes -- per
column encodings, codecs, dictionary/offset widths, numeric transforms, and
the workload-dependent storage profile, all validated by empirical trials on
real NFS v1 files.

Public aliases: advise_encoding, advise_numeric_transform,
run_encoding_trials, storage_profiles, choose_storage_profile,
encoding_versions.
"""
from _lib import candidates as _candidates
from _lib import context as _context
from _lib import numeric as _numeric
from _lib import trials as _trials
from _lib import workload as _workload

advise_encoding = _candidates.advise_encodings
advise_numeric_transform = _numeric.advise_numeric
run_encoding_trials = _trials.run_trials
storage_profile_catalogue = _workload.storage_profiles
choose_storage_profile = _workload.choose_storage_profile


def encoding_versions():
    return {"candidates": "encoding-advice-v1",
            "numeric": "numeric-advice-v1",
            "trials": _trials.TRIALS_VERSION,
            "profiles": _workload.PROFILE_VERSION}


PUBLIC = {
    "advise_encoding": advise_encoding,
    "advise_numeric_transform": advise_numeric_transform,
    "run_encoding_trials": run_encoding_trials,
    "storage_profile_catalogue": storage_profile_catalogue,
    "choose_storage_profile": choose_storage_profile,
    "encoding_versions": encoding_versions,
}


def setup(kernel):
    _context.set_kernel(kernel)
    md = kernel.metadata.setdefault("EncodingAdvisor", {})
    md["version"] = "0.1.0"
    md["answers"] = "HOW to store it (physical encoding, codec, numeric " \
                    "transform, storage profile)"
    md["principle"] = ("never one codec for all columns; estimates from the " \
                       "profile, confirmed by empirical trials")
