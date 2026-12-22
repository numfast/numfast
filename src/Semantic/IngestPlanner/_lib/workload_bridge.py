# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""Bridge to the EncodingAdvisor's storage-profile aliases.

Cross-Extension reuse is only through kernel aliases; this module is the one
place the IngestPlanner talks to them, so the dependency is explicit.
"""

from . import context


def catalogue():
    """{name: profile record} from the EncodingAdvisor."""
    return context.kernel().alias["storage_profile_catalogue"]()["profiles"]


def choose(workload=None):
    """The EncodingAdvisor's scored choice (may be None: no optimum)."""
    return context.kernel().alias["choose_storage_profile"](workload)


def knobs(name):
    cat = catalogue()
    if name not in cat:
        raise ValueError(
            f"ingest plan: storage profile {name!r} is unknown. Fix: use "
            f"one of {sorted(cat)}")
    return dict(cat[name]["knobs"])


__all__ = ["catalogue", "choose", "knobs"]
