# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""Kernel handle shared by the AgentWorkflow modules (set by the entry)."""

_box = {}


def set_kernel(kernel):
    _box["kernel"] = kernel


def has_kernel():
    return _box.get("kernel") is not None


def kernel():
    k = _box.get("kernel")
    if k is None:
        import numfast as nf
        k = _box["kernel"] = nf.get_kernel()
    return k


def a(name):
    """One kernel alias by name (a missing alias is a real capability gap)."""
    return kernel().alias[name]
