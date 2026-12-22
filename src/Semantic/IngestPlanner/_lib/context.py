# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""Kernel handle shared by the IngestPlanner modules.

Same lazy pattern as the AdaptivePlanner: the entry's setup(kernel) stores
the handle; a module used outside a built kernel falls back to the installed
numfast kernel on first use.
"""

_box = {}


def set_kernel(kernel):
    _box["kernel"] = kernel


def kernel():
    k = _box.get("kernel")
    if k is None:
        import numfast as nf
        k = _box["kernel"] = nf.get_kernel()
    return k


def has_kernel():
    return _box.get("kernel") is not None


__all__ = ["set_kernel", "kernel", "has_kernel"]
