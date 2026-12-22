# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""Kernel handle for the EncodingAdvisor modules (set by the entry)."""

_box = {}


def set_kernel(kernel):
    _box["kernel"] = kernel


def kernel():
    k = _box.get("kernel")
    if k is None:
        import numfast as nf
        k = _box["kernel"] = nf.get_kernel()
    return k


__all__ = ["set_kernel", "kernel"]
