# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""The real backend capability matrix, with what is not verified left so.

One table, three sources: the CPU driver's op list, the GPU driver's op list
(both asked from the kernel), and the S26 operation contracts. A backend is
never assumed because a runtime exists: WASM and the browser Worker are only
reachable through the TypeScript runtime, and their S26 status comes from
measured runs -- W4 for Node/WASM (the executor's own descriptor) and W5 for
the Browser Worker (the real Worker handshake). Node/WASM is never counted as
Browser Worker evidence.

Task execution through the TableExpr chain is CPU in this kernel; the GPU is
reachable for a measured subset of primitive operations, and the matrix says
which. No browser compute is moved to the main thread anywhere here.
"""

from __future__ import annotations

from . import context, contracts

BACKENDS = ("cpu", "wasm", "worker", "webgpu")

#: Where each backend is actually reachable from.
REACH = {
    "cpu": ["python", "node", "browser-worker"],
    "wasm": ["node", "browser", "browser-worker"],
    "worker": ["browser-worker"],
    "webgpu": ["python (wgpu-py)", "browser"],
}


def _gpu_ops():
    try:
        return list(context.a("gpu_capability")().get("ops") or [])
    except Exception:  # noqa: BLE001 - a missing/broken GPU is an absence,
        # never a false capability: the matrix records NOT_VERIFIED
        return None


def _cpu_ops():
    try:
        return list(context.a("cpu_capability")().get("ops") or [])
    except Exception:  # noqa: BLE001
        return []


def matrix(evidence=None):
    """Full matrix: engine ops, S26 task ops, and the executor's real path."""
    evidence = evidence or {}
    cpu, gpu = _cpu_ops(), _gpu_ops()
    gpu_set = set(gpu or [])
    ops = {}
    for kind, c in contracts.OPS.items():
        status = {}
        for b in BACKENDS:
            st = c["backends"].get(b, "NOT_VERIFIED")
            ev = (evidence.get(kind) or {}).get(b)
            if ev and ev.get("status"):
                st = ev["status"]
            status[b] = st
        ops[kind] = {
            "contract": c["id"],
            "status": status,
            "evidence": {b: (evidence.get(kind) or {}).get(b)
                         for b in BACKENDS
                         if (evidence.get(kind) or {}).get(b)},
            "why": c.get("backend_why"),
            "chain_executor": "cpu",
        }
    return {
        "matrix_version": "s26-backend-matrix-v1",
        "engine": {
            "cpu_ops": cpu,
            "gpu_ops": gpu,
            "gpu_available": gpu is not None,
            "gpu_note": ("no gpu_capability on this kernel" if gpu is None
                         else "the GPU driver's measured op list"),
        },
        "task_ops": ops,
        "executor": {
            "tableexpr_chain": "cpu",
            "why": "TableExpr.compile executes on the CPU oracle; the GPU is "
                   "reachable through primitive ops, not through this chain",
            "no_main_thread_fallback": "browser compute stays in the Worker: "
                                       "this module never suggests moving it",
        },
        "reach": REACH,
        "vocabulary": ["SUPPORTED", "PARTIAL", "UNSUPPORTED", "NOT_VERIFIED"],
    }


def select(operation, allowed=("cpu",), evidence=None, preferences=None):
    """Choose a backend from measured statuses only.

    A backend is eligible only when its status is SUPPORTED or PARTIAL.
    NOT_VERIFIED is never eligible automatically, whatever runtime exists.
    On a tie, ``preferences`` order decides, then locality (cpu first).
    """
    m = matrix(evidence=evidence)
    row = (m["task_ops"].get(operation) or {}).get("status") or {}
    pref = list(preferences or BACKENDS)
    eligible = [b for b in pref if b in allowed
                and row.get(b) in ("SUPPORTED", "PARTIAL")]
    rejected = [{"backend": b,
                 "status": row.get(b, "NOT_VERIFIED"),
                 "why": "not verified" if row.get(b) == "NOT_VERIFIED"
                        else "not supported"}
                for b in allowed if b not in eligible]
    chosen = eligible[0] if eligible else None
    return {
        "operation": operation,
        "chosen": chosen,
        "status": row.get(chosen) if chosen else None,
        "eligible": eligible,
        "rejected": rejected,
        "reason": (f"{chosen} is {row.get(chosen)}" if chosen else
                   "no measured backend serves this operation; nothing was "
                   "assumed"),
    }
