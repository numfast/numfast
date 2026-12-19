# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""The all-ones lane policy, measured (S18 finding 3).

Both modules that hand a native kernel an all-valid mask keep ONE grow-only
read-only buffer (`join.general._ones`, `cpu.native_cpu._ones_u8`). The
buffer is bounded by `_ONES_REUSE_MAX` bytes: at or below it the lane is
retained and reused, above it a lane is allocated per call and dropped.

This script prints, for each module and size:

  reuse       median time of the call when the retained lane is warm
  alloc       median time of one fresh ``np.ones(n)`` fill
  retained    bytes the module still holds after the call

The trade-off the cap states: below it one fill buys ~0.5 us calls; above
it the fill cost is paid per call but nothing is retained for the life of
the process.

Run (needs numpy and the app-builder package):

    PYTHONPATH=<repo>/src;<app-builder> python ones_policy.py
"""
import statistics
import sys
import time
from pathlib import Path

import numpy as np

ROOT = str(Path(__file__).resolve().parents[2])
sys.path.insert(0, ROOT + "/src")

from builder import MAIN  # noqa: E402

MB = 1 << 20
REPS = 7


def _median(fn):
    ts = []
    for _ in range(REPS):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return statistics.median(ts)


def main():
    kernel = MAIN["build"](ROOT)
    a = kernel.alias
    modules = (
        ("join.general._ones", a["join_general"].__globals__, "_ones"),
        ("cpu._ones_u8",
         a["cpu_execute"].__globals__["_cpu_execute_impl"].__globals__[
             "_native_compare"].__globals__, "_ones_u8"),
    )
    for label, g, fname in modules:
        fn = g[fname]
        cap = int(g["_ONES_REUSE_MAX"])
        print(f"{label}: cap={cap / MB:.0f} MiB")
        for n in (1 << 20, cap, cap * 4):
            old = g["_ONES_U8"]
            try:
                g["_ONES_U8"] = None
                fn(n)                       # cold: grows the global if <= cap
                reuse = _median(lambda: fn(n))
                retained = 0 if g["_ONES_U8"] is None else int(g["_ONES_U8"].nbytes)
                alloc = _median(lambda: np.ones(n, dtype=np.uint8))
            finally:
                g["_ONES_U8"] = old
            print(f"  n={n / MB:6.1f} MiB  reuse={reuse * 1e6:8.2f} us  "
                  f"alloc={alloc * 1e6:8.2f} us  "
                  f"retained={retained / MB:6.1f} MiB")


if __name__ == "__main__":
    main()
