# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""WebGPU adapter probe under a forced backend type (S20, W4 follow-up).

The S20 report says the adapter bring-up is driver work, "the same with a
single backend forced". The environment variable wgpu-py reads is
``WGPU_BACKEND_TYPE`` (not ``WGPU_BACKEND``). Each probe runs in a fresh
process because wgpu-py creates the instance once per process.

    python benchmarks/s20_end_to_end/b5_backend_force.py

Writes results/gpu_backend_force.json. The recorded adapter info is part of
the result: forcing a backend is only evidence if the adapter actually
changed.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "results" / "gpu_backend_force.json"

PROBE = r"""
import json, time, wgpu
t = time.perf_counter()
a = wgpu.gpu.request_adapter_sync(power_preference="high-performance")
dt = (time.perf_counter() - t) * 1000
info = dict(a.info) if a is not None and hasattr(a, "info") else None
print(json.dumps({"adapter_ms": dt, "adapter": a is not None,
                  "backend_type": (info or {}).get("backend_type"),
                  "device": (info or {}).get("device")}))
"""


def probe(backend: str | None, repeats: int = 3) -> dict:
    env = dict(os.environ)
    if backend is None:
        env.pop("WGPU_BACKEND_TYPE", None)
    else:
        env["WGPU_BACKEND_TYPE"] = backend
    runs = []
    for _ in range(repeats):
        p = subprocess.run([sys.executable, "-c", PROBE], env=env,
                           capture_output=True, text=True, timeout=180)
        if p.returncode != 0:
            runs.append({"error": (p.stderr or p.stdout)[-500:]})
        else:
            runs.append(json.loads(p.stdout.strip().splitlines()[-1]))
    ok = [r["adapter_ms"] for r in runs if "adapter_ms" in r]
    return {"requested_backend": backend, "runs": runs,
            "median_adapter_ms": sorted(ok)[len(ok) // 2] if ok else None}


def main() -> None:
    result = {
        "env_var": "WGPU_BACKEND_TYPE",
        "note": "forcing a backend is only evidence if the adapter changes",
        "probes": [probe(None), probe("vulkan"), probe("d3d12")],
        "versions": {"python": sys.version.split()[0]},
    }
    try:
        import wgpu
        result["versions"]["wgpu"] = wgpu.__version__
    except Exception:  # noqa: BLE001 - a missing wgpu is recorded, not hidden
        result["versions"]["wgpu"] = None
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    for p in result["probes"]:
        seen = [r.get("backend_type") for r in p["runs"]]
        print(f"{str(p['requested_backend']):7s} {p['median_adapter_ms']:8.1f} ms "
              f"adapter backend {seen}")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
