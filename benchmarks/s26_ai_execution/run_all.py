# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""Run the whole S26 suite in order and write the manifest of hashes.

    python run_all.py

Every step is a separate process, which is also what makes the replay in
check.py meaningful: the workloads cannot share in-memory state with it.
"""

from __future__ import annotations

import os
import platform
import sys
from datetime import datetime, timezone

from common import (FIXTURES, HERE, RESULTS, ROOT, SCHEMAS, env_meta,
                    sha256_file, write_json)

STEPS = ["generate.py", "w1_tabular.py", "w2_time_series.py", "w3_numeric.py",
         "w4_node_browser.py", "w5_browser_worker.py", "w6_schema_variants.py",
         "evaluate_ai.py", "consistency.py", "check.py"]


def _env():
    e = dict(os.environ)
    parts = [str(ROOT / "src")]
    dev = ROOT.parent
    if (dev / "app-builder").exists():
        parts.append(str(dev / "app-builder"))
    old = e.get("PYTHONPATH")
    if old:
        parts.append(old)
    e["PYTHONPATH"] = os.pathsep.join(parts)
    return e


def _hashes():
    out = {}
    for base in (FIXTURES, SCHEMAS, RESULTS):
        if not base.exists():
            continue
        for p in sorted(base.rglob("*")):
            if p.is_file() and p.name != "manifest.json":
                out[str(p.relative_to(HERE)).replace("\\", "/")] = \
                    sha256_file(p)
    for name in STEPS + ["w4_node.mjs", "w5_browser_run.mjs",
                         "browser/page_entry.mjs", "common.py", "README.md"]:
        p = HERE / name
        if p.exists():
            out[name] = sha256_file(p)
    return out


def main():
    import subprocess
    results = []
    for step in STEPS:
        cmd = [sys.executable, step]
        t0 = datetime.now(timezone.utc)
        p = subprocess.run(cmd, cwd=str(HERE), capture_output=True, text=True,
                           env=_env(), timeout=3600)
        rec = {"step": step, "code": p.returncode,
               "ok": p.returncode == 0,
               "stdout_tail": p.stdout.strip().splitlines()[-12:],
               "stderr_tail": p.stderr.strip().splitlines()[-12:],
               "started": t0.isoformat()}
        results.append(rec)
        print(f"[{step}] {'ok' if rec['ok'] else 'FAIL'}", flush=True)
        for line in rec["stdout_tail"]:
            print("   ", line, flush=True)
        if not rec["ok"]:
            for line in rec["stderr_tail"]:
                print("   !", line, flush=True)
            break
    manifest = {
        "stage": "S26",
        "generated": datetime.now(timezone.utc).isoformat(),
        "seed": 42,
        "env": env_meta(),
        "commands": STEPS,
        "results": results,
        "ok": all(r["ok"] for r in results) and len(results) == len(STEPS),
        "files": _hashes(),
        "layout": {
            "fixtures/": "deterministic CSV inputs (seed 42)",
            "schemas/": "generated from the protocol registry",
            "results/": "workload, evaluation, consistency and replay JSON",
        },
    }
    write_json(HERE / "manifest.json", manifest)
    print(f"manifest {'OK' if manifest['ok'] else 'FAIL'}: "
          f"{len(manifest['files'])} files hashed")
    return 0 if manifest["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
