# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""S20 reproducibility entry: run every scenario into results/.

    python run_s20.py --csv <G1_1e6_1e2_0_0.csv> [--only w1,b1,...]

The scenarios are the S19 workload scripts (the same data, queries and
semantics) plus the S20 decomposition scripts; results land in results/
next to the recorded run. H2O_CSV is used when --csv is omitted.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
S19 = HERE.parent / "s19_real_workloads"
RESULTS = HERE / "results"


def run(cmd):
    print("+ " + " ".join(str(c) for c in cmd), flush=True)
    subprocess.run([str(c) for c in cmd], check=True, cwd=str(HERE.parent.parent))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--csv", default=os.environ.get("H2O_CSV"))
    ap.add_argument("--only", default=None,
                    help="comma list of scenario ids (default: all)")
    args = ap.parse_args()
    only = set(args.only.split(",")) if args.only else None

    def want(name):
        return only is None or name in only

    if args.csv and want("w1"):
        run([sys.executable, S19 / "w1_h2o_python.py", "--all", "--csv",
             args.csv, "--out", RESULTS / "w1_h2o_python_after.json"])
    if args.csv and want("b1"):
        run([sys.executable, HERE / "b1_ingest.py", "--csv", args.csv,
             "--out", RESULTS / "b1_ingest.json"])
    if want("w2"):
        run(["node", S19 / "w2_h2o_node.mjs", "--repeats", "5", "--out",
             RESULTS / "w2_h2o_node_after.json"])
    if want("w3"):
        run(["node", S19 / "w3_h2o_browser_worker.mjs", "--out",
             RESULTS / "w3_h2o_browser_worker_after.json"])
    if want("w4"):
        run([sys.executable, S19 / "w4_wigner.py", "--grid", "129",
             "--repeats", "9", "--no-qutip", "--out",
             RESULTS / "w4_wigner_129_after.json"])
    if want("b4"):
        run([sys.executable, HERE / "b4_gpu_cold.py", "--out",
             RESULTS / "b4_gpu_cold.json"])
    print("done:", ", ".join(sorted(p.name for p in RESULTS.glob("*.json"))))


if __name__ == "__main__":
    main()
