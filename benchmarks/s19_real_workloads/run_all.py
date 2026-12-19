# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""Run every S19 real workload and keep the JSON in results/.

    python run_all.py             # correctness + the default workload sizes
    python run_all.py --quick     # only check.py (fast, CI-safe)
    python run_all.py --scale     # adds the 1e7 tabular point and grid 257
    python run_all.py --only w4

Needs the H2O G1 CSV for W1/W2 (set H2O_CSV), Chrome for W3
(skipped otherwise), and a GPU for the Wigner kernel. Every workload is a
separate process; a skipped one is reported, never silently dropped.
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
PY = sys.executable
# Set H2O_CSV / H2O_CSV_1E7 (no machine-specific default).
CSV = os.environ.get("H2O_CSV")
CSV_1E7 = os.environ.get("H2O_CSV_1E7")


def run(cmd, name, required=True):
    print(f"== {name}: {' '.join(str(c) for c in cmd)}", flush=True)
    p = subprocess.run([str(c) for c in cmd])
    if p.returncode == 2:
        print(f"   {name}: SKIPPED (environment limit)", flush=True)
        return False
    if p.returncode != 0:
        if required:
            raise SystemExit(f"{name} failed with {p.returncode}")
        print(f"   {name}: FAILED ({p.returncode})", flush=True)
        return False
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--scale", action="store_true")
    ap.add_argument("--only", choices=["w1", "w2", "w3", "w4"])
    args = ap.parse_args()
    RES.mkdir(exist_ok=True)
    only = args.only

    run([PY, HERE / "check.py", "--json", RES / "check.json"], "check")
    if args.quick:
        return

    have_csv = bool(CSV) and Path(CSV).is_file()
    if only in (None, "w1") and have_csv:
        run([PY, HERE / "w1_h2o_python.py", "--all", "--csv", CSV,
             "--out", RES / "w1_h2o_python.json"], "w1 H2O python")
        run([PY, HERE / "w1_h2o_python.py", "--engine", "numfast",
             "--values-float64", "--csv", CSV,
             "--out", RES / "w1_typing_float64.json"], "w1 typing check")
        run([PY, HERE / "w1_memory_probe.py", "--csv", CSV, "--processes", "3",
             "--out", RES / "w1_memory_probe.json"], "w1 memory probe")
        if args.scale and CSV_1E7 and Path(CSV_1E7).is_file():
            run([PY, HERE / "w1_h2o_python.py", "--all", "--csv", CSV_1E7,
                 "--repeats", "2", "--out", RES / "w1_h2o_python_1e7.json"],
                "w1 H2O python 1e7")
    elif only in (None, "w1"):
        print("w1: SKIPPED - no H2O csv (set H2O_CSV)")

    if only in (None, "w2"):
        if have_csv and not (HERE / "data" / "h2o_1e6" / "manifest.json").exists():
            run([PY, HERE / "prepare_h2o.py", "--csv", CSV], "prepare H2O fixture")
        if (HERE / "data" / "h2o_1e6" / "manifest.json").exists():
            run(["node", HERE / "w2_h2o_node.mjs", "--repeats", "5",
                 "--out", RES / "w2_h2o_node.json"], "w2 H2O node")
        else:
            print("w2: SKIPPED - fixture not prepared and no csv")

    if only in (None, "w3"):
        run(["node", HERE / "w3_h2o_browser_worker.mjs",
             "--out", RES / "w3_h2o_browser_worker.json"], "w3 H2O browser worker")

    if only in (None, "w4"):
        run([PY, HERE / "w4_wigner.py", "--grid", "129", "--repeats", "9",
             "--out", RES / "w4_wigner_129.json"], "w4 wigner 129")
        if args.scale:
            run([PY, HERE / "w4_wigner.py", "--grid", "257", "--repeats", "9",
                 "--out", RES / "w4_wigner_257.json"], "w4 wigner 257")


if __name__ == "__main__":
    main()
