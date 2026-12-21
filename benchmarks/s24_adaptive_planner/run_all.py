# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""S24 benchmark driver: measurements -> cost profile -> scenarios.

  python run_all.py              # everything (measure, profile, scenarios)
  python run_all.py --skip-measure   # reuse the existing cost artifacts
  python run_all.py --only w1

Each stage writes its artifacts to ``results/`` and the cost profile to
``src/Semantic/AdaptivePlanner/_lib/profiles/s24_measured_v1.json``.
"""
import argparse
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
PY = sys.executable
ENV = {"PYTHONPATH": f"{REPO / 'src'}{__import__('os').pathsep}"
                     f"{REPO.parent / 'app-builder'}"}


def run(cmd, log):
    print("+ " + " ".join(str(c) for c in cmd), flush=True)
    proc = subprocess.run([PY, *map(str, cmd)], cwd=str(HERE),
                          env={**__import__("os").environ, **ENV},
                          capture_output=True, text=True)
    Path(HERE / "results" / log).write_text(
        proc.stdout + "\n" + proc.stderr, encoding="utf-8", newline="\n")
    if proc.returncode != 0:
        print(proc.stdout[-2000:])
        print(proc.stderr[-4000:])
        raise SystemExit(f"failed: {cmd} (see results/{log})")
    print(proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else "ok")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--skip-measure", action="store_true")
    ap.add_argument("--only", default=None)
    a = ap.parse_args()
    only = a.only

    def want(name):
        return only is None or only == name

    if want("measure") and not a.skip_measure:
        for group, out_name in (("ops", "op_costs.json"),
                                ("cache", "cache_costs.json"),
                                ("blocks", "block_costs.json"),
                                ("source", "source_costs.json")):
            run(["measure_ops.py", "--case", group,
                 "--rows", "1000000,4000000", "--reps", "3",
                 "--out", f"results/{out_name}"], f"run_{group}.log")
    if want("profile"):
        run(["extract_costs.py"], "run_profile.log")
    if want("w1"):
        run(["w1_time_series.py", "--rows", "1000000"], "run_w1.log")
    if want("w2"):
        run(["w2_shared_upstream.py"], "run_w2.log")
    if want("w3"):
        run(["w3_incremental_append.py"], "run_w3.log")
    if want("w4"):
        run(["w4_source_choice.py"], "run_w4.log")
    if want("check"):
        run(["check.py"], "run_check.log")


if __name__ == "__main__":
    main()
