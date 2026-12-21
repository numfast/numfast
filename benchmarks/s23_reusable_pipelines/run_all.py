# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""S23 -- run every workload (or a subset) and refresh results/.

    python benchmarks/s23_reusable_pipelines/run_all.py
    python benchmarks/s23_reusable_pipelines/run_all.py --only w2,w4 --quick

Every workload writes one JSON artifact under results/ and prints its table.
"""
import argparse
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
WORKLOADS = {
    "w1": ("w1_repeated_analytics.py", "W1 repeated analytics"),
    "w2": ("w2_rolling_ewm_pipeline.py", "W2 rolling/EWM pipeline"),
    "w3": ("w3_incremental_append.py", "W3 incremental append"),
    "w4": ("w4_shared_queries.py", "W4 shared dataset queries"),
}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--only", default=",".join(WORKLOADS),
                    help="comma-separated workload ids (w1,w2,w3,w4)")
    ap.add_argument("--quick", action="store_true",
                    help="small repeat sweep for a smoke run")
    ap.add_argument("--rows", type=int, default=None)
    args = ap.parse_args(argv)
    names = [x.strip().lower() for x in args.only.split(",") if x.strip()]
    env = dict(os.environ)
    src = os.path.join(os.path.dirname(os.path.dirname(HERE)), "src")
    builder = os.path.join(os.path.dirname(os.path.dirname(HERE)),
                           "app-builder")
    env["PYTHONPATH"] = os.pathsep.join([src, builder])
    failed = []
    for name in names:
        script, label = WORKLOADS[name]
        cmd = [sys.executable, os.path.join(HERE, script)]
        if args.quick:
            cmd += ["--repeats", "1,2"]
        if args.rows:
            cmd += ["--rows", str(args.rows)]
        print(f"== {label}", flush=True)
        t = time.perf_counter()
        proc = subprocess.run(cmd, env=env, cwd=os.path.dirname(HERE))
        print(f"   {(time.perf_counter() - t):.1f}s", flush=True)
        if proc.returncode != 0:
            failed.append(name)
    if failed:
        print(f"FAILED: {failed}")
        return 1
    print("all workloads finished")
    return 0


if __name__ == "__main__":
    sys.exit(main())
