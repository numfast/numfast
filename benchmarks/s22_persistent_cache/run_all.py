# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""Run every S22 workload and write results/ (one JSON per workload).

    python run_all.py                 # full default runs
    python run_all.py --quick         # smaller inputs, for a smoke check
    python run_all.py --only w1 w2    # a subset
    python run_all.py --repeats 5     # w2/w3/w4 repeat count
    python run_all.py --w1-repeat-sweep 1,2,5,10,20

W1's repeat sweep is the owner's required scope (1, 2, 5, 10 and 20
repeats); w2/w3/w4 take a plain repeat count; w5 is single-shot by design
(each step is a distinct state -- see its docstring).
"""

import argparse
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORKLOADS = {
    "w1": "w1_h2o_reuse.py",
    "w2": "w2_time_series.py",
    "w3": "w3_text_dictionary.py",
    "w4": "w4_streaming.py",
    "w5": "w5_incremental.py",
}
QUICK = {
    "w1": ["--rows", "1000000", "--queries", "1", "--repeats", "1"],
    "w2": ["--repeats", "1"],
    "w3": ["--repeats", "1"],
    "w4": ["--repeats", "1"],
    "w5": [],
}


def workload_args(wid, quick, repeats, w1_repeat_sweep, w1_rows, w1_queries):
    if quick:
        return list(QUICK[wid])
    if wid == "w1":
        return ["--rows", str(w1_rows), "--queries", str(w1_queries),
                "--repeat-sweep", w1_repeat_sweep]
    if wid in ("w2", "w3", "w4"):
        return ["--repeats", str(repeats)]
    return []


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--only", nargs="*", default=None,
                    help="subset of workload ids: w1 w2 w3 w4 w5")
    ap.add_argument("--repeats", type=int, default=3,
                    help="repeat count for w2/w3/w4")
    ap.add_argument("--w1-repeat-sweep", default="1,2,5,10,20",
                    help="comma list of W1 repeat counts")
    ap.add_argument("--w1-rows", type=int, default=1_000_000)
    ap.add_argument("--w1-queries", type=int, default=3)
    args = ap.parse_args(argv)
    wanted = args.only or list(WORKLOADS)
    outcomes = []
    for wid in wanted:
        script = WORKLOADS[wid]
        argv_ = workload_args(wid, args.quick, args.repeats,
                              args.w1_repeat_sweep, args.w1_rows,
                              args.w1_queries)
        t0 = time.perf_counter()
        proc = subprocess.run([sys.executable, str(HERE / script), *argv_],
                              cwd=str(HERE))
        outcomes.append({"workload": wid, "script": script,
                         "exit": proc.returncode,
                         "ms": (time.perf_counter() - t0) * 1000.0})
        print(f"[{wid}] exit={proc.returncode} "
              f"{outcomes[-1]['ms'] / 1000.0:.1f}s")
    bad = [o for o in outcomes if o["exit"] != 0]
    print(f"{len(outcomes) - len(bad)}/{len(outcomes)} workloads passed")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
