# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""Memory-retention probe for the H2O groupby workload: fresh processes, several rounds.

One RSS sample in one process cannot prove there is no leak. This probe runs
``--processes`` fresh interpreters; each loads the CSV once, warms up, then runs
``--rounds`` x ``--runs`` Q3 queries (compile -> to_pandas -> dropped) and
records after every round:

  rss_mb        resident set: includes shared pages and allocator retention
  private_mb    private committed bytes (USS-like): what this process owns
  py_current_mb live Python objects (tracemalloc current)
  py_peak_mb    tracemalloc peak since the rounds started

Reading:
  live-memory growth   private_mb and py_current_mb rise every round, with no
                       plateau;
  allocator retention  private_mb moves in the first round(s) and then stays
                       flat while py_current_mb is flat (NumFast's scratch
                       pools are documented as grow-only, docs/API.md
                       "Memory"); a drop is memory handed back, not a leak;
  RSS noise            rss_mb differs from private_mb and varies between fresh
                       processes without a matching private_mb trend.

    python w1_memory_probe.py --csv <csv>                 # one process, JSON
    python w1_memory_probe.py --csv <csv> --processes 3   # three fresh ones
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
import sys
import tracemalloc
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import psutil  # noqa: E402

from common import ms, now, write_json  # noqa: E402

QUERY = ("id3", {"v1": ("sum",), "v3": ("mean",)})
PLATEAU_MB = 2.0  # a per-round change below this is treated as noise


def snapshot() -> dict:
    proc = psutil.Process()
    mi = proc.memory_info()
    private = getattr(mi, "private", None)
    if private is None:  # POSIX
        try:
            private = proc.memory_full_info().uss
        except Exception:  # noqa: BLE001 - fall back to RSS
            private = mi.rss
    cur, peak = tracemalloc.get_traced_memory()
    return {
        "rss_mb": round(mi.rss / 2**20, 2),
        "private_mb": round(private / 2**20, 2),
        "py_current_mb": round(cur / 2**20, 3),
        "py_peak_mb": round(peak / 2**20, 3),
    }


def probe_one(csv: str, rounds: int, runs: int) -> dict:
    import pandas as pd

    import numfast as nf

    t0 = now()
    df = pd.read_csv(csv, engine="pyarrow")
    tbl = nf.from_pandas(df)
    read_conv_ms = ms(t0)
    del df

    run = lambda: tbl.query().group(*QUERY).compile().to_pandas()  # noqa: E731
    run()  # warmup: first-call compile/init is not a round
    gc.collect()

    tracemalloc.start()
    samples = [snapshot()]
    for _ in range(rounds):
        for _ in range(runs):
            res = run()
            del res
        gc.collect()
        samples.append(snapshot())
    tracemalloc.stop()

    priv = [s["private_mb"] for s in samples]
    pyc = [s["py_current_mb"] for s in samples]
    first = priv[1] - priv[0]
    later = [round(priv[i] - priv[i - 1], 2) for i in range(2, len(priv))]
    net_after_first = priv[-1] - priv[1]
    py_growth = pyc[-1] - pyc[0]
    if later and all(d > PLATEAU_MB for d in later):
        verdict = "possible live growth (private rises every round)"
    elif net_after_first <= PLATEAU_MB:
        verdict = "no net growth after the first round (plateau or decline)"
    else:
        verdict = "weak growth, inconclusive (check the raw deltas)"
    return {
        "process_pid": os.getpid(),
        "csv_name": Path(csv).name,
        "rows": int(len(tbl)),
        "read_conv_ms": read_conv_ms,
        "rounds": rounds,
        "runs_per_round": runs,
        "samples": samples,
        "private_first_delta_mb": round(first, 2),
        "private_later_deltas_mb": later,
        "private_net_after_first_mb": round(net_after_first, 2),
        "py_current_growth_mb": round(py_growth, 3),
        "rss_minus_private_mb": [round(s["rss_mb"] - s["private_mb"], 2)
                                 for s in samples],
        "verdict": verdict,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--csv", default=os.environ.get("H2O_CSV"))
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--runs", type=int, default=30)
    ap.add_argument("--processes", type=int, default=1,
                    help="fresh processes to run; >1 aggregates their JSON")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    if not args.csv:
        ap.error("--csv or H2O_CSV is required")

    if args.processes > 1:
        children = []
        for _ in range(args.processes):
            p = subprocess.run(
                [sys.executable, __file__, "--csv", args.csv,
                 "--rounds", str(args.rounds), "--runs", str(args.runs)],
                capture_output=True, text=True, timeout=3600)
            if p.returncode != 0:
                raise SystemExit(f"probe child failed:\n{p.stderr}")
            children.append(json.loads(p.stdout.strip().splitlines()[-1]))
        out = {
            "processes": len(children),
            "rounds": args.rounds,
            "runs_per_round": args.runs,
            "rss_baseline_spread_mb": round(
                max(c["samples"][0]["rss_mb"] for c in children)
                - min(c["samples"][0]["rss_mb"] for c in children), 2),
            "per_process": children,
            "verdicts": [c["verdict"] for c in children],
        }
    else:
        out = probe_one(args.csv, args.rounds, args.runs)

    text = json.dumps(out)
    print(text)
    if args.out:
        write_json(args.out, out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
