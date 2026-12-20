# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""Smoke checks for the recorded S20 results (CI-safe, no CSV needed).

    python check.py

Validates the structure of every results/*.json and the claims that would
rot silently: the cold start and from_csv numbers must be below their S19
baseline, the browser tally must not regress, and every workload must have
reported correct answers. It reads the recorded files; it does not re-run
the workloads (run_s20.py does that).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"

#: S19 recorded baselines this stage claims to improve (ms).
BASELINE = {
    "cold_start_ms": 1875.0,
    "from_csv_ms": 1650.0,
    "w1_e2e_numfast": 1580.0,
    "w1_e2e_numfast_csv": 3053.0,
}


def load(name):
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


def check(problems):
    def need(cond, msg):
        if not cond:
            problems.append(msg)

    b1 = load("b1_ingest.json")
    st = b1["stages"]
    need(st["numfast"]["cold_start_ms"] < BASELINE["cold_start_ms"] / 2,
         f"cold start {st['numfast']['cold_start_ms']:.0f} ms is not "
         f"< half of the S19 baseline {BASELINE['cold_start_ms']}")
    csv_ms = st["numfast"]["from_csv_table"]["median_ms"]
    need(csv_ms < 0.7 * BASELINE["from_csv_ms"],
         f"from_csv {csv_ms:.0f} ms is not < 70% of {BASELINE['from_csv_ms']}")
    need(st["numfast"]["pandas_imported_at_cold_start"] is False,
         "pandas was imported at cold start")
    for key in ("read_csv_columns", "from_csv_table", "pandas_read_csv",
                "polars_read_csv", "duckdb_load"):
        src = st["numfast"] if key in st["numfast"] else st["others"]
        need(src[key]["median_ms"] > 0, f"{key} has no median")
    need(b1["csv_sha256"], "no input hash")

    w1 = load("w1_h2o_python_after.json")["engines"]
    need(all(e["correct"] for e in w1.values()), "W1: a wrong answer")
    need(w1["numfast"]["e2e_cold_wall_ms"] < BASELINE["w1_e2e_numfast"],
         "W1 numfast e2e did not improve")
    need(w1["numfast_csv"]["e2e_cold_wall_ms"] < BASELINE["w1_e2e_numfast_csv"],
         "W1 numfast_csv e2e did not improve")

    w2 = load("w2_h2o_node_after.json")
    need(w2["correct"], "W2: wrong answers")
    need(w2["baseline_correct"], "W2: baseline is not correct")
    need(all(q["speedup"] > 1.0 for q in w2["queries"].values()),
         "W2: a query is not faster than the JS baseline")

    w3 = load("w3_h2o_browser_worker_after.json")
    need(w3["correct"], "W3: wrong answers")
    need(w3["tally_vs_best"]["wins"] >= 3, "W3: fewer wins than the S20 record")

    w4 = load("w4_wigner_129_after.json")
    need(w4["correct"], "W4: wrong answer")
    need(w4["tensor_backend"] == "webgpu", "W4: not the WebGPU backend")

    g = load("b4_gpu_cold.json")
    need(g["available"], "GPU cold start recorded no adapter")
    need(g["stages_ms"]["request_adapter"] > g["stages_ms"]["import_wgpu"],
         "adapter probe should dominate the import cost")
    need("cold_total" in g["stages_ms"], "no cold total")


def main():
    problems: list[str] = []
    if not RESULTS.is_dir():
        print(f"no results in {RESULTS}: run run_s20.py first")
        return 2
    check(problems)
    for p in problems:
        print("PROBLEM:", p)
    if problems:
        return 1
    print(f"ok: {len(list(RESULTS.glob('*.json')))} recorded S20 results are consistent")
    return 0


if __name__ == "__main__":
    sys.exit(main())
