# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""W4 -- source choice: CSV / prepared NFS / prepared representation / RAM.

For each size the four ways to get the same table are measured, the measured
costs are handed to the adaptive planner (``adaptive_source``), and the
option it chooses is then actually executed and timed again:

  csv        pandas read_csv + nf.from_pandas
  nfs        nf.open on the prepared NFS v1 file
  prepared   nf.cache_open on a managed cache entry (source hashed each open)
  memory     nf.from_pandas of an already resident DataFrame

The artifact records every option, the choice, its reason, the actual cost
of the chosen path and the answer digest of every option (the choice must
never change the data). No cold-disk claim: the OS file cache is warm.
"""
import argparse
import os
import shutil
import sys

import numpy as np
import pandas as pd

import common as C


def _paths(rows):
    return C.artifacts("w4_s24", rows)


def _digest(table):
    return C.answer_sha(table.to_pandas()[["price", "volume"]])


def measure(rows):
    import numfast as nf
    p = _paths(rows)
    csv, nfs, cache = p["csv"], p["nfs"], p["cache"]
    shutil.rmtree(cache, ignore_errors=True)
    mb = os.path.getsize(csv) / 1e6
    df = pd.read_csv(csv, parse_dates=["ts"])
    ip = {"schema": {"ts": "timestamp", "price": "float64",
                     "volume": "float64", "symbol": "int32"}}
    nf.prepare(str(csv), import_params=ip, cache_dir=str(cache))
    funcs = {
        "csv": lambda: nf.from_pandas(pd.read_csv(csv, parse_dates=["ts"])),
        "nfs": lambda: nf.open(str(nfs)),
        "prepared": lambda: nf.cache_open(str(csv), import_params=ip,
                                         cache_dir=str(cache)),
        "memory": lambda: nf.from_pandas(df),
    }
    opts, digests, frames = [], {}, {}
    for kind, fn in funcs.items():
        reps = []
        for _ in range(3):
            ms, table = C.time_call(fn)
            reps.append(ms)
        opts.append({"kind": kind, "ms": round(C.median(reps), 3),
                     "mb": round(mb, 3), "bytes": int(mb * 1e6),
                     "available": True})
        digests[kind] = _digest(table)
        frames[kind] = table.to_pandas()[["price", "volume"]]
    # Exact digest equality is expected between csv/nfs/memory (one parser:
    # pandas). The prepared path re-parses the CSV with ColumnarIO's exact
    # decimal reader, so its last bits may differ by <1 ulp -- recorded as a
    # number, not hidden behind an "agree" flag.
    ref = frames["memory"]
    diffs, ulps = {}, {}
    for kind, fr in frames.items():
        worst_abs, worst_ulp = 0.0, 0.0
        for col in ("price", "volume"):
            a = ref[col].to_numpy(dtype=float)
            b = fr[col].to_numpy(dtype=float)
            m = ~(np.isnan(a) | np.isnan(b))
            if not m.any():
                continue
            scale = max(float(np.max(np.abs(a[m]))), 1.0)
            d = float(np.max(np.abs(a[m] - b[m])))
            worst_abs = max(worst_abs, d)
            # ulp error relative to the column's magnitude: the honest
            # measure when a value sits near zero (a relative error there
            # says nothing about precision).
            worst_ulp = max(worst_ulp, d / (np.finfo(float).eps * scale))
        diffs[kind] = worst_abs
        ulps[kind] = worst_ulp
    decision = nf.get_kernel().alias["adaptive_source"](opts)
    chosen = decision.get("chosen")
    # Actually execute the chosen path once more and time it.
    actual_ms, actual = C.time_call(funcs[chosen])
    return {
        "rows": rows, "mb": round(mb, 3),
        "options": opts, "decision": decision, "chosen": chosen,
        "actual_chosen_ms": round(actual_ms, 3),
        "chosen_digest": _digest(actual),
        "digests": digests,
        "digests_agree": len(set(digests.values())) == 1,
        "max_abs_diff_vs_memory": {k: float(v) for k, v in diffs.items()},
        "max_ulp_error_vs_memory": {k: float(v) for k, v in ulps.items()},
        "values_agree_within_few_ulps": all(v <= 8.0 for v in ulps.values()),
        "best_ms": min(o["ms"] for o in opts),
        "regret": round((actual_ms - min(o["ms"] for o in opts))
                        / min(o["ms"] for o in opts), 4),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rows", default="1000000,4000000")
    a = ap.parse_args()
    out = {"workload": "W4-source-choice", "env": C.env_meta(),
           "rows": [int(x) for x in a.rows.split(",")], "cases": []}
    for rows in out["rows"]:
        out["cases"].append(measure(rows))
        c = out["cases"][-1]
        print(f"  {rows}: chosen {c['chosen']} "
              f"{c['actual_chosen_ms']:.0f} ms (best {c['best_ms']:.0f}), "
              f"digests agree {c['digests_agree']}", flush=True)
    out["all_digests_agree"] = all(c["digests_agree"] for c in out["cases"])
    out["all_values_agree_within_few_ulps"] = all(
        c["values_agree_within_few_ulps"] for c in out["cases"])
    out["digest_note"] = ("prepared re-parses the CSV with ColumnarIO's exact "
                          "decimal reader; pandas (csv/nfs/memory) keeps "
                          "fewer digits for some values -- see "
                          "max_ulp_error_vs_memory")
    C.write_json(C.ROOT / "results" / "w4_source_choice.json", out)


if __name__ == "__main__":
    main()
