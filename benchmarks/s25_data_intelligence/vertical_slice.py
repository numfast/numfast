# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""S25 vertical slice: source -> intelligence -> Ingest Plan -> NFS v1
-> Planner -> correct compute result.

The whole preflight plus the compute hand-off, through the PUBLIC numfast
API only:

    CSV -> nf.ingest_plan (profile, schema, encoding, trials, plan,
                            validation, NFS v1 write, round trip)
        -> nf.open (the prepared NFS v1 file)
        -> Chain query with compile(adaptive=True)   (the Planner decides)
        -> result compared to the pandas oracle.

Writes results/vertical_slice.json. Any mismatch is an assertion failure.
"""

import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(HERE)), "src"))

import numfast as nf  # noqa: E402

from common import RESULTS, build, env_meta, now, ms, tmp_root, write_json  # noqa: E402


def write_csv(path, recs):
    import datetime
    cols = list(recs["columns"])
    with open(path, "w", encoding="utf-8", newline="") as fh:
        fh.write(",".join(cols) + "\n")
        n = recs["row_count"]
        for r in range(n):
            cells = []
            for c in cols:
                rec = recs["columns"][c]
                if rec["validity"] is not None and not rec["validity"][r]:
                    cells.append("")
                    continue
                v = rec["values"][r]
                if rec["logical"] == "bool":
                    cells.append("true" if bool(v) else "false")
                elif rec["logical"] == "timestamp":
                    dt = (datetime.datetime(1970, 1, 1)
                          + datetime.timedelta(microseconds=int(v)))
                    cells.append(dt.isoformat(sep=" "))
                elif isinstance(v, (np.floating, float)):
                    cells.append(repr(float(v)))
                else:
                    cells.append(str(v))
            fh.write(",".join(cells) + "\n")


def main():
    import shutil
    tmp = tmp_root() / "slice"
    # A fresh scratch cache: a reused profile deliberately does not re-read the
    # source, and this slice must exercise the whole read+plan+write path.
    shutil.rmtree(tmp / "cache", ignore_errors=True)
    shutil.rmtree(tmp / "trials", ignore_errors=True)
    tmp.mkdir(parents=True, exist_ok=True)
    csv = os.path.join(tmp, "mixed.csv")
    nfs = os.path.join(tmp, "mixed.nfs")
    recs = build("mixed_types", n=30_000)
    write_csv(csv, recs)
    schema = {c: r["logical"] for c, r in recs["columns"].items()}
    out = {"stage": "S25", "kind": "vertical_slice", "env": env_meta(),
           "source": {"csv": csv, "rows": recs["row_count"],
                      "columns": list(schema), "schema": schema}}
    t0 = now()
    plan_res = nf.ingest_plan(
        csv, format="csv", schema=schema,
        workload={"predicates": ["t"], "groupby": ["t"], "time_range": True},
        out_path=nfs, trial_tmp_dir=os.path.join(tmp, "trials"),
        cache_dir=os.path.join(tmp, "cache"), budget_bytes=1 << 22)
    out["plan_ms"] = ms(t0)
    out["stages"] = [(s["stage"], s["ok"]) for s in plan_res["stages"]]
    assert plan_res["validation"]["valid"], plan_res["validation"]["errors"]
    assert plan_res["execution"]["verification"]["exact"]
    out["plan"] = {
        "digest": plan_res["plan"]["digest"],
        "storage_profile": plan_res["plan"]["storage_profile"]["name"],
        "decision": plan_res["plan"]["storage_profile"]["decision"],
        "sort_key": plan_res["plan"]["storage_profile"]["sort_key"],
        "expected_disk_bytes": plan_res["plan"]["totals"]["expected_disk_bytes"],
        "file_bytes": plan_res["execution"]["bytes"],
        "trials_best": (plan_res["trials"] or {}).get("best"),
    }
    # -- the compute hand-off: open the prepared file, run a real query ------
    t = nf.open(nfs)
    app = nf.app()
    t0 = now()
    chain = (t.query()
             .filter(app.c("f") > 0)
             .group("t", {"f": ("sum", "count"), "i": ("mean",)}))
    got = chain.compile(adaptive=True).to_pandas()
    out["query_ms"] = ms(t0)
    try:
        report = chain.adaptive_report()
        out["adaptive"] = {k: report.get(k) for k in
                           ("profile", "staleness", "horizon", "budget")
                           if isinstance(report, dict)}
    except Exception as e:  # noqa: BLE001 - the ledger is optional evidence
        out["adaptive"] = {"error": f"{type(e).__name__}: {e}"}
    # -- oracle --------------------------------------------------------------
    df = pd.read_csv(csv, dtype={"t": str})
    want = (df[df["f"] > 0]
            .groupby("t", as_index=False)
            .agg(**{"f.sum": ("f", "sum"), "f.count": ("f", "count"),
                    "i.mean": ("i", "mean")})
            .sort_values("t").reset_index(drop=True))
    got = got.sort_values("t").reset_index(drop=True)
    pd.testing.assert_frame_equal(got, want, check_dtype=False,
                                  check_exact=False, rtol=1e-9, atol=1e-9)
    out["result"] = {"rows": int(len(got)), "columns": list(got.columns),
                     "matched_oracle": True,
                     "groups": int(got.shape[0])}
    path = write_json(RESULTS / "vertical_slice.json", out)
    print(f"vertical slice OK: {path}")
    print(f"  profile={out['plan']['storage_profile']} "
          f"file={out['plan']['file_bytes']} bytes "
          f"query={out['query_ms']:.1f} ms groups={out['result']['groups']}")
    return out


if __name__ == "__main__":
    main()
