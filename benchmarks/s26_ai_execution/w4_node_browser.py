# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""W4 - Node/WASM: an NL request through the workflow to a cross-runtime result.

    NL request -> Data Profile -> verified ingest (NFS v1) -> the accepted
    logical schema exported as a portable fixture -> Node/WASM compute ->
    independent Python check -> Evidence-style report.

The NL request is INTERPRETED ONCE, deterministically, into the declared
query in ``QUERY`` -- no language model is called and none is simulated. The
Node runner never re-infers types: it consumes the manifest exported from the
validated schema. The Browser Worker path is NOT run here and is reported as
unconfirmed rather than claimed.
"""

from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

import numfast as nf

from common import (FIXTURES, RESULTS, check, ensure_ts_runtime, env_meta,
                    fixture, ms, now, reset_tmp, run, write_json)

NL_REQUEST = ("On the orders file, keep rows with amount above 100, add a "
              "column amount2 = amount * 2, and summarise per region: "
              "amount sum/count/mean and amount2 max.")
QUERY = {
    "filter": {"column": "amount", "op": "gt", "value": 100},
    "derives": [{"name": "amount2", "column": "amount", "op": "mul",
                 "value": 2}],
    "group": {"key": "region",
              "aggs": {"amount": ["sum", "count", "mean"],
                       "amount2": ["max"]}},
}


def export_fixture(table, out_dir, rows, schema):
    out_dir.mkdir(parents=True, exist_ok=True)
    cols = []
    for name in table.names:
        s = table.column(name)
        lane = schema.get(name) or s.dtype
        ser = s.to_pandas()
        entry = {"name": name, "logical": lane}
        if lane == "text":
            codes, uniques = pd.factorize(ser, sort=True, use_na_sentinel=True)
            validity = (codes >= 0).astype(np.uint8)
            codes = np.where(codes >= 0, codes, 0).astype(np.int32)
            entry.update(file=f"{name}.bin", validity_file=f"{name}.valid",
                         dictionary_file=f"{name}.dict.json")
            codes.tofile(out_dir / entry["file"])
            validity.tofile(out_dir / entry["validity_file"])
            write_json(out_dir / entry["dictionary_file"],
                       [str(u) for u in uniques])
        elif lane in ("int32", "int64"):
            validity = ser.notna().to_numpy().astype(np.uint8)
            vals = ser.fillna(0).to_numpy().astype(
                np.int32 if lane == "int32" else np.int64)
            entry.update(file=f"{name}.bin", validity_file=f"{name}.valid")
            vals.tofile(out_dir / entry["file"])
            validity.tofile(out_dir / entry["validity_file"])
        elif lane == "bool":
            vals = ser.fillna(False).to_numpy().astype(np.uint8)
            entry.update(file=f"{name}.bin")
            vals.tofile(out_dir / entry["file"])
        else:  # float lanes: NaN stays a VALUE (the engine's float semantics)
            vals = ser.to_numpy(dtype=np.float64 if lane == "float64"
                                else np.float32)
            entry.update(file=f"{name}.bin")
            vals.tofile(out_dir / entry["file"])
        cols.append(entry)
    write_json(out_dir / "manifest.json",
               {"rows": int(rows), "columns": cols, "query": QUERY,
                "note": "exported from the validated NFS v1 dataset; the "
                        "Node runner re-infers nothing"})


def oracle(csv):
    df = pd.read_csv(csv, dtype={"customer": "string", "region": "string",
                                "ts": "string", "note": "string",
                                "order_id": "Int32"})
    df = df[df["amount"] > 100]
    df["amount2"] = df["amount"] * 2
    g = df.groupby("region", sort=True).agg(**{
        "amount.sum": ("amount", "sum"),
        "amount.count": ("amount", "count"),
        "amount.mean": ("amount", "mean"),
        "amount2.max": ("amount2", "max"),
    }).reset_index()
    return g


def main():
    tmp = reset_tmp("w4")
    csv, schema, _ = fixture("orders")
    roots = [str(tmp), str(FIXTURES)]
    cache = str(tmp / "cache")
    checks = []
    timings = {}
    ts = ensure_ts_runtime()
    checks.append(check("ts-runtime-available", not ts.get("error"), ts))

    t0 = now()
    disc = nf.agent_workflow("discover", {"source": csv,
                                         "allowed_roots": roots})
    prof = nf.agent_workflow("profile", {
        "source": csv, "schema": disc["proposed_schema"],
        "allowed_roots": roots, "cache_dir": cache})
    rec = nf.agent_workflow("recommend", {"profile": prof["profile"]})
    pl = nf.agent_workflow("plan_ingest", {
        "profile": prof["profile"],
        "schema_advice": rec["schema_advice"],
        "encoding_advice": rec["encoding_advice"],
        "numeric_advice": rec["numeric_advice"]})
    design = nf.agent_workflow("design_schema", {
        "profile": prof["profile"],
        "schema_advice": rec["schema_advice"],
        "encoding_advice": rec["encoding_advice"],
        "numeric_advice": rec["numeric_advice"], "plan": pl["plan"]})
    nfs = str(tmp / "orders.nfs")
    prep = nf.agent_workflow("prepare", {
        "plan": pl["plan"], "schema_artifact": design["schema_artifact"],
        "out_path": nfs, "source": csv, "format": "csv",
        "schema": disc["proposed_schema"], "cache_dir": cache,
        "allowed_roots": roots, "profile": prof["profile"],
        "profile_id": prof["profile_id"]})
    timings["preflight_ms"] = ms(t0)
    checks.append(check("ingest-roundtrip-exact", prep["roundtrip_exact"]))

    table = nf.open(nfs)
    fx = RESULTS / "w4_fixture"
    export_fixture(table, fx, len(table),
                   {f["name"]: f["logical_type"]
                    for f in design["schema_artifact"]["tables"][0]["fields"]})
    t0 = now()
    res = run(["node", "w4_node.mjs", "--fixture", str(fx),
               "--out", str(RESULTS / "w4_node.json")], timeout=600)
    timings["node_ms"] = ms(t0)
    checks.append(check("node-runner-ok", res["ok"],
                        (res["stderr"] or "")[-500:]))
    if not res["ok"]:
        write_json(RESULTS / "w4_node_browser.json",
                   {"stage": "S26", "kind": "W4-node", "env": env_meta(),
                    "checks": checks, "ok": False,
                    "node": {"code": res["code"],
                             "stderr": res["stderr"][-2000:]}})
        return 1
    node = json.load(open(RESULTS / "w4_node.json", encoding="utf-8"))
    be = node.get("backend") or {}
    checks.append(check("node-compute-is-wasm",
                        be.get("backend") == "wasm"
                        and be.get("runtime") == "node"
                        and be.get("is_worker") is False
                        and ((be.get("dispatch") or {}).get(
                            "kernel_calls") or 0) > 0,
                        be))
    # Negative control: the SAME runner with a swapped expectation must be
    # DETECTED, otherwise the check above proves nothing.
    ctl_out = RESULTS / "w4_node_negative_control.json"
    ctl = run(["node", "w4_node.mjs", "--fixture", str(fx),
               "--out", str(ctl_out), "--expect-backend", "browser-worker"],
              timeout=600)
    ctl_doc = (json.loads(ctl_out.read_text(encoding="utf-8"))
               if ctl_out.exists() else {})
    checks.append(check("swapped-backend-is-detected",
                        ctl["code"] == 3
                        and bool(ctl_doc.get("backend_mismatch_detected"))
                        and (ctl_doc.get("backend_check") or {}).get(
                            "match") is False,
                        {"exit": ctl["code"],
                         "check": ctl_doc.get("backend_check"),
                         "stderr": (ctl["stderr"] or "").strip()[-200:]}))

    want = oracle(csv)
    got = pd.DataFrame(node["result"]["columns"])
    got = got.sort_values("region").reset_index(drop=True)
    ok_values = True
    detail = {}
    for col in want.columns:
        if col not in got:
            ok_values = False
            detail[col] = "missing"
            continue
        if want[col].dtype.kind in "fc":
            a = np.asarray(want[col], dtype=np.float64)
            b = np.asarray(got[col], dtype=np.float64)
            err = float(np.max(np.abs(a - b))) if len(a) else 0.0
            tol = 1e-9 + 1e-9 * float(np.max(np.abs(a))) if len(a) else 1e-9
            detail[col] = {"max_abs_err": err, "tolerance": tol}
            ok_values = ok_values and err <= tol
        else:
            same = list(want[col].astype(str)) == list(got[col].astype(str))
            detail[col] = {"same": same}
            ok_values = ok_values and same
    checks.append(check("independent-python-oracle", ok_values, detail))
    checks.append(check("rows-match", len(got) == len(want),
                        {"node": len(got), "oracle": len(want)}))

    out = {
        "stage": "S26", "kind": "W4-node", "env": env_meta(),
        "nl_request": NL_REQUEST,
        "interpretation": {"declared_query": QUERY,
                           "by": "deterministic mapping, no LLM called"},
        "source": {"csv": csv, "rows": int(len(table))},
        "pipeline": {"discover": disc["stage"],
                     "profile_id": prof["profile_id"],
                     "plan_id": pl["plan_id"],
                     "schema_id": design["schema_artifact"]["schema_id"],
                     "nfs": prep["nfs_identity"]},
        "node": {"runtime": node.get("runtime"),
                 "backend": node.get("backend"),
                 "executorIsWorker": node.get("executorIsWorker"),
                 "backend_negative_control": ctl_doc.get("backend_check"),
                 "table_ms": node.get("table_ms"),
                 "query_ms": node.get("query_ms"),
                 "result_sha256": node.get("result_sha256"),
                 "result": node.get("result"),
                 "versions": node.get("versions")},
        "oracle": want.to_dict(orient="list"),
        "comparison": detail,
        "timings_ms": timings,
        "checks": checks,
        "limitations": [
            "Node computes from the exported logical fixture, not from NFS "
            "v1: the NFS reader is a Python-runtime component.",
            "This is Node/WASM (WasmExecutor, is_worker=false). The Browser "
            "Worker is a different backend and is covered by W5, not here.",
            "The Node result is checked by an independent pandas oracle; "
            "that is differential testing, not a formal proof.",
        ],
        "ok": all(c["ok"] for c in checks),
        "reproduce": "python w4_node_browser.py",
    }
    write_json(RESULTS / "w4_node_browser.json", out)
    print(f"W4 {'OK' if out['ok'] else 'FAIL'} "
          f"({sum(c['ok'] for c in checks)}/{len(checks)} checks) "
          f"node_query={node.get('query_ms'):.1f} ms "
          f"backend={(node.get('backend') or {}).get('backend')} "
          f"runtime={(node.get('backend') or {}).get('runtime')} "
          f"executorIsWorker={node.get('executorIsWorker')}")
    for c in checks:
        if not c["ok"]:
            print("  FAILED:", c)
    return 0 if out["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
