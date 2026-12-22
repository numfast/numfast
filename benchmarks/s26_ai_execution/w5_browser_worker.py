# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""W5 - the real Browser Worker path, end to end in Chromium (Edge).

    unknown CSV -> discovery -> Data Profile -> Ingest Plan -> Logical Schema
    -> NFS v1 (prepared data, exact round trip) -> the accepted logical schema
    exported as a portable fixture -> REAL Browser Worker (main thread ->
    Web Worker, WASM inside the Worker) -> computation -> independent Python
    result check -> Task Specification -> Execution Evidence Report.

The Worker is not simulated and not a label: the page reads
``app.executor.describe()`` (the actual BrowserExecutor), whose ``is_worker``
is ``this._worker instanceof Worker`` and whose worker record is the
capability handshake the Worker itself sent. Node/WASM (W4) is a different
backend and is never counted as Browser Worker evidence.

Run:  python w5_browser_worker.py
"""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd

import numfast as nf

from common import (FIXTURES, RESULTS, check, ensure_ts_runtime, env_meta,
                    fixture, ms, now, read_json, reset_tmp, run, write_json)
from w4_node_browser import export_fixture, oracle

EDGE = "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe"


def _canon(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"),
                      default=str)


def main():
    tmp = reset_tmp("w5")
    csv, schema, _ = fixture("orders")
    roots = [str(tmp), str(FIXTURES)]
    checks, timings = [], {}
    ts = ensure_ts_runtime()
    checks.append(check("ts-runtime-available", not ts.get("error"), ts))

    # -- the same deterministic chain as W1/W4 ----------------------------
    t0 = now()
    disc = nf.agent_workflow("discover", {"source": csv,
                                         "allowed_roots": roots})
    prof = nf.agent_workflow("profile", {
        "source": csv, "schema": schema, "allowed_roots": roots,
        "cache_dir": str(tmp / "cache")})
    rec = nf.agent_workflow("recommend", {"profile": prof["profile"]})
    pl = nf.agent_workflow("plan_ingest", {
        "profile": prof["profile"],
        "schema_advice": rec["schema_advice"],
        "encoding_advice": rec["encoding_advice"],
        "numeric_advice": rec["numeric_advice"]})
    design = nf.agent_workflow("design_schema", {
        "profile": prof["profile"], "schema_advice": rec["schema_advice"],
        "encoding_advice": rec["encoding_advice"],
        "numeric_advice": rec["numeric_advice"], "plan": pl["plan"]})
    nfs = str(tmp / "orders.nfs")
    prep = nf.agent_workflow("prepare", {
        "plan": pl["plan"], "schema_artifact": design["schema_artifact"],
        "out_path": nfs, "source": csv, "format": "csv",
        "schema": disc["proposed_schema"], "cache_dir": str(tmp / "cache"),
        "allowed_roots": roots, "profile": prof["profile"],
        "profile_id": prof["profile_id"]})
    timings["preflight_ms"] = ms(t0)
    checks.append(check("ingest-roundtrip-exact", prep["roundtrip_exact"]))
    checks.append(check("dataset-identity-recorded",
                        str(prep["dataset_id"]).startswith("sha256:")))

    table = nf.open(nfs)
    fx = RESULTS / "w5_fixture"
    export_fixture(table, fx, len(table),
                   {f["name"]: f["logical_type"]
                    for f in design["schema_artifact"]["tables"][0]["fields"]})

    # -- the real browser run --------------------------------------------
    t0 = now()
    raw_out = RESULTS / "w5_browser_worker_raw.json"
    r = run(["node", "w5_browser_run.mjs", "--fixture", str(fx),
             "--out", str(raw_out), "--edge", EDGE], timeout=900)
    timings["browser_ms"] = ms(t0)
    raw = read_json(raw_out) if raw_out.exists() else {}
    checks.append(check("browser-driver-ok", r["ok"] and raw.get("ok"),
                        (raw.get("error") or r["stderr"][-500:])))
    be = raw.get("backend") or {}
    wbe = be.get("worker") or {}
    checks.append(check("browser-executor-is-real-worker",
                        be.get("executor") == "BrowserExecutor"
                        and be.get("is_worker") is True
                        and be.get("worker_handle_is_real_worker") is True,
                        {k: be.get(k) for k in ("executor", "is_worker",
                                               "worker_handle_is_real_worker")}))
    checks.append(check("browser-backend-observed-wasm",
                        be.get("backend") == "wasm"
                        and wbe.get("backend") == "wasm"
                        and wbe.get("abiVersion") == 1
                        and int(wbe.get("funcCount") or 0) > 0,
                        {"main": be.get("backend"), "worker": wbe}))
    checks.append(check("worker-runtime-is-browser-worker",
                        wbe.get("runtime") == "browser-worker"
                        and be.get("runtime") == "browser-main",
                        {"main": be.get("runtime"),
                         "worker": wbe.get("runtime")}))
    checks.append(check("worker-dispatch-observed",
                        int((be.get("dispatch") or {}).get(
                            "requests_sent") or 0) > 0,
                        be.get("dispatch")))
    checks.append(check("executorIsWorker-comes-from-the-executor",
                        raw.get("executorIsWorker") is True
                        and be.get("is_worker") is True
                        and raw.get("executor_describe_available") is True
                        and raw.get("executor_instanceof_browser_executor")
                        is True
                        and be.get("executor") == "BrowserExecutor",
                        {"executorIsWorker": raw.get("executorIsWorker"),
                         "executor_at_start": raw.get("executor_at_start"),
                         "describe_available": raw.get(
                             "executor_describe_available"),
                         "instanceof_BrowserExecutor": raw.get(
                             "executor_instanceof_browser_executor")}))

    # -- independent result check ----------------------------------------
    want = oracle(csv)
    got = pd.DataFrame((raw.get("result") or {}).get("columns") or {})
    got = got.sort_values("region").reset_index(drop=True) if len(got) else got
    ok_values, detail = True, {}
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
                        {"browser": len(got), "oracle": len(want)}))

    # -- Task Specification ----------------------------------------------
    a = nf.get_kernel().alias
    spec = a["aw_task_spec"](
        task_id="w5.browser",
        source={"kind": "file", "path": csv, "format": "csv",
                "sha256": disc["source"]["sha256"]},
        profile={"id": prof["profile_id"],
                 "mode": prof["profile"].get("mode"),
                 "exactness": prof["profile"].get("exactness")},
        schema={"id": design["schema_artifact"]["schema_id"],
                "fields": {f["name"]: f["logical_type"]
                           for f in design["schema_artifact"]["tables"][0][
                               "fields"]}},
        ingest_plan={"id": pl["plan_id"],
                     "plan_version": pl["plan"]["plan_version"],
                     "storage_profile": pl["plan"]["storage_profile"]["name"]},
        dataset={"nfs_path": nfs, "dataset_id": prep["dataset_id"],
                 "rows": prep["execution"]["rows"]},
        operations=[
            {"id": "f1", "kind": "filter", "depends_on": [],
             "params": {"expr": {"op": "gt", "args": [
                 {"col": "amount"}, {"lit": 100}]}}},
            {"id": "d1", "kind": "derive", "depends_on": ["f1"],
             "params": {"name": "amount2", "expr": {
                 "op": "mul", "args": [{"col": "amount"}, {"lit": 2}]}}},
            {"id": "g1", "kind": "group", "depends_on": ["d1"],
             "params": {"keys": ["region"],
                        "aggs": {"amount": ["sum", "count", "mean"],
                                 "amount2": ["max"]}}}],
        compute={"allowed_backends": ["cpu"], "backend_policy": "auto",
                 "memory_budget_bytes": 1 << 30, "cache": {"policy": "off"},
                 "adaptive": {"enabled": False, "policy": "off"}, "seed": 42},
        semantics={"null": "skip-null-measures", "nan": "propagate",
                   "precision": {"float": "float64", "tolerance": None,
                                 "lossy_allowed": False}},
        validation={"requirements": ["structural", "contract",
                                     "differential"],
                    "oracle": {"kind": "pandas-csv", "source": csv,
                               "atol": 1e-9, "rtol": 1e-9},
                    "properties": []},
        security={"allowed_roots": roots,
                  "operation_allowlist": ["filter", "derive", "group"],
                  "max_rows": 10_000_000, "max_memory_bytes": 1 << 30,
                  "max_operations": 32})
    sv = a["aw_validate"](spec)
    checks.append(check("task-spec-valid", sv["valid"], sv["errors"]))

    # -- Evidence Report --------------------------------------------------
    out_sha = "sha256:" + hashlib.sha256(_canon(
        (raw.get("result") or {}).get("columns") or {}).encode()).hexdigest()
    ev = a["aw_evidence_build"](
        task_id="w5.browser", spec_version=spec["spec_version"],
        spec_digest=spec["digest"], input_identity=spec["source"],
        profile_id=prof["profile_id"], ingest_plan_id=pl["plan_id"],
        nfs_identity=prep["nfs_identity"],
        schema_artifact_id=design["schema_artifact"]["schema_id"],
        operation_contracts=[{"id": o["id"], "kind": o["kind"]}
                             for o in spec["operations"]],
        execution_graph={"representation":
                         "Browser Worker request stream (WorkerExecutor)",
                         "nodes": [{"op": o["kind"], "id": o["id"]}
                                   for o in spec["operations"]],
                         "requests_sent": (be.get("dispatch") or {}).get(
                             "requests_sent")},
        backend={"chosen": "wasm", "used": ["wasm"],
                 "executor": "BrowserExecutor",
                 "executorIsWorker": raw.get("executorIsWorker"),
                 "observed": be, "observed_from":
                 "app.executor.describe() after the query, in the page",
                 "node_wasm_is_not_this": "W4 runs WasmExecutor in Node with "
                                          "is_worker=False; this run is the "
                                          "Browser Worker"},
        cost={"estimate": None, "measured_ms": raw.get("query_ms"),
              "basis": "measured in the browser"},
        cache_decisions={}, stages=[{"stage": "browser-query", "ok": True}],
        timings={"app_start_ms": raw.get("app_start_ms"),
                 "query_ms": raw.get("query_ms"),
                 "browser_total_ms": timings.get("browser_ms")},
        peak_rss_bytes=None,
        output_schema=[{"name": k, "dtype": str(v.dtype)}
                       for k, v in got.items()],
        output_checksum={"algorithm": "sha256", "digest": out_sha,
                         "exact": True},
        validation={"structural": {"ran": True, "passed": raw.get("ok")},
                    "contract": {"ran": True, "passed": sv["valid"]},
                    "differential": {"ran": True, "passed": ok_values,
                                     "detail": detail},
                    "formal_proof": {"ran": False, "claimed": False,
                                     "why": "ordinary testing is not a "
                                            "formal proof"}},
        warnings=[], limitations=[
            "the browser computes from the exported logical fixture, not "
            "from NFS v1: the NFS reader is a Python-runtime component",
            "the pandas oracle is an independent implementation, not a proof",
            "peak RSS is not measured in the browser (None, never a fake 0)"],
        metadata={"browser": raw.get("browser_version"),
                  "runtime": raw.get("runtime")})
    ev_check = a["aw_evidence_check"](ev)
    checks.append(check("evidence-report-valid", ev_check["valid"],
                        ev_check["errors"]))
    ev_path = RESULTS / "artifacts" / "w5_evidence.json"
    write_json(ev_path, ev)
    rep = nf.agent_workflow("report", {"path": str(ev_path),
                                       "allowed_roots": [str(RESULTS)]})
    checks.append(check("report-reads-the-evidence-back",
                        rep.get("found") is True
                        and (rep.get("check") or {}).get("valid") is True,
                        {"found": rep.get("found"),
                         "check": rep.get("check")}))

    out = {"stage": "S26", "kind": "W5-browser-worker", "env": env_meta(),
           "edge": EDGE, "source": {"csv": csv, "rows": int(len(table))},
           "pipeline": {"profile_id": prof["profile_id"],
                        "plan_id": pl["plan_id"],
                        "schema_id": design["schema_artifact"]["schema_id"],
                        "nfs": prep["nfs_identity"]},
           "browser": {"version": raw.get("browser_version"),
                       "executor": be.get("executor"),
                       "executorIsWorker": raw.get("executorIsWorker"),
                       "main_runtime": be.get("runtime"),
                       "worker": wbe,
                       "dispatch": be.get("dispatch"),
                       "app_start_ms": raw.get("app_start_ms"),
                       "query_ms": raw.get("query_ms")},
           "comparison": detail, "oracle": want.to_dict(orient="list"),
           "backend_is_browser_worker": bool(
               be.get("is_worker") and wbe.get("runtime") == "browser-worker"),
           "backend_is_node_wasm": False,
           "task_spec_valid": sv["valid"],
           "evidence": ev, "evidence_check": ev_check,
           "timings_ms": timings, "checks": checks,
           "ok": all(c["ok"] for c in checks),
           "reproduce": "python w5_browser_worker.py"}
    write_json(RESULTS / "w5_browser_worker.json", out)
    print(f"W5 {'OK' if out['ok'] else 'FAIL'} "
          f"({sum(c['ok'] for c in checks)}/{len(checks)} checks) "
          f"worker_runtime={wbe.get('runtime')} "
          f"executorIsWorker={raw.get('executorIsWorker')} "
          f"query={raw.get('query_ms')} ms")
    for c in checks:
        if not c["ok"]:
            print("  FAILED:", c)
    return 0 if out["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
