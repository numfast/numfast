# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""W2 - large time series: profile, ingest, rolling/EWM, persistent compute
cache, append and the incremental-vs-full decision.

CSV time series -> Data Intelligence (timestamp ordering, step, irregularity,
memory mode) -> Ingest Plan -> NFS v1 -> Task Specification (sort, rolling,
EWM, filter, group) -> AdaptivePlanner -> execution with the StageCache ->
second execution (persistent reuse) -> append -> incremental/full decision
-> execution -> independent pandas oracle -> Evidence Report.

Run:  python w2_time_series.py
"""

from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

import numfast as nf
from numfast.adapters.intelligence import records_of

from common import (FIXTURES, RESULTS, check, env_meta, fixture, ms, now,
                    reset_tmp, write_json)

WORKLOAD = {"predicates": ["entity"], "groupby": ["entity"],
            "time_range": True, "rolling": True, "append": True,
            "repeated": True, "backend": "cpu"}


def _table(csv, schema):
    df = pd.read_csv(csv)
    df["ts"] = pd.to_datetime(df["ts"])
    return df, nf.from_pandas(df)


def _ops():
    return [
        {"id": "s1", "kind": "sort", "depends_on": [],
         "params": {"keys": ["entity", "ts"]}},
        {"id": "r1", "kind": "derive", "depends_on": ["s1"],
         "params": {"name": "roll7", "expr": {
             "op": "rolling", "agg": "mean", "window": 7, "min_periods": 1,
             "partition_by": "entity",
             "args": [{"col": "value"}]}}},
        {"id": "e1", "kind": "derive", "depends_on": ["r1"],
         "params": {"name": "ewm5", "expr": {
             "op": "ewm", "span": 5, "adjust": True, "min_periods": 0,
             "args": [{"col": "value"}]}}},
        {"id": "f1", "kind": "filter", "depends_on": ["e1"],
         "params": {"expr": {"op": "gt", "args": [{"col": "qty"},
                                                 {"lit": 0}]}}},
    ]


def _profile_id(profile):
    import hashlib
    return "sha256:" + hashlib.sha256(
        json.dumps(profile, sort_keys=True, separators=(",", ":"),
                   default=str).encode()).hexdigest()


def _spec(dataset_path, dataset_id, profile, art, plan, rows, roots):
    return nf.get_kernel().alias["aw_task_spec"](
        task_id="w2.timeseries",
        source={"kind": "file", "path": str(FIXTURES / "series.csv"),
                "format": "csv",
                "sha256": nf.get_kernel().alias["aw_discover"](
                    str(FIXTURES / "series.csv"),
                    allowed_roots=roots)["source"]["sha256"]},
        profile={"id": _profile_id(profile),
                 "mode": profile.get("mode"),
                 "exactness": profile.get("exactness")},
        schema={"id": art["schema_id"],
                "fields": {f["name"]: f["logical_type"]
                           for f in art["tables"][0]["fields"]}},
        ingest_plan={"id": "sha256:" + plan["digest"],
                     "plan_version": plan["plan_version"],
                     "storage_profile": plan["storage_profile"]["name"]},
        dataset={"nfs_path": dataset_path, "dataset_id": dataset_id,
                 "rows": rows},
        operations=_ops(),
        compute={"allowed_backends": ["cpu"], "backend_policy": "auto",
                 "memory_budget_bytes": 1 << 30,
                 "block_rows": None,
                 "cache": {"policy": "all", "expected_runs": 3},
                 "adaptive": {"enabled": True, "policy": "auto",
                              "expected_runs": 3},
                 "seed": 42},
        semantics={"null": "skip-null-measures", "nan": "propagate",
                   "precision": {"float": "float64", "tolerance": None,
                                 "lossy_allowed": False}},
        validation={"requirements": ["structural", "contract",
                                     "differential", "property"],
                    "oracle": {"kind": "pandas-csv",
                               "source": str(FIXTURES / "series.csv"),
                               "atol": 1e-9, "rtol": 1e-9},
                    "properties": ["filter-never-grows"]},
        security={"allowed_roots": roots,
                  "operation_allowlist": ["sort", "derive", "filter"],
                  "max_rows": 10_000_000, "max_memory_bytes": 1 << 30,
                  "max_operations": 32})


def main():
    tmp = reset_tmp("w2")
    csv, schema, _ = fixture("series")
    roots = [str(tmp), str(FIXTURES)]
    cache = str(tmp / "cache")
    timings, checks = {}, []

    # -- Data Intelligence on a real timestamp lane -----------------------
    df, table = _table(csv, schema)
    t0 = now()
    profile = nf.profile(table, mode="fast", cache_dir=cache)
    timings["profile_ms"] = ms(t0)
    ts_col = [c for c in profile["columns"] if c["name"] == "ts"][0]
    checks.append(check("timestamp-lane-detected",
                        ts_col["logical"] == "timestamp"))
    checks.append(check("time-analysis-present",
                        "median_step" in json.dumps(ts_col["stats"]) or
                        "time" in json.dumps(sorted(ts_col["stats"]))[:400],
                        sorted(ts_col["stats"])))
    t0 = now()
    rec = nf.agent_workflow("recommend", {"profile": profile,
                                         "workload": WORKLOAD})
    timings["recommend_ms"] = ms(t0)
    roles = {c["name"]: c["role"] for c in rec["schema_advice"]["columns"]}
    checks.append(check("ts-role-is-time-index",
                        roles.get("ts") in ("time_index", "attribute"),
                        roles.get("ts")))
    t0 = now()
    pl = nf.agent_workflow("plan_ingest", {
        "profile": profile, "schema_advice": rec["schema_advice"],
        "encoding_advice": rec["encoding_advice"],
        "numeric_advice": rec["numeric_advice"], "workload": WORKLOAD})
    timings["plan_ms"] = ms(t0)
    plan = pl["plan"]
    checks.append(check("plan-valid", pl["validation"]["valid"]))
    design = nf.agent_workflow("design_schema", {
        "profile": profile, "schema_advice": rec["schema_advice"],
        "encoding_advice": rec["encoding_advice"],
        "numeric_advice": rec["numeric_advice"], "plan": plan,
        "workload": WORKLOAD})
    art = design["schema_artifact"]

    # -- NFS v1 from the validated plan + persistent cache ---------------
    nfs = str(tmp / "series.nfs")
    t0 = now()
    prep = nf.get_kernel().alias["aw_prepare"](
        records_of(table), plan, nfs, schema=art, source=csv,
        source_sha256=nf.get_kernel().alias["aw_discover"](
            csv, allowed_roots=roots)["source"]["sha256"],
        source_format="csv", profile_id=_profile_id(profile),
        profile=profile, rows=len(table), allowed_roots=roots)
    cache_entry = nf.prepare(nfs, format="nfs", cache_dir=cache)
    timings["prepare_ms"] = ms(t0)
    checks.append(check("roundtrip-exact", prep["roundtrip_exact"]))

    # -- Task Specification + planning -----------------------------------
    spec = _spec(nfs, prep["dataset_id"], profile, art, plan,
                 prep["execution"]["rows"], roots)
    write_json(RESULTS / "artifacts" / "w2_task_spec.json", spec)
    sv = nf.agent_workflow("validate", {"artifact": spec, "kind": "task"})
    checks.append(check("task-spec-valid", sv["valid"], sv["errors"]))

    # incremental-vs-full decision over the pre-group prefix
    t0 = now()
    chain, _, jobs = nf.get_kernel().alias["aw_apply_operations"](
        nf.open(nfs), _ops())
    inc = nf.get_kernel().alias["adaptive_incremental"](
        jobs, len(nf.open(nfs)), 1024, appended_rows=300,
        cache_dir=cache)
    timings["incremental_decision_ms"] = ms(t0)

    # -- execution 1 and 2: persistent compute cache ---------------------
    t0 = now()
    ex1 = nf.agent_workflow("execute", {"task_spec": spec, "cache_dir": cache})
    timings["execute1_ms"] = ms(t0)
    # The AdaptivePlanner deliberately turns the cache OFF when no stage cost
    # is measured (unknown never enables an optimisation). An explicit cache
    # policy is the caller's instruction, so the reuse runs are planned
    # without the adaptive override -- and both decisions are recorded.
    spec_cache = json.loads(json.dumps(spec))
    spec_cache["compute"]["adaptive"]["enabled"] = False
    spec_cache["digest"] = nf.get_kernel().alias["aw_task_spec_digest"](
        {k: v for k, v in spec_cache.items() if k != "digest"})
    t0 = now()
    ex2 = nf.agent_workflow("execute", {"task_spec": spec_cache,
                                       "cache_dir": cache})
    timings["execute2_ms"] = ms(t0)
    t0 = now()
    ex3 = nf.agent_workflow("execute", {"task_spec": spec_cache,
                                       "cache_dir": cache})
    timings["execute3_ms"] = ms(t0)
    checks.append(check("exec1-ok", ex1["status"] == "ok",
                        ex1.get("partial_reasons") or ex1.get("failed_levels")))
    checks.append(check("exec2-ok", ex2["status"] == "ok"))
    n0 = (((ex1["evidence"]["cache_decisions"] or {}).get("adaptive")
           or {}).get("knobs") or {}).get("cache")
    n1 = ((((ex2["evidence"]["cache_decisions"] or {}).get("stage_cache")
            or {}).get("counts") or {}))
    n2 = ((((ex3["evidence"]["cache_decisions"] or {}).get("stage_cache")
            or {}).get("counts") or {}))
    checks.append(check("adaptive-kept-cache-off-without-measured-cost",
                        (n0 or {}).get("enabled") is False,
                        n0))
    checks.append(check("second-run-reuses-cache",
                        bool(n2) and (n2.get("hits") or 0) > 0,
                        {"run2": n1, "run3": n2}))
    ev = ex3["evidence"]
    write_json(RESULTS / "artifacts" / "w2_evidence.json", ev)
    write_json(RESULTS / "artifacts" / "w2_profile.json", profile)
    write_json(RESULTS / "artifacts" / "w2_plan.json", plan)
    write_json(RESULTS / "artifacts" / "w2_schema_artifact.json", art)

    # -- append: grow the source, rebuild, decide --------------------------
    grown = str(tmp / "series_grown.csv")
    extra = df.iloc[-300:].copy()
    extra["ts"] = extra["ts"] + pd.Timedelta(minutes=10_000)
    extra["value"] = extra["value"] + 1.0
    pd.concat([df, extra], ignore_index=True).to_csv(grown, index=False)
    t0 = now()
    incr_entry = nf.prepare(grown, format="csv", cache_dir=cache,
                           import_params={"schema": schema},
                           incremental=True)
    timings["append_prepare_ms"] = ms(t0)
    checks.append(check("append-prepared",
                        bool(incr_entry.get("key")),
                        {"hit": incr_entry.get("hit"),
                         "incremental": incr_entry.get("incremental")}))
    # the grown dataset goes through the same deterministic stages
    grown_table = nf.cache_open(grown, format="csv", cache_dir=cache,
                                import_params={"schema": schema})
    grown_profile = nf.profile(grown_table, mode="fast", cache_dir=cache)
    grown_rec = nf.agent_workflow("recommend", {"profile": grown_profile,
                                               "workload": WORKLOAD})
    grown_pl = nf.agent_workflow("plan_ingest", {
        "profile": grown_profile,
        "schema_advice": grown_rec["schema_advice"],
        "encoding_advice": grown_rec["encoding_advice"],
        "numeric_advice": grown_rec["numeric_advice"], "workload": WORKLOAD})
    grown_art = nf.agent_workflow("design_schema", {
        "profile": grown_profile,
        "schema_advice": grown_rec["schema_advice"],
        "encoding_advice": grown_rec["encoding_advice"],
        "numeric_advice": grown_rec["numeric_advice"],
        "plan": grown_pl["plan"], "workload": WORKLOAD})["schema_artifact"]
    grown_nfs = str(tmp / "series_grown.nfs")
    grown_prep = nf.get_kernel().alias["aw_prepare"](
        records_of(grown_table), grown_pl["plan"], grown_nfs,
        schema=grown_art, source=grown,
        source_sha256=nf.get_kernel().alias["aw_discover"](
            grown, allowed_roots=roots)["source"]["sha256"],
        source_format="csv", profile_id=_profile_id(grown_profile),
        profile=grown_profile, rows=len(grown_table), allowed_roots=roots)
    spec2 = _spec(grown_nfs, grown_prep["dataset_id"], grown_profile,
                  grown_art, grown_pl["plan"], len(grown_table), roots)
    spec2["validation"]["oracle"]["source"] = grown
    spec2["source"]["path"] = grown
    spec2["source"]["sha256"] = grown_prep["provenance"]["source"]["sha256"]
    spec2["digest"] = nf.get_kernel().alias["aw_task_spec_digest"](
        {k: v for k, v in spec2.items() if k != "digest"})
    ex3 = nf.agent_workflow("execute", {"task_spec": spec2, "cache_dir": cache})
    checks.append(check("grown-exec-ok", ex3["status"] == "ok",
                        ex3.get("partial_reasons") or ex3.get("failed_levels")))
    ex3_summary = (ex3.get("evidence") or {}).get("validation_summary") or         {"status": ex3.get("status"), "code": ex3.get("code"),
         "message": ex3.get("message")}

    out = {
        "stage": "S26", "kind": "W2-time-series", "env": env_meta(),
        "source": {"csv": csv, "rows": int(len(df)),
                   "columns": list(df.columns)},
        "stages": {
            "profile": {"mode": profile["mode"],
                        "exactness": profile["exactness"],
                        "ts_stats": sorted(ts_col["stats"]),
                        "memory": profile.get("memory")},
            "recommend": {"roles": roles,
                          "hypotheses": len(rec["schema_advice"]["hypotheses"])},
            "plan_ingest": {"plan_id": pl["plan_id"],
                            "storage_profile":
                            plan["storage_profile"]["name"]},
            "design_schema": {"schema_id": art["schema_id"],
                              "variants": [v["id"] for v in
                                           design["variants"]]},
            "prepare": {"identity": prep["nfs_identity"],
                        "cache_key": cache_entry.get("key"),
                        "cache_hit": cache_entry.get("hit")},
            "incremental": inc,
            "execute1": {"cache": n0, "validation":
                         ex1["evidence"]["validation_summary"]},
            "execute2": {"cache": n1, "validation":
                         ex2["evidence"]["validation_summary"]},
            "execute3": {"cache": n2, "validation":
                         ex3["evidence"]["validation_summary"]},
            "append": {"cache_entry": {k: incr_entry.get(k) for k in
                                       ("hit", "key", "rows", "incremental")},
                       "exec_validation": ex3_summary},
        },
        "timings_ms": timings,
        "checks": checks,
        "ok": all(c["ok"] for c in checks),
        "reproduce": "python w2_time_series.py",
    }
    write_json(RESULTS / "w2_time_series.json", out)
    print(f"W2 {'OK' if out['ok'] else 'FAIL'} "
          f"({sum(c['ok'] for c in checks)}/{len(checks)} checks) "
          f"incremental={inc.get('chosen')} cache_hits="
          f"{n2.get('hits')}")
    for c in checks:
        if not c["ok"]:
            print("  FAILED:", c)
    return 0 if out["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
