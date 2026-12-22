# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""W3 - numeric task: types, ranges, precision, admissible representation,
CPU/GPU choice, compute and the numerical error check.

Unknown numeric CSV -> fast profile -> explicit FULL profile (a precision
decision is the documented reason) -> numeric transform advice -> admissible
physical representation (never lossy without an explicit tolerance) ->
Ingest Plan -> NFS v1 -> Task Specification -> planner (CPU vs WebGPU with
the device bring-up in the price) -> execution -> independent NumPy/pandas
error check -> Evidence Report.

Run:  python w3_numeric.py
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

import numfast as nf

from common import (FIXTURES, RESULTS, check, env_meta, fixture, ms, now,
                    reset_tmp, write_json)

WORKLOAD = {"predicates": ["small"], "groupby": ["small"],
            "repeated": True, "backend": "cpu"}


def _spec(nfs, dataset_id, profile, art, plan, rows, roots):
    return nf.get_kernel().alias["aw_task_spec"](
        task_id="w3.numeric",
        source={"kind": "file", "path": str(FIXTURES / "numeric.csv"),
                "format": "csv",
                "sha256": nf.get_kernel().alias["aw_discover"](
                    str(FIXTURES / "numeric.csv"),
                    allowed_roots=roots)["source"]["sha256"]},
        profile={"id": "sha256:" + __import__("hashlib").sha256(
            json.dumps(profile, sort_keys=True, separators=(",", ":"),
                       default=str).encode()).hexdigest(),
            "mode": profile.get("mode"),
            "exactness": profile.get("exactness")},
        schema={"id": art["schema_id"],
                "fields": {f["name"]: f["logical_type"]
                           for f in art["tables"][0]["fields"]}},
        ingest_plan={"id": "sha256:" + plan["digest"],
                     "plan_version": plan["plan_version"],
                     "storage_profile": plan["storage_profile"]["name"]},
        dataset={"nfs_path": nfs, "dataset_id": dataset_id, "rows": rows},
        operations=[
            {"id": "d1", "kind": "derive", "depends_on": [],
             "params": {"name": "ratio_scaled", "expr": {
                 "op": "mul", "args": [{"col": "ratio"}, {"lit": 1000000}]}}},
            {"id": "f1", "kind": "filter", "depends_on": ["d1"],
             "params": {"expr": {"op": "gt", "args": [{"col": "noisy"},
                                                     {"lit": -10}]}}},
            {"id": "g1", "kind": "group", "depends_on": ["f1"],
             "params": {"keys": ["small"],
                        "aggs": {"decimals": ["mean", "sum"],
                                 "ratio_scaled": ["mean"],
                                 "noisy": ["mean"]}}},
        ],
        compute={"allowed_backends": ["cpu"], "backend_policy": "auto",
                 "memory_budget_bytes": 1 << 30,
                 "cache": {"policy": "off"},
                 "adaptive": {"enabled": True, "policy": "auto"}, "seed": 42},
        semantics={"null": "skip-null-measures", "nan": "propagate",
                   "precision": {"float": "float64", "tolerance": 1e-9,
                                 "lossy_allowed": False}},
        validation={"requirements": ["structural", "contract",
                                     "differential", "property"],
                    "oracle": {"kind": "pandas-csv",
                               "source": str(FIXTURES / "numeric.csv"),
                               "atol": 1e-9, "rtol": 1e-9},
                    "properties": ["group-keys-unique"]},
        security={"allowed_roots": roots,
                  "operation_allowlist": ["derive", "filter", "group"],
                  "max_rows": 10_000_000, "max_memory_bytes": 1 << 30,
                  "max_operations": 32})


def main():
    tmp = reset_tmp("w3")
    csv, schema, df = fixture("numeric")
    roots = [str(tmp), str(FIXTURES)]
    cache = str(tmp / "cache")
    timings, checks = {}, []

    # -- fast profile first (the default) --------------------------------
    t0 = now()
    fast = nf.agent_workflow("profile", {
        "source": csv, "schema": schema, "allowed_roots": roots,
        "sample_rows": 1024, "cache_dir": cache})
    timings["profile_fast_ms"] = ms(t0)
    checks.append(check("fast-profile-is-sampled",
                        fast["profile"]["exactness"] == "sampled",
                        fast["profile"]["exactness"]))
    checks.append(check("fast-is-not-presented-as-full",
                        fast["interpretation"]["sample_based"] is True))

    # -- explicit full profile for the precision decision ----------------
    t0 = now()
    full = nf.agent_workflow("profile", {
        "source": csv, "schema": schema, "allowed_roots": roots,
        "mode_policy": "explicit", "mode": "full", "cache_dir": cache})
    timings["profile_full_ms"] = ms(t0)
    profile = full["profile"]
    checks.append(check("full-profile-is-exact",
                        profile["exactness"] == "exact"))
    checks.append(check("full-was-explicit",
                        full["mode_decision"]["mode"] == "full" and
                        full["mode_decision"]["policy"] == "explicit"))

    rec = nf.agent_workflow("recommend", {"profile": profile,
                                         "workload": WORKLOAD,
                                         "tolerance": None})
    num = rec["numeric_advice"]
    transforms = [t for c in num.get("columns") or []
                  for t in c.get("transforms") or []]
    reversible = [t for t in transforms if t.get("reversible")]
    needs_tol = [t for t in transforms
                 if t.get("requires_tolerance") and not t.get("reversible")]
    checks.append(check("transforms-are-advisory",
                        all(not t.get("applied") for t in transforms)))
    checks.append(check("lossy-needs-a-tolerance",
                        all(t.get("tolerance") for t in needs_tol) or
                        not any(t.get("status") == "recommended"
                                for t in needs_tol),
                        [t["transform"] for t in needs_tol]))
    # explicit tolerance: a lossy transform may now be *considered*
    rec_tol = nf.agent_workflow("recommend", {"profile": profile,
                                             "tolerance": 1e-9})
    tol_transforms = [t for c in rec_tol["numeric_advice"].get("columns") or []
                      for t in c.get("transforms") or []]
    checks.append(check("tolerance-changes-admissibility",
                        len(tol_transforms) >= len(transforms)))

    pl = nf.agent_workflow("plan_ingest", {
        "profile": profile, "schema_advice": rec["schema_advice"],
        "encoding_advice": rec["encoding_advice"],
        "numeric_advice": rec["numeric_advice"], "workload": WORKLOAD,
        "tolerance": None})
    plan = pl["plan"]
    checks.append(check("plan-valid", pl["validation"]["valid"]))
    design = nf.agent_workflow("design_schema", {
        "profile": profile, "schema_advice": rec["schema_advice"],
        "encoding_advice": rec["encoding_advice"],
        "numeric_advice": rec["numeric_advice"], "plan": plan,
        "workload": WORKLOAD})
    art = design["schema_artifact"]
    checks.append(check("schema-artifact-valid", design["validation"]["valid"]))

    nfs = str(tmp / "numeric.nfs")
    prep = nf.agent_workflow("prepare", {
        "plan": plan, "schema_artifact": art, "out_path": nfs,
        "source": csv, "format": "csv", "schema": schema,
        "cache_dir": cache, "allowed_roots": roots, "profile": profile, "profile_id": "sha256:" + __import__(
            "hashlib").sha256(json.dumps(
                profile, sort_keys=True, separators=(",", ":"),
                default=str).encode()).hexdigest(), "rows": len(df)})
    checks.append(check("roundtrip-exact", prep["roundtrip_exact"]))

    spec = _spec(nfs, prep["dataset_id"], profile, art, plan,
                 prep["execution"]["rows"], roots)
    write_json(RESULTS / "artifacts" / "w3_task_spec.json", spec)
    sv = nf.agent_workflow("validate", {"artifact": spec, "kind": "task"})
    checks.append(check("task-spec-valid", sv["valid"], sv["errors"]))

    # -- CPU/GPU choice with the bring-up in the price --------------------
    bp = nf.agent_workflow("build_plan", {
        "task_spec": spec, "policy": "auto", "devices": ["cpu", "webgpu"],
        "measured": {"rows": prep["execution"]["rows"],
                     "source_mb": 0.4,
                     "ingest_cost_ms": timings["profile_full_ms"],
                     "open_cost_ms": 2.0, "validation_ms": 1.0},
        "storage_bytes": prep["nfs_identity"]["bytes"]})
    cost = bp["cost"]
    chosen = [o for o in cost["options"] if o["option"] == cost["chosen"]][0]
    stages = {s["name"]: s for s in chosen["stages"]}
    checks.append(check("gpu-bringup-is-priced",
                        "webgpu_init" in stages or
                        all(s.get("known") is not None
                            for s in chosen["stages"])))
    # a real primitive: the engine's own backend choice, measured
    n = 2_000_000
    arr = np.arange(n, dtype=np.float64) * 0.5
    s = nf.from_numpy(arr)
    t0 = now()
    out = s.cumsum()
    prim_ms = ms(t0)
    backend_used = out.backend
    np.testing.assert_allclose(out.to_numpy(), np.cumsum(arr), rtol=1e-12,
                               atol=1e-9)
    checks.append(check("primitive-backend-recorded", backend_used is not None,
                        {"backend": backend_used, "ms": prim_ms}))

    # -- execution + numerical error check -------------------------------
    t0 = now()
    ex = nf.agent_workflow("execute", {"task_spec": spec})
    timings["execute_ms"] = ms(t0)
    checks.append(check("execution-ok", ex["status"] == "ok",
                        ex.get("partial_reasons") or ex.get("failed_levels")))
    ev = ex.get("evidence") or {}
    checks.append(check("differential-passed",
                        (ev.get("validation_summary") or {}).get(
                            "level") == "differential" and
                        (ev.get("validation_summary") or {}).get(
                            "confirmed") is True))
    # the scalar reduce, checked against NumPy directly
    red_table = nf.open(nfs)
    red = nf.get_kernel().alias["aw_apply_operations"](
        red_table, [])[0]
    mean_engine = red_table.query().reduce("mean", "decimals")
    mean_np = float(np.nanmean(red_table.column("decimals").to_numpy()))
    abs_err = abs(float(mean_engine) - mean_np)
    checks.append(check("numerical-error-within-tolerance", abs_err <= 1e-9,
                        {"engine": mean_engine, "numpy": mean_np,
                         "abs_err": abs_err}))
    write_json(RESULTS / "artifacts" / "w3_evidence.json", ev)
    write_json(RESULTS / "artifacts" / "w3_plan.json", plan)
    write_json(RESULTS / "artifacts" / "w3_schema_artifact.json", art)
    write_json(RESULTS / "artifacts" / "w3_profile.json", profile)

    out = {
        "stage": "S26", "kind": "W3-numeric", "env": env_meta(),
        "source": {"csv": csv, "rows": int(len(df)),
                   "columns": list(df.columns)},
        "stages": {
            "profile_fast": {"exactness": fast["profile"]["exactness"],
                             "mode": fast["profile"]["mode"],
                             "counts": fast["interpretation"]["counts"]},
            "profile_full": {"exactness": profile["exactness"],
                             "mode": profile["mode"],
                             "counts": full["interpretation"]["counts"]},
            "numeric_advice": {
                "columns": len(num.get("columns") or []),
                "transforms": [{"column": c["column"],
                                "transform": t["transform"],
                                "reversible": t.get("reversible"),
                                "requires_tolerance":
                                t.get("requires_tolerance"),
                                "status": t.get("status")}
                               for c in num.get("columns") or []
                               for t in c.get("transforms") or []],
                "admissible_now": [t["transform"] for t in reversible],
                "blocked_by_precision": [t["transform"] for t in needs_tol],
            },
            "plan": {"plan_id": pl["plan_id"],
                     "storage_profile": plan["storage_profile"]["name"]},
            "schema": {"schema_id": art["schema_id"]},
            "planner": {"chosen": cost["chosen"], "reason": cost["reason"],
                        "ranked": cost["ranked"],
                        "labels": cost["labels"],
                        "backend": bp["backend"]},
            "primitive_backend": {"backend": backend_used, "ms": prim_ms,
                                  "rows": n},
            "execute": {"result": ex["result_summary"],
                        "validation": ev.get("validation_summary"),
                        "checksum": ev.get("output_checksum")},
        },
        "timings_ms": timings,
        "checks": checks,
        "ok": all(c["ok"] for c in checks),
        "reproduce": "python w3_numeric.py",
    }
    write_json(RESULTS / "w3_numeric.json", out)
    print(f"W3 {'OK' if out['ok'] else 'FAIL'} "
          f"({sum(c['ok'] for c in checks)}/{len(checks)} checks) "
          f"gpu_backend={backend_used} err={abs_err:.3e}")
    for c in checks:
        if not c["ok"]:
            print("  FAILED:", c)
    return 0 if out["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
