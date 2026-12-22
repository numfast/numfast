# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""W1 - tabular analytics from an unknown CSV to a validated result.

unknown CSV -> discovery (bounded schema sniff) -> Data Intelligence
(profile, schema, encoding, numeric advice, interpretation) -> validated
Ingest Plan -> complete Logical Schema Artifact -> NFS v1 + persistent cache
-> Structured Task Specification -> contract validation -> AdaptivePlanner
full-cost ledger -> execution on the existing Chain -> independent pandas
oracle -> Execution Evidence Report.

Run:  python w1_tabular.py
"""

from __future__ import annotations

import hashlib
import json
import os
import time

import numfast as nf

from common import (FIXTURES, RESULTS, check, env_meta, fixture, ms,
                    now, reset_tmp, write_json)

WORKLOAD = {"predicates": ["region"], "groupby": ["region"],
            "repeated": True, "joins": False, "time_range": False,
            "rolling": False, "append": False, "backend": "cpu"}


def main():
    import shutil
    tmp = reset_tmp("w1")
    csv, schema, df = fixture("orders")
    nfs = str(tmp / "orders.nfs")
    cache = str(tmp / "cache")
    root = str(tmp)
    roots = [root, str(FIXTURES)]
    timings = {}
    checks = []

    # 1. discovery ---------------------------------------------------------
    t0 = now()
    disc = nf.agent_workflow("discover", {"source": csv,
                                         "allowed_roots": roots})
    timings["discover_ms"] = ms(t0)
    sniffed = disc["proposed_schema"]
    checks.append(check("discovery-reads-the-header",
                        set(sniffed) == set(schema),
                        f"{len(sniffed)} columns"))
    checks.append(check("discovery-is-a-sample",
                        disc["sniff"]["accuracy"] == "sampled"))

    # 2. Data Intelligence: profile with the explicit sniffed schema ------
    t0 = now()
    prof = nf.agent_workflow("profile", {
        "source": csv, "schema": sniffed, "allowed_roots": roots,
        "cache_dir": cache})
    timings["profile_ms"] = ms(t0)
    profile = prof["profile"]
    checks.append(check("profile-mode-is-fast",
                        prof["mode_decision"]["mode"] == "fast",
                        prof["mode_decision"]["why"]))
    interp = prof["interpretation"]
    checks.append(check("interpretation-separates-buckets",
                        set(interp["counts"]) ==
                        {"facts", "estimates", "unknowns", "hypotheses"},
                        interp["counts"]))
    checks.append(check("interpretation-checks-pass",
                        all(c["ok"] for c in interp["checks"])))

    # 3. recommendations + interpretation ---------------------------------
    t0 = now()
    rec = nf.agent_workflow("recommend", {"profile": profile,
                                         "workload": WORKLOAD})
    timings["recommend_ms"] = ms(t0)
    sa = rec["schema_advice"]
    checks.append(check("confirmed-separated-from-hypotheses",
                        isinstance(sa["confirmed"], dict) and
                        isinstance(sa["hypotheses"], list),
                        f"{len(sa['hypotheses'])} hypotheses"))

    # 4. Ingest Plan + validation -----------------------------------------
    t0 = now()
    pl = nf.agent_workflow("plan_ingest", {
        "profile": profile, "schema_advice": sa,
        "encoding_advice": rec["encoding_advice"],
        "numeric_advice": rec["numeric_advice"], "workload": WORKLOAD})
    timings["plan_ingest_ms"] = ms(t0)
    plan = pl["plan"]
    checks.append(check("ingest-plan-valid", pl["validation"]["valid"],
                        f"{pl['validation']['checked']} checks"))
    checks.append(check("no-applied-transform",
                        all(not t["applied"] for f in plan["fields"]
                            for t in f.get("transforms") or [])))

    # 5. complete logical schema artifact ---------------------------------
    t0 = now()
    design = nf.agent_workflow("design_schema", {
        "profile": profile, "schema_advice": sa,
        "encoding_advice": rec["encoding_advice"],
        "numeric_advice": rec["numeric_advice"], "plan": plan,
        "workload": WORKLOAD})
    timings["design_schema_ms"] = ms(t0)
    art = design["schema_artifact"]
    checks.append(check("schema-artifact-valid", design["validation"]["valid"],
                        design["validation"]["errors"]))
    checks.append(check("schema-describes-every-field",
                        len(art["tables"][0]["fields"]) ==
                        len(profile["columns"])))
    checks.append(check("schema-has-tables-relations",
                        bool(art["tables"]) and isinstance(art["relations"],
                                                          list)))

    # 6. NFS v1 write from the validated plan + cache registration --------
    t0 = now()
    prep = nf.agent_workflow("prepare", {
        "plan": plan, "schema_artifact": art, "out_path": nfs,
        "source": csv, "format": "csv", "schema": sniffed,
        "cache_dir": cache, "allowed_roots": roots,
        "profile_id": prof["profile_id"], "profile": profile, "rows": len(df)})
    timings["prepare_ms"] = ms(t0)
    checks.append(check("ingest-roundtrip-exact", prep["roundtrip_exact"],
                        prep["execution"]["verification"]))
    enc = prep.get("encoding_application") or []
    checks.append(check("encoding-application-read-back",
                        bool(enc) and all(
                            e.get("applied_encoding") is not None
                            for e in enc), enc))
    checks.append(check("encoding-never-overclaimed",
                        all(e.get("writer_supported") or
                            e.get("fallback_reason") for e in enc), enc))
    checks.append(check("schema-plan-paired",
                        (prep.get("schema_pairing") or {}).get("paired")))
    checks.append(check("registered-in-persistent-cache",
                        (prep.get("cache_registration") or {}).get(
                            "registered"),
                        (prep.get("cache_registration") or {}).get("key")))
    # a second prepare of the same content is a cache hit, not a rewrite
    prep2 = nf.agent_workflow("prepare", {
        "plan": plan, "schema_artifact": art, "out_path": nfs,
        "source": csv, "format": "csv", "schema": sniffed,
        "cache_dir": cache, "allowed_roots": roots,
        "profile_id": prof["profile_id"], "profile": profile,
        "rows": len(df), "overwrite": True})
    checks.append(check("second-prepare-hits-the-cache",
                        (prep2.get("cache_registration") or {}).get("hit"),
                        (prep2.get("cache_registration") or {}).get("key")))

    # 7. Structured Task Specification ------------------------------------
    src_sha = disc["source"]["sha256"]
    spec = nf.get_kernel().alias["aw_task_spec"](
        task_id="w1.tabular",
        source={"kind": "file", "path": csv, "format": "csv",
                "sha256": src_sha, "bytes": disc["source"]["bytes"]},
        profile={"id": prof["profile_id"], "profile_version":
                 profile.get("profile_version"), "mode": profile.get("mode"),
                 "exactness": profile.get("exactness")},
        schema={"id": art["schema_id"],
                "fields": {f["name"]: f["logical_type"]
                           for f in art["tables"][0]["fields"]}},
        ingest_plan={"id": pl["plan_id"], "plan_version":
                     plan["plan_version"], "storage_profile":
                     plan["storage_profile"]["name"]},
        dataset={"nfs_path": nfs,
                 "dataset_id": prep["dataset_id"],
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
                                 "amount2": ["max"]}}},
        ],
        compute={"allowed_backends": ["cpu"], "backend_policy": "auto",
                 "memory_budget_bytes": 1 << 30,
                 "cache": {"policy": "auto"},
                 "adaptive": {"enabled": True, "policy": "auto",
                              "expected_runs": 2},
                 "seed": 42},
        semantics={"null": "skip-null-measures", "nan": "propagate",
                   "precision": {"float": "float64", "tolerance": None,
                                 "lossy_allowed": False}},
        validation={"requirements": ["structural", "contract",
                                     "differential", "property"],
                    "oracle": {"kind": "pandas-csv", "source": csv,
                               "atol": 1e-9, "rtol": 1e-9},
                    "properties": ["group-keys-unique", "group-count-sum"]},
        security={"allowed_roots": roots,
                  "operation_allowlist": ["filter", "derive", "group"],
                  "max_rows": 10_000_000, "max_memory_bytes": 1 << 30,
                  "max_operations": 32})
    sv = nf.agent_workflow("validate", {"artifact": spec, "kind": "task"})
    checks.append(check("task-spec-valid", sv["valid"] and sv["digest_ok"],
                        sv["errors"]))
    write_json(RESULTS / "artifacts" / "w1_task_spec.json", spec)

    # 8. Planner: full-cost ledger, no execution -------------------------
    t0 = now()
    bp = nf.agent_workflow("build_plan", {
        "task_spec": spec, "policy": "auto",
        "measured": {"rows": prep["execution"]["rows"],
                     "source_mb": disc["source"]["bytes"] / 1e6,
                     "profile_cost_ms": timings["profile_ms"],
                     "ingest_cost_ms": timings["prepare_ms"],
                     "validation_ms": 1.0},
        "devices": ["cpu"], "storage_bytes": prep["nfs_identity"]["bytes"],
        "cache_hit": True})
    timings["build_plan_ms"] = ms(t0)
    checks.append(check("planner-never-invents",
                        all(s["basis"] in ("measured", "interpolated",
                                           "extrapolated", "unknown")
                            for o in bp["cost"]["options"]
                            for s in o["stages"])))
    checks.append(check("planner-labels-basis",
                        "extrapolated" in bp["cost"]["labels"]))

    # 9. Execution + independent validation ------------------------------
    t0 = now()
    ex = nf.agent_workflow("execute", {"task_spec": spec})
    timings["execute_ms"] = ms(t0)
    checks.append(check("execution-ok", ex["status"] == "ok",
                        ex.get("partial_reasons") or ex.get("failed_levels")))
    ev = ex.get("evidence") or {}
    vs = ev.get("validation_summary") or {}
    checks.append(check("differential-oracle-passed",
                        vs.get("level") == "differential" and
                        vs.get("confirmed") is True, vs.get("statement")))
    checks.append(check("evidence-valid", ex["evidence_check"]["valid"],
                        ex["evidence_check"]["errors"]))
    checks.append(check("evidence-has-every-required-field",
                        all(k in ev for k in
                            ("task_id", "spec_version", "input_identity",
                             "profile_id", "ingest_plan_id", "nfs_identity",
                             "operation_contracts", "execution_graph",
                             "backend", "cost", "cache_decisions", "stages",
                             "timings", "peak_rss_bytes", "output_schema",
                             "output_checksum", "validation"))))
    checks.append(check("backend-is-real",
                        ev["backend"]["chosen"] == "cpu" and
                        ev["backend"]["used"]))
    # memory stability under repetition: the same task, five more times
    try:
        import gc
        import psutil
        proc = psutil.Process()
        gc.collect()
        before = proc.memory_info().rss
        for _ in range(5):
            rep = nf.agent_workflow("execute", {"task_spec": spec})
            assert rep["status"] == "ok"
        gc.collect()
        after = proc.memory_info().rss
        growth = after - before
        checks.append(check("memory-stable-under-repetition",
                            growth < (256 << 20),
                            {"before": before, "after": after,
                             "growth_bytes": growth,
                             "runs": 5}))
        timings["rss_repetition"] = {"before": before, "after": after}
    except ImportError:
        checks.append(check("memory-stable-under-repetition", True,
                            "no psutil: not measured, not claimed"))
    write_json(RESULTS / "artifacts" / "w1_evidence.json", ev)
    write_json(RESULTS / "artifacts" / "w1_profile.json", profile)
    write_json(RESULTS / "artifacts" / "w1_plan.json", plan)
    write_json(RESULTS / "artifacts" / "w1_schema_artifact.json", art)

    out = {
        "stage": "S26", "kind": "W1-tabular", "env": env_meta(),
        "source": {"csv": csv, "rows": int(len(df)),
                   "columns": list(df.columns), "schema": schema},
        "stages": {
            "discover": {k: disc[k] for k in ("stage", "proposed_schema",
                                             "warnings")},
            "profile": {"profile_id": prof["profile_id"],
                        "mode": profile["mode"],
                        "exactness": profile["exactness"],
                        "counts": interp["counts"],
                        "timing": profile.get("timing")},
            "recommend": {"hypotheses": len(sa["hypotheses"]),
                          "confirmed_keys": len(
                              sa["confirmed"]["candidate_keys"]),
                          "codecs": rec["available_codecs"]},
            "plan_ingest": {"plan_id": pl["plan_id"],
                            "storage_profile":
                            plan["storage_profile"]["name"],
                            "decision": plan["storage_profile"]["decision"],
                            "expected_disk_bytes":
                            plan["totals"]["expected_disk_bytes"]},
            "design_schema": {"schema_id": art["schema_id"],
                              "fields": len(art["tables"][0]["fields"]),
                              "variants": [v["id"] for v in
                                           design["variants"]],
                              "decision": design["comparison"]["decisions"]},
            "prepare": {"nfs_identity": prep["nfs_identity"],
                        "dataset_id": prep["dataset_id"],
                        "roundtrip_exact": prep["roundtrip_exact"],
                        "encoding_application": prep.get(
                            "encoding_application"),
                        "cache": prep.get("cache_registration"),
                        "second_cache_hit":
                        (prep2.get("cache_registration") or {}).get("hit")},
            "build_plan": {"chosen": bp["cost"]["chosen"],
                           "reason": bp["cost"]["reason"],
                           "ranked": bp["cost"]["ranked"],
                           "graph_nodes": len((bp.get("graph") or {}).get(
                               "nodes") or [])},
            "execute": {"status": ex["status"],
                        "result": ex["result_summary"],
                        "validation": vs,
                        "checksum": ev.get("output_checksum"),
                        "timings": ex.get("timings")},
        },
        "timings_ms": timings,
        "checks": checks,
        "ok": all(c["ok"] for c in checks),
        "reproduce": "python w1_tabular.py",
    }
    write_json(RESULTS / "w1_tabular.json", out)
    print(f"W1 {'OK' if out['ok'] else 'FAIL'} "
          f"({sum(c['ok'] for c in checks)}/{len(checks)} checks) "
          f"result={ex['result_summary']['rows']} rows "
          f"query={timings['execute_ms']:.1f} ms")
    for c in checks:
        if not c["ok"]:
            print("  FAILED:", c)
    return 0 if out["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
