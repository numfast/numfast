# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""S26 AI-to-execution integration: protocol, specs, schema artifact, evidence.

The properties this file exists to prove:

* the protocol registry is ONE source: JSON schemas and the MCP manifest are
  generated from it, and every operation has a formal input/output format;
* a Task Specification is machine-checkable and versioned: a tampered body,
  an unknown operation, an unverified backend or a lossy transform without a
  tolerance is refused BY NAME;
* the Logical Schema Artifact describes every table/field/relation, pairs
  with the Ingest Plan, and the ingestion stage consumes that plan without
  re-running type/encoding inference;
* sampled interpretation is never presented as a full investigation, and
  full profiling is never enabled automatically without its cost;
* an Evidence Report separates structural/contract/differential/property
  validation and never calls testing a formal proof;
* path traversal, non-finite JSON and oversized payloads are refused.
"""

import json
import os

import numpy as np
import pandas as pd
import pytest

import numfast as nf


def _csv(path, n=2000, seed=42):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "id": np.arange(n, dtype=np.int32),
        "cat": np.array(["a", "b", "c"], dtype=object)[np.arange(n) % 3],
        "x": rng.normal(size=n),
        "amt": np.round(rng.uniform(0, 100, n), 2),
        "flag": (np.arange(n) % 2 == 0),
    })
    df.loc[::37, "x"] = np.nan
    df.to_csv(path, index=False)
    return df, {"id": "int32", "cat": "text", "x": "float64",
                "amt": "float64", "flag": "bool"}


@pytest.fixture(scope="module")
def artifacts(tmp_path_factory):
    d = tmp_path_factory.mktemp("s26")
    csv = str(d / "t.csv")
    df, schema = _csv(csv)
    root = str(d)
    disc = nf.agent_workflow("discover", {"source": csv,
                                         "allowed_roots": [root]})
    prof = nf.agent_workflow("profile", {
        "source": csv, "schema": schema, "allowed_roots": [root],
        "cache_dir": str(d / "cache")})
    rec = nf.agent_workflow("recommend", {"profile": prof["profile"]})
    pl = nf.agent_workflow("plan_ingest", {
        "profile": prof["profile"],
        "schema_advice": rec["schema_advice"],
        "encoding_advice": rec["encoding_advice"],
        "numeric_advice": rec["numeric_advice"],
        "workload": {"predicates": ["cat"], "groupby": ["cat"]}})
    nfs = str(d / "t.nfs")
    design = nf.agent_workflow("design_schema", {
        "profile": prof["profile"], "schema_advice": rec["schema_advice"],
        "encoding_advice": rec["encoding_advice"],
        "numeric_advice": rec["numeric_advice"], "plan": pl["plan"],
        "workload": {"predicates": ["cat"], "groupby": ["cat"]}})
    pr = nf.agent_workflow("prepare", {
        "plan": pl["plan"], "out_path": nfs, "source": csv, "format": "csv",
        "schema": schema, "schema_artifact": design["schema_artifact"],
        "cache_dir": str(d / "cache"), "allowed_roots": [root],
        "profile_id": prof["profile_id"], "profile": prof["profile"],
        "rows": 2000})
    return {"dir": d, "csv": csv, "df": df, "schema": schema, "root": root,
            "discover": disc, "profile": prof, "recommend": rec, "plan": pl,
            "prepare": pr, "design": design, "nfs": nfs}


def _spec(art, ops, *, requirements=None, oracle=True, properties=None,
          allow=None, backends=("cpu",)):
    return nf.get_kernel().alias["aw_task_spec"](
        task_id="t.s26",
        source={"kind": "file", "path": art["csv"], "format": "csv",
                "sha256": nf.get_kernel().alias["aw_discover"](
                    art["csv"], allowed_roots=[art["root"]])["source"][
                        "sha256"]},
        profile={"id": art["profile"]["profile_id"],
                 "mode": art["profile"]["profile"]["mode"],
                 "exactness": art["profile"]["profile"]["exactness"]},
        schema={"id": art["design"]["schema_artifact"]["schema_id"],
                "fields": art["schema"]},
        ingest_plan={"id": art["plan"]["plan_id"],
                     "plan_version": art["plan"]["plan"]["plan_version"],
                     "storage_profile": art["plan"]["plan"]
                     ["storage_profile"]["name"]},
        dataset={"nfs_path": art["nfs"],
                  "dataset_id": art["prepare"]["dataset_id"], "rows": 2000},
        operations=ops,
        compute={"allowed_backends": list(backends),
                 "backend_policy": "auto", "memory_budget_bytes": 1 << 30,
                 "cache": {"policy": "off"},
                 "adaptive": {"enabled": True, "policy": "auto"}, "seed": 42},
        semantics={"null": "skip-null-measures", "nan": "propagate",
                   "precision": {"float": "float64", "tolerance": None,
                                 "lossy_allowed": False}},
        validation={"requirements": requirements or ["structural",
                                                     "contract"],
                    "oracle": ({"kind": "pandas-csv",
                                "source": art["csv"], "atol": 1e-9,
                                "rtol": 1e-9} if oracle else None),
                    "properties": properties or []},
        security={"allowed_roots": [art["root"]],
                  "operation_allowlist": allow or ["filter", "derive",
                                                   "group"],
                  "max_rows": 10_000_000, "max_memory_bytes": 1 << 30,
                  "max_operations": 32})


# -- protocol -----------------------------------------------------------------
def test_protocol_is_one_registry():
    reg = nf.agent_ops()
    assert reg["count"] >= 11
    for name in ("discover", "profile", "recommend", "plan_ingest", "prepare",
                 "inspect_contract", "build_plan", "explain", "execute",
                 "validate", "report"):
        assert name in reg["operations"]
    for name, rec in reg["operations"].items():
        assert rec["input"]["type"] == "object"
        assert rec["output"]["type"] == "object"
        assert rec["handler"].startswith(("extension:", "adapter:"))
        sch = nf.get_kernel().alias["aw_protocol_schema"](name)
        assert sch["type"] == "object"
    tools = nf.get_kernel().alias["aw_mcp_tools"]()
    assert len(tools) == reg["count"]
    assert all(t["inputSchema"]["type"] == "object" for t in tools)


def test_unknown_protocol_operation_is_named():
    out = nf.agent_workflow("not_an_op", {})
    assert out["status"] == "refused" and out["code"] == "UNKNOWN_OPERATION"
    assert "discover" in out["details"]["known"]


# -- discovery ----------------------------------------------------------------
def test_discovery_sniffs_and_labels_the_sample(artifacts):
    d = artifacts["discover"]
    assert d["source"]["format"] == "csv"
    assert d["source"]["sha256"]
    assert d["proposed_schema"]["cat"] == "text"
    assert d["proposed_schema"]["x"] == "float64"
    assert d["sniff"]["accuracy"] == "sampled"
    assert any(w["code"] == "SCHEMA_IS_A_SAMPLE" for w in d["warnings"])


# -- profile decision & interpretation ----------------------------------------
def test_profile_mode_never_full_without_cost():
    a = nf.get_kernel().alias
    auto = a["aw_profile_decision"]()
    assert auto["mode"] == "fast"
    gain_no_cost = a["aw_profile_decision"](expected_gain_ms=1000.0)
    assert gain_no_cost["mode"] == "fast"
    assert "unknown" in gain_no_cost["why"]
    paid = a["aw_profile_decision"](expected_gain_ms=1000.0,
                                    profiling_cost_ms=100.0)
    assert paid["mode"] == "full"
    explicit = a["aw_profile_decision"](policy="explicit", explicit="full")
    assert explicit["mode"] == "full"
    cached = a["aw_profile_decision"](policy="read", cached_full=True)
    assert cached["mode"] == "full"


def test_interpretation_separates_facts_estimates_and_unknowns(artifacts):
    interp = artifacts["profile"]["interpretation"]
    assert interp["mode"] in ("fast", "full")
    assert set(interp["counts"]) == {"facts", "estimates", "unknowns",
                                    "hypotheses"}
    for item in interp["facts"]:
        assert "confidence" in item
    checks = {c["check"]: c["ok"] for c in interp["checks"]}
    assert all(checks.values()), checks


def test_a_sample_never_confirms_a_key():
    a = nf.get_kernel().alias
    n = 20000
    prof = a["profile_records"]({"columns": {"k": {
        "name": "k", "values": np.arange(n, dtype=np.int64),
        "logical": "int64"}}, "row_count": n},
        mode="fast", sample_rows=1000)
    assert prof["exactness"] == "sampled"
    sa = a["advise_schema"](prof)
    assert sa["confirmed"]["candidate_keys"] == []
    interp = a["aw_interpret_profile"](prof, sa)
    assert interp["sample_based"] is True
    assert all(c["ok"] for c in interp["checks"] if
               c["check"] == "hypotheses-not-facts")


# -- schema artifact ----------------------------------------------------------
def test_schema_artifact_is_complete(artifacts):
    art = artifacts["design"]["schema_artifact"]
    assert art["artifact_version"] == "logical-schema-v1"
    assert art["validation"]["valid"], art["validation"]["errors"]
    main = art["tables"][0]
    assert [f["name"] for f in main["fields"]] == list(artifacts["schema"])
    for f in main["fields"]:
        assert f["description"]
        assert f["logical_type"]
        assert f["physical"]["encoding"]
        assert "stats" in f
    assert art["schema_id"].startswith("sha256:")
    # the same artifact reloaded from JSON validates identically
    again = json.loads(json.dumps(art))
    v = nf.get_kernel().alias["aw_schema_validate"](again)
    assert v["valid"]


def test_schema_artifact_tamper_is_detected(artifacts):
    art = json.loads(json.dumps(artifacts["design"]["schema_artifact"]))
    art["tables"][0]["fields"][0]["logical_type"] = "text"
    v = nf.get_kernel().alias["aw_schema_validate"](art)
    assert not v["valid"]


def test_variants_are_compared_on_known_costs_only(artifacts):
    comp = artifacts["design"]["comparison"]
    assert comp["rows"]
    assert any(r["id"] == "wide" for r in comp["rows"])
    for dec in comp["decisions"]:
        if dec["storage_ratio"] is None:
            assert dec["chosen"] is False


# -- task spec ----------------------------------------------------------------
def test_task_spec_roundtrip_and_tamper(artifacts):
    spec = _spec(artifacts, [
        {"id": "f", "kind": "filter", "depends_on": [],
         "params": {"expr": {"op": "gt", "args": [{"col": "amt"},
                                                  {"lit": 10}]}}}])
    a = nf.get_kernel().alias
    v = a["aw_validate"](spec)
    assert v["valid"] and v["digest_ok"], v["errors"]
    tampered = dict(spec, task_id="t.other")
    v2 = a["aw_validate"](tampered)
    assert not v2["valid"]
    assert v2["errors"][0]["code"] == "SPEC_DIGEST_MISMATCH"


def test_task_spec_refuses_unknown_operation(artifacts):
    spec = _spec(artifacts, [{"id": "z", "kind": "eval_python",
                              "depends_on": [], "params": {}}],
                 allow=["eval_python"])
    v = nf.get_kernel().alias["aw_validate"](spec)
    assert not v["valid"]
    assert any(e["code"] == "UNKNOWN_OPERATION" for e in v["errors"])


def test_task_spec_refuses_unverified_backend(artifacts):
    spec = _spec(artifacts, [
        {"id": "f", "kind": "filter", "depends_on": [],
         "params": {"expr": {"op": "gt", "args": [{"col": "amt"},
                                                  {"lit": 10}]}}}],
        backends=("wasm",))
    spec["compute"]["backend_policy"] = "explicit"
    spec["compute"]["chosen_backend"] = "wasm"
    spec["digest"] = nf.get_kernel().alias["aw_task_spec_digest"](
        {k: v for k, v in spec.items() if k != "digest"})
    v = nf.get_kernel().alias["aw_validate"](spec)
    assert any(e["code"] == "SPEC_BACKEND_UNVERIFIED" for e in v["errors"])


def test_task_spec_refuses_lossy_without_tolerance(artifacts):
    spec = _spec(artifacts, [
        {"id": "f", "kind": "filter", "depends_on": [],
         "params": {"expr": {"op": "gt", "args": [{"col": "amt"},
                                                  {"lit": 10}]}}}])
    spec["semantics"]["precision"]["lossy_allowed"] = True
    spec["digest"] = nf.get_kernel().alias["aw_task_spec_digest"](
        {k: v for k, v in spec.items() if k != "digest"})
    v = nf.get_kernel().alias["aw_validate"](spec)
    assert any(e["code"] == "SPEC_LOSSY_WITHOUT_TOLERANCE"
               for e in v["errors"])


# -- security -----------------------------------------------------------------
def test_path_traversal_is_refused():
    a = nf.get_kernel().alias
    inside = a["aw_guard_path"](__file__, allowed_roots=[os.path.dirname(__file__)])
    assert inside["ok"]
    outside = a["aw_guard_path"]("C:/Windows/win.ini",
                                 allowed_roots=[os.path.dirname(__file__)])
    assert not outside["ok"] and outside["code"] == "PATH_OUTSIDE_ALLOWED_ROOT"
    traversal = a["aw_guard_path"](
        os.path.join(os.path.dirname(__file__), "..", "..", "conftest.py"),
        allowed_roots=[os.path.dirname(__file__)])
    assert not traversal["ok"]


def test_json_guard_refuses_non_finite_and_deep():
    a = nf.get_kernel().alias
    assert a["aw_guard_json"]({"x": [1, "two", None, True]})["ok"]
    bad = a["aw_guard_json"]({"x": float("nan")})
    assert not bad["ok"] and bad["code"] == "JSON_NOT_FINITE"
    deep = cur = {}
    for _ in range(40):
        cur["n"] = {}
        cur = cur["n"]
    r = a["aw_guard_json"](deep)
    assert not r["ok"] and r["code"] == "JSON_TOO_DEEP"


# -- contracts & backend matrix ----------------------------------------------
def test_unknown_contract_is_a_named_refusal():
    out = nf.agent_workflow("inspect_contract", {"op_id": "numfast.nope.v1"})
    assert out["found"] is False
    assert out["code"] == "UNKNOWN_OPERATION"


def test_known_contracts_are_described():
    for op in ("filter", "group", "numfast.group.v1"):
        out = nf.agent_workflow("inspect_contract", {"op_id": op})
        assert out["found"] and out["contract"]["id"].startswith("numfast.")


def test_backend_matrix_is_measured_not_assumed():
    a = nf.get_kernel().alias
    m = a["aw_backend_matrix"]()
    assert set(m["vocabulary"]) == {"SUPPORTED", "PARTIAL", "UNSUPPORTED",
                                    "NOT_VERIFIED"}
    eng = m["engine"]
    if eng["gpu_available"]:
        assert isinstance(eng["gpu_ops"], list) and eng["gpu_ops"]
    else:
        # a host without a GPU records the absence; it never turns it into
        # a false SUPPORTED
        assert eng["gpu_ops"] is None
        assert "no gpu_capability" in eng["gpu_note"]
    sel = nf.get_kernel().alias["aw_contract_index"]()  # registry consistency
    assert "filter" in sel["by_kind"]
    assert m["executor"]["tableexpr_chain"] == "cpu"
    # the declared chain executor is confirmed by a real execution, not by
    # re-reading the label
    t = nf.from_pandas(pd.DataFrame({"k": [1, 1, 2], "v": [1.0, 2.0, 3.0]}))
    r = t.query().group(["k"], {"v": ["sum"]}).compile()
    assert {r.column(n).backend or "host" for n in r.names} <= {"cpu", "host"}


# -- planner bridge -----------------------------------------------------------
def test_full_cost_labels_never_invent():
    a = nf.get_kernel().alias
    res = a["aw_planner_cost"](rows=1000, columns=3, source_mb=0.1,
                               ops=[{"op": "filter", "calls": 1}],
                               policy="auto", validation_ms=1.0)
    assert res["plan_version"] == "s26-full-cost-v1"
    assert res["chosen"] in {o["option"] for o in res["options"]}
    for opt in res["options"]:
        for st in opt["stages"]:
            assert st["basis"] in ("measured", "interpolated", "extrapolated",
                                   "unknown")
            if not st.get("known"):
                assert st.get("ms") is None
    assert res["labels"]["extrapolated"]


# -- evidence -----------------------------------------------------------------
def _minimal_evidence():
    return {
        "evidence_version": "execution-evidence-v1", "task_id": "t",
        "spec_version": "numfast-task-spec-v1", "spec_digest": "sha256:" + "0"*64,
        "input_identity": {}, "profile_id": "sha256:" + "1"*64,
        "ingest_plan_id": "sha256:" + "2"*64, "nfs_identity": {},
        "schema_artifact_id": "sha256:" + "3"*64, "operation_contracts": [],
        "execution_graph": {"nodes": [{"op": "series"}]},
        "backend": {"chosen": "cpu", "used": ["cpu"]}, "cost": {},
        "cache_decisions": {}, "stages": [], "timings": {},
        "peak_rss_bytes": None, "output_schema": [],
        "output_checksum": {"digest": "sha256:" + "4"*64},
        "validation": {}, "warnings": [], "limitations": [],
    }


def test_evidence_validates_and_never_claims_proof():
    a = nf.get_kernel().alias
    ev = _minimal_evidence()
    ev["evidence_digest"] = "sha256:" + __import__("hashlib").sha256(
        __import__("json").dumps(
            {k: v for k, v in ev.items() if k != "evidence_digest"},
            sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    v = a["aw_evidence_check"](ev)
    assert v["valid"], v["errors"]
    bad = json.loads(json.dumps(ev))
    bad["validation"] = {"formal_proof": {"claimed": True}}
    bad["evidence_digest"] = "sha256:" + __import__("hashlib").sha256(
        __import__("json").dumps(
            {k: v for k, v in bad.items() if k != "evidence_digest"},
            sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    v2 = a["aw_evidence_check"](bad)
    assert any(e["code"] == "EVIDENCE_FALSE_PROOF" for e in v2["errors"])


# -- end to end ---------------------------------------------------------------
def test_end_to_end_execute_with_oracle(artifacts):
    spec = _spec(artifacts, [
        {"id": "f", "kind": "filter", "depends_on": [],
         "params": {"expr": {"op": "gt", "args": [{"col": "amt"},
                                                  {"lit": 10}]}}},
        {"id": "d", "kind": "derive", "depends_on": ["f"],
         "params": {"name": "x2", "expr": {
             "op": "mul", "args": [{"col": "x"}, {"lit": 2}]}}},
        {"id": "g", "kind": "group", "depends_on": ["d"],
         "params": {"keys": ["cat"],
                    "aggs": {"amt": ["sum", "count", "mean"],
                             "x2": ["max"]}}}],
        requirements=["structural", "contract", "differential", "property"],
        properties=["group-keys-unique", "group-count-sum"])
    out = nf.agent_workflow("execute", {"task_spec": spec})
    assert out["status"] == "ok", {k: out.get(k) for k in
                                  ("code", "message", "partial_reasons",
                                   "errors") if out.get(k) is not None}
    ev = out["evidence"]
    assert ev["validation_summary"]["level"] == "differential"
    assert ev["validation_summary"]["confirmed"] is True
    assert out["evidence_check"]["valid"], out["evidence_check"]["errors"]
    assert ev["backend"]["chosen"] == "cpu"
    assert set(ev["backend"]["used"]) <= {"cpu", "host"}
    assert ev["backend"]["observed"] in ("cpu", "host", "mixed")
    assert ev["backend"]["observed_from"]
    assert ev["backend"]["disagreement"] is None
    assert ev["validation"]["formal_proof"]["claimed"] is False
    assert ev["output_checksum"]["exact"] is True
    # the same spec re-executes deterministically after a JSON round trip
    again = nf.agent_workflow("execute",
                             {"task_spec": json.loads(json.dumps(spec))})
    assert again["evidence"]["output_checksum"] == ev["output_checksum"]


def test_prepare_consumes_the_plan_without_reinference(artifacts):
    a = nf.get_kernel().alias
    plan = json.loads(json.dumps(artifacts["plan"]["plan"]))
    art = json.loads(json.dumps(artifacts["design"]["schema_artifact"]))
    out2 = str(artifacts["dir"] / "t2.nfs")
    # no advisor may run during execution: these aliases raise if called
    saved = {}
    for name in ("advise_schema", "advise_encoding", "advise_numeric_transform",
                 "build_ingest_plan"):
        saved[name] = a[name]

        def boom(*_a, **_k):
            raise AssertionError(f"{name} was called during prepare")
        a[name] = boom
    try:
        res = nf.agent_workflow("prepare", {
            "plan": plan, "schema_artifact": art, "out_path": out2,
            "source": artifacts["csv"], "format": "csv",
            "schema": artifacts["schema"], "register_cache": False,
            "allowed_roots": [artifacts["root"]],
            "profile": artifacts["profile"]["profile"]})
    finally:
        for name, fn in saved.items():
            a[name] = fn
    assert res["roundtrip_exact"] is True
    assert res["execution"]["plan_digest"] == plan["digest"]
    same = nf.open(out2)
    assert same.names == nf.open(artifacts["nfs"]).names


def test_null_group_key_is_refused(artifacts):
    spec = _spec(artifacts, [
        {"id": "g", "kind": "group", "depends_on": [],
         "params": {"keys": ["x"], "aggs": {"amt": ["sum"]}}}],
        allow=["group"])
    out = nf.agent_workflow("execute", {"task_spec": spec})
    assert out["status"] == "refused"
    assert out["code"] == "NULL_GROUP_KEY"


def test_dataset_schema_mismatch_is_refused(artifacts):
    spec = _spec(artifacts, [
        {"id": "f", "kind": "filter", "depends_on": [],
         "params": {"expr": {"op": "gt", "args": [{"col": "amt"},
                                                  {"lit": 10}]}}}])
    spec["schema"]["fields"]["not_a_column"] = "int32"
    spec["digest"] = nf.get_kernel().alias["aw_task_spec_digest"](
        {k: v for k, v in spec.items() if k != "digest"})
    out = nf.agent_workflow("execute", {"task_spec": spec})
    assert out["status"] == "refused"
    assert out["code"] in ("SCHEMA_IDENTITY_MISMATCH",
                           "DATASET_SCHEMA_MISMATCH"), out


def test_multi_table_schema_artifact_has_relations():
    a = nf.get_kernel().alias

    def rec(name, values, logical):
        return {"columns": {name: {"name": name, "values": np.asarray(values),
                                   "logical": logical}},
                "row_count": len(values)}

    dim_id = np.arange(50, dtype=np.int32)
    parent = a["profile_records"](rec("customer_id", dim_id, "int32"),
                                  mode="full")
    child = a["profile_records"](
        rec("customer_id", np.repeat(dim_id[:20], 5), "int32"), mode="full")
    advice = a["aw_recommend"](child, related_profiles={"customers": parent})
    design = a["aw_schema_variants"](
        child, advice["schema_advice"], advice["encoding_advice"],
        advice["numeric_advice"], related_profiles={"customers": parent})
    art = design["schema_artifact"]
    assert len(art["tables"]) == 2
    assert art["relations"], "a verified containment must be recorded"
    assert art["relations"][0]["status"] == "checked"
    assert art["relations"][0]["guaranteed"] is False
    assert design["validation"]["valid"], design["validation"]["errors"]
    assert any(v["kind"] == "logical" for v in design["variants"])


def test_explain_renders_a_real_plan(artifacts):
    out = nf.agent_workflow("explain", {"artifact": artifacts["plan"]["plan"]})
    assert out["kind"] == "ingest-plan"
    assert any("storage profile" in line for line in out["lines"])
    assert out["facts"]["storage_profile"]
