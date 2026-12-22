# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""S26 hardening: security bounds, path bypasses, identity mutation, variants.

The properties this file exists to prove:

* a Task Specification is bounded BEFORE it is parsed and while it is
  checked (depth, width, nodes, strings, operations, graph edges, parameter
  and expected-result size, memory budget);
* every file operation goes through the path guard: traversal, absolute
  outside paths, symlink escapes, reserved names and foreign overwrites are
  refused, and a write is re-checked and atomic;
* a syntactically valid identifier is not identity: changing the source
  hash, profile id, schema id, plan id, dataset id or row count -- or
  swapping the NFS file -- is a NAMED refusal before computation and before
  any output file exists;
* every logical schema alternative passes the same structural validation,
  and logical alternatives are compared only with logical ones;
* the encoding a file really contains is read back and compared with the
  plan's request; an unapplied request is reported, never called applied;
* the backend capability matrix is honest on a host without a GPU.

Run:  pytest tests/fast/test_agent_workflow_security.py
"""

import json
import os

import numpy as np
import pandas as pd
import pytest

import numfast as nf


def _a():
    return nf.get_kernel().alias


def _code(fn, *args, **kwargs):
    """Run a raising guard and return its refusal code (None on success)."""
    try:
        fn(*args, **kwargs)
    except Exception as exc:  # noqa: BLE001 - the code is the assertion
        return getattr(exc, "code", None)
    return None


def _csv(path, n=300, seed=42):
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
def bound(tmp_path_factory):
    """A prepared dataset with its full, bound Task Specification."""
    d = tmp_path_factory.mktemp("s26sec")
    csv = str(d / "src.csv")
    df, schema = _csv(csv)
    root = str(d)
    a = _a()
    disc = nf.agent_workflow("discover", {"source": csv,
                                         "allowed_roots": [root]})
    prof = nf.agent_workflow("profile", {
        "source": csv, "schema": schema, "allowed_roots": [root],
        "cache_dir": str(d / "cache")})
    rec = nf.agent_workflow("recommend", {"profile": prof["profile"]})
    pl = nf.agent_workflow("plan_ingest", {
        "profile": prof["profile"], "schema_advice": rec["schema_advice"],
        "encoding_advice": rec["encoding_advice"],
        "numeric_advice": rec["numeric_advice"]})
    design = nf.agent_workflow("design_schema", {
        "profile": prof["profile"], "schema_advice": rec["schema_advice"],
        "encoding_advice": rec["encoding_advice"],
        "numeric_advice": rec["numeric_advice"], "plan": pl["plan"]})
    nfs = str(d / "src.nfs")
    prep = nf.agent_workflow("prepare", {
        "plan": pl["plan"], "schema_artifact": design["schema_artifact"],
        "out_path": nfs, "source": csv, "format": "csv", "schema": schema,
        "cache_dir": str(d / "cache"), "allowed_roots": [root],
        "profile_id": prof["profile_id"], "profile": prof["profile"],
        "rows": len(df)})
    assert prep.get("dataset_id"), prep
    spec = a["aw_task_spec"](
        task_id="t.sec",
        source={"kind": "file", "path": csv, "format": "csv",
                "sha256": disc["source"]["sha256"]},
        profile={"id": prof["profile_id"],
                 "mode": prof["profile"]["mode"],
                 "exactness": prof["profile"]["exactness"]},
        schema={"id": design["schema_artifact"]["schema_id"],
                "fields": schema},
        ingest_plan={"id": pl["plan_id"],
                     "plan_version": pl["plan"]["plan_version"],
                     "storage_profile": pl["plan"]["storage_profile"]["name"]},
        dataset={"nfs_path": nfs, "dataset_id": prep["dataset_id"],
                 "rows": len(df)},
        operations=[{"id": "f", "kind": "filter", "depends_on": [],
                     "params": {"expr": {"op": "gt", "args": [
                         {"col": "amt"}, {"lit": 10}]}}}],
        compute={"allowed_backends": ["cpu"], "backend_policy": "auto",
                 "memory_budget_bytes": 1 << 30, "cache": {"policy": "off"},
                 "adaptive": {"enabled": False, "policy": "off"}, "seed": 42},
        semantics={"null": "skip-null-measures", "nan": "propagate",
                   "precision": {"float": "float64", "tolerance": None,
                                 "lossy_allowed": False}},
        validation={"requirements": ["structural", "contract"],
                    "oracle": None, "properties": []},
        security={"allowed_roots": [root],
                  "operation_allowlist": ["filter", "derive", "group"],
                  "max_rows": 10_000_000, "max_memory_bytes": 1 << 30,
                  "max_operations": 32})
    assert a["aw_validate"](spec)["valid"], a["aw_validate"](spec)["errors"]
    return {"dir": d, "csv": csv, "df": df, "schema": schema, "root": root,
            "spec": spec, "prepare": prep, "plan": pl, "design": design,
            "profile": prof, "nfs": nfs}


def _mutated(spec, mutate):
    s = json.loads(json.dumps(spec))
    mutate(s)
    s["digest"] = _a()["aw_task_spec_digest"](
        {k: v for k, v in s.items() if k != "digest"})
    return s


# ---------------------------------------------------------------------------
# 1. Security bounds: before parsing, and while checking.
# ---------------------------------------------------------------------------
def test_json_size_is_refused_before_parsing():
    a = _a()
    lim = dict(nf.agent_ops()["limits"], max_spec_bytes=64)
    raw = b"[" + b"0," * 500 + b"0]"
    assert len(raw) > 64
    assert _code(a["aw_parse_json"], raw, limits=lim) == "SPEC_TOO_LARGE"
    # a document that is valid JSON but over the byte cap is refused too
    ok_small = a["aw_parse_json"](b'{"a": 1}', limits=lim)
    assert ok_small == {"a": 1}


def test_json_duplicate_keys_and_non_finite_are_refused():
    a = _a()
    assert _code(a["aw_parse_json"], '{"a": 1, "a": 2}') == "JSON_DUPLICATE_KEY"
    assert _code(a["aw_parse_json"], '{"a": NaN}') == "JSON_NOT_STRICT"
    assert _code(a["aw_parse_json"], '{"a": Infinity}') == "JSON_NOT_STRICT"
    assert _code(a["aw_parse_json"], b'{"a": "\xff"}') == "SPEC_NOT_UTF8"


def test_json_structural_limits():
    a = _a()
    lim = nf.agent_ops()["limits"]
    deep = cur = {}
    for _ in range(lim["max_json_depth"] + 2):
        cur["n"] = {}
        cur = cur["n"]
    assert _code(a["aw_parse_json"], json.dumps(deep)) == "JSON_TOO_DEEP"
    assert _code(a["aw_parse_json"], json.dumps(
        [0] * (lim["max_array_items"] + 1))) == "JSON_ARRAY_TOO_LONG"
    assert _code(a["aw_parse_json"], json.dumps(
        {f"k{i}": 0 for i in range(lim["max_object_keys"] + 1)})) == \
        "JSON_OBJECT_TOO_WIDE"
    assert _code(a["aw_parse_json"], json.dumps(
        "x" * (lim["max_string"] + 1))) == "STRING_TOO_LONG"
    assert _code(a["aw_parse_json"], json.dumps([1, 2, 3]),
                 limits=dict(lim, max_json_nodes=2)) == "JSON_TOO_MANY_NODES"


def _many_ops(n):
    return [{"id": f"o{i}", "kind": "filter", "depends_on": [],
             "params": {"expr": {"op": "gt", "args": [
                 {"col": "amt"}, {"lit": 10}]}}} for i in range(n)]


def test_spec_operation_and_graph_limits(bound):
    a = _a()
    spec = _mutated(bound["spec"],
                    lambda s: s.__setitem__("operations", _many_ops(65)))
    codes = [e["code"] for e in a["aw_validate"](spec)["errors"]]
    assert "SPEC_TOO_MANY_OPERATIONS" in codes
    chained = _many_ops(4)
    for i, op in enumerate(chained):
        op["depends_on"] = [f"o{i - 1}"] if i else []
    spec = _mutated(bound["spec"], lambda s: s.__setitem__("operations",
                                                          chained))
    v = a["aw_validate"](spec, limits=dict(nf.agent_ops()["limits"],
                                          max_graph_edges=2))
    assert "SPEC_GRAPH_TOO_LARGE" in [e["code"] for e in v["errors"]]


def test_spec_parameter_and_expected_result_limits(bound):
    a = _a()
    def pad(s):
        s["operations"][0]["params"]["padding"] = {
            f"k{i}": "y" * 400 for i in range(40)}
    spec = _mutated(bound["spec"], pad)
    v = a["aw_validate"](spec, limits=dict(nf.agent_ops()["limits"],
                                          max_parameter_bytes=256))
    assert "OP_PARAMS_TOO_LARGE" in [e["code"] for e in v["errors"]]
    def oracle(s):
        s["validation"]["oracle"] = {"kind": "expected-values",
                                     "values": [[1], [2], [3]]}
    spec = _mutated(bound["spec"], oracle)
    v = a["aw_validate"](spec, limits=dict(nf.agent_ops()["limits"],
                                          max_expected_values=2))
    assert "ORACLE_TOO_MANY_VALUES" in [e["code"] for e in v["errors"]]
    v = a["aw_validate"](spec, limits=dict(nf.agent_ops()["limits"],
                                          max_expected_result_bytes=8))
    assert "ORACLE_TOO_LARGE" in [e["code"] for e in v["errors"]]


def test_expression_depth_is_bounded(bound):
    expr = {"col": "amt"}
    for _ in range(20):
        expr = {"op": "not", "args": [expr]}
    spec = _mutated(bound["spec"], lambda s: s["operations"][0][
        "params"].__setitem__("expr", expr))
    codes = [e["code"] for e in _a()["aw_validate"](spec)["errors"]]
    # the JSON depth bound is the outer one (each expr node is >= 2 JSON
    # levels); either way a deep expression is refused by name, never run
    assert {"EXPR_TOO_DEEP", "JSON_TOO_DEEP"} & set(codes), codes


def test_spec_memory_and_row_budgets(bound):
    a = _a()
    lim = nf.agent_ops()["limits"]
    spec = _mutated(bound["spec"], lambda s: s["compute"].__setitem__(
        "memory_budget_bytes", lim["max_memory_bytes"] + 1))
    assert "BUDGET_OUT_OF_RANGE" in [e["code"] for e in
                                    a["aw_validate"](spec)["errors"]]
    v = a["aw_validate"](bound["spec"], limits=dict(lim, max_rows=10))
    assert "BUDGET_OUT_OF_RANGE" in [e["code"] for e in v["errors"]]
    v = a["aw_validate"](bound["spec"], limits=dict(lim, max_columns=2))
    assert "SPEC_TOO_MANY_COLUMNS" in [e["code"] for e in v["errors"]]


def test_spec_paths_are_shape_checked_before_execution(bound):
    a = _a()
    spec = _mutated(bound["spec"], lambda s: s["source"].__setitem__(
        "path", "C:/tmp/con.csv"))
    codes = [e["code"] for e in a["aw_validate"](spec)["errors"]]
    assert "PATH_RESERVED_NAME" in codes
    spec = _mutated(bound["spec"], lambda s: s["dataset"].__setitem__(
        "nfs_path", "data\x00.nfs"))
    codes = [e["code"] for e in a["aw_validate"](spec)["errors"]]
    assert "STRING_CONTROL_CHARS" in codes  # the NUL is refused either way
    g = a["aw_guard_path"]("data\x00.nfs")
    assert not g["ok"] and g["code"] == "PATH_NUL"


# ---------------------------------------------------------------------------
# 1b. Path bypasses: every file operation goes through the guard.
# ---------------------------------------------------------------------------
def test_cli_bounds_input_before_parsing(tmp_path):
    import subprocess
    import sys
    from numfast.agent_workflow_cli import _strict
    with pytest.raises(ValueError):
        _strict('{"a": 1, "a": 2}')
    with pytest.raises(ValueError):
        _strict('{"a": NaN}')
    env = dict(os.environ)
    big = tmp_path / "big.json"
    big.write_bytes(b"[" + b"0," * ((4 << 20) // 2) + b"0]")
    over = subprocess.run(
        [sys.executable, "-m", "numfast.agent_workflow_cli", "call",
         "discover", "--input", str(big)],
        capture_output=True, text=True, env=env, timeout=300)
    assert over.returncode == 2, over.stderr
    assert "SPEC_TOO_LARGE" in over.stdout


def test_no_implicit_root_from_a_request_path(bound):
    # the source's own directory is never accepted as its boundary
    out = nf.agent_workflow("discover", {"source": bound["csv"]})
    assert out["status"] == "refused"
    assert out["code"] == "PATH_POLICY_MISSING", out
    out = nf.agent_workflow("profile", {"source": bound["csv"]})
    assert out["status"] == "refused"
    assert out["code"] == "PATH_POLICY_MISSING", out
    ok = nf.agent_workflow("discover", {"source": bound["csv"],
                                       "allowed_roots": [bound["root"]]})
    assert ok["stage"] == "discover"


def test_path_guard_refuses_traversal_and_absolute_outside(bound):
    a = _a()
    root = bound["root"]
    g = a["aw_guard_path"](os.path.join(root, "..", "..", "outside.csv"),
                           allowed_roots=[root])
    assert not g["ok"] and g["code"] == "PATH_OUTSIDE_ALLOWED_ROOT"
    g = a["aw_guard_path"]("C:/Windows/win.ini", allowed_roots=[root])
    assert not g["ok"] and g["code"] == "PATH_OUTSIDE_ALLOWED_ROOT"
    g = a["aw_guard_path"](bound["csv"], allowed_roots=[root])
    assert g["ok"] and os.path.basename(g["path"]) == "src.csv"


def test_caller_root_policy_is_enforced_together_with_spec_roots(bound):
    a = _a()
    other = str(bound["dir"] / "other")
    os.makedirs(other, exist_ok=True)
    # the path is inside the spec's root but not the caller's
    g = a["aw_guard_path"](bound["nfs"], allowed_roots=[other, [bound["root"]]])
    assert not g["ok"] and g["code"] == "PATH_OUTSIDE_ALLOWED_ROOT"
    out = nf.agent_workflow("execute", {"task_spec": bound["spec"],
                                       "allowed_roots": [other]})
    assert out["status"] == "refused"
    assert out["code"] == "PATH_OUTSIDE_ALLOWED_ROOT"


def test_symlink_escape_is_refused(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    outside = tmp_path / "outside.csv"
    outside.write_text("not yours", encoding="utf-8")
    inside = root / "inside.csv"
    inside.write_text("yours", encoding="utf-8")
    link = root / "escape.csv"
    link_in = root / "alias.csv"
    try:
        os.symlink(str(outside), link)
        os.symlink(str(inside), link_in)
    except (OSError, NotImplementedError):
        pytest.skip("this host cannot create symlinks")
    a = _a()
    g = a["aw_guard_path"](str(link), allowed_roots=[str(root)])
    assert not g["ok"] and g["code"] == "PATH_OUTSIDE_ALLOWED_ROOT"
    # positive control: a link that stays inside the root is allowed
    g = a["aw_guard_path"](str(link_in), allowed_roots=[str(root)])
    assert g["ok"] and g["path"].endswith("inside.csv")


def test_reserved_and_device_paths_are_refused(bound):
    a = _a()
    root = bound["root"]
    g = a["aw_guard_path"](os.path.join(root, "nul.csv"),
                           allowed_roots=[root])
    assert not g["ok"] and g["code"] == "PATH_RESERVED_NAME"
    g = a["aw_guard_path"]("\\\\?\\C:\\Windows\\win.ini",
                           allowed_roots=[root])
    assert not g["ok"] and g["code"] == "PATH_DEVICE_NAMESPACE"


def test_file_operation_budget(bound):
    table = nf.open(bound["nfs"])
    out = _a()["aw_execute_task"](table, bound["spec"],
                                  limits={"max_file_ops": 0})
    assert out["status"] == "refused"
    assert out["code"] == "FILE_OP_BUDGET", out


def test_prepare_refuses_outside_and_foreign_overwrite(bound):
    a = _a()
    plan = bound["plan"]["plan"]
    art = bound["design"]["schema_artifact"]
    outside = str(bound["dir"].parent / "outside.nfs")
    out = nf.agent_workflow("prepare", {
        "plan": plan, "schema_artifact": art, "out_path": outside,
        "source": bound["csv"], "format": "csv", "schema": bound["schema"],
        "allowed_roots": [bound["root"]], "register_cache": False})
    assert out["status"] == "refused"
    assert out["code"] == "PATH_OUTSIDE_ALLOWED_ROOT"
    out = nf.agent_workflow("prepare", {
        "plan": plan, "schema_artifact": art, "out_path": bound["nfs"],
        "source": bound["csv"], "format": "csv", "schema": bound["schema"],
        "allowed_roots": [bound["root"]], "register_cache": False})
    assert out["status"] == "refused" and out["code"] == "PATH_EXISTS"


def test_report_path_is_guarded_and_size_bounded(bound, tmp_path):
    a = _a()
    ev_path = str(bound["dir"] / "ev.json")
    with open(ev_path, "w", encoding="utf-8") as fh:
        json.dump({"evidence_version": "execution-evidence-v1"}, fh)
    out = nf.agent_workflow("report", {"path": ev_path,
                                      "allowed_roots": [bound["root"]]})
    assert out["found"] is True
    out = nf.agent_workflow("report", {"path": ev_path,
                                      "allowed_roots": [str(tmp_path)]})
    assert out.get("code") == "PATH_OUTSIDE_ALLOWED_ROOT"
    big = bound["dir"] / "big.json"
    with open(big, "wb") as fh:
        fh.write(b"{" + b" " * (9 << 20) + b"}")
    out = nf.agent_workflow("report", {"path": str(big),
                                      "allowed_roots": [bound["root"]]})
    assert out["found"] is False and "MiB" in out["why"]


def test_execute_refuses_to_overwrite_a_result_file(bound):
    out = nf.agent_workflow("execute", {
        "task_spec": bound["spec"], "save_result": True,
        "result_path": bound["csv"]})
    assert out["status"] == "refused" and out["code"] == "PATH_EXISTS"


# ---------------------------------------------------------------------------
# 2. Identity mutation: one bound identifier changed at a time.
# ---------------------------------------------------------------------------
_MUTATIONS = [
    ("source.sha256", lambda s: s["source"].__setitem__("sha256", "0" * 64),
     "SOURCE_IDENTITY_MISMATCH"),
    ("source.path", lambda s: s["source"].__setitem__(
        "path", s["source"]["path"] + ".other"), "SOURCE_PATH_MISMATCH"),
    ("profile.id", lambda s: s["profile"].__setitem__("id", "sha256:" + "1" * 64),
     "PROFILE_IDENTITY_MISMATCH"),
    ("schema.id", lambda s: s["schema"].__setitem__("id", "sha256:" + "2" * 64),
     "SCHEMA_IDENTITY_MISMATCH"),
    ("ingest_plan.id", lambda s: s["ingest_plan"].__setitem__(
        "id", "sha256:" + "3" * 64), "INGEST_PLAN_IDENTITY_MISMATCH"),
    ("dataset.dataset_id", lambda s: s["dataset"].__setitem__(
        "dataset_id", "sha256:" + "4" * 64), "DATASET_IDENTITY_MISMATCH"),
    ("dataset.rows", lambda s: s["dataset"].__setitem__("rows", 1),
     "DATASET_ROW_COUNT_MISMATCH"),
    ("ingest_plan.contract_registry_version",
     lambda s: s["ingest_plan"].__setitem__(
         "contract_registry_version", "s26-contracts-v0"),
     "CONTRACT_REGISTRY_IDENTITY_MISMATCH"),
]


@pytest.mark.parametrize("name,mutate,want", _MUTATIONS,
                         ids=[m[0] for m in _MUTATIONS])
def test_identity_mutation_is_a_named_refusal(bound, name, mutate, want):
    spec = _mutated(bound["spec"], mutate)
    out = nf.agent_workflow("execute", {"task_spec": spec})
    assert out["status"] == "refused", (name, out)
    assert out.get("code") == want, (name, out.get("code"), out)


def test_swapped_nfs_file_is_refused(bound, tmp_path):
    # a different, valid NFS file at a path the spec names: the content id
    # no longer matches, even though the file is a readable dataset
    other = str(bound["dir"] / "other.nfs")
    t = nf.from_pandas(pd.DataFrame({"id": np.arange(3, dtype=np.int32),
                                    "cat": ["a", "b", "c"],
                                    "x": [1.0, 2.0, 3.0],
                                    "amt": [1.0, 2.0, 3.0],
                                    "flag": [True, False, True]}))
    nf.save(t, other)
    spec = _mutated(bound["spec"], lambda s: s["dataset"].__setitem__(
        "nfs_path", other))
    out = nf.agent_workflow("execute", {"task_spec": spec})
    assert out["status"] == "refused"
    assert out["code"] == "DATASET_IDENTITY_MISMATCH"


def test_changed_source_is_refused(bound):
    src = bound["dir"] / "src_copy.csv"
    src.write_bytes(open(bound["csv"], "rb").read())
    original = src.read_bytes()
    try:
        spec = _mutated(bound["spec"], lambda s: s["source"].__setitem__(
            "path", str(src)))
        # the provenance path differs, so bind it through a second prepare
        a = _a()
        records = a["read_csv"](str(src), None, bound["schema"])
        nfs = str(bound["dir"] / "copy.nfs")
        prep = a["aw_prepare"](
            records, bound["plan"]["plan"], nfs, overwrite=True,
            schema=bound["design"]["schema_artifact"],
            source=str(src), source_sha256=_a()["aw_discover"](
                str(src), allowed_roots=[bound["root"]])["source"][
                    "sha256"],
            profile_id=bound["profile"]["profile_id"],
            rows=len(bound["df"]),
            allowed_roots=[bound["root"]])
        spec["source"]["path"] = str(src)
        spec["source"]["sha256"] = prep["provenance"]["source"]["sha256"]
        spec["dataset"]["nfs_path"] = nfs
        spec["dataset"]["dataset_id"] = prep["dataset_id"]
        spec["digest"] = a["aw_task_spec_digest"](
            {k: v for k, v in spec.items() if k != "digest"})
        ok = nf.agent_workflow("execute", {"task_spec": spec})
        assert ok["status"] == "ok", ok
        # now the source content changes under the same path
        with open(src, "ab") as fh:
            fh.write(b"1,a,0.0,0.0,true\n")
        out = nf.agent_workflow("execute", {"task_spec": spec})
        assert out["status"] == "refused"
        assert out["code"] == "SOURCE_IDENTITY_MISMATCH"
    finally:
        src.write_bytes(original)


def test_identity_refusal_happens_before_any_output_file(bound):
    target = bound["dir"] / "never_written.nfs"
    spec = _mutated(bound["spec"], lambda s: s["profile"].__setitem__(
        "id", "sha256:" + "5" * 64))
    out = nf.agent_workflow("execute", {
        "task_spec": spec, "save_result": True,
        "result_path": str(target)})
    assert out["status"] == "refused"
    assert out["code"] == "PROFILE_IDENTITY_MISMATCH"
    assert not target.exists()


def test_transform_identity_is_bound(bound):
    a = _a()
    h = a["nfs_snapshot_open"](bound["nfs"])
    try:
        info = a["nfs_snapshot_info"](h)
    finally:
        a["nfs_snapshot_close"](h)
    prov = json.loads(json.dumps(info["metadata"]["s26_provenance"]))
    prov["transforms"] = (prov.get("transforms") or []) + [{
        "column": "amt", "transform": "offset", "status": "recommended",
        "reversible": True, "requires_tolerance": False, "applied": False,
        "why": "advisory", "registry_version": "s26-numeric-transforms-v1",
        "id": "sha256:" + "0" * 64}]
    table = nf.open(bound["nfs"])
    new_nfs = str(bound["dir"] / "tampered.nfs")
    nf.save(table, new_nfs, metadata={"s26_provenance": prov}, overwrite=True)
    import hashlib

    def sha(p):
        h2 = hashlib.sha256()
        with open(p, "rb") as fh:
            h2.update(fh.read())
        return "sha256:" + h2.hexdigest()

    def point(s):
        s["dataset"]["nfs_path"] = new_nfs
        s["dataset"]["dataset_id"] = sha(new_nfs)

    spec = _mutated(bound["spec"], point)
    out = nf.agent_workflow("execute", {"task_spec": spec})
    assert out["status"] == "refused"
    assert out["code"] == "TRANSFORM_IDENTITY_MISMATCH", out
    prov["transforms"][-1]["applied"] = True
    nf.save(table, new_nfs, metadata={"s26_provenance": prov}, overwrite=True)
    spec = _mutated(bound["spec"], point)
    out = nf.agent_workflow("execute", {"task_spec": spec})
    assert out["status"] == "refused"
    assert out["code"] == "TRANSFORM_APPLIED", out


def test_stale_profile_is_refused_at_prepare(bound):
    # a profile that is not the plan's: the id is recomputed from the object,
    # so the mismatch is between the profile content and the plan, not a typo
    a = _a()
    stale = json.loads(json.dumps(bound["profile"]["profile"]))
    stale["row_count"] = int(stale.get("row_count") or 0) + 1
    out_path = str(bound["dir"] / "stale.nfs")
    code = _code(a["aw_prepare"], records=a["read_csv"](
        bound["csv"], None, bound["schema"]), plan=bound["plan"]["plan"],
        out_path=out_path, profile=stale, allowed_roots=[bound["root"]])
    assert code == "PROFILE_PLAN_MISMATCH"
    assert not os.path.exists(out_path)


def test_provenance_is_recorded_in_the_dataset_metadata(bound):
    h = _a()["nfs_snapshot_open"](bound["nfs"])
    try:
        info = _a()["nfs_snapshot_info"](h)
    finally:
        _a()["nfs_snapshot_close"](h)
    prov = (info["metadata"] or {}).get("s26_provenance") or {}
    assert prov["plan_id"] == bound["spec"]["ingest_plan"]["id"]
    assert prov["schema_id"] == bound["spec"]["schema"]["id"]
    assert prov["source"]["sha256"] == bound["spec"]["source"]["sha256"]
    assert prov["contract_registry_version"] == _a()["aw_contract_index"]()[
        "contract_version"]


# ---------------------------------------------------------------------------
# 5. Logical schema alternatives: every one passes the same validation.
# ---------------------------------------------------------------------------
def test_variants_reference_real_tables_and_fields():
    a = _a()
    n = 400
    cust = np.arange(n, dtype=np.int32) % 20
    region = np.array(["n", "s", "w", "e"], dtype=object)[cust % 4]
    prof = a["profile_records"]({
        "columns": {
            "customer": {"name": "customer", "values": cust, "logical": "int32"},
            "region": {"name": "region", "values": region, "logical": "text"},
            "amount": {"name": "amount", "values": np.linspace(1, 2, n),
                       "logical": "float64"}},
        "row_count": n}, mode="full")
    sa = a["advise_schema"](prof, workload={"groupby": ["region"]})
    design = a["aw_schema_variants"](prof, sa)
    art = design["schema_artifact"]
    assert art["validation"]["valid"], art["validation"]["errors"]
    logical = [v for v in art["variants"] if v["kind"] == "logical"]
    assert len(logical) >= 2, [v["id"] for v in art["variants"]]
    for v in logical:
        assert v["validation"]["valid"], (v["id"], v["validation"]["errors"])
        table_names = {t["name"] for t in v["tables"]}
        for t in v["tables"]:
            fields = {f["name"] for f in t["fields"]}
            for k in t["candidate_keys"]:
                assert set(k["columns"]) <= fields
                assert k["basis"] in ("measured", "hypothesis")
                assert k["why"]
        for rel in v["relations"]:
            assert rel["child"]["table"] in table_names
            assert rel["parent"]["table"] in table_names
            assert rel["guaranteed"] is False
    comp = design["comparison"]
    assert comp["logical_comparison"]["comparable"] == [v["id"]
                                                       for v in logical]
    assert all(r["kind"] == "physical" for r in comp["rows"]
               if str(r["id"]).startswith("physical-"))
    assert comp["logical_comparison"]["winner"] in {"wide"} | {
        v["id"] for v in logical}


def test_a_tampered_variant_fails_its_validator(bound):
    art = json.loads(json.dumps(bound["design"]["schema_artifact"]))
    logical = [v for v in art["variants"] if v["kind"] == "logical"]
    if not logical:
        pytest.skip("this profile proposes no split alternative")
    logical[0]["tables"][0]["fields"][0]["name"] = "not_a_source_field"
    v = _a()["aw_schema_validate"](art)
    assert not v["valid"]
    assert any(str(e.get("code", "")).startswith("variant-valid:")
               for e in v["errors"]), v["errors"]


# ---------------------------------------------------------------------------
# 7. Encoding: requested vs applied, read back from the file.
# ---------------------------------------------------------------------------
def test_encoding_application_is_read_back(bound):
    app = bound["prepare"]["encoding_application"]
    assert app and len(app) == len(bound["schema"])
    keys = {"recommended_encoding", "requested_encoding", "plan_encoding",
            "applied_encoding", "writer_supported", "fallback_reason"}
    for rec in app:
        assert keys <= set(rec)
        assert rec["applied_encoding"], rec
        assert rec["plan_encoding"] == rec["requested_encoding"]
        assert rec["writer_supported"] == (
            rec["requested_encoding"] in rec["applied_encoding"])
        if not rec["writer_supported"]:
            assert rec["fallback_reason"]
    by = {r["column"]: r for r in app}
    assert "bitmap" in by["flag"]["applied_encoding"]
    assert by["cat"]["applied_encoding"]  # whatever the writer really did
    if by["cat"]["dictionary_section"]:
        assert "dictionary" in by["cat"]["applied_encoding"]
    # the artifact states the four encodings separately, and never fills the
    # applied one before execution
    art = bound["design"]["schema_artifact"]
    for f in art["tables"][0]["fields"]:
        e = f.get("encoding") or {}
        assert {"recommended_encoding", "requested_encoding", "plan_encoding",
                "applied_encoding", "writer_supported",
                "fallback_reason"} <= set(e), (f["name"], e)
        assert e["applied_encoding"] is None
        assert e["plan_encoding"] == by[f["name"]]["requested_encoding"]


def test_the_file_really_contains_the_reported_encodings(bound):
    h = _a()["nfs_snapshot_open"](bound["nfs"])
    try:
        pages = list(h.pages)
    finally:
        _a()["nfs_snapshot_close"](h)
    by = {r["column"]: r for r in
          bound["prepare"]["encoding_application"]}
    names = list(bound["schema"])
    for col, rec in by.items():
        ci = names.index(col)
        encs = set()
        for p in pages:
            if p.get("column") != ci:
                continue
            if p.get("role") == "offsets":
                encs.add("offsets")
            elif p.get("role") == "data":
                encs.add(p.get("encoding"))
        if rec["dictionary_section"]:
            assert "dictionary" in rec["applied_encoding"]
        else:
            assert set(rec["applied_encoding"]) <= (encs | {"dictionary"}), (
                col, rec["applied_encoding"], encs)


# ---------------------------------------------------------------------------
# 8. Backend matrix honesty on a host without a GPU.
# ---------------------------------------------------------------------------
def test_backend_matrix_without_a_gpu_is_not_a_false_pass():
    a = _a()
    saved = a["gpu_capability"]

    def no_gpu():
        raise AttributeError("no gpu_capability on this host")
    a["gpu_capability"] = no_gpu
    try:
        m = a["aw_backend_matrix"]()
    finally:
        a["gpu_capability"] = saved
    assert m["engine"]["gpu_available"] is False
    assert m["engine"]["gpu_ops"] is None
    assert "no gpu_capability" in m["engine"]["gpu_note"]
    # the task-op statuses still come from the contract table, not from a
    # runtime that is absent
    assert all(st in m["vocabulary"]
               for op in m["task_ops"].values()
               for st in op["status"].values())


def test_backend_matrix_is_measured_not_assumed():
    a = _a()
    m = a["aw_backend_matrix"]()
    assert set(m["vocabulary"]) == {"SUPPORTED", "PARTIAL", "UNSUPPORTED",
                                    "NOT_VERIFIED"}
    eng = m["engine"]
    if eng["gpu_available"]:
        assert isinstance(eng["gpu_ops"], list) and eng["gpu_ops"]
        assert "no gpu_capability" not in eng["gpu_note"]
    else:
        # a missing GPU is a recorded absence, never a false SUPPORTED
        assert eng["gpu_ops"] is None
        assert "no gpu_capability" in eng["gpu_note"]
    assert m["executor"]["tableexpr_chain"] == "cpu"
    # the declared chain executor is confirmed by an actual execution
    t = nf.from_pandas(pd.DataFrame({"k": [1, 1, 2], "v": [1.0, 2.0, 3.0]}))
    r = t.query().group(["k"], {"v": ["sum"]}).compile()
    observed = {r.column(n).backend or "host" for n in r.names}
    assert observed <= {"cpu", "host"}, observed
    sel = a["aw_contract_index"]()
    assert "filter" in sel["by_kind"]
