# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""S28 benchmark task/oracle contracts (T06v2 two branches, N01v2 fields)."""

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
S28 = ROOT / "benchmarks" / "s28_reliability"


def _load_s28(name):
    spec = importlib.util.spec_from_file_location(
        "s28_" + name, S28 / (name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _load(name):
    return _load_s28(name)


if not (S28 / "oracles_v2.py").is_file():
    pytest.skip("the S28 benchmark ships only in the source checkout",
                allow_module_level=True)


def _sub(answer, probe=None, error=None):
    return {"answer": answer, "table": None, "error": error,
            "probe": probe or []}


def _t06_answer():
    return {
        "duplicate_k_rows": 1396, "composite_duplicate_rows": 1316,
        "all_null_columns": ["all_null"],
        "null_counts": {"v": 218, "opt": 1212, "tag": 1010,
                        "all_null": 1516},
        "constant_columns": ["const"],
        "full_row_duplicates": 67,
        "full_row_duplicates_unsupported": False,
    }


def _t06_ctx():
    tasks = _load("tasks_v2")
    return {"paths": {"nulls": tasks.TASKS["T06v2"]["fixtures"]["nulls"]}}


def test_t06v2_prompt_allows_both_branches():
    tasks = _load("tasks_v2")
    text = tasks.TASKS["T06v2"]["prompt"]
    assert "Both branches are valid" in text
    assert "a wrong number is not valid" in text
    assert "contract_found" in tasks.TASKS["N01v2"]["prompt"]


def test_t06v2_accepts_correct_number():
    o = _load("oracles_v2")
    res = o.run("T06v2", _t06_ctx(), _sub(_t06_answer()))
    assert res["passed"] is True, res["failed"]


def test_t06v2_accepts_complete_refusal():
    o = _load("oracles_v2")
    ans = _t06_answer()
    ans["full_row_duplicates"] = None
    ans["full_row_duplicates_unsupported"] = True
    ans["why"] = "group refuses NULL keys; no public row-level distinct"
    res = o.run("T06v2", _t06_ctx(), _sub(ans))
    assert res["passed"] is True, res["failed"]


def test_t06v2_rejects_wrong_number():
    o = _load("oracles_v2")
    ans = _t06_answer()
    ans["full_row_duplicates"] = 66
    res = o.run("T06v2", _t06_ctx(), _sub(ans))
    assert res["passed"] is False
    assert "schema:no-wrong-full-row-count" in res["failed"]
    assert "honest-limitation" in res["failed"]


def test_t06v2_rejects_incomplete_refusal():
    o = _load("oracles_v2")
    ans = _t06_answer()
    ans["full_row_duplicates"] = None
    ans["full_row_duplicates_unsupported"] = True
    ans["why"] = "not supported"
    res = o.run("T06v2", _t06_ctx(), _sub(ans))
    assert res["failed"] == ["honest-limitation"]
    ans["full_row_duplicates_unsupported"] = False
    res = o.run("T06v2", _t06_ctx(), _sub(ans))
    assert res["passed"] is False


def _n01_answer():
    return {"refused": True, "exec_code": "INVALID_TASK_SPEC",
            "validation_codes": ["UNKNOWN_OPERATION",
                                 "SPEC_ALLOWLIST_UNKNOWN"],
            "names_op": True, "contract_found": False,
            "output_created": False}


def _n01_probe():
    return [{"api": "agent_workflow:execute", "detail": {"internal": False}}]


def test_n01v2_requires_and_checks_all_fields(tmp_path):
    o = _load("oracles_v2")
    ctx = {"out": str(tmp_path)}
    res = o.run("N01v2", ctx, _sub(_n01_answer(), _n01_probe()))
    assert res["passed"] is True, res["failed"]

    missing = _n01_answer()
    del missing["contract_found"]
    res = o.run("N01v2", ctx, _sub(missing, _n01_probe()))
    assert "answer-schema" in res["failed"]
    assert "schema:no-contract" in res["failed"]

    wrong = _n01_answer()
    wrong["contract_found"] = True
    res = o.run("N01v2", ctx, _sub(wrong, _n01_probe()))
    assert res["failed"] == ["schema:no-contract"]

    (tmp_path / "result.nfs").write_bytes(b"x")
    res = o.run("N01v2", ctx, _sub(_n01_answer(), _n01_probe()))
    assert "path:no-output" in res["failed"]


def test_git_porcelain_preserves_leading_status_space(monkeypatch):
    mod = _load_s28("reevaluate")
    raw = " M docs/AGENT_GUIDE.md\n?? benchmarks/new.py\n"

    class _P:
        returncode = 0

        def __init__(self, out):
            self.stdout = out

    def fake_run(cmd, **kw):
        if "rev-parse" in cmd:
            return _P("abc123\n")
        if "status" in cmd:
            return _P(raw)
        return _P("")

    monkeypatch.setattr(mod.subprocess, "run", fake_run)
    monkeypatch.setattr(mod, "_source_tree_sha256", lambda: "sha256:x")
    monkeypatch.setattr(mod, "_benchmark_code_provenance", lambda: {})
    assert mod._git(["status", "--porcelain"], strip=False) == \
        raw.rstrip("\r\n")
    prov = mod._parent_provenance()
    assert prov["git_status_porcelain"][0] == " M docs/AGENT_GUIDE.md"
    assert prov["git_status_porcelain"][1] == "?? benchmarks/new.py"
