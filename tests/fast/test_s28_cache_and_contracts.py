# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""S28: NumFast cache-root contract and operation result contracts.

Regression for the S27 N01 failure: ``NUMFAST_CACHE_DIR`` used to be three
incompatible things at once (``<env>/import-guard`` for the AST guard,
``<env>/numfast/adaptive`` for local cost calibration, and ``<env>`` itself
as the managed dataset cache root). A fresh isolated root therefore became
a foreign non-empty directory without a ``.numfast-cache`` marker, and
``prepare`` with its default cache registration refused with NotACacheDir.

The contract now is one root with disjoint subdirectories
(``import-guard/``, ``adaptive/``, ``cache/datasets/``); the strict
``ensure_root`` ownership rule is unchanged, and legacy layouts keep
working (a root that itself carries the dataset marker is still the
dataset cache root; the old adaptive path is still read).
"""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path

import pytest

import numfast as nf

ROOT = Path(__file__).resolve().parents[2]


def _learn():
    path = ROOT / "src" / "Semantic" / "AdaptivePlanner" / "_lib" / "learn.py"
    spec = importlib.util.spec_from_file_location("s28_learn", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _alias():
    return nf.get_kernel().alias


def _csv(path, n=120):
    lines = ["id,cat,x"]
    for i in range(n):
        lines.append(f"{i},{'abc'[i % 3]},{i * 0.5:.2f}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_fresh_cache_root_uses_disjoint_subdirectories(tmp_path, monkeypatch):
    root = tmp_path / "cache-root"
    monkeypatch.setenv("NUMFAST_CACHE_DIR", str(root))

    from numfast._builder import _loader
    assert _loader._guard_cache_dir() == root / "import-guard"

    learn = _learn()
    assert learn.default_path() == str(root / "adaptive" /
                                       "observations.json")

    a = _alias()
    assert a["nfs_cache_default_root"]() == str(root / "cache" / "datasets")

    # The import-guard writes into the shared root before prepare registers
    # a dataset; the dataset cache still gets its own empty directory.
    guard = root / "import-guard"
    guard.mkdir(parents=True)
    (guard / "probe.ok").write_text("ok", encoding="utf-8")

    ensured = Path(a["nfs_cache_ensure_root"](
        a["nfs_cache_default_root"]()))
    assert ensured == root / "cache" / "datasets"
    assert (ensured / ".numfast-cache").is_file()

    # Strictness is NOT weakened: the shared root (non-empty, no marker) is
    # still refused when passed explicitly as the dataset cache root.
    with pytest.raises(Exception, match="not empty"):
        a["nfs_cache_ensure_root"](str(root))


def test_default_cache_root_without_env(tmp_path, monkeypatch):
    monkeypatch.delenv("NUMFAST_CACHE_DIR", raising=False)
    base = tmp_path / "base"
    monkeypatch.setenv("LOCALAPPDATA", str(base))
    monkeypatch.setenv("XDG_CACHE_HOME", str(base))

    from numfast._builder import _loader
    assert _loader._guard_cache_dir() == base / "numfast" / "import-guard"
    learn = _learn()
    assert learn.default_path() == str(
        base / "numfast" / "adaptive" / "observations.json")
    assert _alias()["nfs_cache_default_root"]() == str(
        base / "numfast" / "cache" / "datasets")


def test_legacy_dataset_cache_root_with_marker_is_preserved(tmp_path,
                                                            monkeypatch):
    a = _alias()
    legacy = tmp_path / "legacy-cache"
    a["nfs_cache_ensure_root"](str(legacy))
    assert (legacy / ".numfast-cache").is_file()
    monkeypatch.setenv("NUMFAST_CACHE_DIR", str(legacy))
    assert a["nfs_cache_default_root"]() == str(legacy)


def test_legacy_adaptive_store_is_still_read(tmp_path, monkeypatch):
    root = tmp_path / "root"
    monkeypatch.setenv("NUMFAST_CACHE_DIR", str(root))
    learn = _learn()
    legacy = root / "numfast" / "adaptive" / "observations.json"
    learn.save(learn.empty(), path=str(legacy))
    data, used = learn.load()
    assert used == str(legacy)
    assert data["schema"] == learn.SCHEMA
    # New writes go to the split location.
    learn.save(learn.empty())
    assert (root / "adaptive" / "observations.json").is_file()


def test_legacy_adaptive_record_writes_to_new_path(tmp_path, monkeypatch):
    root = tmp_path / "root"
    monkeypatch.setenv("NUMFAST_CACHE_DIR", str(root))
    learn = _learn()
    legacy = root / "numfast" / "adaptive" / "observations.json"
    learn.save(learn.empty(), path=str(legacy))
    before = legacy.read_bytes()
    out = learn.record(
        [{"key": "k1", "predicted_ms": 10.0, "actual_ms": 12.0,
          "chosen": True, "hits": 1, "misses": 0, "bytes": 0}],
        hardware={"platform": "test"}, numfast_version="test")
    assert out["saved"] is True
    new_path = root / "adaptive" / "observations.json"
    assert Path(out["path"]) == new_path
    assert new_path.is_file()
    assert legacy.read_bytes() == before


def test_shared_root_platform_branch(tmp_path, monkeypatch):
    learn = _learn()
    env_root = tmp_path / "env-root"
    monkeypatch.setenv("NUMFAST_CACHE_DIR", str(env_root))
    assert learn._cache_root() == env_root
    monkeypatch.delenv("NUMFAST_CACHE_DIR", raising=False)
    la = tmp_path / "localappdata"
    xdg = tmp_path / "xdg"
    monkeypatch.setenv("LOCALAPPDATA", str(la))
    monkeypatch.setenv("XDG_CACHE_HOME", str(xdg))
    expected = la / "numfast" if os.name == "nt" else xdg / "numfast"
    assert learn._cache_root() == expected


def _prepare_inputs(tmp_path):
    csv = tmp_path / "t.csv"
    _csv(csv)
    schema = {"id": "int32", "cat": "text", "x": "float64"}
    allowed = [str(tmp_path)]
    nf.agent_workflow("discover", {"source": str(csv),
                                   "allowed_roots": allowed})
    prof = nf.agent_workflow("profile", {
        "source": str(csv), "schema": schema, "allowed_roots": allowed})
    rec = nf.agent_workflow("recommend", {"profile": prof["profile"]})
    pl = nf.agent_workflow("plan_ingest", {
        "profile": prof["profile"], "schema_advice": rec["schema_advice"],
        "encoding_advice": rec["encoding_advice"],
        "numeric_advice": rec["numeric_advice"]})
    design = nf.agent_workflow("design_schema", {
        "profile": prof["profile"], "schema_advice": rec["schema_advice"],
        "encoding_advice": rec["encoding_advice"],
        "numeric_advice": rec["numeric_advice"], "plan": pl["plan"]})
    return {
        "plan": pl["plan"], "out_path": str(tmp_path / "t.nfs"),
        "source": str(csv), "format": "csv", "schema": schema,
        "schema_artifact": design["schema_artifact"],
        "allowed_roots": allowed, "profile_id": prof["profile_id"],
        "profile": prof["profile"], "rows": 120}


def test_prepare_with_default_cache_in_isolated_root(tmp_path, monkeypatch):
    root = tmp_path / "cache-root"
    monkeypatch.setenv("NUMFAST_CACHE_DIR", str(root))
    guard = root / "import-guard"
    guard.mkdir(parents=True)
    (guard / "probe.ok").write_text("ok", encoding="utf-8")
    prep = nf.agent_workflow("prepare", _prepare_inputs(tmp_path))
    assert prep.get("status") != "refused", prep
    assert "execution" in prep
    assert pref_ok(prep)
    assert prep["cache_registration"]["registered"] is True
    assert (root / "cache" / "datasets" / ".numfast-cache").is_file()


def test_prepare_cache_refusal_leaves_no_output(tmp_path, monkeypatch):
    root = tmp_path / "cache-root"
    monkeypatch.setenv("NUMFAST_CACHE_DIR", str(root))
    guard = root / "import-guard"
    guard.mkdir(parents=True)
    (guard / "probe.ok").write_text("ok", encoding="utf-8")
    inputs = _prepare_inputs(tmp_path)
    foreign = tmp_path / "foreign-cache"
    foreign.mkdir()
    (foreign / "keep.txt").write_text("keep", encoding="utf-8")
    out_nfs = tmp_path / "foreign.nfs"
    payload = dict(inputs)
    payload["out_path"] = str(out_nfs)
    payload["cache_dir"] = str(foreign)
    out = nf.agent_workflow("prepare", payload)
    assert out["status"] == "refused"
    assert "execution" not in out
    assert isinstance(out.get("message"), str) and out["message"]
    assert not out_nfs.exists()
    assert (foreign / "keep.txt").is_file()


def pref_ok(prep):
    """Prepare's success branch carries its documented required fields."""
    return all(k in prep for k in ("stage", "execution", "nfs_identity",
                                   "dataset_id", "roundtrip_exact"))


def test_prepare_refusal_shape_has_no_execution(tmp_path):
    plan = {"plan_version": "1", "fields": []}
    out = nf.agent_workflow("prepare", {
        "plan": plan, "out_path": str(tmp_path / "x.nfs")})
    assert out["status"] == "refused"
    assert out["code"] == "PATH_POLICY_MISSING"
    assert isinstance(out.get("message"), str) and out["message"]
    assert "details" in out
    assert "execution" not in out


def test_protocol_output_declares_two_forms():
    reg = nf.agent_ops()
    assert reg["count"] >= 13
    for name in ("prepare", "execute", "profile", "build_plan", "validate"):
        out = reg["operations"][name]["output"]
        assert out["type"] == "object"
        branches = out["oneOf"]
        assert len(branches) == 2
        refused = [b for b in branches
                   if (b.get("properties") or {}).get("status", {}).get(
                       "const") == "refused"]
        assert len(refused) == 1
        assert {"status", "code"} <= set(refused[0]["required"])
        assert "execution" not in refused[0].get("required", [])
        success = [b for b in branches if b is not refused[0]][0]
        assert success["not"]["properties"]["status"]["const"] == "refused"
        if name == "prepare":
            assert "execution" in success["required"]

    schema = nf.get_kernel().alias["aw_protocol_output_schema"]("prepare")
    assert schema["type"] == "object"
    assert len(schema["oneOf"]) == 2
