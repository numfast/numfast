# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""Operation contracts: validity, registry freshness and CPU conformance.

The contracts are the spec; this test keeps them honest mechanically:
every contract validates against the schema, the generated registry and
reference are up to date, and every shared vector passes on the native CPU
backend. The WASM browser/worker backends are covered by their own runners
(contracts/README.md), never silently assumed here.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
CONTRACTS = ROOT / "contracts"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def build_mod():
    return _load("nf_contracts_build", CONTRACTS / "build.py")


@pytest.mark.fast
def test_every_contract_is_valid(build_mod):
    errors = []
    contracts = [(p, json.loads(p.read_text(encoding="utf-8")))
                 for p in build_mod.contract_files()]
    assert len(contracts) >= 5
    build_mod.validate(contracts, errors)
    assert errors == []


@pytest.mark.fast
def test_registry_and_reference_are_current(build_mod):
    contracts = [(p, json.loads(p.read_text(encoding="utf-8")))
                 for p in build_mod.contract_files()]
    on_disk = json.loads((CONTRACTS / "registry.json").read_text(encoding="utf-8"))
    assert on_disk == build_mod.registry(contracts), (
        "contracts/registry.json is stale: run python contracts/build.py")
    doc = (ROOT / "docs" / "CONTRACTS.md").read_text(encoding="utf-8")
    assert doc == build_mod.reference(contracts), (
        "docs/CONTRACTS.md is stale: run python contracts/build.py")


@pytest.mark.fast
def test_declared_backend_status_does_not_contradict_measurements(build_mod):
    errors, notes = [], []
    contracts = [(p, json.loads(p.read_text(encoding="utf-8")))
                 for p in build_mod.contract_files()]
    build_mod.check_against_status(contracts, errors, notes)
    assert errors == []


@pytest.mark.fast
def test_cpu_conformance_vectors_pass():
    run_python = _load("nf_run_python",
                       CONTRACTS / "conformance" / "run_python.py")
    entries = run_python.run_all()
    assert entries, "no conformance vectors ran"
    failed = [e for e in entries if e["status"] != "PASS"]
    assert not failed, failed
