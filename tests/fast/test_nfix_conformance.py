# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""The Python half of the shared NFIX conformance set.

Reads the SAME checked-in .nfix files the Node runtime reads
(``numfast-native/ts-relational/test/fixtures/nfix``), recomputes every
expected output with the independent oracle, and requires an exact match.
Nothing is regenerated here: goldens change only by running
``gen_nfix.py`` deliberately and reviewing the diff.
"""
import importlib.util
import json
import sys
from pathlib import Path

import pytest

BASE = (Path(__file__).resolve().parents[2] / "numfast-native"
        / "ts-relational" / "test")
FIXTURES = BASE / "fixtures" / "nfix"


def _load(name, path):
    """Import a fixture-side module by path without touching sys.path."""
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod  # makes the generator's `from nfix import` work
    spec.loader.exec_module(mod)
    return mod


nfix = _load("nfix", BASE / "nfix.py")
_load("oracle", BASE / "oracle.py")
gen = _load("gen_nfix", BASE / "gen_nfix.py")


@pytest.mark.fast
def test_nfix_goldens_match_the_independent_oracle():
    manifest = json.loads((FIXTURES / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["format"] == "NFIX"
    listed = set()
    for case in manifest["cases"]:
        path = FIXTURES / case["file"]
        listed.add(case["file"])
        rec = nfix.read_record(path)
        assert rec["op"] == case["op"], case["file"]
        if rec["params"].get("expect_error"):
            # An error record pins a refusal: no outputs, the named error.
            assert rec["outputs"] == [], case["file"]
            with pytest.raises(ValueError) as ei:
                gen.run_case(rec["op"], rec["params"], rec["inputs"])
            assert rec["params"]["expect_error"] in str(ei.value), case["file"]
            continue
        got = gen.run_case(rec["op"], rec["params"], rec["inputs"])
        want = rec["outputs"]
        assert len(got) == len(want), case["file"]
        for g, w in zip(got, want):
            assert g == w, f"{case['file']}: column {w.name} differs"


@pytest.mark.fast
def test_every_nfix_file_is_in_the_manifest():
    manifest = json.loads((FIXTURES / "manifest.json").read_text(encoding="utf-8"))
    listed = {case["file"] for case in manifest["cases"]}
    on_disk = {p.name for p in FIXTURES.glob("*.nfix")}
    assert on_disk == listed, (
        "fixtures changed without the manifest: regenerate with gen_nfix.py")
