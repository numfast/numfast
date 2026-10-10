# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""Join extension version parity: runtime metadata matches manifest."""
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib  # type: ignore


def test_join_setup_version_matches_manifest():
    import importlib.util
    import sys

    root = Path(__file__).resolve().parents[2]
    toml_path = root / "src" / "Relational" / "Join" / "Join.toml"
    with open(toml_path, "rb") as f:
        manifest_version = tomllib.load(f)["version"]
    py_path = root / "src" / "Relational" / "Join" / "Join.py"
    sys.path.insert(0, str(py_path.parent))
    try:
        spec = importlib.util.spec_from_file_location("Join_ext", py_path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        sys.path.remove(str(py_path.parent))

    class FakeKernel:
        def __init__(self):
            self.metadata = {}

    kernel = FakeKernel()
    mod.setup(kernel)
    assert kernel.metadata["Join"]["version"] == manifest_version == "0.2.0"
