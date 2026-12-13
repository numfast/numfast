# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""Cross-runtime Group parity: the REAL Python runtime vs the NFIX goldens.

The goldens are produced by the independent oracle; this test executes the
same grouping programs through Python's public ``Chain.group`` and requires
the same values, dtypes, validity and group order. Node replays the same files
(``ts-relational/test/conformance.mjs``), so both runtimes are checked against
one definition of the result.
"""
import importlib.util
import json
import math
import struct
import sys
from pathlib import Path

import numpy as np
import pytest

BASE = (Path(__file__).resolve().parents[2] / "numfast-native"
        / "ts-relational" / "test")
FIXTURES = BASE / "fixtures" / "nfix"

_NP = {"int32": np.int32, "int64": np.int64, "float32": np.float32,
       "float64": np.float64, "bool": np.bool_}


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


nfix = _load("nfix", BASE / "nfix.py")


def _series(kernel, col):
    import numfast as nf
    data = np.array(col.values,
                    dtype=np.int32 if col.dtype == "text" else _NP[col.dtype])
    validity = None if col.validity is None else np.array(col.validity, dtype=bool)
    sidecar = {"values": list(col.dictionary)} if col.dtype == "text" else None
    return nf.Series(kernel, col.name, data, col.dtype, validity=validity,
                     sidecar=sidecar)


def _table(kernel, cols):
    import numfast as nf
    return nf.Table(kernel, {c.name: _series(kernel, c) for c in cols})


def _logical_valid(validity, n):
    return [1] * n if validity is None else list(validity)


def _same_float(got, want, dtype, tol, strict_zero):
    if got != got and want != want:
        return True
    if got == 0.0 and want == 0.0:
        if not strict_zero:
            return True
        return struct.pack("<d", float(got)) == struct.pack("<d", float(want))
    if got == want:
        return True
    scale = max(abs(got), abs(want))
    return abs(got - want) <= max(tol * scale, 1e-300)


def _check_column(expected, actual, tol):
    assert str(actual.dtype) == expected.dtype, (
        f"{expected.name}: dtype {actual.dtype} != {expected.dtype}")
    n = len(expected.values)
    got = np.asarray(actual.to_numpy()).tolist()
    assert len(got) == n, f"{expected.name}: rows {len(got)} != {n}"
    got_v = _logical_valid(actual.validity, n)
    want_v = _logical_valid(expected.validity, n)
    assert got_v == want_v, f"{expected.name}: validity differs"
    strict_zero = expected.name.endswith((".min", ".max"))
    for i, (g, w) in enumerate(zip(got, expected.values)):
        if want_v[i] == 0:
            continue
        if expected.dtype == "text":
            assert g == expected.dictionary[w], (
                f"{expected.name}[{i}]: {g!r} != {expected.dictionary[w]!r}")
        elif expected.dtype in ("float32", "float64"):
            assert _same_float(float(g), float(w), expected.dtype, tol,
                               strict_zero), (
                f"{expected.name}[{i}]: {g!r} != {w!r}")
        else:
            assert g == w, f"{expected.name}[{i}]: {g!r} != {w!r}"


@pytest.mark.fast
def test_python_group_matches_the_shared_nfix_goldens():
    import numfast as nf
    kernel = nf.get_kernel()
    app = nf.app()
    manifest = json.loads((FIXTURES / "manifest.json").read_text(encoding="utf-8"))
    cases = [c for c in manifest["cases"] if c["op"] == "group"]
    assert cases, "no group fixtures in the manifest"
    for case in cases:
        rec = nfix.read_record(FIXTURES / case["file"])
        table = _table(kernel, rec["inputs"])
        chain = app.query(table).group(rec["params"]["keys"],
                                       rec["params"]["aggs"])
        result = chain.compile()
        for expected in rec["outputs"]:
            tol = 1e-6 if expected.dtype == "float32" else 1e-12
            if expected.name.endswith((".sum", ".mean")):
                tol = max(tol, 1e-9)
            _check_column(expected, result.column(expected.name), tol)


@pytest.mark.fast
def test_python_join_and_lookup_match_the_shared_nfix_goldens():
    """The same NFIX join/lookup records through Python's nf.join/nf.lookup."""
    import numfast as nf
    kernel = nf.get_kernel()
    manifest = json.loads((FIXTURES / "manifest.json").read_text(encoding="utf-8"))
    cases = [c for c in manifest["cases"] if c["op"] in ("join", "lookup")]
    assert cases, "no join/lookup fixtures in the manifest"
    for case in cases:
        rec = nfix.read_record(FIXTURES / case["file"])
        cols = {c.name: _series(kernel, c) for c in rec["inputs"]}
        if rec["op"] == "join":
            out = nf.join(cols["left_keys"], cols["left_values"],
                          cols["right_keys"], cols["right_values"],
                          how=rec["params"].get("how", "inner"))
        else:
            out = nf.lookup(cols["build"], cols["probe"])
        for expected in rec["outputs"]:
            if expected.name == "k":
                assert out["k"] == expected.values[0], case["file"]
                continue
            _check_column(expected, out[expected.name], 1e-12)


@pytest.mark.fast
def test_python_rolling_matches_the_shared_nfix_goldens():
    """The NFIX rolling records through Python's public Expr.rolling."""
    import numfast as nf
    kernel = nf.get_kernel()
    app = nf.app()
    manifest = json.loads((FIXTURES / "manifest.json").read_text(encoding="utf-8"))
    cases = [c for c in manifest["cases"] if c["op"] == "rolling"]
    assert cases, "no rolling fixtures in the manifest"
    for case in cases:
        rec = nfix.read_record(FIXTURES / case["file"])
        p = rec["params"]
        table = _table(kernel, rec["inputs"])
        result = app.query(table).derive(
            p["out"], app.c(p["source"]).rolling(
                p["agg"], p["window"], p["min_periods"])).compile()
        for expected in rec["outputs"]:
            tol = 1e-6 if expected.dtype == "float32" else 1e-12
            _check_column(expected, result.column(expected.name), tol)
