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
                                       rec["params"]["aggs"],
                                       ddof=rec["params"].get("ddof", 0))
        result = chain.compile()
        for expected in rec["outputs"]:
            tol = 1e-6 if expected.dtype == "float32" else 1e-12
            if expected.name.endswith((".sum", ".mean", ".var", ".std")):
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


def _apply_pre_chain(q, app, pre):
    """Row-space pre-op of an NFIX record through the public chain."""
    if not pre:
        return q
    if pre["op"] == "sort":
        return q.sort(*(pre.get("keys") or [pre["key"]]),
                      desc=pre.get("desc", False))
    if pre["op"] == "filter":
        pr = pre["predicate"]
        return q.filter(_cmp_expr(app, pr["op"], pr["source"], pr["value"]))
    if pre["op"] == "slice":
        return q.limit(pre["limit"], pre.get("offset", 0))
    raise AssertionError(pre["op"])  # pragma: no cover - manifest-owned set


@pytest.mark.fast
def test_python_text_expressions_match_the_shared_nfix_goldens():
    """The S11 text records through the public ``Expr.str_*`` expressions.

    Node replays the same files through ``Expr.str*``; the dictionary rides
    the Series sidecar, so the expressions decode exactly like a text column.
    Values, dtypes and validity must match the golden.
    """
    import numfast as nf
    kernel = nf.get_kernel()
    app = nf.app()
    manifest = json.loads((FIXTURES / "manifest.json").read_text(encoding="utf-8"))
    cases = [c for c in manifest["cases"] if c["op"] == "text"]
    assert cases, "no text fixtures in the manifest"
    seen = set()
    for case in cases:
        rec = nfix.read_record(FIXTURES / case["file"])
        p = rec["params"]
        table = _table(kernel, rec["inputs"])
        e = app.c(p["source"])
        if p["fn"] == "length":
            e = e.str_len()
        elif p["fn"] == "contains":
            e = e.str_contains(p["needle"])
        elif p["fn"] == "startswith":
            e = e.str_startswith(p["needle"])
        elif p["fn"] == "endswith":
            e = e.str_endswith(p["needle"])
        elif p["fn"] == "equals":
            e = e.str_eq(p["needle"])
        else:  # pragma: no cover - the manifest owns the fn set
            raise AssertionError(p["fn"])
        q = _apply_pre_chain(app.query(table), app, p.get("pre"))
        result = q.derive(p["out"], e).compile()
        for expected in rec["outputs"]:
            _check_column(expected, result.column(expected.name), 0.0)
        seen.add(p["fn"])
    assert seen == {"length", "contains", "startswith", "endswith", "equals"}, \
        seen


@pytest.mark.fast
def test_python_isin_matches_the_shared_nfix_goldens():
    """The S12 isin records through the public ``Expr.isin`` (and the IR node).

    The empty needle set is refused by the public facade (S11 pin), so its
    record is replayed at the IR level: the node is total and answers
    all-false with the input validity. The NULL-needle record pins the named
    refusal. Text columns ride their int32 dictionary codes throughout.
    """
    import numfast as nf
    kernel = nf.get_kernel()
    a = kernel.alias
    app = nf.app()
    manifest = json.loads((FIXTURES / "manifest.json").read_text(encoding="utf-8"))
    cases = [c for c in manifest["cases"] if c["op"] == "isin"]
    assert cases, "no isin fixtures in the manifest"
    seen = set()
    for case in cases:
        rec = nfix.read_record(FIXTURES / case["file"])
        p = rec["params"]
        if p.get("expect_error"):
            with pytest.raises(ValueError) as ei:
                app.c(p["source"]).isin(p["needles"])
            assert p["expect_error"] in str(ei.value), case["file"]
            seen.add("error")
            continue
        if p.get("replay") == "ir":
            jobs = [_nfix_series(a, c) for c in rec["inputs"]]
            src = next(c for c in rec["inputs"] if c.name == p["source"])
            rank = {v: i for i, v in enumerate(src.dictionary)}
            ranks = sorted({rank[v] for v in p["needles"] if v in rank})
            jobs.append(a["ir_isin"](p["out"], p["source"],
                                     len(src.dictionary), ranks))
            bufs = a["cpu_execute"](a["compile"](jobs)["nodes"])
            for expected in rec["outputs"]:
                _check_nfix_buffer(expected, bufs[expected.name],
                                   bufs.get(expected.name + "#validity"))
            seen.add("ir")
            continue
        result = (app.query(_table(kernel, rec["inputs"]))
                  .derive(p["out"], app.c(p["source"]).isin(p["needles"]))
                  .compile())
        for expected in rec["outputs"]:
            _check_column(expected, result.column(expected.name), 0.0)
        seen.add("public")
    assert seen == {"public", "ir", "error"}, seen


@pytest.mark.fast
def test_python_sort_matches_the_shared_nfix_goldens():
    """S13 sort records through the public ``Chain.sort`` (and the IR node).

    The pinned contract: lexicographic by the key order (key[0] major), a row
    with ANY NULL key goes last in input order independent of direction,
    stable among fully valid rows, per-key direction at the IR, TEXT by the
    string VALUE whatever the dictionary order. The per-key-desc record is
    replayed at the IR level because the v0 facade takes ONE desc flag.
    """
    import numfast as nf
    kernel = nf.get_kernel()
    a = kernel.alias
    app = nf.app()
    manifest = json.loads((FIXTURES / "manifest.json").read_text(encoding="utf-8"))
    cases = [c for c in manifest["cases"] if c["op"] == "sort"]
    assert cases, "no sort fixtures in the manifest"
    seen = set()
    for case in cases:
        rec = nfix.read_record(FIXTURES / case["file"])
        p = rec["params"]
        keys = p.get("keys") or [p["key"]]
        if p.get("replay") == "ir":
            bufs = a["cpu_execute"](a["compile"](_nfix_jobs(a, rec))["nodes"])
            for expected in rec["outputs"]:
                _check_nfix_buffer(expected, bufs[expected.name],
                                   bufs.get(expected.name + "#validity"))
            seen.add("ir")
            continue
        result = (app.query(_table(kernel, rec["inputs"]))
                  .sort(*keys, desc=p.get("desc", False)).compile())
        for expected in rec["outputs"]:
            _check_column(expected, result.column(expected.name), 0.0)
        seen.add("multi" if len(keys) > 1 else "single")
    assert seen == {"ir", "multi", "single"}, seen


@pytest.mark.fast
def test_python_is_null_matches_the_shared_nfix_goldens():
    """S13 is_null records through the public ``Expr.is_null``.

    Each record may pin a row-space pre-op (sort/filter/slice) that the public
    chain runs first: the mask must describe the CURRENT rows, and its output
    is fully valid (a NULL row answers True, never UNKNOWN).
    """
    import numfast as nf
    kernel = nf.get_kernel()
    app = nf.app()
    manifest = json.loads((FIXTURES / "manifest.json").read_text(encoding="utf-8"))
    cases = [c for c in manifest["cases"] if c["op"] == "is_null"]
    assert cases, "no is_null fixtures in the manifest"
    seen = set()
    for case in cases:
        rec = nfix.read_record(FIXTURES / case["file"])
        p = rec["params"]
        q = app.query(_table(kernel, rec["inputs"]))
        pre = p.get("pre")
        if pre:
            if pre["op"] == "sort":
                q = q.sort(*(pre.get("keys") or [pre["key"]]),
                           desc=pre.get("desc", False))
            elif pre["op"] == "filter":
                pr = pre["predicate"]
                q = q.filter(_cmp_expr(app, pr["op"], pr["source"], pr["value"]))
            elif pre["op"] == "slice":
                q = q.limit(pre["limit"], pre.get("offset", 0))
            else:  # pragma: no cover - the manifest owns the pre-op set
                raise AssertionError(pre["op"])
            seen.add("pre_" + pre["op"])
        result = q.derive(p["out"], app.c(p["source"]).is_null()).compile()
        for expected in rec["outputs"]:
            _check_column(expected, result.column(expected.name), 0.0)
    assert {"pre_sort", "pre_filter", "pre_slice"} <= seen, seen


def _cmp_expr(app, op, left, right):
    e = app.c(left)
    return {"==": e == right, "!=": e != right, "<": e < right,
            "<=": e <= right, ">": e > right, ">=": e >= right}[op]


@pytest.mark.fast
def test_python_unique_matches_the_shared_nfix_goldens():
    """The S11 unique records through the public ``nf.unique`` op.

    uniq ascending in the input dtype, inv int64 with -1 for invalid rows,
    ng = distinct valid count: the same {uniq, inv, ng} contract Node checks.
    """
    import numfast as nf
    kernel = nf.get_kernel()
    manifest = json.loads((FIXTURES / "manifest.json").read_text(encoding="utf-8"))
    cases = [c for c in manifest["cases"] if c["op"] == "unique"]
    assert cases, "no unique fixtures in the manifest"
    for case in cases:
        rec = nfix.read_record(FIXTURES / case["file"])
        p = rec["params"]
        cols = {c.name: _series(kernel, c) for c in rec["inputs"]}
        out = nf.unique(cols[p["source"]])
        tag = p["out"]
        for expected in rec["outputs"]:
            if expected.name == tag + "#ng":
                assert out["ng"] == int(expected.values[0]), case["file"]
            elif expected.name == tag + "#inv":
                _check_column(expected, out["inv"], 0.0)
            else:
                _check_column(expected, out["uniq"], 0.0)


#: S8 elementwise records: the ops migrated to the Rust relational lanes.
#: Sort records are replayed separately through the public Chain.sort
#: (test_python_sort_matches_the_shared_nfix_goldens) because TEXT key order
#: is a facade concern the raw driver does not implement.
_REL_OPS = ("compare_scalar", "compare_array", "map_scalar", "map_array",
            "mask", "where", "filter", "gather", "cast")


def _nfix_series(a, col):
    """NFIX column -> ir_series (text rides its int32 dictionary codes)."""
    if col.dtype == "text":
        dtype = "int32"
        data = np.array(col.values, dtype=np.int32)
    else:
        dtype = col.dtype
        data = np.array(col.values, dtype=_NP[col.dtype])
    validity = (None if col.validity is None
                else [int(v) for v in col.validity])
    return a["ir_series"](col.name, data, dtype, validity)


def _nfix_value(col, value):
    """Encode a scalar against a text column's dictionary (missing -> -1)."""
    if col.dtype == "text":
        return col.dictionary.index(value) if value in col.dictionary else -1
    return value


def _nfix_jobs(a, rec):
    """One NFIX relational record -> IR jobs on the real CPU driver."""
    by_name = {c.name: c for c in rec["inputs"]}
    p = rec["params"]
    jobs = [_nfix_series(a, c) for c in rec["inputs"]]
    op = rec["op"]
    if op in ("map_scalar", "map_array"):
        # Through the PUBLIC chain, like Node's conformance runner: the map
        # primitive computes on its left operand, so the promotion the
        # frontend inserts is part of the record's contract (S14).
        import numfast as nf
        app = nf.app()
        ch = _table(nf.get_kernel(), rec["inputs"]).query()
        fn = {"add": "add", "sub": "sub", "mul": "mul", "div": "truediv",
              "pow": "pow", "mod": "mod", "floor_div": "floor_div"}[p["fn"]]
        if op == "map_scalar":
            val = p["value"]
            if isinstance(val, dict) and "i64" in val:
                val = int(val["i64"])
            expr = getattr(app.c(p["source"]), fn)(val)
        else:
            expr = getattr(app.c(p["left"]), fn)(app.c(p["right"]))
        jobs = ch.derive(p["out"], expr).jobs()
        # The chain's node ids are per-chain counters (out_2, ...); the record
        # names its terminal node, and nothing references it, so rename it
        # back to the record's own name for the buffer lookup.
        assert jobs[-1]["out"] != p["out"] or len(jobs) == 1
        jobs = jobs[:-1] + [dict(jobs[-1], out=p["out"])]
        return jobs
    elif op == "cast":
        jobs.append(a["ir_cast"](p["out"], p["source"], p["dtype"]))
    elif op == "compare_scalar":
        jobs.append(a["ir_compare"](p["out"], p["source"],
                                    _nfix_value(by_name[p["source"]],
                                                p["value"]), p["op"]))
    elif op == "compare_array":
        jobs.append(a["ir_compare"](p["out"], p["left"], p["right"], p["op"]))
    elif op == "mask":
        if p["op"] == "not":
            jobs.append(a["ir_mask"](p["out"], p["left"], op="not"))
        else:
            jobs.append(a["ir_mask"](p["out"], p["left"], p["right"], p["op"]))
    elif op == "where":
        jobs.append(a["ir_where"](p["out"], p["mask"], p["then"], p["else"]))
    elif op == "filter":
        pr = p["predicate"]
        jobs.append(a["ir_compare"]("__pred", pr["source"],
                                    _nfix_value(by_name[pr["source"]],
                                                pr["value"]), pr["op"]))
        for expected in rec["outputs"]:
            jobs.append(a["ir_filter"](expected.name, expected.name, "__pred"))
    elif op == "gather":
        for expected in rec["outputs"]:
            jobs.append(a["ir_gather"](expected.name, expected.name,
                                       p["indices"]))
    elif op == "sort":
        keys = p.get("keys") or [p["key"]]
        jobs.append(a["ir_sort"]("__perm", *keys,
                                 descending=p.get("desc", False)))
        for expected in rec["outputs"]:
            jobs.append(a["ir_gather"](expected.name, expected.name, "__perm"))
    elif op == "cumsum":
        jobs.append(a["ir_cumsum"](p["out"], p["source"]))
    elif op == "shift":
        jobs.append(a["ir_shift"](p["out"], p["source"], p["periods"]))
    elif op == "reduce":
        # The shared reduce records follow the TS contract: skipna=True
        # (the public Chain.reduce rule), NaN skipped, ddof for var/std.
        jobs.append(a["ir_reduce"](rec["outputs"][0].name, p["source"],
                                   p["op"], skipna=True,
                                   ddof=p.get("ddof", 0)))
    else:  # pragma: no cover - guarded by the caller
        raise AssertionError(op)
    return jobs


def _check_nfix_buffer(expected, actual, validity, tol=0.0):
    """Same dtype/validity/values contract as _check_column, buffers in."""
    got = np.asarray(actual.to_array() if hasattr(actual, "to_array")
                     else actual)
    n = len(expected.values)
    assert got.size == n, f"{expected.name}: rows {got.size} != {n}"
    if expected.dtype == "text":
        assert got.dtype == np.dtype(np.int32), (
            f"{expected.name}: text codes {got.dtype} != int32")
    else:
        assert got.dtype == np.dtype(_NP[expected.dtype]), (
            f"{expected.name}: dtype {got.dtype} != {expected.dtype}")
    assert _logical_valid(validity, n) == _logical_valid(
        expected.validity, n), f"{expected.name}: validity differs"
    want_v = _logical_valid(expected.validity, n)
    for i, (g, w) in enumerate(zip(got.tolist(), expected.values)):
        if want_v[i] == 0:
            continue
        if expected.dtype in ("float32", "float64"):
            assert _same_float(float(g), float(w), expected.dtype, tol,
                               strict_zero=True), (
                f"{expected.name}[{i}]: {g!r} != {w!r}")
        else:
            assert g == w, f"{expected.name}[{i}]: {g!r} != {w!r}"


def _check_nfix_scalar(expected, actual):
    """A 1-row reduce output: value AND scalar kind (never a dtype-cast pass)."""
    want = expected.values[0]
    if expected.dtype in ("float32", "float64"):
        assert isinstance(actual, float), (expected.name, type(actual))
        assert _same_float(actual, float(want), expected.dtype, 1e-12,
                           strict_zero=True), f"{expected.name}: {actual!r} != {want!r}"
    elif expected.dtype == "int64":
        assert isinstance(actual, int) and not isinstance(actual, bool), (
            expected.name, type(actual))
        assert actual == int(want), f"{expected.name}: {actual!r} != {want!r}"
    elif expected.dtype == "bool":
        assert isinstance(actual, (bool, np.bool_)), (
            expected.name, type(actual))
        assert bool(actual) == bool(want), f"{expected.name}: {actual!r}"
    else:  # pragma: no cover - the reduce records cover the kinds above
        assert actual == want, f"{expected.name}: {actual!r} != {want!r}"


@pytest.mark.fast
def test_python_relational_matches_the_shared_nfix_goldens():
    """The S8 elementwise records through the real CPU driver.

    compare / map / mask / where / filter are replayed from the shared NFIX
    files (the same ones Node reads) and must reproduce values, dtypes and
    validity exactly.
    """
    import numfast as nf
    a = nf.get_kernel().alias
    manifest = json.loads((FIXTURES / "manifest.json").read_text(encoding="utf-8"))
    cases = [c for c in manifest["cases"] if c["op"] in _REL_OPS]
    assert cases, "no relational fixtures in the manifest"
    for case in cases:
        rec = nfix.read_record(FIXTURES / case["file"])
        bufs = a["cpu_execute"](a["compile"](_nfix_jobs(a, rec))["nodes"])
        for expected in rec["outputs"]:
            _check_nfix_buffer(expected, bufs[expected.name],
                               bufs.get(expected.name + "#validity"))


#: S8 scanner/reduce records (Slice 2 + 3).
_SCAN_REDUCE_OPS = ("cumsum", "shift", "reduce")


@pytest.mark.fast
def test_python_scanner_and_reduce_match_the_shared_nfix_goldens():
    """cumsum / shift / reduce through the real CPU driver on NFIX.

    The same records Node reads: cumsum and shift must reproduce values,
    dtype and validity exactly; reduce is a scalar with the shared contract
    (exact i64 wrapping sum, NaN skipped, ddof for var/std, bool measures).
    """
    import numfast as nf
    a = nf.get_kernel().alias
    manifest = json.loads((FIXTURES / "manifest.json").read_text(encoding="utf-8"))
    cases = [c for c in manifest["cases"] if c["op"] in _SCAN_REDUCE_OPS]
    assert cases, "no scanner/reduce fixtures in the manifest"
    seen = set()
    for case in cases:
        rec = nfix.read_record(FIXTURES / case["file"])
        bufs = a["cpu_execute"](a["compile"](_nfix_jobs(a, rec))["nodes"])
        for expected in rec["outputs"]:
            if rec["op"] == "reduce":
                _check_nfix_scalar(expected, bufs[expected.name])
            else:
                _check_nfix_buffer(expected, bufs[expected.name],
                                   bufs.get(expected.name + "#validity"))
        seen.add(rec["op"])
    assert seen == set(_SCAN_REDUCE_OPS), seen
