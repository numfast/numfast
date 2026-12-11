# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""Kleene 3VL proof for ir_mask AND/OR/NOT (OR_CONTRACT.md, owner-approved).

The oracle is the explicit Python Kleene evaluator below; it never calls
NumFast. An UNKNOWN row carries ARBITRARY data, so every UNKNOWN cell is run
with both data bits and the result must not depend on them.

CPU tables are exhaustive (nine combinations x both data bits x nested
compositions). CPU/GPU parity compares BOTH the data vector and the validity
sidecar; if GPU execution is unavailable the test SKIPS loudly instead of
claiming parity.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import numfast as nf

T, F, U = "T", "F", "U"


@pytest.fixture(scope="module")
def kernel():
    from builder import MAIN

    return MAIN["build"](str(Path(__file__).resolve().parents[2]))


def _kleene(op, x, y=None):
    """Independent Kleene 3VL oracle: T/F/U strings in, T/F/U out."""
    if op == "not":
        return {T: F, F: T, U: U}[x]
    if op == "and":
        if x == F or y == F:
            return F
        return T if (x == T and y == T) else U
    if op == "or":
        if x == T or y == T:
            return T
        return F if (x == F and y == F) else U
    raise AssertionError(op)


def _cell(state, u_data=True):
    """(data bit, validity bit) for a T/F/U cell; UNKNOWN data is arbitrary."""
    return {T: (True, True), F: (False, True), U: (u_data, False)}[state]


def _bufs(alias, jobs):
    return alias["cpu_execute"](alias["compile"](jobs)["nodes"])


def _bool_list(v):
    a = v.to_array() if hasattr(v, "to_array") else np.asarray(v)
    return [bool(x) for x in np.asarray(a).ravel()]


def _valid_at(val, i, n):
    """Validity bit i; a missing sidecar means every row is valid."""
    return True if val is None else bool(np.asarray(val).ravel()[i])


def _valid_list(val, n):
    return [True] * n if val is None else [bool(v) for v in np.asarray(val).ravel()]


@pytest.mark.fast
@pytest.mark.parametrize("op", ["and", "or"])
def test_nine_combinations_data_and_validity(kernel, op):
    a = kernel.alias
    for x in (T, F, U):
        for y in (T, F, U):
            want = _kleene(op, x, y)
            for u_data in (True, False):
                xd, xv = _cell(x, u_data)
                yd, yv = _cell(y, u_data)
                bufs = _bufs(a, [
                    a["ir_series"]("x", [xd], "bool", [int(xv)]),
                    a["ir_series"]("y", [yd], "bool", [int(yv)]),
                    a["ir_mask"]("m", "x", "y", op)])
                data = _bool_list(bufs["m"])
                assert _valid_at(bufs.get("m#validity"), 0, 1) == (want != U), (
                    op, x, y, u_data)
                if want != U:
                    assert data[0] == (want == T), (op, x, y, u_data, data)


@pytest.mark.fast
@pytest.mark.parametrize("x", [T, F, U])
def test_not_preserves_validity(kernel, x):
    a = kernel.alias
    want = _kleene("not", x)
    for u_data in (True, False):
        xd, xv = _cell(x, u_data)
        bufs = _bufs(a, [
            a["ir_series"]("x", [xd], "bool", [int(xv)]),
            a["ir_mask"]("m", "x", op="not")])
        assert _valid_at(bufs.get("m#validity"), 0, 1) == (want != U), (x, u_data)
        if want != U:
            assert _bool_list(bufs["m"])[0] == (want == T), (x, u_data)


@pytest.mark.fast
def test_nested_compositions_match_the_kleene_oracle(kernel):
    a = kernel.alias
    rows = [(T, T, F), (F, U, T), (U, F, U), (T, U, U),
            (F, F, F), (T, T, T), (U, U, U), (F, T, U)]

    def series(name, idx):
        cells = [_cell(r[idx]) for r in rows]
        return a["ir_series"](name, [d for d, _ in cells], "bool",
                              [int(v) for _, v in cells])

    bufs = _bufs(a, [
        series("a", 0), series("b", 1), series("c", 2),
        a["ir_mask"]("ab_or", "a", "b", "or"),
        a["ir_mask"]("ab_or_c", "ab_or", "c", "and"),
        a["ir_mask"]("bc_and", "b", "c", "and"),
        a["ir_mask"]("a_or_bc", "a", "bc_and", "or"),
        a["ir_mask"]("ab_and", "a", "b", "and"),
        a["ir_mask"]("not_ab_and", "ab_and", op="not")])
    oracles = {
        "ab_or_c": lambda r: _kleene("and", _kleene("or", r[0], r[1]), r[2]),
        "a_or_bc": lambda r: _kleene("or", r[0], _kleene("and", r[1], r[2])),
        "not_ab_and": lambda r: _kleene("not", _kleene("and", r[0], r[1])),
    }
    for name, fn in oracles.items():
        data = _bool_list(bufs[name])
        val = bufs.get(name + "#validity")
        for i, r in enumerate(rows):
            want = fn(r)
            assert _valid_at(val, i, len(rows)) == (want != U), (name, r, i)
            if want != U:
                assert data[i] == (want == T), (name, r, i, data[i])


# --- the facade: filter, where, is_null -------------------------------------

def _frame():
    return pd.DataFrame({"a": pd.array([1, None, 3, 4], dtype="Int64"),
                         "b": pd.array([10, 20, None, 5], dtype="Int64"),
                         "c": pd.array([5, None, 7, None], dtype="Int64")})


def _facade(frame, expr):
    return (nf.from_pandas(frame).query().filter(expr)
            .compile().to_pandas().to_dict("list"))


@pytest.mark.fast
def test_filter_or_keeps_every_kleene_row():
    frame = _frame()
    q = nf.app()
    got = _facade(frame, (q.c("a") > 1) | (q.c("b") > 10))
    oracle = frame[((frame["a"] > 1) | (frame["b"] > 10))
                   .fillna(False).astype(bool)]
    assert got == oracle.to_dict("list")


@pytest.mark.fast
def test_filter_not_of_and_keeps_a_known_false_row():
    # F AND U is a known FALSE, so ~(F AND U) is TRUE; the old AND sidecar
    # rule marked it UNKNOWN and filter dropped it.
    frame = _frame()
    q = nf.app()
    got = _facade(frame, ~((q.c("a") > 5) & (q.c("b") > 10)))
    oracle = frame[(~((frame["a"] > 5) & (frame["b"] > 10)))
                   .fillna(False).astype(bool)]
    assert got == oracle.to_dict("list")


@pytest.mark.fast
@pytest.mark.parametrize("shape", ["(a|b)&c", "a|(b&c)"])
def test_filter_nested_compositions_match_pandas_kleene(shape):
    frame = _frame()
    q = nf.app()
    if shape == "(a|b)&c":
        got = _facade(frame, ((q.c("a") > 1) | (q.c("b") > 10)) & (q.c("c") > 4))
        oracle_mask = (((frame["a"] > 1) | (frame["b"] > 10))
                       & (frame["c"] > 4))
    else:
        got = _facade(frame, (q.c("a") > 1) | ((q.c("b") > 10) & (q.c("c") > 4)))
        oracle_mask = ((frame["a"] > 1)
                       | ((frame["b"] > 10) & (frame["c"] > 4)))
    oracle = frame[oracle_mask.fillna(False).astype(bool)]
    assert got == oracle.to_dict("list")


@pytest.mark.fast
def test_where_uses_kleene_condition_validity():
    frame = _frame()
    q = nf.app()
    got = (nf.from_pandas(frame).query()
           .derive("x", q.c("a").where((q.c("a") > 1) | (q.c("b") > 10), 0))
           .compile().to_pandas())
    # rows: F|F -> else 0; U|T -> TRUE, then branch a (NULL); T|U -> TRUE, 3;
    # T|F -> TRUE, 4
    assert got["x"].isna().tolist() == [False, True, False, False]
    assert got["x"].dropna().tolist() == [0, 3, 4]


@pytest.mark.fast
def test_is_null_is_unchanged_by_the_kleene_fix():
    frame = _frame()
    q = nf.app()
    got = (nf.from_pandas(frame).query()
           .derive("n", q.c("a").is_null()).compile().to_pandas())
    assert got["n"].tolist() == [False, True, False, False]


# --- CPU/GPU parity, validity included ---------------------------------------

@pytest.mark.fast
def test_cpu_gpu_parity_including_validity(kernel):
    a = kernel.alias
    combos = [(x, y) for x in (T, F, U) for y in (T, F, U)]
    xs = [_cell(x) for x, _ in combos]
    ys = [_cell(y) for _, y in combos]
    jobs = [
        a["ir_series"]("x", [d for d, _ in xs], "bool", [int(v) for _, v in xs]),
        a["ir_series"]("y", [d for d, _ in ys], "bool", [int(v) for _, v in ys]),
        a["ir_mask"]("m_and", "x", "y", "and"),
        a["ir_mask"]("m_or", "x", "y", "or"),
        a["ir_mask"]("m_not", "x", op="not")]
    graph = a["compile"](jobs)
    cpu = a["cpu_execute"](graph["nodes"])
    # Device probe: a trivial DISPATCHING graph. Only a probe failure is a
    # skip (no GPU on this host); any error in the real parity graph is a FAIL,
    # never a skip -- otherwise a driver bug would hide as "no GPU".
    probe = a["compile"]([a["ir_series"]("p", [1, 2], "int32"),
                          a["ir_compare"]("pm", "p", 1, ">")])
    try:
        a["gpu_execute"](probe["nodes"])
    except Exception as e:  # noqa: BLE001 - no device is an explicit skip
        pytest.skip(f"no GPU device ({type(e).__name__}: {e}); "
                    "CPU/GPU parity is NOT proven in this environment")
    gpu = a["gpu_execute"](graph["nodes"])
    for name in ("m_and", "m_or", "m_not"):
        c_data, g_data = _bool_list(cpu[name]), _bool_list(gpu[name])
        assert c_data == g_data, name
        n = len(c_data)
        assert (_valid_list(cpu.get(name + "#validity"), n)
                == _valid_list(gpu.get(name + "#validity"), n)), name
