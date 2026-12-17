# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""Expr.where (CASE) proof set: 3VL, validity, promotion, edges, integration.

Oracle is written independently with numpy/pandas masks, never by calling
NumFast again. v1 supports numeric and bool branches; text is refused by
the facade.
"""
import numpy as np
import pandas as pd
import pytest

import numfast as nf


def _run(df, then_expr, cond_expr, else_expr, name="x"):
    return (nf.from_pandas(df).query()
            .derive(name, then_expr.where(cond_expr, else_expr))
            .compile().to_pandas())


def _oracle(then, cond, other, then_valid, cond_valid, other_valid):
    """Independent per-row oracle (SQL 3VL: only TRUE keeps then)."""
    n = len(then)
    out = np.empty(n, dtype=object)
    valid = np.empty(n, dtype=bool)
    for i in range(n):
        choose_then = bool(cond_valid[i] and cond[i])
        if choose_then:
            out[i] = then[i]
            valid[i] = then_valid[i]
        else:
            out[i] = other[i]
            valid[i] = other_valid[i]
    return out, valid


@pytest.mark.fast
def test_three_valued_logic_null_condition_takes_else():
    df = pd.DataFrame({"k": pd.array([1, None, 3, 4], dtype="Int64"),
                       "v": [10.0, 20.0, 30.0, 40.0]})
    app = nf.app()
    got = _run(df, app.c("v"), app.c("k") > 2, app.c("v") * 0 + 1.0)
    # k = [1, NULL, 3, 4]; NULL must take the else branch (1.0)
    assert got["x"].tolist() == [1.0, 1.0, 30.0, 40.0]


@pytest.mark.fast
def test_validity_comes_from_chosen_branch():
    df = pd.DataFrame({"a": pd.array([1, None, 3, None], dtype="Int64"),
                       "b": pd.array([None, 20, None, 40], dtype="Int64"),
                       "c": pd.array([True, None, False, True], dtype="boolean")})
    app = nf.app()
    got = _run(df, app.c("a"), app.c("c"), app.c("b"))
    # c True -> a; c False -> b; c NULL -> b (else)
    exp, exp_valid = _oracle(
        [1, None, 3, None], [True, None, False, True], [None, 20, None, 40],
        [True, False, True, False], [True, False, True, True],
        [False, True, False, True])
    assert [None if v is pd.NA or (isinstance(v, float) and np.isnan(v)) else v
            for v in got["x"].tolist()] == [None if e is None else e for e in exp]
    assert got["x"].notna().tolist() == list(exp_valid)


_PROMOTION_DTYPES = (np.int32, np.int64, np.float32, np.float64, np.bool_)


def _sample(dt):
    if dt is np.bool_:
        return np.array([True, False])
    return np.array([1, 2], dtype=dt)


@pytest.mark.fast
def test_promotion_table():
    app = nf.app()
    # ALL 15 ordered pairs of the five v1 dtypes; the expected dtype is
    # np.result_type, the independent oracle for np.where promotion.
    cases = [(td, fd) for td in _PROMOTION_DTYPES for fd in _PROMOTION_DTYPES]
    for td, fd in cases:
        then, other = _sample(td), _sample(fd)
        exp_dtype = np.result_type(np.dtype(td), np.dtype(fd))
        df = pd.DataFrame({"a": then, "b": other, "k": [True, False]})
        chain = (nf.from_pandas(df).query()
                 .derive("x", app.c("a").where(app.c("k"), app.c("b"))))
        got = chain.compile().to_pandas()
        exp = np.where(np.array([True, False]), then, other)
        assert np.array_equal(got["x"].to_numpy(), exp.astype(got["x"].dtype)), (then, other)
        assert got["x"].dtype == exp_dtype, (then.dtype, other.dtype, got["x"].dtype)
        # The facade's DECLARED dtype drives every downstream expression;
        # a right answer with a None declaration is a latent trap.
        assert chain._cols["x"].dtype == np.dtype(exp_dtype).name, (
            then.dtype, other.dtype, chain._cols["x"].dtype)


@pytest.mark.fast
def test_large_integer_literal_else_branch_does_not_overflow():
    df = pd.DataFrame({"a": [1, 2, 3], "k": [True, False, True]})
    app = nf.app()
    big = 2 ** 40
    got = _run(df, app.c("a"), app.c("k"), big)
    assert got["x"].tolist() == [1, big, 3]
    assert got["x"].dtype == np.int64


@pytest.mark.fast
def test_literal_else_after_filter_limit_and_empty():
    # self._n is the SOURCE length; filter/limit change rows without changing
    # it, so the literal branch must be built in the CURRENT row space.
    df = pd.DataFrame({"a": [1, 2, 3, 4], "k": [True, False, True, False]})
    app = nf.app()
    base = nf.from_pandas(df).query()
    got = (base.filter(app.c("a") > 1)
           .derive("x", app.c("a").where(app.c("k"), 0)).compile().to_pandas())
    assert got["a"].tolist() == [2, 3, 4] and got["x"].tolist() == [0, 3, 0]
    got = (nf.from_pandas(df).query().limit(2)
           .derive("x", app.c("a").where(app.c("k"), 0)).compile().to_pandas())
    assert got["a"].tolist() == [1, 2] and got["x"].tolist() == [1, 0]
    got = (nf.from_pandas(df).query().filter(app.c("a") > 100)
           .derive("x", app.c("a").where(app.c("k"), 0)).compile().to_pandas())
    assert len(got) == 0 and got["x"].dtype.kind in "iu"
    got = (nf.from_pandas(df).query().sort("a", desc=True)
           .derive("x", app.c("a").where(app.c("k"), 0)).compile().to_pandas())
    assert got["x"].tolist() == [0, 3, 0, 1]


@pytest.mark.fast
def test_literal_declared_dtype_matches_emitted_and_int32_guard():
    # The declared dtype must be the one the literal series is EMITTED with
    # (int32 when it fits), or the int32 overflow guard keys on a lie.
    df = pd.DataFrame({"a": np.array([1, 2], np.int32), "k": [True, False]})
    app = nf.app()
    chain = (nf.from_pandas(df).query()
             .derive("x", app.c("a").where(app.c("k"), 0)))
    assert chain._cols["x"].dtype == "int32"
    got = chain.compile().to_pandas()
    assert got["x"].dtype == np.int32
    # S14: a wide literal PROMOTES the int32 column to int64 (exact) instead
    # of wrapping or refusing - the answer must not lose the 2**31.
    got = chain.derive("y", app.c("x") + 2 ** 31).compile().to_pandas()
    assert got["y"].tolist() == [1 + 2 ** 31, 0 + 2 ** 31]
    assert got["y"].dtype == np.int64
    # big literal -> int64 series AND int64 declaration
    chain = (nf.from_pandas(df).query()
             .derive("x", app.c("a").where(app.c("k"), 2 ** 40)))
    assert chain._cols["x"].dtype == "int64"
    assert chain.compile().to_pandas()["x"].dtype == np.int64


@pytest.mark.fast
def test_edge_cases():
    app = nf.app()
    df = pd.DataFrame({"a": [1, 2, 3], "b": [9, 8, 7], "k": [True, True, True]})
    assert _run(df, app.c("a"), app.c("k"), app.c("b"))["x"].tolist() == [1, 2, 3]
    df_f = df.assign(k=False)
    assert _run(df_f, app.c("a"), app.c("k"), app.c("b"))["x"].tolist() == [9, 8, 7]
    df_n = pd.DataFrame({"a": pd.array([1, 2], dtype="Int64"),
                         "b": [5, 6], "k": pd.array([None, None], dtype="boolean")})
    assert _run(df_n, app.c("a"), app.c("k"), app.c("b"))["x"].tolist() == [5, 6]
    empty = df.iloc[0:0]
    got = _run(empty, app.c("a"), app.c("k"), app.c("b"))
    assert len(got) == 0 and got["x"].dtype.kind in "iu"


@pytest.mark.fast
def test_is_null_as_condition_runs_in_the_graph():
    df = pd.DataFrame({"a": [1, 2, 3], "b": pd.array([None, 5, None], dtype="Int64")})
    app = nf.app()
    got = _run(df, app.c("a"), app.c("b").is_null(), app.c("a") * 10)
    assert got["x"].tolist() == [1, 20, 3]


@pytest.mark.fast
def test_text_branch_refused_at_facade():
    df = pd.DataFrame({"a": [1, 2], "t": ["x", "y"], "k": [True, False]})
    app = nf.app()
    with pytest.raises(ValueError, match="TEXT"):
        _run(df, app.c("a"), app.c("k"), app.c("t"))
    with pytest.raises(ValueError, match="TEXT"):
        _run(df, app.c("t"), app.c("k"), app.c("a"))


@pytest.mark.fast
def test_non_boolean_condition_refused():
    df = pd.DataFrame({"a": [1, 2], "b": [3, 4]})
    app = nf.app()
    with pytest.raises(ValueError, match="boolean predicate"):
        _run(df, app.c("a"), app.c("b"), app.c("a"))


@pytest.mark.fast
def test_case_before_group():
    df = pd.DataFrame({"g": ["x", "x", "y", "y"],
                       "v": [1, 2, 3, 4], "k": [True, False, True, False]})
    app = nf.app()
    got = (nf.from_pandas(df).query()
           .derive("w", app.c("v").where(app.c("k"), app.c("v") * 100))
           .group("g", {"w": ("sum",)}).compile().to_pandas())
    exp = (df.assign(w=np.where(df["k"], df["v"], df["v"] * 100))
           .groupby("g", as_index=False)["w"].sum())
    assert dict(zip(got["g"], got["w.sum"])) == dict(zip(exp["g"], exp["w"]))


@pytest.mark.fast
def test_case_after_group():
    df = pd.DataFrame({"g": ["x", "x", "y", "y"],
                       "v": [1, 2, 3, 4], "k": [True, False, True, False]})
    app = nf.app()
    got = (nf.from_pandas(df).query()
           .group("g", {"v": ("sum",)})
           .derive("w", app.c("v.sum").where(app.c("v.sum") > 4, 0))
           .compile().to_pandas())
    exp = df.groupby("g")["v"].sum().reset_index()
    exp["w"] = np.where(exp["v"] > 4, exp["v"], 0)
    assert dict(zip(got["g"], got["w"])) == dict(zip(exp["g"], exp["w"]))


@pytest.mark.fast
def test_chunked_execution_is_not_available_on_cpu():
    # The chunk planner is a Planner/GPU facility (chunk_plan_impl); the CPU
    # executor receives whole buffers (max_buffer_bytes 2^31-1), so there is
    # no CPU chunked path to prove. `where` is therefore documented as
    # non-chunked: the ir_where docstring no longer claims chunkable=true and
    # the capability hint stays absent (pinned by test_consumer_is_null).
    kernel = nf.get_kernel()
    cpu = kernel.alias["cpu_capability"]()
    assert "where" in cpu["ops"]
    assert "where" not in cpu["chunkable_hints"]


@pytest.mark.fast
def test_where_memo_distinguishes_nested_sources():
    # `expr_key` for `where` is keyed on its three parts: nested scan reprs do
    # not carry the source column, so a repr-keyed memo would hand
    # c('a').cumsum().where(...) back for c('b').cumsum().where(...).
    df = pd.DataFrame({"a": np.array([1, 2, 3], np.int32),
                       "b": np.array([10, 20, 30], np.int32),
                       "k": [True, False, True]})
    app = nf.app()
    got = (nf.from_pandas(df).query()
           .derive("xa", app.c("a").cumsum().where(app.c("k"), 0))
           .derive("xb", app.c("b").cumsum().where(app.c("k"), 0))
           .compile().to_pandas())
    assert got["xa"].tolist() == [1, 0, 6]
    assert got["xb"].tolist() == [10, 0, 60]
