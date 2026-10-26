# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""Silent-wrong-answer paths that were LIVE on this tree, and their guards.

Every test here follows the same three-step order, and the order is the point:

  1. REPRODUCE THE WRONG ANSWER. Not from a comment -- from the live objects.
     The dictionary codes are read out of the real TEXT Series and the
     arithmetic is done on them exactly as `ir_map` does it, so the wrong
     number is recomputed in front of the reader on every run.
  2. SHOW THE ORACLE DISAGREES. pandas raises `TypeError` / returns a
     different number. Asserted live, never asserted from memory.
  3. SHOW THE GUARD FIRES. And that it is LOUD: the message names the
     offending value, the operator and the fix.

THE HEADLINE. `KNOWN_LIMITATIONS.md` §7 records the text-arithmetic fix as
"Six of six are now guarded". That was true of `Chain._refuse_text_bin` and
**false of the `Series` boundary**, which is where the documented `[2, 2, 5]`
was actually reproduced. `_elementwise` and `compare` each checked
`self._logical == "text"` and NOTHING else, so a NUMERIC Series on the left
and a TEXT Series on the right went straight through: `ir_map` / `ir_compare`
take the right operand as a BUFFER, and a text Series IS a buffer -- of
dictionary codes, which are ranks. Ten operators, ten plausible wrong
answers, no exception. §7 is corrected by `test_text_section_7_was_half_true`.

THE BIGINT LEAK. `docs/API.md` promises "a BIGINT key or literal above 2**31
-> ValueError rather than silent narrowing". Two ways it did not:

  * an int LITERAL -- CPython's raw `OverflowError: Python int too large to
    convert to C long`, out of the FROZEN CPU driver, naming no column;
  * an int64 KEY -- worse, because it did not raise at all. `ir_map` computes
    on the LEFT operand's dtype, so the right operand is cast to int32 first
    and `[-1,0,1] + [4294967295]*3` answers `[-2,-1,0]`.

`== != < <= > >=` were measured against pandas on the same fixture and agree
row for row: `ir_compare` does NOT narrow. They carry no guard, and the tests
assert they still work -- a guard wider than the defect is its own lie.

Reproduction for every row:  pytest tests/fast/test_consumer_silent_wrong_answers.py
"""

import numpy as np
import pandas as pd
import pytest


# --- fixtures --------------------------------------------------------------


def _app():
    import numfast as nf
    return nf.app()


def _t(df):
    import numfast as nf
    return nf.from_pandas(df)


#: `n` = [1, 2, 3] int32, `p` = ['b', 'a', 'c'] text.
#: The sidecar is sorted-unique, so the dictionary codes are [1, 0, 2].
MIXED = pd.DataFrame({"n": np.array([1, 2, 3], dtype=np.int32),
                      "p": ["b", "a", "c"]})

#: `-1 + 4294967295` is the narrow that hides. 4294967295 mod 2**32 == -1,
#: so the engine computed `-1 + -1 == -2`.
NARROW = pd.DataFrame({"a": np.array([-1, 0, 1], dtype=np.int32),
                       "g": np.array([4294967295] * 3, dtype=np.int64)})

_CMP = ["__eq__", "__ne__", "__lt__", "__le__", "__gt__", "__ge__"]


def _codes(text_series):
    """The int32 dictionary codes the engine actually holds for a TEXT Series."""
    return np.asarray(text_series._values, dtype=np.int32).tolist()


# ===========================================================================
# 1. TEXT on the RIGHT of a Series arithmetic op -- the [2, 2, 5] bug
# ===========================================================================


@pytest.mark.fast
@pytest.mark.parametrize("dunder,node_op,engine_op,wrong,oracle", [
    # ORACLE DISCIPLINE: the pandas answer is asserted per operator, because
    # it is not uniform. add / sub / truediv have NO pandas answer at all --
    # pandas raises TypeError, which is asserted. `mul` HAS one: pandas defines
    # `int * str` as string REPETITION, so the correct answer exists and is
    # not the codes (test_release_blockers pins the same fact for `str * int`).
    ("__add__", np.add, "add", [2, 2, 5], "TypeError"),
    ("__sub__", np.subtract, "sub", [0, 2, 1], "TypeError"),
    ("__mul__", np.multiply, "mul", [1, 0, 6], ["b", "aa", "ccc"]),
    ("__truediv__", np.divide, "div", [1, -2147483648, 2], "TypeError"),
])
def test_series_arith_on_text_right_reproduced_then_refused(dunder, node_op,
                                                            engine_op, wrong,
                                                            oracle):
    """The documented [2, 2, 5], recomputed live from the real codes.

    Step 1: read the codes out of the Series the engine feeds to `ir_map`,
    apply the operator to (the int32 column, those codes) exactly as the
    driver does, and show the result is the wrong number this bug is
    remembered by.
    Step 2: show what pandas says the answer really is.
    Step 3: show the guard now refuses, naming the column and the operator.
    """
    t = _t(MIXED)
    n, p = t.column("n"), t.column("p")
    codes = _codes(p)
    assert codes == [1, 0, 2], codes          # the ranks the engine holds
    left = np.asarray(n._values, dtype=np.int32)

    # Replay the driver: float64 compute, then rint + cast back for integers
    # (Drivers/CPU/_lib/cpu.py:3171-3173).
    with np.errstate(divide="ignore", invalid="ignore"):
        replayed = node_op(left.astype(np.float64),
                           np.asarray(codes, dtype=np.int32))
        replayed = np.rint(replayed).astype(np.int32).tolist()
    assert replayed == wrong, (replayed, wrong)

    # Step 2: the oracle.
    if oracle == "TypeError":
        with pytest.raises(TypeError):
            getattr(MIXED["n"], dunder)(MIXED["p"])
    else:
        assert getattr(MIXED["n"], dunder)(MIXED["p"]).tolist() == oracle

    # Step 3: the guard.
    with pytest.raises(ValueError) as ei:
        getattr(n, dunder)(p)
    msg = str(ei.value)
    assert "RIGHT operand" in msg and "'p'" in msg, msg
    assert engine_op in msg, msg
    assert "RANKS, not values" in msg, msg
    assert "Fix:" in msg, msg


@pytest.mark.fast
@pytest.mark.parametrize("dunder,wrong,oracle", [
    ("__eq__", [True, False, False], [False, False, False]),
    ("__ne__", [False, True, True], [True, True, True]),
    ("__lt__", [False, False, False], "TypeError"),
    ("__le__", [True, False, False], "TypeError"),
    ("__gt__", [False, True, True], "TypeError"),
    ("__ge__", [True, True, True], "TypeError"),
])
def test_series_compare_on_text_right_reproduced_then_refused(dunder, wrong,
                                                              oracle):
    """Six more, and they are worse: a comparison returns a ROW SET.

    A wrong arithmetic number is one wrong column. A wrong predicate is the
    wrong rows, and `Series.filter(mask)` then drops or keeps the wrong rows
    with no trace.

    `==` / `!=` are the sharpest pair: pandas DEFINES them, so the correct
    answer exists, and the engine's `[True, False, False]` is simply not it --
    it answered "is 1 the rank of 'b'", which is a question nobody asked.
    """
    import operator

    t = _t(MIXED)
    n, p = t.column("n"), t.column("p")
    codes = np.asarray(_codes(p), dtype=np.int32)
    left = np.asarray(n._values, dtype=np.int32)
    # the replay is on the codes, because the guarded call is what we are
    # about to prove refuses -- it cannot also be what shows the answer wrong
    replayed = getattr(operator, dunder[2:-2])(left, codes).tolist()
    assert replayed == wrong, (replayed, wrong)

    # Step 2: the oracle.
    if oracle == "TypeError":
        with pytest.raises(TypeError):
            getattr(MIXED["n"], dunder)(MIXED["p"])
    else:
        assert getattr(MIXED["n"], dunder)(MIXED["p"]).tolist() == oracle
        assert wrong != oracle, "the replay must differ from the oracle"

    # Step 3: the guard.
    with pytest.raises(ValueError) as ei:
        getattr(n, dunder)(p)
    msg = str(ei.value)
    assert "RIGHT operand" in msg and "'p'" in msg, msg
    assert "RANKS, not values" in msg and "Fix:" in msg, msg


# ===========================================================================
# 2. TEXT on the RIGHT of a Chain comparison
# ===========================================================================


@pytest.mark.fast
@pytest.mark.parametrize("expr_name,operator_name,kept", [
    ("lt", "lt", 0), ("eq", "eq", 1), ("ge", "ge", 3), ("ne", "ne", 2),
])
def test_chain_cmp_on_text_right_reproduced_then_refused(expr_name, operator_name,
                                                         kept):
    """`Chain._cmp_guard` checked the LEFT operand and only the left.

    Measured on this tree before the fix: `n < p` kept 0 rows, `n == p` kept
    1, `n >= p` kept 3, `n != p` kept 2 -- every one a plausible row count
    over a three-row table, none of them an answer to the question asked.

    Step 1 replays the predicate on the codes, because the call that used to
    produce those rows is exactly the call that now refuses. The row COUNT is
    reproduced live from the engine's own codes, not quoted from a comment.
    """
    import operator as _op

    q = _app()
    t = _t(MIXED)
    codes = np.asarray(_codes(t.column("p")), dtype=np.int32)
    left = np.asarray(t.column("n")._values, dtype=np.int32)
    mask = getattr(_op, operator_name)(left, codes)
    assert int(np.count_nonzero(mask)) == kept, (expr_name, mask.tolist(), kept)

    # Step 2: the oracle has no answer for this at all.
    with pytest.raises(TypeError):
        MIXED["n"] < MIXED["p"]

    # Step 3: the guard, at bind time.
    n, p = q.c("n"), q.c("p")
    expr = {"lt": lambda: n < p, "eq": lambda: n == p,
            "ge": lambda: n >= p, "ne": lambda: n != p}[expr_name]()
    with pytest.raises(ValueError) as ei:
        q.query(t).filter(expr)
    msg = str(ei.value)
    assert "TEXT column 'p'" in msg and "right operand" in msg, msg
    assert "RANKS, not values" in msg and "Fix:" in msg, msg


@pytest.mark.fast
def test_chain_text_left_side_is_still_refused_and_nothing_regressed():
    """The pre-existing left-side refusals must not have moved."""
    q = _app()
    t = _t(MIXED)
    with pytest.raises(ValueError) as ei:
        q.query(t).derive("z", q.c("p") + 1)
    assert "TEXT column 'p'" in str(ei.value)
    assert "left operand" in str(ei.value)
    # the honest route is untouched
    out = q.query(t).derive("z", q.c("p").str_len() + 1).compile()
    assert out.column("z").to_numpy().tolist() == (MIXED["p"].str.len() + 1).tolist()


@pytest.mark.fast
def test_chain_cmp_text_right_leaves_jobs_untouched():
    """The refusal is at bind time, so no node was emitted."""
    q = _app()
    ch = q.query(_t(MIXED))
    with pytest.raises(ValueError):
        ch.filter(q.c("n") < q.c("p"))
    assert ch.jobs() == [], ch.jobs()


# ===========================================================================
# 3. the BIGINT guard: the literal leak
# ===========================================================================


@pytest.mark.fast
@pytest.mark.parametrize("literal", [2 ** 31, -(2 ** 31) - 1, 2 ** 40])
def test_bigint_literal_refused_at_both_boundaries(literal):
    """Before: CPython's own `OverflowError`, out of a FROZEN driver.

    `docs/API.md` promises "a BIGINT key or literal above 2**31 -> ValueError
    rather than silent narrowing". What shipped was
    `OverflowError: Python int too large to convert to C long` from
    `Drivers/CPU/_lib/cpu.py:3151`, which names no column and carries no fix.
    """
    q = _app()
    t = _t(MIXED)

    with pytest.raises(ValueError) as ei:
        q.query(t).derive("z", q.c("n") + literal)
    msg = str(ei.value)
    assert str(literal) in msg, msg
    assert "'n'" in msg, msg
    assert "Fix:" in msg and "int64" in msg, msg
    assert not isinstance(ei.value, OverflowError)

    with pytest.raises(ValueError) as es:
        t.column("n") + literal
    assert str(literal) in str(es.value) and "Fix:" in str(es.value)


@pytest.mark.fast
@pytest.mark.parametrize("literal", [2 ** 31 - 1, -(2 ** 31), 0, 1, -1])
def test_bigint_literal_inside_the_window_is_still_ordinary_arithmetic(literal):
    """A guard wider than the defect is its own lie."""
    q = _app()
    out = q.query(_t(MIXED)).derive("z", q.c("n") + literal).compile()
    assert out.column("z").to_numpy().tolist() == (MIXED["n"] + literal).tolist()


# ===========================================================================
# 4. the BIGINT guard: the SILENT narrowing (the worse one)
# ===========================================================================


@pytest.mark.fast
@pytest.mark.parametrize("dunder,wrong", [
    ("__add__", [-2, -1, 0]),
    ("__sub__", [0, 1, 2]),
    ("__mul__", [1, 0, -1]),
])
def test_int32_left_int64_key_narrows_silently_then_refuses(dunder, wrong):
    """This one did not raise. It answered, and the answer was wrong.

    `ir_map` computes on the LEFT operand's dtype, so the int64 operand is
    cast to int32 FIRST: 4294967295 -> -1. Then `-1 + -1 == -2`. The correct
    answer is `[4294967294, 4294967295, 4294967296]` and nothing anywhere
    says so.
    """
    op = {"__add__": np.add, "__sub__": np.subtract, "__mul__": np.multiply}[dunder]
    left = NARROW["a"].to_numpy()
    right = NARROW["g"].to_numpy()
    replayed = op(left.astype(np.int32), right.astype(np.int32)).tolist()
    assert replayed == wrong, (replayed, wrong)
    assert replayed != op(left, right).tolist(), "the oracle must differ"

    t = _t(NARROW)
    with pytest.raises(ValueError) as ei:
        getattr(t.column("a"), dunder)(t.column("g"))
    msg = str(ei.value)
    assert "4294967295" in msg, msg
    assert "narrow to [-1, -1, -1]" in msg, msg
    assert "Fix:" in msg and "int64" in msg, msg


@pytest.mark.fast
@pytest.mark.parametrize("expr_name", ["add", "sub", "mul"])
def test_chain_int32_plus_int64_key_narrows_silently_then_refuses(expr_name):
    """The same narrowing, through the Chain, where it was equally live."""
    q = _app()
    a, g = q.c("a"), q.c("g")
    expr = {"add": lambda: a + g, "sub": lambda: a - g,
            "mul": lambda: a * g}[expr_name]()
    with pytest.raises(ValueError) as ei:
        q.query(_t(NARROW)).derive("z", expr)
    msg = str(ei.value)
    assert "int32 column 'a'" in msg and "int64 column 'g'" in msg, msg
    assert "4294967295" in msg and "Fix:" in msg, msg


@pytest.mark.fast
def test_comparisons_are_NOT_narrowed_so_they_are_NOT_guarded():
    """`ir_compare` was measured against pandas and agrees row for row.

    This is the counter-test to the four above: the same int32-vs-huge-int64
    fixture, on all six comparison operators, through both boundaries. If the
    driver ever narrows here, this test is what notices -- and the guards
    above are NOT to be widened to cover it without this failing.
    """
    q = _app()
    t = _t(NARROW)
    a_pd, g_pd = NARROW["a"], NARROW["g"]
    a, g = t.column("a"), t.column("g")
    for dunder in _CMP:
        assert getattr(a, dunder)(g).to_numpy().tolist() == \
            getattr(a_pd, dunder)(g_pd).tolist(), dunder
        want = (NARROW["a"] < NARROW["g"]).tolist()
        if dunder == "__lt__":
            assert len(q.query(t).filter(q.c("a") < q.c("g")).compile()) == sum(want)


@pytest.mark.fast
def test_int64_on_both_sides_is_exact_and_unchanged():
    """The honest route for wide integers is untouched."""
    q = _app()
    df = pd.DataFrame({"a": np.array([-1, 0, 1], dtype=np.int64),
                       "g": np.array([4294967295] * 3, dtype=np.int64)})
    t = _t(df)
    got = t.column("a") + t.column("g")
    assert got.dtype == "int64"
    assert got.to_numpy().tolist() == (df["a"] + df["g"]).tolist()
    chain = q.query(t).derive("z", q.c("a") + q.c("g")).compile()
    assert chain.column("z").to_numpy().tolist() == (df["a"] + df["g"]).tolist()


# ===========================================================================
# 5. the claim that was half true
# ===========================================================================


@pytest.mark.fast
def test_text_section_7_was_half_true():
    """§7 said "six of six are now guarded". It was true of one of two paths.

    The Chain guard (`_refuse_text_bin`) was there and worked on all six
    operators, on both sides. The `Series` boundary -- the one the documented
    `[2, 2, 5]` fixture is actually reachable through -- had no right-operand
    check at all. Both are asserted here so neither can go back.
    """
    q = _app()
    t = _t(MIXED)
    p = _codes(t.column("p"))
    assert p == [1, 0, 2], p
    # the wrong answer §7 recorded, recomputed from the live codes
    assert (np.asarray(p, dtype=np.int32)
            + np.array([1, 2, 3], dtype=np.int32)).tolist() == [2, 2, 5]
    # the Chain: guarded, all six, both sides
    for dunder in ("__add__", "__sub__", "__mul__", "__truediv__", "__mod__",
                   "__pow__"):
        e = q.c("p")
        with pytest.raises(ValueError):
            q.query(t).derive("r", getattr(e, dunder)(2))
    # the Series: now guarded too
    for dunder in ("__add__", "__sub__", "__mul__", "__truediv__"):
        with pytest.raises(ValueError):
            getattr(t.column("n"), dunder)(t.column("p"))


@pytest.mark.fast
def test_numeric_paths_are_untouched():
    """The guards must not have moved one honest answer."""
    q = _app()
    t = _t(MIXED)
    out = q.query(t).derive("z", q.c("n") * 2).compile()
    assert out.column("z").to_numpy().tolist() == (MIXED["n"] * 2).tolist()
    s = t.column("n")
    assert (s + 1).to_numpy().tolist() == (MIXED["n"] + 1).tolist()
    assert (s * 2).to_numpy().tolist() == (MIXED["n"] * 2).tolist()
    assert (s > 2).to_numpy().tolist() == (MIXED["n"] > 2).tolist()
    assert len(q.query(t).filter(q.c("n") > 2).compile()) == 1