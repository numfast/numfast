# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""S14 Block 1 proof set: arithmetic promotion and the explicit cast.

Contract: `_specs/numfast/S14_B1_ARITHMETIC_PROMOTION_CONTRACT.md`.

The oracle is pandas/NumPy, written independently of NumFast. Two rules are
proven here that a value comparison alone would not catch:

  * NO SILENT TRUNCATION -- every mixed-lane combination is either exact
    against the oracle or refused by name, and the OLD truncated answer is
    recomputed live before the new one is asserted;
  * the promotion matrix itself -- every (left lane x right lane x operator)
    cell, including the cells where NumPy would have narrowed.
"""
import warnings

import numpy as np
import pandas as pd
import pytest

import numfast as nf

#: The five value lanes and one representative column each.
LANES = {
    "bool": np.array([True, False, True, True]),
    "int32": np.array([1, -2, 2 ** 31 - 1, -(2 ** 31)], dtype=np.int32),
    "int64": np.array([2 ** 53 + 1, -1, 2 ** 62, -(2 ** 63)], dtype=np.int64),
    "float32": np.array([1.5, -2.5, 0.5, -0.5], dtype=np.float32),
    "float64": np.array([1.5, -2.5, 0.25, -0.75]),
}

#: NumPy names of the same lanes, for the oracle series.
_NP = {"bool": bool, "int32": np.int32, "int64": np.int64,
       "float32": np.float32, "float64": np.float64}

_BIN = {"add": "__add__", "sub": "__sub__", "mul": "__mul__"}


def _table():
    return nf.from_pandas(pd.DataFrame(
        {name: pd.Series(values) for name, values in LANES.items()}))


def _derive(expr, name="x"):
    return _table().query().derive(name, expr).compile().to_pandas()[name]


def _oracle(left, right, op, fn):
    a = pd.Series(LANES[left], dtype=_NP[left])
    b = pd.Series(LANES[right], dtype=_NP[right])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return getattr(a, _BIN[op])(b)


@pytest.mark.fast
@pytest.mark.parametrize("op", sorted(_BIN))
@pytest.mark.parametrize("right", sorted(LANES))
@pytest.mark.parametrize("left", sorted(LANES))
def test_matrix_cell_is_exact_or_refused_by_name(left, right, op):
    """One cell of (left x right x operator): exact against pandas, or named.

    bool - bool is the one refused cell (NumPy refuses boolean subtract too).
    """
    app = nf.app()
    expr = getattr(app.c(left), op)(app.c(right))
    if left == "bool" and right == "bool" and op == "sub":
        with pytest.raises(TypeError):
            _derive(expr)
        return
    want = _oracle(left, right, op, _BIN[op])
    got = _derive(expr)
    if want.dtype.kind == "f" or got.dtype.kind == "f":
        assert got.dtype.kind == "f", (left, right, op, got.dtype)
        np.testing.assert_allclose(got.to_numpy().astype(np.float64),
                                   want.to_numpy().astype(np.float64),
                                   rtol=0, atol=0, equal_nan=True)
    else:
        assert got.tolist() == want.tolist(), (left, right, op)
        # the integer VALUE is exact; the lane may be narrower than pandas'
        # (bool x int32 is int32 here, int64 in pandas) -- documented.
        assert got.dtype in ("bool", "int32", "int64"), got.dtype


@pytest.mark.fast
def test_int_times_float_is_not_truncated_anymore():
    """The release blocker: `int x float` used to answer truncated integers.

    The old answer is recomputed live exactly as the frozen driver computed
    it (float64 product, then `astype` back to the left integer lane), shown
    to differ, and only then the new answer asserted.
    """
    app = nf.app()
    src = pd.Series([1, 2, 3], dtype="int32")
    old = (src.to_numpy() * 2.5).astype(np.int32)
    assert old.tolist() == [2, 5, 7]                 # the pre-fix answer
    assert old.tolist() != (src * 2.5).tolist()      # the oracle disagrees
    df = pd.DataFrame({"v": src})
    got = (nf.from_pandas(df).query()
           .derive("z", app.c("v").mul(2.5)).compile().to_pandas()["z"])
    assert got.tolist() == (src * 2.5).tolist()
    assert got.dtype == np.float64


@pytest.mark.fast
def test_int32_plus_int64_does_not_wrap_at_2_31():
    """int32 [2^31-1] + int64 [2^31] must not fit back into int32."""
    app = nf.app()
    df = pd.DataFrame({"a": np.array([2 ** 31 - 1], dtype=np.int32),
                       "g": np.array([2 ** 31], dtype=np.int64)})
    out = nf.from_pandas(df).query().derive("z", app.c("a") + app.c("g")).compile()
    assert out.to_pandas()["z"].tolist() == [2 ** 32 - 1]
    assert out.column("z").dtype == "int64"


@pytest.mark.fast
def test_int64_stays_exact_above_2_53():
    """int64 + int64 keeps exact integers; no float lane is entered."""
    app = nf.app()
    df = pd.DataFrame({"a": np.array([2 ** 53 + 1, 2 ** 62], dtype=np.int64),
                       "b": np.array([1, 1], dtype=np.int64)})
    out = nf.from_pandas(df).query().derive("z", app.c("a") + app.c("b")).compile()
    got = out.to_pandas()["z"].tolist()
    assert got == [2 ** 53 + 2, 2 ** 62 + 1]
    assert all(isinstance(v, int) for v in got)


@pytest.mark.fast
def test_integer_overflow_wraps_at_the_result_lane():
    """Documented overflow: int32+int32 wraps at int32; int32+int64 does not."""
    app = nf.app()
    df = pd.DataFrame({"a": np.array([2 ** 31 - 1], dtype=np.int32),
                       "b": np.array([1], dtype=np.int32),
                       "g": np.array([1], dtype=np.int64)})
    q = nf.from_pandas(df).query()
    narrow = q.derive("z", app.c("a") + app.c("b")).compile().to_pandas()["z"]
    assert narrow.tolist() == [-(2 ** 31)]           # two's complement wrap
    wide = q.derive("z", app.c("a") + app.c("g")).compile().to_pandas()["z"]
    assert wide.tolist() == [2 ** 31]                # the promoted lane holds it
    # int64 wraps at int64, never at a narrower lane
    df2 = pd.DataFrame({"a": np.array([2 ** 63 - 1], dtype=np.int64),
                        "b": np.array([1], dtype=np.int64)})
    out = nf.from_pandas(df2).query().derive("z", app.c("a") + app.c("b")).compile()
    assert out.to_pandas()["z"].tolist() == [-(2 ** 63)]


@pytest.mark.fast
def test_truediv_is_always_float64():
    app = nf.app()
    df = pd.DataFrame({"a": np.array([1, 2, 3], dtype=np.int32),
                       "b": np.array([4, 5, 6], dtype=np.int64)})
    q = nf.from_pandas(df).query()
    for expr, want in (
            (app.c("a") / 2, pd.Series([1, 2, 3]) / 2),
            (app.c("a") / app.c("b"), pd.Series([1, 2, 3]) / pd.Series([4, 5, 6])),
            (app.c("a") / 2.0, pd.Series([1, 2, 3]) / 2.0)):
        got = q.derive("z", expr).compile().to_pandas()["z"]
        assert got.dtype == np.float64
        assert got.tolist() == want.tolist()


@pytest.mark.fast
def test_grouped_division_is_now_expressible():
    """The grouped column divided by its total: group sum / count."""
    app = nf.app()
    df = pd.DataFrame({"k": np.array([0, 0, 1, 1, 1], dtype=np.int32),
                       "v": np.array([2, 3, 10, 20, 30], dtype=np.int32)})
    got = (nf.from_pandas(df).query()
           .group(["k"], {"v": ["sum", "count"]})
           .derive("rate", app.c("v.sum") / app.c("v.count"))
           .compile().to_pandas())
    want = df.groupby("k")["v"].agg(["sum", "count"])
    assert got["v.sum"].tolist() == want["sum"].tolist()
    assert got["rate"].tolist() == (want["sum"] / want["count"]).tolist()


@pytest.mark.fast
def test_nulls_propagate_through_promotion():
    """Validity is the AND of the operands, also when a cast is inserted."""
    app = nf.app()
    df = pd.DataFrame({"a": pd.array([1, None, 3], dtype="Int32"),
                       "f": [0.5, 1.5, None]})
    col = nf.from_pandas(df).query().derive(
        "z", app.c("a") * app.c("f")).compile().column("z")
    got = col.to_numpy()
    assert got.dtype == np.float64
    assert got[0] == 0.5
    assert np.isnan(got[1]) and np.isnan(got[2])


@pytest.mark.fast
def test_compare_promotes_the_same_way():
    """Comparisons run in the matrix lane too (no weak-scalar exception).

    A float32 column holding 0.1f is 0.10000000149011612 in float64, so
    comparing it with the literal 0.1 in float64 is FALSE. NumPy compares in
    float32 (rounding the literal down) and says True - that is the foreign
    weak-scalar rule this contract does not inherit.
    """
    app = nf.app()
    df = pd.DataFrame({"f": np.array([0.1], dtype=np.float32),
                       "i": np.array([1], dtype=np.int32),
                       "l": np.array([2 ** 40], dtype=np.int64)})
    q = nf.from_pandas(df).query()
    assert len(q.filter(app.c("f") == 0.1).compile()) == 0
    assert q.derive("p", app.c("i") < app.c("l")).compile().to_pandas()["p"].tolist() == [True]
    got = q.derive("p", app.c("i") > 2.5).compile().to_pandas()["p"].tolist()
    assert got == [False]


@pytest.mark.fast
def test_where_promotes_the_same_way():
    app = nf.app()
    df = pd.DataFrame({"a": np.array([1, 2], dtype=np.int32),
                       "k": [True, False]})
    got = nf.from_pandas(df).query().derive(
        "x", app.c("a").where(app.c("k"), 0.5)).compile().to_pandas()["x"]
    assert got.tolist() == [1.0, 0.5]
    assert got.dtype == np.float64
    # bool branches stay bool (a selection is not arithmetic)
    got = nf.from_pandas(df).query().derive(
        "x", app.c("k").where(app.c("k"), app.c("k"))).compile().to_pandas()["x"]
    assert got.dtype == np.bool_


_CAST_VALUES = {
    "bool": [True, False, True, True],
    "int32": [1, -2, 2 ** 31 - 1, -(2 ** 31)],
    "int64": [2 ** 53 + 1, -1, 2 ** 62, -(2 ** 63)],
    "float32": [1.5, -2.5, 0.5, -0.5],
    "float64": [1.5, -2.5, float("inf"), -0.75],
}


@pytest.mark.fast
@pytest.mark.parametrize("target", sorted(_CAST_VALUES))
@pytest.mark.parametrize("source", sorted(_CAST_VALUES))
def test_cast_matches_numpy_astype(source, target):
    """Every (source lane -> target lane) cast is the NumPy astype answer."""
    app = nf.app()
    # from_numpy, not from_pandas: the pandas boundary maps NaN to a NULL row,
    # and this test is about the KERNEL's NaN rule (a value), not validity.
    tbl = nf.from_numpy(
        np.asarray(_CAST_VALUES[source], dtype=_NP[source]).reshape(-1, 1),
        names=["v"])
    col = (tbl.query()
           .derive("z", app.c("v").cast(target)).compile().column("z"))
    assert col.dtype == target, (source, target, col.dtype)
    got = col.to_numpy()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        want = np.asarray(_CAST_VALUES[source], dtype=_NP[source]).astype(
            _NP[target])
    if want.dtype.kind == "f":
        np.testing.assert_array_equal(got, want)
    else:
        assert list(got) == want.tolist(), (source, target)


@pytest.mark.fast
def test_cast_of_a_live_nan_is_the_kernel_rule():
    """NaN as a VALUE (produced in-graph, not ingested) casts like NumPy.

    The pandas/from_numpy boundary maps NaN to a NULL row, so a NaN value can
    only be produced inside the graph (inf * 0). Casting it is then the
    kernel's rule: float -> int is INT_MIN, float -> bool is true.
    """
    app = nf.app()
    tbl = nf.from_numpy(np.array([[np.inf]]), names=["d"])
    q = tbl.query()
    nan = q.derive("n", app.c("d") * 0.0).compile().column("n").to_numpy()
    assert np.isnan(nan).all()
    got = q.derive("n", app.c("d") * 0.0).derive("z", app.c("n").cast("int32"))
    assert got.compile().column("z").to_numpy().tolist() == [-(2 ** 31)]
    got = q.derive("n", app.c("d") * 0.0).derive("z", app.c("n").cast("bool"))
    assert got.compile().column("z").to_numpy().tolist() == [True]


@pytest.mark.fast
def test_cast_preserves_validity_and_is_refused_on_text():
    app = nf.app()
    df = pd.DataFrame({"a": pd.array([1, None, 3], dtype="Int32"),
                       "p": ["x", "y", "z"]})
    q = nf.from_pandas(df).query()
    got = q.derive("z", app.c("a").cast("float64")).compile().to_pandas()["z"]
    assert got.isna().tolist() == [False, True, False]
    assert got.tolist()[0] == 1.0 and got.tolist()[2] == 3.0
    with pytest.raises(ValueError, match="TEXT"):
        q.derive("z", app.c("p").cast("int32"))
    with pytest.raises(ValueError, match="cast dtype"):
        app.c("a").cast("int8")


@pytest.mark.fast
def test_wide_literal_promotes_and_beyond_int64_is_refused():
    app = nf.app()
    df = pd.DataFrame({"a": np.array([1, 2], dtype=np.int32)})
    q = nf.from_pandas(df).query()
    got = q.derive("z", app.c("a") + 2 ** 40).compile().to_pandas()["z"]
    assert got.tolist() == [1 + 2 ** 40, 2 + 2 ** 40]
    assert got.dtype == np.int64
    with pytest.raises(ValueError, match="fits no value lane"):
        q.derive("z", app.c("a") + 2 ** 63)


@pytest.mark.fast
def test_float32_scalar_keeps_the_lane_only_when_exact():
    """f32 + 2.5 stays float32; f32 + 0.1 widens (0.1 is not exact in f32)."""
    app = nf.app()
    df = pd.DataFrame({"f": np.array([1.0, 2.0], dtype=np.float32)})
    q = nf.from_pandas(df).query()
    exact = q.derive("z", app.c("f") + 2.5).compile()
    assert exact.column("z").dtype == "float32"
    widened = q.derive("z", app.c("f") + 0.1).compile()
    assert widened.column("z").dtype == "float64"
    # the literal's OWN f64 value is preserved: compare in float64
    assert widened.to_pandas()["z"].tolist() == (
        np.float32([1.0, 2.0]).astype(np.float64) + 0.1).tolist()


@pytest.mark.fast
def test_aggregate_accumulators_are_wide():
    """sum accumulates in int64, mean/var in float64, min/max keep the lane."""
    app = nf.app()
    df = pd.DataFrame({"k": np.array([0, 0, 1], dtype=np.int32),
                       "v": np.array([2 ** 30, 2 ** 30, 1], dtype=np.int32)})
    q = nf.from_pandas(df).query()
    assert q.reduce("sum", "v") == 2 ** 31 + 1     # Python int, not int32 wrap
    grouped = q.group(["k"], {"v": ["sum", "min", "max", "mean"]}).compile().to_pandas()
    assert grouped["v.sum"].dtype == np.int64
    assert grouped["v.sum"].tolist() == [2 ** 31, 1]
    assert grouped["v.mean"].dtype == np.float64
    assert grouped["v.min"].tolist() == [2 ** 30, 1]
