# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""Multi-measure `group` with NULLs: one measure column, one row set.

A measure counts and sums its OWN valid rows. The GROUP SET is decided by
the key alone (3VL: a NULL key is in no group); a NULL in a measure column
says what that measure sees, not who is in a group. One shared row set for
every measure -- what the CPU driver used to build by ANDing every input's
validity together -- gave every column the row set of their INTERSECTION:
both columns got the same count, and each column's sum silently dropped the
rows that were NULL only in the other one. That is a wrong answer with no
exception, so it is pinned here from both sides.

`carry.counts` is the group-set size and is ONE array for the whole carry.
`carry.counts_of(col)` is a measure's own count, and the two differ exactly
when measure columns carry different NULL patterns. Both are asserted: the
first so the two are never confused again, the second so the defect is.

Oracle = pandas groupby, on the same frame. Seed 42.

The suite cannot execute this file where framework-builder/ is absent
(`from builder import MAIN` -> ModuleNotFoundError). The standalone
equivalent that does run is develop/h2o-bench/repro/multi_col_nulls.py.
"""

from pathlib import Path

import pytest

APP_DIR = str(Path(__file__).resolve().parents[2])

N = 20_000
N_GROUPS = 7


@pytest.fixture(scope="module")
def kernel():
    from builder import MAIN

    return MAIN["build"](APP_DIR)


def _frame(n=N, seed=42, null_a=0.30, null_b=0.05):
    """(key, a, b) with independent NULL patterns and a null_a==1.0 hook
    (the all-NULL-in-one-column group)."""
    import numpy as np                                            # noqa: PLC0415

    rng = np.random.default_rng(seed)
    k = rng.integers(0, N_GROUPS, n).astype(np.int32)
    a = rng.integers(0, 100, n).astype(np.float64)
    b = rng.integers(0, 100, n).astype(np.float64)
    a[rng.random(n) < null_a] = np.nan
    b[rng.random(n) < null_b] = np.nan
    return k, a, b


def _pandas(k, a, b, ops):
    import pandas as pd                                           # noqa: PLC0415

    df = pd.DataFrame({"k": k, "a": a, "b": b})
    return df.groupby("k", as_index=False).agg(
        **{f"{c}_{o}": pd.NamedAgg(c, o) for c in ("a", "b") for o in ops})


def _multi_carry(a, k, av, bv, ops, valid_a, valid_b):
    """groupby_multi over two measures, result='carry'."""
    jobs = [a["ir_series"]("a", _fill(av), "float64", validity=valid_a),
            a["ir_series"]("b", _fill(bv), "float64", validity=valid_b),
            a["ir_series"]("k", k, "int32"),
            a["ir_groupby_multi"]("g", ["a", "b"], "k",
                                  {"a": ops, "b": ops}, result="carry")]
    b_ = _bufs(a, jobs)
    return b_["g"]


def _bufs(a, jobs):
    graph = a["optimize"](a["compile"](jobs))
    return a["cpu_execute"](graph["nodes"])


def _bufs(a, jobs):
    graph = a["optimize"](a["compile"](jobs))
    return a["cpu_execute"](graph["nodes"])


def _fill(valid):
    """The data buffer a NULL sidecar goes with: 0 in the DATA, the sidecar
    marks the row invalid (the same split the facade and `shift` use)."""
    import numpy as np                                            # noqa: PLC0415

    return np.ascontiguousarray(np.nan_to_num(np.asarray(valid),
                                              nan=0.0))


def _val(valid):
    """Validity sidecar from a float64 values array (NOT NaN)."""
    import numpy as np                                            # noqa: PLC0415

    return ~np.isnan(np.asarray(valid))


OPS = ("sum", "count", "mean")


@pytest.mark.fast
def test_multi_measure_counts_are_per_column_not_shared(kernel):
    """THE defect: two measures with different NULL patterns must not share
    one count. Before the fix `a.count` and `b.count` were the same array
    (the AND row set), and neither matched its own column."""
    a = kernel.alias
    import numpy as np                                            # noqa: PLC0415

    k, av, bv = _frame()
    c = _multi_carry(a, k, av, bv, OPS, _val(av), _val(bv))
    ca, cb = np.asarray(c.counts_of("a")), np.asarray(c.counts_of("b"))
    assert ca.shape == cb.shape == (N_GROUPS,)
    assert not np.array_equal(ca, cb), "two NULL patterns gave one count"
    assert int(ca.sum()) == int(_val(av).sum())
    assert int(cb.sum()) == int(_val(bv).sum())


@pytest.mark.fast
def test_multi_measure_matches_pandas_on_nulls(kernel):
    """sum / count / mean, both measures, against pandas."""
    a = kernel.alias
    import numpy as np                                            # noqa: PLC0415

    k, av, bv = _frame()
    exp = _pandas(k, av, bv, OPS)
    c = _multi_carry(a, k, av, bv, OPS, _val(av), _val(bv))
    keys = np.asarray(c.ukeys, dtype=np.int64)
    assert list(keys) == list(np.asarray(exp["k"]))
    for col in ("a", "b"):
        for op, got in (("sum", c.sums[col]), ("count", c.counts_of(col)),
                        ("mean", c.means(col))):
            want = exp[f"{col}_{op}"].to_numpy()
            np.testing.assert_allclose(np.asarray(got, dtype=np.float64),
                                       want.astype(np.float64),
                                       rtol=1e-12, atol=1e-9, equal_nan=True)


@pytest.mark.fast
def test_multi_measure_equals_the_same_column_measured_alone(kernel):
    """The strongest statement: a measure inside a multi-measure group is
    the SAME number as that measure alone. One column's NULLs cannot move
    another column's sum, count or mean."""
    a = kernel.alias
    import numpy as np                                            # noqa: PLC0415

    k, av, bv = _frame()
    multi = _multi_carry(a, k, av, bv, OPS, _val(av), _val(bv))
    for col, vals in (("a", av), ("b", bv)):
        jobs = [a["ir_series"](col, _fill(vals), "float64",
                                validity=_val(vals)),
                a["ir_series"]("k", k, "int32"),
                a["ir_groupby_multi"]("g", col, "k", OPS, result="carry")]
        solo = _bufs(a, jobs)["g"]
        assert list(np.asarray(solo.ukeys, dtype=np.int64)) == \
            list(np.asarray(multi.ukeys, dtype=np.int64))
        for op, m in (("sum", multi.sums[col]),
                      ("count", multi.counts_of(col)),
                      ("mean", multi.means(col))):
            want = (solo.sums[col] if op == "sum"
                    else solo.counts_of(col) if op == "count"
                    else solo.means(col))
            np.testing.assert_array_equal(np.asarray(m), np.asarray(want),
                                          err_msg=f"{col}.{op}")


@pytest.mark.fast
def test_group_set_comes_from_the_key_not_from_the_measures(kernel):
    """A NULL in a measure must not delete a group, with ONE measure exactly
    as with several. With `a` NULL on every row of the last key, that key is
    still a group: `a` reports count 0, sum 0, mean NaN, and `b` is unaffected.

    The single-measure call follows the same rule (owner contract
    2026-12-15): measure validity and group membership are two different
    questions."""
    a = kernel.alias
    import numpy as np                                            # noqa: PLC0415

    k, av, bv = _frame()
    av = np.array(av, dtype=np.float64)
    bv = np.array(bv, dtype=np.float64)
    dead = int(np.asarray(k).max())
    av[np.asarray(k) == dead] = np.nan
    c = _multi_carry(a, k, av, bv, OPS, _val(av), _val(bv))
    keys = np.asarray(c.ukeys, dtype=np.int64)
    assert dead in set(keys.tolist()), "a NULL measure deleted the group"
    i = int(np.flatnonzero(keys == dead)[0])
    assert int(np.asarray(c.counts_of("a"))[i]) == 0
    assert float(np.asarray(c.sums["a"])[i]) == 0.0
    assert np.isnan(float(np.asarray(c.means("a"))[i]))
    assert int(np.asarray(c.counts_of("b"))[i]) == int(
        _val(bv)[np.asarray(k) == dead].sum())

    jobs = [a["ir_series"]("a", _fill(av), "float64", validity=_val(av)),
            a["ir_series"]("k", k, "int32"),
            a["ir_groupby_multi"]("g", "a", "k", OPS, result="carry")]
    solo = _bufs(a, jobs)["g"]
    skeys = np.asarray(solo.ukeys, dtype=np.int64)
    assert dead in set(skeys.tolist()), "a NULL measure deleted the group"
    j = int(np.flatnonzero(skeys == dead)[0])
    assert int(np.asarray(solo.counts_of("a"))[j]) == 0
    assert float(np.asarray(solo.sums["a"])[j]) == 0.0
    assert np.isnan(float(np.asarray(solo.means("a"))[j]))


@pytest.mark.fast
def test_multi_measure_min_max_with_nulls(kernel):
    """min / max lanes, same contract: each column over its own rows."""
    a = kernel.alias
    import numpy as np                                            # noqa: PLC0415

    k, av, bv = _frame()
    ops = ("min", "max", "count")
    exp = _pandas(k, av, bv, ops)
    c = _multi_carry(a, k, av, bv, ops, _val(av), _val(bv))
    for col in ("a", "b"):
        for op, got in (("min", c.mins[col]), ("max", c.maxs[col]),
                        ("count", c.counts_of(col))):
            np.testing.assert_allclose(
                np.asarray(got, dtype=np.float64),
                exp[f"{col}_{op}"].to_numpy().astype(np.float64),
                rtol=1e-12, atol=1e-9, equal_nan=True)


@pytest.mark.fast
def test_multi_measure_without_nulls_is_unchanged(kernel):
    """No NULLs: `counts` IS every column's count, and the per-column
    accessor is the very same array (no second lane, no second traversal)."""
    a = kernel.alias
    import numpy as np                                            # noqa: PLC0415

    k, av, bv = _frame(null_a=0.0, null_b=0.0)
    exp = _pandas(k, av, bv, OPS)
    c = _multi_carry(a, k, av, bv, OPS, None, None)
    assert c.counts_of("a") is c.counts
    assert c.counts_of("b") is c.counts
    for col in ("a", "b"):
        for op, got in (("sum", c.sums[col]), ("count", c.counts_of(col)),
                        ("mean", c.means(col))):
            np.testing.assert_allclose(np.asarray(got, dtype=np.float64),
                                       exp[f"{col}_{op}"].to_numpy(),
                                       rtol=1e-12, atol=1e-9)


@pytest.mark.fast
def test_multi_measure_int_columns_with_nulls(kernel):
    """int64 measures (values carry a validity sidecar, not NaN) take the
    same per-measure path; sums stay exact int64."""
    a = kernel.alias
    import numpy as np                                            # noqa: PLC0415

    k, _, _ = _frame()
    rng = np.random.default_rng(7)
    x = rng.integers(0, 100, N).astype(np.int64)
    y = rng.integers(0, 100, N).astype(np.int64)
    vx = np.ones(N, dtype=bool)
    vy = np.ones(N, dtype=bool)
    vx[rng.random(N) < 0.30] = False
    vy[rng.random(N) < 0.05] = False
    jobs = [a["ir_series"]("x", x, "int64", validity=vx),
            a["ir_series"]("y", y, "int64", validity=vy),
            a["ir_series"]("k", k, "int32"),
            a["ir_groupby_multi"]("g", ["x", "y"], "k",
                                  {"x": OPS, "y": OPS}, result="carry")]
    c = _bufs(a, jobs)["g"]
    import pandas as pd                                           # noqa: PLC0415

    exp = pd.DataFrame({"k": k, "x": np.where(vx, x, np.nan),
                        "y": np.where(vy, y, np.nan)}
                       ).groupby("k", as_index=False).agg(
        **{f"{col}_{op}": pd.NamedAgg(col, op)
           for col in ("x", "y") for op in OPS})
    assert c.sums["x"].dtype == np.int64 and c.sums["y"].dtype == np.int64
    for col in ("x", "y"):
        for op, got in (("sum", c.sums[col]), ("count", c.counts_of(col)),
                        ("mean", c.means(col))):
            np.testing.assert_allclose(np.asarray(got, dtype=np.float64),
                                       exp[f"{col}_{op}"].to_numpy(),
                                       rtol=1e-12, atol=1e-9, equal_nan=True)


@pytest.mark.fast
def test_multi_measure_dict_lane_agrees_with_the_carry(kernel):
    """The explicit dict materialization (compat_threads) reads the SAME
    per-column counts as the carry, so result='dict' and result='carry'
    cannot disagree about a count."""
    a = kernel.alias
    import numpy as np                                            # noqa: PLC0415

    k, av, bv = _frame()
    ops = {"a": OPS, "b": OPS}
    jobs = [a["ir_series"]("a", _fill(av), "float64", validity=_val(av)),
            a["ir_series"]("b", _fill(bv), "float64", validity=_val(bv)),
            a["ir_series"]("k", k, "int32")]
    d = _bufs(a, jobs + [a["ir_groupby_multi"]("g", ["a", "b"], "k", ops)])["g"]
    cb = _bufs(a, jobs + [a["ir_groupby_multi"](
        "g", ["a", "b"], "k", ops, result="carry")])["g"]
    assert cb.to_dict_multi(["a", "b"], ops) == d
    assert cb.to_dict_multi(["a", "b"], ops, threads=4) == d
    assert d[0]["a"]["count"] != d[0]["b"]["count"], "one shared count again"
    for key, cell in d.items():
        for col in ("a", "b"):
            assert cell[col]["count"] == int(
                np.asarray(cb.counts_of(col))[int(key)])


@pytest.mark.fast
def test_to_dict_flat_refuses_a_multi_measure_carry(kernel):
    """The flat shape has no column in its key, so it cannot answer for a
    multi-measure carry. It refuses instead of returning whichever array
    happens to be shared."""
    a = kernel.alias

    k, av, bv = _frame()
    c = _multi_carry(a, k, av, bv, OPS, _val(av), _val(bv))
    with pytest.raises(ValueError, match="single-column carry"):
        c.to_dict_flat("count")
