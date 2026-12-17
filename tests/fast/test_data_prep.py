# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""S14 Block 5 proof set: data preparation (NULLs and strings).

Contract: `_specs/numfast/S14_B5_DATA_PREP_CONTRACT.md`.

The oracle is pandas, written independently of NumFast: `fillna` for
fill_null/coalesce, `replace` for replace, `.str.upper/lower/strip` for the
text cleaning, `pd.to_numeric` where its grammar agrees. What is pinned
beyond values:

  * NULL semantics per verb: fill_null/coalesce REPLACE NULLs, replace/clean/
    str_to_number PRESERVE them (a TEXT map to None creates one);
  * deterministic errors: every wrong type, empty map and bad option is
    refused by name, and errors="raise" names the first bad dictionary value
    with a row index;
  * mechanism: no new IR node -- the numeric verbs compose is_null +
    series + where, the TEXT verbs emit one series node.
"""
import numpy as np
import pandas as pd
import pytest

import numfast as nf


def _c(name):
    return nf.app().c(name)


def _frame(**cols):
    """A pandas fixture; `_derive` crosses the boundary for the subject."""
    return pd.DataFrame(cols)


def _table(**cols):
    return nf.from_pandas(pd.DataFrame(cols))


def _derive(frame, name, expr):
    return nf.from_pandas(frame).query().derive(name, expr) \
        .compile().to_pandas()[name]


def _view(series):
    """Comparable list: NULL/NaN -> None, everything else its value."""
    out = []
    for v in series.tolist():
        if v is None or v is pd.NA or v is pd.NaT:
            out.append(None)
        elif isinstance(v, float) and v != v:
            out.append(None)
        else:
            out.append(v.item() if hasattr(v, "item") else v)
    return out


# --- 1. fill_null: every lane, against the pandas oracle -------------------

def _fill_frame():
    """The pandas fixture; `_fill_frame_table` crosses the boundary."""
    return pd.DataFrame({
        "i32": pd.array([1, None, 3], dtype="Int32"),
        "i64": pd.array([2, None, 4], dtype="Int64"),
        "f64": pd.array([1.5, None, 2.5], dtype="Float64"),
        "b": pd.array([True, None, False], dtype="boolean"),
        "s": pd.array(["b", None, "a"], dtype="string"),
    })


def _fill_frame_table():
    return nf.from_pandas(_fill_frame())


@pytest.mark.fast
@pytest.mark.parametrize("col,value", [
    ("i32", 0), ("i32", 2.5), ("i64", -1), ("f64", 0.0),
])
def test_fill_null_numeric_matches_pandas_fillna(col, value):
    frame = _fill_frame()
    got = _derive(frame, "y", _c(col).fill_null(value))
    # pandas cannot put 2.5 into an Int32 column: the oracle promotes first,
    # exactly like the S14 Block 1 matrix (int32 x float -> float64).
    ints = str(frame[col].dtype).startswith("Int")
    want = (frame[col].astype("float64").fillna(value)
            if isinstance(value, float) and ints else frame[col].fillna(value))
    assert np.allclose(
        np.asarray(got.dropna(), dtype=float),
        np.asarray(want.dropna(), dtype=float))
    assert _view(got) == _view(want)


@pytest.mark.fast
def test_fill_null_bool_and_text_match_pandas():
    frame = _fill_frame()
    assert _view(_derive(frame, "y", _c("b").fill_null(True))) == \
        _view(frame["b"].fillna(True))
    assert _view(_derive(frame, "y", _c("s").fill_null("zz"))) == \
        _view(frame["s"].fillna("zz").astype("string"))


@pytest.mark.fast
def test_fill_null_timestamp():
    frame = pd.DataFrame({"ts": pd.to_datetime(
        ["2020-01-01", None, "2020-01-03"])})
    got = _derive(frame, "y", _c("ts").fill_null(np.datetime64("2000-01-01")))
    want = frame["ts"].fillna(pd.Timestamp("2000-01-01"))
    assert got.tolist() == want.tolist()


@pytest.mark.fast
def test_fill_null_without_null_rows_is_the_same_column():
    table = _table(x=np.array([1, 2, 3], dtype=np.int32))
    out = table.query().derive("y", _c("x").fill_null(0)).compile()
    assert out.column("y").to_numpy().tolist() == [1, 2, 3]


@pytest.mark.fast
def test_fill_null_promotion_is_the_one_matrix():
    """int32 filled with 2.5 answers float64 (the S14 Block 1 matrix)."""
    frame = _frame(x=pd.array([1, None], dtype="Int32"))
    got = _derive(frame, "y", _c("x").fill_null(2.5))
    assert got.tolist() == [1.0, 2.5]
    assert np.asarray(got).dtype == np.float64


# --- 2. coalesce -----------------------------------------------------------

@pytest.mark.fast
def test_coalesce_two_columns_matches_pandas():
    frame = _frame(
        a=pd.array([1, None, 3, None], dtype="Int32"),
        b=pd.array([None, 20, None, None], dtype="Int32"),
    )
    got = _derive(frame, "y", _c("a").coalesce(_c("b")))
    assert _view(got) == _view(frame["a"].fillna(frame["b"]))


@pytest.mark.fast
def test_coalesce_text_column_unions_dictionaries():
    frame = _frame(
        a=pd.array(["x", None, "z"], dtype="string"),
        b=pd.array(["y", "w", None], dtype="string"),
    )
    got = _derive(frame, "y", _c("a").coalesce(_c("b")))
    assert _view(got) == _view(frame["a"].fillna(frame["b"]))


@pytest.mark.fast
def test_coalesce_scalar_and_timestamp():
    frame = _frame(x=pd.array([1, None, 3], dtype="Int32"))
    assert _view(_derive(frame, "y", _c("x").coalesce(7))) == [1, 7, 3]
    tf = pd.DataFrame({"ts": pd.to_datetime(["2020-01-01", None])})
    got = _derive(tf, "y", _c("ts").coalesce(_c("ts")))
    assert got.isna().tolist() == [False, True]


# --- 3. replace: one value map, all lanes ---------------------------------

@pytest.mark.fast
def test_replace_int_matches_pandas():
    frame = _frame(x=pd.array([1, 2, 2, None, 5], dtype="Int32"))
    got = _derive(frame, "y", _c("x").replace({1: 10, 2: 20}))
    assert _view(got) == _view(frame["x"].replace({1: 10, 2: 20}))


@pytest.mark.fast
def test_replace_float_and_bool_match_pandas():
    frame = _frame(x=pd.array([1.5, None, 2.5], dtype="Float64"))
    assert _view(_derive(frame, "y", _c("x").replace({1.5: 0.0}))) == \
        _view(frame["x"].replace({1.5: 0.0}))
    bf = _frame(b=pd.array([True, None, False], dtype="boolean"))
    assert _view(_derive(bf, "y", _c("b").replace({True: False}))) == \
        _view(bf["b"].replace({True: False}))


@pytest.mark.fast
def test_replace_text_map_to_none_is_null():
    frame = _frame(s=pd.array(["a", "b", None], dtype="string"))
    got = _derive(frame, "y", _c("s").replace({"a": "A", "b": None}))
    assert _view(got) == ["A", None, None]


@pytest.mark.fast
def test_replace_promotes_with_values():
    frame = _frame(x=pd.array([1, 2], dtype="Int32"))
    got = _derive(frame, "y", _c("x").replace({2: 0.5}))
    assert got.tolist() == [1.0, 0.5]
    assert np.asarray(got).dtype == np.float64


@pytest.mark.fast
def test_replace_nan_never_matches():
    """Equality matching: IEEE NaN is not equal to anything, itself included."""
    frame = _frame(x=np.array([np.nan, 1.0, 2.0], dtype=np.float64))
    got = np.asarray(_derive(frame, "y", _c("x").replace(
        {np.nan: 0.0, 1.0: 10.0})), dtype=np.float64)
    assert got[1:].tolist() == [10.0, 2.0]
    assert np.isnan(got[0])  # still NaN, never replaced


# --- 4. text cleaning ------------------------------------------------------

@pytest.mark.fast
def test_upper_lower_trim_match_pandas():
    frame = _frame(s=pd.array([" aB ", None, "cd"], dtype="string"))
    assert _view(_derive(frame, "y", _c("s").str_upper())) == \
        _view(frame["s"].str.upper())
    assert _view(_derive(frame, "y", _c("s").str_lower())) == \
        _view(frame["s"].str.lower())
    assert _view(_derive(frame, "y", _c("s").str_trim())) == \
        _view(frame["s"].str.strip(" \t\n\r\v\f"))


@pytest.mark.fast
def test_trim_is_ascii_whitespace_only():
    """A non-breaking space is data, not padding (the contract's decision)."""
    frame = _frame(s=pd.array(["\u00a0x\u00a0", " y "], dtype="string"))
    assert _view(_derive(frame, "y", _c("s").str_trim())) == ["\u00a0x\u00a0", "y"]


@pytest.mark.fast
def test_clean_collapses_case_duplicates_into_one_dictionary_entry():
    """'a' and 'A' both become 'A': the dictionary is canonical, so a later
    group/isin sees ONE value, exactly like pandas on the transformed column."""
    frame = _frame(s=pd.array(["a", "A", "b"], dtype="string"))
    chain = nf.from_pandas(frame).query().derive("y", _c("s").str_upper())
    out = chain.compile().to_pandas()
    assert out["y"].tolist() == ["A", "A", "B"]
    assert len(set(out["y"])) == 2


# --- 5. str_to_number -----------------------------------------------------

@pytest.mark.fast
def test_str_to_number_matches_pandas_on_the_shared_grammar():
    frame = _frame(s=pd.array(["1", "-2", "3.5", "1e3", None], dtype="string"))
    got = _derive(frame, "y", _c("s").str_to_number())
    want = pd.to_numeric(frame["s"], errors="coerce").astype("float64")
    assert _view(got) == _view(want)
    ints = _frame(s=pd.array(["1", "-2", "+3", None], dtype="string"))
    got = _derive(ints, "y", _c("s").str_to_number("int32", errors="null"))
    assert _view(got) == [1, -2, 3, None]


@pytest.mark.fast
@pytest.mark.parametrize("bad", ["", " 1", "1 ", "inf", "nan", "0x10", "1_0",
                                 "1,5", "abc", "1.5"])
def test_str_to_number_refuses_outside_its_grammar(bad):
    frame = _frame(s=pd.array([bad], dtype="string"))
    if bad == "1.5":
        # a float grammar value is refused only when the target is an int lane
        with pytest.raises(ValueError, match="not a int32"):
            _derive(frame, "y", _c("s").str_to_number("int32"))
        assert _view(_derive(frame, "y", _c("s").str_to_number())) == [1.5]
        return
    with pytest.raises(ValueError, match="not a float64"):
        _derive(frame, "y", _c("s").str_to_number())


@pytest.mark.fast
def test_str_to_number_error_names_the_value_and_a_row():
    frame = _frame(s=pd.array(["1", "zz", "3"], dtype="string"))
    with pytest.raises(ValueError) as err:
        _derive(frame, "y", _c("s").str_to_number())
    msg = str(err.value)
    assert "'zz'" in msg and "row 1" in msg


@pytest.mark.fast
def test_str_to_number_overflow_rules():
    frame = _frame(s=pd.array(["2147483648"], dtype="string"))
    with pytest.raises(ValueError, match="overflow"):
        _derive(frame, "y", _c("s").str_to_number("int32"))
    assert _view(_derive(frame, "y", _c("s").str_to_number(
        "int32", errors="null"))) == [None]
    assert _view(_derive(frame, "y", _c("s").str_to_number("int64"))) == [
        2147483648]


# --- 6. row space: every verb is correct after filter/sort/limit ----------

@pytest.mark.fast
def test_every_verb_after_filter_sort_limit():
    frame = _frame(
        x=pd.array([3, None, 1, 2], dtype="Int32"),
        s=pd.array([" b", None, "A", " c"], dtype="string"),
    )
    base = nf.from_pandas(frame).query()
    base = base.filter(_c("x").is_null().not_()).sort("x").limit(2)
    got = base.derive("f", _c("x").fill_null(0)) \
        .derive("r", _c("x").replace({1: 100})) \
        .derive("u", _c("s").str_trim()) \
        .compile().to_pandas()
    assert got["x"].tolist() == [1, 2]
    assert got["f"].tolist() == [1, 2]
    assert got["r"].tolist() == [100, 2]
    assert got["u"].tolist() == ["A", "c"]


# --- 7. refusals: named, never silent -------------------------------------

@pytest.mark.fast
def test_refusals_are_named():
    chain = _fill_frame_table().query()

    def refuse(expr, match):
        with pytest.raises(ValueError, match=match):
            chain.derive("y", expr).compile()

    with pytest.raises(ValueError, match="fill_null\\(None\\) is refused"):
        _c("i32").fill_null(None)
    with pytest.raises(ValueError, match="needs a column reference"):
        (_c("i32") + 1).fill_null(0)
    with pytest.raises(ValueError, match="empty map"):
        _c("i32").replace({})
    with pytest.raises(ValueError, match="needs a dict"):
        _c("i32").replace([(1, 2)])
    with pytest.raises(ValueError, match="dtype must be one of"):
        _c("s").str_to_number("float16")
    with pytest.raises(ValueError, match="errors must be one of"):
        _c("s").str_to_number(errors="ignore")
    refuse(_c("i32").fill_null("x"), "needs a number")
    refuse(_c("i32").fill_null(True), "needs a number")
    refuse(_c("b").fill_null(1), "needs a bool")
    refuse(_c("s").fill_null(1), "needs a str")
    refuse(_c("i32").replace({1: None}), "cannot map to None")
    refuse(_c("i32").replace({"k": 2}), "needs numeric keys")
    refuse(_c("i32").str_upper(), "needs a TEXT column")
    ts = _table(ts=pd.to_datetime(["2020-01-01"])).query()
    with pytest.raises(ValueError, match="timestamp"):
        ts.derive("y", _c("ts").replace({1: 2}))
    with pytest.raises(ValueError, match="coalesce mixes"):
        chain.derive("y", _c("i32").coalesce(_c("s")))
    with pytest.raises(ValueError, match="needs a TEXT column"):
        chain.derive("y", _c("i32").str_upper())


# --- 8. mechanism: no new IR op ------------------------------------------

@pytest.mark.fast
def test_no_new_ir_node():
    chain = _fill_frame_table().query() \
        .derive("fa", _c("i32").fill_null(0)) \
        .derive("fb", _c("i32").coalesce(1)) \
        .derive("fc", _c("i32").replace({1: 2})) \
        .derive("fd", _c("s").str_upper()) \
        .derive("fe", _c("s").str_to_number(errors="null"))
    ops = {j["op"] for j in chain.jobs()}
    assert ops <= {"series", "is_null", "where", "mask"}, ops
