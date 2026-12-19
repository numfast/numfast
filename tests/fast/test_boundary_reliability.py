# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""S16 Part 5: boundary errors name the input, and a failure corrupts nothing.

R9 (duplicate DataFrame labels) and R10 (mixed Python object types) used to
escape as a raw AttributeError / a deep Arrow encoder error. Here the shaped
error and the recovery of the engine after it are pinned together: a failed
conversion must never poison the kernel or the object it was called on.
"""

import numpy as np
import pandas as pd
import pytest


def _valid_frame():
    return pd.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"]})


def _assert_engine_usable():
    import numfast as nf
    t = nf.from_pandas(_valid_frame())
    assert t.column("a").to_numpy().tolist() == [1, 2, 3]
    assert t.column("b").to_pandas().tolist() == ["x", "y", "z"]


@pytest.mark.fast
def test_duplicate_dataframe_columns_are_refused_by_name():
    import numfast as nf
    df = pd.DataFrame([[1, 2]], columns=["a", "a"])
    with pytest.raises(ValueError, match="duplicate column name 'a'"):
        nf.from_pandas(df)
    _assert_engine_usable()


@pytest.mark.fast
def test_mixed_object_column_is_refused_naming_column_and_types():
    import numfast as nf
    for values in ([True, 1], [1, "a"], [False, 2.5, "x"]):
        df = pd.DataFrame({"m": pd.Series(values, dtype=object)})
        with pytest.raises(ValueError, match="column 'm' mixes"):
            nf.from_pandas(df)
        _assert_engine_usable()


@pytest.mark.fast
def test_single_family_object_column_keeps_working():
    import numfast as nf
    df = pd.DataFrame({"s": pd.Series(["b", None, "a"], dtype=object)})
    got = nf.from_pandas(df).column("s").to_pandas().tolist()
    assert got[0] == "b" and pd.isna(got[1]) and got[2] == "a"


@pytest.mark.fast
def test_empty_frame_and_empty_series_ingest():
    import numfast as nf
    t = nf.from_pandas(pd.DataFrame({"a": pd.Series([], dtype="int64")}))
    assert len(t.column("a")) == 0
    s = nf.from_pandas(pd.Series([], dtype="string"))
    assert len(s) == 0


@pytest.mark.fast
def test_partially_valid_columns_roundtrip():
    import numfast as nf
    df = pd.DataFrame({"i": pd.array([1, None, 3], dtype="Int64"),
                       "s": pd.array(["x", None, ""], dtype="string")})
    t = nf.from_pandas(df)
    assert t.column("i").validity.tolist() == [True, False, True]
    back = nf.to_pandas(t)
    assert back["i"].tolist()[0] == 1 and pd.isna(back["i"].tolist()[1])
    assert back["s"].tolist()[0] == "x" and pd.isna(back["s"].tolist()[1])
    assert back["s"].tolist()[2] == ""


@pytest.mark.fast
def test_names_override_with_wrong_size_is_refused():
    import numfast as nf
    with pytest.raises(ValueError, match="one name per column"):
        nf.from_pandas(_valid_frame(), names=["only"])
    _assert_engine_usable()


@pytest.mark.fast
def test_failed_chain_leaves_the_table_usable():
    import numfast as nf
    t = nf.from_pandas(_valid_frame())
    app = nf.app()
    with pytest.raises(ValueError):
        t.query().filter(app.c("missing") > 0).compile()
    out = t.query().filter(app.c("a") > 1).compile().to_pandas()
    assert out["a"].tolist() == [2, 3]
