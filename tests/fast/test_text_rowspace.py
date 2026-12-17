# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""TS text after row-space - Python side proof set (S14 Block 8).

Contract: the S14 Block 8 entry of `S14_STATUS.md` and the shared IR rule that
a TEXT column is codes + the dictionary that built them, travelling together
through filter/sort/limit/gather.

What it proves:
- every text expression answers in the CURRENT row space after filter, sort,
  limit and composite row-space chains, against a pandas oracle of the SAME
  row space (built with pandas only);
- codes are never compared across dictionaries: the same strings under two
  different dictionaries answer the same, and an UNSORTED dictionary is
  decoded by code, never by position;
- NULL, empty strings, Unicode (non-BMP, combining) and repeated values;
- the `text_decode` node's named errors (a valid code outside [0, D)).
"""

import numpy as np
import pandas as pd
import pytest

import numfast as nf


def _app():
    return nf.app()


def _table(values, validity=None, dictionary=None):
    """TEXT column from [str|None] with an explicit dictionary when given."""
    vals = list(values)
    v = nf.from_numpy(np.arange(len(vals), dtype=np.int32), name="v")
    if dictionary is None:
        tbl = nf.from_pandas(pd.DataFrame({"t": pd.Series(vals, dtype=object)}))
        return nf.Table(nf.get_kernel(),
                        {"t": tbl.column("t"), "v": v})
    else:
        codes = np.asarray(
            [dictionary.index(v) if v is not None else 0 for v in vals],
            dtype=np.int32)
        s = nf.Series(nf.get_kernel(), "t", codes, "text",
                      validity=np.asarray([v is not None for v in vals]),
                      sidecar={"values": list(dictionary)})
    return nf.Table(nf.get_kernel(), {"t": s, "v": v})


def _run(tbl, build):
    app = _app()
    return app.query(tbl).derive("o", build(app)).compile().to_pandas()


WORDS = ["banana", "apple", "", "héllo", "😀x", "apple", None, "banana"]

#: Independent pandas row-space oracle plus the string op per case.
ROWS = {
    "all": lambda df: df,
    "filter": lambda df: df[df["t"].str.contains("a", na=False)],
    "sort": lambda df: df.sort_values("v", kind="stable"),
    "limit": lambda df: df.head(5),
    "chain": lambda df: df[df["t"].notna()].sort_values(
        "v", ascending=False).head(4),
}

ENGINE_ROWS = {
    "all": lambda q: q,
    "filter": lambda q: q.filter(_app().c("t").str_contains("a")),
    "sort": lambda q: q.sort("v"),
    "limit": lambda q: q.limit(5),
    "chain": lambda q: q.filter(_app().c("t").is_null().not_()) \
        .sort("v", desc=True).limit(4),
}

FNS = {
    "length": (lambda a: a.c("t").str_len(),
               lambda x: None if x is None else len(x)),
    "contains": (lambda a: a.c("t").str_contains("an"),
                 lambda x: None if x is None else ("an" in x)),
    "startswith": (lambda a: a.c("t").str_startswith("a"),
                   lambda x: None if x is None else x.startswith("a")),
    "endswith": (lambda a: a.c("t").str_endswith("a"),
                 lambda x: None if x is None else x.endswith("a")),
    "equals": (lambda a: a.c("t").str_eq("apple"),
               lambda x: None if x is None else (x == "apple")),
}


def _frame():
    return pd.DataFrame({"t": pd.Series(WORDS, dtype=object),
                         "v": np.arange(len(WORDS), dtype=np.int32)})


@pytest.mark.fast
@pytest.mark.parametrize("fn", sorted(FNS))
@pytest.mark.parametrize("rows", sorted(ROWS))
def test_text_expr_in_every_row_space_matches_pandas(fn, rows):
    engine_build, pd_fn = FNS[fn]
    app = _app()
    got = app.query(_table(WORDS))
    got = ENGINE_ROWS[rows](got).derive("o", engine_build(app)).compile()
    got_l = got.to_pandas()["o"].tolist()
    want_l = [pd_fn(x) for x in ROWS[rows](_frame())["t"].tolist()]
    assert len(got_l) == len(want_l), (fn, rows)
    for i, (g, w) in enumerate(zip(got_l, want_l)):
        if w is None:
            assert (g is None or g is pd.NA
                    or (isinstance(g, float) and np.isnan(g))), (
                fn, rows, i, g)
        elif isinstance(w, float) and np.isnan(w):
            assert g != g, (fn, rows, i, g)
        else:
            assert g == w, (fn, rows, i, g, w)


@pytest.mark.fast
def test_codes_are_never_compared_across_dictionaries():
    # The SAME strings through two dictionaries with different code orders
    # must answer the same - the decode goes through each column's own dict.
    a = ["x", "y", "x", "z"]
    got1 = _run(_table(a, dictionary=["x", "y", "z"]),
                lambda app: app.c("t").str_eq("x"))
    got2 = _run(_table(a, dictionary=["z", "x", "y"]),
                lambda app: app.c("t").str_eq("x"))
    assert got1["o"].tolist() == got2["o"].tolist() == [
        True, False, True, False]
    # An UNSORTED dictionary: a position-based implementation would compare
    # "z" against "a"; decoding by code is correct.
    got3 = _run(_table(["m", "a", "z"], dictionary=["z", "a", "m"]),
                lambda app: app.c("t").str_startswith("a"))
    assert got3["o"].tolist() == [False, True, False]


@pytest.mark.fast
def test_text_expr_after_composite_row_space_chain():
    app = _app()
    q = (app.query(_table(WORDS))
         .filter(app.c("t").is_null().not_()).sort("v").limit(6))
    got = q.derive("o", app.c("t").str_len()).compile().to_pandas()
    # v ascending over the valid rows (v = 0..5): banana, apple, "", héllo,
    # emoji, apple
    assert got["o"].tolist() == [6, 5, 0, 5, 2, 5]


@pytest.mark.fast
def test_text_decode_named_error_for_a_bad_valid_code():
    # The Series boundary already refuses an out-of-range code, so the node's
    # own guard is reached directly, through the IR, with plain int32 codes.
    a = nf.get_kernel().alias
    jobs = [a["ir_series"]("c", np.asarray([0, 3], dtype=np.int32), "int32"),
            a["ir_text_decode"]("d", "c", ["a", "b", "c"]),
            a["ir_text_length"]("o", None, inp="d")]
    with pytest.raises(ValueError, match=r"outside \[0, 3\)"):
        a["cpu_execute"](a["compile"](jobs)["nodes"])
    app = _app()
    # A NULL row's placeholder code is never used.
    s2 = nf.Series(nf.get_kernel(), "t", np.asarray([0, -1], dtype=np.int32),
                   "text", validity=np.asarray([True, False]),
                   sidecar={"values": ["a", "b", "c"]})
    got = app.query(nf.Table(nf.get_kernel(), {"t": s2})) \
        .derive("o", app.c("t").str_len()).compile().to_pandas()
    assert got["o"].tolist()[0] == 1
    assert got["o"].isna().tolist()[1]


@pytest.mark.fast
def test_text_repeated_values_and_sort_row_space():
    tbl = _table(["r", "r", "s", "r", None])
    app = _app()
    got = app.query(tbl).sort("t").derive(
        "o", app.c("t").str_eq("r")).compile().to_pandas()
    assert got["o"].tolist()[:3] == [True, True, True]
    assert got["o"].tolist()[3] is False or got["o"].tolist()[3] == False  # noqa: E712
    assert got["o"].isna().tolist()[4]
