# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""ColumnarIO CSV native fast path: equivalence, fallbacks, exact refusals.

The reader parses a CSV natively with Arrow's own type parsers when the file
has no whitespace, no '+' and no hex prefix; every other file keeps the strict
sink path. The oracle here is pandas (an I/O format is defined by the
ecosystem's reader), and the strict path is compared against the native one
field by field so the fast path can never drift from the contract.

The fast path is forced off through the kernel alias's own globals - the same
function object the extension registered - so no production toggle exists
just for tests.
"""

from __future__ import annotations

import pandas as pd
import pytest

import numfast as nf


def _globals():
    return nf.get_kernel().alias["read_csv"].__globals__


class _strict:
    """Context: force the strict sink path (native returns None)."""

    def __enter__(self):
        self.g = _globals()
        self.orig = self.g["_native_columns"]
        self.g["_native_columns"] = lambda *a, **k: None
        return self

    def __exit__(self, *exc):
        self.g["_native_columns"] = self.orig
        return False


def _read(path, schema=None, columns=None):
    fast = nf.from_csv(str(path), columns=columns, schema=schema)
    with _strict():
        slow = nf.from_csv(str(path), columns=columns, schema=schema)
    return fast, slow


def _as_pandas(t):
    return {n: nf.to_pandas(t.column(n)) for n in t.names}


def _same(fast, slow):
    assert fast.names == slow.names
    a, b = _as_pandas(fast), _as_pandas(slow)
    for name in a:
        pd.testing.assert_series_equal(a[name], b[name], check_exact=True,
                                       check_names=False)


@pytest.mark.fast
@pytest.mark.parametrize("text,schema", [
    ("a,b\n1,10\n2,20\n", None),
    ("a,b\n1,10\nNA,20\n3,\n", None),
    ("a,b\n1.5,x\nNA,y\n-2e10,\n", {"a": "float64", "b": "text"}),
    ("a,b\n1,x\nNA,y\n3,\n", {"a": "int64", "b": "text"}),
    ('a,b\n"NA",x\n2,y\n', {"a": "int32", "b": "text"}),
    ("a,b\r\n1,10\r\n2,20\r\n", None),
    ("a,b\n\n1,10\n\n2,20\n\n", None),
    ("a\nhello\nNA\nworld\n\n", {"a": "text"}),
    ("a\n3000000000\n-5\n", {"a": "int64"}),
    ("a\n007\n-0\n", {"a": "int32"}),
    ("a,b\n,\n1,2\n", {"a": "int64", "b": "text"}),
    ("a,b\n1,10\n2,20", None),
    ("a\n\u00e9\u00e8\nzz\n", {"a": "text"}),
    ("a\ntrue\nfalse\nNA\n", {"a": "bool"}),
    ("a\n2020-01-01\n2020-01-02 03:04:05\n", {"a": "timestamp"}),
    ("a\nnan\n1.5\n", {"a": "float64"}),
])
def test_native_and_strict_paths_agree(tmp_path, text, schema):
    path = tmp_path / "in.csv"
    path.write_text(text, encoding="utf-8")
    fast, slow = _read(path, schema=schema)
    _same(fast, slow)
    # Provenance is part of the result contract, not decoration.
    assert fast._provenance == slow._provenance


@pytest.mark.fast
def test_native_path_matches_pandas_oracle(tmp_path):
    path = tmp_path / "in.csv"
    path.write_text("a,b,c\n1,x,1.5\n2,y,2.5\n", encoding="utf-8")
    t = nf.from_csv(str(path), schema={"a": "int64", "b": "text",
                                       "c": "float64"})
    want = pd.read_csv(path, dtype={"a": "int64", "b": "string",
                                    "c": "float64"}, keep_default_na=False)
    got = _as_pandas(t)
    assert got["a"].tolist() == want["a"].tolist()
    assert got["b"].astype(str).tolist() == want["b"].tolist()
    assert got["c"].tolist() == want["c"].tolist()


@pytest.mark.fast
def test_native_path_really_runs(tmp_path, monkeypatch):
    """Equivalence alone cannot prove the fast path ran (the strict path
    gives the same answer). Count accepted files."""
    path = tmp_path / "in.csv"
    path.write_text("a,b\n1,10\n2,20\n", encoding="utf-8")
    g = _globals()
    orig = g["_native_columns"]
    seen = []

    def spy(*a, **k):
        out = orig(*a, **k)
        seen.append(out is not None)
        return out

    monkeypatch.setitem(g, "_native_columns", spy)
    nf.from_csv(str(path))
    assert seen == [True]


@pytest.mark.fast
def test_native_path_matches_strict_with_projection(tmp_path):
    path = tmp_path / "in.csv"
    path.write_text("a,b,c\n1,10,1.5\n2,20,2.5\n3,30,3.5\n", encoding="utf-8")
    fast, slow = _read(path, columns=["c", "a"], schema={"c": "float64"})
    _same(fast, slow)
    assert fast.names == ["c", "a"]


@pytest.mark.fast
@pytest.mark.parametrize("text,schema,needle", [
    ("a\ninf\n", {"a": "float64"}, "float64"),
    ("a\n-Infinity\n", {"a": "float64"}, "float64"),
    ("a\n1e999\n", {"a": "float64"}, "float64"),
    ("a\n1.0\n", {"a": "int32"}, "int32"),
    ("a\n3000000000\n", None, "int32"),
    ("a\n0x10\n", {"a": "int32"}, "int32"),
])
def test_native_path_never_accepts_what_the_contract_refuses(
        tmp_path, text, schema, needle):
    path = tmp_path / "in.csv"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match=needle):
        nf.from_csv(str(path), schema=schema)


@pytest.mark.fast
def test_native_path_falls_back_on_whitespace(tmp_path):
    path = tmp_path / "in.csv"
    path.write_text("a\n 1\n 2\n", encoding="utf-8")
    t = nf.from_csv(str(path), schema={"a": "int32"})
    assert nf.to_numpy(t.column("a")).tolist() == [1, 2]


@pytest.mark.fast
def test_ingest_plan_chooses_by_path_and_names_its_reasons():
    """The reader's route is a planned decision, not a hidden preference."""
    import numfast as nf
    plan_csv = nf.get_kernel().alias["read_csv"].__globals__["plan_csv"]
    ok = plan_csv(row_count=10, has_plus=False, has_hex=False,
                  has_whitespace=False, lanes=["int64", "text"])
    assert ok["path"] == "native"
    for kwargs, needle in (
        ({"has_plus": True}, "'+'"),
        ({"has_hex": True}, "hex"),
        ({"has_whitespace": True}, "space/tab"),
        ({"lanes": ["bool"]}, "bool/timestamp"),
        ({"row_count": 0}, "no data rows"),
    ):
        base = dict(row_count=10, has_plus=False, has_hex=False,
                    has_whitespace=False, lanes=["int64"])
        base.update(kwargs)
        p = plan_csv(**base)
        assert p["path"] == "strict", kwargs
        assert any(needle in r for r in p["reasons"]), (kwargs, p)
