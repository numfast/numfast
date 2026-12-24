# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""A list passed to Chain.sort is refused by name, not by an unhashable key.

S27 found ``sort(["a", "b"])`` raising ``TypeError: cannot use 'list' as a
dict key`` from inside the chain. The documented spelling is
``sort("a", "b")``; the guard must name the mistake and the Fix.
"""

import pandas as pd
import pytest

import numfast as nf


def _table():
    return nf.from_pandas(pd.DataFrame({"a": [2, 1, 2], "b": [1, 2, 1],
                                       "v": [10, 20, 30]}))


def test_sort_list_is_refused_by_name():
    with pytest.raises(ValueError) as ei:
        _table().query().sort(["a", "b"])
    msg = str(ei.value)
    assert "separate arguments" in msg
    assert "Fix:" in msg


def test_sort_separate_keys_still_works_and_is_stable():
    out = _table().query().sort("a", "b").compile().to_pandas()
    assert out[["a", "b"]].values.tolist() == [[1, 2], [2, 1], [2, 1]]
    assert out["v"].tolist() == [20, 10, 30]
