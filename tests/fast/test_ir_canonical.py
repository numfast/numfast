# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""Cross-language IR contract: Python's canonical IR equals the golden.

The TS runtime (`numfast-native/ts-relational`) builds the SAME fixture
programs with its own constructors and must produce the same canonical form.
The golden is checked in; regenerate it deliberately with
``NUMFAST_REGENERATE=1`` and review the diff like code.
"""
import json
import os
from pathlib import Path

import numpy as np
import pytest

from Semantic.IR._lib import nodes as N
from Semantic.IR._lib.canonical import canonical_ir

GOLDEN = (Path(__file__).resolve().parents[2] / "numfast-native" / "ts-relational"
          / "test" / "fixtures" / "canonical_ir.json")


def fixtures():
    """The shared fixture programs, one IR node list per id."""
    out = {}
    out["map_scalar"] = [
        N.ir_series("s", np.array([1, 2, 3], np.int32), "int32"),
        N.ir_map("m", "s", "add", 10),
    ]
    out["scan_chain"] = [
        N.ir_series("s", np.array([3, -1, 7, 2], np.int32), "int32",
                    validity=np.array([1, 0, 1, 1], np.uint8)),
        N.ir_cumsum("c", "s"),
        N.ir_shift("sh", "c", 1),
    ]
    out["rolling_chain"] = [
        N.ir_series("s", np.array([1.5, -2.5, 0.0], np.float64), "float64"),
        N.ir_compare("p", "s", 0.0, ">"),
        N.ir_filter("f", "s", "p"),
        N.ir_rolling_agg("r", "f", 0, 2, 1),
    ]
    out["map_array_where"] = [
        N.ir_series("a", np.array([1, 2, 3], np.int32), "int32"),
        N.ir_series("b", np.array([10, 20, 30], np.int32), "int32"),
        N.ir_map("m", "a", "mul", "b"),
        N.ir_compare("p", "m", 25, ">="),
        N.ir_where("w", "p", "m", "a"),
    ]
    # S11: the five text ops ride params.values (null = NULL) and a scalar
    # needle; unique_inverse is the one-input IR case behind nf.unique.
    text_vals = ["abc", "héllo", None]
    out["text_ops"] = [
        N.ir_text_length("l", text_vals),
        N.ir_text_contains("c", text_vals, "é"),
        N.ir_text_startswith("s", text_vals, "a"),
        N.ir_text_endswith("e", text_vals, "o"),
        N.ir_text_equals("q", text_vals, "abc"),
    ]
    out["unique_chain"] = [
        N.ir_series("k", np.array([3, 1, 3], np.int32), "int32"),
        N.ir_unique_inverse("u", "k"),
    ]
    # S12: dictionary membership is one node over int32 codes - O(K) params
    # {d, ranks}, never the dictionary and never the N values.
    out["isin_chain"] = [
        N.ir_series("s", np.array([1, 0, 2, 1], np.int32), "int32",
                    validity=np.array([1, 0, 1, 1], np.uint8)),
        N.ir_isin("o", "s", 3, [0, 2]),
    ]
    # S13: validity as a value - one node, and its output has no sidecar.
    out["is_null_chain"] = [
        N.ir_series("s", np.array([1, 0, 2], np.int32), "int32",
                    validity=np.array([1, 0, 1], np.uint8)),
        N.ir_is_null("m", "s"),
    ]
    # S14 Block 3: a timestamp is an int64 lane with a calendar meaning; the
    # extraction node carries the component, never a unit (one unit, v1).
    out["datetime_extract_chain"] = [
        N.ir_series("ts", np.array([0, -1, 951782400000000], np.int64),
                    "timestamp", validity=np.array([1, 1, 0], np.uint8)),
        N.ir_datetime_extract("y", "ts", "year"),
        N.ir_datetime_extract("d", "ts", "day"),
    ]
    return out


@pytest.mark.fast
def test_python_canonical_ir_equals_the_cross_language_golden():
    got = {k: canonical_ir(v) for k, v in fixtures().items()}
    if os.environ.get("NUMFAST_REGENERATE") == "1":
        GOLDEN.parent.mkdir(parents=True, exist_ok=True)
        GOLDEN.write_text(json.dumps(got, indent=1, sort_keys=True) + "\n",
                          encoding="utf-8")
        pytest.skip("golden regenerated; review the diff and re-run")
    assert GOLDEN.is_file(), (
        f"missing {GOLDEN}: the TS runtime owns the same contract file")
    want = json.loads(GOLDEN.read_text(encoding="utf-8"))
    for fid in sorted(set(got) | set(want)):
        assert fid in want, f"fixture {fid} missing from the golden"
        assert fid in got, f"golden has {fid}, Python fixtures do not"
        assert got[fid] == want[fid], fid
