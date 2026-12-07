# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""Stage R1 native dictionary lanes: dict_len_lut over the body offsets
(code-point semantics) and proven-sorted bisect dict_lookup over the body.
List carriers remain the fallback everywhere (no cache, no new contract).
"""
import numpy as np
import pyarrow as pa
import pytest

import numfast as nf


def _enc(vals):
    kernel = nf.get_kernel()
    return kernel.alias["dict_encode_arrow"](
        pa.array(vals, type=pa.string()), materialize_values=False)


@pytest.mark.fast
def test_len_lut_body_matches_list_codepoint_semantics():
    kernel = nf.get_kernel()
    vals = ["", "a", "é", "\U0001F600", "hello", "éé", "x́", "ascii"]
    enc = _enc(vals)
    body = enc["dictionary"]
    by_list = kernel.alias["dict_len_lut"](sorted(vals))
    by_body = kernel.alias["dict_len_lut"](body)
    by_enc = kernel.alias["dict_len_lut"](enc)
    assert np.array_equal(by_body, by_list)
    assert np.array_equal(by_enc, by_list)
    exp = np.array([len(s) for s in sorted(vals)], dtype=np.int32)
    assert np.array_equal(by_body, exp)  # code points, NOT utf-8 bytes
    # byte lengths would differ for every multibyte entry above
    assert not np.array_equal(
        by_body, np.diff(body.offsets).astype(np.int32))


@pytest.mark.fast
def test_len_lut_empty_and_all_ascii():
    kernel = nf.get_kernel()
    enc0 = _enc([])
    assert kernel.alias["dict_len_lut"](enc0["dictionary"]).tolist() == []
    assert kernel.alias["dict_len_lut"](enc0).tolist() == []
    enc = _enc(["bb", "a", "ccc"])
    assert kernel.alias["dict_len_lut"](enc).tolist() == [1, 2, 3]


@pytest.mark.fast
def test_len_lut_with_tiny_block_budget_oversized_entries():
    """Block-boundary path: budget smaller than single entries + holes."""
    from Storage.Dictionary._lib import domain as _dom

    kernel = nf.get_kernel()
    vals = ["", "ééé", "a", "\U0001F600\U0001F600", "", "final"]
    enc = _enc(vals)
    body = enc["dictionary"]
    expected = np.array([len(s) for s in sorted(set(vals))], dtype=np.int32)
    old = _dom._LEN_LANE_BUDGET
    try:
        _dom._LEN_LANE_BUDGET = 4
        got = kernel.alias["dict_len_lut"](body)
    finally:
        _dom._LEN_LANE_BUDGET = old
    assert np.array_equal(got, expected)


@pytest.mark.fast
def test_lookup_bisect_via_proven_sorted_envelope():
    kernel = nf.get_kernel()
    vals = ["banana", "apple", "cherry", "apple", "é"]
    enc = _enc(vals)  # sorted-unique envelope: metadata sorted=True
    body = enc["dictionary"]
    uniq_sorted = sorted(set(vals))
    for key in uniq_sorted + ["absent", "", "app"]:
        expected = uniq_sorted.index(key) if key in uniq_sorted else None
        assert kernel.alias["dict_lookup"](enc, key) == expected
        assert kernel.alias["dict_lookup"](body, key) == expected
        assert kernel.alias["dict_lookup"](uniq_sorted, key) == expected
    # equal-codes delegates to lookup
    assert kernel.alias["dict_equal_codes"](enc, "banana").tolist() == [
        uniq_sorted.index("banana")]


@pytest.mark.fast
def test_lookup_unsorted_carriers_keep_first_occurrence():
    kernel = nf.get_kernel()
    dup = ["b", "a", "b", "a"]
    assert kernel.alias["dict_lookup"](dup, "b") == 0
    assert kernel.alias["dict_lookup"](dup, "a") == 1
    assert kernel.alias["dict_lookup"](dup, "zzz") is None
    # unsorted body-dict carrier: no sortedness proof -> verbatim lane
    data = b"banana"
    offsets = np.array([0, 1, 3, 4, 6], dtype=np.int32)  # b, an, a, na -- arbitrary slices
    carrier = {"utf8_data": data, "offsets": offsets, "dtype": "text"}
    assert kernel.alias["dict_lookup"](carrier, "an") == 1
    assert kernel.alias["dict_lookup"](carrier, "na") == 3


@pytest.mark.fast
def test_lookup_first_seen_envelope_falls_back_without_bisect():
    kernel = nf.get_kernel()
    vals = ["banana", "apple", "cherry"]
    enc_fs = kernel.alias["dict_encode_arrow"](
        pa.array(vals, type=pa.string()), order="first_seen",
        materialize_values=False)
    assert enc_fs["metadata"]["sorted"] is False
    # first-seen order is NOT sorted: lookup must still answer correctly
    assert kernel.alias["dict_lookup"](enc_fs, "apple") == 1
    assert kernel.alias["dict_lookup"](enc_fs, "banana") == 0
    assert kernel.alias["dict_lookup"](enc_fs, "zzz") is None


@pytest.mark.fast
def test_regex_replace_body_lane_matches_list_lane():
    """R4: chunked body decode == list lane, incl. unicode/flags/errors."""
    kernel = nf.get_kernel()
    a = kernel.alias
    vals = ["google.com", "x", "Éclair", "", "googler", "éclair"]
    enc = a["dict_encode_arrow"](
        pa.array(vals, type=pa.string()), materialize_values=False)
    body = enc["dictionary"]
    codes = enc["codes"]
    for pattern, repl in (("google", "g00gle"), ("(?i)éclair", "E"),
                          ("^$", "EMPTY"), (r"(\w+)@(\w+)", r"\2@\1")):
        ref = a["regex_replace_dict"](codes, sorted(set(vals)),
                                     enc["validity"], pattern, repl)
        got_body = a["regex_replace_dict"](codes, body, enc["validity"],
                                           pattern, repl)
        got_enc = a["regex_replace_dict"](codes, enc, enc["validity"],
                                          pattern, repl)
        assert got_body["values"] == ref["values"]
        assert got_enc["values"] == ref["values"]
        assert np.array_equal(np.asarray(got_body["codes"]),
                              np.asarray(ref["codes"]))
        assert got_body["arrow"] is not None and \
            got_body["arrow"].equals(ref["arrow"])
    # explicit errors preserved on the body lane
    with pytest.raises((ValueError, TypeError)):
        a["regex_replace_dict"](codes, body, enc["validity"], "(", "x")
    with pytest.raises((ValueError, TypeError)):
        a["regex_replace_dict"](codes, body, enc["validity"], "a", r"\9")
    # empty dictionary
    enc0 = a["dict_encode_arrow"](pa.array([], type=pa.string()),
                                  materialize_values=False)
    out0 = a["regex_replace_dict"](enc0["codes"], enc0["dictionary"],
                                   enc0["validity"], "a", "b")
    assert out0["metadata"]["d"] == 0 and len(out0["codes"]) == 0


@pytest.mark.fast
def test_lookup_key_type_and_surrogate_semantics():
    kernel = nf.get_kernel()
    enc = _enc(["apple", "banana"])
    with pytest.raises((ValueError, TypeError)):
        kernel.alias["dict_lookup"](enc, 3)
    # lone surrogate cannot match any valid UTF-8 entry -> None, no raise
    assert kernel.alias["dict_lookup"](enc, "\ud800x") is None
    assert kernel.alias["dict_lookup"](["apple"], "\ud800x") is None
