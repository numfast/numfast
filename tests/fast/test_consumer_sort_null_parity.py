# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""`sort()` on a NULL key agrees with pandas -- the false refusal, removed.

GATE_semantics.md §9 asserted that `ir_sort` puts a NULL key FIRST, on the
strength of one rendered order `[1, 2, 3, 0]`. That order is the NULL-LAST
order: the snapshot's own evidence refutes its own conclusion. The consumer
facade believed §9 and shipped `_refuse_null_sort_key`, a refusal whose stated
premise was false.

Measured (2026-10-04, this file):

* The CPU driver partitions the permutation by validity --
  `perm[:n_valid]` then `perm[n_valid:]` (`Drivers/CPU/_lib/cpu.py:1228-1229`),
  and its own docstring says "Invalid rows (valid_mask False) go last in input
  order, always" (`:1185`).
* The GPU driver concatenates the same two index sets
  (`Drivers/GPU/_lib/gpu.py:3149`).
* That is pandas `sort_values(na_position="last", kind="stable")`, and the
  facade matches it row for row on every fixture below, in both directions,
  on the key column AND every payload column, with NULL-ness preserved.

So the guard was a FALSE REFUSAL and is deleted. The `group()` NULL-key guard
STAYS: `ir_groupby*` compacts NULL keys away (`cpu.py:3325`), so a NULL group
is an ABSENT value -- a different defect, pinned by
`test_group_refuses_null_key_loudly` in `test_consumer_surface.py`.

The GPU driver's own limits are unchanged and are NOT a parity failure: it
refuses a sort whose VALID row count is not a power of two, and it refuses
int64 and float64 keys. Those cases are pinned in `test_ops_gpu_sort.py`.
"""

import numpy as np
import pandas as pd
import pytest

# (fixture name, key column, frame). Every frame has exactly one nullable
# column unless the name says otherwise.
_FIXTURES = [
    ("i64_null_mid", "k", pd.DataFrame(
        {"k": pd.array([1, 2, None, 1, 3], dtype="Int64"),
         "v": np.array([10.0, 20.0, 30.0, 40.0, 50.0])})),
    ("f64_null_mid", "k", pd.DataFrame(
        {"k": pd.array([1.5, 2.5, None, 1.5, 3.5], dtype="Float64"),
         "v": np.array([10.0, 20.0, 30.0, 40.0, 50.0])})),
    ("f64_with_text_sidecar", "k", pd.DataFrame(
        {"k": pd.array([1.0, 2.0, None, 1.0, 3.0], dtype="Float64"),
         "tag": pd.array(["x", "y", None, "y", "z"], dtype="string")})),
    ("nullable_text", "k", pd.DataFrame(
        {"k": pd.array(["b", "a", None, "a", "c"], dtype="string"),
         "v": np.array([1.0, 2.0, 3.0, 4.0, 5.0])})),
    ("all_null_i64", "k", pd.DataFrame(
        {"k": pd.array([None, None, None], dtype="Int64"),
         "v": np.array([1.0, 2.0, 3.0])})),
    ("all_null_text", "k", pd.DataFrame(
        {"k": pd.array([None, None], dtype="string"),
         "v": np.array([1.0, 2.0])})),
    ("null_free_i32", "k", pd.DataFrame(
        {"k": np.array([3, 1, 2, 1, 0], np.int32),
         "v": np.array([1.0, 2.0, 3.0, 4.0, 5.0])})),
    ("null_free_f64", "k", pd.DataFrame(
        {"k": np.array([3.0, 1.0, 2.0], np.float64),
         "v": np.array([1.0, 2.0, 3.0])})),
    ("null_extremes", "k", pd.DataFrame(
        {"k": pd.array([None, 5, 1, None, -3, 0], dtype="Int64"),
         "v": np.arange(6, dtype=np.float64)})),
    ("null_among_negatives", "k", pd.DataFrame(
        {"k": pd.array([-1, None, -5, 0, None], dtype="Int64"),
         "v": np.arange(5, dtype=np.float64)})),
    ("null_next_to_a_real_zero", "k", pd.DataFrame(
        {"k": pd.array([0, None, 0, 1], dtype="Int64"),
         "v": np.arange(4, dtype=np.float64)})),
    ("two_nulls_same_value", "k", pd.DataFrame(
        {"k": pd.array([2, None, 1, None], dtype="Int64"),
         "v": np.arange(4, dtype=np.float64)})),
    ("null_in_second_key", "b", pd.DataFrame(
        {"a": np.array([1, 1, 1, 2, 2], np.int32),
         "b": pd.array([9.0, None, 2.0, None, 1.0], dtype="Float64")})),
]


def _pandas_shaped(series):
    """A numfast Series as pandas would show it: NA folded into None."""
    raw = series.to_numpy().tolist()
    validity = series.validity
    out = []
    for i, v in enumerate(raw):
        if validity is not None and not bool(validity[i]):
            out.append(None)
        elif isinstance(v, str):
            out.append(v)
        else:
            out.append(v.item() if hasattr(v, "item") else v)
    return out


@pytest.mark.fast
@pytest.mark.parametrize("name,key,frame", _FIXTURES,
                         ids=[f[0] for f in _FIXTURES])
@pytest.mark.parametrize("desc", [False, True], ids=["asc", "desc"])
def test_sort_null_key_matches_the_pandas_oracle(name, key, frame, desc):
    """Every column of the sorted result equals pandas, NA -> None included.

    The reference permutation is pandas' OWN index order, so the payload
    column is checked through the same perm the key column chose.
    """
    import numfast as nf
    out = nf.from_pandas(frame).query().sort(key, desc=desc).compile()
    order = frame[key].sort_values(ascending=not desc, kind="stable").index
    ref = frame.iloc[list(order)]
    for col in frame.columns:
        want = [None if pd.isna(v) else (v.item() if hasattr(v, "item") else v)
                for v in ref[col].tolist()]
        assert _pandas_shaped(out.column(col)) == want, f"{name}/{col}"


@pytest.mark.fast
def test_sort_puts_null_rows_last_in_both_directions():
    """The one-line statement the false guard contradicted."""
    import numfast as nf
    frame = pd.DataFrame({"k": pd.array([2, None, 1, None], dtype="Int64")})
    t = nf.from_pandas(frame)
    asc = t.query().sort("k").compile().column("k").to_numpy().tolist()
    assert asc[:2] == [1, 2] and not asc[2] and not asc[3], asc
    desc = t.query().sort("k", desc=True).compile().column("k").to_numpy().tolist()
    assert desc[:2] == [2, 1] and not desc[2] and not desc[3], desc


@pytest.mark.fast
def test_raw_ir_sort_perm_puts_nulls_last_on_cpu_and_gpu():
    """`ir_sort` itself, both drivers, against pandas' permutation.

    The GPU driver refuses a sort whose valid row count is not a power of two,
    so the fixture sizes are chosen to keep the GPU in play: 4 valid rows out
    of 8 (half NULL) and 8 valid rows out of 16 (half NULL).
    """
    import numfast as nf
    a = nf.get_kernel().alias
    cases = [
        ("i32_8_4null", np.array([3, 1, 3, 1, 9, 0, 2, 2], np.int32),
         np.array([1, 1, 1, 1, 0, 0, 0, 0], bool)),
        ("i32_16_8null", np.array([0, 3, 1, 4, 0, 3, 1, 4, 2, 5, 2, 5,
                                   1, 0, 4, 2], np.int32),
         (np.arange(16) % 2 == 0)),
        ("f32_8_4null", np.array([1.5, -2.0, 0.0, 3.25, 7.5, 7.5, -9.0, 0.5],
                                 np.float32),
         np.array([1, 1, 1, 0, 1, 0, 0, 0], bool)),
    ]
    for name, values, validity in cases:
        nullable = [v if validity[i] else None
                    for i, v in enumerate(values.tolist())]
        dt = "Int64" if values.dtype.kind == "i" else "Float64"
        ref_series = pd.Series(pd.array(nullable, dtype=dt))
        for desc in (False, True):
            jobs = [a["ir_series"]("k", values, str(values.dtype),
                                   np.asarray(validity, dtype=bool)),
                    a["ir_sort"]("p", "k", descending=desc)]
            nodes = a["compile"](jobs)["nodes"]
            cpu = np.asarray(a["cpu_execute"](nodes)["p"]).tolist()
            gpu = np.asarray(a["gpu_execute"](nodes)["p"]).tolist()
            ref = [int(i) for i in ref_series.sort_values(
                ascending=not desc, kind="stable").index]
            assert cpu == ref, f"{name} asc={not desc} cpu={cpu} pandas={ref}"
            assert gpu == ref, f"{name} asc={not desc} gpu={gpu} pandas={ref}"


@pytest.mark.fast
def test_group_null_key_still_refuses():
    """The SIBLING guard is justified and stays: a NULL group is an ABSENT
    value (`cpu.py:3325` drops NULL keys), which the consumer cannot tell
    apart from the answer. Kept here so the sort deletion is visibly scoped."""
    import numfast as nf
    frame = pd.DataFrame({"k": pd.array([1, None, 1], dtype="Int64"),
                          "v": [1.0, 2.0, 3.0]})
    with pytest.raises(ValueError, match="key column 'k' has 1 NULL rows"):
        nf.from_pandas(frame).query().group("k", {"v": ("sum",)}).compile()


# --- S13: multi-key sort --------------------------------------------------
#
# The pinned semantics (owner, 2026-12-16): lexicographic by the given key
# order, a row with NULL in AT LEAST ONE key moves to the end preserving its
# input order, stable among fully valid rows on all-key ties, per-key direction
# at the IR, TEXT by the string VALUE. pandas with na_position="last" is the
# independent oracle for the facade (one desc flag for all keys).

_MULTI_FRAMES = [
    ("two_int_keys", ["a", "b"], pd.DataFrame({
        "a": np.array([2, 1, 2, 1, 2, 1], np.int32),
        "b": np.array([1, 2, 0, 1, 1, 2], np.int32),
        "v": np.arange(6, dtype=np.float64)})),
    ("int_and_text", ["a", "t"], pd.DataFrame({
        "a": np.array([1, 1, 2, 2, 1], np.int32),
        "t": pd.array(["b", "a", "c", "a", "b"], dtype="string"),
        "v": np.arange(5, dtype=np.float64)})),
    ("full_ties", ["a", "b"], pd.DataFrame({
        "a": np.array([1, 1, 1, 2, 2], np.int32),
        "b": np.array([1, 1, 1, 1, 1], np.int32),
        "v": np.arange(5, dtype=np.float64)})),
]


@pytest.mark.fast
@pytest.mark.parametrize("name,keys,frame", _MULTI_FRAMES,
                         ids=[f[0] for f in _MULTI_FRAMES])
@pytest.mark.parametrize("desc", [False, True], ids=["asc", "desc"])
def test_multi_key_sort_matches_pandas(name, keys, frame, desc):
    import numfast as nf
    out = nf.from_pandas(frame).query().sort(*keys, desc=desc).compile()
    ref = frame.sort_values(keys, ascending=not desc, na_position="last",
                            kind="stable")
    for col in frame.columns:
        want = [None if pd.isna(v) else (v.item() if hasattr(v, "item") else v)
                for v in ref[col].tolist()]
        assert _pandas_shaped(out.column(col)) == want, f"{name}/{col}"


@pytest.mark.fast
@pytest.mark.parametrize("desc", [False, True], ids=["asc", "desc"])
def test_multi_key_sort_null_rows_go_last_in_input_order(desc):
    """A row NULL in ANY key is unsortable and stays in input order at the end.

    This is the owner-pinned rule, NOT pandas' per-pass NULL placement: pandas
    would interleave row 2 (b NULL, a 1) among the a=1 rows, the engine does
    not. Rows 0/3 are fully valid ties, rows 1/2/4 are invalid (1, 2, 4).
    """
    import numfast as nf
    frame = pd.DataFrame({
        "a": pd.array([2, None, 1, 2, None, 1], dtype="Int64"),
        "b": pd.array([1, 2, None, 1, None, 0], dtype="Int64"),
        "v": np.arange(6, dtype=np.float64)})
    out = nf.from_pandas(frame).query().sort("a", "b", desc=desc).compile()
    want = [0.0, 3.0, 5.0, 1.0, 2.0, 4.0] if desc else [5.0, 0.0, 3.0, 1.0, 2.0, 4.0]
    assert out.column("v").to_numpy().tolist() == want


@pytest.mark.fast
def test_multi_key_sort_named_errors():
    import numfast as nf
    t = nf.from_pandas(pd.DataFrame({"a": np.array([1], np.int32)}))
    with pytest.raises(ValueError, match="sort needs >=1 key column"):
        t.query().sort()
    with pytest.raises(ValueError, match="no column 'zzz'"):
        t.query().sort("zzz")
    with pytest.raises(ValueError, match="one desc flag"):
        t.query().sort("a", desc=[True, False])


@pytest.mark.fast
def test_multi_key_sort_duplicate_key_is_a_no_op_pass():
    """`sort("a", "a")` is pinned ALLOWED: the second pass is a stable no-op."""
    import numfast as nf
    frame = pd.DataFrame({"a": np.array([2, 1, 2, 1], np.int32),
                          "v": np.arange(4.0)})
    once = nf.from_pandas(frame).query().sort("a").compile()
    twice = nf.from_pandas(frame).query().sort("a", "a").compile()
    assert twice.column("v").to_numpy().tolist() == \
        once.column("v").to_numpy().tolist() == [1.0, 3.0, 0.0, 2.0]


@pytest.mark.fast
def test_multi_key_sort_text_order_does_not_depend_on_dictionary_history():
    """Same strings, different dictionaries: the row order is identical."""
    import numfast as nf
    codes_a = np.array([0, 1, 2, 0, 2, 1], np.int32)
    codes_b = np.array([1, 2, 0, 1, 0, 2], np.int32)  # same strings, other codes
    v = np.arange(6, dtype=np.float64)
    dict_a = ["b", "a", "c"]
    dict_b = ["c", "b", "a"]

    def run(codes, dictionary):
        kernel = nf.get_kernel()
        series = nf.Series(kernel, "t", codes, "text",
                           sidecar={"values": list(dictionary)})
        tbl = nf.Table(kernel, {"t": series, "v": nf.from_numpy(v, name="v")})
        return nf.app().query(tbl).sort("t").compile()

    a, b = run(codes_a, dict_a), run(codes_b, dict_b)
    # t = b,a,c,b,c,a -> sorted a,a,b,b,c,c carries v = 1,5,0,3,2,4
    assert a.column("v").to_numpy().tolist() == \
        b.column("v").to_numpy().tolist() == [1.0, 5.0, 0.0, 3.0, 2.0, 4.0]
    assert a.column("t").to_numpy().tolist() == \
        ["a", "a", "b", "b", "c", "c"]


@pytest.mark.fast
def test_ir_sort_descending_is_strictly_bool():
    """The reference validation the TS irSort/validateIR must match exactly."""
    import numfast as nf
    a = nf.get_kernel().alias
    with pytest.raises(ValueError, match="descending must be bool"):
        a["ir_sort"]("p", "k", "k", descending=[True, 1])
    with pytest.raises(ValueError, match="descending must be bool"):
        a["ir_sort"]("p", "k", descending="yes")
    node = a["ir_sort"]("p", "k", descending=[True])
    assert node["params"]["descending"] == [True]


@pytest.mark.fast
def test_text_sort_null_rows_with_out_of_range_codes_never_index_the_dictionary():
    """A NULL row's code is a placeholder: it must not participate at all.

    Codes [1, 7, 0, -1, 2] with validity [1, 0, 1, 0, 1] over the UNSORTED
    dictionary ["b", "a", "c"]: the valid rows are a, b, c and the NULL rows
    keep their input order at the end. The old rank remap silently wrapped
    -1 to the last entry (and 7 would have been an IndexError).
    """
    import numfast as nf
    kernel = nf.get_kernel()
    series = nf.Series(kernel, "t", np.array([1, 7, 0, -1, 2], np.int32),
                       "text", validity=np.array([1, 0, 1, 0, 1], bool),
                       sidecar={"values": ["b", "a", "c"]})
    payload = nf.from_numpy(np.arange(5, dtype=np.float64), name="v")
    tbl = nf.Table(kernel, {"t": series, "v": payload})
    out = nf.app().query(tbl).sort("t").compile()
    assert out.column("v").to_numpy().tolist() == [0.0, 2.0, 4.0, 1.0, 3.0]


@pytest.mark.fast
def test_text_valid_row_with_an_invalid_code_is_a_named_error():
    """A VALID text row must carry code in [0, d): named error, never a wrap.

    The facade checks codes when it adopts a resident dictionary column
    (`_source_col`), so the named refusal comes from dictionary_decode before
    any sort node is built; the IR sort node itself carries no dictionary.
    """
    import numfast as nf
    kernel = nf.get_kernel()
    series = nf.Series(kernel, "t", np.array([0, 5], np.int32), "text",
                       sidecar={"values": ["b", "a"]})
    tbl = nf.Table(kernel, {"t": series})
    with pytest.raises(ValueError, match="code 5 out of range"):
        nf.app().query(tbl).sort("t")
