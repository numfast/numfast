# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""S12: `isin` as one IR node over dictionary codes.

Semantics matrix (S12_ISIN_CONTRACT.md §5.4): dtype refusals, NULL 3VL,
empty shapes, duplicate/order CSE, boundaries, row space, exact strings and
the named errors. The executor proof pins the two reused ABI symbols
(nf_gather_u8 for the LUT gather, nf_mask_and for the validity gate): no new
export is added.
"""
import numpy as np
import pandas as pd
import pytest


def _text_table(*values):
    import numfast as nf
    return nf.from_pandas(pd.DataFrame(
        {"t": pd.array(list(values), dtype="string")}))


def _data(series):
    """Raw buffer of a bool Series (validity is a separate assert)."""
    return np.asarray(series.to_masked().data).tolist()


def _valid(series):
    return (None if series.validity is None
            else np.asarray(series.validity).tolist())


@pytest.mark.fast
def test_isin_matches_a_python_set_oracle():
    import numfast as nf
    q = nf.app()
    t = _text_table("a", "b", None, "c", "ab", "")
    values = ["a", "b", None, "c", "ab", ""]
    for needles in (["a"], ["a", "c"], ["zzz"], ["", "ab"], ["ab", "a", "a"]):
        got = t.query().derive("m", q.c("t").isin(needles)).compile().column("m")
        want = [1 if v is not None and v in set(needles) else 0 for v in values]
        assert _data(got) == want, needles


@pytest.mark.fast
def test_isin_null_is_unknown_never_a_match():
    """NULL -> data 0 + validity 0: filter drops it, not_ keeps it UNKNOWN."""
    import numfast as nf
    q = nf.app()
    t = _text_table("a", None, "b")
    m = t.query().derive("m", q.c("t").isin(["a"])).compile().column("m")
    assert _data(m) == [1, 0, 0]
    assert _valid(m) == [True, False, True]
    kept = t.query().filter(q.c("t").isin(["a"])).compile()
    assert kept.column("t").to_numpy().tolist() == ["a"]
    neg = t.query().derive("m", q.c("t").isin(["a"]).not_()).compile().column("m")
    # NOT(UNKNOWN) stays UNKNOWN: data may be anything, validity is 0
    assert _valid(neg) == [True, False, True]
    assert _data(neg)[0] == 0 and _data(neg)[2] == 1


@pytest.mark.fast
def test_isin_kleene_combination_and_where():
    import numfast as nf
    q = nf.app()
    t = nf.from_pandas(pd.DataFrame({
        "t": pd.array(["a", None, "b"], dtype="string"),
        "v": [10, 20, 30]}))
    both = t.query().derive(
        "m", q.c("t").isin(["a"]).and_(q.c("t").isin(["a", "b"]))
    ).compile().column("m")
    # NULL row: UNKNOWN AND UNKNOWN = UNKNOWN
    assert _valid(both) == [True, False, True]
    # where: an UNKNOWN condition takes the else branch
    picked = t.query().derive(
        "w", q.c("v").where(q.c("t").isin(["a"]), -1)
    ).compile().column("w")
    assert picked.to_numpy().tolist() == [10, -1, -1]


@pytest.mark.fast
def test_isin_empty_shapes():
    """N = 0, D = 0 (all NULL) and an empty rank set are all defined."""
    import numfast as nf
    q = nf.app()
    empty = _text_table()
    assert empty.query().derive("m", q.c("t").isin(["a"])).compile() \
        .column("m").to_numpy().tolist() == []
    # D = 0: an all-NULL text column, no code can be a member
    t = nf.from_pandas(pd.DataFrame({"t": pd.array([None, None], dtype="string")}))
    m = t.query().derive("m", q.c("t").isin(["a"])).compile().column("m")
    assert _data(m) == [0, 0] and _valid(m) == [False, False]
    # K = 0 at the IR node: total, all-false with the input validity
    a = nf.get_kernel().alias
    jobs = [a["ir_series"]("s", np.array([1, 2, 0], np.int32), "int32",
                           np.array([1, 0, 1], np.uint8)),
            a["ir_isin"]("o", "s", 3, [])]
    bufs = a["cpu_execute"](a["compile"](jobs)["nodes"])
    assert bufs["o"].tolist() == [False, False, False]
    assert bufs["o#validity"].tolist() == [True, False, True]


@pytest.mark.fast
def test_isin_d0_contract_all_invalid_keeps_nulls_and_valid_code_is_named():
    """D = 0: an empty dictionary is legal, and a VALID code is a named error.

    Owner decision: with no valid row the mask is all-false and carries the
    input NULL-validity; a VALID row carrying a code is an internal contract
    violation (a valid code would have to be in [0, 0)) - never a silent
    all-false and never an index into a zero-length LUT.
    """
    import numfast as nf
    a = nf.get_kernel().alias
    jobs = [a["ir_series"]("s", np.array([0, 0], np.int32), "int32",
                           np.array([0, 0], np.uint8)),
            a["ir_isin"]("o", "s", 0, [])]
    bufs = a["cpu_execute"](a["compile"](jobs)["nodes"])
    assert bufs["o"].tolist() == [False, False]
    assert bufs["o#validity"].tolist() == [False, False]
    # A VALID row cannot carry a code into an empty dictionary. Both the
    # explicit-validity and the no-sidecar (every row valid) shapes raise the
    # same named error instead of answering all-false.
    for validity in (np.array([1, 0], np.uint8), None):
        args = () if validity is None else (validity,)
        jobs = [a["ir_series"]("s", np.array([0, 0], np.int32), "int32", *args),
                a["ir_isin"]("o", "s", 0, [])]
        with pytest.raises(
                ValueError,
                match=r"code 0 is outside the dictionary \(d=0\)"):
            a["cpu_execute"](a["compile"](jobs)["nodes"])


@pytest.mark.fast
def test_isin_boundaries_code_0_and_d_minus_1():
    import numfast as nf
    q = nf.app()
    t = _text_table("a", "b", "c")
    m = t.query().derive("m", q.c("t").isin(["a", "c"])).compile().column("m")
    assert _data(m) == [1, 0, 1]  # code 0 and code D-1
    one = _text_table("only")
    assert _data(one.query().derive("m", q.c("t").isin(["only"]))
                 .compile().column("m")) == [1]
    assert _data(one.query().derive("m", q.c("t").isin(["other"]))
                 .compile().column("m")) == [0]


@pytest.mark.fast
def test_isin_duplicates_and_order_are_one_node():
    """['b','a','a'] and ['a','b'] are the SAME expression (memo/CSE)."""
    import numfast as nf
    q = nf.app()
    t = _text_table("a", "b")
    one = [j for j in t.query().derive("x", q.c("t").isin(["b", "a", "a"])).jobs()
           if j["op"] == "isin"]
    two = [j for j in t.query().derive("x", q.c("t").isin(["a", "b"])).jobs()
           if j["op"] == "isin"]
    assert one == two and len(one) == 1
    assert one[0]["params"] == {"d": 2, "ranks": [0, 1]}
    # every iterable form is consumed once at bind: tuple, set, generator
    for form in (("b", "a"), {"b", "a"}, frozenset({"a", "b"}),
                 (v for v in ["b", "a"])):
        got = [j for j in t.query().derive("x", q.c("t").isin(form)).jobs()
               if j["op"] == "isin"]
        assert got == one, form


@pytest.mark.fast
def test_isin_exact_strings_unicode_and_nul():
    """Point membership on exact code points: no folding, no normalization."""
    import numfast as nf
    q = nf.app()
    t = _text_table("😀", "e\u0301", "é", "", "a\x00b", "a")
    comb = t.query().derive("m", q.c("t").isin(["e\u0301"])).compile()
    assert _data(comb.column("m")) == [0, 1, 0, 0, 0, 0]  # no normalization
    pre = t.query().derive("m", q.c("t").isin(["é"])).compile()
    assert _data(pre.column("m")) == [0, 0, 1, 0, 0, 0]
    emoji = t.query().derive("m", q.c("t").isin(["😀"])).compile()
    assert _data(emoji.column("m")) == [1, 0, 0, 0, 0, 0]
    empty = t.query().derive("m", q.c("t").isin([""])).compile()
    assert _data(empty.column("m")) == [0, 0, 0, 1, 0, 0]
    nul = t.query().derive("m", q.c("t").isin(["a\x00b"])).compile()
    assert _data(nul.column("m")) == [0, 0, 0, 0, 1, 0]
    longer = t.query().derive("m", q.c("t").isin(["😀😀"])).compile()
    assert _data(longer.column("m")) == [0, 0, 0, 0, 0, 0]


@pytest.mark.fast
def test_isin_after_filter_sort_limit_and_on_the_mask():
    """The codes-based node works in every row space (S12 owner decision 6)."""
    import numfast as nf
    q = nf.app()
    t = _text_table("b", "a", None, "c", "ab")
    ch = (t.query()
          .filter(q.c("t") != "zzz")  # drops the NULL row (UNKNOWN)
          .sort("t").limit(3)
          .derive("m", q.c("t").isin(["a", "ab", "zzz"])))
    out = ch.compile()
    assert out.column("t").to_numpy().tolist() == ["a", "ab", "b"]
    m = out.column("m")
    assert _data(m) == [1, 1, 0] and _valid(m) == [True, True, True]
    # the mask itself is sortable/gatherable as a bool column
    m2 = ch.sort("m", desc=True).compile().column("m")
    assert _data(m2) == [1, 1, 0]


@pytest.mark.fast
def test_isin_rank_resolution_never_mixes_dictionaries():
    """Two text columns with DIFFERENT dictionaries, one node each."""
    import numfast as nf
    kernel = nf.get_kernel()
    q = nf.app()
    a = nf.Series(kernel, "a", np.array([0, 1], np.int32), "text",
                  sidecar={"values": ["x", "y"]})
    b = nf.Series(kernel, "b", np.array([0, 1], np.int32), "text",
                  sidecar={"values": ["y", "x"]})
    t = nf.Table(kernel, {"a": a, "b": b})
    out = t.query().derive(
        "ma", q.c("a").isin(["x"])).derive(
        "mb", q.c("b").isin(["x"])).compile()
    assert _data(out.column("ma")) == [1, 0]
    assert _data(out.column("mb")) == [0, 1]


@pytest.mark.fast
def test_isin_uses_only_the_existing_gather_u8_and_mask_and(monkeypatch):
    """Symbol proof: one nf_gather_u8 (LUT) + one nf_mask_and (gate).

    No new ABI export is added: the node reuses the two kernels the contract
    names. The spies wrap the driver's own module references.
    """
    import numfast as nf
    q = nf.app()
    a = nf.get_kernel().alias
    g = a["cpu_execute"].__globals__["_cpu_execute_impl"].__globals__
    calls = []
    real_gather, real_mask = g["_native_gather"], g["_native_mask_and"]

    def spy_gather(*args):
        calls.append("gather")
        return real_gather(*args)

    def spy_mask(*args):
        calls.append("mask_and")
        return real_mask(*args)

    monkeypatch.setitem(g, "_native_gather", spy_gather)
    monkeypatch.setitem(g, "_native_mask_and", spy_mask)
    t = _text_table("a", None, "b")
    t.query().derive("m", q.c("t").isin(["a", "b"])).compile()
    assert calls == ["gather", "mask_and"], calls


@pytest.mark.fast
def test_isin_named_errors():
    import numfast as nf
    q = nf.app()
    t = _text_table("a", "b")
    num = nf.from_pandas(pd.DataFrame({"v": [1.5, 2.5]}))
    cases = [
        ("derived operand", lambda: q.c("t").str_eq("a").isin(["a"]),
         "column reference"),
        ("bare str", lambda: q.c("t").isin("ab"), "bare string"),
        ("NULL needle", lambda: q.c("t").isin(["a", None]), "NULL needle"),
        ("non-str needle", lambda: q.c("t").isin([1]), "needs str values"),
        ("Series needle", lambda: q.c("t").isin(t.column("t")), "Series"),
        ("scalar", lambda: q.c("t").isin(123), "iterable"),
        ("empty", lambda: q.c("t").isin([]), "empty needle list"),
        ("numeric column", lambda: num.query().filter(q.c("v").isin(["a"])),
         "dictionary path only"),
    ]
    for label, build, stem in cases:
        with pytest.raises(ValueError) as ei:
            build()
        msg = str(ei.value)
        assert stem in msg, (label, msg)
        assert "Fix:" in msg, (label, msg)
        assert "KeyError" not in msg and "TypeError" not in msg, (label, msg)


@pytest.mark.fast
def test_isin_text_column_without_dictionary_is_named():
    """The latent all-False path is guarded (no silent answer)."""
    import numfast as nf
    q = nf.app()
    t = _text_table("a", "b")
    ch = t.query().limit(2)
    ch._cols["t"].sidecar = None  # white-box: the state the guard exists for
    with pytest.raises(ValueError, match="carries no dictionary"):
        ch.derive("m", q.c("t").isin(["a"]))


@pytest.mark.fast
def test_ir_isin_validates_its_invariants():
    from Semantic.IR._lib import nodes as N
    with pytest.raises(ValueError, match="non-empty series name"):
        N.ir_isin("o", "", 3, [])
    with pytest.raises(ValueError, match="d must be an int >= 0"):
        N.ir_isin("o", "s", -1, [])
    with pytest.raises(ValueError, match="ranks must be ints"):
        N.ir_isin("o", "s", 3, [0.5])
    with pytest.raises(ValueError, match="strictly ascending"):
        N.ir_isin("o", "s", 3, [2, 0])
    with pytest.raises(ValueError, match="strictly ascending"):
        N.ir_isin("o", "s", 3, [1, 1])
    with pytest.raises(ValueError, match="outside the dictionary"):
        N.ir_isin("o", "s", 3, [3])
    node = N.ir_isin("o", "s", 3, [0, 2])
    assert node == {"op": "isin", "inputs": ["s"],
                    "params": {"d": 3, "ranks": [0, 2]}, "out": "o"}


@pytest.mark.fast
def test_isin_ir_code_out_of_range_is_a_named_driver_error():
    import numfast as nf
    a = nf.get_kernel().alias
    jobs = [a["ir_series"]("s", np.array([0, 7], np.int32), "int32"),
            a["ir_isin"]("o", "s", 3, [0])]
    with pytest.raises(ValueError, match="code 7 is outside the dictionary"):
        a["cpu_execute"](a["compile"](jobs)["nodes"])
    # ...but a NULL row's placeholder is ignored by the validity gate
    jobs = [a["ir_series"]("s", np.array([0, 7], np.int32), "int32",
                           np.array([1, 0], np.uint8)),
            a["ir_isin"]("o", "s", 3, [0])]
    bufs = a["cpu_execute"](a["compile"](jobs)["nodes"])
    assert bufs["o"].tolist() == [True, False]
    assert bufs["o#validity"].tolist() == [True, False]


# --- S12 adaptive rank resolution (owner decision 2026-12-16) -------------

def _chain_ns():
    """The chain module's globals.

    `_lib` modules are executed outside sys.modules by the Builder, so the
    repo convention (see test_ops_*) is to reach internals through the
    function globals of a loaded object.
    """
    import numfast as nf
    q = nf.app()
    t = _text_table("a")
    return type(t.query()).__init__.__globals__


def _large_series(values, codes):
    """TEXT Series carrying `values` as its own sidecar (list carrier)."""
    import numfast as nf
    kernel = nf.get_kernel()
    return nf.Series(kernel, "t", np.asarray(codes, np.int32), "text",
                     sidecar={"values": list(values)})


@pytest.mark.fast
def test_rank_resolution_switches_at_the_measured_threshold():
    """Below the threshold the O(D) map stays; at it the sorted index runs.

    Observable: only the sorted path caches an index for a native body, and
    only at D >= _RANK_SORTED_MIN.
    """
    import numfast as nf
    ns = _chain_ns()
    cache = ns["_RANK_INDEX_CACHE"]
    threshold = ns["_RANK_SORTED_MIN"]
    assert threshold == 10_000, "the threshold is a measured constant"
    q = nf.app()
    cache.clear()
    small = [f"k{i:05d}" for i in range(threshold - 1)]
    t = _text_table(*small)
    t.query().derive("m", q.c("t").isin(["k00007"])).compile()
    assert not cache, "small D must keep the map lane"
    large = [f"k{i:05d}" for i in range(threshold)]
    t2 = _text_table(*large)
    t2.query().derive("m", q.c("t").isin(["k00007"])).compile()
    assert len(cache) == 1, "D >= threshold must build the sorted index"


@pytest.mark.fast
def test_rank_index_cache_is_bound_to_dictionary_identity_and_lifetime():
    import gc
    import weakref
    from Storage.Dictionary._lib.dictionary import DictionaryBody

    ns = _chain_ns()
    cache = ns["_RANK_INDEX_CACHE"]
    cache.clear()
    body = DictionaryBody(b"abc", np.array([0, 1, 2, 3], np.int32))
    ref = weakref.ref(body)
    ns["_cache_rank_index"](body, ["a", "b", "c"], None)
    assert ns["_cached_rank_index"](body) is not None
    # identity: a DIFFERENT dictionary with the same D never hits the entry
    other = DictionaryBody(b"xyz", np.array([0, 1, 2, 3], np.int32))
    assert ns["_cached_rank_index"](other) is None
    # lifetime: the entry dies with the dictionary, never outlives it
    del body
    gc.collect()
    assert ref() is None
    assert not cache, "the cache must not keep a dead dictionary's index"


@pytest.mark.fast
def test_rank_index_lock_is_reentrant_for_the_weakref_callback():
    """A GC inside a guarded section runs `_drop` on the SAME thread.

    `_drop` acquires the cache lock from the weakref callback; a collection
    triggered while this thread already holds the lock re-enters it, which a
    plain Lock would deadlock on. The probe uses a timed acquire so a
    regression fails the assertion instead of hanging the suite.
    """
    import gc
    import weakref

    ns = _chain_ns()
    cache = ns["_RANK_INDEX_CACHE"]
    lock = ns["_RANK_INDEX_LOCK"]
    cache.clear()

    class Carrier:
        pass

    carrier = Carrier()
    carrier.self = carrier  # a cycle: only gc.collect() can free it
    outcome = []

    def callback(ref):
        got = lock.acquire(timeout=1.0)
        outcome.append(got)
        if got:
            lock.release()

    ref = weakref.ref(carrier, callback)
    cache[id(carrier)] = ns["_RankIndex"](ref, 1, None, None)
    del carrier
    with lock:
        gc.collect()
    cache.clear()
    assert outcome == [True], (
        "the weakref callback could not re-enter the held cache lock")


@pytest.mark.fast
def test_large_dictionary_ranks_match_the_map_oracle_in_any_order():
    """D >= threshold: the sorted index (with permutation) == the map lane."""
    import numfast as nf
    rng = np.random.default_rng(42)
    values = [f"k{i:05d}" for i in range(10_000)]
    shuffled = list(values)
    rng.shuffle(shuffled)
    codes = rng.integers(0, len(values), 2000).astype(np.int32)
    needles = ["k00007", "k09999", "nope", "k00007", "k05000"]
    for dictionary in (values, shuffled):
        t = nf.Table(nf.get_kernel(), {"t": _large_series(dictionary, codes)})
        out = t.query().derive("m", nf.app().c("t").isin(needles)).compile()
        want = np.isin(codes, [dictionary.index(n) for n in set(needles)
                               if n in dictionary])
        assert np.array_equal(out.column("m").to_masked().data, want)


@pytest.mark.fast
def test_a_mutated_list_dictionary_is_never_a_stale_cache_hit():
    """The list lane is not cached, so an in-place change is seen next bind.

    `Series` snapshots the sidecar it is given, so the change is made on the
    list the Series itself holds - the carrier identity stays the same while
    its content changes, the exact case a cache keyed by identity would get
    wrong.
    """
    import numfast as nf
    q = nf.app()
    values = [f"k{i:05d}" for i in range(10_000)]
    s = nf.Series(nf.get_kernel(), "t", np.array([0, 1], np.int32), "text",
                  sidecar={"values": values})
    t = nf.Table(nf.get_kernel(), {"t": s})
    first = t.query().derive("m", q.c("t").isin(["k00000"])).compile()
    assert _data(first.column("m")) == [1, 0]
    held = s._sidecar["values"]
    assert isinstance(held, list)
    held[0] = "zzz"  # same list object, new content
    second = t.query().derive("m", q.c("t").isin(["k00000"])).compile()
    assert _data(second.column("m")) == [0, 0]
    third = t.query().derive("m", q.c("t").isin(["zzz"])).compile()
    assert _data(third.column("m")) == [1, 0]


@pytest.mark.fast
def test_duplicate_dictionary_is_named_in_both_lanes():
    """The map lane and the sorted lane detect the same ambiguity."""
    import numfast as nf
    q = nf.app()
    small = ["a", "a"]
    large = [f"k{i:05d}" for i in range(10_000)]
    large[500] = large[499]
    for dictionary, code in ((small, 0), (large, 499)):
        t = nf.Table(nf.get_kernel(),
                     {"t": _large_series(dictionary, [code])})
        with pytest.raises(ValueError, match="duplicate entry"):
            t.query().derive("m", q.c("t").isin([dictionary[code]]))


@pytest.mark.fast
def test_cached_rank_index_is_reused_across_a_row_space_permutation():
    """Cold build, warm hit, then a permuted row space reuses the same index.

    A rank index is a property of the DICTIONARY, not of a row order: after
    sort/limit the codes are permuted but the dictionary identity is
    unchanged, so the cached (sorted values, rank permutation) must answer
    the same ranks. Both dictionary shapes are exercised - already ascending
    (no permutation stored) and maximally unsorted (the permutation IS the
    index) - with a duplicate needle to pin the canonical set.
    """
    import numfast as nf
    from Storage.Dictionary._lib.dictionary import DictionaryBody

    q = nf.app()
    cache = _chain_ns()["_RANK_INDEX_CACHE"]
    rng = np.random.default_rng(42)
    d = 10_000
    n = d
    values = [f"k{i:05d}" for i in range(d)]
    rows = rng.permutation(n).astype(np.int64)
    needles = [values[3], values[9999], values[3], "nope"]  # duplicate entry

    def _body(vals):
        raw = [s.encode("utf-8") for s in vals]
        offs = np.zeros(len(vals) + 1, dtype=np.int32)
        offs[1:] = np.cumsum([len(b) for b in raw]).astype(np.int32)
        return DictionaryBody(b"".join(raw), offs)

    kernel = nf.get_kernel()
    shuffled = list(values)
    rng.shuffle(shuffled)
    rank3, rank9999 = shuffled.index(values[3]), shuffled.index(values[9999])
    shuffled_codes = rng.integers(0, d, n).astype(np.int32)
    tables = [
        # from_pandas: every value present, so the body really has D = 1e4
        # and the ascending dictionary stores no permutation.
        ("ascending body",
         nf.from_pandas(pd.DataFrame({
             "r": rows,
             "t": pd.array(values, dtype="string")})),
         np.isin(np.arange(n), [3, 9999])),
        ("unsorted body",
         nf.Table(kernel, {
             "r": nf.from_numpy(rows),
             "t": nf.Series(kernel, "t", shuffled_codes, "text",
                            sidecar={"values": _body(shuffled)})}),
         np.isin(shuffled_codes, [rank3, rank9999])),
    ]
    for label, t, want in tables:
        cache.clear()
        cold = t.query().derive("m", q.c("t").isin(needles)).compile()
        assert np.array_equal(cold.column("m").to_masked().data, want), label
        entry = next(iter(cache.values()))
        warm = t.query().derive("m", q.c("t").isin(needles)).compile()
        assert np.array_equal(warm.column("m").to_masked().data, want), label
        assert next(iter(cache.values())) is entry, f"{label}: warm bind rebuilt"
        order = np.argsort(rows, kind="stable")
        perm = (t.query().sort("r").limit(100)
                .derive("m", q.c("t").isin(needles)).compile())
        assert np.array_equal(perm.column("m").to_masked().data,
                              want[order][:100]), label
        assert next(iter(cache.values())) is entry, \
            f"{label}: a row-space permutation rebuilt the index"
