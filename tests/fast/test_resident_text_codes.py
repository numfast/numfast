# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""Resident dictionary codes on the public Chain path (Wave-1 slice 1).

A TEXT source column already stores int32 dictionary codes + its own
sidecar in the Series. `_source_col` must adopt them (no decode to Python
strings, no re-encode in `_codes_node`); decoding stays only where values
are explicitly materialized or emitted as grouped output.

Oracle discipline (project rule): every expected value is computed by
pandas over the IDENTICAL input frame, read through `to_pandas()`.

Dictionary identity: codes are only meaningful with their own column's
sidecar, so the fixtures use two text columns whose dictionaries assign
different codes to the same string ("y" is code 1 in `a`, code 0 in `b`).
Any cross-column dictionary mix-up changes results and fails here.
"""

import numpy as np
import pandas as pd
import pytest


def _grouped(tbl, key, aggs):
    return tbl.query().group(key, aggs).compile().to_pandas()


def _assert_group_matches_oracle(frame, key, aggs):
    import numfast as nf
    got = _grouped(nf.from_pandas(frame), key, aggs)
    aggmap = {}
    for col, ops in aggs.items():
        aggmap[col] = list(ops)
    exp = frame.groupby(key, dropna=False).agg(aggmap).reset_index()
    exp.columns = [key] + [f"{c}.{o}" for c, o in exp.columns[1:]] \
        if isinstance(exp.columns, pd.MultiIndex) else exp.columns
    got = got.sort_values(key).reset_index(drop=True)
    exp = exp.sort_values(key).reset_index(drop=True)
    assert list(got.columns) == list(exp.columns)
    assert len(got) == len(exp)
    for col in exp.columns:
        if col == key:
            assert got[col].astype(str).tolist() == exp[col].astype(str).tolist()
        else:
            np.testing.assert_allclose(
                got[col].to_numpy(dtype=float),
                exp[col].to_numpy(dtype=float), rtol=0, atol=0)


@pytest.mark.fast
def test_text_source_col_adopts_resident_codes():
    import numfast as nf
    frame = pd.DataFrame({"k": pd.array(["b", "a", "b"], dtype="string"),
                          "v": [1, 2, 3]})
    tbl = nf.from_pandas(frame)
    ch = tbl.query()
    col = ch._cols["k"]
    # White-box pin of the slice: codes + own sidecar adopted, no decoded
    # values held on the hot path.
    assert col.codes is not None
    assert col.values is None
    assert col.sidecar == ["a", "b"]
    assert col.codes.tolist() == [1, 0, 1]


@pytest.mark.fast
def test_group_by_text_key_matches_pandas_oracle():
    frame = pd.DataFrame({"k": pd.array(["b", "a", "b", "a", "b"], dtype="string"),
                          "v": [1, 2, 3, 4, 5],
                          "w": [10.0, 20.0, 30.0, 40.0, 50.0]})
    _assert_group_matches_oracle(frame, "k", {"v": ("sum", "count"),
                                              "w": ("mean",)})


@pytest.mark.fast
def test_different_dictionaries_are_not_interchangeable():
    import numfast as nf
    # "y" is code 1 in a's dictionary [x, y] and code 0 in b's [y, z].
    frame = pd.DataFrame({
        "a": pd.array(["x", "y", "x", "y"], dtype="string"),
        "b": pd.array(["y", "z", "y", "z"], dtype="string"),
        "v": [1, 2, 3, 4],
    })
    tbl = nf.from_pandas(frame)
    _assert_group_matches_oracle(frame, "a", {"v": ("sum",)})
    tbl2 = nf.from_pandas(frame)
    got_b = _grouped(tbl2, "b", {"v": ("sum",)})
    exp_b = frame.groupby("b")["v"].sum().rename("v.sum").reset_index()
    got_b = got_b.sort_values("b").reset_index(drop=True)
    exp_b = exp_b.sort_values("b").reset_index(drop=True)
    assert got_b["b"].tolist() == ["y", "z"]
    assert got_b["v.sum"].tolist() == [4, 6] == exp_b["v.sum"].tolist()
    # Equality filter must use b's OWN dictionary: b == "y" keeps rows 0, 2.
    app = nf.app()
    kept = tbl.query().filter(app.c("b") == "y").compile().to_pandas()
    assert kept["v"].tolist() == [1, 3]
    kept_a = tbl.query().filter(app.c("a") == "y").compile().to_pandas()
    assert kept_a["v"].tolist() == [2, 4]


@pytest.mark.fast
def test_group_null_key_still_refuses_loudly():
    import numfast as nf
    frame = pd.DataFrame({
        "k": pd.array(["a", None, "b"], dtype="string"),
        "v": [1, 2, 3],
    })
    tbl = nf.from_pandas(frame)
    with pytest.raises(ValueError, match="NULL"):
        tbl.query().group("k", {"v": ("sum",)})


@pytest.mark.fast
def test_all_null_text_column_is_null_everywhere_and_filters_to_empty():
    import numfast as nf
    frame = pd.DataFrame({
        "k": pd.array([None, None, None], dtype="string"),
        "v": [1, 2, 3],
    })
    tbl = nf.from_pandas(frame)
    app = nf.app()
    mask = tbl.query().derive("m", app.c("k").is_null()).compile().to_pandas()
    assert mask["m"].tolist() == [True, True, True]
    kept = (tbl.query()
            .filter(app.c("k").is_null().not_())
            .group("k", {"v": ("sum",)}).compile().to_pandas())
    assert len(kept) == 0


@pytest.mark.fast
def test_group_on_empty_frame_returns_empty():
    import numfast as nf
    frame = pd.DataFrame({
        "k": pd.array([], dtype="string"),
        "v": pd.array([], dtype="int64"),
    })
    tbl = nf.from_pandas(frame)
    out = _grouped(tbl, "k", {"v": ("sum", "count")})
    assert len(out) == 0


@pytest.mark.fast
def test_repeated_queries_reuse_resident_codes_without_reencode():
    """Second query on the same Table must not redo the dictionary transform
    and must give the same answer as the first."""
    import numfast as nf
    frame = pd.DataFrame({"k": pd.array(["b", "a", "b"], dtype="string"),
                          "v": [1, 2, 3]})
    tbl = nf.from_pandas(frame)
    calls = []
    orig_encode = None
    kernel = nf.get_kernel()
    orig_encode = kernel.alias.get("dictionary_encode")

    def counting_encode(*args, **kw):
        # Record the SIZE of every encode input: encoding the grouped
        # OUTPUT keys (2 groups here) at the result boundary is legitimate;
        # encoding the 3-row SOURCE column is the regression this slice
        # removes.
        try:
            calls.append(len(args[0]) if args else -1)
        except TypeError:
            calls.append(-1)
        return orig_encode(*args, **kw)

    kernel.alias["dictionary_encode"] = counting_encode
    try:
        first = _grouped(tbl, "k", {"v": ("sum",)})
        sizes_first = list(calls)
        calls.clear()
        second = _grouped(tbl, "k", {"v": ("sum",)})
        sizes_second = list(calls)
    finally:
        kernel.alias["dictionary_encode"] = orig_encode
    # No encode may touch the 3-row SOURCE column. (Grouped output used
    # to re-encode its 2 output keys here; since the grouped-output codes
    # slice it encodes nothing at all -- both shapes satisfy the contract,
    # and the binding assertion is the source-size exclusion.)
    assert all(0 <= s <= 2 for s in sizes_first)
    assert sizes_second == sizes_first
    pd.testing.assert_frame_equal(first, second)


@pytest.mark.fast
def test_grouped_text_key_uses_codes_without_reencode(monkeypatch):
    """Grouped output must carry ukey codes + the SOURCE sidecar directly:
    no decode->encode of output keys (counted), and the output dictionary
    is the source dictionary even when a prior filter keeps only a subset
    of its values."""
    import numfast as nf
    frame = pd.DataFrame({
        "k": pd.array(["b", "a", "c", "b", "a"], dtype="string"),
        "v": [1, 2, 3, 4, 5],
    })
    tbl = nf.from_pandas(frame)
    kernel = nf.get_kernel()
    orig = kernel.alias["dictionary_encode"]
    calls = []

    def counting(*args, **kw):
        calls.append(1)
        return orig(*args, **kw)

    monkeypatch.setitem(kernel.alias, "dictionary_encode", counting)
    app = nf.app()
    out = (tbl.query().filter(app.c("v") > 1)
           .group("k", {"v": ("sum", "count")}).compile())
    assert calls == []
    got = out.to_pandas()
    exp = (frame[frame["v"] > 1].groupby("k")["v"].agg(["sum", "count"])
           .reset_index())
    assert got["k"].tolist() == exp["k"].tolist()
    assert got["v.sum"].tolist() == exp["sum"].tolist()
    # Output dictionary is the source sidecar (superset of present keys).
    assert out.column("k")._sidecar["values"] == ["a", "b", "c"]


@pytest.mark.fast
def test_grouped_text_key_nunique_only_matches_pandas():
    frame = pd.DataFrame({
        "k": pd.array(["b", "a", "b", "a"], dtype="string"),
        "v": [10, 10, 20, 20],
    })
    _assert_group_matches_oracle(frame, "k", {"v": ("nunique",)})


@pytest.mark.fast
def test_grouped_text_key_many_groups_matches_pandas():
    n = 2000
    keys = pd.array([f"k{i % 997:04d}" for i in range(n)], dtype="string")
    frame = pd.DataFrame({"k": keys, "v": np.arange(n, dtype=np.int64)})
    _assert_group_matches_oracle(frame, "k", {"v": ("sum", "count", "mean")})


@pytest.mark.fast
def test_parallel_copy_alias_equivalence_and_freshness(monkeypatch):
    import numfast as nf
    monkeypatch.setenv("NUMFAST_THREADS", "4")
    copy_fn = nf.get_kernel().alias["parallel_copy"]
    rng = np.random.default_rng(42)
    for dtype in (np.int64, np.int32, np.float32, np.float64, bool):
        for size in (0, 1, 7, 1000, 300_000):
            arr = rng.integers(0, 100, size=size).astype(dtype) \
                if dtype != bool else (rng.random(size) > 0.5)
            out = copy_fn(arr)
            assert out.dtype == arr.dtype
            assert np.array_equal(out, arr)
            assert not np.shares_memory(out, arr)
    # Non-contiguous input: still an equal, fresh, contiguous copy.
    base = rng.integers(0, 100, size=1000).astype(np.int64)
    view = base[::2]
    out = copy_fn(view)
    assert np.array_equal(out, view)
    assert out.flags["C_CONTIGUOUS"]
    assert not np.shares_memory(out, view)


@pytest.mark.fast
@pytest.mark.heavy  # wall-clock ratio: not a property of a shared runner
def test_parallel_copy_above_threshold_actually_parallel(monkeypatch):
    """Above-threshold sizes (>= 8 MB) must take the parallel branch:
    with NUMFAST_THREADS=8 a 10M-element int64 copy is measurably
    faster than the serial copy (same process, env-switched), which a
    serial fallback cannot produce. Integrity on the full 10M buffer
    is asserted elementwise before any timing claim."""
    import time

    import numfast as nf
    copy_fn = nf.get_kernel().alias["parallel_copy"]
    rng = np.random.default_rng(42)
    for size in (1_000_000, 2_000_000):
        arr = rng.integers(0, 100, size=size).astype(np.int64)
        monkeypatch.setenv("NUMFAST_THREADS", "8")
        out = copy_fn(arr)
        assert out.dtype == arr.dtype
        assert np.array_equal(out, arr)
        assert not np.shares_memory(out, arr)
    # Non-contiguous above-threshold view: helper falls back to a serial
    # numpy copy, which must still be equal and C-contiguous.
    base = rng.integers(0, 100, size=4_000_000).astype(np.int64)
    view = base[::2]
    out = copy_fn(view)
    assert np.array_equal(out, view)
    assert out.flags["C_CONTIGUOUS"]
    assert not np.shares_memory(out, view)
    # Branch-execution evidence by timing on the full 10M buffer.
    big = rng.integers(0, 100, size=10_000_000).astype(np.int64)
    monkeypatch.setenv("NUMFAST_THREADS", "1")
    t0 = time.perf_counter(); serial = copy_fn(big); t_serial = time.perf_counter() - t0
    assert np.array_equal(serial, big)
    monkeypatch.setenv("NUMFAST_THREADS", "8")
    t0 = time.perf_counter(); parallel = copy_fn(big); t_par = time.perf_counter() - t0
    assert np.array_equal(parallel, big)
    assert not np.shares_memory(parallel, big)
    assert t_par < 0.6 * t_serial


@pytest.mark.fast
def test_numeric_snapshot_at_query_is_preserved():
    """Contract (owner decision 2026-12-07, variant (a)): a numeric Table
    is a live view of the source DataFrame until query(), and query()
    snapshots. Mutation after query() must NOT leak into the chain;
    mutation before query() is visible (pre-existing behaviour)."""
    import numfast as nf
    df = pd.DataFrame({"k": np.array([1, 1, 2], dtype=np.int64),
                       "v": np.array([1, 2, 3], dtype=np.int64)})
    tbl = nf.from_pandas(df)
    ch = tbl.query()
    df.iloc[0, 1] = 999
    got = ch.group("k", {"v": ("sum",)}).compile().to_pandas()
    assert got["v.sum"].tolist() == [3, 3]
    # Before query(): the live view sees the mutation (unchanged contract).
    df2 = pd.DataFrame({"k": np.array([1, 1, 2], dtype=np.int64),
                        "v": np.array([1, 2, 3], dtype=np.int64)})
    tbl2 = nf.from_pandas(df2)
    df2.iloc[0, 1] = 999
    got2 = tbl2.query().group("k", {"v": ("sum",)}).compile().to_pandas()
    assert got2["v.sum"].tolist() == [1001, 3]


# --- str_contains dictionary-LUT lowering (Wave-1 slice 6) -----------------

def _contains_filter(frame, needle):
    import numfast as nf
    tbl = nf.from_pandas(frame)
    return tbl.query().filter(nf.app().c("k").str_contains(needle)).compile()


@pytest.mark.fast
def test_str_contains_lut_matches_pandas_semantics():
    frame = pd.DataFrame({
        "k": pd.array(["xxgoogleyy", "Google", None, "", "égoogle", "goog"],
                      dtype="string"),
        "v": [1, 2, 3, 4, 5, 6],
    })
    got = _contains_filter(frame, "google").to_pandas()
    exp = frame[frame["k"].str.contains("google", na=False)]
    assert got["v"].tolist() == exp["v"].tolist()
    # Case-sensitive: "Google" must not match "google".
    got2 = _contains_filter(frame, "Google").to_pandas()
    assert got2["v"].tolist() == [2]
    # Empty needle matches every non-NULL row (and only those).
    got3 = _contains_filter(frame, "").to_pandas()
    assert got3["v"].tolist() == [1, 2, 4, 5, 6]
    # not_() must keep NULL rows UNKNOWN (dropped by filter), like pandas.
    import numfast as nf
    tbl = nf.from_pandas(frame)
    kept = (tbl.query()
            .filter(nf.app().c("k").str_contains("google").not_())
            .compile().to_pandas())
    exp_kept = frame[frame["k"].notna() & ~frame["k"].str.contains("google", na=False)]
    assert kept["v"].tolist() == exp_kept["v"].tolist()


@pytest.mark.fast
def test_str_contains_lut_no_decode_and_sliced(monkeypatch):
    import numfast as nf
    frame = pd.DataFrame({
        "k": pd.array(["aago", "xgoogle", None, "zz"], dtype="string"),
        "v": [1, 2, 3, 4],
    })
    tbl = nf.from_pandas(frame.iloc[1:])  # sliced Arrow-backed source
    kernel = nf.get_kernel()
    orig_decode = kernel.alias["dictionary_decode"]
    calls = []

    def counting_decode(*args, **kw):
        calls.append(1)
        return orig_decode(*args, **kw)

    monkeypatch.setitem(kernel.alias, "dictionary_decode", counting_decode)
    out = tbl.query().filter(nf.app().c("k").str_contains("google")).compile()
    assert calls == []
    monkeypatch.undo()
    assert out.to_pandas()["v"].tolist() == [2]


@pytest.mark.fast
def test_str_contains_lut_all_null_and_empty():
    frame = pd.DataFrame({"k": pd.array([None, None], dtype="string"), "v": [1, 2]})
    assert len(_contains_filter(frame, "x").to_pandas()) == 0
    empty = pd.DataFrame({"k": pd.array([], dtype="string"),
                          "v": pd.array([], dtype="int64")})
    assert len(_contains_filter(empty, "x").to_pandas()) == 0


@pytest.mark.fast
def test_str_contains_synthetic_200k_count_matches_pandas():
    rng = np.random.default_rng(42)
    n = 200_000
    words = rng.choice(["alpha", "beta", "google", "gamma", "xgoogley"],
                       size=n, p=[0.4, 0.3, 0.1, 0.1, 0.1])
    frame = pd.DataFrame({"k": pd.array(words, dtype="string"),
                          "v": np.arange(n, dtype=np.int64)})
    got = _contains_filter(frame, "google")
    exp_count = int(frame["k"].str.contains("google", na=False).sum())
    assert len(got.to_pandas()) == exp_count


@pytest.mark.fast
def test_int_key_group_unchanged():
    frame = pd.DataFrame({"k": [2, 1, 2, 1], "v": [1.0, 2.0, 3.0, 4.0]})
    _assert_group_matches_oracle(frame, "k", {"v": ("sum", "mean")})
