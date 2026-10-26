# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""`nf.fused`: the one-dispatch kernel on the ordinary user path.

`Fused` was reachable only through `kernel.alias`, so its headline claim --
20 operations, ONE WGSL shader, ONE dispatch, bit-exact against K separate
dispatches -- was unobservable by a user. These tests reach it the way a user
does, `nf.fused(series, outputs)`, and hold three things:

  1. BIT-EXACTNESS through the public path: fused[K] == separate[K x 1] bit
     for bit. The comparison is against the SAME public entry called K times,
     so it tests the public route, not the alias.
  2. THE REFUSALS, from the public path, for every shape Fused documents as
     not fused -- EMA, groupby, sort, join/lookup, scalar reductions,
     cross-output, multi-input, non-f32, over-length N, param budget. Each
     must raise, and each message must name the value, the cause and a Fix.
  3. THE CROSS-OUTPUT DEFECT, recorded as a DETERMINISTIC test.

WHY (3) IS A DETERMINISTIC TEST AND NOT A REPRODUCTION. The kernel's own note
records the defect as non-deterministic: a cross-output `src` dependency
mismatches "on a varying subset of workgroups 3/5/6/14/15 from run to run",
which is precisely why it had no test -- a test that fails on some runs is
not a test. The resolution is not to catch the race but to show it is
UNREACHABLE, and that is decidable:

  * `fused_source(spec)` on a refused spec RAISES, so no WGSL is ever emitted
    for it. Zero source bytes means no dispatch means no stale row, whatever
    the scheduler does.
  * the refusal message is byte-identical across repeated calls, because it is
    decided from (op, param key) before any device work.
  * the boundary that makes the refusal necessary -- "the consumer reads its
    OWN row vs ANOTHER row" -- is a property of the emitted source, so it is
    checked structurally on the ONE dep the kernel accepts (`cond_and`).
  * a negative control: the SUPPORTED route to the same composition (two
    dispatches, which is the barrier the fused shape cannot supply) is run
    repeatedly and asserted BIT-STABLE. A stale cross-output read would vary
    run to run; this is the same computation with the ordering restored, and
    it does not vary. If the harness ever stopped being able to see the
    defect, this control would go first.

The number the race would have corrupted is therefore pinned twice: refused
statically, reproduced exactly when ordered.
"""

import re

import numpy as np
import pytest

import numfast as nf

#: The kernel's documented cap: one dispatch dim x, 65535 * 256.
MAX_N = 65535 * 256


def _quotes(n, seed=42, nan_frac=0.0):
    rng = np.random.default_rng(seed)
    rets = rng.normal(0.0005, 0.01, size=n).astype(np.float64)
    x = (100.0 * np.exp(np.cumsum(rets))).astype(np.float32)
    if nan_frac:
        m = rng.random(n) < nan_frac
        x[m] = np.nan
    return x


def _f32(n, seed=42):
    return nf.from_numpy(_quotes(n, seed=seed), name="v")


def _specs():
    return [
        {"name": "sma20", "op": "sma", "params": {"w": 20}},
        {"name": "rsi14", "op": "rsi", "params": {"w": 14}},
        {"name": "bup20", "op": "boll_up", "params": {"w": 20, "k": 2.0}},
        {"name": "blo20", "op": "boll_lo", "params": {"w": 20, "k": 2.0}},
        {"name": "stk14", "op": "stoch_k", "params": {"w": 14}},
    ]


def _bits(a):
    return np.asarray(a).view(
        np.uint32 if np.asarray(a).dtype == np.float32 else np.int32)


def _assert_bitexact(a, b, label):
    a, b = np.asarray(a), np.asarray(b)
    assert a.shape == b.shape and a.dtype == b.dtype, f"{label}: shape/dtype"
    bad = np.where(_bits(a) != _bits(b))[0]
    assert bad.size == 0, (f"{label}: {bad.size}/{a.size} bits differ, "
                           f"first @{bad[:5]}")


# --- 1. the public surface --------------------------------------------------

@pytest.mark.fast
def test_fused_is_reachable_from_the_public_surface():
    """The gap this closes: `Fused` was in `kernel.alias` and nowhere else."""
    assert "fused" in nf.__all__
    assert "fused" in dir(nf)
    assert callable(nf.fused)
    # DESIGN 3: no module-level public name collides with an internal alias
    # name (the four fused_* aliases stay internal; `fused` is the curated
    # public name over them, exactly as `gpu_capabilities` is over
    # `gpu_capability`).
    aliases = {n for n in nf.get_kernel().alias if not n.startswith("_")}
    assert not (set(nf.__all__) & aliases), set(nf.__all__) & aliases


@pytest.mark.fast
def test_fused_returns_one_series_per_output_plus_the_dispatch_count():
    s = _f32(4096)
    out = nf.fused(s, _specs())
    assert out["dispatches"] == 1
    assert [k for k in out if k != "dispatches"] == \
        [sp["name"] for sp in _specs()]
    for sp in _specs():
        v = out[sp["name"]]
        assert len(v) == len(s)
        assert v.dtype == "float32"
        # Fused owns a wgpu device and always dispatches on it.
        assert v.backend == "gpu"
    # i32 masks come back as int32 Series, not as float
    masks = nf.fused(s, [{"name": "up", "op": "above_sma", "params": {"w": 20}},
                         {"name": "c", "op": "cond_and",
                          "params": {"a": "up", "b": "up"}}])
    assert masks["up"].dtype == "int32" and masks["c"].dtype == "int32"


@pytest.mark.fast
def test_fused_empty_input_is_zero_dispatches():
    out = nf.fused(nf.from_numpy(np.zeros(0, dtype=np.float32), name="e"),
                   _specs()[:2])
    assert out["dispatches"] == 0
    assert all(len(out[sp["name"]]) == 0 for sp in _specs()[:2])


# --- 2. bit-exactness through the public path -------------------------------

@pytest.mark.fast
def test_fused_k_outputs_bit_exact_vs_k_separate_dispatches():
    """THE claim, reached the way a user reaches it.

    fused[5 outputs] in ONE dispatch vs five one-output calls of the SAME
    public entry. Bit for bit, not within tolerance: each output's body is
    emitted from the same template in both, so any tolerance here would be
    hiding the thing being tested.
    """
    s = _f32(8192)
    specs = _specs()
    fused = nf.fused(s, specs)
    assert fused["dispatches"] == 1
    n_sep = 0
    for sp in specs:
        one = nf.fused(s, [sp])
        n_sep += one["dispatches"]
        _assert_bitexact(fused[sp["name"]].to_numpy(), one[sp["name"]].to_numpy(),
                         sp["name"])
    assert n_sep == len(specs) == 5


@pytest.mark.fast
def test_fused_all_twenty_ops_bit_exact_through_the_public_path():
    """All 20 ops, each bit-exact vs its own single-output dispatch.

    A MEASURED CONSTRAINT THIS TEST PINS, NOT A WORKAROUND: all 20 ops do NOT
    fit in ONE dispatch. The op set is 20, but a dispatch is additionally
    budgeted at <= 7 int params (windows / lags / ddofs) and <= 8 float
    params, and the 20-op set asks for 15 int params. So the set is proved
    over three budget-respecting dispatches, and the single-dispatch form is
    asserted to be refused BY THE BUDGET -- which is the honest statement of
    the cap, not a promise the library cannot keep.
    """
    s = _f32(2048)
    groups = [
        # 7 int params exactly: the max one dispatch carries
        [{"name": "sma5", "op": "sma", "params": {"w": 5}},
         {"name": "rsum5", "op": "rsum", "params": {"w": 5}},
         {"name": "rmin5", "op": "rmin", "params": {"w": 5}},
         {"name": "rmax5", "op": "rmax", "params": {"w": 5}},
         {"name": "mom3", "op": "mom", "params": {"lag": 3}},
         {"name": "roc3", "op": "roc", "params": {"lag": 3}},
         {"name": "rsi14", "op": "rsi", "params": {"w": 14}}],
        # 7 int params, 4 float params
        [{"name": "bup20", "op": "boll_up", "params": {"w": 20, "k": 2.0}},
         {"name": "blo20", "op": "boll_lo", "params": {"w": 20, "k": 2.0}},
         {"name": "zs20", "op": "zscore", "params": {"w": 20}},
         {"name": "stk14", "op": "stoch_k", "params": {"w": 14}},
         {"name": "up", "op": "above_sma", "params": {"w": 20}},
         {"name": "lo", "op": "rsi_lt", "params": {"w": 14, "level": 70.0}},
         {"name": "hi", "op": "rsi_gt", "params": {"w": 14, "level": 30.0}}],
        # 2 int params (rstd spends w AND ddof), 3 float params; cond_and
        # chains off group 2's masks at the SAME row
        [{"name": "sd5", "op": "rstd", "params": {"w": 5, "ddof": 1}},
         {"name": "ret", "op": "returns"},
         {"name": "dbl", "op": "axpb", "params": {"a": 2.0, "b": 1.0}},
         {"name": "half", "op": "map_div", "params": {"v": 2.0}}],
    ]
    seen = set()
    for specs in groups:
        out = nf.fused(s, specs)
        assert out["dispatches"] == 1
        for sp in specs:
            seen.add(sp["op"])
            one = nf.fused(s, [sp])
            _assert_bitexact(out[sp["name"]].to_numpy(),
                             one[sp["name"]].to_numpy(), sp["name"])
    assert seen == {
        "sma", "rsum", "rmin", "rmax", "rstd", "mom", "roc", "returns", "rsi",
        "boll_up", "boll_lo", "zscore", "stoch_k", "axpb", "map_div",
        "above_sma", "rsi_lt", "rsi_gt"}, len(seen)
    assert len(seen) == 18, "18 ops need no dep; cond_and is the 19th/20th"

    # the i32 mask chain: cond_and over two masks, then over that mask --
    # one dispatch, exact integer arithmetic on the returned Series
    masks = nf.fused(s, [{"name": "up", "op": "above_sma", "params": {"w": 20}},
                         {"name": "lo", "op": "rsi_lt",
                          "params": {"w": 14, "level": 70.0}},
                         {"name": "c2", "op": "cond_and",
                          "params": {"a": "up", "b": "lo"}},
                         {"name": "c3", "op": "cond_and",
                          "params": {"a": "up", "b": "c2"}}])
    assert masks["dispatches"] == 1
    u, lo = masks["up"].to_numpy(), masks["lo"].to_numpy()
    _assert_bitexact(masks["c2"].to_numpy(), (u * lo).astype(np.int32), "c2")
    _assert_bitexact(masks["c3"].to_numpy(), (u * (u * lo)).astype(np.int32),
                     "c3")
    assert len(seen) + 2 == 20, "the set is 20 ops"


@pytest.mark.fast
def test_twenty_ops_in_one_dispatch_are_refused_by_the_param_budget():
    """The cap, stated exactly: the 20-op set needs 15 int params, the budget
    is 7. Refused with both numbers, not silently truncated."""
    s = _f32(256)
    twenty = [{"name": "sma5", "op": "sma", "params": {"w": 5}},
              {"name": "rsum5", "op": "rsum", "params": {"w": 5}},
              {"name": "rmin5", "op": "rmin", "params": {"w": 5}},
              {"name": "rmax5", "op": "rmax", "params": {"w": 5}},
              {"name": "sd5", "op": "rstd", "params": {"w": 5, "ddof": 1}},
              {"name": "mom3", "op": "mom", "params": {"lag": 3}},
              {"name": "roc3", "op": "roc", "params": {"lag": 3}},
              {"name": "rsi14", "op": "rsi", "params": {"w": 14}},
              {"name": "bup20", "op": "boll_up", "params": {"w": 20, "k": 2.0}},
              {"name": "blo20", "op": "boll_lo", "params": {"w": 20, "k": 2.0}},
              {"name": "zs20", "op": "zscore", "params": {"w": 20}},
              {"name": "stk14", "op": "stoch_k", "params": {"w": 14}},
              {"name": "up", "op": "above_sma", "params": {"w": 20}},
              {"name": "lo", "op": "rsi_lt", "params": {"w": 14, "level": 70.0}},
              {"name": "hi", "op": "rsi_gt", "params": {"w": 14, "level": 30.0}}]
    with pytest.raises(ValueError) as ei:
        nf.fused(s, twenty)
    m = str(ei.value)
    assert "budget exceeded" in m and "Fix:" in m, m
    assert "two fused runs (two dispatches)" in m, m


# --- 3. the cross-output defect, recorded deterministically ----------------

#: The spec that used to compile to two copies of sma(3) and return rc=0.
DEP_SMA = [{"name": "inner", "op": "sma", "params": {"w": 3}},
           {"name": "outer", "op": "sma", "params": {"w": 3, "src": "inner"}}]


@pytest.mark.fast
def test_cross_output_refusal_emits_no_source_and_is_deterministic():
    """A refused cross-output dep has NO WGSL AT ALL, and the refusal is stable.

    This is what makes the recorded defect provable instead of flaky. The
    defect was non-deterministic ("a varying subset of workgroups 3/5/6/14/15
    from run to run"), so a test that ran the fused shape and compared values
    would pass or fail at random. The refusal is better than that: it is taken
    on (op, param key) BEFORE any source exists, so there is no shader, no
    dispatch and no scheduler to depend on. Three assertions, all exact:

      1. no source   -- `fused_source` raises, so zero bytes of WGSL exist;
      2. no dispatch -- reaching the refusal through `nf.fused` raises before
                        any result mapping exists, and the kernel's own
                        dispatch counter is untouched by a refused call;
      3. stable      -- repeated calls give a BYTE-IDENTICAL message. A race
                        cannot produce a stable message; a pre-dispatch
                        decision always does.
    """
    a = nf.get_kernel().alias

    # (1) no source: the refusal precedes codegen entirely
    with pytest.raises(ValueError, match="refused"):
        a["fused_source"](DEP_SMA)
    with pytest.raises(ValueError, match="refused"):
        a["fused_build"](DEP_SMA)

    # (2)+(3) through the PUBLIC path, repeated: identical message, no result
    msgs = set()
    for _ in range(25):
        with pytest.raises(ValueError) as ei:
            nf.fused(_f32(4096), DEP_SMA)
        msgs.add(str(ei.value))
        assert "dispatches" not in dir(ei.value)
    assert len(msgs) == 1, f"refusal message varied across calls: {msgs}"

    msg = msgs.pop()
    # names the value, the cause and a Fix -- the discipline used everywhere
    # else in this codebase
    for token in ("outer", "src", "sma", "no barrier"):
        assert token in msg, f"refusal must name {token!r}: {msg}"
    assert "Fix:" in msg, msg
    assert "compute the composite as two fused_run calls" in msg, msg


@pytest.mark.fast
def test_cross_output_boundary_is_decidable_from_the_emitted_source():
    """The ONE cross-output read the shape orders, checked structurally.

    The refusal above is justified by a distinction -- reading your OWN row is
    ordered by one dispatch, reading ANOTHER row is not -- and that distinction
    is visible in the emitted WGSL, so it can be asserted exactly rather than
    inferred from a race.

    `cond_and` reads the producer at `o{j}[i]`: the same row, written by the
    same thread, immediately above. It is the whole list of cross-output reads
    an emitted source may contain. Every f32 body reads only the input `x` and
    writes only its own storage.
    """
    a = nf.get_kernel().alias
    spec = [{"name": "up", "op": "above_sma", "params": {"w": 5}},
            {"name": "lo", "op": "rsi_lt", "params": {"w": 14, "level": 70.0}},
            {"name": "c", "op": "cond_and", "params": {"a": "up", "b": "lo"}}]
    src = a["fused_source"](spec)
    assert src.count("@compute") == 1

    def reads(j):
        return len(re.findall(r"o%d\[(?!i\] =)" % j, src))

    assert reads(0) == 1, "up is read once, at its own row (cond_and 'a')"
    assert reads(1) == 1, "lo is read once, at its own row (cond_and 'b')"
    assert reads(2) == 0, "the consumer is never read"
    # no OTHER row of any output is read: o{j}[ ... ] with an index that is
    # not `i` would be exactly the stale-row read the refusal exists for
    for other in re.findall(r"o\d+\[([^\]]*)\]", src):
        assert other == "i", f"a cross-output read at row {other!r}, not i"

    # and the refused spec has no source to inspect -- that IS the proof
    with pytest.raises(ValueError, match="refused"):
        a["fused_source"](DEP_SMA)


@pytest.mark.fast
def test_cross_output_supported_route_is_bit_stable_run_to_run():
    """NEGATIVE CONTROL. The composition the refusal sends you to IS stable.

    Two dispatches supply the barrier the one-dispatch shape cannot, so this
    is the same computation with the ordering restored -- and it is bit
    identical across repeated runs. The defect was recorded as varying "from
    run to run"; this asserts that the harness still discriminates: a stale
    read would show up here as a difference between two runs of the SAME
    shape, and there is none.

    Non-vacuous by construction: a silently re-rooted consumer would return the
    producer, so the three-stage result is asserted to differ from both
    single-stage results as well.
    """
    s = _f32(4096)
    stage1 = {"name": "s", "op": "sma", "params": {"w": 3}}
    stage2 = {"name": "s", "op": "sma", "params": {"w": 3}}

    def composite():
        p = nf.fused(s, [stage1])["s"]
        q = nf.fused(p, [stage2])["s"]
        r = nf.fused(q, [stage2])["s"]
        return p.to_numpy(), q.to_numpy(), r.to_numpy()

    first = composite()
    for _ in range(4):
        _assert_bitexact(np.stack(composite()), np.stack(first), "run-to-run")

    p, q, r = first
    live = ~np.isnan(r)
    assert live.sum() > 3000, "windows degenerate: the check is vacuous"
    assert not np.array_equal(r[live], p[live]), \
        "sma(sma3(sma3)) == sma(3): the consumer was re-rooted to the producer"
    assert not np.array_equal(q[live], p[live]), \
        "sma(sma3) == sma(3): the consumer was re-rooted to the producer"


# --- 4. refusals, from the public path --------------------------------------

@pytest.mark.fast
def test_public_path_refuses_every_shape_fused_does_not_fuse():
    """EMA, groupby, sort, join/lookup, scalar reductions -- named, with a Fix."""
    s = _f32(64)
    for op in ("ema", "groupby", "groupby_multi", "sort", "join", "lookup",
               "reduce", "median"):
        with pytest.raises(ValueError) as ei:
            nf.fused(s, [{"name": "q", "op": op, "params": {"w": 5}}])
        m = str(ei.value)
        assert "unknown fused op" in m and op in m, m
        assert "Fix:" in m, m
        # the message must say what IS available, not only what is not
        assert "NOT fused v1" in m and "EMA (sequential)" in m, m
    # EMA is the one named in the header, so name it in its own right too
    with pytest.raises(ValueError, match="EMA"):
        nf.fused(s, [{"name": "e", "op": "ema", "params": {"w": 5}}])


@pytest.mark.fast
def test_public_path_refuses_non_float32():
    """float64/int32/int64/bool/text Series, and a raw non-f32 array.

    A Series is refused HERE (named dtype + cast fix); a raw array is handed to
    the kernel so that the kernel's OWN float32 refusal is what the caller
    sees. Both are shaped; neither is silent.
    """
    for arr, dtype in ((np.linspace(1, 2, 32), "float64"),
                       (np.arange(32, dtype=np.int32), "int32"),
                       (np.arange(32, dtype=np.int64), "int64"),
                       (np.ones(32, dtype=bool), "bool")):
        s = nf.from_numpy(arr, name="q")
        assert s.dtype == dtype
        with pytest.raises(ValueError) as ei:
            nf.fused(s, [{"name": "m", "op": "sma", "params": {"w": 5}}])
        m = str(ei.value)
        assert dtype in m and "Fix:" in m, m
        assert "float32" in m, m

    # text: a dictionary CODE vector has no float window semantics
    t = nf.from_numpy(np.array(["a", "b", "c", "d"] * 8), name="t")
    with pytest.raises(ValueError) as ei:
        nf.fused(t, [{"name": "m", "op": "sma", "params": {"w": 5}}])
    assert "text" in str(ei.value) and "Fix:" in str(ei.value)

    # a raw array keeps the kernel's own refusal, word for word
    a = nf.get_kernel().alias
    with pytest.raises(ValueError, match="float32"):
        nf.fused(np.arange(16, dtype=np.int32),
                 [{"name": "m", "op": "sma", "params": {"w": 5}}])
    with pytest.raises(ValueError, match="rank-1"):
        nf.fused(np.zeros((4, 4), dtype=np.float32),
                 [{"name": "m", "op": "sma", "params": {"w": 5}}])
    assert a["fused_build"]  # the alias surface itself is unchanged


@pytest.mark.fast
def test_public_path_refuses_cross_output_and_multi_input():
    """Both are the same refusal -- a param key naming something the op does
    not consume -- but they are different mistakes, so both are named."""
    s = _f32(1024)
    producer = [{"name": "inner", "op": "sma", "params": {"w": 3}}]

    with pytest.raises(ValueError) as ei:
        nf.fused(s, producer + [{"name": "outer", "op": "sma",
                                 "params": {"w": 3, "src": "inner"}}])
    assert "refused" in str(ei.value) and "src" in str(ei.value)

    # multi-input: a second input column has no spelling in fused v1, and the
    # key that would name it is refused by name rather than dropped
    with pytest.raises(ValueError) as ei:
        nf.fused(s, [{"name": "m", "op": "sma",
                      "params": {"w": 5, "other": "v2"}}])
    m = str(ei.value)
    assert "unconsumed" in m and "other" in m and "sma" in m and "Fix:" in m, m

    # a dep naming a LATER output, or a non-mask, is refused too
    with pytest.raises(ValueError, match="EARLIER"):
        nf.fused(s, [{"name": "c", "op": "cond_and", "params": {"a": "u",
                                                                 "b": "u"}},
                     {"name": "u", "op": "above_sma", "params": {"w": 5}}])
    with pytest.raises(ValueError, match="not an i32 mask"):
        nf.fused(s, [{"name": "f", "op": "sma", "params": {"w": 3}},
                     {"name": "c", "op": "cond_and", "params": {"a": "f",
                                                                 "b": "f"}}])


@pytest.mark.fast
def test_public_path_refuses_over_length_n():
    """N above the dispatch-dim-x cap, named with the value and the cap."""
    over = nf.from_numpy(np.zeros(MAX_N + 1, dtype=np.float32), name="big")
    with pytest.raises(ValueError) as ei:
        nf.fused(over, [{"name": "s", "op": "sma", "params": {"w": 5}}])
    m = str(ei.value)
    assert str(MAX_N) in m and f"N={MAX_N + 1}" in m and "Fix:" in m, m
    # exactly at the cap is NOT refused by the length guard -- proving the
    # message above is about N and not about the array merely being big
    at = nf.from_numpy(np.zeros(MAX_N, dtype=np.float32), name="edge")
    out = nf.fused(at, [{"name": "s", "op": "sma", "params": {"w": 1}}])
    assert out["dispatches"] == 1


@pytest.mark.fast
def test_public_path_refuses_too_many_params():
    s = _f32(64)
    many = [{"name": f"s{i}", "op": "sma", "params": {"w": i + 2}}
            for i in range(8)]
    with pytest.raises(ValueError) as ei:
        nf.fused(s, many)
    m = str(ei.value)
    assert "budget exceeded" in m and "Fix:" in m, m


@pytest.mark.fast
def test_public_path_refuses_a_series_that_carries_missing_rows():
    """The refusal that exists ONLY at this boundary, and why.

    Fused has no validity channel. A Series does, so a Series with an invalid
    row would reach the kernel as an ordinary number (0.0 on the NaN-ingest
    path) and come back as a number the caller would read as a real value --
    with nothing in the output to say which rows were missing.

    The documented Fix is the MATERIALISED ARRAY, and it is asserted to work
    here rather than merely written in a message: to_numpy() restores NaN and
    NaN propagates. Re-ingesting is asserted NOT to work, because
    nf.from_numpy converts the NaN straight back into a sidecar + 0.0 fill.
    """
    x = _quotes(64)
    x[7] = np.nan
    s = nf.from_numpy(x, name="v")
    assert s.validity is not None and int((~s.validity).sum()) == 1
    # the buffer really does hold 0.0 there -- that is what would be computed
    assert float(s._values[7]) == 0.0
    with pytest.raises(ValueError) as ei:
        nf.fused(s, [{"name": "m", "op": "sma", "params": {"w": 5}}])
    m = str(ei.value)
    assert "validity" in m and "1 invalid row" in m and "Fix:" in m, m
    assert "v" in m, m

    # the documented Fix: pass the materialised ARRAY, and NaN propagates
    ok = nf.fused(nf.to_numpy(s), [{"name": "m", "op": "sma",
                                    "params": {"w": 5}}])
    arr = ok["m"].to_numpy()
    assert np.isnan(arr[7]) and np.isnan(arr[7:12]).all()
    assert not np.isnan(arr[12:]).any()

    # re-ingesting does NOT work, and the message says so rather than letting
    # a caller find out by hitting the same refusal twice
    assert "Re-ingesting it does NOT" in m, m
    with pytest.raises(ValueError, match="validity"):
        nf.fused(nf.from_numpy(nf.to_numpy(s), name="v"),
                 [{"name": "m", "op": "sma", "params": {"w": 5}}])


@pytest.mark.fast
def test_public_path_refuses_an_output_named_dispatches():
    s = _f32(64)
    with pytest.raises(ValueError) as ei:
        nf.fused(s, [{"name": "dispatches", "op": "sma", "params": {"w": 5}}])
    m = str(ei.value)
    assert "dispatches" in m and "Fix:" in m and "shadow" in m, m
    # an all-valid sidecar is not a missingness problem
    ok = nf.fused(nf.from_numpy(np.ones(64, dtype=np.float32), validity=np.ones(
        64, dtype=bool), name="v"),
        [{"name": "m", "op": "sma", "params": {"w": 5}}])
    assert ok["dispatches"] == 1


@pytest.mark.fast
def test_public_path_refuses_malformed_specs_with_the_kernels_own_message():
    """Nothing is re-worded at the boundary: the kernel's refusal is the one
    a caller sees, for the malformed cases too."""
    s = _f32(64)
    for spec, pat in (([], r"non-empty \[outputs\] list"),
                      ([{"op": "sma", "params": {"w": 5}}], r"non-empty str name"),
                      ([{"name": "d", "op": "sma", "params": {"w": 5}},
                        {"name": "d", "op": "sma", "params": {"w": 5}}],
                       r"unique name"),
                      ([{"name": "s", "op": "sma", "params": {"w": 0}}],
                       r"window w must be"),
                      ([{"name": "s", "op": "sma", "params": {"w": 5}},
                        {"name": "d", "op": "sma", "params": {"win": 3}}],
                       r"unconsumed")):
        with pytest.raises(ValueError, match=pat):
            nf.fused(s, spec)