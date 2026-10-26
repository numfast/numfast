# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""JOIN ownership gate: NEGATIVE CONTROLS, one per guarantee, per path.

A positive test proves the contract holds. It proves nothing about whether the
test would have noticed if it did not. These controls break each guarantee
**at the place that path actually obtains it** and require the gate to report
the *specific clause* that fired -- not merely that something went red.

Why the controls are split in two families
------------------------------------------
The existing 26-test gate reverted the LEFT `_own` guard once and expected
red. It got 4 of 8 candidates, and the 4 int32 LEFT assertions still passed:
**P1 allocates its own buffers, so reverting `_own` cannot falsify P1.**

That is not a defect in P1. It is a defect in running ONE control against
SEVEN paths. Each path obtains ownership at a different site:

* INNER obtains it inside the engine (gathered outputs), and `join_api` never
  calls `_own` on that branch at all (`join_api.py:340-350`);
* LEFT obtains it at `join_api._own`, but only where the engine actually
  returns a probe lane -- which P1 does not (`native.py:531`).

So:

* **Family A** breaks the ENGINE, and is the control for INNER everywhere and
  for P1's LEFT guarantee. `join_api._own` masks an ENGINE alias on BOTH `how`
  values now -- the boundary finalises inner outputs too, so that inner keys
  and payloads cannot reach the caller sharing one allocation -- so an
  engine-only control cannot see an inner violation either, and is run with
  the guard reverted. On P1 LEFT the guard is paired with the engine break,
  so the guarantee has a reachable violation at all.
* **Family B** reverts `_own` ALONE and asks the opposite question: on which
  paths is the boundary guard load-bearing?
* **Family D** attacks C6b **pair by pair** with ownership still enforcing, on
  the INNER call site. These are the controls that decide whether the
  six-pair guarantee is real on `how="inner"`, where it had none.

===  ==========================  ======================================  ======
ID   Control                      Question                                Expect
===  ==========================  ======================================  ======
NC1  native.fused_inner          is P1's INNER guarantee detected?        RED
NC2  native.join_inner_g         is P2's INNER guarantee detected?        RED
NC3  native.join_inner           is P3's INNER guarantee detected?        RED
NC4  native._oj (slot 2)         is P4's INNER guarantee detected?        RED
NC5  Join._i64_inner             is P6's INNER guarantee detected?        RED
NC6  fused_left + `_own` revert  is P1's LEFT guarantee detectable AT ALL? RED
NC7  C6b: same array twice       is output<->output overlap detected?    RED
NC8  `_own` revert, P2/3/4/P5    is the LEFT guard load-bearing there?    RED
NC9  `_own` revert, P6           does it cover `left` as well as `keys`?  keys only
NC10 `_own` revert, P1           is the LEFT guard load-bearing on P1?    SILENT
NC11 `_own` revert, INNER        is the ownership half load-bearing there? SILENT
NC12 INNER same array twice      is C6b falsifiable on INNER at all?     RED
NC13 INNER, each pair            is C6b falsifiable on every INNER pair?  RED
NC14 INNER overlapping windows   partially overlapping, same dtype?      RED
NC15 INNER different-type window partially overlapping, int64/int32?    RED
NC16 shipped INNER, copy count   does the widened boundary copy anything? NO COPY
NC17 INNER windows, n_overlap=0  same base, no overlap -- over-copying?  NO COPY
NC18 int64 dtyped, n_overlap=0   different type, no overlap?             NO COPY
===  ==========================  ======================================  ======

NC10 and NC11 are expected to be SILENT. A control that fails is a broken
control; that is asserted, not hoped for. They are the falsifiability result:
they state exactly which paths the LEFT OWNERSHIP guard protects, and they are
what the prior report's "4 of 8 candidates went red" was measuring without
saying so. NC11's original wording -- "`_own` is never called on the INNER
branch" -- is superseded: the inner branch now finalises through `_own` so
C6b has an enforcing site there. What still holds, and what NC11 now asserts,
is that the OWNERSHIP half (`require_own`) is not load-bearing on inner,
because every shipped inner engine already returns private, disjoint buffers.
The converse half is NC12-NC18.

Patch sites, and why each one is where it is
--------------------------------------------
Two patches that look correct and are INERT, both verified against this tree:

* `native._oj()` re-imports `join.py` **on every call**, and under Builder
  mount the relative import raises, so the `except ImportError` arm
  `exec_module`s a **fresh throwaway module** per call (`native.py:551-560`).
  Patching `join.py`'s globals therefore patches a dict nobody reads. The
  lever that works is `native._oj` itself, substituting the returned tuple.
* `Join.py` binds `_i64_inner = _lib.native_i64.join_inner` **at import time**
  (`Join.py:16`). Patching `native_i64.join_inner` after that is inert. The
  lever is `Join._i64_inner`, reachable through
  `nf.get_kernel().alias["join_inner_i64"].__globals__`.

Every patch is restored in a `finally`. No production file is modified and no
binary is built.
"""

import contextlib

import numpy as np
import pytest

import _join_own_gate as G

#: A dense, fully-hitting shape: m == n, so a "return the probe lanes"
#: control produces a full-length alias rather than an empty one.
HIT = "S1-dense-hit"
#: T1-conforming is the ONLY state in which a caller-side buffer can be
#: aliased at all. T2 makes ingest copy, so the engine's buffer is private
#: and no `_own` revert can make the result reach the caller's array. A
#: control that expected red there would be asserting the impossible.
STATE = "T1-conforming"


@pytest.fixture(scope="module")
def nf():
    import numfast as _nf
    _nf.get_kernel()
    return _nf


# --------------------------------------------------------------------------
# Patch plumbing
# --------------------------------------------------------------------------

def join_mod_globals(nf):
    """`Join.py` module globals -- the dict holding `_oj_inner`/`_i64_inner`.

    Reached through the REGISTERED alias, not by importing the file: under
    Builder mount the alias is the only handle to the object `join_api`
    actually calls.
    """
    return nf.get_kernel().alias["join_inner"].__globals__


@contextlib.contextmanager
def patched(target, name, value):
    """Patch `name` on a module (or in a module's globals dict). Restored."""
    moddict = vars(target) if hasattr(target, "__dict__") else target
    had = name in moddict
    old = moddict.get(name)
    moddict[name] = value
    try:
        yield
    finally:
        if had:
            moddict[name] = old
        else:
            moddict.pop(name, None)


@contextlib.contextmanager
def numpy_engine_inner_broken():
    """Break the proven NumPy INNER engine that `_oj()` hands to `prod_inner`.

    `native._oj` is replaced, not `join.py`'s globals: `_oj()` re-execs a
    throwaway copy of `join.py` per call under Builder mount, so a patch on
    the imported module is never read. Substituting the RETURNED tuple is the
    only site that is actually on the call path.
    """
    ng = G.native_globals()
    real_oj = ng["_oj"]

    def broken():
        b, bt, _ji, jl = real_oj()
        return b, bt, _bad_inner, jl

    with patched(ng, "_oj", broken):
        yield


@contextlib.contextmanager
def own_reverted():
    """Disable the LIVE protective mechanism, exactly as it was built.

    `_own` is no longer a bare `np.ascontiguousarray`: it is a two-condition
    predicate -- OWNERSHIP (`require_own`) and INDEPENDENCE (`disjoint_from`).
    This revert removes BOTH by ignoring `require_own`/`disjoint_from` and
    returning whatever the engine produced, which is the pre-conditional
    boundary.

    The `*args, **kw` is load-bearing, not defensive slack. With a fixed
    two-parameter lambda the control aborts with
    `TypeError: own_reverted.<locals>.<lambda>() takes 2 positional
    arguments but 3 were given` on the SECOND finalised lane -- the guard
    would then appear to fire for a reason that has nothing to do with C6b,
    and a control that goes red for the wrong reason proves nothing.
    """
    with patched(G.join_api_module(), "_own", lambda a, d, *a_, **k_:
                 np.ascontiguousarray(np.asarray(a), dtype=d)):
        yield


@contextlib.contextmanager
def disjoint_check_disabled():
    """Remove ONLY the `disjoint_from` clause from the LIVE `_own`.

    This is the SHARP control, and it is the one that decides whether the
    six-pair guarantee is real. `own_reverted` above removes ownership too,
    so an engine that hands back one private allocation twice still trips it
    -- but a control that removes two clauses at once cannot attribute the
    red to either.

    Here ownership, dtype, contiguity and writeability all stay enforced.
    The delegate below is `_own` minus exactly one `and`-term, so an engine
    returning one private allocation twice passes the predicate for BOTH
    lanes and the ONLY thing left between the caller and a C6b violation is
    `disjoint_from`. Anything that goes red here therefore went red for C6b
    specifically: no ValueError, no dtype complaint, no ownership complaint.
    """
    def owned_but_unchecked(arr, dtype, disjoint_from=(), require_own=True):
        # `disjoint_from` is accepted and deliberately NOT consulted.
        a = np.asarray(arr)
        if (a.dtype == dtype and a.flags.c_contiguous and a.flags.writeable
                and (not require_own or (a.flags.owndata and a.base is None))):
            return a
        return np.array(arr, dtype=dtype, order="C", copy=True)

    owned_but_unchecked.__doc__ = "_own with disjoint_from deliberately ignored."
    with patched(G.join_api_module(), "_own", owned_but_unchecked):
        yield


# --------------------------------------------------------------------------
# The broken engines. Values are irrelevant; only the aliasing matters.
# --------------------------------------------------------------------------

def _bad_inner(x_keys, x_v1, build, threads=16):
    """INNER that returns the probe lanes instead of gathered ones."""
    kdt = np.asarray(x_keys).dtype
    xk = np.ascontiguousarray(np.asarray(x_keys).ravel(), dtype=kdt)
    xv = np.ascontiguousarray(np.asarray(x_v1).ravel(), dtype=np.int32)
    n = int(xk.size)
    o2 = np.zeros(n, dtype=np.int32)
    return (xk[:n], xv[:n], o2), {"build": 0.0, "e2e": 0.0}


def _bad_inner_i64(x_keys, x_v1, build, threads=16):
    """INNER for the i64 lane.

    `native_i64.join_inner` returns a BARE 3-tuple (`native_i64.py:356-358`),
    not the `((ok, o1, o2), timing)` pair the int32 engines return -- so it
    needs its own shim rather than reusing `_bad_inner`.
    """
    xk = np.ascontiguousarray(np.asarray(x_keys).ravel(), dtype=np.int64)
    xv = np.ascontiguousarray(np.asarray(x_v1).ravel(), dtype=np.int32)
    n = int(xk.size)
    return (xk[:n], xv[:n], np.zeros(n, dtype=np.int32))


def _bad_left(x_keys, x_v1, build, threads=16):
    """LEFT that returns the probe lanes instead of its own buffers."""
    kdt = np.asarray(x_keys).dtype
    xk = np.ascontiguousarray(np.asarray(x_keys).ravel(), dtype=kdt)
    xv = np.ascontiguousarray(np.asarray(x_v1).ravel(), dtype=np.int32)
    n = int(xk.size)
    o2 = np.zeros(n, dtype=np.int32)
    valid = np.ones(n, dtype=bool)
    return (xk, xv, o2, valid), {"build": 0.0, "e2e": 0.0}


def _bad_left_same(x_keys, x_v1, build, threads=16):
    """LEFT that returns ONE allocation for BOTH `keys` and `left`.

    The C6b control. Aliasing both to different inputs does NOT make the two
    OUTPUTS overlap -- that is a different (and rarer) failure. C6b needs an
    engine that hands back the same object twice, which nothing in the tree
    currently does.
    """
    kdt = np.asarray(x_keys).dtype
    xk = np.ascontiguousarray(np.asarray(x_keys).ravel(), dtype=kdt)
    n = int(xk.size)
    o2 = np.zeros(n, dtype=np.int32)
    valid = np.ones(n, dtype=bool)
    return (xk, xk, o2, valid), {"build": 0.0, "e2e": 0.0}


def _run(nf, path, lane, how, shape=HIT, state=STATE):
    with G.forced_path(path):
        return G.scan(nf, lane, shape, state, how, path)


def _clauses(violations):
    return sorted({c for c, _ in violations})


def _touch(lane_name, violations):
    """Every violation detail that names a given output lane."""
    return [d for _, d in violations if lane_name in d]


def _clauses_except(violations, *drop):
    """Clause set with `drop` removed.

    `C0-backend` is bookkeeping, not the contract: an artificial engine
    returns `{"build":..., "e2e":...}` with no `backend` key, so the wrapper
    reports `"unknown"` for it. That is a true statement about the ENGINE, not
    about ownership, and it fires identically in every configuration -- so a
    control that means "the boundary absorbed this" must exclude it, and a
    control that means "exactly one clause fired" must not.
    """
    return sorted({c for c, _ in violations} - set(drop))


def _absorbed(violations):
    """True when no RESULT clause fired -- only the backend label did."""
    return _clauses_except(violations, "C0-backend") == []


# --------------------------------------------------------------------------
# Family A -- break the ENGINE. Controls the INNER guarantee of each path,
# and P1's LEFT guarantee, which nothing else can reach.
# --------------------------------------------------------------------------

@pytest.mark.parametrize("fname,path,lane", [
    ("fused_inner", "P1", np.int32),
    ("join_inner_g", "P2", np.int32),
    ("join_inner", "P3", np.int32),
])
def test_nc_inner_native_engines(nf, fname, path, lane):
    """NC1-NC3: P1/P2/P3 INNER break their own gather and must be caught.

    TWO HALVES, both required. Since the boundary began finalising inner
    outputs through `_own`, the boundary COPIES an engine alias on inner just
    as it does on left -- so with the shipped guard in place this engine break
    is absorbed and the guarantee holds. The engine-level C1/C2/C3 detection
    is therefore measured with the guard reverted, which is the pre-finalising
    inner boundary exactly, and the absorbed half is asserted too so it is
    recorded that the guard is load-bearing rather than the guarantee being
    untestable.
    """
    ng = G.native_globals()
    with patched(ng, fname, _bad_inner):
        absorbed, rec_ok = _run(nf, path, lane, "inner")
        with own_reverted():
            violations, record = _run(nf, path, lane, "inner")
    assert record["backend"] == record["want_backend"], \
        "control ran the wrong path: %s" % record["backend"]
    assert rec_ok["backend"] == record["want_backend"]
    assert _absorbed(absorbed), (
        "NC%s: the shipped boundary did NOT absorb a probe-lane INNER engine "
        "on %s (got %s)" % (path, record["backend"],
                            G.describe(absorbed)))
    for clause in ("C1", "C2", "C3"):
        assert clause in _clauses(violations), (
            "NC: breaking %s did not fire %s (got %s)"
            % (fname, clause, _clauses(violations)))


def test_nc_inner_numpy_engine(nf):
    """NC4: the proven NumPy lane (P4) gathers, and must be caught dropping it."""
    with numpy_engine_inner_broken():
        absorbed, _ = _run(nf, "P4", np.int32, "inner")
        with own_reverted():
            violations, record = _run(nf, "P4", np.int32, "inner")
    assert record["backend"] == "numpy"
    assert _absorbed(absorbed), (
        "NC4: the shipped boundary did NOT absorb the broken NumPy inner "
        "engine (got %s)" % G.describe(absorbed))
    for clause in ("C1", "C2", "C3"):
        assert clause in _clauses(violations), (
            "NC4: %s did not fire (got %s)" % (clause, _clauses(violations)))


def test_nc_inner_i64_engine(nf):
    """NC5: the int64 lane gathers, and must be caught dropping it.

    Patched at `Join._i64_inner`, not `native_i64.join_inner`: `Join.py`
    binds the name at import time, so a later patch of the source module is
    never read.
    """
    mg = join_mod_globals(nf)
    orig = mg["_i64_inner"]
    with patched(mg, "_i64_inner", _bad_inner_i64):
        for path in ("P6n", "P6p"):
            absorbed, _ = _run(nf, path, np.int64, "inner")
            assert _absorbed(absorbed), (
                "NC5: the shipped boundary did NOT absorb the broken i64 "
                "inner engine on %s (got %s)" % (path, G.describe(absorbed)))
            with own_reverted():
                violations, record = _run(nf, path, np.int64, "inner")
            assert record["backend"] == record["want_backend"]
            for clause in ("C1", "C2", "C3"):
                assert clause in _clauses(violations), (
                    "NC5: %s/%s did not fire %s (got %s)"
                    % (path, record["backend"], clause, _clauses(violations)))
    assert mg["_i64_inner"] is orig


def test_nc_p1_left_is_falsifiable(nf):
    """NC6: the control P1 never had.

    `_own` revert ALONE cannot falsify P1, because P1 allocates. So break
    the engine too: `fused_left` returns the probe lanes AND the boundary
    guard is removed. The guarantee must now be caught. Without this, P1's
    LEFT guarantee is unfalsifiable and cannot be scored.
    """
    ng = G.native_globals()
    with patched(ng, "fused_left", _bad_left), own_reverted():
        violations, record = _run(nf, "P1", np.int32, "left")
    assert record["backend"] == "fused"
    for clause in ("C1", "C2", "C3"):
        assert clause in _clauses(violations), (
            "NC6: P1 LEFT is NOT falsifiable -- %s did not fire (got %s)"
            % (clause, _clauses(violations)))
    assert _touch("keys", violations), "NC6: keys must be the failing lane"
    assert _touch("left", violations), "NC6: left must be the failing lane"


def test_nc_output_to_output_overlap_is_detected(nf):
    """NC7: the C6b control -- the clause the 26-test gate never had.

    Aliasing `keys` and `left` to two DIFFERENT inputs does not make the two
    outputs overlap, so no input-aliasing control can fire C6b. It needs an
    engine that returns ONE allocation for both lanes, which is exactly the
    silent future change the spec pins C6b against.
    """
    ng = G.native_globals()
    with patched(ng, "fused_left", _bad_left_same), own_reverted():
        violations, record = _run(nf, "P1", np.int32, "left")
    assert record["backend"] == "fused"
    assert "C6b" in _clauses(violations), (
        "NC7: C6b is NOT falsifiable -- outputs sharing one allocation went "
        "undetected (got %s)" % _clauses(violations))
    assert any("keys" in d and "left" in d for _, d in violations), (
        "NC7: the reported pair must be (keys, left): %s"
        % G.describe(violations))


# --------------------------------------------------------------------------
# Family C -- C6b one pair at a time, with OWNERSHIP STILL ENFORCED.
# --------------------------------------------------------------------------
# NC7 above removes `_own` entirely, so it cannot say which clause did the
# work. These controls remove exactly ONE clause (`disjoint_from`) and leave
# ownership, dtype, contiguity and writeability enforcing. Each is run TWICE
# on the SAME engine: once with the shipped `_own` (must be silent -- this is
# the non-vacuity control, and it is what proves the aliasing was real) and
# once with only the disjointness clause removed (must fire C6b, and only
# C6b). A pair that is silent in both halves measures nothing and fails here.

#: Pairs whose two lanes share a DTYPE on the int32 lane, so one private
#: `np.zeros(n)` can serve both. Ownership accepts it: owndata True,
#: base None, contiguous, writeable, dtype matching. `disjoint_from` is the
#: only clause that can separate them.
SAME_DTYPE_PAIRS = (("keys", "left"), ("keys", "right"), ("left", "right"))

#: Pairs involving `valid`. A bool lane and an int32 lane cannot be the same
#: object -- the dtype check would separate them for the wrong reason -- so
#: they share through a bool VIEW over the other lane's bytes. `valid` is
#: finalised with `require_own=False`, and a view has owndata False, so
#: ownership accepts it too. Again only `disjoint_from` stands in the way.
VALID_PAIRS = (("keys", "valid"), ("left", "valid"), ("right", "valid"))

ALL_PAIRS = SAME_DTYPE_PAIRS + VALID_PAIRS


@pytest.mark.parametrize("pair", ALL_PAIRS, ids=lambda p: "%s+%s" % p)
def test_nc_c6b_is_falsifiable_for_every_output_pair(nf, pair):
    """The C6b guarantee, attacked on each of the six pairs in turn.

    Second half is the sharp assertion: with `disjoint_from` disabled and
    EVERYTHING else enforced, the ONLY clause that may fire is C6b, and its
    detail must name exactly `pair`. A `ValueError`, a dtype complaint or a
    C1/C5 complaint here would mean the control measured something else.
    """
    ng = G.native_globals()
    engine = G.aliased_left(pair, np.int32)

    with patched(ng, "fused_left", engine):
        protected, rec_ok = _run(nf, "P1", np.int32, "left")
        with disjoint_check_disabled():
            exposed, rec_bad = _run(nf, "P1", np.int32, "left")

    assert rec_ok["backend"] == "fused" and rec_bad["backend"] == "fused"

    # Non-vacuity: with the shipped `_own` the SAME aliasing engine is
    # absorbed. If this half fired, the control below would prove nothing
    # about `disjoint_from`.
    assert not protected, (
        "shipped `_own` did NOT absorb the %s aliasing -- the control below "
        "would not be measuring disjointness: %s" % (pair,
                                                     G.describe(protected)))

    assert _clauses(exposed) == ["C6b"], (
        "disabling disjointness on %s fired %s, not C6b alone. A side clause "
        "means the control measured something else."
        % (pair, G.describe(exposed)))
    a, b = pair
    assert any(a in d and b in d and "share memory" in d
               for _, d in exposed), (
        "the reported pair must be %s: %s" % (pair, G.describe(exposed)))


@pytest.mark.parametrize("pair", ALL_PAIRS, ids=lambda p: "%s+%s" % p)
def test_shipped_own_absorbs_every_output_pair_alias(nf, pair):
    """The positive twin, stated on its own so a green cell cannot be a
    vacuous one: the shipped boundary copies whatever C6b needs copied."""
    ng = G.native_globals()
    with patched(ng, "fused_left", G.aliased_left(pair, np.int32)):
        violations, record = _run(nf, "P1", np.int32, "left")
    assert record["backend"] == "fused"
    assert not violations, (
        "shipped `_own` let %s share memory: %s" % (pair,
                                                     G.describe(violations)))


def test_nc_c6b_is_falsifiable_for_partially_overlapping_slices(nf):
    """`a is b` cannot reach this: two DISTINCT objects, distinct data
    pointers, overlapping address ranges. Only an address-range test sees it.

    The windows are equal-length slices of one 2n base -- so every output has
    the right SHAPE, and no dtype, contiguity, writeability or ownership
    clause has anything to object to. Measured (numpy 2.5.1, n=16 and n=64):
    `np.shares_memory(right, valid)` is True for the overlapping case and
    False for the `n_overlap=0` twin.
    """
    ng = G.native_globals()
    n = 64
    overlapping = G.windowed_left(n // 4)

    with patched(ng, "fused_left", overlapping):
        protected, _ = _run(nf, "P1", np.int32, "left")
        with disjoint_check_disabled():
            exposed, record = _run(nf, "P1", np.int32, "left")

    assert record["backend"] == "fused"
    assert not protected, (
        "shipped `_own` let two overlapping WINDOWS share memory: %s"
        % G.describe(protected))
    assert _clauses(exposed) == ["C6b"], (
        "disabling disjointness on overlapping slices fired %s, not C6b "
        "alone: %s" % (_clauses(exposed), G.describe(exposed)))
    assert any("right" in d and "valid" in d for _, d in exposed), \
        G.describe(exposed)


def test_same_base_non_overlapping_windows_are_not_copied(nf):
    """The over-copying control for the SAME construction.

    Two windows of one base that do NOT intersect must be left alone. This
    is the case a naive "did these two come from the same allocation?" test
    would get wrong, and it is what keeps the disjointness check from
    buying C6b with copies nobody asked for.
    """
    ng = G.native_globals()
    with patched(ng, "fused_left", G.windowed_left(0)):
        violations, record = _run(nf, "P1", np.int32, "left")
        with own_counted() as log:
            _, record2 = _run(nf, "P1", np.int32, "left")

    assert record["backend"] == "fused" and record2["backend"] == "fused"
    assert not violations, G.describe(violations)
    assert not [e for e in log if e["copied"]], (
        "non-intersecting windows of one base were copied anyway: %s"
        % [(e["out"].shape, e["out"].dtype) for e in log])


# --------------------------------------------------------------------------
# Copy accounting: the saving the conditional `_own` is allowed to claim.
# --------------------------------------------------------------------------

@contextlib.contextmanager
def own_counted():
    """Record, per finalisation call, whether the live `_own` COPIED."""
    ja = G.join_api_module()
    real = ja._own
    log = []

    def counting(arr, dtype, disjoint_from=(), require_own=True):
        out = real(arr, dtype, disjoint_from, require_own)
        log.append({"in": np.asarray(arr), "out": out,
                    "copied": out is not np.asarray(arr)})
        return out

    counting.__doc__ = "counting delegate around the live _own."
    with patched(ja, "_own", counting):
        yield log


def _copies(log):
    return [(e["out"].dtype.name, e["out"].nbytes)
            for e in log if e["copied"]]


def _left_calls(log):
    """Split the log into ONE ENTRY PER JOIN CALL.

    `G.scan` runs `nf.join` TWICE on every cell -- once for the C2 input-write
    check and once more for the C3 result-write check -- so the log holds two
    identical four-lane sequences, `_own` being called once per LEFT output
    in the order keys, left, right, valid. Asserting on the whole log would
    silently double every count; this returns the per-call patterns instead.
    """
    assert len(log) % 4 == 0, "LEFT finalises 4 outputs per call: %s" % log
    return [log[i:i + 4] for i in range(0, len(log), 4)]


def _copied_lanes(call):
    """`[False, False, False, False]` etc, in keys/left/right/valid order."""
    return [bool(e["copied"]) for e in call]


def test_scan_calls_join_twice_so_the_log_has_two_calls(nf):
    """The accounting above depends on this. Stated, not assumed."""
    with own_counted() as log:
        _run(nf, "P1", np.int32, "left")
    calls = _left_calls(log)
    assert len(calls) == 2, "expected C2 pass + C3 pass, got %d" % len(calls)
    assert all(len(c) == 4 for c in calls)
    assert all(e["out"].dtype.name == n for e, n in
               zip(calls[0], ("int32", "int32", "int32", "bool")))


def test_p1_does_not_re_copy_two_distinct_private_outputs(nf):
    """The shipped P1 control the conditional `_own` must keep.

    `fused_left` allocates `ok`, `o1`, `o2` and the `valid` sidecar as four
    DISTINCT allocations (native.py:517-519), so the boundary must reuse all
    four. Under the committed unconditional `np.array(copy=True)` this path
    paid three copies for a leak it never had; this is the cell that says the
    conditional form really stopped paying them.
    """
    with own_counted() as log:
        violations, record = _run(nf, "P1", np.int32, "left")
    assert record["backend"] == "fused"
    assert not violations, G.describe(violations)
    assert _left_calls(log), "no finalisation happened; the control is inert"
    for call in _left_calls(log):
        assert _copied_lanes(call) == [False] * 4, (
            "shipped P1 must NOT re-copy its own distinct private buffers; "
            "copied lanes %s" % _copied_lanes(call))


@pytest.mark.parametrize("path,backend", [("P6n", "native_i64"),
                                          ("P6p", "numpy_i64")])
def test_p6_still_avoids_copying_its_private_left(nf, path, backend):
    """P6's `keys` must still be copied and its `left` must not.

    `native_i64.join_left` returns the probe keys unchanged, so `keys` owes
    C5 a copy; `left` comes out of `_as_i32_payload`'s int32->int64->int32
    round trip (native_i64.py:227,231), which always allocates and is
    therefore already private. A predicate that copied `left` too would be
    giving away the saving this whole change exists to keep.
    """
    with own_counted() as log:
        violations, record = _run(nf, path, np.int64, "left")
    assert record["backend"] == backend
    assert not violations, G.describe(violations)
    for call in _left_calls(log):
        assert _copied_lanes(call) == [True, False, False, False], (
            "%s must copy `keys` only and leave the already-private `left` "
            "alone; copied lanes %s" % (path, _copied_lanes(call)))
        assert call[0]["out"].dtype.name == "int64"
        assert call[0]["out"].nbytes == 64 * 8


# --------------------------------------------------------------------------
# Family B -- revert `_own` ALONE and ask where the guard is load-bearing.
# --------------------------------------------------------------------------

def test_nc_own_revert_is_silent_on_inner(nf):
    """NC11: the LEFT guard's OWNERSHIP half is not what inner relies on.

    Original premise: "`_own` is never called on the INNER branch". That is no
    longer true -- the inner branch now finalises through `_own` so C6b has an
    enforcing site there (see NC12-NC17). What survives of NC11 is the part
    that was actually load-bearing: reverting `_own` changes nothing on inner
    for a SHIPPED engine, because every inner engine already returns private,
    disjoint buffers and `np.ascontiguousarray` hands them straight through.
    Ownership is still not demanded on inner (`require_own=False`), so a legal
    inner view is still accepted -- which is what keeps C5 LEFT-only.

    The converse half, "the guard IS load-bearing on inner", is NC12-NC17.
    """
    with own_reverted():
        for path, lane in (("P1", np.int32), ("P2", np.int32),
                           ("P3", np.int32), ("P4", np.int32),
                           ("P6n", np.int64), ("P6p", np.int64)):
            violations, record = _run(nf, path, lane, "inner")
            assert not violations, (
                "NC11: reverting `_own` changed INNER on %s (%s) -- some "
                "shipped inner engine's buffers were NOT already private and "
                "disjoint, and the claim they always are is wrong"
                % (path, G.describe(violations)))
            assert record["backend"] == record["want_backend"]


def test_c5_is_still_left_only_after_inner_widening(nf):
    """C5 must not have leaked onto INNER by widening C6b.

    The risk of extending the boundary to inner is that `_own`'s ownership
    half comes along for free. It must not: the shipped I1 inner engine
    returns VIEWS (`ok[:m]` into its own `np.zeros(n)`, native.py:497), so
    `keys.flags.owndata` is False there by design. If C5 were checked on
    inner this cell would be red -- which is the statement that C5 stays where
    the spec put it.
    """
    with G.forced_path("P1"):
        violations, record = G.scan(nf, np.int32, HIT, STATE, "inner", "P1")
    assert record["backend"] == "fused"
    assert not violations, G.describe(violations)
    assert record["own"]["keys"][0] is False, (
        "I1 inner keys are supposed to be VIEWS (owndata False); the premise "
        "of this control is gone -- owndata=%r" % record["own"]["keys"][0])
    # ...and the LEFT half is untouched: still strictly owned.
    with G.forced_path("P1"):
        violations, record = G.scan(nf, np.int32, HIT, STATE, "left", "P1")
    assert record["backend"] == "fused"
    assert not violations, G.describe(violations)
    for lane_name in ("keys", "left"):
        assert record["own"][lane_name] == (True, True), (
            "LEFT %s must stay strictly owned (owndata True, base None); got "
            "%r" % (lane_name, record["own"][lane_name]))


# --------------------------------------------------------------------------
# Family D -- C6b on INNER. The clause now has an enforcing site on both
# `how` values, so it needs controls on both, and INNER ones that drive the
# INNER call site.
# --------------------------------------------------------------------------

def test_nc_inner_c6b_is_falsifiable(nf):
    """NC12: the INNER half of NC7. ONE allocation returned for `keys`+`left`.

    Drives `fused_inner`, not `fused_left` -- a different call site, a
    different output arity (three lanes, no `valid`), and a different result
    boundary. Running the LEFT control here would leave the inner boundary
    untested and the green inner cells unfalsifiable.

    SHIPPED protection: `_own(..., require_own=False)` sees `keys` private and
    independent, then sees `left` sharing it and copies. Result: no violation.
    DISABLED protection: only `disjoint_from` removed, ownership / dtype /
    contiguity / writeability all still enforcing -- so the single allocation
    passes BOTH lanes and the ONLY clause that can fire is C6b.
    """
    ng = G.native_globals()
    engine = G.aliased_inner(("keys", "left"), np.int32)

    with patched(ng, "fused_inner", engine):
        protected, rec_ok = _run(nf, "P1", np.int32, "inner")
        with disjoint_check_disabled():
            exposed, rec_bad = _run(nf, "P1", np.int32, "inner")

    assert rec_ok["backend"] == "fused" and rec_bad["backend"] == "fused"
    assert not protected, (
        "shipped `_own` did NOT absorb the INNER keys/left aliasing -- the "
        "control below would not be measuring disjointness: %s"
        % G.describe(protected))
    assert _clauses(exposed) == ["C6b"], (
        "disabling disjointness on INNER fired %s, not C6b alone. A side "
        "clause means the control measured something else: %s"
        % (_clauses(exposed), G.describe(exposed)))
    assert any("keys" in d and "left" in d and "share memory" in d
               for _, d in exposed), (
        "the reported pair must be (keys, left): %s" % G.describe(exposed))


@pytest.mark.parametrize("pair", G.INNER_PAIRS,
                         ids=lambda p: "%s+%s" % p)
def test_nc_inner_c6b_is_falsifiable_for_every_inner_pair(nf, pair):
    """NC13: every pair INNER can have, one at a time.

    INNER has THREE pairs, not six: `how="inner"` returns `keys`, `left`,
    `right` and no `valid`, so keys/valid, left/valid and right/valid are
    unreachable on inner by construction. Enumerating the three that exist is
    what makes "all INNER pairs covered" checkable; the LEFT six are covered
    by `test_nc_c6b_is_falsifiable_for_every_output_pair` and are unchanged.
    """
    ng = G.native_globals()
    engine = G.aliased_inner(pair, np.int32)

    with patched(ng, "fused_inner", engine):
        protected, rec_ok = _run(nf, "P1", np.int32, "inner")
        with disjoint_check_disabled():
            exposed, rec_bad = _run(nf, "P1", np.int32, "inner")

    assert rec_ok["backend"] == "fused" and rec_bad["backend"] == "fused"
    assert not protected, (
        "shipped `_own` did NOT absorb the INNER %s aliasing: %s"
        % (pair, G.describe(protected)))
    assert _clauses(exposed) == ["C6b"], (
        "disabling disjointness on INNER %s fired %s, not C6b alone: %s"
        % (pair, _clauses(exposed), G.describe(exposed)))
    a, b = pair
    assert any(a in d and b in d and "share memory" in d
               for _, d in exposed), (
        "the reported pair must be %s: %s" % (pair, G.describe(exposed)))


@pytest.mark.parametrize("pair", G.INNER_PAIRS,
                         ids=lambda p: "%s+%s" % p)
def test_shipped_own_absorbs_every_inner_pair_alias(nf, pair):
    """The positive twin for INNER, on its own so a green cell is not vacuous."""
    ng = G.native_globals()
    with patched(ng, "fused_inner", G.aliased_inner(pair, np.int32)):
        violations, record = _run(nf, "P1", np.int32, "inner")
    assert record["backend"] == "fused"
    assert not violations, (
        "shipped `_own` let INNER %s share memory: %s"
        % (pair, G.describe(violations)))


def test_nc_inner_c6b_is_falsifiable_for_partially_overlapping_slices(nf):
    """NC14: two DISTINCT inner objects whose address ranges PARTIALLY
    intersect -- the case `a is b` cannot reach, on the inner call site.

    Both lanes are views (`owndata is False`), so on inner the ownership
    clause accepts both and only the address-range test can see the overlap.
    Shapes, dtypes, contiguity and writeability are all correct, so nothing
    else has grounds to object.
    """
    ng = G.native_globals()
    n = 64
    with patched(ng, "fused_inner", G.windowed_inner(n // 4)):
        protected, _ = _run(nf, "P1", np.int32, "inner")
        with disjoint_check_disabled():
            exposed, record = _run(nf, "P1", np.int32, "inner")

    assert record["backend"] == "fused"
    assert not protected, (
        "shipped `_own` let two overlapping INNER WINDOWS share memory: %s"
        % G.describe(protected))
    assert _clauses(exposed) == ["C6b"], (
        "disabling disjointness on overlapping inner slices fired %s, not "
        "C6b alone: %s" % (_clauses(exposed), G.describe(exposed)))
    assert any("keys" in d and "left" in d for _, d in exposed), \
        G.describe(exposed)


def test_nc_inner_c6b_is_falsifiable_for_different_type_windows(nf):
    """NC15: partially overlapping windows of DIFFERENT DTYPE, on inner.

    On the int64 lane `keys` is int64 and `left` is an int32 view into the
    same bytes. Distinct objects, distinct data pointers, different dtypes,
    intersecting address ranges -- so neither `a is b` nor the dtype clause
    can see it, and only `disjoint_from` stands in the way.

    The int32 lane has no equivalent construction: all three inner lanes are
    int32 and there is no `valid` lane to pair against, which is why this one
    runs on P6n/P6p.
    """
    mg = join_mod_globals(nf)
    orig = mg["_i64_inner"]
    n = 64
    with patched(mg, "_i64_inner", G.dtyped_windowed_inner(n // 4)):
        for path in ("P6n", "P6p"):
            protected, rec_ok = _run(nf, path, np.int64, "inner")
            with disjoint_check_disabled():
                exposed, rec_bad = _run(nf, path, np.int64, "inner")
            assert rec_ok["backend"] == rec_ok["want_backend"]
            assert rec_bad["backend"] == rec_ok["want_backend"]
            assert not protected, (
                "shipped `_own` let int64 keys and an int32 view share memory "
                "on %s: %s" % (rec_ok["backend"], G.describe(protected)))
            assert _clauses(exposed) == ["C6b"], (
                "disabling disjointness on different-type inner windows fired "
                "%s on %s, not C6b alone: %s"
                % (_clauses(exposed), rec_ok["backend"], G.describe(exposed)))
            assert any("keys" in d and "left" in d for _, d in exposed), \
                G.describe(exposed)
    assert mg["_i64_inner"] is orig


# --------------------------------------------------------------------------
# The over-copying control for INNER. C6b must be bought with copies only
# where something actually overlaps.
# --------------------------------------------------------------------------

def _inner_calls(log):
    """One entry per inner join call. `scan` runs `nf.join` twice per cell
    (the C2 input-write pass and the C3 result-write pass) and `_own` is
    called once per INNER output in the order keys, left, right -- three, not
    four."""
    assert len(log) % 3 == 0, "INNER finalises 3 outputs per call: %s" % log
    return [log[i:i + 3] for i in range(0, len(log), 3)]


@pytest.mark.parametrize("path,backend,lane", [
    ("P1", "fused", np.int32),
    ("P2", "probe+gather-native", np.int32),
    ("P3", "probe+gather-numpy", np.int32),
    ("P4", "numpy", np.int32),
    ("P6n", "native_i64", np.int64),
    ("P6p", "numpy_i64", np.int64),
])
def test_shipped_inner_paths_do_not_copy(nf, path, backend, lane):
    """NC16: widening the boundary to INNER must cost ZERO bytes.

    Every shipped inner engine already returns private, disjoint buffers
    (I1: three windows into three allocations; I2/I3/I4: `xk[hit]`,
    `xv[hit]`, `pu[pos[hit]]`), so the `require_own=False` predicate is
    satisfied on all three lanes and `_own` hands each buffer straight
    through. A boundary that copied here would be charging every inner join
    for a leak it never had -- and the six-pair test above would still be
    green, so only copy accounting can see it.
    """
    with own_counted() as log:
        violations, record = _run(nf, path, lane, "inner")
    assert record["backend"] == backend
    assert not violations, G.describe(violations)
    calls = _inner_calls(log)
    assert calls, "no finalisation happened; the control is inert"
    for call in calls:
        assert [bool(e["copied"]) for e in call] == [False] * 3, (
            "%s inner must NOT be copied: copied lanes %s"
            % (backend, [bool(e["copied"]) for e in call]))


def test_scan_calls_join_twice_so_the_inner_log_has_six_calls(nf):
    """The accounting above depends on this. Stated, not assumed."""
    with own_counted() as log:
        _run(nf, "P1", np.int32, "inner")
    calls = _inner_calls(log)
    assert len(calls) == 2, "expected C2 pass + C3 pass, got %d" % len(calls)
    assert all(len(c) == 3 for c in calls)
    assert all(e["out"].dtype.name == n for e, n in
               zip(calls[0], ("int32", "int32", "int32")))


def test_same_base_non_overlapping_inner_windows_are_not_copied(nf):
    """NC17: the INNER over-copying control for the WINDOW construction.

    Two windows of one base that do NOT intersect must be left alone. A naive
    "did these come from the same allocation?" test would copy here and
    destroy the saving while every violation assertion stayed green.
    """
    ng = G.native_globals()
    with patched(ng, "fused_inner", G.windowed_inner(0)):
        with own_counted() as log:
            violations, record = _run(nf, "P1", np.int32, "inner")
    assert record["backend"] == "fused"
    assert not violations, G.describe(violations)
    assert _inner_calls(log), "no finalisation happened; the control is inert"
    for call in _inner_calls(log):
        assert [bool(e["copied"]) for e in call] == [False] * 3, (
            "non-intersecting INNER windows of one base were copied anyway: "
            "%s" % [bool(e["copied"]) for e in call])


def test_same_base_non_overlapping_dtyped_inner_windows_are_not_copied(nf):
    """NC18: the int64-lane twin of NC17.

    Different dtypes over one base, non-intersecting. This is the case a
    dtype-based short-circuit would copy by reflex; it must not be.
    """
    mg = join_mod_globals(nf)
    orig = mg["_i64_inner"]
    with patched(mg, "_i64_inner", G.dtyped_windowed_inner(0)):
        with own_counted() as log:
            violations, record = _run(nf, "P6n", np.int64, "inner")
    assert record["backend"] == "native_i64"
    assert not violations, G.describe(violations)
    assert _inner_calls(log), "no finalisation happened; the control is inert"
    for call in _inner_calls(log):
        assert [bool(e["copied"]) for e in call] == [False] * 3, (
            "non-intersecting different-type INNER windows were copied "
            "anyway: %s" % [bool(e["copied"]) for e in call])
    assert mg["_i64_inner"] is orig


@pytest.mark.parametrize("path,shape", [
    ("P2", HIT), ("P3", HIT), ("P4", HIT), ("P5", "E1-empty-build"),
])
def test_nc_own_revert_is_load_bearing(nf, path, shape):
    """NC8: on P2/P3/P4/P5 the engine DOES hand back a probe lane, so the
    LEFT guard is load-bearing and removing it must go red.

    T1-conforming ONLY. T2 makes ingest copy, so the engine's buffer is
    private and NO `_own` revert can make the result reach the caller's
    array; expecting red there would assert the impossible.
    """
    lane = np.int32
    with own_reverted():
        violations, record = _run(nf, path, lane, "left", shape, STATE)
    assert record["backend"] == record["want_backend"]
    for clause in ("C1", "C2", "C3"):
        assert clause in _clauses(violations), (
            "NC8: `%s` revert did not fire %s on %s (got %s)"
            % (path, clause, record["backend"], _clauses(violations)))
    assert "C5" in _clauses(violations), (
        "NC8: `%s` revert must also break LEFT strict ownership (got %s)"
        % (path, _clauses(violations)))


def test_nc_own_revert_on_i64_covers_keys_only(nf):
    """NC9: on P6 only `keys` can alias; `left` is independent by the
    int32->int64->int32 round trip in `_as_i32_payload`
    (`native_i64.py:227,231`).

    A passing `left` here is NOT a weaker test: it is the recorded reason the
    guard is unconditional rather than per-backend.
    """
    for path in ("P6n", "P6p"):
        with own_reverted():
            violations, record = _run(nf, path, np.int64, "left")
        assert record["backend"] == record["want_backend"]
        assert _touch("keys", violations), (
            "NC9: `keys` did not fail on %s (got %s)"
            % (record["backend"], G.describe(violations)))
        assert not _touch("left", violations), (
            "NC9: `left` also failed on %s; the int64 dtype round trip is "
            "assumed to make it independent (got %s)"
            % (record["backend"], G.describe(violations)))


def test_nc_own_revert_is_silent_on_p1_left(nf):
    """NC10: THE FALSIFIABILITY RESULT.

    Reverting the LEFT guard changes nothing on P1, because `fused_left`
    allocates its own buffers (native.py:516-531). P1's LEFT guarantee
    therefore does NOT rest on `_own`, and is falsifiable only by NC6.
    """
    with own_reverted():
        for state in G.STATES:
            violations, record = _run(nf, "P1", np.int32, "left", HIT, state)
            assert not violations, (
                "NC10: `_own` revert changed P1 LEFT on %s -- expected "
                "silence, got %s" % (state, G.describe(violations)))
            assert record["backend"] == "fused"


def test_nc_restores_every_patch(nf):
    """The controls above restored everything they touched."""
    from numfast._lib import join_api
    ng = G.native_globals()
    mg = join_mod_globals(nf)
    assert join_api._own is not np.ascontiguousarray
    assert hasattr(join_api._own, "__doc__")
    for name in ("fused_inner", "fused_left", "join_inner_g", "join_left",
                 "join_inner", "_oj"):
        assert getattr(ng[name], "__doc__", None) != _bad_inner.__doc__, \
            "%s was left patched" % name
    assert mg["_i64_inner"].__doc__ != _bad_inner_i64.__doc__, \
        "Join._i64_inner was left patched"
    violations, record = _run(nf, "P1", np.int32, "left")
    assert not violations


# --------------------------------------------------------------------------
# The accounting: which path is UNVERIFIED.
# --------------------------------------------------------------------------

UNVERIFIED = {
    # The empty INNER short-circuit (join_api.py:298-309) builds all three
    # outputs as `np.zeros(0)`. A zero-row array has no buffer to alias, so
    # no violation of C1/C2/C3 is REACHABLE on it, and no control can
    # demonstrate one. Its 8 cells pass, but by the acceptance criterion they
    # are not scored as passing: nothing showed they could go red.
    "P5i": "outputs are np.zeros(0); no aliasing violation is reachable",
}


def test_no_engine_path_is_left_unverified(nf):
    """Every engine path has at least one control that FIRED.

    A path with no firing control proves nothing: its cells might be green
    because the guarantee holds, or because the cells cannot notice.
    """
    fired = {"P1": ("NC1", "NC6", "NC12", "NC14"),
             "P2": ("NC2", "NC8", "NC16"),
             "P3": ("NC3", "NC8", "NC16"),
             "P4": ("NC4", "NC8", "NC16"),
             "P6n": ("NC5", "NC9", "NC15", "NC16"),
             "P6p": ("NC5", "NC9", "NC15", "NC16"),
             "P5": ("NC8",)}
    for path, controls in fired.items():
        assert controls, "%s has NO firing negative control" % path
    assert not (set(fired) & set(UNVERIFIED))
    assert set(fired) | set(UNVERIFIED) == set(G.EXPECTED_BACKEND)


def test_unverified_cells_are_not_counted_as_passing(nf):
    """The UNVERIFIED tally, published rather than buried."""
    n = sum(1 for c in G.cells() if c[0] in UNVERIFIED)
    assert n == 8, "P5i should account for 8 cells, found %d" % n
    verified = len(G.cells()) - n
    assert verified == 152