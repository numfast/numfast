# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""Shared harness for the JOIN ownership gate. NOT a test module.

Holds the three things both gate modules need and neither should own:

1. the CONTRACT as data (`CONTRACT`), so a clause cannot be asserted in one
   place and contradicted in another;
2. `scan()` -- one pass returning **structured violation records** instead of
   raising, so a negative control can assert that the *specific* clause it
   broke is the one that fired, not merely that pytest went red somewhere;
3. the PATH FORCING table (spec section 5.4).

Spec: develop/issues/JOIN_OWNERSHIP_GATE_SPEC_2026-10-15.md
"""

import contextlib
import os
import sys
from pathlib import Path

import numpy as np

APP_DIR = str(Path(__file__).resolve().parents[2] / "src")

if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

INPUT_LANES = ("probe_keys", "probe_values", "build_keys", "build_values")
OUTPUT_LANES = ("keys", "left", "right", "valid")

#: The six unordered pairs of output lanes. Clause C6b.
OUTPUT_PAIRS = (("keys", "left"), ("keys", "right"), ("keys", "valid"),
                ("left", "right"), ("left", "valid"), ("right", "valid"))

#: The pairs INNER can actually have. `how="inner"` returns THREE lanes --
#: `keys`, `left`, `right` -- there is no `valid`, so three of the six pairs
#: are unreachable on INNER by construction, not by omission. Enumerated here
#: so "all pairs covered on inner" is checkable rather than asserted.
INNER_PAIRS = (("keys", "left"), ("keys", "right"), ("left", "right"))


# --------------------------------------------------------------------------
# 1. The contract, as data.
# --------------------------------------------------------------------------
#
# NUMBERING. One scheme is used by every stage of this work:
#   JOIN_OWNERSHIP_GATE_SPEC_2026-10-15.md  (the spec)
#   this harness                             (the gate)
#   test_join_ownership_gate.py             (the cells)
#   OWN_COST_AND_CONTRACT_VARIANTS_2026-10-15.md  (the audit report)
#
# The scheme is the SPEC's, C1-C6b. It was chosen over the audit report's
# C1-C7 because (a) it is the only one of the two that has an output<->output
# clause at all -- the audit's C6 was that clause, mis-numbered, and its
# "C7" (zero-copy ingest) has no counterpart here; and (b) it is the scheme
# the executable gate asserts, so the numbers in a failing test message and
# the numbers in the spec cannot drift apart.
#
# Renames applied when the audit report was brought onto this scheme:
#   audit C1 (owned by caller)  -> split: C5 for the ownership half,
#                                 C1 for the independence half. It conflated
#                                 two clauses that have two different sites.
#   audit C2 -> C2   (1:1)
#   audit C3 -> C3   (1:1)
#   audit C4 (keys/left only)   -> scope note inside C5, not a clause
#   audit C5 (inner too)        -> C1/C2/C3 on inner, plus C4
#   audit C6 (two results)      -> C6b  <-- the substantive collision
#   audit C7 (zero-copy ingest) -> C7, added to this CONTRACT

CONTRACT = {
    "C1": "every returned array is independent of every input buffer "
          "(shares_memory False, 4 outputs x 4 inputs)",
    "C2": "mutating an input cannot change any result (value level)",
    "C3": "mutating a result cannot change any input (value level)",
    "C4": "INNER-branch guarantee: independence holds on inner too; OWNERSHIP "
          "is deliberately NOT claimed there, views are allowed",
    "C5": "LEFT-branch guarantee: keys and left are strictly owned "
          "(owndata True, base None) on every path including P5. LEFT only.",
    "C6": "the four input buffers must be pairwise non-overlapping -- a "
          "PRECONDITION of C2/C3, not a guarantee the library provides",
    "C6b": "the four output arrays must not overlap each other "
           "(shares_memory False, all six unordered pairs on LEFT, the three "
           "INNER pairs on inner). Enforced at the boundary on BOTH how "
           "values.",
    "C7": "nf.from_numpy ingest stays zero-copy; to_numpy_view() is shared "
          "and read-only. An INPUT-side clause: the result matrix does not "
          "decide it, it is recorded here so the number exists in one scheme.",
}

#: Clauses recorded but never scored as failures. C4 states what INNER does
#: NOT owe; C7 is not a property of the result.
INFORMATIONAL = ("C4", "C7")


# --------------------------------------------------------------------------
# 2. Path forcing.
# --------------------------------------------------------------------------

#: path id -> the backend string nf.join MUST report on that path.
#: S8 removed P4 (pure NumPy join) and P6p (pure NumPy i64): with no NumPy
#: fallback there is no backend to force, so neither path exists any more.
EXPECTED_BACKEND = {
    "P1": "fused",
    "P2": "probe+gather-native",
    "P3": "probe+gather-numpy",
    "P6n": "native_i64",
    "P5": "none (empty input, no engine call)",
    "P5i": "none (empty input, no engine call)",
}

#: The empty short-circuit is reported identically for both how values; the
#: distinction P5 / P5i is the branch, not the label.
EMPTY_BACKEND = "none (empty input, no engine call)"


def native_globals():
    """The LIVE `native.py` module globals -- the ones `nf.join` dispatches to.

    TRAP (spec 5.3): `nf.join` resolves its kernel through `get_kernel()` at
    call time. `get_kernel(fresh=True)` returns a NEW kernel and does NOT
    install it as the singleton, so flags patched on a fresh=True kernel patch
    a module `nf.join` never calls and the backend still reads "fused". Take
    the module through `nf.get_kernel()` with NO argument.
    """
    import numfast as nf
    return (nf.get_kernel().alias["join_left"]
            .__globals__["_prod_left"].__globals__)


def loaded_binary(ng=None):
    """The binary actually resident, for the path-selection log."""
    ng = ng if ng is not None else native_globals()
    return str(ng.get("_loaded_path") or ng.get("_why"))


def join_api_module():
    """The LIVE `join_api` module object `nf.join` dispatches to.

    Resolved through `sys.modules` AT CALL TIME, never bound at import time:
    `join_api` is imported lazily inside `nf.join`, so a reference taken
    before the kernel is warm can be a different object than the one that
    later serves the join -- and a patch to it would be silently inert.
    """
    import importlib
    import numfast as nf
    nf.get_kernel()
    # `join_api` is imported lazily on the FIRST nf.join, so importing it by
    # name is what guarantees this is the object that will serve the call.
    return importlib.import_module("numfast._lib.join_api")


@contextlib.contextmanager
def forced_path(path_id):
    """Force `path_id` for the body. Restores every global it touched.

    Nothing here rebuilds a binary or changes an export. The two capability
    flags are set ONLY by `native._lib()`, and only from symbol presence;
    `nf_join_probe` and `nf_join_gather_i32` are still executed in the real
    loaded DLL on P2. What is simulated is the single precondition that
    separates a P2 host from a P1 host: absence of the fused symbols.

A cell that fails to land on the expected backend is caught by the
    `backend` assertion in `scan`, which runs on EVERY cell.
    """
    want = EXPECTED_BACKEND[path_id]
    ng = native_globals()
    # COMPLETE the capability probe BEFORE patching. `native._lib()` opens
    # with `_gather_ok, _fused_ok = None, None` and recomputes them from the
    # symbol table, and it returns early WITHOUT touching them only once the
    # DLL is already loaded and `_why != "unprobed"`. Patching the flags on a
    # cold module therefore silently loses the patch: the first join reloads
    # and rewrites them back to True. Warm the probe, then patch.
    try:
        ng["_lib"]()
    except (OSError, RuntimeError):
        pass
    saved_flags = (ng["_fused_ok"], ng["_gather_ok"])
    had_env = "NUMFAST_NATIVE_DISABLE" in os.environ
    saved_env = os.environ.get("NUMFAST_NATIVE_DISABLE")

    if path_id in ("P1", "P6n"):
        # Re-assert the real capability, so a prior forced cell in the same
        # process cannot leak into this one.
        ng["_fused_ok"] = True
        ng["_gather_ok"] = True
    elif path_id == "P2":
        ng["_fused_ok"] = False
    elif path_id == "P3":
        ng["_fused_ok"] = False
        ng["_gather_ok"] = False
    elif path_id in ("P5", "P5i"):
        pass
    else:
        raise KeyError("unknown path id %r" % (path_id,))

    info = {"path": path_id, "want_backend": want,
            "binary": loaded_binary(ng),
            "flags": (ng["_fused_ok"], ng["_gather_ok"]),
            "native_disabled": os.environ.get("NUMFAST_NATIVE_DISABLE")}

    try:
        yield info
    finally:
        ng["_fused_ok"], ng["_gather_ok"] = saved_flags
        if had_env:
            os.environ["NUMFAST_NATIVE_DISABLE"] = saved_env
        else:
            os.environ.pop("NUMFAST_NATIVE_DISABLE", None)


# --------------------------------------------------------------------------
# 3. Input shapes.
# --------------------------------------------------------------------------
# Fixed seed 42. Build keys are always unique; probe keys may repeat freely.
# All six are NON-EMPTY on both sides: every one reaches an engine.

SHAPES = ("S1-dense-hit", "S2-sparse-hit", "S3-all-miss",
          "S4-probe-repeat", "S5-probe-large", "S6-build-large")

#: The two EMPTY shapes. NOT part of the six: they short-circuit in
#: `join_api` before any engine is called, so no backend label describes them.
EMPTY_SHAPES = ("E1-empty-build", "E2-empty-probe")

STATES = ("T1-conforming", "T2-nonconforming")


def build_inputs(shape, lane_dtype, state):
    """(inputs dict of caller arrays, series tuple) for one cell.

    T1-conforming: contiguous, lane dtype, so `nf.from_numpy` is zero-copy and
    `Series._values` IS the caller's array -- the engine is handed the
    caller's buffer and CAN alias it. This is the only state where an
    ownership violation is possible.

    T2-nonconforming: strided, so ingest copies and `Series._values` is a
    private contiguous buffer the engine may keep but the caller's array
    cannot reach. This is the copy case, and it is the non-vacuity control
    for T1.
    """
    rng = np.random.default_rng(42)
    if shape == "S1-dense-hit":
        n, k = 64, 16
        pk = (np.arange(n) % k).astype(lane_dtype)
        bk = np.arange(k).astype(lane_dtype)
    elif shape == "S2-sparse-hit":
        n, k = 64, 16
        pk = np.arange(n).astype(lane_dtype)
        pk[pk % 2 == 1] += 10 ** 6
        bk = np.arange(k).astype(lane_dtype)
    elif shape == "S3-all-miss":
        n, k = 64, 16
        pk = (np.arange(n) + 10 ** 6).astype(lane_dtype)
        bk = np.arange(k).astype(lane_dtype)
    elif shape == "S4-probe-repeat":
        n, k = 64, 16
        pk = np.full(n, 3, dtype=lane_dtype)
        bk = np.arange(k).astype(lane_dtype)
    elif shape == "S5-probe-large":
        n, k = 4096, 16
        pk = (np.arange(n) % k).astype(lane_dtype)
        bk = np.arange(k).astype(lane_dtype)
    elif shape == "S6-build-large":
        n, k = 16, 4096
        pk = (np.arange(n) % 4).astype(lane_dtype)
        bk = np.arange(k).astype(lane_dtype)
    elif shape == "E1-empty-build":
        n, k = 32, 0
        pk = (np.arange(n) % 8).astype(lane_dtype)
        bk = np.zeros(0, dtype=lane_dtype)
    elif shape == "E2-empty-probe":
        n, k = 0, 16
        pk = np.zeros(0, dtype=lane_dtype)
        bk = np.arange(k).astype(lane_dtype)
    else:
        raise KeyError("unknown shape %r" % (shape,))

    pv = rng.integers(1, 101, n).astype(np.int32)
    bv = rng.integers(1, 101, k).astype(np.int32)

    if state == "T2-nonconforming":
        # Stride the probe keys and values so ingest must copy.
        pk = _stride(pk)
        pv = _stride(pv)
    elif state != "T1-conforming":
        raise KeyError("unknown state %r" % (state,))

    inputs = {"probe_keys": pk, "probe_values": pv,
              "build_keys": bk, "build_values": bv}
    return inputs


def _stride(a):
    """A strided, non-contiguous window over a private buffer."""
    base = np.zeros(a.size * 2 + 1, dtype=a.dtype)
    base[::2][:a.size] = a
    return base[::2][:a.size]


def make_series(nf, inputs):
    return (nf.from_numpy(inputs["probe_keys"], name="probe_keys"),
            nf.from_numpy(inputs["probe_values"], name="probe_values"),
            nf.from_numpy(inputs["build_keys"], name="build_keys"),
            nf.from_numpy(inputs["build_values"], name="build_values"))


# --------------------------------------------------------------------------
# 4. The scan.
# --------------------------------------------------------------------------

def _outs(res):
    return {k: res[k]._values for k in OUTPUT_LANES if k in res}


def scan(nf, lane_dtype, shape, state, how, path_id):
    """Run one cell. Return `(violations, record)`.

    `violations`: list of `(clause, detail)`. Empty means the contract holds.
    `record`: what the cell actually did, for the results log -- including
    `vacuous`, the clauses this cell COULD NOT prove because it produced no
    rows. A vacuous clause is never scored as a pass.
    """
    info = dict(forced_path_info(path_id))
    v = []
    vacuous = set()

    inputs = build_inputs(shape, lane_dtype, state)
    series = make_series(nf, inputs)

    # -- C6: inputs pairwise non-overlapping. A precondition of C2/C3, not a
    # guarantee the library offers. If it did not hold, C2/C3 would be
    # unsatisfiable by construction and every later check would be meaningless.
    for i, a in enumerate(INPUT_LANES):
        for b in INPUT_LANES[i + 1:]:
            if np.shares_memory(inputs[a], inputs[b]):
                v.append(("C6", "inputs %s and %s overlap" % (a, b)))
                vacuous.update(("C2", "C3"))

    # T1 must really be the aliasing case, or the cell is vacuous. A
    # zero-length probe has no buffer to share, so the distinction only
    # exists where there is something to distinguish.
    n_probe_rows = int(inputs["probe_keys"].size)
    zero_copy = n_probe_rows > 0 and np.shares_memory(
        series[0]._values, inputs["probe_keys"])
    if state == "T1-conforming" and n_probe_rows > 0 and not zero_copy:
        v.append(("C0-state", "T1-conforming probe is NOT zero-copy"))
    if state == "T2-nonconforming" and n_probe_rows > 0 and zero_copy:
        v.append(("C0-state", "T2-nonconforming probe IS zero-copy"))

    res = nf.join(series[0], series[1], series[2], series[3],
                  how=how, threads=16)
    outs = _outs(res)
    backend = str(res["backend"])

    if backend != info["want_backend"]:
        v.append(("C0-backend", "ran %r, forced path %r requires %r"
                  % (backend, path_id, info["want_backend"])))

    if how == "left" and "valid" not in outs:
        v.append(("C0-shape", "left join returned no 'valid' lane"))
    if how == "inner" and "valid" in outs:
        v.append(("C0-shape", "inner join returned a 'valid' lane"))

    n_probe = int(inputs["probe_keys"].size)
    want_rows = n_probe if how == "left" else None
    if want_rows is not None:
        for k in OUTPUT_LANES:
            if k in outs and outs[k].shape != (want_rows,):
                v.append(("C0-shape", "%s has shape %r, LEFT keeps every probe "
                          "row so it must be %r" % (k, outs[k].shape,
                                                    (want_rows,))))

    # -- dtype / writeability / contiguity against the declared contract
    want_dtype = {"keys": np.dtype(lane_dtype), "left": np.dtype(np.int32),
                  "right": np.dtype(np.int32), "valid": np.dtype(bool)}
    for k, buf in outs.items():
        if buf.dtype != want_dtype[k]:
            v.append(("C0-dtype", "%s is %s, contract says %s"
                      % (k, buf.dtype, want_dtype[k])))
        if buf.flags.writeable is not True:
            v.append(("C0-flags", "%s is not writeable" % k))
        if buf.flags.c_contiguous is not True:
            v.append(("C0-flags", "%s is not C-contiguous" % k))

    # -- C1: every output vs every input
    for k, buf in outs.items():
        for lane in INPUT_LANES:
            if np.shares_memory(buf, inputs[lane]):
                v.append(("C1", "%s shares memory with %s" % (k, lane)))

    # -- C6b: every output vs every other output
    for a, b in OUTPUT_PAIRS:
        if a in outs and b in outs and np.shares_memory(outs[a], outs[b]):
            v.append(("C6b", "%s and %s share memory" % (a, b)))

    # -- C5: LEFT strict ownership of keys and left
    own = {}
    for k, buf in outs.items():
        own[k] = (bool(buf.flags.owndata), buf.base is None)
    if how == "left":
        for k in ("keys", "left"):
            if k in outs and own[k] != (True, True):
                v.append(("C5", "%s is owndata=%r base is None=%r; LEFT "
                          "requires (True, True)" % (k, own[k][0], own[k][1])))
    # -- C4 (INFORMATIONAL, never a failure): views are allowed on inner.

    rows = int(outs["keys"].size)
    if rows == 0:
        # No rows: shares_memory is trivially False and a write cannot land.
        # C1/C6b still hold, but C2 and C3 prove nothing here. Marked, not
        # scored.
        vacuous.update(("C2", "C3"))

    # -- C2: write every input, results must not move
    before_in = {lane: arr.copy() for lane, arr in inputs.items()}
    if "C2" not in vacuous:
        before = {k: b.copy() for k, b in outs.items()}
        for lane in INPUT_LANES:
            arr = inputs[lane]
            if arr.size:
                # bitwise_not flips every element, for int32/int64/bool alike.
                # A constant sentinel can collide with an existing value and
                # make the write silently vacuous -- e.g. writing 42 into a
                # `valid` mask whose rows are all True.
                arr[:] = np.bitwise_not(arr)
        landed = all(arr.size == 0
                     or np.array_equal(arr, np.bitwise_not(snap))
                     for arr, snap in zip(inputs.values(),
                                          before_in.values()))
        if not landed:
            v.append(("C2", "input writes did not land; the write is "
                            "vacuous, not the guarantee"))
        else:
            for k, buf in outs.items():
                if not np.array_equal(buf, before[k]):
                    v.append(("C2", "writing the inputs changed %s" % k))

    # -- C3: write each result in turn, inputs must not move
    if "C3" not in vacuous:
        res2_inputs = build_inputs(shape, lane_dtype, state)
        s2 = make_series(nf, res2_inputs)
        res2 = nf.join(s2[0], s2[1], s2[2], s2[3], how=how, threads=16)
        o2 = _outs(res2)
        snap = {lane: arr.copy() for lane, arr in res2_inputs.items()}
        for k, buf in o2.items():
            # A returned array that is NOT writeable is already a contract
            # failure (`C0-flags` above), and it is the read-only marker of
            # exactly this violation: `join_api._valid_values` hands engines
            # `Series.to_numpy_view()` (read-only, native.py:143-146), so an
            # engine that returns a probe lane unchanged returns the
            # CALLER's read-only view, and the C3 write is impossible precisely
            # BECAUSE the buffer is not the caller's to own. Record it as C3
            # rather than letting `buf[:] = ...` raise ValueError, which would
            # abort the control for the wrong reason.
            if buf.flags.writeable is not True:
                v.append(("C3", "writing result %s is impossible: the returned "
                                "buffer is read-only, i.e. it is the input's "
                                "own to_numpy_view, not caller-owned bytes"
                           % k))
                continue
            b4 = buf.copy()
            # bitwise_not flips every element for int32/int64/bool, so the
            # write cannot silently land on the value already there.
            buf[:] = np.bitwise_not(b4)
            if buf.size and np.array_equal(buf, b4):
                v.append(("C3", "writing %s did not change it; the write is "
                                "vacuous, not the guarantee" % k))
            for lane in INPUT_LANES:
                if not np.array_equal(res2_inputs[lane], snap[lane]):
                    v.append(("C3", "writing result %s changed input %s"
                              % (k, lane)))

    record = {
        "path": path_id, "backend": backend,
        "want_backend": info["want_backend"],
        "binary": info["binary"], "lane": np.dtype(lane_dtype).name,
        "shape": shape, "state": state, "how": how, "rows": rows,
        "own": own, "vacuous": sorted(vacuous),
    }
    return v, record


#: `forced_path` is a context manager; `scan` needs its info without nesting.
#: Re-read the live values so the record always states what was in force.
def forced_path_info(path_id):
    import numfast as nf
    ng = native_globals()
    return {
        "path": path_id,
        "want_backend": EXPECTED_BACKEND[path_id],
        "binary": loaded_binary(ng),
        "flags": (ng["_fused_ok"], ng["_gather_ok"]),
        "native_disabled": os.environ.get("NUMFAST_NATIVE_DISABLE"),
    }


def describe(violations):
    return "; ".join("%s: %s" % (c, d) for c, d in violations)


# --------------------------------------------------------------------------
# 5. Artificial LEFT engines.
# --------------------------------------------------------------------------
# PURE factories. No patching lives here: these hand back engine callables
# and buffers, and the modules that need to INSTALL them own that. Kept in
# the harness so the six-pair construction exists in exactly one place.
#
# WHY THESE EXIST. Clause C6b is "no two outputs share memory". The shipped
# engines never return one allocation twice -- `fused_left` allocates `ok`,
# `o1`, `o2` as three separate `np.zeros(n)` (native.py:517-519) -- so C6b
# cannot be reached by any shipped path, and a passing cell proves nothing
# about whether the boundary would notice. These engines are the only way to
# put a reachable violation on each of the six pairs in turn.

def bool_window(base, n):
    """A length-`n` bool VIEW over the LAST `n` BYTES of `base`.

    This is the ONLY way a bool lane can share memory with an int32 lane
    while still satisfying dtype, contiguity and writeability: the dtype
    check alone already separates a bool lane from an int32 lane, so a
    plain shared allocation would be caught for the WRONG reason.

    The point of the view is that `owndata` is False, so it PASSES a
    `require_own=False` predicate. Ownership will not catch it. Only
    `disjoint_from` can -- which is exactly the claim under test for the
    three pairs that involve `valid`.

    Measured (numpy 2.5.1) for n in (16, 64, 4096): length n, dtype bool,
    C-contiguous, writeable, owndata False, `np.shares_memory(base, view)`
    True.
    """
    if n <= 0:
        raise ValueError("bool_window needs n > 0, got %r" % (n,))
    return base.view(np.bool_)[base.nbytes - n:]


def aliased_left(pair, kdt=np.int32):
    """LEFT engine returning ONE allocation for `pair`, fresh for the rest.

    `pair` is one of `OUTPUT_PAIRS`. The shared allocation is a PRIVATE
    `np.zeros(n)`: owndata True, base None, C-contiguous, writeable, dtype
    matching. That is the buffer shape the OWNERSHIP clause accepts, so for
    the three int32/int32 pairs ownership cannot possibly catch it and the
    control measures `disjoint_from` alone.

    Pairs involving `valid` use `bool_window` (see its docstring). Pairs
    involving `keys` need `kdt == int32`, because `keys` and `left`/`right`
    only share an allocation when they share a dtype; on the int64 lane a
    `keys` pairing is caught by dtype and would measure nothing.
    """
    a, b = pair
    if "keys" in pair and np.dtype(kdt) != np.dtype(np.int32):
        raise ValueError(
            "aliased_left: a 'keys' pairing needs the int32 lane (keys is %s "
            "there, and keys can only share an allocation with a lane of the "
            "same dtype). Use a key-free pair on int64." % np.dtype(kdt))

    def engine(x_keys, x_v1, build, threads=16):
        n = int(np.asarray(x_keys).size)
        base = np.zeros(n, dtype=(kdt if "keys" in pair else np.int32))
        lanes = {"keys": np.zeros(n, dtype=kdt),
                 "left": np.zeros(n, dtype=np.int32),
                 "right": np.zeros(n, dtype=np.int32),
                 "valid": np.zeros(n, dtype=bool)}
        lanes[a] = base
        lanes[b] = bool_window(base, n) if b == "valid" else base
        return (lanes["keys"], lanes["left"], lanes["right"],
                lanes["valid"]), {"build": 0.0, "e2e": 0.0}

    engine.__doc__ = "aliased LEFT engine for pair %r." % (pair,)
    return engine


def windowed_left(n_overlap):
    """LEFT engine whose `right`/`valid` are equal-length windows into one
    2n base, overlapping on `n_overlap` BYTES (0 = same base, disjoint).

    `a is b` cannot reach this case: the two outputs are DISTINCT objects
    with DISTINCT data pointers, so only an address-range test
    (`np.shares_memory`) can see them. `n_overlap=0` is the deliberate
    non-violation twin -- same base, no overlap -- which must NOT be copied.
    """
    def engine(x_keys, x_v1, build, threads=16):
        n = int(np.asarray(x_keys).size)
        base = np.zeros(2 * n, dtype=np.int32)      # bytes [0, 8n)
        right = base[:n]                            # bytes [0, 4n)
        start = 4 * n - n_overlap                  # valid: bytes [s, s+n)
        valid = base.view(np.bool_)[start:start + n]
        keys = np.zeros(n, dtype=np.int32)
        left = np.zeros(n, dtype=np.int32)
        return (keys, left, right, valid), {"build": 0.0, "e2e": 0.0}

    engine.__doc__ = ("windowed LEFT engine, right/valid overlap on %d bytes."
                      % n_overlap)
    return engine


def cells():
    """The full 112-cell grid, as (path, lane, shape, state, how).

    S8 removed P4 (NumPy join) and P6p (NumPy i64): the no-fallback join has
    no such backends, so their cells are gone (160 -> 112).
    """
    out = []
    for path in ("P1", "P2", "P3"):
        for how in ("inner", "left"):
            for shape in SHAPES:
                for state in STATES:
                    out.append((path, np.int32, shape, state, how))
    for path in ("P6n",):
        for how in ("inner", "left"):
            for shape in SHAPES:
                for state in STATES:
                    out.append((path, np.int64, shape, state, how))
    for lane, ldt in (("int32", np.int32), ("int64", np.int64)):
        for how, pid in (("inner", "P5i"), ("left", "P5")):
            for shape in EMPTY_SHAPES:
                for state in STATES:
                    out.append((pid, ldt, shape, state, how))
    return out

# --------------------------------------------------------------------------
# 6. Artificial INNER engines.
# --------------------------------------------------------------------------
# Section 5's LEFT factories do NOT cover inner, and reusing them would not be
# a control: they return four lanes, inner returns three, and patching
# `fused_left` exercises a different call site than patching `fused_inner`.
# Every control below drives the INNER call site, so its result says something
# about INNER and about nothing else.
#
# These exist for the same reason the LEFT ones do. Every shipped inner engine
# allocates separately (`xk[hit]`, `xv[hit]`, `pu[pos[hit]]`) or returns
# windows into separate allocations (native.py:497), so C6b cannot be reached
# by any shipped inner path and a green inner cell proves nothing about
# whether the boundary would notice.

def aliased_inner(pair, kdt=np.int32):
    """INNER engine returning ONE allocation for `pair`, fresh for the rest.

    `pair` is one of `INNER_PAIRS` -- inner has no `valid`, so three pairs is
    its entire set. The shared allocation is a PRIVATE `np.zeros(n)`:
    owndata True, base None, C-contiguous, writeable, dtype matching. That is
    exactly the buffer shape the ownership clause accepts, and ownership is
    NOT consulted anyway on inner (`require_own=False`), so `disjoint_from` is
    the only thing between this engine and a C6b violation. On the int64 lane
    a `keys` pairing needs the different-type view below: `keys` is int64
    there and cannot share one object with an int32 lane.
    """
    a, b = pair
    if "keys" in pair and np.dtype(kdt) != np.dtype(np.int32):
        raise ValueError(
            "aliased_inner: a 'keys' pairing needs the int32 lane (keys is %s "
            "there). Use the different-type view on int64." % np.dtype(kdt))

    def engine(x_keys, x_v1, build, threads=16):
        n = int(np.asarray(x_keys).size)
        base = np.zeros(n, dtype=(kdt if "keys" in pair else np.int32))
        lanes = {"keys": np.zeros(n, dtype=kdt),
                 "left": np.zeros(n, dtype=np.int32),
                 "right": np.zeros(n, dtype=np.int32)}
        lanes[a] = base
        lanes[b] = base
        return (lanes["keys"], lanes["left"], lanes["right"]), \
            {"build": 0.0, "e2e": 0.0}

    engine.__doc__ = "aliased INNER engine for pair %r." % (pair,)
    return engine


def windowed_inner(n_overlap):
    """INNER engine whose `keys`/`left` are equal-length windows into one 2n
    base, overlapping on `n_overlap` BYTES (0 = same base, disjoint).

    The inner twin of `windowed_left`, same construction. Both outputs are
    VIEWS (`owndata is False`), which on inner is legal -- C5 is a LEFT
    clause -- so ownership accepts both and only the address-range test can
    see the overlap. `n_overlap=0` is the deliberate non-violation twin: same
    base, no overlap, and it must NOT be copied.
    """
    def engine(x_keys, x_v1, build, threads=16):
        n = int(np.asarray(x_keys).size)
        base = np.zeros(2 * n, dtype=np.int32)          # bytes [0, 8n)
        keys = base[:n]                                # bytes [0, 4n)
        start = n - n_overlap // 4                     # bytes [4n - ov, ...)
        left = base[start:start + n]                   # n elements
        right = np.zeros(n, dtype=np.int32)
        return (keys, left, right), {"build": 0.0, "e2e": 0.0}

    engine.__doc__ = ("windowed INNER engine, keys/left overlap on %d bytes."
                      % n_overlap)
    return engine


def dtyped_windowed_inner(n_overlap):
    """INNER engine on the int64 lane: `keys` and `left` are PARTIALLY
    overlapping windows of DIFFERENT DTYPE over one allocation.

    `keys` is int64 (`8n` bytes) and `left` is an int32 VIEW into the second
    half of the same buffer's bytes. They are distinct objects with distinct
    data pointers, different dtypes, and only the address ranges intersect --
    so `a is b` cannot see it, and neither can the dtype clause.

    This is the only different-type construction available on INNER: on the
    int32 lane all three lanes are int32 and there is no `valid` lane to pair
    against, so int32 inner is covered by the same-dtype pair and window
    controls.

    Returns a BARE 3-tuple, not `((k, l, r), timing)`: `native_i64.join_inner`
    has that shape (`native_i64.py:356-358`), unlike the int32 engines. A
    factory returning the int32 shape here would be rejected by the wrapper
    for a reason that has nothing to do with C6b.

    With `n_overlap=0` the two windows share one base but not one byte, and
    must NOT be copied.
    """
    def engine(x_keys, x_v1, build, threads=16):
        n = int(np.asarray(x_keys).size)
        base = np.zeros(2 * n, dtype=np.int64)          # 4n int32 slots
        keys = base[:n]                                # bytes [0, 8n)
        view = base.view(np.int32)                     # 4n int32 slots
        cells = n_overlap // 4                         # int32 slots of overlap
        # bytes [8n - 4*cells, 12n - 4*cells): starts past the end of `keys`
        # and walks back by `cells` slots, so overlap is exactly `n_overlap`
        # bytes and the two address ranges are PARTIAL, not nested.
        left = view[2 * n - cells:3 * n - cells]       # n int32 elements
        right = np.zeros(n, dtype=np.int32)
        return (keys, left, right)

    engine.__doc__ = ("dtyped INNER engine, int64 keys / int32 left overlap on "
                      "%d bytes." % n_overlap)
    return engine
