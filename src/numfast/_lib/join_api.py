# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""Public Join over the packaged kernel (thin, Layer 2).

The historical one-key join (int32 original lane / int64 native_i64 lane,
int32 payloads, inner/left) is `_join_simple` and is unchanged. The public
`join` adds the general lane (S14 Block 4, contract in
_specs/numfast/S14_B4_JOIN_CONTRACT.md): composite keys, TEXT keys,
many-to-many, right/outer/semi/anti, through the Join Extension's
`join_general` - no NumPy join algorithm, no np.isin substitution. S8
removed the NumPy fallback: a missing native symbol is a NAMED
RuntimeError, and the backend that ran is reported, never hidden.

Historical: this module was int32-keys-only (`_need_int32` refused int64).
Superseded by ADR-007 option A -- the `native_i64` lane
(Relational/Join/_lib/native_i64.py) wired through `_need_i32_i64` and
`_key_width`; heterogeneous key widths still refuse (both sides must share
one width), probe order stays preserved. Build-side duplicates were refused
until S14 Block 4 made them the documented many-to-many fan-out.
"""

from collections import deque as _deque

import time as _time

import numpy as np

from .series import Series


def _need_series(label, value):
    if not isinstance(value, Series):
        raise ValueError(
            f"join {label} needs a NumFast Series, got "
            f"{type(value).__name__}. "
            "Fix: pass nf.from_numpy(arr)."
        )
    return value


def _int32_or_i64(series):
    try:
        return str(series.dtype) in ("int32", "int64")
    except Exception:
        return False


def _key_width(series):
    """'int64' when the key lane is the native_i64 lane, else '' (int32)."""
    try:
        return "_i64" if str(series.dtype) == "int64" else ""
    except Exception:
        return ""


def _need_i32_i64(label, series):
    """Keys: int32 (original lane) or int64 (native_i64 lane).

    Anything else still refuses with a fix text, exactly as before. Adding
    int64 does not widen the int32 contract; it selects a different, already
    implemented lane (Relational/Join/_lib/native_i64.py).
    """
    if not _int32_or_i64(series):
        raise ValueError(
            f"join {label} needs an int32 or int64 NumFast Series, got "
            f"{type(series).__name__}. Fix: pass nf.from_numpy(arr) with "
            f"int32 or int64 keys.")


def _need_int32(label, series):
    if series.dtype != "int32":
        raise ValueError(
            f"join {label} needs int32 keys, got {series.dtype!r}. "
            "Fix: encode categoricals to int32 codes first "
            "(int64/float/bool/text have no join-key semantics here; "
            "pack wide keys to int32 before joining)."
        )
    return series


def _valid_values(series, dtype=np.int32):
    """(values, validity bool|None) with invalid rows made explicit.

    Keys follow the lane dtype (int64 on the i64 lane); payload values
    stay int32. The default keeps the original int32 contract.

    The values come from `to_numpy_view()` -- a read-only NON-COPYING view
    -- so the array handed to the engine IS the Series' own buffer when the
    dtype already matches (both lanes always do: keys are int32 or int64,
    payloads int32). `ascontiguousarray` is what decides that: on an
    already-contiguous, already-matching array it returns the SAME object
    (measured, numpy 2.5.1), so no copy is made and the view survives to
    the FFI call unchanged. A dtype change still copies there, structurally.

    A view is admissible because nothing on the path writes its input:
    the native backend takes every input as `*const` -> `&[T]`
    (numfast-native/src/lib.rs:1080,1114,1160,1197,1262,2760,2795 ->
    core/buffers.rs:18), the NumPy lane only indexes
    (Relational/Join/_lib/join.py, native.py), and `Series` has no
    in-place write on `_values` anywhere in src/.

    ALIASING CONSEQUENCE, restated now that it no longer escapes: the view
    handed to an engine IS the caller's buffer, and that is an INPUT-side
    fact only. The LEFT boundary normalises ownership of `keys` and `left`
    through `_own`, so no buffer that enters an engine can come back out of
    `join()` as the caller's own array.

    What it used to be, MEASURED, so the guard is not taken on faith. On
    the `native_i64` lane `join_left` returns the probe keys unchanged
    (native_i64.py:371), so the LEFT `keys` Series SHARED memory with the
    caller's `left_keys`, and a write to the input after the join silently
    rewrote the already-returned result. On the int32 probe+gather and
    NumPy lanes the same held for `left` (native.py:374, native.py:463,
    join.py:162). The fused int32 lane allocates its own buffers for both
    (native.py:531), which is why int32 LOOKED independent -- an accident
    of which backend happened to be loaded, not a contract, and it would
    have changed silently if the fused lane were unavailable. The i64
    `left` lane looked independent only because `_as_i32_payload` widens
    to int64 and narrows back (native_i64.py:227,231), another accident.
    Hence the guard is at the LEFT boundary, not per backend.

    INDEPENDENCE OF THE RESULT AND ZERO-COPY ON THE INPUT DO NOT CONFLICT.
    `nf.from_numpy` stays zero-copy: `_ingest_1d` (adapters/numpy.py:116,
    126-127) makes `Series._values` the caller's array. What the caller
    gives is still not copied; what `join()` gives back is always its own.
    The boundary copy buys the second promise and costs one copy of the
    LEFT `keys` and `left` lanes -- paid once, at the boundary, never
    inside `from_numpy` and never inside an engine.

    The `int64 / INNER` optimisation is untouched: inner keys come from
    `xk[hit]` and both payloads are gathered (native_i64.py:356-358), so
    they are already fresh arrays. The INNER branch still routes them
    through `_own` -- but with `require_own=False` and only for C6b, so the
    predicate is satisfied by an already-private, already-disjoint, already
    contiguous buffer and NO copy is made. `int64 INNER` copies 0 bytes,
    exactly as before; what changed is that the same independence now has an
    enforcing site instead of resting on engine construction.

    `to_numpy_view()` REFUSES rather than falling back -- text, a
    non-zero-offset window, float-with-NULL, rank/contiguity. Those Series
    still take `to_numpy()` (or, for nullable int/bool, the raw masked
    buffer), so the set of Series `nf.join` accepts is unchanged.
    """
    try:
        src = series.to_numpy_view()
    except TypeError:
        # The view refuses text, offset windows, float-with-NULL etc.
        # For nullable int/bool to_numpy() is an object array with None,
        # which cannot be cast to a numeric dtype - use the raw masked
        # buffer instead (invalid rows hold the fill and are filtered by
        # validity below). Same fallback as rng_api.lookup.
        try:
            src = series.to_numpy()
            np.asarray(src, dtype=dtype)
        except (TypeError, ValueError):
            src = np.asarray(series.to_masked().data)
    vals = np.ascontiguousarray(np.asarray(src, dtype=dtype))
    valid = series._valid_view()
    if valid is not None:
        valid = np.ascontiguousarray(np.asarray(valid, dtype=bool))
        if valid.shape != vals.shape:
            raise ValueError(
                f"join series {series.name!r}: validity length "
                f"{valid.shape} != values length {vals.shape}. "
                "Fix: report as a bug (adapter contract violation)."
            )
    return vals, valid


def _own(arr, dtype, disjoint_from=(), require_own=True):
    """Private-output normaliser: reuse only when SAFE, else copy ONCE.

    ====================================================================
    WORK IN PROGRESS -- VARIANT 2 PROTOTYPE. NOT APPROVED. NOT BENCHMARKED.
    No cost claim is made or implied: this changes allocation COUNT only,
    and nothing in this repository has measured milliseconds for it.
    ====================================================================

    Returning an engine's buffer AS IS is permitted only when BOTH hold:

    1. OWNERSHIP (`require_own`) -- the array satisfies what its output
       lane owes: `dtype`, C-contiguous, writeable, and for `keys`/`left`
       strict ownership (`owndata is True`, `base is None`) as C5 demands.
    2. INDEPENDENCE (`disjoint_from`) -- the array shares no memory with
       any ALREADY-FINALISED output, so clause C6b cannot be violated.

    Condition 2 is not a formality. `owndata=True, base is None,
    writeable=True` are properties of ONE array; they say nothing about
    whether the engine handed back the SAME array twice. P1's `fused_left`
    allocates `ok`/`o1`/`o2` as three separate `np.zeros(n)`
    (native.py:517-519) -- the exact buffer shape the ownership predicate
    accepts -- so ownership alone cannot distinguish

        safe:   the engine allocated two arrays, and
        unsafe: the engine returned one array twice.

    Under the OLD unconditional `np.array(..., copy=True)` that second case
    was safe for a reason that had nothing to do with ownership: the copy
    separated them. A conditional skip removes that accident, so
    independence has to be asserted explicitly instead. Hence
    `disjoint_from`: the caller finalises the outputs in a fixed order and
    passes the already-finalised ones in, so the LAST output is checked
    against every earlier one and every unordered pair is covered by
    construction. `join` finalises in the order keys, left, right, valid;
    the `valid` step is LEFT-only, so LEFT covers six pairs and INNER covers
    three. BOTH branches call `_own`, which is what makes C6b one
    patchable mechanism at one call-site family rather than two names with
    two sets of controls.

    `require_own=False` is for `right`/`valid`, and for EVERY INNER lane.
    `right`/`valid` never owed C5 strict ownership, and INNER never owes it at
    all -- C5 is a LEFT-branch clause and is not widened here. For all of them
    no ownership requirement is introduced; independence plus
    dtype/contiguity/writeability is all they need. It still buys the
    disjointness check, so the protection stays ONE patchable mechanism at ONE
    call site rather than two names.

    What it costs on INNER: **zero bytes, on every path.** I1 returns
    `ok[:m]`/`o1[:m]`/`o2[:m]`, three windows into three separate engine
    allocations (native.py:517-519) -- contiguous, writeable, disjoint, so the
    predicate is satisfied and the buffers pass through untouched. I2/I3/I4
    return `xk[hit]`/`xv[hit]`/`pu[pos[hit]]`, which are fresh owndata=True
    allocations, likewise disjoint. The clause costs one `shares_memory` call
    per pair (3 on INNER, 6 on LEFT) and no copying at all unless something
    actually overlaps.

    What it costs per backend:

    * P1 `fused_left` returns two DISTINCT private `np.zeros(n)` for
      `keys`/`left` (native.py:517-518, returned unwrapped at :531), so
      `disjoint_from` is satisfied -> NO COPY AT ALL. The copy it used to
      pay here was compensating for a leak that lane never had.
    * P2 `join_left_g` / P3 `join_left` / P4 `CpuJoin.join_left` return the
      caller's own `to_numpy_view()` buffer (native.py:463, :374,
      join.py:162) -- `base` is not None -> COPY, and the copy is required.
    * P6 `native_i64.join_left` returns the caller's `keys` unchanged
      (native_i64.py:371) -> COPY, required. Its `left` comes from
      `_as_i32_payload`'s int32->int64->int32 round trip
      (native_i64.py:227,231), which always allocates -> NO COPY, and it
      is disjoint from the freshly copied `keys`.
    * P5 (the empty short-circuit) has no engine at all and `xk`/`xv` are
      the caller's buffers -> COPY, required.

    `writeable` is part of the predicate and not an afterthought: a
    `to_numpy_view()` buffer is read-only, and C0 requires the returned
    lanes to be writeable, so passing one through would trade an
    ownership violation for a writeability one.

    The name is unchanged on purpose. Every negative control patches
    `join_api._own` and asserts it is the load-bearing guard; a rename
    would leave them patching a name nothing calls.
    """
    a = np.asarray(arr)
    if (a.dtype == dtype and a.flags.c_contiguous and a.flags.writeable
            and (not require_own or (a.flags.owndata and a.base is None))
            and not any(np.shares_memory(a, b) for b in disjoint_from)):
        return a          # already safe: private AND independent
    return np.array(arr, dtype=dtype, order="C", copy=True)


def _survivor_valid_mask(xk, xvalid, survivors):
    """Survivor mask keeping only rows from valid probe rows (inner path).

    Survivors come back compacted in probe order; each survivor is
    consumed by the earliest unmatched probe row with its key (stable
    consumption: exact under duplicate keys). Survivors consumed by an
    invalid probe row are dropped: invalid probe rows are forced to miss.
    """
    out = np.zeros(int(np.asarray(survivors).size), dtype=bool)
    if out.size == 0:
        return out
    valid = np.asarray(xvalid, dtype=bool)
    want = {}
    for idx, key in enumerate(np.asarray(xk).tolist()):
        want.setdefault(int(key), _deque()).append(idx)
    for pos, key in enumerate(np.asarray(survivors).tolist()):
        queue = want.get(int(key))
        probe_idx = queue.popleft() if queue else -1
        out[pos] = bool(probe_idx >= 0 and valid[probe_idx])
    return out


def _join_simple(kernel, left_keys, left_values, right_keys, right_values,
                 how="inner", threads=16, name=None):
    """Equi-join on ONE key column: inner or left, probe order preserved.

    Keys are NumFast Series of int32 or int64 (non-Series -> ValueError
    with fix; float/bool/text -> ValueError with fix). Payloads
    (`left_values`/`right_values`) are int32-only: int64 payloads raise
    ValueError by design. Both key sides must share ONE width (int32+int32
    or int64+int64; heterogeneous widths -> ValueError with fix).
    Build (right) keys MUST be unique over valid rows: dupes raise the
    same ValueError contract as the engine build ("not unique ... dedupe
    ..."). Probe (left) keys may repeat freely (one output row per probe
    row: the build side is unique, so no fan-out ambiguity).

    Historical: keys were int32-only (non-int32 incl. int64 refused).
    Superseded by the native_i64 lane (ADR-007 option A); int32 payload
    rule and same-width rule are unchanged.

    Semantics: inner drops probe rows with no build match and returns
    the survivors compacted in probe order; left keeps every probe row
    and adds a `valid` bool mask (miss -> right payload 0, valid False).
    Output keys are the probe keys (inner: survivors; left: all rows).

    Nullable/invalid-key policy (never undefined): invalid build rows
    are excluded from the table (they never match); invalid probe rows
    are forced to miss (inner: dropped; left: valid False, payload 0),
    even when the raw value coincides with a build key.

    Empty inputs are defined: empty build -> inner returns 0 rows, left
    returns all probe rows with valid False; empty probe -> 0-row outputs
    (left keeps the valid mask at length 0).

    Returns {"keys", "left", "right"} (+ {"valid"} bool
    Series for how="left") plus "backend" (the engine that ran:
    "fused" / "probe+gather-native" / "probe+gather-numpy" /
    "probe+bsearch") and "ms" (per-stage milliseconds). Output keys follow
    the key lane dtype (int32 or int64); payloads are int32. No composite
    keys: pass one key column (pack it yourself when the grain is
    multi-column).

    Result ownership, on every backend and both key lanes: every array in
    the returned dict is OWNED by the caller. Writing to the input buffers
    after this call cannot change the result, and writing to the result
    cannot change the inputs. `keys` and `left` are normalised at the LEFT
    boundary because an engine may return its probe lanes unchanged;
    `right` and `valid` were always fresh and stay as they were. This is
    independent of `nf.from_numpy` remaining zero-copy on ingest -- what
    the caller gives is still never copied, what `join()` returns always
    is. The guarantee holds for how="inner" too: inner keys and payloads
    come back gathered, so they are fresh arrays and are not copied again.

    OUTPUT-PAIR INDEPENDENCE (C6b) IS ENFORCED ON BOTH `how` VALUES, by the
    SAME mechanism. Every output lane is finalised through `_own` in a fixed
    order -- keys, left, right, then `valid` on LEFT -- each checked against
    every already-finalised lane, so all unordered pairs are covered at the
    step of the later member. LEFT has four lanes and therefore six pairs;
    INNER has three lanes (`keys`, `left`, `right`; there is no `valid`) and
    therefore three. `_own` exists at both sites precisely so an engine that
    returns ONE allocation for two lanes cannot reach the caller: ownership
    (`owndata`, `base is None`) is a property of a single array and cannot
    see that, `disjoint_from` can. Without it, C6b would rest on engine
    freshness alone and be broken silently by the next engine that stops
    allocating.

    C5 -- strict ownership (`owndata is True`, `base is None`) -- remains
    **LEFT-only**, for `keys` and `left` only, exactly as before. INNER
    passes `require_own=False` on all three lanes: an inner output is allowed
    to be a VIEW of an engine-owned buffer (I1 legitimately returns `ok[:m]`),
    and demanding ownership there would copy every inner output on every
    path for a guarantee nobody asked for. `_own` therefore enforces the
    SAME thing on INNER that it enforces on LEFT -- independence -- and the
    ownership half stays where the spec put it.
    """
    if how not in ("inner", "left"):
        raise ValueError(
            f"join how must be 'inner' or 'left', got {how!r}. "
            "Fix: pass how='inner' or how='left'."
        )
    if isinstance(threads, bool) or not isinstance(threads, int) \
            or threads < 1:
        raise ValueError(
            f"join threads must be a positive int, got {threads!r}. "
            "Fix: pass threads=16."
        )
    _need_series("left_keys", left_keys)
    _need_series("left_values", left_values)
    _need_series("right_keys", right_keys)
    _need_series("right_values", right_values)
    _need_i32_i64("left_keys", left_keys)
    _need_int32("left_values", left_values)
    _need_i32_i64("right_keys", right_keys)
    _need_int32("right_values", right_values)
    if _key_width(left_keys) != _key_width(right_keys):
        raise ValueError(
            "join: left and right keys must have the SAME width; got "
            f"{getattr(left_keys, 'dtype', '?')} vs "
            f"{getattr(right_keys, 'dtype', '?')}. "
            "Fix: cast one side, or use nf.join on same-width keys.")
    if len(left_keys) != len(left_values):
        raise ValueError(
            f"join probe keys/values length "
            f"{len(left_keys)}!={len(left_values)}. "
            "Fix: pass equal-length Series."
        )
    if len(right_keys) != len(right_values):
        raise ValueError(
            f"join build keys/values length "
            f"{len(right_keys)}!={len(right_values)}. "
            "Fix: pass equal-length Series."
        )
    xk, xvalid = _valid_values(
        left_keys,
        dtype=np.int64 if _key_width(left_keys) else np.int32)
    xv, _ = _valid_values(left_values)
    rk_arr, rvalid = _valid_values(
        right_keys,
        dtype=np.int64 if _key_width(right_keys) else np.int32)
    rv_arr, _ = _valid_values(right_values)
    if rvalid is not None and not bool(rvalid.all()):
        rk_arr = np.ascontiguousarray(rk_arr[rvalid])
        rv_arr = np.ascontiguousarray(rv_arr[rvalid])
    tag = name or left_keys.name
    lane = _key_width(left_keys)
    kdt = "int64" if lane else "int32"
    if xk.size == 0 or rk_arr.size == 0:
        # Defined empty-input contract, no engine call: the native fused
        # lane refuses an empty table (rc=-3) and the serial lane has
        # nothing to probe, so neither engine can serve an empty side.
        # Short-circuit here instead.
        t0 = _time.perf_counter()
        if how == "inner":
            result = {
                "keys": Series(kernel, tag,
                               np.zeros(0, dtype=kdt), kdt,
                               backend="cpu"),
                "left": Series(kernel, left_values.name,
                               np.zeros(0, dtype=np.int32), "int32",
                               backend="cpu"),
                "right": Series(kernel, right_values.name,
                                np.zeros(0, dtype=np.int32), "int32",
                                backend="cpu"),
            }
        else:
            n = int(xk.size)
            # Same finalisation order and the same pairwise-independence
            # rule as the engine branch below: keys, then left against
            # keys, then right and valid against everything already
            # finalised. Here the engine is absent, so `xk`/`xv` are the
            # caller's own buffers (COPY, required) and the two `np.zeros`
            # are fresh allocations that are already disjoint (NO COPY).
            o_keys = _own(xk, kdt)
            o_left = _own(xv, "int32", (o_keys,))
            o_right = _own(np.zeros(n, dtype=np.int32), "int32",
                           (o_keys, o_left), require_own=False)
            o_valid = _own(np.zeros(n, dtype=bool), "bool",
                           (o_keys, o_left, o_right), require_own=False)
            result = {
                "keys": Series(kernel, tag, o_keys, kdt, backend="cpu"),
                "left": Series(kernel, left_values.name, o_left, "int32",
                               backend="cpu"),
                "right": Series(kernel, right_values.name, o_right, "int32",
                                backend="cpu"),
                "valid": Series(kernel, tag + "#valid", o_valid, "bool",
                                backend="cpu"),
            }
        result["backend"] = "none (empty input, no engine call)"
        result["ms"] = {"build": 0.0,
                        "e2e": float((_time.perf_counter() - t0) * 1000)}
        return result
    a = kernel.alias
    t0 = _time.perf_counter()
    # Measured at the public boundary: the i64 lane returns a dict
    # with a hardcoded build_ms 0.0, so the lane's own value cannot be
    # trusted for telemetry; the wall time around the call can.
    _tb = _time.perf_counter()
    build, _build_ms = a["join_build" + lane](rk_arr, rv_arr)
    build_ms = (_time.perf_counter() - _tb) * 1000
    if how == "inner":
        (ok, o1, o2), timing = a["join_inner" + lane](xk, xv, build,
                                                      threads=threads)
        if xvalid is not None and not bool(xvalid.all()):
            keep = _survivor_valid_mask(xk, xvalid, ok)
            ok = np.ascontiguousarray(ok[keep])
            o1 = np.ascontiguousarray(o1[keep])
            o2 = np.ascontiguousarray(o2[keep])
        # C6b ON INNER, identical in mechanism to LEFT: finalise in the fixed
        # order keys -> left -> right, each checked against every
        # ALREADY-FINALISED one, so the three unordered pairs INNER can have
        # (keys/left, keys/right, left/right) are all covered at the step of
        # the later member. LEFT has six because it also has `valid`; INNER
        # returns three lanes, so three pairs is its whole set -- nothing is
        # left uncovered, there is simply no `valid` lane to pair with.
        #
        # `require_own=False` on ALL THREE: C5 is a LEFT-branch clause and is
        # deliberately NOT widened here. I1 legitimately returns VIEWS
        # (`ok[:m]` into the engine's own `np.zeros(n)`, native.py:497), and
        # demanding ownership would force a copy of every inner output on
        # every path -- the exact regression C4 forbids. Independence is what
        # INNER owes, and `_own` with `require_own=False` enforces exactly
        # independence plus dtype/contiguity/writeability. A view has
        # `owndata is False`, so it passes the ownership clause and only
        # `disjoint_from` stands between it and C6b, which is the point.
        o_keys = _own(ok, kdt, require_own=False)
        o_left = _own(o1, "int32", (o_keys,), require_own=False)
        o_right = _own(o2, "int32", (o_keys, o_left), require_own=False)
        result = {
            "keys": Series(kernel, tag, o_keys, kdt, backend="cpu"),
            "left": Series(kernel, left_values.name, o_left, "int32",
                           backend="cpu"),
            "right": Series(kernel, right_values.name, o_right, "int32",
                            backend="cpu"),
        }
    else:
        (full_k, full_l, full_r, valid), timing = a["join_left" + lane](
            xk, xv, build, threads=threads)
        if xvalid is not None and not bool(xvalid.all()):
            pv = np.asarray(xvalid, dtype=bool)
            valid = np.ascontiguousarray(
                np.asarray(valid, dtype=bool) & pv)
            full_r = np.ascontiguousarray(
                np.where(pv, full_r, np.int32(0)))
        # WIP VARIANT 2 (not approved, not benchmarked): `_own` is now a
        # predicate, not an unconditional copy -- see `_own`. FINALISATION
        # ORDER IS THE WHOLE POINT: the four LEFT outputs are normalised
        # keys -> left -> right -> valid, each checked against every
        # already-finalised one, so the six unordered pairs of C6b
        # (keys/left, keys/right, keys/valid, left/right, left/valid,
        # right/valid) are all covered at the step of the later member.
        # `keys`/`left` additionally carry `require_own=True` for C5;
        # `right`/`valid` carry `require_own=False`, so no ownership
        # obligation is added to lanes that never had one -- they are
        # separated by independence alone. C1-C6 are otherwise unchanged.
        o_keys = _own(full_k, kdt)
        o_left = _own(full_l, "int32", (o_keys,))
        o_right = _own(full_r, "int32", (o_keys, o_left), require_own=False)
        o_valid = _own(valid, "bool", (o_keys, o_left, o_right),
                       require_own=False)
        result = {
            "keys": Series(kernel, tag, o_keys, kdt, backend="cpu"),
            "left": Series(kernel, left_values.name, o_left, "int32",
                           backend="cpu"),
            "right": Series(kernel, right_values.name, o_right, "int32",
                            backend="cpu"),
            "valid": Series(kernel, tag + "#valid", o_valid, "bool",
                            backend="cpu"),
        }
    result["backend"] = str(timing.get("backend", "unknown"))
    result["ms"] = {k: float(v) for k, v in timing.items()
                    if k != "backend"}
    # The build IS timed (join_build returns its ms); it used to be
    # discarded here, so the public ms dict reported build 0.0 and an
    # "e2e" that excluded ~85% of the operation. Keep both honest.
    result["ms"]["build"] = float(build_ms)
    # e2e = the wall time of the whole public call (both lanes, probe
    # included). Never synthesised from a missing key: the i64 lane does
    # not return an e2e of its own, so it is measured here.
    result["ms"]["e2e"] = float((_time.perf_counter() - t0) * 1000)
    return result


# ---------------------------------------------------------------------------
# General equi-join (S14 Block 4): composite keys, TEXT keys, many-to-many,
# right/outer/semi/anti. The one-key int inner/left path above is unchanged
# and still serves its own calls; anything wider or newer goes to the Join
# Extension's `join_general`, which runs the same sort/group/expand kernels
# on every runtime. See _specs/numfast/S14_B4_JOIN_CONTRACT.md.
# ---------------------------------------------------------------------------

JOIN_HOWS = ("inner", "left", "right", "outer", "semi", "anti")

_KEY_LANES = ("int32", "int64", "bool", "text", "timestamp")


def _key_columns(keys, label):
    """A single Series or a list/tuple of them -> a non-empty list."""
    if isinstance(keys, Series):
        return [keys]
    if isinstance(keys, (list, tuple)):
        if not keys:
            raise ValueError(
                f"join {label} needs at least one key column, got an empty "
                f"{type(keys).__name__}. Fix: pass one Series.")
        for i, k in enumerate(keys):
            if not isinstance(k, Series):
                raise ValueError(
                    f"join {label}[{i}] needs a NumFast Series, got "
                    f"{type(k).__name__}. Fix: pass nf.from_numpy(arr) columns.")
        return list(keys)
    raise ValueError(
        f"join {label} needs a NumFast Series or a list of them, got "
        f"{type(keys).__name__}. Fix: pass nf.from_numpy(arr).")


def _key_lane(series, label):
    dt = str(series.dtype)
    if dt not in _KEY_LANES:
        raise ValueError(
            f"join {label} key {series.name!r} has dtype {dt!r}; a join key "
            "is int32/int64/bool/text/timestamp. Fix: encode it first "
            "(float has no join-key semantics).")
    return dt


def _key_record(series, lane):
    """One key column as the engine's record (values, validity, dictionary)."""
    if lane == "text":
        side = series._sidecar["values"]
        dictionary = side.to_list() if hasattr(side, "to_list") else list(side)
        return {"values": np.asarray(series._values),
                "validity": series._valid_view(), "dictionary": dictionary}
    if lane == "timestamp":
        return {"values": np.asarray(series.to_numpy_view()),
                "validity": series._valid_view(), "dictionary": None}
    # Keep the natural lane: int32/bool stay int32 so the general join's
    # combined code lane, its sort and its gathers run at 4 bytes/element;
    # only an int64 source needs the int64 lane.
    vals, valid = _valid_values(
        series, dtype=np.int64 if lane == "int64" else np.int32)
    return {"values": vals, "validity": valid, "dictionary": None}


def _as_bool_or_none(valid):
    return None if valid is None else np.asarray(valid, dtype=bool)


def _wrap_key(kernel, pair, lane, dictionary, name):
    """(values int64, valid u8|None) -> the Series of the original lane."""
    vals, valid = pair
    vb = _as_bool_or_none(valid)
    if lane == "text":
        return Series(kernel, name, np.asarray(vals, dtype=np.int32), "text",
                      validity=vb, sidecar={"values": dictionary})
    if lane == "bool":
        return Series(kernel, name, np.asarray(vals).astype(bool), "bool",
                      validity=vb)
    if lane == "timestamp":
        return Series(kernel, name, np.asarray(vals, dtype=np.int64),
                      "timestamp", validity=vb)
    if lane == "int32":
        return Series(kernel, name, np.asarray(vals, dtype=np.int32), "int32",
                      validity=vb)
    return Series(kernel, name, np.asarray(vals, dtype=np.int64), "int64",
                  validity=vb)


def join(kernel, left_keys, left_values, right_keys, right_values,
         how="inner", threads=16, name=None):
    """Equi-join: one key column or a composite key, inner/left/right/outer/
    semi/anti. The one-key int32/int64 inner/left contract is exactly the
    historical one (see `_join_simple`); every other shape runs the general
    lane, documented in `_specs/numfast/S14_B4_JOIN_CONTRACT.md`.

    Keys: Series or a list of Series, lanes int32/int64/bool/text/timestamp
    (per column, both sides the same lane). Payloads stay one int32 column
    per side. Many-to-many is allowed (a non-unique build side fans out one
    output row per matching build row, build order preserved). Invalid key
    rows never match (SQL semantics, not pandas NaN-matches-NaN). Row order:
    probe order everywhere except `right` (build order) and `outer` (the
    left rows, then the build-only rows in build order).
    """
    if how not in JOIN_HOWS:
        raise ValueError(
            f"join how must be one of {'/'.join(JOIN_HOWS)}, got {how!r}. "
            "Fix: pass one of the documented joins.")
    if isinstance(threads, bool) or not isinstance(threads, int) \
            or threads < 1:
        raise ValueError(
            f"join threads must be a positive int, got {threads!r}. "
            "Fix: pass threads=16.")
    lk = _key_columns(left_keys, "left_keys")
    rk = _key_columns(right_keys, "right_keys")
    _need_series("left_values", left_values)
    _need_series("right_values", right_values)
    if len(lk) != len(rk):
        raise ValueError(
            f"join needs the same key column count on both sides, got "
            f"{len(lk)} left and {len(rk)} right. Fix: pass matching key "
            "lists.")
    ldt = [_key_lane(k, "left") for k in lk]
    rdt = [_key_lane(k, "right") for k in rk]
    for i, (a, b) in enumerate(zip(ldt, rdt)):
        if a == b:
            continue
        if a == "text" or b == "text":
            raise ValueError(
                f"join key column {i} is TEXT on one side and "
                f"{b if a == 'text' else a} on the other. Fix: join columns "
                "of the same logical type (text joins text only).")
        raise ValueError(
            f"join key column {i}: left is {a} and right is {b}; both sides "
            "of one key column must share ONE lane (int32+int32, int64+int64, "
            "bool+bool, text+text, timestamp+timestamp). Fix: cast one side.")
    n = len(lk[0])
    m = len(rk[0])
    if any(len(k) != n for k in lk) or len(left_values) != n:
        raise ValueError(
            f"join probe keys/values length mismatch: key columns "
            f"{[len(k) for k in lk]} vs values {len(left_values)}. "
            "Fix: pass equal-length Series.")
    if any(len(k) != m for k in rk) or len(right_values) != m:
        raise ValueError(
            f"join build keys/values length mismatch: key columns "
            f"{[len(k) for k in rk]} vs values {len(right_values)}. "
            "Fix: pass equal-length Series.")

    # The historical fast path: one int key, inner/left, unique build side.
    # A non-unique build side is now a supported many-to-many join instead of
    # an error, so the documented "not unique" ValueError falls through.
    if (len(lk) == 1 and ldt[0] in ("int32", "int64")
            and how in ("inner", "left")):
        # Exact plain shape served by the P2/P3 many-to-many int32 lane.
        # Payload dtype must be int32 (same check _join_simple enforces);
        # otherwise the unique path must run first so it raises the
        # documented ValueError instead of skipping straight to fanout.
        mt_shape = (ldt[0] == "int32"
                    and left_values.dtype == "int32"
                    and right_values.dtype == "int32"
                    and lk[0]._valid_view() is None
                    and rk[0]._valid_view() is None
                    and left_values._valid_view() is None
                    and right_values._valid_view() is None)
        # A repeated key in a small build prefix proves the build side is
        # non-unique; skip the unique-build attempt (which would allocate a
        # full hash table only to reject duplicates) and enter the fast
        # many-to-many lane directly. Unique builds and duplicates appearing
        # only after the prefix still take the historical unique path.
        skip_unique = False
        if mt_shape and n > 0 and m > 0:
            rkv = rk[0].to_numpy_view()
            k = min(m, 4096)
            if k >= 2:
                sample = rkv[:k].tolist()
                skip_unique = len(set(sample)) < k
        if not skip_unique:
            try:
                return _join_simple(kernel, lk[0], left_values, rk[0],
                                    right_values, how=how, threads=threads,
                                    name=name)
            except ValueError as e:
                if "not unique" not in str(e):
                    raise
        # P2/P3 fast many-to-many int32 lane: only the plain, all-valid
        # one-key shape; every other case keeps the general lane.
        if mt_shape:
            t0 = _time.perf_counter()
            lvals = np.ascontiguousarray(left_values.to_numpy_view(),
                                         dtype=np.int32)
            rvals = np.ascontiguousarray(right_values.to_numpy_view(),
                                         dtype=np.int32)
            larr = np.ascontiguousarray(lk[0].to_numpy_view(),
                                        dtype=np.int32)
            rarr = np.ascontiguousarray(rk[0].to_numpy_view(),
                                        dtype=np.int32)
            fast = kernel.alias["join_many_i32"](
                larr, lvals, rarr, rvals, how, threads=threads)
            if fast is not None:
                kv, lv_out, rv_out, valid_out = fast
                out = {
                    "keys": Series(kernel, lk[0].name, kv, "int32",
                                   backend="cpu"),
                    "left": Series(kernel, left_values.name, lv_out,
                                   "int32", backend="cpu"),
                    "right": Series(kernel, right_values.name, rv_out,
                                    "int32", backend="cpu"),
                }
                if valid_out is not None:
                    out["valid"] = Series(
                        kernel, (name or lk[0].name) + "#valid",
                        valid_out, "bool", backend="cpu")
                out["backend"] = "join-many-i32 (hash fanout)"
                out["ms"] = {
                    "e2e": float((_time.perf_counter() - t0) * 1000)}
                return out

    t0 = _time.perf_counter()
    lrec = [_key_record(k, dt) for k, dt in zip(lk, ldt)]
    rrec = [_key_record(k, dt) for k, dt in zip(rk, rdt)]
    lv, _lvalid = _valid_values(left_values)
    rv, _rvalid = _valid_values(right_values)
    res = kernel.alias["join_general"](lrec, (lv, None), rrec, (rv, None), how)
    dicts = res["dictionaries"]
    key_series = [_wrap_key(kernel, pair, dt, d, k.name)
                  for pair, dt, d, k in zip(res["keys"], ldt, dicts, lk)]
    out = {"keys": key_series[0] if len(key_series) == 1 else key_series}
    if res.get("left") is not None:
        vals, valid = res["left"]
        out["left"] = Series(kernel, left_values.name,
                             np.asarray(vals, dtype=np.int32), "int32",
                             validity=_as_bool_or_none(valid))
    if res.get("right") is not None:
        vals, valid = res["right"]
        out["right"] = Series(kernel, right_values.name,
                              np.asarray(vals, dtype=np.int32), "int32",
                              validity=_as_bool_or_none(valid))
    if res.get("valid") is not None:
        out["valid"] = Series(kernel, (name or lk[0].name) + "#valid",
                              np.asarray(res["valid"], dtype=bool), "bool")
    out["backend"] = "join-general (shared key ids, range expansion)"
    out["ms"] = {"e2e": float((_time.perf_counter() - t0) * 1000)}
    return out
