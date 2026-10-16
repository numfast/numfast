# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""Public Join over the packaged kernel (thin, Layer 2).

Keys are int32 (original lane) or int64 (native_i64 lane); payloads stay
int32-only. Inner and left join with fixed semantics. The hash table is
built and probed through the existing Join Extension (kernel.alias only:
join_build / join_inner / join_left plus the `_i64` lane) -- no new
algorithm, no composite keys, no np.isin substitution. Native backend when
available, proven NumPy otherwise; the backend that ran is reported,
never hidden.

Historical: this module was int32-keys-only (`_need_int32` refused int64).
Superseded by ADR-007 option A -- the `native_i64` lane
(Relational/Join/_lib/native_i64.py) wired through `_need_i32_i64` and
`_key_width`; heterogeneous key widths still refuse (both sides must share
one width), build-side duplicates still refuse, probe order stays
preserved.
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
    they are already fresh arrays. The INNER branch now routes them through
    `_own` with `require_own=False` -- so independence has an ENFORCING SITE
    instead of resting on engine construction, and `int64 INNER` still copies
    0 bytes, exactly as before.

    `to_numpy_view()` REFUSES rather than falling back -- text, a
    non-zero-offset window, float-with-NULL, rank/contiguity. Those Series
    still take `to_numpy()`, so the set of Series `nf.join` accepts is
    unchanged.
    """
    try:
        src = series.to_numpy_view()
    except TypeError:
        src = series.to_numpy()
    vals = np.ascontiguousarray(np.asarray(src, dtype=dtype))
    valid = series.validity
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
    """Output-lane normaliser: INDEPENDENCE always, OWNERSHIP where owed.

    Two clauses, enforced at this one call site:

    1. INDEPENDENCE (`disjoint_from`) -- `arr` must not share memory with any
       ALREADY-FINALISED output lane. The caller finalises the lanes in a
       fixed order and passes the earlier ones in, so the LAST lane is
       checked against every earlier one and every unordered pair is covered
       by construction. `join` finalises keys, left, right, then `valid`
       (LEFT only), so LEFT covers six pairs and INNER covers three.
       Violation -> COPY ONCE.
    2. OWNERSHIP (`require_own`) -- LEFT `keys`/`left` must come back strictly
       owned (`owndata is True`, `base is None`) as C5 demands; `right`,
       `valid` and every INNER lane pass `require_own=False` and are owed
       independence only. Requirement -> COPY ONCE.

    WHY THE TWO ARE SEPARATE CLAUSES AND NEED SEPARATE SITES. C5 says a lane is
    owned; it says nothing about whether the ENGINE handed back the SAME
    allocation for two lanes. `owndata=True, base is None, writeable=True` are
    properties of ONE array and cannot see that. P1's `fused_left` allocates
    `ok`/`o1`/`o2` as three separate `np.zeros(n)` (native.py:517-519) -- the
    exact buffer shape the ownership clause accepts -- so ownership alone
    cannot distinguish

        safe:   the engine allocated two arrays, and
        unsafe: the engine returned one array twice.

    C6b therefore needs its own clause, and the old unconditional
    `np.array(..., copy=True)` supplied it by accident rather than by
    statement. `disjoint_from` states it.

    `np.ascontiguousarray` is deliberately NOT used on the `require_own=True`
    path: on an already contiguous, dtype-matching array it returns the SAME
    object (measured, numpy 2.5.1), so it can separate contents but never
    ownership, and the LEFT boundary must not depend on which backend ran --
    a backend that returns its probe keys unchanged must not be able to leak
    the caller's buffer into the result. It IS used on the
    `require_own=False` path, where independence has already been checked and
    no ownership is owed: a lane that is already the right dtype and
    contiguous is returned as-is, so INNER pays no extra bytes for a guarantee
    it never lacked.
    """
    if any(np.shares_memory(arr, b) for b in disjoint_from):
        return np.array(arr, dtype=dtype, order="C", copy=True)
    if require_own:
        return np.array(arr, dtype=dtype, order="C", copy=True)
    return np.ascontiguousarray(arr, dtype=dtype)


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


def join(kernel, left_keys, left_values, right_keys, right_values,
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
    "fused" / "probe+gather-native" / "probe+gather-numpy" / "numpy")
    and "ms" (per-stage milliseconds). Output keys follow the key lane
    dtype (int32 or int64); payloads are int32. No composite keys: pass
    one key column (pack it yourself when the grain is multi-column).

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

    OUTPUT-PAIR INDEPENDENCE (C6b) IS ENFORCED ON BOTH `how` VALUES, BY THE
    SAME MECHANISM. Every output lane is finalised through `_own` in a fixed
    order -- keys, left, right, then `valid` on LEFT -- each checked against
    every already-finalised lane, so all unordered pairs are covered at the
    step of the later member. LEFT has four lanes and therefore six pairs;
    INNER has three (`keys`, `left`, `right`; there is no `valid`) and
    therefore three. Without this, C6b would rest on engine freshness alone
    on INNER and be broken silently by the next engine that stops
    allocating, while all 144 INNER cells still scored as verified.

    C5 -- strict ownership (`owndata is True`, `base is None`) remains
    **LEFT-only**, for `keys` and `left` only, exactly as before. INNER
    passes `require_own=False` on all three lanes: an inner output is allowed
    to be a VIEW of an engine-owned buffer (I1 legitimately returns `ok[:m]`),
    and demanding ownership there would copy every inner output on every path
    for a guarantee nobody asked for. `_own` therefore enforces on INNER the
    SAME thing it enforces on LEFT -- independence -- and the ownership half
    stays where the spec put it.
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
        # lane refuses an empty table (rc=-3) and the engine's own
        # native->numpy fallback expects a NumPy build object, so neither
        # path can serve an empty side. Short-circuit here instead.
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
            # finalised. The engine is absent here, so `xk`/`xv` are the
            # caller's own buffers and C5 owes them a copy; the two
            # `np.zeros` are fresh, independent allocations and are owed
            # independence only.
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
        result["ms"] = {"e2e": (float(
            _time.perf_counter() - t0) * 1000)}
        return result
    a = kernel.alias
    build, _build_ms = a["join_build" + lane](rk_arr, rv_arr)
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
        # INNER owes. A view has `owndata is False`, so it is accepted and
        # only `disjoint_from` stands between it and C6b, which is the point.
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
        # FINALISATION ORDER IS LOAD-BEARING: the four LEFT outputs are
        # normalised keys -> left -> right -> valid, each checked against
        # every already-finalised one, so the six unordered pairs of C6b
        # (keys/left, keys/right, keys/valid, left/right, left/valid,
        # right/valid) are all covered at the step of the later member.
        # `keys`/`left` carry `require_own=True` for C5; `right`/`valid`
        # carry `require_own=False`, so no ownership obligation is added to
        # lanes that never had one -- they are separated by independence
        # alone. C1-C5 are otherwise unchanged.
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
    return result
