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

    ALIASING CONSEQUENCE, stated not hidden: `native_i64.join_left` returns
    the probe keys array unchanged (native_i64.py:371), so on the LEFT path
    the returned `keys` Series now SHARES memory with the caller's
    `left_keys` Series instead of with a private temporary. The bytes are
    identical and `to_numpy()` still copies, but a caller who mutates their
    own zero-copy source after the join now mutates the result. That is the
    same aliasing rule `nf.from_numpy` already has.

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
            result = {
                "keys": Series(kernel, tag,
                               np.ascontiguousarray(xk, dtype=kdt), kdt,
                               backend="cpu"),
                "left": Series(kernel, left_values.name,
                               np.ascontiguousarray(xv), "int32",
                               backend="cpu"),
                "right": Series(kernel, right_values.name,
                                np.zeros(n, dtype=np.int32), "int32",
                                backend="cpu"),
                "valid": Series(kernel, tag + "#valid",
                                np.zeros(n, dtype=bool), "bool",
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
        result = {
            "keys": Series(kernel, tag,
                           np.ascontiguousarray(ok), kdt,
                           backend="cpu"),
            "left": Series(kernel, left_values.name,
                           np.ascontiguousarray(o1), "int32",
                           backend="cpu"),
            "right": Series(kernel, right_values.name,
                            np.ascontiguousarray(o2), "int32",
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
        result = {
            "keys": Series(kernel, tag,
                           np.ascontiguousarray(full_k), kdt,
                           backend="cpu"),
            "left": Series(kernel, left_values.name,
                           np.ascontiguousarray(full_l), "int32",
                           backend="cpu"),
            "right": Series(kernel, right_values.name,
                            np.ascontiguousarray(full_r), "int32",
                            backend="cpu"),
            "valid": Series(kernel, tag + "#valid",
                            np.ascontiguousarray(
                                np.asarray(valid, dtype=bool)),
                            "bool", backend="cpu"),
        }
    result["backend"] = str(timing.get("backend", "unknown"))
    result["ms"] = {k: float(v) for k, v in timing.items()
                    if k != "backend"}
    return result
