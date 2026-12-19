# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""Native CPU capability: Rust primitives (ctypes, no PyO3) + numpy fallback.

STANDALONE module: only numpy/ctypes stdlib imports, no Builder/Extension
imports (NO INTERNAL IMPORTS rule). Production path untouched — research
scripts load this file directly by path until the primitives are proven;
manifest wiring (alias/mods/setup) happens only after proof.

Contract: every wrapper has identical outputs with backend available or
not (available=False never breaks correctness, only speed). Backend
absence (missing DLL, NUMFAST_NATIVE_DISABLE=1) -> numpy fallback.
EXCEPTIONS (NO fallback, a NAMED RuntimeError instead): the Window
`rolling_agg` wrappers (WINDOW_CONTRACT) and the S8 relational wrappers
compare/where/gather/mask/select/cumsum/shift/reduce -- the Rust kernels
are their only production compute path.
"""

# ONE documented exception to the NO-INTERNAL-IMPORTS rule above:
# `_default_native_dll` imports numfast._lib.native_env LAZILY, inside the
# function body, because an eager module-scope import runs while
# numfast/__init__ is still executing and numfast._lib/__init__ eagerly builds
# Series/Table -- a cycle. The rule exists so this file stays loadable BY PATH;
# a lazy import cannot break that, and without it this file's only candidate on
# a non-Windows host is a Windows path.


import ctypes
import functools
import os
import threading

import numpy as np

#: Idle scratch a `_ScratchPool` may retain, in bytes (see _ScratchPool).
#: Sized so ordinary columns (<= a few million rows) keep their warm buffers
#: while one huge call cannot pin its whole peak for the life of the process.
_SCRATCH_BUDGET = 64 << 20


def _default_native_dll():
    """The native binary this PLATFORM may load, or the legacy name if unreachable.

    This module is STANDALONE -- research scripts load it directly by path, with
    no `numfast` package booted -- so the import is INSIDE the function. At
    module scope it would run while `numfast/__init__` is still executing (this
    file is what the boot imports), and `numfast._lib.__init__` eagerly builds
    Series/Table: an eager import from here is a cycle. A lazy one is not -- by
    the time any of this runs the package is either fully imported or not
    imported at all, and both are safe.

    The ImportError arm is the research-script case: this file loaded by path
    with `numfast` not importable at all. There the literal is still the best
    available answer, and keeping it is strictly better than raising at import.
    """
    try:
        from numfast._lib.native_env import default_for
    except ImportError:
        return _LEGACY_DLL_DEFAULT
    return default_for(__file__) or _LEGACY_DLL_DEFAULT


#: Where the binary is: a Windows checkout path, kept ONLY as the last resort.
_LEGACY_DLL_DEFAULT = os.path.abspath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "..", "..", "..", "..", "numfast-native", "target",
    "x86_64-pc-windows-gnu", "release", "numfast_native.dll"))

_DLL_DEFAULT = _default_native_dll()

#: ABI generation this package requires. Mirrors `NF_ABI_VERSION` in
#: numfast-native/src/lib.rs; the two move together.
ABI_VERSION_REQUIRED = 1


class _AbiRefusal:
    """Stands in for the CDLL when the artefact's ABI generation is not ours.

    Every attribute access raises the NAMED error, and the object is NOT None,
    so `available()` stays true and no compatibility mirror can be selected
    just because the artefact is stale. An incompatible artefact must be loud;
    `NUMFAST_NATIVE_DISABLE=1` stays the explicit opt-out that enables the
    reference mirrors.
    """

    def __init__(self, message):
        self._message = message

    def __getattr__(self, name):
        raise RuntimeError(self._message)


_lib = None
_why = "unprobed"
_probe_env = None  # memoized (disable-flag, dll-path); same semantics, no CDLL reload
_lib_gen = 0  # monotonic generation of the loaded CDLL; see _abi_key
_select_ok = None  # memoized select/mask entry points (new ABI, optional until rebuilt)
_shift_ok = None  # memoized shift entry points (same optional-ABI discipline)
_map_ok = None  # memoized map entry points (same optional-ABI discipline)
_cumsum_ok = None  # memoized cumsum entry points (same optional-ABI discipline)
_rolling_ok = None  # memoized rolling entry points (Window: NO fallback)
_compare_ok = None  # memoized compare entry points (S8: NO fallback)
_where_ok = None  # memoized where entry points (S8: NO fallback)
_gather_ok = None  # memoized gather entry points (S8: NO fallback)
_reduce_ok = None  # memoized reduce entry points (S8: NO fallback)
_kleene_ok = None  # memoized Kleene validity entry point (S9)


def _abi_key():
    """Memo key for every optional-ABI memo: WHICH loaded object it describes.

    argtypes/restype live ON the CDLL object (they are attributes of the
    _FuncPtr entries ctypes caches in the CDLL's own __dict__), so such a memo
    is valid only for the exact object it configured. `_probe_env` -- the
    disable flag plus the dll path -- is NOT that identity: a disable/restore
    cycle rebuilds a FRESH CDLL under the SAME environment key, so an
    env-keyed memo handed back an un-argtyped CDLL and every 64-bit pointer
    went through as a C int (truncated, sign-extended) into Rust -> SIGSEGV.
    That is why the key is the object and not the environment.

    `_lib_gen` is bumped on every rebind of `_lib` and never repeats within one
    process, so a key recorded against an older CDLL can never compare equal to
    a live one. `id(_lib)` does not have that property -- CPython reuses the
    address of a freed object, so a new CDLL can land on the old one's id and a
    stale memo would match again.

    One key, one mechanism: every `_req_*` optional-ABI memo uses this, so a
    memo added later cannot forget to be invalidated.
    """
    return (_lib_gen, _lib is not None)


#: One lock for every lazy native-initialization memo: `_probe` rebinds the
#: CDLL and each `_req_*` memo is multi-field (key, verdict) state that must
#: never be observed half-written by another thread. Held only while probing
#: (microseconds, once per process); native calls run after it is released.
_init_lock = threading.RLock()


def _init_once(fn):
    """Serialize a probe body under `_init_lock` (see above)."""
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        with _init_lock:
            return fn(*args, **kwargs)
    return wrapper


@_init_once
def _probe():
    global _lib, _why, _probe_env, _lib_gen
    global _select_ok, _shift_ok, _map_ok, _cumsum_ok
    global _rolling_ok, _rng_ok, _compare_ok, _where_ok, _gather_ok
    global _reduce_ok, _kleene_ok
    key = (os.environ.get("NUMFAST_NATIVE_DISABLE"),
           os.environ.get("NUMFAST_NATIVE_DLL", _DLL_DEFAULT))
    if key == _probe_env and _why != "unprobed":
        return
    _probe_env = key
    # Reaching this point IS the rebind: a fresh CDLL, or None. Bump the
    # generation so every `_req_*` memo keyed by _abi_key() re-probes against
    # the new object instead of returning its stale verdict.
    _lib_gen += 1
    _select_ok = None  # DLL identity changed -> re-probe select entry points
    _shift_ok = None  # DLL identity changed -> re-probe shift entry points
    _map_ok = None  # DLL identity changed -> re-probe map entry points
    _cumsum_ok = None  # DLL identity changed -> re-probe cumsum entry points
    _rolling_ok = None  # DLL identity changed -> re-probe rolling entry points
    _compare_ok = None  # DLL identity changed -> re-probe compare entry points
    _where_ok = None  # DLL identity changed -> re-probe where entry points
    _gather_ok = None  # DLL identity changed -> re-probe gather entry points
    _reduce_ok = None  # DLL identity changed -> re-probe reduce entry points
    _kleene_ok = None  # DLL identity changed -> re-probe Kleene entry point
    # argtypes are set on the CDLL OBJECT, so a new CDLL has none. Without
    # this reset `_rng_ok` stays True and `_req_rng()` hands out the fresh
    # un-argtyped lib: every RNG call then raises ctypes.ArgumentError
    # ("int too long to convert"), which the driver's `except RuntimeError`
    # does not catch. One line, argument-type plumbing, no semantics.
    # This memo has no key of its own, so it is invalidated here by hand; the
    # keyed memos get the same guarantee from _abi_key() and must NOT be listed
    # here as well -- a hand reset that left its stale _KEY would pin them None.
    _rng_ok = None  # DLL identity changed -> re-probe RNG entry points
    if os.environ.get("NUMFAST_NATIVE_DISABLE") == "1":
        _lib, _why = None, "disabled-by-env"
        return
    path = os.environ.get("NUMFAST_NATIVE_DLL", _DLL_DEFAULT)
    try:
        lib = ctypes.CDLL(path)
        # ABI handshake: read the generation ONCE at bind time. An artefact
        # without the export or with another generation is refused by name -
        # never silently treated as absent (that would enable the mirrors).
        try:
            _ver = lib.nf_abi_version
            _ver.restype = ctypes.c_uint32
            found = int(_ver())
        except (OSError, AttributeError, ValueError):
            found = None
        if found != ABI_VERSION_REQUIRED:
            msg = (
                "native_cpu: incompatible native ABI version "
                "(found=%s, required=%d). Fix: rebuild the DLL from this tree "
                "(cargo build --release in numfast-native) or reinstall the "
                "wheel whose binary matches this numfast."
                % ("none" if found is None else found, ABI_VERSION_REQUIRED))
            _lib, _why = _AbiRefusal(msg), "abi-refused: " + msg
            return
        lib.nf_group_sum_count.argtypes = [ctypes.c_void_p] * 2 + [ctypes.c_size_t] + [ctypes.c_void_p] * 2 + [ctypes.c_size_t]
        lib.nf_group_sum_count.restype = ctypes.c_int32
        lib.nf_group_multi_sum_count.argtypes = [ctypes.c_void_p] * 2 + [ctypes.c_size_t] * 2 + [ctypes.c_void_p] * 2 + [ctypes.c_size_t]
        lib.nf_group_multi_sum_count.restype = ctypes.c_int32
        lib.nf_pack_i32_direct.argtypes = [ctypes.c_void_p] * 2 + [ctypes.c_int32, ctypes.c_size_t, ctypes.c_void_p]
        lib.nf_pack_i32_direct.restype = ctypes.c_int32
        lib.nf_pattern_encode.argtypes = [ctypes.c_void_p, ctypes.c_size_t] * 3 + [ctypes.c_void_p] * 4
        lib.nf_pattern_encode.restype = ctypes.c_int32
        lib.nf_sorted_run_i64.argtypes = [ctypes.c_void_p] * 2 + [ctypes.c_size_t] + [ctypes.c_void_p] * 3
        lib.nf_sorted_run_i64.restype = ctypes.c_int64
        lib.nf_sorted_run_f64.argtypes = [ctypes.c_void_p] * 2 + [ctypes.c_size_t] + [ctypes.c_void_p] * 3
        lib.nf_sorted_run_f64.restype = ctypes.c_int64
        lib.nf_carry_build_i64.argtypes = [ctypes.c_void_p] * 2 + [ctypes.c_size_t] + [ctypes.c_void_p] * 3
        lib.nf_carry_build_i64.restype = ctypes.c_int64
        lib.nf_carry_build_f64.argtypes = [ctypes.c_void_p] * 2 + [ctypes.c_size_t] + [ctypes.c_void_p] * 3
        lib.nf_carry_build_f64.restype = ctypes.c_int64
        _lib, _why = lib, "loaded:" + path
    except (OSError, AttributeError) as e:
        _lib, _why = None, "unavailable:%s" % e


def available():
    """True when the Rust backend is loaded (call every time: env-aware)."""
    _probe()
    return _lib is not None


def why():
    _probe()
    return _why


def abi_refusal():
    """The ABI refusal message when a found artefact was refused, else None.

    A refused artefact is never a fallback signal: a caller that would
    otherwise take a compatibility mirror must raise this by name instead.
    Only the explicit `NUMFAST_NATIVE_DISABLE=1` opt-out enables the mirrors;
    a missing artefact stays the documented no-native fallback.
    """
    _probe()
    if isinstance(_lib, _AbiRefusal):
        return _lib._message
    return None


@_init_once
def _req_native():
    _probe()
    if _lib is None:
        raise RuntimeError("native_cpu backend %s" % _why)
    return _lib


@_init_once
def _req_select():
    """Select/mask entry points (new ABI): lib or None (fallback owns it).

    Optional until the DLL is rebuilt with select kernels: missing symbols
    disable only select/mask native paths, never the proven groupby/pack
    paths (no whole-backend unavailable cascade).
    """
    global _select_ok
    _probe()
    if _lib is None:
        return None
    if _select_ok is None:
        try:
            _lib.nf_select_count.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
            _lib.nf_select_count.restype = ctypes.c_int64
            # The scatter lanes return i64 (rows written), matching
            # nf_select_count -- abi/census.json is the ABI authority.
            for _name in ("nf_select_scatter_i32", "nf_select_scatter_f32",
                          "nf_select_scatter_f64", "nf_select_scatter_i64",
                          "nf_select_scatter_u8"):
                _fn = getattr(_lib, _name)
                _fn.argtypes = [ctypes.c_void_p] * 2 + [
                    ctypes.c_size_t, ctypes.c_void_p]
                _fn.restype = ctypes.c_int64
            _lib.nf_mask_and.argtypes = [ctypes.c_void_p] * 2 + [ctypes.c_size_t, ctypes.c_void_p]
            _lib.nf_mask_and.restype = ctypes.c_int32
            _lib.nf_mask_or.argtypes = [ctypes.c_void_p] * 2 + [ctypes.c_size_t, ctypes.c_void_p]
            _lib.nf_mask_or.restype = ctypes.c_int32
            _lib.nf_mask_not.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
            _lib.nf_mask_not.restype = ctypes.c_int32
            # S9 additive bitwise exports for packed bit masks. Optional:
            # an older DLL without them must not disable the normalized
            # mask lane, so they are registered separately.
            try:
                _lib.nf_mask_and_bits.argtypes = [ctypes.c_void_p] * 2 + [ctypes.c_size_t, ctypes.c_void_p]
                _lib.nf_mask_and_bits.restype = ctypes.c_int32
                _lib.nf_mask_or_bits.argtypes = [ctypes.c_void_p] * 2 + [ctypes.c_size_t, ctypes.c_void_p]
                _lib.nf_mask_or_bits.restype = ctypes.c_int32
            except (OSError, AttributeError, ValueError):
                pass
            # Touch one symbol to force lazy Windows lookup now, not mid-query.
            _ = _lib.nf_select_count
            _select_ok = True
        except (OSError, AttributeError, ValueError):
            _select_ok = False
    return _lib if _select_ok else None


def select_available():
    """True when select/mask native entry points are present (env-aware)."""
    return _req_select() is not None


@_init_once
def _req_kleene():
    """Kleene validity entry point (nf_kleene_valid): lib or None."""
    global _kleene_ok
    _probe()
    if _lib is None:
        return None
    if _kleene_ok is None:
        try:
            fn = _lib.nf_kleene_valid
            fn.argtypes = [ctypes.c_void_p] * 4 + [
                ctypes.c_size_t, ctypes.c_uint32, ctypes.c_void_p]
            fn.restype = ctypes.c_int32
            _ = _lib.nf_kleene_valid  # force Windows lookup now
            _kleene_ok = True
        except (OSError, AttributeError, ValueError):
            _kleene_ok = False
    return _lib if _kleene_ok else None


def kleene_valid(a, va, b, vb, op):
    """Kleene 3VL validity of `mask and/or`, one Rust pass (nf_kleene_valid).

    a/b are per-row mask bytes, va/vb per-row validity bytes (None = all
    valid). Returns contiguous u8 0/1. NO NumPy compute fallback.
    """
    a = np.ascontiguousarray(np.asarray(a, dtype=np.uint8)).ravel()
    b = np.ascontiguousarray(np.asarray(b, dtype=np.uint8)).ravel()
    if a.size != b.size:
        raise ValueError(f"kleene size mismatch {a.size} != {b.size}")
    n = a.size
    vu_a = _valid_u8(va, n)
    vu_b = _valid_u8(vb, n)
    out = np.empty(n, dtype=np.uint8)
    if n == 0:
        return out
    lib = _req_kleene()
    if lib is None:
        raise RuntimeError(
            "native_cpu: Kleene validity backend unavailable (%s)" % _why)
    rc = _req_symbol(lib, "nf_kleene_valid")(
        a.ctypes.data, vu_a.ctypes.data, b.ctypes.data, vu_b.ctypes.data, n,
        1 if op == "and" else 0, out.ctypes.data)
    if rc != 0:
        raise RuntimeError("native_cpu: nf_kleene_valid rc=%d" % rc)
    return out


# ---------------- numpy fallbacks (correctness reference) ----------------

def _fb_sum_count(keys, vals, g):
    return (np.bincount(keys, weights=vals, minlength=g).astype(np.float64),
            np.bincount(keys, minlength=g).astype(np.int64))


def _fb_multi(keys, cols, g):
    sums = [np.bincount(keys, weights=c, minlength=g) for c in cols]
    return sums, np.bincount(keys, minlength=g).astype(np.int64)


def _fb_pack(k1, k2, m2):
    out = np.empty(k1.size, dtype=np.int32)
    np.multiply(k1, np.int32(m2), out=out)
    np.add(out, k2, out=out)
    return out


def _fb_pattern_buffers(data, offs, prefix):
    n = offs.size - 1
    codes = np.zeros(n, dtype=np.int32)
    valid = np.zeros(n, dtype=np.uint8)
    ends = np.cumsum(np.diff(offs.astype(np.int64)))
    rows = np.split(np.frombuffer(data, dtype=np.uint8), ends[:-1])
    p = prefix.encode() if isinstance(prefix, str) else bytes(prefix)
    width = -1
    for i, r in enumerate(rows):
        b = bytes(r)
        if not b.startswith(p):
            continue
        body = b[len(p):]
        neg = body.startswith(b"-")
        core = body[1:] if neg else body
        if not core or any(not (48 <= x <= 57) for x in core):
            continue
        mag = int(core)
        if mag > (2**31 if neg else 2**31 - 1):
            raise OverflowError(i)
        codes[i] = -mag if neg else mag
        valid[i] = 1
        width = max(width, len(core))
    return codes, valid, width


def _fb_select(values, eff):
    values = np.asarray(values)
    eff = np.asarray(eff, dtype=bool)
    if eff.size != values.size:
        raise ValueError(
            f"filter values/mask size mismatch {values.size} != {eff.size}")
    return values[eff]


def _fb_mask_and(a, b):
    a = np.asarray(a)
    b = np.asarray(b)
    if a.dtype != np.dtype(bool) or b.dtype != np.dtype(bool):
        raise TypeError("mask input must be bool")
    if a.size != b.size:
        raise ValueError(f"mask size mismatch {a.size} != {b.size}")
    return a & b


def _fb_mask_or(a, b):
    a = np.asarray(a)
    b = np.asarray(b)
    if a.dtype != np.dtype(bool) or b.dtype != np.dtype(bool):
        raise TypeError("mask input must be bool")
    if a.size != b.size:
        raise ValueError(f"mask size mismatch {a.size} != {b.size}")
    return a | b


def _fb_mask_not(a):
    a = np.asarray(a)
    if a.dtype != np.dtype(bool):
        raise TypeError("mask input must be bool")
    return ~a


def _fb_carry(counts_m, sums_m):
    pos = np.flatnonzero(counts_m)
    return pos.astype(np.int64), counts_m[pos], sums_m[pos]


def resolve_on_worse(native_ms, alt_native_ms=None, fallback_ms=None):
    """Native-worse policy (pure, no hardcode): native -> alt-native -> fallback.

    Caller measures (or reuses gate numbers); this only orders attempts:
    returns 'native' if it is fastest or no measurement says otherwise,
    else 'alt' when an alternate native algorithm (e.g. carry vs fused,
    sorted vs dense) beats both native-direct and the fallback, else
    'fallback'. No thresholds, no dataset names.
    """
    cands = {"native": native_ms}
    if alt_native_ms is not None:
        cands["alt"] = alt_native_ms
    if fallback_ms is not None:
        cands["fallback"] = fallback_ms
    return min(cands, key=lambda k: cands[k])


# Variant entry points (int families, additive research ABI in one DLL).
# V_DENSE=0: i64 = unchecked dense scatter (checked add); i32 = range-checked
# scatter (checked add). rc: 0 ok, -2 BAD_RANGE, -3 BAD_VARIANT, -4 OVERFLOW.
_V_LIB_OK = None
_V_LIB_KEY = None


@_init_once
def _req_variant():
    """Variant int kernels (additive ABI): lib or None (fallback owns it).

    Never disables the proven groupby/pack paths: missing symbols only
    disable int-direct lanes, never the f64 backend.
    """
    global _V_LIB_OK, _V_LIB_KEY
    _probe()
    key = _abi_key()
    if _V_LIB_KEY == key:
        return _lib if _V_LIB_OK else None
    _V_LIB_KEY = key
    _V_LIB_OK = False
    if _lib is None:
        return None
    try:
        _lib.nf_group_variant_i64.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t,
            ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
        _lib.nf_group_variant_i64.restype = ctypes.c_int32
        _lib.nf_group_variant_i32.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t,
            ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
        _lib.nf_group_variant_i32.restype = ctypes.c_int32
        _ = _lib.nf_group_variant_i64  # force Windows lookup now
        _V_LIB_OK = True
    except (OSError, AttributeError, ValueError):
        _V_LIB_OK = False
    return _lib if _V_LIB_OK else None


def variant_available():
    """True when int-direct variant kernels are present (env-aware)."""
    return _req_variant() is not None


def i32_gate_ok(vals, n=None, _b=None):
    """int32-direct gate on precomputed (mn,mx) or one C-speed probe.

    Conservative: every group sum <= n*maxabs (all rows in one group),
    so n*maxabs < 2**31-1 proves no int32 lane can overflow. No dataset
    names, no cardinalities: pure (n, bounds) observables.
    """
    vals = np.ascontiguousarray(vals, dtype=np.int32) \
        if np.asarray(vals).dtype != np.dtype(np.int32) else np.ascontiguousarray(vals)
    if _b is None:
        if vals.size == 0:
            return True
        try:
            mn, mx = int(vals.min()), int(vals.max())
        except (ValueError, OverflowError):
            return False
    else:
        mn, mx = _b
    nn = vals.size if n is None else int(n)
    return nn * max(abs(mn), abs(mx)) < 2 ** 31 - 1


def _fb_i32(keys, vals, g):
    sums = np.bincount(keys, weights=vals.astype(np.int64),
                       minlength=g).astype(np.int32)
    return sums, np.bincount(keys, minlength=g).astype(np.int64)


def _fb_i64(keys, ticks, g):
    return (np.bincount(keys, weights=ticks.astype(np.int64),
                        minlength=g).astype(np.int64),
            np.bincount(keys, minlength=g).astype(np.int64))


def sum_count_i32(keys, vals, g):
    """int32-direct dense aggregate: zero-copy int32 in/out, exact ints.

    Overflow is an explicit OverflowError (never wraps); out-of-range key
    raises RuntimeError. Backend absent -> exact numpy fallback.
    """
    keys = np.ascontiguousarray(keys, dtype=np.int32)
    vals = np.ascontiguousarray(vals, dtype=np.int32)
    lib = _req_variant()
    if lib is None:
        return _fb_i32(keys, vals, g)
    sums = np.zeros(g, dtype=np.int32)
    counts = np.zeros(g, dtype=np.int64)
    rc = lib.nf_group_variant_i32(keys.ctypes.data, vals.ctypes.data,
                                  keys.size, 0, sums.ctypes.data,
                                  counts.ctypes.data, g)
    if rc == -4:
        raise OverflowError("sum_count_i32: int32 accumulator overflow")
    assert rc == 0, rc
    return sums, counts


def sum_count_i64(keys, ticks, g):
    """int64-direct dense aggregate: zero-copy int64 in/out, exact ints.

    Same contract as sum_count_i32 with int64 lanes (no 2**53 caveat).
    """
    keys = np.ascontiguousarray(keys, dtype=np.int32)
    ticks = np.ascontiguousarray(ticks, dtype=np.int64)
    lib = _req_variant()
    if lib is None:
        return _fb_i64(keys, ticks, g)
    sums = np.zeros(g, dtype=np.int64)
    counts = np.zeros(g, dtype=np.int64)
    # V_CHECKED (1), never V_DENSE (0): variant=0 reaches dense_scatter_i64
    # (scaled.rs:28-48) which indexes sums[widen_usize(keys[i])] with no
    # key_in_range, so one out-of-range dense key -- and widen_usize
    # sign-extends, so a NEGATIVE key becomes usize::MAX -- is a Rust
    # panic, and Cargo.toml sets panic="abort", so the whole CPython
    # process dies (0xC0000409, no traceback, no finally). variant=1
    # reaches checked_scatter_i64 (scaled.rs:53-76) which returns
    # BAD_RANGE (-2) instead. Same loop, one #[inline(always)] compare.
    # The in-range result is bit-identical (integer adds commute).
    rc = lib.nf_group_variant_i64(keys.ctypes.data, ticks.ctypes.data,
                                  keys.size, 1, sums.ctypes.data,
                                  counts.ctypes.data, g)
    if rc == -4:
        raise OverflowError("sum_count_i64: int64 accumulator overflow")
    if rc == -2:
        raise RuntimeError("sum_count_i64: dense key outside [0, %d)" % g)
    assert rc == 0, rc
    return sums, counts


def mixed_sum_count(keys, cols, g, _bounds=None):
    """Per-column dtype routing, zero conversions on the int fast lane.

    int32 col + i32 gate (bounds from caller probe or one C scan) ->
    int32-direct kernel (zero-copy); other int kinds -> int64-direct
    (int64 zero-copy, narrower widened once); floats -> proven f64 path.
    One key pass per column (measured: narrow passes beat 1 strided
    fused pass + conversions on low-card; bandwidth-tied on high-card).
    Any lane failure (overflow/range/backend) -> None: caller runs the
    proven f64 multi path verbatim. Returns ([sums...], counts) with
    native per-col dtypes, or None.
    """
    try:
        keys = np.ascontiguousarray(keys, dtype=np.int32)
        raw = [np.ascontiguousarray(c) for c in cols]
        if not available() or _req_variant() is None:
            return None
        n = int(keys.size)
        outs, counts = [], None
        for i, c in enumerate(raw):
            b = None if _bounds is None else _bounds[i]
            if c.dtype == np.dtype(np.int32):
                if i32_gate_ok(c, n, _b=b):
                    s, cc = sum_count_i32(keys, c, g)
                else:
                    # Beyond int32 lanes but int64-proven by caller gate:
                    # widen once, exact int64 lane (never f64 lossy).
                    s, cc = sum_count_i64(
                        keys, np.ascontiguousarray(c, dtype=np.int64), g)
            elif c.dtype.kind in "iu":
                if c.dtype != np.dtype(np.int64):
                    c = np.ascontiguousarray(c, dtype=np.int64)
                s, cc = sum_count_i64(keys, c, g)
            elif c.dtype.kind == "f":
                c = np.ascontiguousarray(c, dtype=np.float64)
                s, cc = fused_sum_count(keys, c, g)
            else:
                return None
            outs.append(s)
            if counts is None:
                counts = cc
        return outs, counts
    except (OverflowError, RuntimeError, AssertionError, MemoryError,
            ValueError):
        return None


# P2 (sum-only) entry points: additive research ABI in the same DLL
# (nf_group_mixed_sum_only + nf_group_count_only). Missing symbols (old
# DLL) -> None: caller runs the proven path verbatim. Same memo pattern
# as _req_variant (first touch configures; warm single-threaded).
_MIX_LIB_OK = None
_MIX_LIB_KEY = None


@_init_once
def _req_mixed():
    """Sum-only kernels (additive ABI): lib or None (fallback owns it).

    Never disables the proven groupby/pack paths: missing symbols only
    disable the sum-only fast lane, never the f64/int backends.
    """
    global _MIX_LIB_OK, _MIX_LIB_KEY
    _probe()
    key = _abi_key()
    if _MIX_LIB_KEY == key:
        return _lib if _MIX_LIB_OK else None
    _MIX_LIB_KEY = key
    _MIX_LIB_OK = False
    if _lib is None:
        return None
    try:
        _lib.nf_group_mixed_sum_only.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
        _lib.nf_group_mixed_sum_only.restype = ctypes.c_int32
        _lib.nf_group_count_only.argtypes = [
            ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p,
            ctypes.c_size_t]
        _lib.nf_group_count_only.restype = ctypes.c_int32
        _ = _lib.nf_group_mixed_sum_only  # force Windows lookup now
        _MIX_LIB_OK = True
    except (OSError, AttributeError, ValueError):
        _MIX_LIB_OK = False
    return _lib if _MIX_LIB_OK else None


def mixed_available():
    """True when sum-only kernels are present (env-aware)."""
    return _req_mixed() is not None


# Q5-P3 (owner-group) entry point: additive research ABI in the same DLL
# (nf_group_owner_2i32_1f64). Missing symbol (old DLL) -> False: caller
# runs the proven S-states path verbatim. Same memo pattern as _req_mixed
# (first touch configures; warm single-threaded).
_OWNER_LIB_OK = None
_OWNER_LIB_KEY = None


@_init_once
def _req_owner():
    """Owner-shard kernel (additive ABI): lib or None (fallback owns it).

    Never disables the proven groupby/pack paths: missing symbol only
    disables the owner-group fast lane, never the f64/int backends.
    """
    global _OWNER_LIB_OK, _OWNER_LIB_KEY
    _probe()
    key = _abi_key()
    if _OWNER_LIB_KEY == key:
        return _lib if _OWNER_LIB_OK else None
    _OWNER_LIB_KEY = key
    _OWNER_LIB_OK = False
    if _lib is None:
        return None
    try:
        _lib.nf_group_owner_2i32_1f64.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t,
            ctypes.c_size_t, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
        _lib.nf_group_owner_2i32_1f64.restype = ctypes.c_int32
        _ = _lib.nf_group_owner_2i32_1f64  # force Windows lookup now
        _OWNER_LIB_OK = True
    except (OSError, AttributeError, ValueError):
        _OWNER_LIB_OK = False
    return _lib if _OWNER_LIB_OK else None


def owner_available():
    """True when the owner-shard kernel is present (env-aware)."""
    return _req_owner() is not None


def owner_shard_into(keys, a, b, c, lo, hi, m, s1, s2, s3, cc):
    """One owner shard over caller-shared outputs (zero-copy, no merge).

    keys/a/b/c: int32/int32/int32/float64 (contiguous views, no copies);
    s1/s2 int32, s3 float64, cc int64 shared dense state (only lanes
    [lo, hi) written — disjoint across concurrent shards, each lane
    zeroed exactly once by its owner). True on rc==0; False on backend /
    range / overflow failure (fallback owns the query, never wraps).
    """
    try:
        lib = _req_owner()
        if lib is None:
            return False
        keys = np.ascontiguousarray(keys, dtype=np.int32)
        av = np.ascontiguousarray(a, dtype=np.int32)
        bv = np.ascontiguousarray(b, dtype=np.int32)
        cv = np.ascontiguousarray(c, dtype=np.float64)
        rc = lib.nf_group_owner_2i32_1f64(
            keys.ctypes.data, av.ctypes.data, bv.ctypes.data,
            cv.ctypes.data, keys.size, int(lo), int(hi),
            np.ascontiguousarray(s1).ctypes.data,
            np.ascontiguousarray(s2).ctypes.data,
            np.ascontiguousarray(s3).ctypes.data,
            np.ascontiguousarray(cc).ctypes.data, int(m))
        return rc == 0
    except (OverflowError, RuntimeError, AssertionError, MemoryError,
            ValueError):
        return False


# P4 (fused pack+aggregate) entry points: additive ABI in the same DLL
# (nf_pack_sum_count_i32 + nf_pack_sum_count_f64). Missing symbols (old
# DLL) -> fallback owns it: caller runs the proven pack+groupby path
# verbatim. Same memo pattern as _req_mixed (first touch configures;
# warm single-threaded).
_FUSE_LIB_OK = None
_FUSE_LIB_KEY = None


@_init_once
def _req_fused():
    """Fused pack+aggregate kernels (additive ABI): lib or None.

    Never disables the proven pack/groupby paths: missing symbols only
    disable the fused fast lane, never the pack or aggregate backends.
    """
    global _FUSE_LIB_OK, _FUSE_LIB_KEY
    _probe()
    key = _abi_key()
    if _FUSE_LIB_KEY == key:
        return _lib if _FUSE_LIB_OK else None
    _FUSE_LIB_KEY = key
    _FUSE_LIB_OK = False
    if _lib is None:
        return None
    try:
        _lib.nf_pack_sum_count_i32.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32,
            ctypes.c_void_p, ctypes.c_size_t,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
        _lib.nf_pack_sum_count_i32.restype = ctypes.c_int32
        _lib.nf_pack_sum_count_f64.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32,
            ctypes.c_void_p, ctypes.c_size_t,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
        _lib.nf_pack_sum_count_f64.restype = ctypes.c_int32
        _ = _lib.nf_pack_sum_count_i32  # force Windows lookup now
        _FUSE_LIB_OK = True
    except (OSError, AttributeError, ValueError):
        _FUSE_LIB_OK = False
    return _lib if _FUSE_LIB_OK else None


def fused_available():
    """True when fused pack+aggregate kernels are present (env-aware)."""
    return _req_fused() is not None


def _fb_fused(k1, k2, m2, vals, g):
    keys = (np.ascontiguousarray(k1, dtype=np.int32).astype(np.int64)
            * np.int64(m2)
            + np.ascontiguousarray(k2, dtype=np.int32).astype(np.int64))
    keys = np.ascontiguousarray(keys, dtype=np.int32)
    vals = np.ascontiguousarray(vals)
    if vals.dtype.kind in "iu":
        w = vals.astype(np.int64, copy=False)
        sums = np.bincount(keys, weights=w, minlength=g)
    else:
        w = vals.astype(np.float64, copy=False)
        sums = np.bincount(keys, weights=w, minlength=g)
    return sums, np.bincount(keys, minlength=g).astype(np.int64)


def pack_sum_count_i32(k1, k2, m2, vals, g):
    """Fused pack + int32 sum+count: no packed-key buffer, exact ints.

    Overflow is an explicit OverflowError (never wraps); pack/key range
    raises RuntimeError. Backend absent -> exact numpy fallback.
    """
    k1 = np.ascontiguousarray(k1, dtype=np.int32)
    k2 = np.ascontiguousarray(k2, dtype=np.int32)
    vals = np.ascontiguousarray(vals, dtype=np.int32)
    lib = _req_fused()
    if lib is None:
        s, c = _fb_fused(k1, k2, m2, vals, g)
        return s.astype(np.int32), c
    sums = np.zeros(g, dtype=np.int32)
    counts = np.zeros(g, dtype=np.int64)
    rc = lib.nf_pack_sum_count_i32(k1.ctypes.data, k2.ctypes.data,
                                   int(m2), vals.ctypes.data, k1.size,
                                   sums.ctypes.data, counts.ctypes.data, g)
    if rc == -4:
        raise OverflowError("pack_sum_count_i32: int32 accumulator overflow")
    assert rc == 0, rc
    return sums, counts


def pack_sum_count_f64(k1, k2, m2, vals, g):
    """Fused pack + float64 sum+count: no packed-key buffer.

    Same contract as pack_sum_count_i32 with float64 lanes (no 2**53
    caveat); accumulation order matches dense_scatter (bit-exact).
    """
    k1 = np.ascontiguousarray(k1, dtype=np.int32)
    k2 = np.ascontiguousarray(k2, dtype=np.int32)
    vals = np.ascontiguousarray(vals, dtype=np.float64)
    lib = _req_fused()
    if lib is None:
        return _fb_fused(k1, k2, m2, vals, g)
    sums = np.zeros(g, dtype=np.float64)
    counts = np.zeros(g, dtype=np.int64)
    rc = lib.nf_pack_sum_count_f64(k1.ctypes.data, k2.ctypes.data,
                                   int(m2), vals.ctypes.data, k1.size,
                                   sums.ctypes.data, counts.ctypes.data, g)
    assert rc == 0, rc
    return sums, counts


def count_only(keys, g):
    """Keys-only occupancy: counts[0..g], exact (native or numpy)."""
    keys = np.ascontiguousarray(keys, dtype=np.int32)
    lib = _req_mixed()
    if lib is None:
        return np.bincount(keys, minlength=g).astype(np.int64)
    counts = np.zeros(g, dtype=np.int64)
    rc = lib.nf_group_count_only(keys.ctypes.data, keys.size,
                                 counts.ctypes.data, g)
    assert rc == 0, rc
    return counts


def mixed_sum_only_count(keys, cols, g, _bounds=None):
    """P2: decoupled counts + single sum-only pass over int+float lanes.

    One keys-only count pass plus ONE pass over all value lanes (no
    counts RMW inside the value loop). Generic over lane counts: any mix
    of int32 (i32-gated) + float columns; int64/other columns -> None
    (proven per-column path owns them, never a silent lossy route).
    i32 gate failure / overflow / range / backend -> None: caller runs
    the proven path verbatim. Returns ([sums...], counts) with native
    per-col dtypes (int32 sums stay int32, floats float64), or None.
    f64 accumulation order matches dense_scatter (bit-exact).
    """
    try:
        keys = np.ascontiguousarray(keys, dtype=np.int32)
        raw = [np.ascontiguousarray(c) for c in cols]
        lib = _req_mixed()
        if lib is None:
            return None
        n = int(keys.size)
        i32c, f64c, order = [], [], []
        for i, c in enumerate(raw):
            b = None if _bounds is None else _bounds[i]
            if c.dtype == np.dtype(np.int32):
                if not i32_gate_ok(c, n, _b=b):
                    return None
                order.append(("i", len(i32c)))
                i32c.append(c)
            elif c.dtype.kind == "f":
                order.append(("f", len(f64c)))
                f64c.append(np.ascontiguousarray(c, dtype=np.float64))
            else:
                return None
        ni, nf = len(i32c), len(f64c)
        # SoA flats (one assembly copy; measured part of the win).
        i32a = (np.ascontiguousarray(np.stack(i32c).reshape(-1))
                if ni else np.zeros(0, dtype=np.int32))
        f64a = (np.ascontiguousarray(np.stack(f64c).reshape(-1))
                if nf else np.zeros(0, dtype=np.float64))
        s32 = np.zeros(ni * g, dtype=np.int32)
        s64 = np.zeros(nf * g, dtype=np.float64)
        rc = lib.nf_group_mixed_sum_only(
            keys.ctypes.data,
            i32a.ctypes.data if ni else None,
            f64a.ctypes.data if nf else None, n, ni, nf,
            s32.ctypes.data if ni else None,
            s64.ctypes.data if nf else None, g)
        if rc != 0:
            return None
        counts = count_only(keys, g)
        outs = [None] * len(raw)
        for j, (k, ci) in enumerate(order):
            outs[j] = (s32[ci * g:(ci + 1) * g] if k == "i"
                       else s64[ci * g:(ci + 1) * g])
        return outs, counts
    except (OverflowError, RuntimeError, AssertionError, MemoryError,
            ValueError):
        return None


def fused_sum_count(keys, vals, g):
    keys = np.ascontiguousarray(keys, dtype=np.int32)
    vals = np.ascontiguousarray(vals, dtype=np.float64)
    if not available():
        raise RuntimeError(
            "native_cpu: group aggregation backend unavailable (%s)" % _why)
    lib = _req_native()
    sums = np.zeros(g)
    counts = np.zeros(g, dtype=np.int64)
    rc = lib.nf_group_sum_count(keys.ctypes.data, vals.ctypes.data, keys.size,
                                sums.ctypes.data, counts.ctypes.data, g)
    assert rc == 0, rc
    return sums, counts


def multi_sum_count(keys, cols, g):
    keys = np.ascontiguousarray(keys, dtype=np.int32)
    cols = [np.ascontiguousarray(c, dtype=np.float64) for c in cols]
    ncols = len(cols)
    if not available():
        raise RuntimeError(
            "native_cpu: group aggregation backend unavailable (%s)" % _why)
    lib = _req_native()
    vflat = np.ascontiguousarray(np.stack(cols).reshape(-1))
    sums = np.zeros(ncols * g)
    counts = np.zeros(g, dtype=np.int64)
    rc = lib.nf_group_multi_sum_count(keys.ctypes.data, vflat.ctypes.data, keys.size,
                                      ncols, sums.ctypes.data, counts.ctypes.data, g)
    assert rc == 0, rc
    return [sums[i * g:(i + 1) * g] for i in range(ncols)], counts


# ---------------- relational S4: sorted group ids + dense aggregation ----------
# The CPU driver's grouped path has NO NumPy sort/unique/bincount alternative
# for the migrated shapes: a missing DLL symbol is a NAMED RuntimeError, never
# a silent reference result. These are the same kernels the Node executor
# drives (numfast-native/src/series/group.rs), reached through nf_group_*.

_G_LIB_OK = None
_G_LIB_KEY = None


@_init_once
def _req_group_rel():
    """Group kernels (nf_group_* ids + dense accum): lib or None (must refuse)."""
    global _G_LIB_OK, _G_LIB_KEY
    _probe()
    key = _abi_key()
    if _G_LIB_KEY == key:
        return _lib if _G_LIB_OK else None
    _G_LIB_KEY = key
    _G_LIB_OK = False
    if _lib is None:
        return None
    try:
        v, z = ctypes.c_void_p, ctypes.c_size_t
        _lib.nf_group_id_sorted_i64.argtypes = [v, z, z, v, v, v]
        _lib.nf_group_id_sorted_i64.restype = ctypes.c_int32
        for lane in ("i64", "f64", "f32"):
            fn = getattr(_lib, "nf_group_accum_" + lane)
            fn.argtypes = [v, v, v, z, z, v, v, v, v, v, v]
            fn.restype = ctypes.c_int32
        for lane in ("i64", "f64"):
            fn = getattr(_lib, "nf_group_var_" + lane)
            fn.argtypes = [v, v, v, z, z, ctypes.c_uint32, v, v, v]
            fn.restype = ctypes.c_int32
        _lib.nf_group_minmax_to_f64.argtypes = [v, v, v, z, v, v]
        _lib.nf_group_minmax_to_f64.restype = ctypes.c_int32
        _lib.nf_group_minmax_f32_to_f64.argtypes = [v, v, v, z, v, v]
        _lib.nf_group_minmax_f32_to_f64.restype = ctypes.c_int32
        for lane in ("i32", "i64", "f64"):
            fn = getattr(_lib, "nf_group_run_count_" + lane)
            fn.argtypes = [v, v, z, z, v]
            fn.restype = ctypes.c_int32
        _ = _lib.nf_group_id_sorted_i64  # force Windows lookup now
        _G_LIB_OK = True
    except (OSError, AttributeError, ValueError):
        _G_LIB_OK = False
    return _lib if _G_LIB_OK else None


def _group_lib():
    lib = _req_group_rel()
    if lib is None:
        raise RuntimeError(
            "native_cpu: group backend unavailable (%s)" % _why)
    return lib


def group_ids_sorted(keys_i64, n, nkeys):
    """Dense group ids from a sorted i64 key tuple: (gid, ukeys[G,ng], ng).

    keys_i64 is the SoA block (nkeys*n, column-major) already sorted
    lexicographically by (c0, c1, ...). gid is non-decreasing int32.
    """
    lib = _group_lib()
    n, nkeys = int(n), int(nkeys)
    keys_i64 = np.ascontiguousarray(keys_i64, dtype=np.int64)
    if keys_i64.size != nkeys * n:
        raise ValueError(
            f"group keys block {keys_i64.size} != nkeys*n {nkeys * n}")
    gid = np.empty(n, dtype=np.int32)
    ukeys = np.empty(max(nkeys * n, 1), dtype=np.int64)
    ng = np.zeros(1, dtype=np.int64)
    rc = _req_symbol(lib, "nf_group_id_sorted_i64")(
        keys_i64.ctypes.data, n, nkeys, gid.ctypes.data, ukeys.ctypes.data,
        ng.ctypes.data)
    if rc != 0:
        raise RuntimeError("native_cpu: nf_group_id_sorted_i64 rc=%d" % rc)
    g = int(ng[0])
    return gid, ukeys[:nkeys * g].reshape(nkeys, g), g


def group_accum(gid, values, valid, g, lane):
    """Dense per-group accumulation in one Rust pass.

    Returns {sums, counts, mins, maxs, found, empty}: sums/mins/maxs in the
    lane dtype, counts int64, found u8, empty = number of groups with no
    valid row (the CPU turns an empty min/max into NaN).
    """
    lib = _group_lib()
    gid = np.ascontiguousarray(gid, dtype=np.int32)
    values = _as_lane(values, lane)
    n = int(values.size)
    valid = _valid_u8(valid, n)
    g = int(g)
    sums = np.zeros(g, dtype=_LANE_NP[lane])
    counts = np.zeros(g, dtype=np.int64)
    mins = np.zeros(g, dtype=_LANE_NP[lane])
    maxs = np.zeros(g, dtype=_LANE_NP[lane])
    found = np.zeros(g, dtype=np.uint8)
    empty = np.zeros(1, dtype=np.int64)
    rc = _req_symbol(lib, "nf_group_accum_" + lane)(
        gid.ctypes.data, values.ctypes.data, valid.ctypes.data, n, g,
        sums.ctypes.data, counts.ctypes.data, mins.ctypes.data,
        maxs.ctypes.data, found.ctypes.data, empty.ctypes.data)
    if rc != 0:
        raise RuntimeError("native_cpu: nf_group_accum_%s rc=%d" % (lane, rc))
    return {"sums": sums, "counts": counts, "mins": mins, "maxs": maxs,
            "found": found, "empty": int(empty[0])}


def group_var(gid, values, valid, g, ddof=0, lane=None):
    """Dense per-group variance in one Rust pass (S14 B6).

    Returns {var, counts, found}: var already carries ddof (NaN for an empty
    group or count <= ddof), counts are the observations (valid and not NaN),
    found is 1 iff the group saw one. Integer measures ride the exact i64
    lane (i128 sum + u256 sumsq), floats the shifted two-pass f64 lane.
    """
    lib = _group_lib()
    gid = np.ascontiguousarray(gid, dtype=np.int32)
    values = np.asarray(values).ravel()
    if lane is None:
        lane = "f64" if values.dtype.kind == "f" else "i64"
    values = _as_lane(values, lane)
    n = int(values.size)
    valid = _valid_u8(valid, n)
    g = int(g)
    var_out = np.empty(g, dtype=np.float64)
    counts = np.zeros(g, dtype=np.int64)
    found = np.zeros(g, dtype=np.uint8)
    rc = _req_symbol(lib, "nf_group_var_" + lane)(
        gid.ctypes.data, values.ctypes.data, valid.ctypes.data, n, g, int(ddof),
        var_out.ctypes.data, counts.ctypes.data, found.ctypes.data)
    if rc != 0:
        raise RuntimeError("native_cpu: nf_group_var_%s rc=%d" % (lane, rc))
    return {"var": var_out, "counts": counts, "found": found}


def group_minmax_to_f64(mins, maxs, found):
    """int64 min/max -> f64 with NaN for empty groups (CPU _empty_as_nan)."""
    lib = _group_lib()
    mins = np.ascontiguousarray(mins, dtype=np.int64)
    maxs = np.ascontiguousarray(maxs, dtype=np.int64)
    found = np.ascontiguousarray(found, dtype=np.uint8)
    g = int(found.size)
    min_out = np.empty(g, dtype=np.float64)
    max_out = np.empty(g, dtype=np.float64)
    rc = _req_symbol(lib, "nf_group_minmax_to_f64")(
        mins.ctypes.data, maxs.ctypes.data, found.ctypes.data, g,
        min_out.ctypes.data, max_out.ctypes.data)
    if rc != 0:
        raise RuntimeError("native_cpu: nf_group_minmax_to_f64 rc=%d" % rc)
    return min_out, max_out


def group_minmax_f32_to_f64(mins, maxs, found):
    """float32 min/max -> f64 with NaN for empty groups."""
    lib = _group_lib()
    mins = np.ascontiguousarray(mins, dtype=np.float32)
    maxs = np.ascontiguousarray(maxs, dtype=np.float32)
    found = np.ascontiguousarray(found, dtype=np.uint8)
    g = int(found.size)
    min_out = np.empty(g, dtype=np.float64)
    max_out = np.empty(g, dtype=np.float64)
    rc = _req_symbol(lib, "nf_group_minmax_f32_to_f64")(
        mins.ctypes.data, maxs.ctypes.data, found.ctypes.data, g,
        min_out.ctypes.data, max_out.ctypes.data)
    if rc != 0:
        raise RuntimeError(
            "native_cpu: nf_group_minmax_f32_to_f64 rc=%d" % rc)
    return min_out, max_out


def group_run_count(gid, values, g, lane):
    """Distinct-value run counts per group from rows sorted by value."""
    lib = _group_lib()
    gid = np.ascontiguousarray(gid, dtype=np.int32)
    values = _as_lane(values, lane)
    out = np.zeros(int(g), dtype=np.int64)
    rc = _req_symbol(lib, "nf_group_run_count_" + lane)(
        gid.ctypes.data, values.ctypes.data, values.size, int(g),
        out.ctypes.data)
    if rc != 0:
        raise RuntimeError(
            "native_cpu: nf_group_run_count_%s rc=%d" % (lane, rc))
    return out


_LANE_NP = {"i32": np.int32, "i64": np.int64, "f32": np.float32,
            "f64": np.float64, "u8": np.uint8}


def _lane_of(dtype):
    """Array dtype -> native lane name; None when no Rust lane exists."""
    dt = np.dtype(dtype)
    if dt == np.dtype(bool) or dt == np.dtype(np.uint8):
        return "u8"
    if dt == np.dtype(np.int32):
        return "i32"
    if dt == np.dtype(np.int64):
        return "i64"
    if dt == np.dtype(np.float32):
        return "f32"
    if dt == np.dtype(np.float64):
        return "f64"
    return None


def _as_lane(values, lane):
    """Contiguous array in the lane's storage dtype (bool -> u8 0/1)."""
    a = np.asarray(values)
    if lane == "u8" and a.dtype == np.dtype(bool):
        return np.ascontiguousarray(a.view(np.uint8))
    return np.ascontiguousarray(a, dtype=_LANE_NP[lane])


_ONES_U8 = None  # grow-only shared all-ones lane (read-only, never mutated)
_ONES_LOCK = threading.Lock()
#: Idle all-ones lane a process may retain, in bytes. One byte per row, so
#: this covers 16M-row validity lanes; above it one fill is cheaper than
#: pinning a peak for the life of the process (measured in the S18 report).
#: Same policy as the general join's `_ones`.
_ONES_REUSE_MAX = 16 << 20


def _ones_u8(n):
    """Read-only all-ones u8 view of length n from a grow-only buffer.

    Every kernel that receives a validity pointer only READS it, so the
    all-valid sidecar needs no per-call allocation. The buffer is marked
    read-only to make an accidental write loud instead of corrupting it.

    The buffer only ever grows - up to `_ONES_REUSE_MAX` bytes - and is bound
    to a local before slicing: a concurrent caller can replace the module
    global, and slicing the REPLACED (possibly shorter) buffer would hand a
    native kernel a validity pointer shorter than n - an out-of-bounds read.
    Above the cap the lane is allocated per call and not retained: the mask
    is O(n) at memory bandwidth, while retention would pin the peak of one
    huge column for the life of the process.
    """
    global _ONES_U8
    n = int(n)
    if n > _ONES_REUSE_MAX:
        big = np.ones(n, dtype=np.uint8)
        big.setflags(write=False)
        return big
    buf = _ONES_U8
    if buf is None or n > buf.size:
        with _ONES_LOCK:
            buf = _ONES_U8
            if buf is None or n > buf.size:
                buf = np.ones(max(n, 1 << 16), dtype=np.uint8)
                buf.setflags(write=False)
                _ONES_U8 = buf
    return buf[:n]


def _valid_u8(sidecar, n):
    """Validity sidecar -> contiguous u8 (None means all valid)."""
    if sidecar is None:
        return _ones_u8(n)
    a = np.ascontiguousarray(np.asarray(sidecar, dtype=bool).ravel())
    if a.size != int(n):
        raise ValueError(f"validity size {a.size} != values {n}")
    return a.view(np.uint8)


def _req_symbol(lib, name):
    """One symbol from the DLL, or a NAMED RuntimeError when it is absent."""
    try:
        return getattr(lib, name)
    except (AttributeError, OSError) as e:
        raise RuntimeError(
            "native_cpu: required symbol %s is unavailable (%s)" % (name, e)
        ) from None


def select_scatter(values, eff):
    values = np.asarray(values)
    eff = np.ascontiguousarray(np.asarray(eff, dtype=bool))
    if eff.size != values.size:
        raise ValueError(
            f"filter values/mask size mismatch {values.size} != {eff.size}")
    lib = _req_select()
    if lib is None:
        raise RuntimeError(
            "native_cpu: select/mask backend unavailable (%s)" % _why)
    lane = _lane_of(values.dtype)
    if lane is None:
        raise RuntimeError(
            "native_cpu: filter has no Rust lane for dtype %s" % values.dtype)
    src = _as_lane(values, lane)
    out = np.empty(values.size, dtype=_LANE_NP[lane])
    m8 = eff.view(np.uint8)
    m = int(_req_symbol(lib, "nf_select_count")(m8.ctypes.data, m8.size))
    assert m >= 0, m
    fn = _req_symbol(lib, "nf_select_scatter_" + lane)
    rc = int(fn(src.ctypes.data, m8.ctypes.data, values.size, out.ctypes.data))
    assert rc == m, (rc, m)
    got = out[:m]
    return got.view(np.bool_) if values.dtype == np.dtype(bool) else got


def mask_u8(a, b, op):
    """Raw u8 mask combine through nf_mask_and/nf_mask_or.

    The frozen exports normalize: every nonzero lane is true and the output
    is `0/1`. For packed bit masks (8 rows per byte, the BitPack layout)
    use `mask_u8_bits` instead - this call would collapse each byte to one
    row.
    """
    a = np.ascontiguousarray(np.asarray(a, dtype=np.uint8)).ravel()
    b = np.ascontiguousarray(np.asarray(b, dtype=np.uint8)).ravel()
    if a.size != b.size:
        raise ValueError(f"mask size mismatch {a.size} != {b.size}")
    out = np.empty(a.size, dtype=np.uint8)
    if a.size == 0:
        return out
    lib = _req_select()
    if lib is None:
        raise RuntimeError(
            "native_cpu: select/mask backend unavailable (%s)" % _why)
    rc = _req_symbol(lib, "nf_mask_" + op)(
        a.ctypes.data, b.ctypes.data, a.size, out.ctypes.data)
    assert rc == 0, rc
    return out


def mask_u8_bits(a, b, op):
    """Raw u8 mask combine through nf_mask_and_bits/nf_mask_or_bits.

    Bitwise per lane, so the same call serves packed bit masks (8 rows per
    byte) without unpacking. A DLL without the S9 exports raises the named
    error from `_req_symbol`, never a silent fallback.
    """
    a = np.ascontiguousarray(np.asarray(a, dtype=np.uint8)).ravel()
    b = np.ascontiguousarray(np.asarray(b, dtype=np.uint8)).ravel()
    if a.size != b.size:
        raise ValueError(f"mask size mismatch {a.size} != {b.size}")
    out = np.empty(a.size, dtype=np.uint8)
    if a.size == 0:
        return out
    lib = _req_select()
    if lib is None:
        raise RuntimeError(
            "native_cpu: select/mask backend unavailable (%s)" % _why)
    rc = _req_symbol(lib, "nf_mask_" + op + "_bits")(
        a.ctypes.data, b.ctypes.data, a.size, out.ctypes.data)
    assert rc == 0, rc
    return out


def mask_and(a, b):
    if np.asarray(a).dtype != np.dtype(bool) or np.asarray(b).dtype != np.dtype(bool):
        raise TypeError("mask input must be bool")
    a = np.ascontiguousarray(a, dtype=bool).view(np.uint8)
    b = np.ascontiguousarray(b, dtype=bool).view(np.uint8)
    return mask_u8(a, b, "and").view(np.bool_)


def mask_or(a, b):
    if np.asarray(a).dtype != np.dtype(bool) or np.asarray(b).dtype != np.dtype(bool):
        raise TypeError("mask input must be bool")
    a = np.ascontiguousarray(a, dtype=bool).view(np.uint8)
    b = np.ascontiguousarray(b, dtype=bool).view(np.uint8)
    return mask_u8(a, b, "or").view(np.bool_)


def mask_not(a):
    if np.asarray(a).dtype != np.dtype(bool):
        raise TypeError("mask input must be bool")
    a = np.ascontiguousarray(a, dtype=bool).view(np.uint8)
    lib = _req_select()
    if lib is None:
        raise RuntimeError(
            "native_cpu: select/mask backend unavailable (%s)" % _why)
    out = np.empty(a.size, dtype=np.uint8)
    rc = _req_symbol(lib, "nf_mask_not")(
        a.ctypes.data, a.size, out.ctypes.data)
    assert rc == 0, rc
    return out.view(np.bool_)



# ---------------- relational elementwise: compare / where / gather ----------------
# S8 slice: the CPU driver's compare/where/gather branches have NO NumPy
# compute fallback. A missing DLL symbol is a NAMED RuntimeError, never a
# silent reference result. Every lane mirrors the shared relational contract
# (numfast-native/src/series/relational.rs).

_CMP_OPS = {"==": 0, "!=": 1, "<": 2, "<=": 3, ">": 4, ">=": 5}
_REL_LANES = ("i32", "i64", "f32", "f64", "u8")


def _is_scalar(x):
    return np.isscalar(x) or (isinstance(x, np.ndarray) and x.ndim == 0)


def _scalar_value(x):
    return x.item() if isinstance(x, np.ndarray) else x


@_init_once
def _req_compare():
    """Compare entry points (nf_compare_*): lib or None (caller must refuse)."""
    global _compare_ok
    _probe()
    if _lib is None:
        return None
    if _compare_ok is None:
        try:
            v, z, u = ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint32
            scalars = {"i32": ctypes.c_int32, "i64": ctypes.c_int64,
                       "f32": ctypes.c_double, "f64": ctypes.c_double,
                       "u8": ctypes.c_uint8}
            for lane in _REL_LANES:
                arr = getattr(_lib, "nf_compare_" + lane)
                arr.argtypes = [v, v, v, v, z, u, v, v]
                arr.restype = ctypes.c_int32
                sca = getattr(_lib, "nf_compare_scalar_" + lane)
                sca.argtypes = [v, v, z, scalars[lane], u, v, v]
                sca.restype = ctypes.c_int32
            _ = _lib.nf_compare_i32  # force Windows lookup now
            _compare_ok = True
        except (OSError, AttributeError, ValueError):
            _compare_ok = False
    return _lib if _compare_ok else None


def compare_available():
    """True when compare native entry points are present (env-aware)."""
    return _req_compare() is not None


@_init_once
def _req_where():
    """Where entry points (nf_where_*): lib or None (caller must refuse)."""
    global _where_ok
    _probe()
    if _lib is None:
        return None
    if _where_ok is None:
        try:
            v, z = ctypes.c_void_p, ctypes.c_size_t
            for lane in _REL_LANES:
                fn = getattr(_lib, "nf_where_" + lane)
                fn.argtypes = [v] * 6 + [z, v, v]
                fn.restype = ctypes.c_int32
            _ = _lib.nf_where_i32  # force Windows lookup now
            _where_ok = True
        except (OSError, AttributeError, ValueError):
            _where_ok = False
    return _lib if _where_ok else None


def where_available():
    """True when where native entry points are present (env-aware)."""
    return _req_where() is not None


@_init_once
def _req_gather():
    """Gather entry points (nf_gather_*): lib or None (caller must refuse)."""
    global _gather_ok
    _probe()
    if _lib is None:
        return None
    if _gather_ok is None:
        try:
            v, z = ctypes.c_void_p, ctypes.c_size_t
            for lane in _REL_LANES:
                fn = getattr(_lib, "nf_gather_" + lane)
                fn.argtypes = [v, v, z, v, z, v, v]
                fn.restype = ctypes.c_int32
            _ = _lib.nf_gather_i32  # force Windows lookup now
            _gather_ok = True
        except (OSError, AttributeError, ValueError):
            _gather_ok = False
    return _lib if _gather_ok else None


def gather_available():
    """True when gather native entry points are present (env-aware)."""
    return _req_gather() is not None


def _cmp_outside_i64(a, s, op):
    """Exact compare when the integer scalar is outside int64.

    Every value of `a` is an int64-range value, so the answer depends only
    on the scalar's sign and never on the data.
    """
    n = a.size
    if op == "==":
        return np.zeros(n, dtype=bool)
    if op == "!=":
        return np.ones(n, dtype=bool)
    keep = op in (("<", "<=") if int(s) > 0 else (">", ">="))
    return np.full(n, keep, dtype=bool)


def _as_double(s):
    """Python/NumPy number -> f64 (a huge int becomes +-inf, like NumPy)."""
    try:
        return float(s)
    except OverflowError:
        return np.inf if s > 0 else -np.inf


def _compare_scalar_arg(dt, s):
    """(lane, ctypes scalar) for `a <op> s`; (None, None) = outside int64.

    Dtype promotion follows NumPy: a Python int is weak for float lanes and
    exact for integer lanes (widened to i64 when it does not fit i32); a
    float promotes to the np.result_type lane. The comparison itself runs
    in Rust; this only decides which lane can represent the operands.
    """
    if isinstance(s, (bool, np.bool_)):
        s = int(s)
    if isinstance(s, (int, np.integer)):
        s = int(s)
        dt = np.dtype(dt)
        if dt == np.dtype(np.int32):
            if -(2 ** 31) <= s <= 2 ** 31 - 1:
                return "i32", ctypes.c_int32(s)
            if -(2 ** 63) <= s <= 2 ** 63 - 1:
                return "i64", ctypes.c_int64(s)
            return None, None
        if dt == np.dtype(np.int64):
            if -(2 ** 63) <= s <= 2 ** 63 - 1:
                return "i64", ctypes.c_int64(s)
            return None, None
        if dt == np.dtype(np.float32):
            return "f32", ctypes.c_double(_as_double(s))
        if dt == np.dtype(np.float64):
            return "f64", ctypes.c_double(_as_double(s))
        # bool / uint8: any int64 scalar compares exactly in i64.
        if -(2 ** 63) <= s <= 2 ** 63 - 1:
            return "i64", ctypes.c_int64(s)
        return None, None
    if isinstance(s, (float, np.floating)):
        lane = _lane_of(np.result_type(np.dtype(dt), s))
        if lane not in ("f32", "f64"):
            raise RuntimeError(
                "native_cpu: compare has no Rust lane for %s vs %r"
                % (np.dtype(dt), s))
        return lane, ctypes.c_double(_as_double(s))
    raise RuntimeError(
        "native_cpu: compare scalar type %r has no Rust lane" % type(s))


def compare_scatter(a, b, op, a_valid=None, b_valid=None, need_valid=True):
    """Elementwise compare through the Rust lanes: (out_bool, out_valid_bool).

    a: 1-D values; b: equal-length values or a scalar; op: ==/!=/</<=/>/>=.
    need_valid=False skips the validity output entirely (the FFI out_valid
    pointer is NULL) and returns None for it. The comparison runs in Rust;
    Python only promotes dtypes and passes buffers. No NumPy compute
    fallback: an unsupported dtype or an absent symbol raises a named
    RuntimeError.
    """
    if op not in _CMP_OPS:
        raise ValueError("unknown compare op %r" % (op,))
    a = np.ascontiguousarray(np.asarray(a).ravel())
    n = int(a.size)
    va = _valid_u8(a_valid, n)
    out = np.empty(n, dtype=np.uint8)
    ov = np.empty(n, dtype=np.uint8) if need_valid else None
    ovp = None if ov is None else ov.ctypes.data
    if n == 0:
        return out.view(np.bool_), None if ov is None else ov.view(np.bool_)
    lib = _req_compare()
    if lib is None:
        raise RuntimeError("native_cpu: compare backend unavailable (%s)" % _why)
    code = _CMP_OPS[op]
    if _is_scalar(b):
        lane, arg = _compare_scalar_arg(a.dtype, _scalar_value(b))
        if lane is None:
            return (_cmp_outside_i64(a, _scalar_value(b), op),
                    None if ov is None else va.view(np.bool_))
        aa = _as_lane(a, lane)
        rc = _req_symbol(lib, "nf_compare_scalar_" + lane)(
            aa.ctypes.data, va.ctypes.data, n, arg, code,
            out.ctypes.data, ovp)
    else:
        bb = np.ascontiguousarray(np.asarray(b).ravel())
        if bb.size != n:
            raise ValueError(f"compare length mismatch {n} != {bb.size}")
        vb = _valid_u8(b_valid, n)
        rd = np.result_type(a.dtype, bb.dtype)
        lane = _lane_of(rd)
        if lane is None:
            raise RuntimeError(
                "native_cpu: compare has no Rust lane for promoted dtype %s"
                % rd)
        aa = _as_lane(a, lane)
        bbb = _as_lane(bb, lane)
        rc = _req_symbol(lib, "nf_compare_" + lane)(
            aa.ctypes.data, bbb.ctypes.data, va.ctypes.data, vb.ctypes.data,
            n, code, out.ctypes.data, ovp)
    if rc != 0:
        raise RuntimeError("native_cpu: nf_compare rc=%d" % rc)
    return out.view(np.bool_), None if ov is None else ov.view(np.bool_)


def where_scatter(mask, t, f, mask_valid=None, t_valid=None, f_valid=None,
                  need_valid=True):
    """Row-wise select through the Rust lanes: (out, out_valid_bool).

    An invalid mask row takes the false branch (SQL 3VL); the output
    validity is the CHOSEN branch's validity. need_valid=False skips the
    validity output (FFI out_valid NULL) and returns None for it. Dtype
    promotion is np.result_type (the NumPy `where` rule). No NumPy compute
    fallback.
    """
    raw_m = np.asarray(mask)
    if raw_m.dtype != np.dtype(bool):
        raise TypeError(f"where mask must be bool, got {raw_m.dtype}")
    m = np.ascontiguousarray(raw_m).ravel()
    n = int(m.size)
    if mask_valid is not None:
        mv = np.asarray(mask_valid, dtype=bool).ravel()
        if mv.size != n:
            raise ValueError(f"where mask validity size {mv.size} != mask {n}")
        # Rust mask kernel, not a NumPy logical AND.
        m = mask_and(m, mv)
    t = np.asarray(t)
    f = np.asarray(f)
    if t.size != n or f.size != n:
        raise ValueError(
            f"where values/mask size mismatch {t.size}/{f.size} != {n}")
    rd = np.result_type(t.dtype, f.dtype)
    lane = _lane_of(rd)
    if lane is None:
        raise RuntimeError(
            "native_cpu: where has no Rust lane for promoted dtype %s" % rd)
    lib = _req_where()
    if lib is None:
        raise RuntimeError("native_cpu: where backend unavailable (%s)" % _why)
    tt = _as_lane(t, lane)
    ff = _as_lane(f, lane)
    tv = _valid_u8(t_valid, n)
    fv = _valid_u8(f_valid, n)
    # mm is already the EFFECTIVE mask (mask_valid folded in), so it can
    # serve as its own validity vector: pick_t iff mm != 0 && mm != 0.
    # Two immutable borrows of one buffer are legal, and this saves an
    # n-byte ones allocation per call.
    mm = np.ascontiguousarray(m).view(np.uint8)
    out = np.empty(n, dtype=_LANE_NP[lane])
    ov = np.empty(n, dtype=np.uint8) if need_valid else None
    rc = _req_symbol(lib, "nf_where_" + lane)(
        mm.ctypes.data, mm.ctypes.data, tt.ctypes.data, tv.ctypes.data,
        ff.ctypes.data, fv.ctypes.data, n, out.ctypes.data,
        None if ov is None else ov.ctypes.data)
    if rc != 0:
        raise RuntimeError("native_cpu: nf_where rc=%d" % rc)
    return (out.view(np.bool_) if rd == np.dtype(bool) else out,
            None if ov is None else ov.view(np.bool_))


def gather_take(values, indices, values_valid=None):
    """Positional take through the Rust lanes: (out, out_valid_bool).

    Indices are 0-based int32/int64; out of range is refused (never a
    wrap). Dtype is preserved. No NumPy compute fallback.
    """
    values = np.asarray(values)
    idx = np.asarray(indices)
    if idx.dtype.kind not in "iu":
        raise TypeError(f"gather needs integer indices, got {idx.dtype}")
    idx = idx.ravel()
    nv = int(values.size)
    n = int(idx.size)
    if n and (int(idx.min()) < 0 or int(idx.max()) >= nv):
        raise ValueError("gather index out of range")
    lane = _lane_of(values.dtype)
    if lane is None:
        raise RuntimeError(
            "native_cpu: gather has no Rust lane for dtype %s" % values.dtype)
    lib = _req_gather()
    if lib is None:
        raise RuntimeError("native_cpu: gather backend unavailable (%s)" % _why)
    src = _as_lane(values.ravel(), lane)
    i32 = np.ascontiguousarray(idx, dtype=np.int32)
    vv = _valid_u8(values_valid, nv)
    out = np.empty(n, dtype=_LANE_NP[lane])
    ov = np.empty(n, dtype=np.uint8)
    rc = _req_symbol(lib, "nf_gather_" + lane)(
        src.ctypes.data, vv.ctypes.data, nv, i32.ctypes.data, n,
        out.ctypes.data, ov.ctypes.data)
    if rc != 0:
        raise RuntimeError("native_cpu: nf_gather rc=%d" % rc)
    return (out.view(np.bool_) if values.dtype == np.dtype(bool) else out,
            ov.view(np.bool_))


_SHIFT_LANES = ("i32", "i64", "f32", "f64")


@_init_once
def _req_shift():
    """Shift entry points (nf_shift_*): lib or None (caller must refuse).

    S8: the CPU driver's shift branch has NO NumPy fallback. A missing
    symbol is a NAMED RuntimeError in the wrapper, never a silent
    reference result. `nf_shift_u8` carries the validity sidecar.
    """
    global _shift_ok
    _probe()
    if _lib is None:
        return None
    if _shift_ok is None:
        try:
            v, z = ctypes.c_void_p, ctypes.c_size_t
            for lane in _SHIFT_LANES + ("u8",):
                fn = getattr(_lib, "nf_shift_" + lane)
                fn.argtypes = [v, z, z, v]
                fn.restype = ctypes.c_int32
            # Touch one symbol to force lazy Windows lookup now, not mid-query.
            _ = _lib.nf_shift_i32
            _shift_ok = True
        except (OSError, AttributeError, ValueError):
            _shift_ok = False
    return _lib if _shift_ok else None


def shift_available():
    """True when shift native entry points are present (env-aware)."""
    return _req_shift() is not None


def shift_scatter(values, periods):
    """Positional right-shift through the Rust lanes (IR `shift` kernel).

    periods == 0 copies, periods >= n zero-fills, empty -> empty. Bool
    rides the u8 lane. NO NumPy compute fallback: an unsupported dtype
    or an absent symbol raises a named RuntimeError.
    """
    values = np.asarray(values)
    periods = int(periods)
    if periods < 0:
        raise ValueError(f"shift periods must be >= 0, got {periods}")
    lane = _lane_of(values.dtype)
    if lane is None:
        raise RuntimeError(
            "native_cpu: shift has no Rust lane for dtype %s" % values.dtype)
    src = _as_lane(values, lane)
    out = np.empty(src.size, dtype=_LANE_NP[lane])
    if src.size == 0:
        return out.view(np.bool_) if values.dtype == np.dtype(bool) else out
    lib = _req_shift()
    if lib is None:
        raise RuntimeError("native_cpu: shift backend unavailable (%s)" % _why)
    rc = _req_symbol(lib, "nf_shift_" + lane)(
        src.ctypes.data, src.size, periods, out.ctypes.data)
    if rc != 0:
        raise RuntimeError("native_cpu: nf_shift rc=%d" % rc)
    return out.view(np.bool_) if values.dtype == np.dtype(bool) else out


def shift_validity(validity, periods):
    """Carry a bool validity sidecar right by `periods` (nf_shift_u8)."""
    m = np.ascontiguousarray(np.asarray(validity, dtype=bool).ravel())
    n = int(m.size)
    out = np.zeros(n, dtype=np.uint8)
    if n == 0:
        return out.view(np.bool_)
    lib = _req_shift()
    if lib is None:
        raise RuntimeError("native_cpu: shift backend unavailable (%s)" % _why)
    rc = _req_symbol(lib, "nf_shift_u8")(
        m.view(np.uint8).ctypes.data, n, int(periods), out.ctypes.data)
    if rc != 0:
        raise RuntimeError("native_cpu: nf_shift rc=%d" % rc)
    return out.view(np.bool_)


_CUMSUM_LANES = ("i32", "f32", "f64")


@_init_once
def _req_cumsum():
    """Cumsum entry points (nf_cumsum_*, nf_zero_invalid_*): lib or None.

    S8: the CPU driver's cumsum branch has NO NumPy fallback. A missing
    symbol is a NAMED RuntimeError in the wrapper, never a silent
    reference result. `nf_zero_invalid_*` is the crate's 0-fill glue for
    the validity path (invalid rows contribute 0 to the running sum).
    """
    global _cumsum_ok
    _probe()
    if _lib is None:
        return None
    if _cumsum_ok is None:
        try:
            v, z = ctypes.c_void_p, ctypes.c_size_t
            for lane in _CUMSUM_LANES:
                fn = getattr(_lib, "nf_cumsum_" + lane)
                fn.argtypes = [v, z, v]
                fn.restype = ctypes.c_int32
                fn = getattr(_lib, "nf_zero_invalid_" + lane)
                fn.argtypes = [v, v, z, v]
                fn.restype = ctypes.c_int32
            # Touch one symbol to force lazy Windows lookup now, not mid-query.
            _ = _lib.nf_cumsum_i32
            _cumsum_ok = True
        except (OSError, AttributeError, ValueError):
            _cumsum_ok = False
    return _lib if _cumsum_ok else None


def cumsum_available():
    """True when cumsum native entry points are present (env-aware)."""
    return _req_cumsum() is not None


def zero_invalid_scatter(values, valid):
    """`valid ? value : 0` through the Rust lane (cumsum/shift 0-fill glue)."""
    values = np.asarray(values)
    lane = _lane_of(values.dtype)
    if lane not in _CUMSUM_LANES:
        raise RuntimeError(
            "native_cpu: zero_invalid has no Rust lane for dtype %s"
            % values.dtype)
    src = np.ascontiguousarray(values, dtype=_LANE_NP[lane])
    vu = _valid_u8(valid, src.size)
    out = np.empty(src.size, dtype=src.dtype)
    if src.size == 0:
        return out
    lib = _req_cumsum()
    if lib is None:
        raise RuntimeError("native_cpu: cumsum backend unavailable (%s)" % _why)
    rc = _req_symbol(lib, "nf_zero_invalid_" + lane)(
        src.ctypes.data, vu.ctypes.data, src.size, out.ctypes.data)
    if rc != 0:
        raise RuntimeError("native_cpu: nf_zero_invalid rc=%d" % rc)
    return out


def cumsum_scatter(values):
    """Inclusive prefix sum through the Rust lanes (IR `cumsum` kernel).

    int32 wraps mod 2**32 (never saturate/trap); floats accumulate
    sequentially in their own dtype. Empty -> empty. NO NumPy compute
    fallback: an unsupported dtype or an absent symbol raises a named
    RuntimeError.
    """
    values = np.asarray(values)
    lane = _lane_of(values.dtype)
    if lane not in _CUMSUM_LANES:
        raise RuntimeError(
            "native_cpu: cumsum has no Rust lane for dtype %s" % values.dtype)
    src = np.ascontiguousarray(values, dtype=_LANE_NP[lane])
    out = np.empty(src.size, dtype=src.dtype)
    if src.size == 0:
        return out
    lib = _req_cumsum()
    if lib is None:
        raise RuntimeError("native_cpu: cumsum backend unavailable (%s)" % _why)
    rc = _req_symbol(lib, "nf_cumsum_" + lane)(
        src.ctypes.data, src.size, out.ctypes.data)
    if rc != 0:
        raise RuntimeError("native_cpu: nf_cumsum rc=%d" % rc)
    return out


# ---------------- relational reduce: scalar aggregates --------------------
# S8 slice: the CPU driver's reduce branch has NO NumPy compute fallback.
# The shared contract is numfast-native/src/series/relational.rs: NaN is
# skipped, int sums are exact i64 with wrapping, var/std take ddof, and a
# measure with no observation answers NaN.

_REDUCE_LANES = ("i32", "i64", "f32", "f64")
_MM_OP = {"min": 1, "max": 2}


@_init_once
def _req_reduce():
    """Reduce entry points (nf_reduce_*): lib or None (caller must refuse)."""
    global _reduce_ok
    _probe()
    if _lib is None:
        return None
    if _reduce_ok is None:
        try:
            v, z = ctypes.c_void_p, ctypes.c_size_t
            for lane in _REDUCE_LANES:
                fn = getattr(_lib, "nf_reduce_sum_" + lane)
                fn.argtypes = [v, v, z, v]
                fn.restype = ctypes.c_int32
                fn = getattr(_lib, "nf_reduce_mean_" + lane)
                fn.argtypes = [v, v, z, v]
                fn.restype = ctypes.c_int32
                fn = getattr(_lib, "nf_reduce_minmax_" + lane)
                fn.argtypes = [v, v, z, ctypes.c_uint32, v, v]
                fn.restype = ctypes.c_int32
                fn = getattr(_lib, "nf_reduce_var_" + lane)
                fn.argtypes = [v, v, z, ctypes.c_uint32, ctypes.c_uint32, v]
                fn.restype = ctypes.c_int32
                fn = getattr(_lib, "nf_reduce_median_" + lane)
                fn.argtypes = [v, v, z, v]
                fn.restype = ctypes.c_int32
            _lib.nf_reduce_count.argtypes = [v, z, v]
            _lib.nf_reduce_count.restype = ctypes.c_int32
            for lane in ("f32", "f64"):
                fn = getattr(_lib, "nf_reduce_count_" + lane)
                fn.argtypes = [v, v, z, v]
                fn.restype = ctypes.c_int32
            # Touch one symbol to force lazy Windows lookup now, not mid-query.
            _ = _lib.nf_reduce_sum_i32
            _reduce_ok = True
        except (OSError, AttributeError, ValueError):
            _reduce_ok = False
    return _lib if _reduce_ok else None


def reduce_available():
    """True when reduce native entry points are present (env-aware)."""
    return _req_reduce() is not None


def reduce_scalar(values, op, valid=None, ddof=0, skipna=True):
    """One scalar reduce through the Rust lanes (IR `reduce`).

    values: 1-D lane array (bool included); valid: bool sidecar or None;
    op: sum/count/mean/min/max/var/std; ddof: var/std denominator offset;
    skipna=False only changes `count` (the driver's non-skipna count is the
    row count, NaN included). Bool measures are promoted to i32/f64 before
    the call, exactly like the TS runtime. NO NumPy compute fallback: an
    unsupported dtype or an absent symbol raises a named RuntimeError.
    """
    values = np.asarray(values).ravel()
    n = int(values.size)
    vu = _valid_u8(valid, n)
    lane = _lane_of(values.dtype)
    if lane is None:
        raise RuntimeError(
            "native_cpu: reduce has no Rust lane for dtype %s" % values.dtype)
    lib = _req_reduce()
    if lib is None:
        raise RuntimeError("native_cpu: reduce backend unavailable (%s)" % _why)
    if op == "count":
        if skipna and lane in ("f32", "f64"):
            out = np.empty(1, dtype=np.int64)
            rc = _req_symbol(lib, "nf_reduce_count_" + lane)(
                _as_lane(values, lane).ctypes.data, vu.ctypes.data, n,
                out.ctypes.data)
            if rc != 0:
                raise RuntimeError("native_cpu: nf_reduce_count rc=%d" % rc)
            return int(out[0])
        out = np.empty(1, dtype=np.int64)
        rc = _req_symbol(lib, "nf_reduce_count")(
            vu.ctypes.data, n, out.ctypes.data)
        if rc != 0:
            raise RuntimeError("native_cpu: nf_reduce_count rc=%d" % rc)
        return int(out[0])
    if op == "sum":
        if lane in ("f32", "f64"):
            out = np.empty(1, dtype=np.float64)
            rc = _req_symbol(lib, "nf_reduce_sum_" + lane)(
                _as_lane(values, lane).ctypes.data, vu.ctypes.data, n,
                out.ctypes.data)
            if rc != 0:
                raise RuntimeError("native_cpu: nf_reduce_sum rc=%d" % rc)
            return float(out[0])
        src = _as_lane(values, "i32") if lane == "u8" else _as_lane(values, lane)
        out = np.empty(1, dtype=np.int64)
        rc = _req_symbol(lib, "nf_reduce_sum_i32" if lane == "u8"
                         else "nf_reduce_sum_" + lane)(
            src.ctypes.data, vu.ctypes.data, n, out.ctypes.data)
        if rc != 0:
            raise RuntimeError("native_cpu: nf_reduce_sum rc=%d" % rc)
        return int(out[0])
    if op == "mean":
        src = _as_lane(values, "f64") if lane == "u8" else _as_lane(values, lane)
        out = np.empty(1, dtype=np.float64)
        rc = _req_symbol(lib, "nf_reduce_mean_" + ("f64" if lane == "u8" else lane))(
            src.ctypes.data, vu.ctypes.data, n, out.ctypes.data)
        if rc != 0:
            raise RuntimeError("native_cpu: nf_reduce_mean rc=%d" % rc)
        return float(out[0])
    if op in ("min", "max"):
        src = _as_lane(values, "i32") if lane == "u8" else _as_lane(values, lane)
        src_lane = "i32" if lane == "u8" else lane
        out = np.empty(1, dtype=_LANE_NP[src_lane])
        found = np.empty(1, dtype=np.uint8)
        rc = _req_symbol(lib, "nf_reduce_minmax_" + src_lane)(
            src.ctypes.data, vu.ctypes.data, n, _MM_OP[op],
            out.ctypes.data, found.ctypes.data)
        if rc != 0:
            raise RuntimeError("native_cpu: nf_reduce_minmax rc=%d" % rc)
        if int(found[0]) == 0:
            return float("nan")
        if lane == "u8":
            return bool(out[0])
        return out[0].item()
    if op in ("var", "std"):
        src = _as_lane(values, "f64") if lane == "u8" else _as_lane(values, lane)
        out = np.empty(1, dtype=np.float64)
        rc = _req_symbol(lib, "nf_reduce_var_" + ("f64" if lane == "u8" else lane))(
            src.ctypes.data, vu.ctypes.data, n, int(ddof),
            1 if op == "std" else 0, out.ctypes.data)
        if rc != 0:
            raise RuntimeError("native_cpu: nf_reduce_var rc=%d" % rc)
        return float(out[0])
    if op == "median":
        src = _as_lane(values, "f64") if lane == "u8" else _as_lane(values, lane)
        out = np.empty(1, dtype=np.float64)
        rc = _req_symbol(lib, "nf_reduce_median_" + ("f64" if lane == "u8" else lane))(
            src.ctypes.data, vu.ctypes.data, n, out.ctypes.data)
        if rc != 0:
            raise RuntimeError("native_cpu: nf_reduce_median rc=%d" % rc)
        return float(out[0])
    raise ValueError("native_cpu: unknown reduce op %r" % (op,))


_MAP_OPS = {"add": 0, "sub": 1, "mul": 2, "div": 3, "pow": 4,
            "floor_div": 5, "mod": 6}
_MAP_SYMBOLS = ("nf_map_i32", "nf_map_scalar_i32", "nf_map_fscalar_i32",
                "nf_map_f32", "nf_map_scalar_f32",
                "nf_map_f32_divpow", "nf_map_scalar_f32_divpow",
                "nf_map_f64", "nf_map_scalar_f64",
                "nf_map_i64", "nf_map_scalar_i64", "nf_map_fscalar_i64")


# Window `rolling_agg` entry points: additive ABI v2 in the same DLL.
# NO FALLBACK: the CPU driver refuses loudly when these are missing
# (WINDOW_CONTRACT.md - the Rust kernels are the only production path).
_ROLLING_EXPORTS = (
    "nf_rolling_sum_i32", "nf_rolling_sum_i64",
    "nf_rolling_mean_i32", "nf_rolling_mean_i64",
    "nf_rolling_min_i32", "nf_rolling_min_i64",
    "nf_rolling_min_f32", "nf_rolling_min_f64",
    "nf_rolling_max_i32", "nf_rolling_max_i64",
    "nf_rolling_max_f32", "nf_rolling_max_f64",
    "nf_rolling_stddev_i32", "nf_rolling_stddev_i64",
    "nf_rolling_sum_f32", "nf_rolling_sum_f64",
    "nf_rolling_mean_f32", "nf_rolling_mean_f64",
    "nf_rolling_stddev_f32", "nf_rolling_stddev_f64",
)
_ROLLING_ERR = frozenset((
    "nf_rolling_sum_i32", "nf_rolling_sum_i64",
    "nf_rolling_stddev_i32", "nf_rolling_stddev_i64",
))
#: The EWM filter is part of the same window family but has its own signature
#: (alpha f64, adjust u32, min_periods size_t), so it is probed separately.
_EWM_EXPORTS = ("nf_ewm_f64",)

#: agg name -> (int lanes, float lanes) symbol suffix tables.
_ROLLING_LANE = {np.dtype(np.int32): "i32", np.dtype(np.int64): "i64",
                 np.dtype(np.float32): "f32", np.dtype(np.float64): "f64"}
#: agg name -> result dtype per input kind (contract table, WINDOW_CONTRACT 4).
_ROLLING_OUT = {
    "sum": {"int": np.int64, "float": None},      # float sum keeps the lane
    "mean": {"int": np.float64, "float": np.float64},
    "min": {"int": None, "float": None},          # dtype preserved
    "max": {"int": None, "float": None},
    "stddev": {"int": np.float64, "float": np.float64},
}


@_init_once
def _req_rolling():
    """Rolling entry points (nf_rolling_* x20): lib or None.

    Unlike the other optional-ABI memos, None here is NOT a fallback
    signal: the Window production path has no NumPy/Python alternative,
    so the CPU driver must refuse loudly (WINDOW_CONTRACT.md).
    """
    global _rolling_ok
    _probe()
    if _lib is None:
        return None
    if _rolling_ok is None:
        try:
            base = [ctypes.c_void_p] * 2 + [ctypes.c_size_t] * 3 + [ctypes.c_void_p] * 2
            for name in _ROLLING_EXPORTS:
                fn = getattr(_lib, name)
                fn.argtypes = base + ([ctypes.c_void_p] if name in _ROLLING_ERR else [])
                fn.restype = ctypes.c_int32
            fn = _lib.nf_ewm_f64
            fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t,
                           ctypes.c_double, ctypes.c_uint32,
                           ctypes.c_size_t, ctypes.c_void_p, ctypes.c_void_p]
            fn.restype = ctypes.c_int32
            # Touch one symbol to force lazy Windows lookup now.
            _ = _lib.nf_rolling_sum_i32
            _rolling_ok = True
        except (OSError, AttributeError, ValueError):
            _rolling_ok = False
    return _lib if _rolling_ok else None


def rolling_available():
    """True when the Window rolling entry points are present (env-aware)."""
    return _req_rolling() is not None


def rolling_agg(src, valid, agg, window, min_periods):
    """Window aggregate over the native Rust kernels (NO fallback).

    src: int32/int64/float32/float64 contiguous values; valid: bool/uint8
    validity (NULL rows are skipped); agg: sum/mean/min/max/stddev;
    window >= 1, 1 <= min_periods <= window. Returns (out, out_valid) with
    the contract result dtype, or None when the rolling capability is
    absent (caller must refuse loudly - never compute a fallback here).
    Overflow / exact-arithmetic failures raise ValueError with the row.
    """
    lib = _req_rolling()
    if lib is None:
        return None
    src = np.ascontiguousarray(src)
    lane = _ROLLING_LANE.get(src.dtype)
    if lane is None:
        raise ValueError(f"rolling_agg: no native lane for dtype {src.dtype}")
    if agg not in _ROLLING_OUT:
        raise ValueError(f"rolling_agg: unknown agg {agg!r}")
    n = int(src.size)
    valid8 = np.ascontiguousarray(np.asarray(valid, dtype=bool).ravel(), dtype=np.uint8)
    if valid8.size != n:
        raise ValueError(f"rolling_agg: validity size {valid8.size} != values {n}")
    kind = "int" if src.dtype.kind in "iu" else "float"
    out_dt = _ROLLING_OUT[agg][kind] or src.dtype
    out = np.zeros(n, dtype=out_dt)
    out_valid = np.zeros(n, dtype=np.uint8)
    name = "nf_rolling_%s_%s" % (agg, lane)
    fn = getattr(lib, name)
    w = int(window)
    mp = int(min_periods)
    if n == 0:
        return out, out_valid.astype(bool)
    if name in _ROLLING_ERR:
        err = ctypes.c_size_t(0)
        rc = fn(src.ctypes.data, valid8.ctypes.data, n, w, mp,
                out.ctypes.data, out_valid.ctypes.data, ctypes.byref(err))
    else:
        err = None
        rc = fn(src.ctypes.data, valid8.ctypes.data, n, w, mp,
                out.ctypes.data, out_valid.ctypes.data)
    if rc == 0:
        return out, out_valid.astype(bool)
    row = int(err.value) if err is not None else -1
    if rc == -2:
        lo = max(0, row - w + 1)
        obs = np.asarray(src[lo:row + 1])[np.asarray(valid[lo:row + 1], dtype=bool)]
        total = sum(int(v) for v in obs)
        raise ValueError(
            f"rolling_agg sum row {row}, window {w}: exact total {total} "
            f"is outside int64 [-{2 ** 63}, {2 ** 63 - 1}] "
            "Fix: use a narrower window or scale the values down")
    if rc == -3:
        raise ValueError(
            f"rolling_agg stddev row {row}, window {w}: the exact arithmetic "
            "exceeded its proven bounds Fix: reduce the window or the value magnitudes")
    raise ValueError(
        f"rolling_agg {agg} ({lane}): native call failed rc={rc} "
        f"(window={w}, min_periods={mp}) Fix: check window/min_periods")


def ewm_agg(src, valid, alpha, adjust, min_periods):
    """Exponentially weighted mean over the native Rust kernel (NO fallback).

    src is cast to float64 (the kernel's only lane - an EWM is a float
    filter); valid is the validity sidecar (a NULL row is a missing
    observation, a NaN value too). Returns (out f64, out_valid bool), or None
    when the window capability is absent (the caller must refuse loudly).
    """
    lib = _req_rolling()
    if lib is None:
        return None
    src = np.ascontiguousarray(np.asarray(src), dtype=np.float64)
    n = int(src.size)
    valid8 = np.ascontiguousarray(np.asarray(valid, dtype=bool).ravel(),
                                  dtype=np.uint8)
    if valid8.size != n:
        raise ValueError(f"ewm_agg: validity size {valid8.size} != values {n}")
    out = np.zeros(n, dtype=np.float64)
    out_valid = np.zeros(n, dtype=np.uint8)
    if n == 0:
        return out, out_valid.astype(bool)
    rc = lib.nf_ewm_f64(src.ctypes.data, valid8.ctypes.data, n, float(alpha),
                       1 if adjust else 0, int(min_periods),
                       out.ctypes.data, out_valid.ctypes.data)
    if rc != 0:
        raise ValueError(
            f"ewm_agg: native call failed rc={rc} (alpha={alpha}) "
            "Fix: pass alpha in (0, 1]")
    return out, out_valid.astype(bool)


@_init_once
def _req_map():
    """Map entry points (nf_map_* x9): lib or None (fallback owns it).

    Same optional-ABI discipline as _req_select/_req_shift: missing symbols
    disable only the map native path, never the proven select/mask/shift
    or groupby/pack paths (no whole-backend unavailable cascade).
    """
    global _map_ok
    _probe()
    if _lib is None:
        return None
    if _map_ok is None:
        try:
            v = ctypes.c_void_p
            z = ctypes.c_size_t
            u = ctypes.c_uint32
            i = ctypes.c_int32
            d = ctypes.c_double
            _lib.nf_map_i32.argtypes = [v, v, z, u, v]
            _lib.nf_map_i32.restype = ctypes.c_int32
            _lib.nf_map_scalar_i32.argtypes = [v, z, i, u, v]
            _lib.nf_map_scalar_i32.restype = ctypes.c_int32
            _lib.nf_map_fscalar_i32.argtypes = [v, z, d, u, v]
            _lib.nf_map_fscalar_i32.restype = ctypes.c_int32
            _lib.nf_map_f32.argtypes = [v, v, z, u, v]
            _lib.nf_map_f32.restype = ctypes.c_int32
            _lib.nf_map_scalar_f32.argtypes = [v, z, d, u, v]
            _lib.nf_map_scalar_f32.restype = ctypes.c_int32
            _lib.nf_map_f32_divpow.argtypes = [v, v, z, u, v]
            _lib.nf_map_f32_divpow.restype = ctypes.c_int32
            _lib.nf_map_scalar_f32_divpow.argtypes = [v, z, d, u, v]
            _lib.nf_map_scalar_f32_divpow.restype = ctypes.c_int32
            _lib.nf_map_f64.argtypes = [v, v, z, u, v]
            _lib.nf_map_f64.restype = ctypes.c_int32
            _lib.nf_map_scalar_f64.argtypes = [v, z, d, u, v]
            _lib.nf_map_scalar_f64.restype = ctypes.c_int32
            _lib.nf_map_i64.argtypes = [v, v, z, u, v]
            _lib.nf_map_i64.restype = ctypes.c_int32
            _lib.nf_map_scalar_i64.argtypes = [v, z, ctypes.c_int64, u, v]
            _lib.nf_map_scalar_i64.restype = ctypes.c_int32
            _lib.nf_map_fscalar_i64.argtypes = [v, z, d, u, v]
            _lib.nf_map_fscalar_i64.restype = ctypes.c_int32
            # Touch one symbol to force lazy Windows lookup now, not mid-query.
            _ = _lib.nf_map_i32
            _map_ok = True
        except (OSError, AttributeError, ValueError):
            _map_ok = False
    return _lib if _map_ok else None


def map_available():
    """True when map native entry points are present (env-aware)."""
    return _req_map() is not None


def _fb_map(a, fn, b):
    """NumPy reference for IR `map` (mirrors the CPU driver branch exactly).

    Data plane only; validity travels host-side. `pow` with an array
    exponent raises the same scalar-exp error as the driver.
    """
    a = np.ascontiguousarray(np.asarray(a))
    is_array_exp = isinstance(b, np.ndarray) and b.ndim > 0
    bb = np.ascontiguousarray(b) if is_array_exp else b
    if fn == "pow" and is_array_exp:
        raise ValueError("CPU driver: map pow with array exponent: '**' scalar-exp only "
                         "(spec 01). Fix: pass a scalar exponent. "
                         "")
    if fn == "add":
        r = a + bb
    elif fn == "sub":
        r = a - bb
    elif fn == "mul":
        r = a * bb
    elif fn == "div":
        r = (a.astype(np.float64) / bb)
        if np.issubdtype(a.dtype, np.integer):
            r = np.rint(r).astype(a.dtype)
    elif fn == "pow":
        r = (a.astype(np.float64) ** bb)
        if np.issubdtype(a.dtype, np.integer):
            r = np.rint(r).astype(a.dtype)
    elif fn == "floor_div":
        r = np.floor_divide(a, bb)
    elif fn == "mod":
        r = np.remainder(a, bb)
    else:
        raise ValueError(f"CPU driver: unknown map fn '{fn}'. "
                         "Fix: use one of add/sub/mul/div/pow/floor_div/mod. "
                         "")
    return r.astype(a.dtype, copy=False) if fn in ("add", "sub", "mul") else r


def map_scatter(values, fn, other):
    """Elementwise IR `map` through the Rust lanes (NO NumPy fallback).

    Validity sidecar travels host-side (AND of inputs, same as CPU
    `_valid_mask`); this wrapper never sees validity. Dtype promotion is
    the CPU driver's NumPy rule (np.result_type); the operation itself
    runs in Rust. add/sub/mul return the PROMOTED lane -- the CPU driver
    casts them back to the source lane (documented contract); div/pow
    return the source-lane dtype for int sources (rint+astype inside the
    Rust lane) and float64 for float/bool sources; floor_div/mod return
    the promoted lane (bool -> int8, NumPy's own rule).

    A missing backend/symbol or an unsupported dtype raises a NAMED
    RuntimeError -- never a silent reference result.
    """
    if fn not in _MAP_OPS:
        raise ValueError(f"CPU driver: unknown map fn '{fn}'. "
                         "Fix: use one of add/sub/mul/div/pow/floor_div/mod. "
                         "")
    op = _MAP_OPS[fn]
    a = np.asarray(values)
    if a.ndim != 1:
        a = a.ravel()
    is_scalar = _is_scalar(other)
    if isinstance(other, str):
        raise RuntimeError(
            "native_cpu: map second operand must be a buffer or a scalar")
    b = None if is_scalar else np.asarray(other).ravel()
    if b is not None and b.size != a.size:
        raise ValueError(f"map length mismatch {a.size} != {b.size}. "
                         "Fix: align lengths before elementwise ops.")
    if fn == "pow" and not is_scalar:
        raise ValueError("CPU driver: map pow with array exponent: '**' scalar-exp only "
                         "(spec 01). Fix: pass a scalar exponent. "
                         "")
    s = _scalar_value(other) if is_scalar else None
    rd = np.result_type(a.dtype, s if is_scalar else b.dtype)
    if (fn == "sub" and a.dtype == np.dtype(bool)
            and np.dtype(rd) == np.dtype(bool)):
        raise TypeError(
            "numpy boolean subtract, the `-` operator, is not supported, "
            "use the bitwise_xor, the `^` operator, or the logical_xor "
            "function instead.")
    lane = _map_lane_of(rd)
    if lane is None:
        raise RuntimeError(
            "native_cpu: map has no Rust lane for promoted dtype %s" % rd)
    lib = _req_map()
    if lib is None:
        raise RuntimeError("native_cpu: map backend unavailable (%s)" % _why)
    if fn in ("div", "pow"):
        return _map_divpow(lib, a, op, s, is_scalar, b)
    aa = _as_lane(a, lane)
    out = np.empty(a.size, dtype=_LANE_NP[lane])
    if is_scalar:
        if isinstance(s, (bool, np.bool_)):
            s = int(s)
        if isinstance(s, (int, np.integer)):
            si = int(s)
            lo, hi = ((-(2 ** 31), 2 ** 31 - 1) if lane == "i32"
                      else (-(2 ** 63), 2 ** 63 - 1))
            if not lo <= si <= hi:
                raise OverflowError(
                    "Python int too large to convert to C long")
            fnp = _req_symbol(lib, "nf_map_scalar_" + lane)
            rc = fnp(aa.ctypes.data, aa.size, si, op, out.ctypes.data)
        elif isinstance(s, (float, np.floating)):
            name = ("fscalar_" if lane in ("i32", "i64") else "scalar_") + lane
            fnp = _req_symbol(lib, "nf_map_" + name)
            rc = fnp(aa.ctypes.data, aa.size, float(s), op, out.ctypes.data)
        else:
            raise TypeError(
                "native_cpu: map scalar type %r has no Rust lane" % type(s))
    else:
        bb = _as_lane(b, lane)
        fnp = _req_symbol(lib, "nf_map_" + lane)
        rc = fnp(aa.ctypes.data, bb.ctypes.data, aa.size, op, out.ctypes.data)
    if rc != 0:
        raise RuntimeError("native_cpu: nf_map rc=%d" % rc)
    if fn in ("floor_div", "mod"):
        want = _map_out_dtype(rd)
        if out.dtype != want:
            out = out.astype(want)
    return out


def _map_lane_of(dtype):
    """Map compute lane for a NumPy dtype (bool/u8 ride the i32 lane)."""
    dt = np.dtype(dtype)
    if dt in (np.dtype(bool), np.dtype(np.uint8), np.dtype(np.int32)):
        return "i32"
    if dt == np.dtype(np.int64):
        return "i64"
    if dt == np.dtype(np.float32):
        return "f32"
    if dt == np.dtype(np.float64):
        return "f64"
    return None


def _map_out_dtype(op_dtype):
    """NumPy output dtype of floor_div/mod (bool // bool -> int8, measured)."""
    dt = np.dtype(op_dtype)
    return np.dtype(np.int8) if dt == np.dtype(bool) else dt


def _map_divpow(lib, a, op, s, is_scalar, b):
    """div/pow: source-int lanes keep rint+astype; float sources answer f64."""
    if not np.issubdtype(a.dtype, np.integer):
        # bool is not an integer subtype: NumPy answers float64.
        aa = np.ascontiguousarray(a, dtype=np.float64)
        out = np.empty(aa.size, dtype=np.float64)
        if is_scalar:
            rc = _req_symbol(lib, "nf_map_scalar_f64")(
                aa.ctypes.data, aa.size, float(s), op, out.ctypes.data)
        else:
            bb = np.ascontiguousarray(b, dtype=np.float64)
            rc = _req_symbol(lib, "nf_map_f64")(
                aa.ctypes.data, bb.ctypes.data, aa.size, op, out.ctypes.data)
        if rc != 0:
            raise RuntimeError("native_cpu: nf_map rc=%d" % rc)
        return out
    lane = _map_lane_of(a.dtype)
    if lane is None:
        raise RuntimeError(
            "native_cpu: map has no Rust lane for source dtype %s" % a.dtype)
    aa = _as_lane(a, lane)
    out = np.empty(a.size, dtype=_LANE_NP[lane])
    if is_scalar:
        if isinstance(s, (bool, np.bool_)):
            s = int(s)
        if isinstance(s, (int, np.integer)):
            si = int(s)
            lo, hi = ((-(2 ** 31), 2 ** 31 - 1) if lane == "i32"
                      else (-(2 ** 63), 2 ** 63 - 1))
            if lo <= si <= hi:
                rc = _req_symbol(lib, "nf_map_scalar_" + lane)(
                    aa.ctypes.data, aa.size, si, op, out.ctypes.data)
                return _map_finish_int(out, a.dtype, rc)
        elif isinstance(s, (float, np.floating)):
            rc = _req_symbol(lib, "nf_map_fscalar_" + lane)(
                aa.ctypes.data, aa.size, float(s), op, out.ctypes.data)
            return _map_finish_int(out, a.dtype, rc)
        else:
            raise TypeError(
                "native_cpu: map scalar type %r has no Rust lane" % type(s))
    else:
        bl = _map_lane_of(b.dtype)
        if bl == lane:
            bb = _as_lane(b, lane)
            rc = _req_symbol(lib, "nf_map_" + lane)(
                aa.ctypes.data, bb.ctypes.data, aa.size, op, out.ctypes.data)
            return _map_finish_int(out, a.dtype, rc)
    # Mixed widths: exact float64 compute, then the documented rint+astype.
    aa64 = np.ascontiguousarray(a, dtype=np.float64)
    out64 = np.empty(aa64.size, dtype=np.float64)
    if is_scalar:
        rc = _req_symbol(lib, "nf_map_scalar_f64")(
            aa64.ctypes.data, aa64.size, float(s), op, out64.ctypes.data)
    else:
        bb64 = np.ascontiguousarray(b, dtype=np.float64)
        rc = _req_symbol(lib, "nf_map_f64")(
            aa64.ctypes.data, bb64.ctypes.data, aa64.size, op,
            out64.ctypes.data)
    if rc != 0:
        raise RuntimeError("native_cpu: nf_map rc=%d" % rc)
    return np.rint(out64).astype(a.dtype)


def _map_finish_int(out, dtype, rc):
    """rc check + the source-lane dtype rule for one int-lane result."""
    if rc != 0:
        raise RuntimeError("native_cpu: nf_map rc=%d" % rc)
    return out if out.dtype == np.dtype(dtype) else out.astype(dtype)

#: logical value lane -> the ABI's C lane suffix (bool is stored as u8).
_CAST_LANE = {"bool": "u8", "int32": "i32", "int64": "i64",
              "float32": "f32", "float64": "f64"}
#: the C lane suffix -> the NumPy buffer dtype the driver holds.
_CAST_NP = {"u8": np.bool_, "i32": np.int32, "i64": np.int64,
            "f32": np.float32, "f64": np.float64}

def cast_values(values, dtype):
    """Explicit lane cast through the Rust ``nf_cast_*`` kernels (no fallback).

    The conversion is the documented NumPy-astype one (series/cast.rs). Used by
    the CPU driver's additive ``cast`` op so a frontend can promote an operand
    to the lane an arithmetic op needs instead of letting the map primitive
    truncate to its left operand. A missing backend/symbol or an unsupported
    source dtype raises a NAMED error -- never a silent NumPy conversion.
    """
    dst = _CAST_LANE.get(dtype)
    if dst is None:
        raise ValueError("cast target must be one of %s, got %r"
                         % (sorted(_CAST_LANE), dtype))
    a = np.asarray(values)
    if a.ndim != 1:
        a = a.ravel()
    src = {"b": "u8", "i": "i32" if a.dtype.itemsize == 4 else "i64",
           "f": "f32" if a.dtype.itemsize == 4 else "f64"}.get(a.dtype.kind)
    if src is None or (a.dtype.kind == "i" and a.dtype.itemsize not in (4, 8)):
        raise ValueError("cast source dtype %s is not a value lane "
                         "(int32/int64/float32/float64/bool)" % a.dtype)
    if src == dst:
        return np.ascontiguousarray(a)
    lib = _req_native()
    fnp = _req_symbol(lib, "nf_cast_%s_%s" % (src, dst))
    if getattr(fnp, "argtypes", None) is None:
        # The DLL exports have no declared prototype; without argtypes ctypes
        # guesses c_int for the buffer pointers and overflows on 64-bit.
        fnp.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
        fnp.restype = ctypes.c_int32
    aa = np.ascontiguousarray(a)
    out = np.empty(a.size, dtype=_CAST_NP[dst])
    rc = fnp(aa.ctypes.data, aa.size, out.ctypes.data)
    if rc != 0:
        raise RuntimeError("native_cpu: nf_cast rc=%d" % rc)
    return out

def pack_i32_direct(k1, k2, m2):
    k1 = np.ascontiguousarray(k1, dtype=np.int32)
    k2 = np.ascontiguousarray(k2, dtype=np.int32)
    if not available():
        return _fb_pack(k1, k2, m2)
    lib = _req_native()
    out = np.zeros(k1.size, dtype=np.int32)
    rc = lib.nf_pack_i32_direct(k1.ctypes.data, k2.ctypes.data, int(m2), k1.size, out.ctypes.data)
    assert rc == 0, rc
    return out


def build_pattern_buffers(strs):
    """strings -> (data bytes, offs int32). C-speed concat, outside timing."""
    enc = [s.encode("utf-8") if isinstance(s, str) else bytes(s) for s in strs]
    offs = np.zeros(len(enc) + 1, dtype=np.int32)
    offs[1:] = np.cumsum([len(b) for b in enc]).astype(np.int64)
    return b"".join(enc), offs


def pattern_encode_buffers(data, offs, prefix):
    n = offs.size - 1
    if not available():
        return _fb_pattern_buffers(data, offs, prefix)
    lib = _req_native()
    p = prefix.encode() if isinstance(prefix, str) else bytes(prefix)
    dp = np.frombuffer(data, dtype=np.uint8)
    pp = np.frombuffer(p, dtype=np.uint8)
    offs = np.ascontiguousarray(offs, dtype=np.int32)
    codes = np.zeros(n, dtype=np.int32)
    valid = np.zeros(n, dtype=np.uint8)
    w = np.zeros(1, dtype=np.int32)
    e = np.zeros(1, dtype=np.int32)
    rc = lib.nf_pattern_encode(dp.ctypes.data, len(data), offs.ctypes.data, n,
                               pp.ctypes.data, len(p), codes.ctypes.data,
                               valid.ctypes.data, w.ctypes.data, e.ctypes.data)
    assert rc == 0, (rc, int(e[0]))
    return codes, valid, int(w[0])


def sorted_run(keys, vals):
    """One-pass run aggregate over NONdecreasing int32 keys.

    Returns (ukeys, sums, counts) or None when the keys are not sorted
    (the kernel aborts speculatively) or no backend is present. ukeys is
    int64 (the widened key), sums int64 for integer values / float64 for
    floats, counts int64. Integer sums wrap exactly like NumPy's int64
    accumulation; float sums are sequential within each run, so they are
    bit-identical to np.add.reduceat over the same runs.
    """
    keys = np.ascontiguousarray(keys, dtype=np.int32)
    n = keys.size
    if vals.dtype.kind in "iu":
        vals = np.ascontiguousarray(vals, dtype=np.int64)
        if not available():
            return None
        lib = _req_native()
        uk = np.zeros(n, dtype=np.int64)
        s = np.zeros(n, dtype=np.int64)
        c = np.zeros(n, dtype=np.int64)
        ng = int(lib.nf_sorted_run_i64(keys.ctypes.data, vals.ctypes.data, n,
                                       uk.ctypes.data, s.ctypes.data, c.ctypes.data))
        if ng < 0:
            return None
        return uk[:ng], s[:ng], c[:ng]
    vals = np.ascontiguousarray(vals, dtype=np.float64)
    if not available():
        return None
    lib = _req_native()
    uk = np.zeros(n, dtype=np.int64)
    s = np.zeros(n, dtype=np.float64)
    c = np.zeros(n, dtype=np.int64)
    ng = int(lib.nf_sorted_run_f64(keys.ctypes.data, vals.ctypes.data, n,
                                   uk.ctypes.data, s.ctypes.data, c.ctypes.data))
    if ng < 0:
        return None
    return uk[:ng], s[:ng], c[:ng]


def carry_build(counts_m, sums_m):
    counts_m = np.ascontiguousarray(counts_m, dtype=np.int64)
    m = counts_m.size
    if sums_m.dtype.kind in "iu":
        sums_m = np.ascontiguousarray(sums_m, dtype=np.int64)
        if not available():
            return _fb_carry(counts_m, sums_m)
        lib = _req_native()
        uk = np.zeros(m, dtype=np.int64)
        c = np.zeros(m, dtype=np.int64)
        s = np.zeros(m, dtype=np.int64)
        ng = int(lib.nf_carry_build_i64(counts_m.ctypes.data, sums_m.ctypes.data, m,
                                        uk.ctypes.data, c.ctypes.data, s.ctypes.data))
        assert ng >= 0, ng
        return uk[:ng], c[:ng], s[:ng]
    sums_m = np.ascontiguousarray(sums_m, dtype=np.float64)
    if not available():
        return _fb_carry(counts_m, sums_m)
    lib = _req_native()
    uk = np.zeros(m, dtype=np.int64)
    c = np.zeros(m, dtype=np.int64)
    s = np.zeros(m, dtype=np.float64)
    ng = int(lib.nf_carry_build_f64(counts_m.ctypes.data, sums_m.ctypes.data, m,
                                    uk.ctypes.data, c.ctypes.data, s.ctypes.data))
    assert ng >= 0, ng
    return uk[:ng], c[:ng], s[:ng]


# Unique M1 production candidate (additive, explicit-call only).
# Wraps nf_unique_inverse_i32/i64: sorted-order unique + inverse, same
# labelling as np.unique(keys, return_inverse=True) — uniq sorted
# ascending, uniq[inv] == keys. groupindex.py does NOT call this yet
# (stage 3); scratch/unique_s2.py calls it explicitly for parity/perf
# proof. NumPy stays the proven oracle (fallback owns every failure).
_U_LIB_OK = None
_U_LIB_KEY = None


class _ScratchPool:
    """Exclusive-lease pool of grow-only scratch entries, keyed by dtype.

    A lease is owned by exactly one call until it is released, so a native
    kernel can never observe a buffer resized or rewritten by another
    thread - the failure mode that let two concurrent sorts mutate the same
    ping-pong lanes. Entries are returned in `finally` (a failed call never
    leaks a lease) and at most `max_free` idle entries per key are retained,
    so a burst of threads cannot pin one peak allocation per thread for the
    life of the process. Entries hold no user data: reuse is always safe.

    A byte budget (`max_bytes`) bounds the whole idle set on top of the
    entry count: a 10M-row sort leases ~200 MB of scratch, and keeping that
    for the life of the process after one call is a retained peak, not a
    cache. Entries above the remaining budget are dropped (the next call
    re-allocates with np.empty); the measured re-allocation cost is in the
    S18 report. Lifecycle is explicit: the pool never grows past the budget.
    """

    def __init__(self, make, max_free=2, max_bytes=_SCRATCH_BUDGET):
        self._make = make
        self._max_free = max_free
        self._max_bytes = int(max_bytes)
        self._bytes = 0
        self._lock = threading.Lock()
        self._free = {}

    @staticmethod
    def _entry_bytes(entry):
        return sum(int(v.nbytes) for v in entry.values()
                   if isinstance(v, np.ndarray))

    def lease(self, n, key):
        entry = None
        with self._lock:
            bucket = self._free.get(key)
            if bucket:
                entry = bucket.pop()
                self._bytes -= self._entry_bytes(entry)
        if entry is None or entry["cap"] < n:
            entry = self._make(n, key)
        return _Lease(self, entry, key)

    def _release(self, key, entry):
        eb = self._entry_bytes(entry)
        with self._lock:
            bucket = self._free.setdefault(key, [])
            if (len(bucket) < self._max_free
                    and self._bytes + eb <= self._max_bytes):
                bucket.append(entry)
                self._bytes += eb


class _Lease:
    """One exclusive use of a scratch entry; always released on exit."""

    __slots__ = ("_pool", "_entry", "_key")

    def __init__(self, pool, entry, key):
        self._pool = pool
        self._entry = entry
        self._key = key

    def __enter__(self):
        return self._entry

    def __exit__(self, exc_type, exc, tb):
        self._pool._release(self._key, self._entry)
        return False


def _make_unique_entry(n, dt):
    tu = np.uint32 if dt == np.dtype(np.int32) else np.uint64
    return {"cap": n,
            "uniq": np.empty(n, dtype=dt),
            "inv": np.empty(n, dtype=np.int32),
            "perm": np.empty(n, dtype=np.int32),
            "tmp0": np.empty(n, dtype=tu),
            "tmp1": np.empty(n, dtype=tu),
            "tmp_p": np.empty(n, dtype=np.int32)}


_UCACHE = _ScratchPool(_make_unique_entry)


@_init_once
def _req_unique():
    """Unique kernels (additive ABI): lib or None (fallback owns it).

    Never disables the proven paths: missing symbols only disable the
    unique candidate lane. Memoized by loaded-object generation (see _abi_key).
    """
    global _U_LIB_OK, _U_LIB_KEY
    _probe()
    key = _abi_key()
    if _U_LIB_KEY == key:
        return _lib if _U_LIB_OK else None
    _U_LIB_KEY = key
    _U_LIB_OK = False
    if _lib is None:
        return None
    try:
        _lib.nf_unique_inverse_i32.argtypes = [
            ctypes.c_void_p, ctypes.c_size_t,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p]
        _lib.nf_unique_inverse_i32.restype = ctypes.c_int64
        _lib.nf_unique_inverse_i64.argtypes = [
            ctypes.c_void_p, ctypes.c_size_t,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p]
        _lib.nf_unique_inverse_i64.restype = ctypes.c_int64
        _ = _lib.nf_unique_inverse_i32  # force Windows lookup now
        _U_LIB_OK = True
    except (OSError, AttributeError, ValueError):
        _U_LIB_OK = False
    return _lib if _U_LIB_OK else None


def unique_available():
    """True when unique inverse kernels are present (env-aware)."""
    return _req_unique() is not None


def _unique_views(e):
    """(uniq, inv32, perm, tmp0, tmp1, tmp_p) views of one leased entry."""
    return (e["uniq"], e["inv"], e["perm"],
            e["tmp0"], e["tmp1"], e["tmp_p"])


def _fb_unique(keys):
    uk, inv = np.unique(keys, return_inverse=True)
    return uk, inv.astype(np.int64, copy=False)


def unique_inverse(keys):
    """Sorted-order unique + inverse candidate: (uniq, inv64, backend).

    uniq keeps keys dtype (sorted ascending); inv is int64 codes with
    uniq[inv] == keys (same convention as every groupindex strategy).
    backend is "native" only when the DLL symbol actually executed,
    else "numpy" (disabled/missing/failed -> proven oracle, exact).
    A FOUND but ABI-refused artefact is different: it raises the refusal
    by name, because selecting the mirror there is exactly what the
    handshake exists to prevent.
    Outputs are owned copies (safe to retain past the next call).
    """
    keys = np.ascontiguousarray(np.asarray(keys))
    dt = keys.dtype
    if dt not in (np.dtype(np.int32), np.dtype(np.int64)):
        return _fb_unique(keys) + ("numpy",)
    n = keys.size
    if n == 0:
        return keys[:0], np.zeros(0, dtype=np.int64), "numpy"
    msg = abi_refusal()
    if msg is not None:
        raise RuntimeError(msg)
    lib = _req_unique()
    if lib is None:
        return _fb_unique(keys) + ("numpy",)
    try:
        with _UCACHE.lease(n, dt) as e:
            uniq, inv, perm, t0, t1, tp = _unique_views(e)
            fn = (lib.nf_unique_inverse_i32
                  if dt == np.dtype(np.int32) else lib.nf_unique_inverse_i64)
            ng = int(fn(keys.ctypes.data, n, uniq.ctypes.data,
                        inv.ctypes.data, perm.ctypes.data,
                        t0.ctypes.data, t1.ctypes.data, tp.ctypes.data))
            if ng < 0:
                return _fb_unique(keys) + ("numpy",)
            return uniq[:ng].copy(), inv[:n].copy().astype(np.int64), "native"
    except (OSError, RuntimeError, ValueError, AttributeError,
            MemoryError):
        if abi_refusal() is not None:
            raise
        return _fb_unique(keys) + ("numpy",)


# Sort production lane.
# Wraps nf_sort_perm_i32/i64/f64 (stable LSD radix argsort perm) with the
# guard-dispatch M2 (per key-step, requested direction first):
# same-dir monotonic -> identity arange (exact stable perm, no DLL call);
# strict cross-monotonic -> reversed arange; everything else takes the
# radix lane. f32 widens exactly to f64 and bool to i32 (adaptation only).
# There is NO NumPy argsort alternative: a missing symbol raises a NAMED
# RuntimeError and an unsupported dtype returns (None, "unsupported") for
# the caller to refuse by name. cpu._sort_perm wires this per key-step.
# NATIVE-ALL: legacy JIT probes deleted (target zero). The numpy-vectorized
# monotonic checks below are canonical (C-speed, exact).


# Monotonic checks run in bounded slices: a full-length comparison
# materialises two n-sized bool arrays per check, and np.all cannot
# short-circuit what is already materialised. Chunking keeps the temporary
# at ~1 MB and returns on the first out-of-order chunk, which for random
# keys is the first one.
_MONO_CHUNK = 1 << 20


def _g_sort_asc(keys):
    n = keys.size
    if n < 2:
        return True, True
    strict = True
    s = 0
    while s < n - 1:
        e = min(s + _MONO_CHUNK, n - 1)
        a = keys[s:e + 1]
        if not bool(np.all(a[1:] >= a[:-1])):
            return False, False
        if strict and not bool(np.all(a[1:] != a[:-1])):
            strict = False
        s = e
    return True, strict


def _g_sort_desc(keys):
    n = keys.size
    if n < 2:
        return True, True
    strict = True
    s = 0
    while s < n - 1:
        e = min(s + _MONO_CHUNK, n - 1)
        a = keys[s:e + 1]
        if not bool(np.all(a[1:] <= a[:-1])):
            return False, False
        if strict and not bool(np.all(a[1:] != a[:-1])):
            strict = False
        s = e
    return True, strict


_S_LIB_OK = None
_S_LIB_KEY = None

# Buffer cache: dtype -> {cap, tmp0, tmp1, tmp_p}; a leased entry is owned by
# one call until it returns (see _ScratchPool), so no two sorts can ever share
# a ping-pong lane. `perm` is NOT pooled: it is the caller-owned result,
# allocated per call and returned directly, so no copy out of the lease is
# needed and the pool only retains scratch.
def _make_sort_entry(n, dt):
    tu = np.uint32 if dt == np.dtype(np.int32) else np.uint64
    return {"cap": n,
            "tmp0": np.empty(n, dtype=tu),
            "tmp1": np.empty(n, dtype=tu),
            "tmp_p": np.empty(n, dtype=np.int32)}


_SCACHE = _ScratchPool(_make_sort_entry)


@_init_once
def _req_sort():
    """Sort perm kernels (nf_sort_perm_*): lib or None (caller must refuse).

    No NumPy sort alternative exists in the production path: a missing
    symbol is a named error. Memoized by loaded-object generation (see
    _abi_key).
    """
    global _S_LIB_OK, _S_LIB_KEY
    _probe()
    key = _abi_key()
    if _S_LIB_KEY == key:
        return _lib if _S_LIB_OK else None
    _S_LIB_KEY = key
    _S_LIB_OK = False
    if _lib is None:
        return None
    try:
        _lib.nf_sort_perm_i32.argtypes = [
            ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint8,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p]
        _lib.nf_sort_perm_i32.restype = ctypes.c_int32
        _lib.nf_sort_perm_i64.argtypes = [
            ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint8,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p]
        _lib.nf_sort_perm_i64.restype = ctypes.c_int32
        _lib.nf_sort_perm_f64.argtypes = [
            ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint8,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p]
        _lib.nf_sort_perm_f64.restype = ctypes.c_int32
        _ = _lib.nf_sort_perm_i32  # force Windows lookup now
        _S_LIB_OK = True
    except (OSError, AttributeError, ValueError):
        _S_LIB_OK = False
    return _lib if _S_LIB_OK else None


def sort_available():
    """True when sort perm kernels are present (env-aware)."""
    return _req_sort() is not None


def sort_perm_step(keys, descending):
    """One key-step stable permutation: (step, backend) or a named error.

    Every supported lane runs in Rust: int32 -> nf_sort_perm_i32,
    int64 -> nf_sort_perm_i64, float64 -> nf_sort_perm_f64,
    float32 through an exact f64 widening, bool through int32. The
    monotonic fast paths ("ident"/"rev") are exact stable permutations
    computed without a DLL call. step is int32 positions, bit-for-bit
    np.argsort(kind="stable") / _stable_desc_idx.

    No NumPy sort fallback: an unsupported dtype returns (None,
    "unsupported") for the caller to refuse by name, while a supported
    lane whose symbol is missing raises a NAMED RuntimeError.
    The native step is OWNED: `perm` is allocated by this call and
    returned directly, never a view into a pooled lease.
    """
    k = np.asarray(keys)
    n = k.size
    if n == 0:
        return np.zeros(0, dtype=np.int32), "ident"
    dt = k.dtype
    src = k
    if dt == np.dtype(np.int32):
        lane = "i32"
    elif dt == np.dtype(np.int64):
        lane = "i64"
    elif dt == np.dtype(np.float64):
        lane = "f64"
    elif dt == np.dtype(np.float32):
        lane, src = "f64", np.ascontiguousarray(k, dtype=np.float64)
    elif dt == np.dtype(bool):
        lane, src = "i32", np.ascontiguousarray(k, dtype=np.int32)
    else:
        return None, "unsupported"
    if n > 2 ** 31 - 1:
        return None, "too-large"
    k = np.ascontiguousarray(k)
    if bool(descending):
        ok_d, _ = _g_sort_desc(k)
        if ok_d:
            return np.arange(n, dtype=np.int32), "ident"
        ok_a, st_a = _g_sort_asc(k)
        if ok_a and st_a:
            return np.arange(n - 1, -1, -1, dtype=np.int32), "rev"
    else:
        ok_a, _ = _g_sort_asc(k)
        if ok_a:
            return np.arange(n, dtype=np.int32), "ident"
        ok_d, st_d = _g_sort_desc(k)
        if ok_d and st_d:
            return np.arange(n - 1, -1, -1, dtype=np.int32), "rev"
    lib = _req_sort()
    if lib is None:
        raise RuntimeError(
            "native_cpu: sort backend unavailable (%s)" % _why)
    kd = np.dtype(np.int32) if lane == "i32" else np.dtype(np.int64)
    with _SCACHE.lease(n, kd) as e:
        t0, t1, tp = e["tmp0"], e["tmp1"], e["tmp_p"]
        perm = np.empty(n, dtype=np.int32)
        fn = _req_symbol(lib, "nf_sort_perm_" + lane)
        rc = int(fn(src.ctypes.data, n, 1 if bool(descending) else 0,
                    perm.ctypes.data, t0.ctypes.data,
                    t1.ctypes.data, tp.ctypes.data))
        if rc != 0:
            raise RuntimeError("native_cpu: nf_sort_perm_%s rc=%d" % (lane, rc))
        return perm, "native"


# ---------------- relational lookup probe (nf_bsearch_*) ----------------
# S8 slice 6: the IR `lookup` branch probes the sorted-unique build keys with
# the serial binary search (`nf_bsearch_i32/i64`). The sorted unique side is
# the existing radix lane (`nf_unique_inverse_*`). There is NO NumPy
# searchsorted alternative: an absent symbol or an unsupported key dtype is a
# NAMED RuntimeError, never a silent NumPy result.

_B_LIB_OK = None
_B_LIB_KEY = None


@_init_once
def _req_bsearch():
    """Binary-search entry points (nf_bsearch_i32/i64): lib or None.

    Memoized by loaded-object generation (see _abi_key); callers that have no
    fallback must refuse by name when this returns None.
    """
    global _B_LIB_OK, _B_LIB_KEY
    _probe()
    key = _abi_key()
    if _B_LIB_KEY == key:
        return _lib if _B_LIB_OK else None
    _B_LIB_KEY = key
    _B_LIB_OK = False
    if _lib is None:
        return None
    try:
        _lib.nf_bsearch_i32.argtypes = [
            ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
        _lib.nf_bsearch_i32.restype = ctypes.c_int32
        _lib.nf_bsearch_i64.argtypes = [
            ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
        _lib.nf_bsearch_i64.restype = ctypes.c_int32
        _ = _lib.nf_bsearch_i32  # force Windows lookup now, not mid-query
        _B_LIB_OK = True
    except (OSError, AttributeError, ValueError):
        _B_LIB_OK = False
    return _lib if _B_LIB_OK else None


def bsearch_available():
    """True when the binary-search probe is present (env-aware)."""
    return _req_bsearch() is not None


def unique_inverse_required(keys):
    """(sorted unique, inverse int64) through Rust -- no NumPy fallback.

    Same values as np.unique(keys, return_inverse=True); unlike
    unique_inverse(), a missing symbol or unsupported dtype raises a NAMED
    RuntimeError instead of returning the NumPy oracle.
    """
    keys = np.ascontiguousarray(np.asarray(keys))
    dt = keys.dtype
    if dt not in (np.dtype(np.int32), np.dtype(np.int64)):
        raise RuntimeError(
            "native_cpu: unique has no Rust lane for dtype %s" % dt)
    n = keys.size
    if n == 0:
        return keys[:0], np.zeros(0, dtype=np.int64)
    lib = _req_unique()
    if lib is None:
        raise RuntimeError(
            "native_cpu: unique backend unavailable (%s)" % _why)
    with _UCACHE.lease(n, dt) as e:
        uniq, inv, perm, t0, t1, tp = _unique_views(e)
        lane = "i32" if dt == np.dtype(np.int32) else "i64"
        ng = int(_req_symbol(lib, "nf_unique_inverse_" + lane)(
            keys.ctypes.data, n, uniq.ctypes.data, inv.ctypes.data,
            perm.ctypes.data, t0.ctypes.data, t1.ctypes.data, tp.ctypes.data))
        if ng < 0:
            raise RuntimeError("native_cpu: nf_unique_inverse_%s rc=%d" % (lane, ng))
        return uniq[:ng].copy(), inv[:n].copy().astype(np.int64)


_US_LIB_OK = None
_US_LIB_KEY = None


@_init_once
def _req_unique_sorted():
    """Sorted-unique kernel (nf_unique_sorted_i32): lib or None.

    Separate from _req_unique so a DLL without the S9 symbol only disables
    this lane (the inverse lane keeps working). Memoized by loaded-object
    generation (see _abi_key).
    """
    global _US_LIB_OK, _US_LIB_KEY
    _probe()
    key = _abi_key()
    if _US_LIB_KEY == key:
        return _lib if _US_LIB_OK else None
    _US_LIB_KEY = key
    _US_LIB_OK = False
    if _lib is None:
        return None
    try:
        _lib.nf_unique_sorted_i32.argtypes = [
            ctypes.c_void_p, ctypes.c_size_t,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
        _lib.nf_unique_sorted_i32.restype = ctypes.c_int64
        _ = _lib.nf_unique_sorted_i32  # force Windows lookup now
        _US_LIB_OK = True
    except (OSError, AttributeError, ValueError):
        _US_LIB_OK = False
    return _lib if _US_LIB_OK else None


def unique_sorted_required(keys):
    """Sorted distinct keys through Rust -- no NumPy fallback.

    Same values as `np.unique(keys)` (values only, no inverse). Unlike
    unique_inverse(), a missing symbol or unsupported dtype raises a NAMED
    RuntimeError. Returns an owned copy (same dtype as `keys`) of the `ng`
    distinct values.

    int32 uses the value-only radix kernel (nf_unique_sorted_i32). int64
    has no value-only export, so it reuses the inverse lane
    (nf_unique_inverse_i64) and discards the inverse: one N-sized extra
    allocation, never a narrowing and never a NumPy result.
    """
    keys = np.ascontiguousarray(np.asarray(keys))
    dt = keys.dtype
    if dt == np.dtype(np.int64):
        uniq, _inv = unique_inverse_required(keys)
        return uniq
    if dt != np.dtype(np.int32):
        raise RuntimeError(
            "native_cpu: unique_sorted has no Rust lane for dtype %s" % dt)
    n = keys.size
    if n == 0:
        return keys[:0]
    lib = _req_unique_sorted()
    if lib is None:
        raise RuntimeError(
            "native_cpu: unique_sorted backend unavailable (%s)" % _why)
    with _UCACHE.lease(n, dt) as e:
        uniq, _inv, _perm, t0, t1, _tp = _unique_views(e)
        ng = int(_req_symbol(lib, "nf_unique_sorted_i32")(
            keys.ctypes.data, n, uniq.ctypes.data, t0.ctypes.data,
            t1.ctypes.data))
        if ng < 0:
            raise RuntimeError("native_cpu: nf_unique_sorted_i32 rc=%d" % ng)
        return uniq[:ng].copy()


def bsearch_positions(sorted_keys, probe, valid=None):
    """Positions of `probe` in ascending `sorted_keys` (rank or -1).

    Returns int32 positions: index into `sorted_keys`, or -1 on a miss or an
    invalid probe row. `valid` is None (all valid) or a bool/u8 mask. S9
    dispatch: the hash probe runs when the measured cost model says it wins
    (`_hash_preferred`), otherwise the serial binary search. Both lanes give
    the identical public result. No NumPy search alternative: an absent
    symbol is a NAMED RuntimeError.
    """
    s = np.ascontiguousarray(np.asarray(sorted_keys).ravel())
    q = np.ascontiguousarray(np.asarray(probe).ravel())
    if s.dtype not in (np.dtype(np.int32), np.dtype(np.int64)):
        raise RuntimeError(
            "native_cpu: bsearch has no Rust lane for dtype %s" % s.dtype)
    if q.dtype != s.dtype:
        # No silent widen/narrow: an int64 key above 2^31 must never be
        # compared as a truncated int32. The public lookup already requires
        # one width on both sides; direct callers must cast explicitly.
        raise RuntimeError(
            "native_cpu: bsearch probe dtype %s != build dtype %s "
            "(cast both sides to one width explicitly)" % (q.dtype, s.dtype))
    n = int(q.size)
    # Every lane is written by the kernel (-1 for a miss or an invalid row),
    # so no fill is needed.
    out = np.empty(n, dtype=np.int32)
    if n == 0:
        return out
    if _hash_preferred(int(s.size), n):
        return _hash_run(s, q, _valid_u8(valid, n))
    lib = _req_bsearch()
    if lib is None:
        raise RuntimeError(
            "native_cpu: bsearch backend unavailable (%s)" % _why)
    v = _valid_u8(valid, n)
    lane = "i32" if s.dtype == np.dtype(np.int32) else "i64"
    rc = int(_req_symbol(lib, "nf_bsearch_" + lane)(
        s.ctypes.data, s.size, q.ctypes.data, v.ctypes.data, n,
        out.ctypes.data))
    if rc != 0:
        raise RuntimeError("native_cpu: nf_bsearch_%s rc=%d" % (lane, rc))
    return out


# ---------------- S9 hash probe (additive; serial bsearch stays) -----------
# Same observable result as nf_bsearch_*: rank in the ascending build image,
# -1 on a miss or an invalid probe row. The table is caller-owned scratch:
# nf_hash_build_* fills it once and nf_hash_probe_* may then run any number
# of times without touching it. Dispatch is by measured cost (see
# _hash_preferred); an absent symbol is a NAMED error, never a NumPy result.

_H_LIB_OK = None
_H_LIB_KEY = None
_HASH_MIN_PROBE_LEN = 2048  # below this the bsearch lane wins on every measured size
_EMPTY_TABLE = None


def _make_hash_entry(cap, dt):
    if dt == np.dtype(np.int32):
        return {"cap": cap, "table": np.empty(cap, np.uint64)}
    return {"cap": cap, "tkeys": np.empty(cap, np.int64),
            "ranks": np.empty(cap, np.int32)}


_HCACHE = _ScratchPool(_make_hash_entry)


@_init_once
def _req_hash():
    """Hash probe entry points (nf_hash_build/probe_i32/i64): lib or None.

    Memoized by loaded-object generation (see _abi_key); callers that have no
    fallback must refuse by name when this returns None.
    """
    global _H_LIB_OK, _H_LIB_KEY
    _probe()
    key = _abi_key()
    if _H_LIB_KEY == key:
        return _lib if _H_LIB_OK else None
    _H_LIB_KEY = key
    _H_LIB_OK = False
    if _lib is None:
        return None
    try:
        _lib.nf_hash_build_i32.argtypes = [
            ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t,
            ctypes.c_void_p]
        _lib.nf_hash_build_i32.restype = ctypes.c_int32
        _lib.nf_hash_probe_i32.argtypes = [
            ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
        _lib.nf_hash_probe_i32.restype = ctypes.c_int32
        _lib.nf_hash_build_i64.argtypes = [
            ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t,
            ctypes.c_void_p, ctypes.c_void_p]
        _lib.nf_hash_build_i64.restype = ctypes.c_int32
        _lib.nf_hash_probe_i64.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t,
            ctypes.c_void_p]
        _lib.nf_hash_probe_i64.restype = ctypes.c_int32
        _ = _lib.nf_hash_build_i32  # force Windows lookup now, not mid-query
        _H_LIB_OK = True
    except (OSError, AttributeError, ValueError):
        _H_LIB_OK = False
    return _lib if _H_LIB_OK else None


def _hash_cap(m, mult):
    """Power-of-two bucket count for `m` keys at load-factor target 1/mult."""
    if m <= 0:
        return 1
    want = max(2, int(m * mult))
    return 1 << (want - 1).bit_length()


def _hash_mult(build_len, probe_len):
    """Load-factor target: probe-heavy batches amortize a sparser table."""
    return 4.0 if probe_len >= 4 * max(build_len, 1) else 2.0


def _hash_empty(dt):
    """Zeroed cap=1 table for an empty build (probe then always misses)."""
    global _EMPTY_TABLE
    if _EMPTY_TABLE is None:
        with _init_lock:
            if _EMPTY_TABLE is None:
                _EMPTY_TABLE = {
                    np.dtype(np.int32): (np.zeros(1, np.uint64),),
                    np.dtype(np.int64): (np.zeros(1, np.int64),
                                         np.zeros(1, np.int32)),
                }
    return _EMPTY_TABLE[dt]


def _hash_table(e, cap):
    """Logical-cap view of the cached table (base pointer unchanged)."""
    if "table" in e:
        return (e["table"][:cap],)
    return (e["tkeys"][:cap], e["ranks"][:cap])


def _hash_build(lib, s, table):
    """Fill `table` from the ascending build keys (Rust, no fallback)."""
    m = int(s.size)
    if s.dtype == np.dtype(np.int32):
        rc = int(_req_symbol(lib, "nf_hash_build_i32")(
            s.ctypes.data, m, table[0].size, table[0].ctypes.data))
    else:
        rc = int(_req_symbol(lib, "nf_hash_build_i64")(
            s.ctypes.data, m, table[0].size, table[0].ctypes.data,
            table[1].ctypes.data))
    if rc != 0:
        raise RuntimeError("native_cpu: nf_hash_build rc=%d" % rc)


def _hash_probe(lib, q, v, table, out):
    """Probe `table` (read-only) into `out` (Rust, no fallback)."""
    n = int(q.size)
    cap = table[0].size
    if q.dtype == np.dtype(np.int32):
        rc = int(_req_symbol(lib, "nf_hash_probe_i32")(
            table[0].ctypes.data, cap, q.ctypes.data, v.ctypes.data, n,
            out.ctypes.data))
    else:
        rc = int(_req_symbol(lib, "nf_hash_probe_i64")(
            table[0].ctypes.data, table[1].ctypes.data, cap,
            q.ctypes.data, v.ctypes.data, n, out.ctypes.data))
    if rc != 0:
        raise RuntimeError("native_cpu: nf_hash_probe rc=%d" % rc)


def _hash_run(s, q, v, mult=None):
    """Build + probe one batch over prepared (contiguous, same dtype) arrays."""
    lib = _req_hash()
    if lib is None:
        raise RuntimeError(
            "native_cpu: hash probe backend unavailable (%s)" % _why)
    n = int(q.size)
    out = np.empty(n, dtype=np.int32)
    if n == 0:
        return out
    m = int(s.size)
    if m == 0:
        table = _hash_empty(s.dtype)
        _hash_probe(lib, q, v, table, out)
        return out
    cap = _hash_cap(m, _hash_mult(m, n) if mult is None else mult)
    with _HCACHE.lease(cap, s.dtype) as e:
        table = _hash_table(e, cap)
        _hash_build(lib, s, table)
        _hash_probe(lib, q, v, table, out)
    return out


def hash_positions(sorted_keys, probe, valid=None, mult=None):
    """Hash-probe positions of `probe` in ascending `sorted_keys`.

    Same observable result as `bsearch_positions`: index into
    `sorted_keys`, or -1 on a miss or an invalid probe row. `valid` is None
    (all valid) or a bool/u8 mask; `mult` overrides the load-factor target
    (default: adaptive). No NumPy search alternative: an absent symbol is a
    NAMED RuntimeError.
    """
    s = np.ascontiguousarray(np.asarray(sorted_keys).ravel())
    q = np.ascontiguousarray(np.asarray(probe).ravel())
    if s.dtype not in (np.dtype(np.int32), np.dtype(np.int64)):
        raise RuntimeError(
            "native_cpu: hash has no Rust lane for dtype %s" % s.dtype)
    if q.dtype != s.dtype:
        # Same rule as bsearch_positions: no silent widen/narrow of keys.
        raise RuntimeError(
            "native_cpu: hash probe dtype %s != build dtype %s "
            "(cast both sides to one width explicitly)" % (q.dtype, s.dtype))
    return _hash_run(s, q, _valid_u8(valid, int(q.size)), mult)


class HashIndex:
    """Reusable hash build object: build once, probe many times.

    Owns its table (independent of the one-shot `_HCACHE`), so repeated
    probes reuse the build cost; `probe` never mutates the table.
    """

    def __init__(self, sorted_keys, mult=2.0):
        s = np.ascontiguousarray(np.asarray(sorted_keys).ravel())
        if s.dtype not in (np.dtype(np.int32), np.dtype(np.int64)):
            raise RuntimeError(
                "native_cpu: hash has no Rust lane for dtype %s" % s.dtype)
        self.dtype = s.dtype
        self.m = int(s.size)
        if self.m == 0:
            self.cap = 1
            self._table = _hash_empty(self.dtype)
            return
        lib = _req_hash()
        if lib is None:
            raise RuntimeError(
                "native_cpu: hash probe backend unavailable (%s)" % _why)
        self.cap = _hash_cap(self.m, mult)
        if self.dtype == np.dtype(np.int32):
            self._table = (np.empty(self.cap, np.uint64),)
        else:
            self._table = (np.empty(self.cap, np.int64),
                           np.empty(self.cap, np.int32))
        _hash_build(lib, s, self._table)

    def probe(self, probe, valid=None):
        """Positions of `probe` in the build image (-1 miss / invalid row)."""
        q = np.ascontiguousarray(np.asarray(probe).ravel())
        if q.dtype != self.dtype:
            q = np.ascontiguousarray(q, dtype=self.dtype)
        lib = _req_hash()
        if lib is None:
            raise RuntimeError(
                "native_cpu: hash probe backend unavailable (%s)" % _why)
        n = int(q.size)
        out = np.empty(n, dtype=np.int32)
        if n == 0:
            return out
        _hash_probe(lib, q, _valid_u8(valid, n), self._table, out)
        return out


def _hash_preferred(build_len, probe_len):
    """Measured dispatch: hash when the probe batch amortizes the build.

    Costs at the measured sizes (seed 42, this host; the full method and
    per-level numbers are in _specs/numfast/S9_LOOKUP_MATRIX.md): hash build
    ~10-15 ns per key and hash probe ~6-12 ns (load <= 0.5); the shipped
    bsearch is ~10-58 ns per probe for int32 (58 at 1M keys, 10 when the
    build fits cache). On full public lookup calls the measured crossover is
    probe_len ~ build_len/2, so `2 * probe_len >= build_len` is the owner
    decision (2026-12-14) and matches the measured crossover. Below 2048
    probes the FFI/build overhead dominates (two ctypes calls vs one) and
    bsearch wins everywhere. One algorithm-selection rule, one path: the
    probe regime (hit ratio) is not an input.
    """
    return probe_len >= _HASH_MIN_PROBE_LEN and 2 * probe_len >= build_len


# ---------------- RNG (additive): native-or-raise wrappers ----------------
# Fallback owns correctness in _lib/rng.py (bit-exact mirror); these
# wrappers execute the Rust symbols ONLY when the rebuilt DLL exports
# them, else raise RuntimeError so the caller falls back (same pattern
# as _req_select/_req_sort: missing symbols never break the oracle).

_rng_ok = None  # memoized RNG entry points (new ABI, optional until rebuilt)


@_init_once
def _req_rng():
    """RNG entry points: lib or None (fallback owns it until rebuilt)."""
    global _rng_ok
    _probe()
    if _lib is None:
        return None
    if _rng_ok is None:
        try:
            _lib.nf_rng_fill_i32.argtypes = [
                ctypes.c_void_p, ctypes.c_size_t,
                ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
                ctypes.c_int32, ctypes.c_int32, ctypes.c_uint32]
            _lib.nf_rng_fill_i32.restype = ctypes.c_int32
            _lib.nf_rng_fill_f64.argtypes = [
                ctypes.c_void_p, ctypes.c_size_t,
                ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
                ctypes.c_double, ctypes.c_double]
            _lib.nf_rng_fill_f64.restype = ctypes.c_int32
            _lib.nf_rng_map_round.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t,
                ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p]
            _lib.nf_rng_map_round.restype = ctypes.c_int32
            _lib.nf_rng_sample_no_replace.argtypes = [
                ctypes.c_size_t, ctypes.c_size_t,
                ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
                ctypes.c_void_p, ctypes.c_void_p]
            _lib.nf_rng_sample_no_replace.restype = ctypes.c_int64
            _lib.nf_rng_permutation.argtypes = [
                ctypes.c_size_t,
                ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
                ctypes.c_void_p, ctypes.c_void_p]
            _lib.nf_rng_permutation.restype = ctypes.c_int64
            _lib.nf_rng_compat_runif.argtypes = [
                ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int32,
                ctypes.c_double, ctypes.c_double]
            _lib.nf_rng_compat_runif.restype = ctypes.c_int32
            _lib.nf_rng_compat_sample.argtypes = [
                ctypes.c_int64, ctypes.c_void_p, ctypes.c_size_t,
                ctypes.c_int32]
            _lib.nf_rng_compat_sample.restype = ctypes.c_int32
            _ = _lib.nf_rng_fill_i32  # force lazy Windows lookup now
            _rng_ok = True
        except (OSError, AttributeError, ValueError):
            _rng_ok = False
    return _lib if _rng_ok else None


def rng_available():
    """True when RNG native entry points are present (env-aware)."""
    return _req_rng() is not None


def _rng_native():
    lib = _req_rng()
    if lib is None:
        raise RuntimeError("rng native unavailable (DLL predates RNG symbols)")
    return lib


def rng_fill_i32_native(n, seed, stream, offset, lo, hi, mode=0):
    out = np.zeros(max(0, n), dtype=np.int32)
    rc = int(_rng_native().nf_rng_fill_i32(
        out.ctypes.data, n, int(seed), int(stream), int(offset),
        int(lo), int(hi), int(mode)))
    if rc != 0:
        raise RuntimeError("nf_rng_fill_i32 rc=%d" % rc)
    return out


def rng_fill_f64_native(n, seed, stream, offset, lo, hi):
    out = np.zeros(max(0, n), dtype=np.float64)
    rc = int(_rng_native().nf_rng_fill_f64(
        out.ctypes.data, n, int(seed), int(stream), int(offset),
        float(lo), float(hi)))
    if rc != 0:
        raise RuntimeError("nf_rng_fill_f64 rc=%d" % rc)
    return out


def rng_map_round_native(x, valid, ndigits):
    x = np.ascontiguousarray(x, dtype=np.float64)
    valid = np.ascontiguousarray(valid, dtype=np.uint8)
    out = np.zeros(x.size, dtype=np.float64)
    ov = np.zeros(x.size, dtype=np.uint8)
    rc = int(_rng_native().nf_rng_map_round(
        x.ctypes.data, valid.ctypes.data, x.size,
        int(ndigits), out.ctypes.data, ov.ctypes.data))
    if rc != 0:
        raise RuntimeError("nf_rng_map_round rc=%d" % rc)
    return out, ov


def rng_sample_native(n, k, seed, stream, offset):
    pool = np.zeros(max(1, n), dtype=np.int32)
    out = np.zeros(max(1, k), dtype=np.int32)
    ng = int(_rng_native().nf_rng_sample_no_replace(
        n, k, int(seed), int(stream), int(offset),
        pool.ctypes.data, out.ctypes.data))
    if ng < 0:
        raise RuntimeError("nf_rng_sample_no_replace rc=%d" % ng)
    return out[:ng].copy()


def rng_permutation_native(n, seed, stream, offset):
    pool = np.zeros(max(1, n), dtype=np.int32)
    out = np.zeros(max(1, n), dtype=np.int32)
    ng = int(_rng_native().nf_rng_permutation(
        n, int(seed), int(stream), int(offset),
        pool.ctypes.data, out.ctypes.data))
    if ng < 0:
        raise RuntimeError("nf_rng_permutation rc=%d" % ng)
    return out[:ng].copy()


def rng_compat_runif_native(n, seed, lo, hi):
    out = np.zeros(max(0, n), dtype=np.float64)
    rc = int(_rng_native().nf_rng_compat_runif(
        out.ctypes.data, n, int(seed), float(lo), float(hi)))
    if rc != 0:
        raise RuntimeError("nf_rng_compat_runif rc=%d" % rc)
    return out


def rng_compat_sample_native(n, m, seed):
    out = np.zeros(max(1, m), dtype=np.int32)
    rc = int(_rng_native().nf_rng_compat_sample(
        int(n), out.ctypes.data, m, int(seed)))
    if rc != 0:
        raise RuntimeError("nf_rng_compat_sample rc=%d" % rc)
    return out[:m].copy()


# ---------------- TEXT length/contains (additive) ----------------
# Same wire as pattern_encode_buffers: data bytes + offs int32.
# Length = Unicode code points (NOT bytes); contains = UTF-8
# substring, case-sensitive, empty needle matches all rows.
# Fallback owns correctness (np.char parity); native is speed only.
# Missing symbols (old DLL) -> None lane, never a cascade.

_TEXT_OK = None
_TEXT_KEY = None


@_init_once
def _req_text():
    """TEXT kernels (additive ABI): lib or None (fallback owns it).

    Never disables the proven paths: missing symbols only disable the
    TEXT native lane. Memoized by loaded-object generation (see _abi_key).
    """
    global _TEXT_OK, _TEXT_KEY
    _probe()
    key = _abi_key()
    if _TEXT_KEY == key:
        return _lib if _TEXT_OK else None
    _TEXT_KEY = key
    _TEXT_OK = False
    if _lib is None:
        return None
    try:
        _lib.nf_text_length.argtypes = [
            ctypes.c_void_p, ctypes.c_size_t,
            ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
        _lib.nf_text_length.restype = ctypes.c_int32
        _lib.nf_text_contains.argtypes = [
            ctypes.c_void_p, ctypes.c_size_t,
            ctypes.c_void_p, ctypes.c_size_t,
            ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
        _lib.nf_text_contains.restype = ctypes.c_int32
        _lib.nf_text_startswith.argtypes = [
            ctypes.c_void_p, ctypes.c_size_t,
            ctypes.c_void_p, ctypes.c_size_t,
            ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
        _lib.nf_text_startswith.restype = ctypes.c_int32
        _lib.nf_text_endswith.argtypes = [
            ctypes.c_void_p, ctypes.c_size_t,
            ctypes.c_void_p, ctypes.c_size_t,
            ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
        _lib.nf_text_endswith.restype = ctypes.c_int32
        _lib.nf_text_equals.argtypes = [
            ctypes.c_void_p, ctypes.c_size_t,
            ctypes.c_void_p, ctypes.c_size_t,
            ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
        _lib.nf_text_equals.restype = ctypes.c_int32
        _ = _lib.nf_text_length  # force Windows lookup now
        _TEXT_OK = True
    except (OSError, AttributeError, ValueError):
        _TEXT_OK = False
    return _lib if _TEXT_OK else None


def text_available():
    """True when TEXT native entry points are present (env-aware)."""
    return _req_text() is not None


def build_text_buffers(strs):
    """strings -> (data bytes, offs int32). Same wire as pattern path."""
    return build_pattern_buffers(strs)


def _fb_text_length(strs):
    return np.char.str_len(np.asarray(list(strs), dtype=str)).astype(np.int32)


def _fb_text_contains(strs, substr):
    if substr == "":
        return np.ones(len(list(strs)), dtype=np.uint8)
    return (np.char.find(np.asarray(list(strs), dtype=str), substr) != -1).astype(np.uint8)


def _fb_text_startswith(strs, prefix):
    return np.char.startswith(np.asarray(list(strs), dtype=str), prefix).astype(np.uint8)


def _fb_text_endswith(strs, suffix):
    return np.char.endswith(np.asarray(list(strs), dtype=str), suffix).astype(np.uint8)


def _fb_text_equals(strs, key):
    return (np.asarray(list(strs), dtype=str) == key).astype(np.uint8)


def text_length_buffers(data, offs):
    """Code-point lengths over data/offs buffers (native or reference).

    Returns int32[N]. rc != 0 (malformed/UTF-8) raises RuntimeError:
    caller falls back to the verbatim reference.
    """
    offs = np.ascontiguousarray(offs, dtype=np.int32)
    n = offs.size - 1
    lib = _req_text()
    if lib is None:
        raise RuntimeError("text native unavailable (DLL predates TEXT symbols)")
    dp = np.frombuffer(data, dtype=np.uint8)
    out = np.zeros(max(0, n), dtype=np.int32)
    if n == 0:
        return out
    rc = int(lib.nf_text_length(dp.ctypes.data, len(data), offs.ctypes.data,
                                n, out.ctypes.data))
    if rc != 0:
        raise RuntimeError("nf_text_length rc=%d" % rc)
    return out


def text_contains_buffers(data, offs, substr):
    """Substring hits (u8 0/1) over data/offs buffers (native or raise).

    Empty substr matches all rows. rc != 0 raises RuntimeError.
    """
    return _text_affix_buffers("nf_text_contains", data, offs, substr)


def _text_affix_buffers(sym, data, offs, needle):
    """Shared data/offs -> u8 wrapper for contains/startswith/endswith/equals."""
    offs = np.ascontiguousarray(offs, dtype=np.int32)
    n = offs.size - 1
    p = needle.encode("utf-8") if isinstance(needle, str) else bytes(needle)
    try:
        p.decode("utf-8")
    except UnicodeDecodeError:
        raise RuntimeError("%s rc=-2 (non-UTF8 needle)" % sym)
    lib = _req_text()
    if lib is None:
        raise RuntimeError("text native unavailable (DLL predates TEXT symbols)")
    dp = np.frombuffer(data, dtype=np.uint8)
    pp = np.frombuffer(p, dtype=np.uint8)
    out = np.zeros(max(0, n), dtype=np.uint8)
    if n == 0:
        return out
    rc = int(getattr(lib, sym)(dp.ctypes.data, len(data), offs.ctypes.data,
                               n, pp.ctypes.data, len(p), out.ctypes.data))
    if rc != 0:
        raise RuntimeError("%s rc=%d" % (sym, rc))
    return out


def text_startswith_buffers(data, offs, prefix):
    """Prefix hits (u8 0/1) over data/offs buffers (native or raise)."""
    return _text_affix_buffers("nf_text_startswith", data, offs, prefix)


def text_endswith_buffers(data, offs, suffix):
    """Suffix hits (u8 0/1) over data/offs buffers (native or raise)."""
    return _text_affix_buffers("nf_text_endswith", data, offs, suffix)


def text_equals_buffers(data, offs, key):
    """Equality hits (u8 0/1) over data/offs buffers (native or raise)."""
    return _text_affix_buffers("nf_text_equals", data, offs, key)


# ---------------- TEXT dictionary dedup (additive) ----------------
# nf_unique_dict_utf8: Arrow buffer consumption, no Python str objects.
# Missing symbol (old DLL) -> None: caller runs the proven Python dedup.

_DEDUP_OK = None
_DEDUP_KEY = None


@_init_once
def _req_text_dedup():
    """Text dedup entry point: lib or None (fallback owns it).

    Same optional-ABI discipline as _req_text/_req_sort: missing symbols
    disable only the native dedup path, never the proven TEXT/groupby
    paths (no whole-backend unavailable cascade).
    """
    global _DEDUP_OK, _DEDUP_KEY
    _probe()
    key = _abi_key()
    if _DEDUP_KEY == key:
        return _lib if _DEDUP_OK else None
    _DEDUP_KEY = key
    _DEDUP_OK = False
    if _lib is None:
        return None
    try:
        _lib.nf_unique_dict_utf8.argtypes = [
            ctypes.c_void_p, ctypes.c_size_t,  # data, data_len
            ctypes.c_void_p, ctypes.c_size_t,  # offs, offs_len
            ctypes.c_void_p, ctypes.c_size_t,  # valid, n
            ctypes.c_void_p, ctypes.c_void_p,  # codes_out, uniq_data_out
            ctypes.c_void_p, ctypes.c_void_p]  # uniq_offs_out, ng_out
        _lib.nf_unique_dict_utf8.restype = ctypes.c_int32
        _ = _lib.nf_unique_dict_utf8  # force Windows lookup now
        _DEDUP_OK = True
    except (OSError, AttributeError, ValueError):
        _DEDUP_OK = False
    return _lib if _DEDUP_OK else None


def text_dedup_available():
    """True when text dedup native entry points are present (env-aware)."""
    return _req_text_dedup() is not None


# Segmented P1 / adjacency P2 native-alongside (additive, explicit-call only).
# Wraps nf_segment_count/nf_segment_reduce_f32/nf_segment_reduce_i32 and
# nf_adjacency_slice/nf_adjacency_gather: the frozen P1/P2 semantics of
# Relational/Segmented (variant-A bounds reduce; count->u32; i32 sum
# saturates; f32 sum IEEE-propagates; min/max of an empty group errors;
# UINT32_MAX reserved; V/E/k=0 safe). Segmented.py does NOT call this
# yet (this step only places Rust beside Python); parity scripts call
# these wrappers explicitly with (result, backend). NumPy stays the
# proven oracle (fallback owns every absence/failure).
_SEG_OK = None
_SEG_KEY = None
_ADJ_OK = None
_ADJ_KEY = None

_SEG_MAX_N = 4194240
_SEG_OPS = {"sum": 0, "min": 2, "max": 3}
_ADJ_INF = np.int64(4294967295)


@_init_once
def _req_segment():
    """Segmented P1 entry points (additive ABI): lib or None (fallback owns it).

    Never disables the proven paths: missing symbols only disable the
    segmented candidate lane. Memoized by loaded-object generation (see _abi_key).
    """
    global _SEG_OK, _SEG_KEY
    _probe()
    key = _abi_key()
    if _SEG_KEY == key:
        return _lib if _SEG_OK else None
    _SEG_KEY = key
    _SEG_OK = False
    if _lib is None:
        return None
    try:
        v = ctypes.c_void_p
        z = ctypes.c_size_t
        u = ctypes.c_uint32
        _lib.nf_segment_count.argtypes = [v, z, z, v]
        _lib.nf_segment_count.restype = ctypes.c_int32
        _lib.nf_segment_reduce_f32.argtypes = [v, z, v, z, u, v]
        _lib.nf_segment_reduce_f32.restype = ctypes.c_int32
        _lib.nf_segment_reduce_i32.argtypes = [v, z, v, z, u, v]
        _lib.nf_segment_reduce_i32.restype = ctypes.c_int32
        _ = _lib.nf_segment_count  # force Windows lookup now
        _SEG_OK = True
    except (OSError, AttributeError, ValueError):
        _SEG_OK = False
    return _lib if _SEG_OK else None


def segment_available():
    """True when segmented P1 native entry points are present (env-aware)."""
    return _req_segment() is not None


@_init_once
def _req_adjacency():
    """Adjacency P2 entry points (additive ABI): lib or None (fallback owns it).

    Never disables the proven paths: missing symbols only disable the
    adjacency candidate lane. Memoized by loaded-object generation (see _abi_key).
    """
    global _ADJ_OK, _ADJ_KEY
    _probe()
    key = _abi_key()
    if _ADJ_KEY == key:
        return _lib if _ADJ_OK else None
    _ADJ_KEY = key
    _ADJ_OK = False
    if _lib is None:
        return None
    try:
        v = ctypes.c_void_p
        z = ctypes.c_size_t
        _lib.nf_adjacency_slice.argtypes = [v, z, v, z, v, z, v, v]
        _lib.nf_adjacency_slice.restype = ctypes.c_int32
        _lib.nf_adjacency_gather.argtypes = [v, z, v, v, z, v, z]
        _lib.nf_adjacency_gather.restype = ctypes.c_int32
        _ = _lib.nf_adjacency_slice  # force Windows lookup now
        _ADJ_OK = True
    except (OSError, AttributeError, ValueError):
        _ADJ_OK = False
    return _lib if _ADJ_OK else None


def adjacency_available():
    """True when adjacency P2 native entry points are present (env-aware)."""
    return _req_adjacency() is not None


def _seg_rc(rc, what):
    if rc == 0:
        return
    if rc == -1:
        raise RuntimeError("segmented candidate: native null-state on %s" % what)
    raise ValueError("segmented candidate: %s rejected (rc=%d)" % (what, rc))


def _seg_values_lanes(values):
    """values -> contiguous int32/float32 (same lane split as Segmented P1)."""
    a = np.ascontiguousarray(np.asarray(values))
    if a.dtype == np.dtype(np.int32) or a.dtype == np.dtype(np.float32):
        if a.ndim != 1:
            raise ValueError("segmented candidate: values ndim != 1")
        return a
    if a.dtype == np.dtype(np.int64):
        if a.ndim != 1:
            raise ValueError("segmented candidate: values ndim != 1")
        if a.size and (int(a.min()) < -2147483648 or int(a.max()) > 2147483647):
            raise ValueError("segmented candidate: int64 out of int32 range")
        return np.ascontiguousarray(a.astype(np.int32))
    if a.dtype == np.dtype(np.float64):
        if a.ndim != 1:
            raise ValueError("segmented candidate: values ndim != 1")
        return np.ascontiguousarray(a.astype(np.float32))
    raise ValueError("segmented candidate: dtype %s not f32/i32" % (a.dtype,))


def _seg_bounds_u32(bounds):
    """bounds -> contiguous uint32 (range gate; monotone/terminal owned by Rust)."""
    b = np.asarray(bounds)
    if b.ndim != 1:
        raise ValueError("segmented candidate: bounds ndim != 1")
    if b.size == 0:
        return np.zeros(0, dtype=np.uint32)
    if b.dtype.kind not in "iu":
        raise ValueError("segmented candidate: bounds dtype %s not u32" % (b.dtype,))
    b64 = b.astype(np.int64)
    if bool(np.any((b64 < 0) | (b64 > 4294967295))):
        raise ValueError("segmented candidate: bounds out of u32 range")
    return np.ascontiguousarray(b64.astype(np.uint32))


def _fb_segmented(vals, bou32, n, m, op):
    """Numpy reference for P1 (mirrors Relational/Segmented semantics).

    Bit-exact vs the native P1 lanes: i32 sums via padded reduceat
    (integer arithmetic is order-independent; the zero pad only touches
    windows of trailing empty groups, which are overwritten below);
    f32 sums via sequential reduceat (native order is strided-sequential,
    while reduceat is pairwise: they agree to ~1ulp on short segments but
    can diverge on long ones); min/max/count are
    order-independent (NaN compared by propagation, not payload).
    """
    if n > _SEG_MAX_N:
        raise ValueError("segmented candidate: n=%d > %d" % (n, _SEG_MAX_N))
    b64 = bou32.astype(np.int64)
    if n == 0:
        if m != 0:
            raise ValueError("segmented candidate: n=0 requires M=0")
        if op == "count":
            return np.zeros(0, dtype=np.uint32)
        return np.zeros(0, dtype=np.float32
                        if vals.dtype == np.dtype(np.float32) else np.int32)
    if b64.size == 0:
        raise ValueError("segmented candidate: bounds empty with n>0")
    if int(b64[-1]) != n:
        raise ValueError("segmented candidate: bounds[-1] != n")
    if bool(np.any(np.diff(b64) < 0)):
        raise ValueError("segmented candidate: bounds not monotone")
    if bool(np.any((b64 < 0) | (b64 > n))):
        raise ValueError("segmented candidate: bounds outside [0, n]")
    if op in ("min", "max") and bool(np.any(np.diff(b64) == 0)):
        raise ValueError("segmented candidate: min/max of empty group")
    if op == "count":
        return np.diff(b64).astype(np.uint32)
    empty = np.diff(b64) == 0
    if vals.dtype == np.dtype(np.int32):
        if op == "sum":
            if m == 0:
                return np.empty(0, dtype=np.int32)
            # Zero pad: every probe lane <= n < n+1 is a valid reduceat
            # index (trailing empties included); the pad only widens the
            # final window, which belongs to an empty group whenever the
            # pad is actually covered, and empties are zeroed below.
            vext = np.concatenate([vals.astype(np.int64),
                                   np.zeros(1, dtype=np.int64)])
            acc = np.add.reduceat(vext, b64[:-1])
            acc = np.where(empty, np.int64(0), acc)
            return np.clip(acc, -2147483648, 2147483647).astype(np.int32)
        fn = np.minimum if op == "min" else np.maximum
        return fn.reduceat(vals, b64[:-1]).astype(np.int32)
    if op == "sum":
        if m == 0:
            return np.empty(0, dtype=np.float32)
        # NATIVE-ALL: vectorized reduceat is canonical (exact, C-speed).
        vext = np.concatenate([vals, np.zeros(1, dtype=np.float32)])
        out = np.add.reduceat(vext, b64[:-1])
        return np.where(empty, np.float32(0.0), out).astype(np.float32)
    fn = np.minimum if op == "min" else np.maximum
    return fn.reduceat(vals, b64[:-1]).astype(np.float32)


def segmented_reduce_native(values, bounds, op):
    """P1 candidate: (out, backend) with frozen Segmented P1 semantics.

    op in sum/count/min/max (mean/unknown -> ValueError, same as
    Segmented.py). count -> uint32. backend is "native" only when the
    DLL symbol actually executed, else "numpy" (disabled/missing/failed
    -> proven reference, exact). Segmented.py does not call this yet.
    """
    if op not in ("sum", "count", "min", "max"):
        raise ValueError("segmented candidate: op %r not in sum/count/min/max" % (op,))
    vals = _seg_values_lanes(values)
    n = int(vals.shape[0])
    bou32 = _seg_bounds_u32(bounds)
    if n == 0:
        if bou32.size == 0:
            m = 0
        elif bou32.size == 1 and int(bou32[0]) == 0:
            m = 0
        else:
            raise ValueError("segmented candidate: n=0 requires M=0")
        return _fb_segmented(vals, bou32, 0, m, op), "numpy"
    if bou32.size == 0:
        raise ValueError("segmented candidate: bounds empty with n>0")
    m = int(bou32.size) - 1
    lib = _req_segment()
    if lib is None:
        return _fb_segmented(vals, bou32, n, m, op), "numpy"
    try:
        if op == "count":
            out = np.empty(m, dtype=np.uint32)
            rc = lib.nf_segment_count(bou32.ctypes.data, m, n, out.ctypes.data)
            _seg_rc(rc, "count")
            return out, "native"
        if vals.dtype == np.dtype(np.float32):
            out = np.empty(m, dtype=np.float32)
            rc = lib.nf_segment_reduce_f32(vals.ctypes.data, n, bou32.ctypes.data,
                                           m, _SEG_OPS[op], out.ctypes.data)
        else:
            out = np.empty(m, dtype=np.int32)
            rc = lib.nf_segment_reduce_i32(vals.ctypes.data, n, bou32.ctypes.data,
                                           m, _SEG_OPS[op], out.ctypes.data)
        _seg_rc(rc, "op=%s" % op)
        return out, "native"
    except (OSError, RuntimeError, ValueError, AttributeError, MemoryError):
        raise
    except Exception:
        return _fb_segmented(vals, bou32, n, m, op), "numpy"


def _adj_ids_u32(a, name):
    """CSR id lane -> contiguous uint32 (UINT32_MAX reserved -> ValueError)."""
    x = np.asarray(a)
    if x.ndim != 1:
        raise ValueError("adjacency candidate: %s ndim != 1" % name)
    if x.size == 0:
        return np.zeros(0, dtype=np.uint32)
    if x.dtype.kind not in "iu":
        raise ValueError("adjacency candidate: %s dtype %s not u32" % (name, x.dtype))
    x64 = x.astype(np.int64)
    if bool(np.any(x64 == _ADJ_INF)):
        raise ValueError("adjacency candidate: %s holds UINT32_MAX (INF/INVALID)" % name)
    if bool(np.any((x64 < 0) | (x64 > 4294967294))):
        raise ValueError("adjacency candidate: %s out of u32 range" % name)
    return np.ascontiguousarray(x64.astype(np.uint32))


def _adj_rc(rc, what):
    if rc == 0:
        return
    if rc == -1:
        raise RuntimeError("adjacency candidate: native null-state on %s" % what)
    raise ValueError("adjacency candidate: %s rejected (rc=%d)" % (what, rc))


def _fb_adjacency_slice(ip, ix, q):
    """Numpy reference for P2 slice (mirrors Relational/Segmented semantics)."""
    ip64 = ip.astype(np.int64)
    if ip64.shape[0] == 0:
        v = 0
        if ix.shape[0] != 0:
            raise ValueError("adjacency candidate: indptr empty but indices non-empty")
    else:
        v = int(ip64.shape[0]) - 1
    e = int(ix.shape[0])
    k = int(q.shape[0])
    if k == 0:
        return np.zeros(0, dtype=np.uint32), np.zeros(0, dtype=np.uint32)
    if v == 0:
        raise ValueError("adjacency candidate: query on empty graph (V=0)")
    if bool(np.any(np.diff(ip64) < 0)):
        raise ValueError("adjacency candidate: indptr not monotone")
    if bool(np.any((ip64 < 0) | (ip64 > e))):
        raise ValueError("adjacency candidate: indptr outside [0, E]")
    if int(ip64[-1]) != e:
        raise ValueError("adjacency candidate: indptr[-1] != E")
    q64 = q.astype(np.int64)
    if bool(np.any((q64 < 0) | (q64 >= v))):
        raise ValueError("adjacency candidate: query vertex out of range")
    return ip64[q64].astype(np.uint32), ip64[q64 + 1].astype(np.uint32)


def adjacency_slice_native(indptr, indices, query):
    """P2 slice candidate: ((begins, ends), backend) with frozen P2 semantics.

    backend is "native" only when the DLL symbol actually executed,
    else "numpy". Segmented.py does not call this yet.
    """
    ip = _adj_ids_u32(indptr, "indptr")
    ix = _adj_ids_u32(indices, "indices")
    q = _adj_ids_u32(query, "query")
    k = int(q.size)
    lib = _req_adjacency()
    if lib is None:
        return _fb_adjacency_slice(ip, ix, q), "numpy"
    try:
        begins = np.empty(k, dtype=np.uint32)
        ends = np.empty(k, dtype=np.uint32)
        rc = lib.nf_adjacency_slice(ip.ctypes.data, ip.size, ix.ctypes.data, ix.size,
                                    q.ctypes.data, k, begins.ctypes.data,
                                    ends.ctypes.data)
        _adj_rc(rc, "slice")
        return (begins, ends), "native"
    except (RuntimeError, ValueError):
        raise
    except Exception:
        return _fb_adjacency_slice(ip, ix, q), "numpy"


def adjacency_gather_native(indices, begins, ends):
    """P2 gather candidate: (flat, backend) over begins/ends pairs.

    Storage order inside each slice, query order across slices.
    backend is "native" only when the DLL symbol actually executed,
    else "numpy". Segmented.py does not call this yet.
    """
    ix = np.ascontiguousarray(np.asarray(indices))
    b = np.ascontiguousarray(np.asarray(begins, dtype=np.int64))
    en = np.ascontiguousarray(np.asarray(ends, dtype=np.int64))
    if b.shape != en.shape:
        raise ValueError("adjacency candidate: begins/ends shape mismatch")
    if b.size == 0:
        return np.zeros(0, dtype=ix.dtype if ix.size else np.uint32), (
            "native" if adjacency_available() else "numpy")
    k = int(b.size)
    total = int((en - b).sum())
    if bool(np.any(en < b)):
        raise ValueError("adjacency candidate: begins > ends")
    if bool(np.any(en > ix.size)):
        raise ValueError("adjacency candidate: ends > E")
    lib = _req_adjacency()
    if lib is None or ix.dtype != np.dtype(np.uint32):
        parts = [np.take(ix, np.arange(int(s), int(t)))
                 for s, t in zip(b.tolist(), en.tolist()) if int(t) > int(s)]
        flat = np.concatenate(parts) if parts else np.zeros(0, dtype=ix.dtype)
        return flat, "numpy"
    b32 = np.ascontiguousarray(b.astype(np.uint32))
    e32 = np.ascontiguousarray(en.astype(np.uint32))
    try:
        out = np.empty(total, dtype=np.uint32)
        rc = lib.nf_adjacency_gather(ix.ctypes.data, ix.size, b32.ctypes.data,
                                     e32.ctypes.data, k, out.ctypes.data, total)
        _adj_rc(rc, "gather")
        return out, "native"
    except (RuntimeError, ValueError):
        raise
    except Exception:
        parts = [np.take(ix, np.arange(int(s), int(t)))
                 for s, t in zip(b.tolist(), en.tolist()) if int(t) > int(s)]
        flat = np.concatenate(parts) if parts else np.zeros(0, dtype=ix.dtype)
        return flat, "numpy"
