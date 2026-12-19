# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""Join int64 native lane: Rust hash build+probe over int64 keys, no NumPy lane.

- Rust (production DLL, capability-probed symbols):
  nf_join_build_i64 (right int64 keys -> open-addressing table,
  unique-checked) + nf_join_probe_i64 (left int64 keys -> right-row
  pos int64 + hit u8, MT, input order), and the serial nf_bsearch_i64
  when the threaded probe cannot run.
- Python maps the raw right-row pos through a rank array to
  SORTED-UNIQUE positions, so native and serial share one contract:
  positions index the sorted-unique build order (miss -> -1) + hit
  bool mask + k. That is the ir_lookup contract, and join
  materialize (gather pu[pos] at hits) is bit-exact on both paths.
- S8 removed the NumPy build/probe lane: a missing DLL/symbol is a
  NAMED RuntimeError.
- S8-debt closure (2026-12-14): the PAYLOAD/INDEX materialisation is
  Rust too - nf_select_scatter_i64 (compaction), nf_join_gather_i32
  (payload take at int64 positions) and nf_where_i64/i32 (left-join
  effective position and miss zeroing). In those materialisation
  helpers (_select/_gather_payload/_where) NumPy only allocates output
  buffers; it never selects or assembles a value. S10 closed the rank
  remap as well: it is a Rust gather (nf_join_gather_i32) plus
  nf_where_i32, and the build sort permutation is the shared Rust radix
  argsort (nf_sort_perm_i64, identical-input measured 2.2x faster than
  np.argsort at n=1e6). Every selection on this lane is Rust; NumPy only
  allocates the buffers and scatters the inverse permutation.
  int64 keys and probe positions stay int64. The int32 lanes are the
  build permutation, the rank image and the raw right-row positions:
  right-side rows are int32 positions by the t_pos contract (< 2**31),
  and the generic nf_gather_* takes int32 indices.
Dtypes: int64/int32 keys widened caller-side (uint64 past i64::MAX
rejected, float/bool/text rejected); int32 payloads; int64 pos/chk
accumulators; u8/bool hits. Contiguous caller-owned buffers; inputs
never mutated; outputs freshly allocated. No JIT dep, no benchmark
branches, generic only (no per-query code).
"""

import ctypes as _ct
import os as _os
import threading as _threading
from pathlib import Path as _Path

import numpy as _np


def _fork_root():
    # Same layout defect as Runtime/Planner/_lib/calibrate.py:_fork_root: a
    # fixed parents[4] is the repo root in the checkout and site-packages in the
    # wheel, where this file is vendored to numfast/_ext/Join/_lib/ (one level
    # shallower). The fork root is the nearest ancestor holding full.toml --
    # parents[4] in the checkout, parents[3] in the wheel, where numfast/
    # full.toml is installed alongside the Extensions. Walk the ancestors: a
    # fixed index is right at one vendoring depth and wrong at the other.
    here = _Path(__file__).resolve()
    for p in (*here.parents, _Path.cwd()):
        try:
            if (p / "full.toml").exists():
                return p
        except OSError:
            continue
    return here.parents[4]


_FORK = _fork_root()

# The cargo build tree's target triple is DISCOVERED, never hardcoded.
# "x86_64-pc-windows-gnu" was a Windows-only default: on a Linux host this file
# had no reachable candidate at all, and every candidate it could name pointed
# at a build tree this machine does not have. The directory is the authority;
# which triples are present is the build host's business, not this file's.


def _candidates(name):
    """Every place `name` legitimately lives, best first.

    A source checkout keeps the cargo build tree at
    <fork>/numfast-native/target/<triple>/release/ AND a staged copy at
    <fork>/src/numfast/_native/. A wheel ships ONLY the built binary at
    <fork>/_native/ (setup.py:_vendor_native_binary copies exactly what
    src/numfast/_native/ holds) and no build tree at all, so the previous
    _FORK/"src"/"numfast"/"_native" probe -- the only other candidate --
    resolved in a checkout and nowhere else.

    The order is the STAGED copy first, then the build tree, because that is
    the precedence this file already had and changing it would change which
    binary a checkout loads. native.py:_candidates lists the build tree first
    for the same reason (it only ever had that one).
    """
def _candidates(name):
    """Every place `name` legitimately lives, in THIS file's established order.

    ORDER IS LOAD-BEARING and is unchanged. The STAGED copy comes before the
    build tree here and after it in native.py, because that is the precedence
    each file already had: changing it would change which binary a checkout
    loads. Only the SET widened -- the triples are enumerated instead of named,
    and both the bare and `lib`-prefixed spelling is offered, because cargo
    writes `libnumfast_native.so` on a Unix host and the staged copy is
    whatever an operator copied.

    The names and the triples come from numfast._lib.native_env, imported
    INSIDE this function. This module is imported by the numfast boot while
    numfast/__init__ is still executing and numfast/_lib/__init__ eagerly
    builds Series/Table, so a module-scope import from here would be a cycle.
    The fallback keeps the single hardcoded Windows candidate working, which is
    what this function resolved to before.
    """
    try:
        from numfast._lib.native_env import build_tree_release_dirs, platform_names
        names = platform_names(_Path(name).stem) or (name,)
        out = [str(d / n) for d in build_tree_release_dirs(_FORK) for n in names]
        out += [str(_FORK / "src" / "numfast" / "_native" / n) for n in names]
        out += [str(_FORK / "_native" / n) for n in names]
        if out:
            return tuple(out)
    except Exception:
        pass
    return (str(_FORK / "src" / "numfast" / "_native" / name),
            str(_FORK / "numfast-native" / "target" / "x86_64-pc-windows-gnu"
                / "release" / name),
            str(_FORK / "_native" / name))



def _probe(name):
    """(chosen, probed_paths). Never raises and never truncates: when nothing
    is found it returns the FIRST candidate together with every path probed, so
    the failure can name them."""
    seen, paths = set(), []
    for p in _candidates(name):
        if p in seen:
            continue
        seen.add(p)
        paths.append(p)
        if _os.path.exists(p):
            return p, paths
    return paths[0], paths


def _why_missing(path, name, probed):
    """Named failure text listing the probed paths. The list is added only when
    the DEFAULT was in play: with NUMFAST_NATIVE_DLL set the caller already
    named the file."""
    if not _os.path.exists(path) and probed:
        return ("; %s not found. Probed in order: %s. Fix: build "
                "numfast-native and copy the binary into src/numfast/_native/, "
                "or set NUMFAST_NATIVE_DLL." % (name, "; ".join(probed)))
    return ""


_GNU_DEFAULT, _GNU_PROBED = _probe("numfast_native.dll")


def _resolve_default():
    """Production DLL path: canonical env first, else whichever layout holds
    the binary (checkout build tree, checkout staged copy, packaged _native/)."""
    return _os.environ.get("NUMFAST_NATIVE_DLL") or _GNU_DEFAULT


_DLL_PATH = _resolve_default()

_dll = None
_loaded_path = None
_why = "unprobed"

# Rank-remap switching threshold on the PROBE size n. The evidence is a
# RANGE, not a table (two rounds: S10 and a re-measurement with the shipped
# DLL pinned; production helpers _gather_payload + _where vs np.where;
# identical random rank image/positions; 60% hits; fresh probe arrays per
# rep; seeds 42/7/123; median of 15; ratio np.where/native): np.where wins
# decisively at n=3e5 (0.52-0.59); at n>=1e6 native won on every seed in
# both rounds (1.22-1.95); at n=900k the outcome depends on k and host -
# k=0.1M mixed (0.93-1.48), k>=0.5M native (1.02-1.95), the margin growing
# with the rank image size k (the build's row count, one int32 per entry).
# The (n,k) surface is host-dependent and is documented, not encoded: a k
# gate would lose measured wins (k=0.1M: native wins at n=2e6 in both
# rounds, 1.34-1.95). 900k is a conservative pin, not a sharp optimum;
# below it NumPy keeps the lane (justified fallback). Integer positions
# only, no semantics fork.
_RANK_REMAP_NATIVE_MIN = 900_000

# Cached radix scratch (perm int32 + u64 tmp lanes), reused across builds.
# Thread-local: the returned permutation is a view consumed synchronously
# by the caller, so a buffer must never be shared with another thread.
_SORT_BUF = _threading.local()

#: Guards the lazy load below: `_lib` rebinds several module globals and a
#: second thread must never obtain the CDLL before its argtypes are declared.
#: _DLL_PATH is fixed at import, so after the first load the fast path hits;
#: `_lib_once` publishes `_dll`/`_why` only after the whole configuration is
#: done, and a failed load leaves `_dll` None (the next call retries).
_init_lock = _threading.Lock()


def _lib():
    if _dll is not None and _loaded_path == _DLL_PATH \
            and _why != "unprobed":
        return _dll
    with _init_lock:
        return _lib_once()


def _lib_once():
    global _dll, _loaded_path, _why
    if _dll is not None and _loaded_path == _DLL_PATH \
            and _why != "unprobed":
        return _dll
    try:
        lib = _ct.CDLL(_DLL_PATH)
        b = lib.nf_join_build_i64
        b.argtypes = [_ct.c_void_p, _ct.c_size_t, _ct.c_void_p,
                      _ct.c_void_p, _ct.c_void_p, _ct.c_size_t]
        b.restype = _ct.c_int32
        # The threaded probe is OPTIONAL since S8: the serial nf_bsearch_i64
        # lane serves the same contract when it cannot run.
        p = getattr(lib, "nf_join_probe_i64", None)
        if p is not None:
            p.argtypes = [_ct.c_void_p, _ct.c_void_p, _ct.c_void_p,
                          _ct.c_size_t, _ct.c_void_p, _ct.c_size_t,
                          _ct.c_void_p, _ct.c_void_p, _ct.c_size_t]
            p.restype = _ct.c_int32
        # Materialisation atoms (S8 debt closure). argtypes are declared
        # here because ctypes silently truncates 64-bit buffer addresses to
        # C int without them; absence stays a per-call NAMED error so a
        # forced-absent test can observe the refusal.
        g = getattr(lib, "nf_join_gather_i32", None)
        if g is not None:
            g.argtypes = [_ct.c_void_p, _ct.c_size_t, _ct.c_void_p,
                          _ct.c_size_t, _ct.c_void_p, _ct.c_size_t]
            g.restype = _ct.c_int32
        for nm in ("nf_select_scatter_i64", "nf_select_scatter_i32"):
            fn = getattr(lib, nm, None)
            if fn is not None:
                fn.argtypes = [_ct.c_void_p, _ct.c_void_p,
                               _ct.c_size_t, _ct.c_void_p]
                fn.restype = _ct.c_int64
        for nm in ("nf_where_i64", "nf_where_i32"):
            fn = getattr(lib, nm, None)
            if fn is not None:
                fn.argtypes = [_ct.c_void_p] * 6 + [_ct.c_size_t] \
                    + [_ct.c_void_p] * 2
                fn.restype = _ct.c_int32
        for nm in ("nf_gather_i32", "nf_gather_i64"):
            fn = getattr(lib, nm, None)
            if fn is not None:
                fn.argtypes = [_ct.c_void_p, _ct.c_void_p, _ct.c_size_t,
                               _ct.c_void_p, _ct.c_size_t, _ct.c_void_p,
                               _ct.c_void_p]
                fn.restype = _ct.c_int32
        sp = getattr(lib, "nf_sort_perm_i64", None)
        if sp is not None:
            sp.argtypes = [_ct.c_void_p, _ct.c_size_t, _ct.c_uint8,
                           _ct.c_void_p, _ct.c_void_p, _ct.c_void_p,
                           _ct.c_void_p]
            sp.restype = _ct.c_int32
        _ = lib.nf_join_build_i64  # force Windows lookup now
        _dll, _loaded_path = lib, _DLL_PATH
        _why = "loaded:" + _DLL_PATH
    except (OSError, AttributeError) as e:
        _dll, _loaded_path = None, _DLL_PATH
        _why = "unavailable:%s%s" % (
            e, _why_missing(_DLL_PATH, "numfast_native.dll", _GNU_PROBED))
        raise RuntimeError("join-i64 native backend %s" % _why) from e
    return _dll


def available():
    """True when the Rust int64 build+probe pair is loaded."""
    if _os.environ.get("NUMFAST_NATIVE_DISABLE") == "1":
        return False
    try:
        _lib()
    except (OSError, RuntimeError):
        return False
    return _dll is not None


def why():
    """Backend state string (loaded path or unavailable reason)."""
    if _os.environ.get("NUMFAST_NATIVE_DISABLE") == "1":
        return "disabled-by-env"
    try:
        _lib()
    except (OSError, RuntimeError):
        pass
    return _why


def cap_for(s):
    """Table capacity: pow2, >= 2*s (load <= 0.5)."""
    cap = 1
    while cap < max(2 * int(s), 1):
        cap *= 2
    return cap


def _as_i64_keys(arr, label):
    a = _np.asarray(arr)
    if a.dtype.kind not in "iu":
        raise ValueError(
            f"I64Join {label} needs int keys, got {a.dtype}")
    if a.dtype == _np.dtype(_np.uint64) and bool((a > _np.int64(2 ** 63 - 1)).any()):
        raise ValueError(
            f"I64Join {label} overflows int64 (uint64 past i64::MAX)")
    return _np.ascontiguousarray(a.ravel(), dtype=_np.int64)


def _as_i32_payload(arr, label):
    a = _np.asarray(arr)
    if a.dtype.kind not in "iu":
        raise ValueError(
            f"I64Join {label} needs int payload, got {a.dtype}")
    v = _np.ascontiguousarray(a.ravel(), dtype=_np.int64)
    if bool(((v < -2 ** 31) | (v > 2 ** 31 - 1)).any()):
        raise ValueError(
            f"I64Join {label} overflows int32")
    return _np.ascontiguousarray(v, dtype=_np.int32)


def _gather(dtype, values, idx):
    """Rust positional gather: out = values[idx] (idx int32, all-valid)."""
    lib = _lib()
    values = _np.ascontiguousarray(values)
    idx = _np.ascontiguousarray(idx, dtype=_np.int32)
    n = int(idx.size)
    out = _np.empty(n, dtype=dtype)
    if n == 0:
        return out
    lane = {_np.dtype(_np.int32): "i32", _np.dtype(_np.int64): "i64"}.get(
        values.dtype)
    if lane is None:
        raise ValueError(f"join-i64 native: no gather lane for {values.dtype}")
    vv = _ones_u8(values.size)
    # out_valid is an OUTPUT lane: a fresh writable buffer, never the shared
    # read-only all-ones view (the kernel writes one byte per row).
    ov = _np.ones(n, dtype=_np.uint8)
    fn = _need_symbol(lib, "nf_gather_" + lane)
    rc = int(fn(values.ctypes.data, vv.ctypes.data, values.size,
                idx.ctypes.data, n, out.ctypes.data, ov.ctypes.data))
    if rc != 0:
        raise RuntimeError(f"nf_gather_{lane} rc={rc}")
    return out


def _sort_perm(keys):
    """Stable ascending permutation of int64 keys: Rust radix sort.

    nf_sort_perm_i64 is a stable LSD radix (same order as
    np.argsort(kind="stable")), returning int32 positions. Monotonic input
    is short-circuited without a DLL call: np.argsort's run detection beats
    the radix 16x there (3.9 vs 67.8 ms at n=1e6 sorted), and no sort is
    needed at all. Scratch buffers are cached per lane and reused; the
    returned permutation is a view into that cache, consumed synchronously
    by the caller (gathers + inverse scatter) before any other sort call.
    """
    keys = _np.ascontiguousarray(keys, dtype=_np.int64)
    n = int(keys.size)
    if n == 0:
        return _np.zeros(0, dtype=_np.int32)
    if n > 1:
        if bool(_np.all(keys[1:] >= keys[:-1])):
            return _np.arange(n, dtype=_np.int32)
        if bool(_np.all(keys[1:] < keys[:-1])):
            # strictly decreasing: unique keys, so reversal is the exact
            # stable ascending order.
            return _np.arange(n - 1, -1, -1, dtype=_np.int32)
    lib = _lib()
    e = getattr(_SORT_BUF, "i64", None)
    if e is None or e["cap"] < n:
        e = {"cap": n,
             "perm": _np.empty(n, dtype=_np.int32),
             "tmp0": _np.empty(n, dtype=_np.uint64),
             "tmp1": _np.empty(n, dtype=_np.uint64),
             "tmp_p": _np.empty(n, dtype=_np.int32)}
        _SORT_BUF.i64 = e
    fn = _need_symbol(lib, "nf_sort_perm_i64")
    rc = int(fn(keys.ctypes.data, n, 0, e["perm"].ctypes.data,
                e["tmp0"].ctypes.data, e["tmp1"].ctypes.data,
                e["tmp_p"].ctypes.data))
    if rc != 0:
        raise RuntimeError(f"nf_sort_perm_i64 rc={rc}")
    return e["perm"][:n]


class NativeJoinBuildI64:
    """Resident right side: Rust hash table + sorted-order images.

    t_keys (int64) / t_pos (int32) / t_occ (u8) lanes + cap: native
    table. u (int64 sorted keys) + pu (int32 aligned payloads) +
    rank (int32 right-pos -> sorted-pos) + k: shared sorted images
    (native probe maps raw right-pos through rank, so probe output
    indexes the sorted-unique order on every path; the serial
    nf_bsearch_i64 lane reads u directly).
    """

    def __init__(self, right_keys, right_v2):
        lib = _lib()
        rk = _as_i64_keys(right_keys, "build keys")
        rv = _as_i32_payload(right_v2, "build payload")
        if rk.size != rv.size:
            raise ValueError(
                f"I64Join build keys/payload {rk.size}!={rv.size}")
        s = int(rk.size)
        cap = cap_for(s)
        self.t_keys = _np.zeros(cap, dtype=_np.int64)
        self.t_pos = _np.zeros(cap, dtype=_np.int32)
        self.t_occ = _np.zeros(cap, dtype=_np.uint8)
        try:
            build_fn = lib.nf_join_build_i64
        except (AttributeError, OSError) as e:
            raise RuntimeError(
                "join-i64 native: required symbol nf_join_build_i64 is "
                f"unavailable ({e})") from None
        rc = build_fn(
            rk.ctypes.data, s, self.t_keys.ctypes.data,
            self.t_pos.ctypes.data, self.t_occ.ctypes.data, cap)
        if rc == -2:
            raise ValueError("I64Join build keys not unique: dupes collapse")
        if rc != 0:
            raise RuntimeError(f"nf_join_build_i64 rc={rc}")
        # Sorted images. The PERMUTATION is the shared Rust radix argsort
        # (nf_sort_perm_i64) with a monotonic fast path: on IDENTICAL random
        # int64 keys the full build is 1.10-1.30x faster than with
        # np.argsort (n=1e5: 17.4 vs 19.1 ms; 3e5: 53.7 vs 64.5; 1e6: 182.6
        # vs 238.2), while np.argsort only wins on already-sorted input
        # (0.55x) - and there _sort_perm returns the identity in O(n)
        # without sorting at all. Everything around it is Rust too:
        # positional gathers for the key/payload images (nf_gather_i64/i32)
        # and the int32-rank probe remap (nf_join_gather_i32 +
        # nf_where_i32). NumPy only allocates the buffers and scatters the
        # inverse permutation.
        order = _sort_perm(rk)
        self.u = _gather(_np.int64, rk, order)
        self.pu = _gather(_np.int32, rv, order)
        self.rank = _np.empty(s, dtype=_np.int32)
        self.rank[order] = _np.arange(s, dtype=_np.int32)
        self.cap = cap
        self.k = s
        self._join_backend = "native-i64"


def build(right_keys, right_v2):
    """Build the resident right side on the native lane (S8: no NumPy lane).

    A missing DLL/symbol raises the NAMED RuntimeError from `_lib()`; the
    caller never gets a silent NumPy build.
    """
    rk = _as_i64_keys(right_keys, "build keys")
    rv = _as_i32_payload(right_v2, "build payload")
    if rk.size != rv.size:
        raise ValueError(
            f"I64Join build keys/payload {rk.size}!={rv.size}")
    if not available():
        raise RuntimeError(
            "join-i64 native backend unavailable (%s)" % why())
    return NativeJoinBuildI64(rk, rv)


def _bsearch_sorted(build_obj, xk):
    """Serial nf_bsearch_i64 probe over the sorted-unique build keys."""
    lib = _lib()
    n = int(xk.size)
    if n == 0:
        return (_np.zeros(0, dtype=_np.int64),
                _np.zeros(0, dtype=bool))
    out = _np.full(n, -1, dtype=_np.int32)
    valid = _np.ones(n, dtype=_np.uint8)
    try:
        fn = getattr(lib, "nf_bsearch_i64")
    except (AttributeError, OSError) as e:
        raise RuntimeError(
            f"join-i64 native: required symbol nf_bsearch_i64 is unavailable ({e})"
        ) from None
    fn.argtypes = [_ct.c_void_p, _ct.c_size_t, _ct.c_void_p,
                   _ct.c_void_p, _ct.c_size_t, _ct.c_void_p]
    fn.restype = _ct.c_int32
    rc = int(fn(build_obj.u.ctypes.data, int(build_obj.k), xk.ctypes.data,
                valid.ctypes.data, n, out.ctypes.data))
    if rc != 0:
        raise RuntimeError(f"nf_bsearch_i64 rc={rc}")
    hit = out >= 0
    return (_np.ascontiguousarray(out.astype(_np.int64)),
            _np.ascontiguousarray(hit))


def _probe_sorted(build_obj, x_keys, threads=16):
    """Probe -> (pos_sorted int64, hit bool) on every path."""
    xk = _as_i64_keys(x_keys, "probe keys")
    n = int(xk.size)
    k = int(build_obj.k)
    if n == 0:
        return (_np.zeros(0, dtype=_np.int64),
                _np.zeros(0, dtype=bool))
    if k == 0:
        # No build rows: every probe row misses. The public join short-circuits
        # an empty build, but the Extension lane must still be defined (and the
        # rank image is empty, so it must not be indexed).
        return (_np.full(n, -1, dtype=_np.int64),
                _np.zeros(n, dtype=bool))
    if getattr(build_obj, "_join_backend", None) == "native-i64":
        lib = _lib()
        fn = getattr(lib, "nf_join_probe_i64", None)
        if fn is None:
            # The threaded probe cannot run: serial binary-search lane.
            return _bsearch_sorted(build_obj, xk)
        pos_raw = _np.zeros(n, dtype=_np.int64)
        hit8 = _np.zeros(n, dtype=_np.uint8)
        rc = fn(
            build_obj.t_keys.ctypes.data, build_obj.t_pos.ctypes.data,
            build_obj.t_occ.ctypes.data, build_obj.cap, xk.ctypes.data, n,
            pos_raw.ctypes.data, hit8.ctypes.data, int(threads))
        if rc != 0:
            raise RuntimeError(f"nf_join_probe_i64 rc={rc}")
        hit = _np.ascontiguousarray(hit8.astype(bool))
        # Rank remap. Native from the measured crossover (production helpers
        # _gather_payload + _where vs np.where, identical inputs, seeds
        # 42/7/123): np.where wins at n=3e5 (0.52-0.59); at n>=1e6 native won
        # in both rounds (1.22-1.95); at n=900k the outcome depends on k and
        # host (0.93-1.48 at k=0.1M, 1.02-1.95 for k>=0.5M). The (n,k)
        # surface is host-dependent and is documented, not encoded (see
        # _RANK_REMAP_NATIVE_MIN). Below the threshold NumPy keeps the lane
        # (justified fallback).
        if n >= _RANK_REMAP_NATIVE_MIN:
            # Misses carry pos 0, always in range: take the sorted position
            # for every raw right-row pos with the Rust int64-position
            # gather, then select -1 on a miss with nf_where_i32. NumPy only
            # allocates the outputs and widens the final positions.
            pos = _where(_gather_payload(build_obj.rank, pos_raw, threads),
                         hit8, _np.full(n, -1, dtype=_np.int32)).astype(_np.int64)
        else:
            pos = _np.where(hit, build_obj.rank[pos_raw], -1).astype(_np.int64)
        return (_np.ascontiguousarray(pos),
                _np.ascontiguousarray(hit))
    raise RuntimeError(
        "join-i64 native: a foreign build object cannot be served; the "
        "NumPy i64 lane was removed in S8 (rebuild with join_build_i64)")


def lookup_positions(build_obj, x_keys, threads=16):
    """ir_lookup contract: (positions int64, hit bool, k)."""
    pos, hit = _probe_sorted(build_obj, x_keys, threads)
    return pos, hit, int(build_obj.k)


def _need_symbol(lib, name):
    """Required materialisation symbol or a NAMED refusal (never a fallback)."""
    fn = getattr(lib, name, None)
    if fn is None:
        raise RuntimeError(
            f"join-i64 native: required symbol {name} is unavailable")
    return fn


def _hit_u8(hit):
    """bool hit mask -> contiguous u8 lane (a cast, not a selection)."""
    return _np.ascontiguousarray(
        _np.asarray(hit, dtype=bool).ravel(), dtype=_np.uint8)


def _ones_u8(n):
    return _np.ones(int(n), dtype=_np.uint8)


def _select(src, mask8):
    """Rust compaction: out[:m] = src[mask != 0], order preserved.

    nf_select_scatter_* owns the selection; `out` is only allocated here.
    """
    lib = _lib()
    src = _np.ascontiguousarray(src)
    n = int(src.size)
    out = _np.empty(n, dtype=src.dtype)
    if n == 0:
        return out, 0
    lane = {_np.dtype(_np.int32): "i32", _np.dtype(_np.int64): "i64"}.get(
        src.dtype)
    if lane is None:
        raise ValueError(
            f"join-i64 native: no select lane for {src.dtype}")
    fn = _need_symbol(lib, "nf_select_scatter_" + lane)
    m = int(fn(src.ctypes.data, mask8.ctypes.data, n, out.ctypes.data))
    if m < 0:
        raise RuntimeError(f"nf_select_scatter_{lane} rc={m}")
    return out, m


def _gather_payload(payload, pos, threads=16):
    """Rust positional gather: out = payload[pos], int64 positions kept.

    nf_join_gather_i32 takes i64 positions natively, so no int32 narrowing of
    the position lane happens anywhere.
    """
    lib = _lib()
    payload = _np.ascontiguousarray(payload, dtype=_np.int32)
    pos = _np.ascontiguousarray(pos, dtype=_np.int64)
    m = int(pos.size)
    out = _np.empty(m, dtype=_np.int32)
    if m == 0:
        return out
    fn = _need_symbol(lib, "nf_join_gather_i32")
    rc = int(fn(payload.ctypes.data, int(payload.size), pos.ctypes.data, m,
                out.ctypes.data, int(threads)))
    if rc != 0:
        raise RuntimeError(f"nf_join_gather_i32 rc={rc}")
    return out


def _where(t, mask8, f):
    """Rust elementwise select: mask != 0 ? t : f (mask always valid here)."""
    lib = _lib()
    t = _np.ascontiguousarray(t)
    f = _np.ascontiguousarray(f, dtype=t.dtype)
    n = int(t.size)
    out = _np.empty(n, dtype=t.dtype)
    if n == 0:
        return out
    lane = {_np.dtype(_np.int32): "i32", _np.dtype(_np.int64): "i64"}.get(
        t.dtype)
    if lane is None:
        raise ValueError(f"join-i64 native: no where lane for {t.dtype}")
    if f.size != n:
        raise ValueError(
            f"join-i64 native: where operands {t.size}!={f.size}")
    fn = _need_symbol(lib, "nf_where_" + lane)
    ones = _ones_u8(n)
    rc = int(fn(mask8.ctypes.data, ones.ctypes.data,
                t.ctypes.data, ones.ctypes.data,
                f.ctypes.data, ones.ctypes.data, n,
                out.ctypes.data, None))
    if rc != 0:
        raise RuntimeError(f"nf_where_{lane} rc={rc}")
    return out


def join_inner(x_keys, x_v1, build_obj, threads=16):
    """INNER join, probe-order compacted (keys int64, v1, v2 int32).

    Every selection is Rust (select_scatter + join gather); NumPy only
    allocates the output buffers.
    """
    xv = _as_i32_payload(x_v1, "probe v1")
    xk = _as_i64_keys(x_keys, "probe keys")
    if xv.size != xk.size:
        raise ValueError(
            f"I64Join probe keys/v1 {xk.size}!={xv.size}")
    pos, hit = _probe_sorted(build_obj, xk, threads)
    hit8 = _hit_u8(hit)
    pos_kept, mp = _select(pos, hit8)
    v2hits = _gather_payload(build_obj.pu, pos_kept[:mp], threads)
    ok, mk = _select(xk, hit8)
    o1, m1 = _select(xv, hit8)
    assert mp == mk == m1, (mp, mk, m1)  # one mask, one row count
    return ok[:mk], o1[:m1], v2hits


def join_left(x_keys, x_v1, build_obj, threads=16):
    """LEFT join: full (keys, v1, v2, valid); miss -> v2=0, valid=0.

    The effective position (`hit ? pos : 0`) and the miss zeroing are Rust
    nf_where_* calls; the payload take is the Rust int64-position gather.
    """
    xv = _as_i32_payload(x_v1, "probe v1")
    xk = _as_i64_keys(x_keys, "probe keys")
    if xv.size != xk.size:
        raise ValueError(
            f"I64Join probe keys/v1 {xk.size}!={xv.size}")
    pos, hit = _probe_sorted(build_obj, xk, threads)
    hit8 = _hit_u8(hit)
    n = int(xk.size)
    if int(build_obj.k) == 0:
        # no build rows: nothing to gather, every probe row misses
        return (xk, xv, _np.zeros(n, dtype=_np.int32),
                _np.zeros(n, dtype=bool))
    safe = _where(pos, hit8, _np.zeros(n, dtype=_np.int64))
    v2g = _gather_payload(build_obj.pu, safe, threads)
    o2 = _where(v2g, hit8, _np.zeros(n, dtype=_np.int32))
    return (xk, xv, o2, _np.ascontiguousarray(hit))


def chk_inner(o1, o2):
    """Exact chk: sum(v1)+sum(v2) int64 accumulators."""
    a = _np.asarray(o1)
    b = _np.asarray(o2)
    return int(a.astype(_np.int64).sum()) if a.size else 0, \
        int(b.astype(_np.int64).sum()) if b.size else 0


def chk_left(o1, o2, valid):
    """Exact chk for LEFT (v2 summed over valid rows only)."""
    a = _np.asarray(o1)
    b = _np.asarray(o2)
    v = _np.asarray(valid, dtype=bool)
    return int(a.astype(_np.int64).sum()) if a.size else 0, \
        int(b[v].astype(_np.int64).sum()) if bool(v.any()) else 0
