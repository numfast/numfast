# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""Join native production: Rust hash build+probe/gather/fused, no NumPy lane.

- Rust (production DLL numfast_native.dll, capability-probed symbols):
  nf_join_build (right keys -> open-addressing table, unique-checked)
  + nf_join_probe (left keys -> pos int64 + hit u8, MT, input order)
  + nf_join_gather_i32 (M2 positional take, MT)
  + nf_join_fused_inner_i32 / nf_join_fused_left_i32 (M3, primary)
  + the serial lane nf_bsearch_i32 (sorted-unique probe) when the threaded
  kernels cannot run, with nf_unique_inverse_i32 for the sorted image.
- Dispatch (production prod_build/prod_inner/prod_left):
  build is native only; probe is fused (primary) -> probe+gather -> serial
  binary search. A missing symbol is a NAMED error: S8 removed the NumPy
  join fallback entirely.
- Dtypes: int32 keys/payloads, int64 pos/chk accumulators, u8/bool hits.
"""

import ctypes as _ct
import os as _os
import threading as _threading
import time as _time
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
    <fork>/numfast-native/target/<triple>/release/. A wheel ships ONLY the
    built binary at <fork>/_native/ (setup.py:_vendor_native_binary copies
    exactly what src/numfast/_native/ holds) and no build tree at all, so this
    file's single fixed layout missed the library in the installed package.
    All three layouts are probed and the probe list is reported on failure
    rather than swallowed. native_i64.py:_candidates lists the same three in a
    different order -- the precedence each file already had, so that neither
    changes which binary a checkout loads.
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
    """Named failure text listing the probed paths.

    The list is added only when the DEFAULT was in play: with
    NUMFAST_NATIVE_DLL set the caller already named the file, and listing the
    defaults next to it would point at the wrong thing.
    """
    if not _os.path.exists(path) and probed:
        return ("; %s not found. Probed in order: %s. Fix: build "
                "numfast-native and copy the binary into src/numfast/_native/, "
                "or set NUMFAST_NATIVE_DLL." % (name, "; ".join(probed)))
    return ""


_PROD_DLL_DEFAULT, _PROD_DLL_PROBED = _probe("numfast_native.dll")
#: The M3 DLL is a checkout-only artefact: nothing in src/numfast/_native/ holds
#: it, so no wheel carries it and this stays unresolved there by packaging, not
#: by path. Kept a module constant; it is not what _lib() loads.
_M3_DLL_DEFAULT, _M3_DLL_PROBED = _probe("numfast_native_join_m3.dll")


def _resolve_default():
    """Production DLL path: canonical env first, legacy test-DLL envs kept
    for bench BEFORE/AFTER scripts (capability probe decides, not name)."""
    return (_os.environ.get("NUMFAST_NATIVE_DLL")
            or _os.environ.get("NUMFAST_JOIN_M3_DLL")
            or _os.environ.get("NUMFAST_JOIN_M1_DLL")
            or _PROD_DLL_DEFAULT)


_DLL_DEFAULT = _PROD_DLL_DEFAULT
_DLL_PATH = _resolve_default()
_M3_DLL_PATH = _os.environ.get("NUMFAST_JOIN_M3_DLL", _M3_DLL_DEFAULT)

_dll = None
_loaded_path = None
_why = "unprobed"
_gather_ok = None
_fused_ok = None

#: Guards the lazy load below: `_lib` rebinds several module globals and a
#: second thread must never obtain the CDLL before its argtypes are declared.
#: _DLL_PATH is fixed at import, so after the first load the fast path hits;
#: it is safe because `_lib_once` publishes `_dll`/`_why` LAST, after every
#: derived capability memo, and a failed load leaves `_dll` None (retry).
_init_lock = _threading.Lock()


def _lib():
    if _dll is not None and _loaded_path == _DLL_PATH \
            and _why != "unprobed":
        return _dll
    with _init_lock:
        return _lib_once()


def _lib_once():
    global _dll, _loaded_path, _why, _gather_ok, _fused_ok
    if _dll is not None and _loaded_path == _DLL_PATH \
            and _why != "unprobed":
        return _dll
    _gather_ok, _fused_ok = None, None
    try:
        lib = _ct.CDLL(_DLL_PATH)
        b = lib.nf_join_build
        b.argtypes = [_ct.c_void_p, _ct.c_size_t, _ct.c_void_p,
                      _ct.c_void_p, _ct.c_void_p, _ct.c_size_t]
        b.restype = _ct.c_int32
        # The threaded probe is OPTIONAL since S8: when it cannot run the
        # serial binary-search lane serves the same contract. The build is
        # required on every lane.
        p = getattr(lib, "nf_join_probe", None)
        if p is not None:
            p.argtypes = [_ct.c_void_p, _ct.c_void_p, _ct.c_void_p,
                          _ct.c_size_t, _ct.c_void_p, _ct.c_size_t,
                          _ct.c_void_p, _ct.c_void_p, _ct.c_size_t]
            p.restype = _ct.c_int32
        # Experimental sharded build (owner policy 2026-12-10): declare the
        # signature when the loaded binary exports it. Without argtypes ctypes
        # truncates 64-bit buffer addresses to C int - silently in
        # [2^31, 2^32) (wild pointer writes), with ArgumentError above.
        _sh = getattr(lib, "nf_join_build_sharded", None)
        if _sh is not None:
            _sh.argtypes = [_ct.c_void_p, _ct.c_size_t, _ct.c_void_p,
                            _ct.c_void_p, _ct.c_void_p, _ct.c_size_t,
                            _ct.c_size_t, _ct.c_void_p]
            _sh.restype = _ct.c_int32
        _ = lib.nf_join_build  # force Windows lookup now, not mid-query
    except (OSError, AttributeError) as e:
        _dll, _loaded_path = None, _DLL_PATH
        _why = "unavailable:%s%s" % (
            e, _why_missing(_DLL_PATH, "numfast_native.dll", _PROD_DLL_PROBED))
        raise RuntimeError("join native backend %s" % _why) from e
    try:
        g = lib.nf_join_gather_i32
    except AttributeError:
        g = None
    if g is not None:
        try:
            g.argtypes = [_ct.c_void_p, _ct.c_size_t, _ct.c_void_p,
                          _ct.c_size_t, _ct.c_void_p, _ct.c_size_t]
            g.restype = _ct.c_int32
            _ = lib.nf_join_gather_i32
            _gather_ok = True
        except (OSError, AttributeError, ValueError):
            _gather_ok = False
    else:
        _gather_ok = False
    try:
        fi = lib.nf_join_fused_inner_i32
        fl = lib.nf_join_fused_left_i32
    except AttributeError:
        fi, fl = None, None
    if fi is not None and fl is not None:
        try:
            fi.argtypes = [_ct.c_void_p, _ct.c_void_p, _ct.c_void_p,
                           _ct.c_size_t, _ct.c_void_p, _ct.c_void_p,
                           _ct.c_void_p, _ct.c_size_t, _ct.c_size_t,
                           _ct.c_void_p, _ct.c_void_p, _ct.c_void_p,
                           _ct.c_size_t]
            fi.restype = _ct.c_int64
            fl.argtypes = [_ct.c_void_p, _ct.c_void_p, _ct.c_void_p,
                           _ct.c_size_t, _ct.c_void_p, _ct.c_void_p,
                           _ct.c_void_p, _ct.c_size_t, _ct.c_size_t,
                           _ct.c_void_p, _ct.c_void_p, _ct.c_void_p,
                           _ct.c_void_p, _ct.c_size_t]
            fl.restype = _ct.c_int32
            _ = lib.nf_join_fused_inner_i32
            _fused_ok = True
        except (OSError, AttributeError, ValueError):
            _fused_ok = False
    else:
        _fused_ok = False
    # Publish LAST: the unlocked fast path in `_lib` keys on `_dll`/`_why`, so
    # a half-initialized backend must never be visible (a caller could
    # otherwise observe `_gather_ok`/`_fused_ok` still None and take a slower
    # fallback lane for a capability that is in fact available).
    _dll, _loaded_path = lib, _DLL_PATH
    _why = "loaded:" + _DLL_PATH
    return _dll


def available():
    """True when Rust build+probe backend is loaded (env-aware).

    NUMFAST_NATIVE_DISABLE=1 or missing DLL/symbols -> False: caller
    runs the proven NumPy path (correctness holds, speed drops).
    """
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


def gather_available():
    """True when native positional gather is present (M2 lane)."""
    if not available():
        return False
    return bool(_gather_ok)


def fused_available():
    """True when fused inner+left pair is present (M3 primary lane)."""
    if not available():
        return False
    return bool(_fused_ok)


def cap_for(s):
    """Table capacity: pow2, >= 2*s (load <= 0.5)."""
    cap = 1
    while cap < max(2 * int(s), 1):
        cap *= 2
    return cap


# ---------------- serial binary-search lane (S8 slice 6) ----------------
# The threaded probe/fused kernels cannot run everywhere (they trap on
# wasm32). This lane sorts the build keys once with the Rust radix unique
# and probes them with nf_bsearch_i32; the payload take stays the Rust
# nf_join_gather_i32. A missing symbol is a NAMED error -- there is no
# NumPy join fallback any more.


def _sym(lib, name):
    """One symbol from the DLL, or a NAMED RuntimeError when it is absent."""
    try:
        return getattr(lib, name)
    except (AttributeError, OSError) as e:
        raise RuntimeError(
            "join native: required symbol %s is unavailable (%s)" % (name, e)
        ) from None


def _require_native():
    """The loaded DLL, or a NAMED RuntimeError (never a NumPy lane)."""
    if not available():
        raise RuntimeError("join native backend unavailable (%s)" % why())
    return _lib()


def _sorted_images(build):
    """(ascending build keys, payload aligned to that order), once per build.

    The native build already enforces the unique contract, so
    nf_unique_inverse_i32 returns exactly k keys and a sort permutation;
    gathering the payload through that permutation is exact. Cached on the
    build object for repeated serial probes.
    """
    got = getattr(build, "_sorted_images", None)
    if got is not None:
        return got
    lib = _require_native()
    rk = _np.ascontiguousarray(build.rk, dtype=_np.int32)
    s = int(rk.size)
    uniq = _np.empty(max(s, 1), dtype=_np.int32)
    inv = _np.empty(max(s, 1), dtype=_np.int32)
    perm = _np.empty(max(s, 1), dtype=_np.int32)
    t0 = _np.empty(max(s, 1), dtype=_np.uint32)
    t1 = _np.empty(max(s, 1), dtype=_np.uint32)
    tp = _np.empty(max(s, 1), dtype=_np.int32)
    un = _sym(lib, "nf_unique_inverse_i32")
    un.argtypes = [_ct.c_void_p, _ct.c_size_t] + [_ct.c_void_p] * 6
    un.restype = _ct.c_int64
    ng = int(un(rk.ctypes.data, s, uniq.ctypes.data, inv.ctypes.data,
                perm.ctypes.data, t0.ctypes.data, t1.ctypes.data,
                tp.ctypes.data))
    if ng != s:
        raise RuntimeError(
            "join: sorted image disagrees with the unique build (%d != %d)"
            % (ng, s))
    pu = _np.zeros(max(s, 1), dtype=_np.int32)
    if s:
        # `perm[r]` is the row at sorted rank r (unique_inverse's sort
        # permutation), so gathering the payload through it aligns the
        # payload with `uniq` -- the inverse maps the other way and would
        # index the payload by a rank.
        perm64 = _np.ascontiguousarray(perm, dtype=_np.int64)
        g = _sym(lib, "nf_join_gather_i32")
        g.argtypes = [_ct.c_void_p, _ct.c_size_t, _ct.c_void_p,
                      _ct.c_size_t, _ct.c_void_p, _ct.c_size_t]
        g.restype = _ct.c_int32
        rc = int(g(build.pu.ctypes.data, int(build.pu.size),
                   perm64.ctypes.data, s, pu.ctypes.data, 1))
        if rc != 0:
            raise RuntimeError(f"nf_join_gather_i32 rc={rc}")
    got = (_np.ascontiguousarray(uniq[:s]), _np.ascontiguousarray(pu[:s]))
    build._sorted_images = got
    return got


def _bsearch_positions(sorted_keys, xk):
    """int32 positions of `xk` in ascending `sorted_keys` (-1 = miss)."""
    lib = _require_native()
    n = int(xk.size)
    out = _np.full(n, -1, dtype=_np.int32)
    if n == 0:
        return out
    valid = _np.ones(n, dtype=_np.uint8)
    fn = _sym(lib, "nf_bsearch_i32")
    fn.argtypes = [_ct.c_void_p, _ct.c_size_t, _ct.c_void_p,
                   _ct.c_void_p, _ct.c_size_t, _ct.c_void_p]
    fn.restype = _ct.c_int32
    rc = int(fn(sorted_keys.ctypes.data, int(sorted_keys.size),
                xk.ctypes.data, valid.ctypes.data, n, out.ctypes.data))
    if rc != 0:
        raise RuntimeError(f"nf_bsearch_i32 rc={rc}")
    return out


def _gather_payload(pu, pos32, threads):
    """payload[pos] through nf_join_gather_i32 (pos widened to int64)."""
    if pos32.size == 0:
        return _np.zeros(0, dtype=_np.int32)
    g = _sym(_require_native(), "nf_join_gather_i32")
    g.argtypes = [_ct.c_void_p, _ct.c_size_t, _ct.c_void_p,
                  _ct.c_size_t, _ct.c_void_p, _ct.c_size_t]
    g.restype = _ct.c_int32
    pos = _np.ascontiguousarray(pos32, dtype=_np.int64)
    out = _np.zeros(int(pos.size), dtype=_np.int32)
    rc = int(g(pu.ctypes.data, int(pu.size), pos.ctypes.data,
               int(pos.size), out.ctypes.data, int(threads)))
    if rc != 0:
        raise RuntimeError(f"nf_join_gather_i32 rc={rc}")
    return out


def bsearch_inner(x_keys, x_v1, build, threads=16):
    """INNER on the serial lane: Rust bsearch probe + Rust payload gather."""
    t = {"build": 0.0, "probe": 0.0, "gather": 0.0, "materialize": 0.0,
         "e2e": 0.0}
    s0 = _time.perf_counter()
    xv = _np.ascontiguousarray(_np.asarray(x_v1).ravel(), dtype=_np.int32)
    xk = _np.ascontiguousarray(_np.asarray(x_keys).ravel(), dtype=_np.int32)
    if xv.size != xk.size:
        raise ValueError(
            f"NativeJoin probe keys/v1 {xk.size}!={xv.size}")
    u, pu = _sorted_images(build)
    s = _time.perf_counter()
    pos = _bsearch_positions(u, xk)
    t["probe"] = (_time.perf_counter() - s) * 1000
    hit = pos >= 0
    s = _time.perf_counter()
    o2 = _gather_payload(pu, pos[hit], threads)
    t["gather"] = (_time.perf_counter() - s) * 1000
    s = _time.perf_counter()
    ok = _np.ascontiguousarray(xk[hit])
    o1 = _np.ascontiguousarray(xv[hit])
    o2 = _np.ascontiguousarray(o2)
    t["materialize"] = (_time.perf_counter() - s) * 1000
    t["e2e"] = (_time.perf_counter() - s0) * 1000
    return (ok, o1, o2), t


def bsearch_left(x_keys, x_v1, build, threads=16):
    """LEFT on the serial lane: full rows + valid sidecar (miss -> 0/false)."""
    t = {"build": 0.0, "probe": 0.0, "gather": 0.0, "materialize": 0.0,
         "e2e": 0.0}
    s0 = _time.perf_counter()
    xv = _np.ascontiguousarray(_np.asarray(x_v1).ravel(), dtype=_np.int32)
    xk = _np.ascontiguousarray(_np.asarray(x_keys).ravel(), dtype=_np.int32)
    if xv.size != xk.size:
        raise ValueError(
            f"NativeJoin probe keys/v1 {xk.size}!={xv.size}")
    u, pu = _sorted_images(build)
    s = _time.perf_counter()
    pos = _bsearch_positions(u, xk)
    t["probe"] = (_time.perf_counter() - s) * 1000
    hit = pos >= 0
    s = _time.perf_counter()
    v2g = _gather_payload(pu, _np.where(hit, pos, 0), threads)
    t["gather"] = (_time.perf_counter() - s) * 1000
    s = _time.perf_counter()
    o2 = _np.where(hit, v2g, _np.int32(0))
    valid = _np.ascontiguousarray(hit)
    t["materialize"] = (_time.perf_counter() - s) * 1000
    t["e2e"] = (_time.perf_counter() - s0) * 1000
    return (xk, xv, _np.ascontiguousarray(o2), valid), t


class NativeJoinBuild:
    """Resident right side: Rust hash table (keys/pos/occ lanes)."""

    def __init__(self, right_keys, right_v2):
        lib = _require_native()
        rk = _np.ascontiguousarray(_np.asarray(right_keys).ravel(),
                                   dtype=_np.int32)
        rv = _np.ascontiguousarray(_np.asarray(right_v2).ravel(),
                                   dtype=_np.int32)
        if rk.size != rv.size:
            raise ValueError(
                f"NativeJoin build keys/payload {rk.size}!={rv.size}")
        s = int(rk.size)
        cap = cap_for(s)
        self.rk = rk  # resident right keys: the serial lane sorts them once
        self._sorted_images = None
        # The native build unconditionally clears `occ` and writes keys/pos
        # only into empty slots, so untouched lanes are never read. Avoid
        # zero-filling three full tables before that build (this matters on
        # the duplicate-key rejection path, where the build aborts early).
        self.t_keys = _np.empty(cap, dtype=_np.int32)
        self.t_pos = _np.empty(cap, dtype=_np.int32)
        self.t_occ = _np.empty(cap, dtype=_np.uint8)
        self.pu = _np.ascontiguousarray(rv)
        self.cap = cap
        self.k = s
        self.build_lane = "serial"
        self.build_fallback_reason = None
        t = _sharded_plan(s, cap, lib)
        if t:
            try:
                rc = lib.nf_join_build_sharded(
                    rk.ctypes.data, s, self.t_keys.ctypes.data,
                    self.t_pos.ctypes.data, self.t_occ.ctypes.data, cap, t, None)
            except Exception as e:  # noqa: BLE001 - any failure -> full serial retry
                self.build_fallback_reason = f"{type(e).__name__}: {e}"
                rc = -1
            if rc == 0:
                self.build_lane = f"sharded_t{t}"
            else:
                self.build_fallback_reason = self.build_fallback_reason or f"rc={rc}"
                # No partial result is kept: the serial build below
                # rewrites the table from scratch (it zeroes occ itself).
                self.t_keys[:] = 0
                self.t_pos[:] = 0
                self.t_occ[:] = 0
        if self.build_lane == "serial":
            rc = _sym(lib, "nf_join_build")(
                rk.ctypes.data, s, self.t_keys.ctypes.data,
                self.t_pos.ctypes.data, self.t_occ.ctypes.data, cap)
        if rc == -2:
            raise ValueError("NativeJoin build keys not unique: "
                             "dupes collapse")
        if rc != 0:
            raise RuntimeError(f"nf_join_build rc={rc}")


#: Sharded build selection (owner policy 2026-12-10: automatic for large tables; int32 lane only - NativeJoinBuildI64 does not use it): engage
#: only for large tables and >= 2 threads, and only when the loaded binary
#: exports the experimental symbol and T divides cap. Any failure falls
#: back to the serial build with no partial state.
SHARDED_MIN_KEYS = 1_000_000
SHARDED_MAX_THREADS = 16


def _thread_budget():
    import os
    try:
        return max(1, min(SHARDED_MAX_THREADS, int(os.environ.get("NUMFAST_THREADS", "1"))))
    except (TypeError, ValueError):
        return 1


def _sharded_plan(s, cap, lib):
    """Thread count for the sharded build, or 0 for the serial path.

    Owner policy 2026-12-10: automatic for LARGE tables only -
    s >= 1M, NUMFAST_THREADS >= 2, the loaded DLL exports the symbol,
    and T divides cap. Small tables and T1 stay serial; JOIN_GEOM or
    any failure falls back to a full serial retry (see __init__).
    """
    if s < SHARDED_MIN_KEYS:
        return 0
    if not hasattr(lib, "nf_join_build_sharded"):
        return 0
    t = _thread_budget()
    if t < 2 or cap % t != 0:
        return 0
    return t


def build_timed(right_keys, right_v2):
    s = _time.perf_counter()
    b = NativeJoinBuild(right_keys, right_v2)
    return b, (_time.perf_counter() - s) * 1000


def probe_timed(x_keys, build, threads=16):
    """Rust MT probe -> (pos int64, hit bool) + ms (FFI call timed)."""
    lib = _lib()
    xk = _np.ascontiguousarray(_np.asarray(x_keys).ravel(), dtype=_np.int32)
    n = int(xk.size)
    pos = _np.zeros(n, dtype=_np.int64)
    hit8 = _np.zeros(n, dtype=_np.uint8)
    s = _time.perf_counter()
    rc = lib.nf_join_probe(
        build.t_keys.ctypes.data, build.t_pos.ctypes.data,
        build.t_occ.ctypes.data, build.cap, xk.ctypes.data, n,
        pos.ctypes.data, hit8.ctypes.data, int(threads))
    ms = (_time.perf_counter() - s) * 1000
    if rc != 0:
        raise RuntimeError(f"nf_join_probe rc={rc}")
    return pos, _np.ascontiguousarray(hit8.astype(bool)), ms, xk


def join_inner(x_keys, x_v1, build, threads=16):
    """INNER join, probe-order compacted (keys, v1, v2) + stage ms."""
    t = {"build": 0.0, "probe": 0.0, "gather": 0.0, "materialize": 0.0,
         "e2e": 0.0}
    s0 = _time.perf_counter()
    xv = _np.ascontiguousarray(_np.asarray(x_v1).ravel(), dtype=_np.int32)
    xk = _np.ascontiguousarray(_np.asarray(x_keys).ravel(), dtype=_np.int32)
    if xv.size != xk.size:
        raise ValueError(
            f"NativeJoin probe keys/v1 {xk.size}!={xv.size}")
    pos, hit, pms, xk = probe_timed(xk, build, threads)
    t["probe"] = pms
    s = _time.perf_counter()
    v2hits = build.pu[pos[hit]]  # gather op: positional take at hits
    t["gather"] = (_time.perf_counter() - s) * 1000
    s = _time.perf_counter()
    ok = xk[hit]  # filter op: compact, probe order preserved
    o1 = xv[hit]
    o2 = _np.ascontiguousarray(v2hits)
    t["materialize"] = (_time.perf_counter() - s) * 1000
    t["e2e"] = (_time.perf_counter() - s0) * 1000
    return (ok, o1, o2), t


def join_left(x_keys, x_v1, build, threads=16):
    """LEFT join: full (keys, v1, v2, valid); miss -> v2=0, valid=0."""
    t = {"build": 0.0, "probe": 0.0, "gather": 0.0, "materialize": 0.0,
         "e2e": 0.0}
    s0 = _time.perf_counter()
    xv = _np.ascontiguousarray(_np.asarray(x_v1).ravel(), dtype=_np.int32)
    xk = _np.ascontiguousarray(_np.asarray(x_keys).ravel(), dtype=_np.int32)
    if xv.size != xk.size:
        raise ValueError(
            f"NativeJoin probe keys/v1 {xk.size}!={xv.size}")
    pos, hit, pms, xk = probe_timed(xk, build, threads)
    t["probe"] = pms
    s = _time.perf_counter()
    v2g = build.pu[_np.where(hit, pos, 0)]  # gather op over full domain
    t["gather"] = (_time.perf_counter() - s) * 1000
    s = _time.perf_counter()
    o2 = _np.where(hit, v2g, _np.int32(0))
    valid = _np.ascontiguousarray(hit)
    t["materialize"] = (_time.perf_counter() - s) * 1000
    t["e2e"] = (_time.perf_counter() - s0) * 1000
    return (xk, xv, _np.ascontiguousarray(o2), valid), t


def chk_inner(o1, o2):
    """Exact chk: sum(v1)+sum(v2) int64 accumulators."""
    a = _np.asarray(o1)
    b = _np.asarray(o2)
    return int(a.astype(_np.int64).sum()) if a.size else 0, \
        int(b.astype(_np.int64).sum()) if b.size else 0


def chk_left(o1, o2, valid):
    a = _np.asarray(o1)
    b = _np.asarray(o2)
    v = _np.asarray(valid, dtype=bool)
    return int(a.astype(_np.int64).sum()) if a.size else 0, \
        int(b[v].astype(_np.int64).sum()) if bool(v.any()) else 0


def gather_timed(payload, pos, threads=16):
    """M2: Rust MT positional gather payload[pos] -> (out int32, ms).

    Caller-owned contiguous buffers; pos in [0, s). Index prep
    (boolean-take / where) stays caller-side inside the gather stage
    (same boundary as the NumPy take it replaces).
    """
    lib = _lib()
    g = getattr(lib, "nf_join_gather_i32", None)
    if g is None:
        raise RuntimeError("nf_join_gather_i32 absent (need join_m2 DLL)")
    pu = _np.ascontiguousarray(_np.asarray(payload).ravel(),
                               dtype=_np.int32)
    ps = _np.ascontiguousarray(_np.asarray(pos).ravel(),
                               dtype=_np.int64)
    m = int(ps.size)
    out = _np.zeros(m, dtype=_np.int32)
    s = _time.perf_counter()
    rc = g(pu.ctypes.data, int(pu.size), ps.ctypes.data, m,
           out.ctypes.data, int(threads))
    ms = (_time.perf_counter() - s) * 1000
    if rc != 0:
        raise RuntimeError(f"nf_join_gather_i32 rc={rc}")
    return out, ms


def join_inner_g(x_keys, x_v1, build, threads=16):
    """M2 INNER: Rust probe + Rust gather, NumPy materialize (unchanged)."""
    t = {"build": 0.0, "probe": 0.0, "gather": 0.0, "materialize": 0.0,
         "e2e": 0.0}
    s0 = _time.perf_counter()
    xv = _np.ascontiguousarray(_np.asarray(x_v1).ravel(), dtype=_np.int32)
    xk = _np.ascontiguousarray(_np.asarray(x_keys).ravel(), dtype=_np.int32)
    if xv.size != xk.size:
        raise ValueError(
            f"NativeJoin probe keys/v1 {xk.size}!={xv.size}")
    pos, hit, pms, xk = probe_timed(xk, build, threads)
    t["probe"] = pms
    s = _time.perf_counter()
    v2hits, _ = gather_timed(build.pu, pos[hit], threads)
    t["gather"] = (_time.perf_counter() - s) * 1000
    s = _time.perf_counter()
    ok = xk[hit]  # filter op: compact, probe order preserved
    o1 = xv[hit]
    o2 = _np.ascontiguousarray(v2hits)
    t["materialize"] = (_time.perf_counter() - s) * 1000
    t["e2e"] = (_time.perf_counter() - s0) * 1000
    return (ok, o1, o2), t


def join_left_g(x_keys, x_v1, build, threads=16):
    """M2 LEFT: Rust probe + Rust gather, NumPy materialize (unchanged)."""
    t = {"build": 0.0, "probe": 0.0, "gather": 0.0, "materialize": 0.0,
         "e2e": 0.0}
    s0 = _time.perf_counter()
    xv = _np.ascontiguousarray(_np.asarray(x_v1).ravel(), dtype=_np.int32)
    xk = _np.ascontiguousarray(_np.asarray(x_keys).ravel(), dtype=_np.int32)
    if xv.size != xk.size:
        raise ValueError(
            f"NativeJoin probe keys/v1 {xk.size}!={xv.size}")
    pos, hit, pms, xk = probe_timed(xk, build, threads)
    t["probe"] = pms
    s = _time.perf_counter()
    v2g, _ = gather_timed(build.pu, _np.where(hit, pos, 0), threads)
    t["gather"] = (_time.perf_counter() - s) * 1000
    s = _time.perf_counter()
    o2 = _np.where(hit, v2g, _np.int32(0))
    valid = _np.ascontiguousarray(hit)
    t["materialize"] = (_time.perf_counter() - s) * 1000
    t["e2e"] = (_time.perf_counter() - s0) * 1000
    return (xk, xv, _np.ascontiguousarray(o2), valid), t


def fused_inner(x_keys, x_v1, build, threads=16):
    """M3 INNER: Rust fused probe->compact (keys, v1, v2) in one call.

    No pos/pos[hit]/fancy-indexing temps, no separate materialize.
    Caller allocates n-lane outputs; kernel returns compact hits m.
    """
    t = {"build": 0.0, "fused": 0.0, "e2e": 0.0}
    s0 = _time.perf_counter()
    lib = _lib()
    f = getattr(lib, "nf_join_fused_inner_i32", None)
    if f is None:
        raise RuntimeError("nf_join_fused_inner_i32 absent (need join_m3 DLL)")
    xv = _np.ascontiguousarray(_np.asarray(x_v1).ravel(), dtype=_np.int32)
    xk = _np.ascontiguousarray(_np.asarray(x_keys).ravel(), dtype=_np.int32)
    if xv.size != xk.size:
        raise ValueError(
            f"NativeJoin probe keys/v1 {xk.size}!={xv.size}")
    n = int(xk.size)
    ok = _np.zeros(n, dtype=_np.int32)
    o1 = _np.zeros(n, dtype=_np.int32)
    o2 = _np.zeros(n, dtype=_np.int32)
    s = _time.perf_counter()
    rc = f(build.t_keys.ctypes.data, build.t_pos.ctypes.data,
           build.t_occ.ctypes.data, build.cap, xk.ctypes.data,
           xv.ctypes.data, build.pu.ctypes.data, int(build.pu.size), n,
           ok.ctypes.data, o1.ctypes.data, o2.ctypes.data, int(threads))
    t["fused"] = (_time.perf_counter() - s) * 1000
    if rc < 0:
        raise RuntimeError(f"nf_join_fused_inner_i32 rc={rc}")
    m = int(rc)
    t["e2e"] = (_time.perf_counter() - s0) * 1000
    return (ok[:m], o1[:m], o2[:m]), t


def fused_left(x_keys, x_v1, build, threads=16):
    """M3 LEFT: Rust fused probe->full output + valid NULL sidecar.

    Miss -> v2 = 0, valid = 0 (same NULL contract as join_left).
    """
    t = {"build": 0.0, "fused": 0.0, "e2e": 0.0}
    s0 = _time.perf_counter()
    lib = _lib()
    f = getattr(lib, "nf_join_fused_left_i32", None)
    if f is None:
        raise RuntimeError("nf_join_fused_left_i32 absent (need join_m3 DLL)")
    xv = _np.ascontiguousarray(_np.asarray(x_v1).ravel(), dtype=_np.int32)
    xk = _np.ascontiguousarray(_np.asarray(x_keys).ravel(), dtype=_np.int32)
    if xv.size != xk.size:
        raise ValueError(
            f"NativeJoin probe keys/v1 {xk.size}!={xv.size}")
    n = int(xk.size)
    ok = _np.zeros(n, dtype=_np.int32)
    o1 = _np.zeros(n, dtype=_np.int32)
    o2 = _np.zeros(n, dtype=_np.int32)
    valid = _np.zeros(n, dtype=_np.uint8)
    s = _time.perf_counter()
    rc = f(build.t_keys.ctypes.data, build.t_pos.ctypes.data,
           build.t_occ.ctypes.data, build.cap, xk.ctypes.data,
           xv.ctypes.data, build.pu.ctypes.data, int(build.pu.size), n,
           ok.ctypes.data, o1.ctypes.data, o2.ctypes.data,
           valid.ctypes.data, int(threads))
    t["fused"] = (_time.perf_counter() - s) * 1000
    if rc != 0:
        raise RuntimeError(f"nf_join_fused_left_i32 rc={rc}")
    t["e2e"] = (_time.perf_counter() - s0) * 1000
    return (ok, o1, o2, _np.ascontiguousarray(valid.astype(bool))), t


# ---------------- production dispatch (native lanes only) ----------------
# S8 removed the NumPy join lanes: build is native, and the probe chain is
# fused -> probe+gather (native) -> serial binary search. A missing symbol is
# a NAMED error; no NumPy algorithm is kept as a fallback.
# Error contract == join.py (CpuJoin texts); native ValueErrors are
# mapped, never surfaced with a different prefix.


def _cpu_build_err(a, b):
    return ValueError(f"CpuJoin build keys/payload {a}!={b}")


def _cpu_dupe_err():
    return ValueError("CpuJoin build keys not unique: dupes collapse")


def _cpu_probe_err(a, b):
    return ValueError(f"CpuJoin probe keys/v1 {a}!={b}")


def prod_build(right_keys, right_v2):
    """Production build: the native table is the only build lane (S8).

    Returns (build, ms); build carries _join_backend ("native").
    Contract errors (size/dupe) raise the exact join.py ValueErrors.
    A missing DLL/symbol raises a NAMED RuntimeError -- there is no NumPy
    build fallback any more.
    """
    rk = _np.ascontiguousarray(_np.asarray(right_keys).ravel(),
                               dtype=_np.int32)
    rv = _np.ascontiguousarray(_np.asarray(right_v2).ravel(),
                               dtype=_np.int32)
    if rk.size != rv.size:
        raise _cpu_build_err(rk.size, rv.size)
    try:
        b, ms = build_timed(rk, rv)
    except ValueError as e:
        m = str(e)
        if "not unique" in m:
            raise _cpu_dupe_err() from None
        if "keys/payload" in m:
            raise _cpu_build_err(rk.size, rv.size) from None
        raise
    b._join_backend = "native"
    return b, ms


def _is_numpy_build(build):
    return getattr(build, "_join_backend", None) == "numpy" \
        or not hasattr(build, "t_keys")


def _probe_present():
    """True when the loaded DLL exports the threaded hash probe."""
    if not available():
        return False
    return getattr(_lib(), "nf_join_probe", None) is not None


def prod_inner(x_keys, x_v1, build, threads=16):
    """Production INNER: fused -> probe+gather-native -> serial bsearch."""
    xv = _np.ascontiguousarray(_np.asarray(x_v1).ravel(), dtype=_np.int32)
    xk = _np.ascontiguousarray(_np.asarray(x_keys).ravel(), dtype=_np.int32)
    if xv.size != xk.size:
        raise _cpu_probe_err(xk.size, xv.size)
    if _is_numpy_build(build):
        raise RuntimeError(
            "join native: a NumPy build object cannot be served; the NumPy "
            "join lane was removed in S8 (rebuild with join_build)")
    if fused_available():
        try:
            (ok, o1, o2), t = fused_inner(xk, xv, build, threads=threads)
        except ValueError:
            raise _cpu_probe_err(xk.size, xv.size) from None
        t["backend"] = "fused"
        return (ok, o1, o2), t
    if _probe_present() and gather_available():
        try:
            (ok, o1, o2), t = join_inner_g(xk, xv, build, threads=threads)
        except ValueError:
            raise _cpu_probe_err(xk.size, xv.size) from None
        t["backend"] = "probe+gather-native"
        return (ok, o1, o2), t
    if _probe_present():
        try:
            (ok, o1, o2), t = join_inner(xk, xv, build, threads=threads)
        except ValueError:
            raise _cpu_probe_err(xk.size, xv.size) from None
        t["backend"] = "probe+gather-numpy"
        return (ok, o1, o2), t
    try:
        (ok, o1, o2), t = bsearch_inner(xk, xv, build, threads=threads)
    except ValueError:
        raise _cpu_probe_err(xk.size, xv.size) from None
    t["backend"] = "probe+bsearch"
    return (ok, o1, o2), t


def prod_left(x_keys, x_v1, build, threads=16):
    """Production LEFT: fused -> probe+gather-native -> serial bsearch."""
    xv = _np.ascontiguousarray(_np.asarray(x_v1).ravel(), dtype=_np.int32)
    xk = _np.ascontiguousarray(_np.asarray(x_keys).ravel(), dtype=_np.int32)
    if xv.size != xk.size:
        raise _cpu_probe_err(xk.size, xv.size)
    if _is_numpy_build(build):
        raise RuntimeError(
            "join native: a NumPy build object cannot be served; the NumPy "
            "join lane was removed in S8 (rebuild with join_build)")
    if fused_available():
        try:
            (ok, o1, o2, valid), t = fused_left(xk, xv, build,
                                               threads=threads)
        except ValueError:
            raise _cpu_probe_err(xk.size, xv.size) from None
        t["backend"] = "fused"
        return (ok, o1, o2, valid), t
    if _probe_present() and gather_available():
        try:
            (ok, o1, o2, valid), t = join_left_g(xk, xv, build,
                                                threads=threads)
        except ValueError:
            raise _cpu_probe_err(xk.size, xv.size) from None
        t["backend"] = "probe+gather-native"
        return (ok, o1, o2, valid), t
    if _probe_present():
        try:
            (ok, o1, o2, valid), t = join_left(xk, xv, build,
                                              threads=threads)
        except ValueError:
            raise _cpu_probe_err(xk.size, xv.size) from None
        t["backend"] = "probe+gather-numpy"
        return (ok, o1, o2, valid), t
    try:
        (ok, o1, o2, valid), t = bsearch_left(xk, xv, build,
                                             threads=threads)
    except ValueError:
        raise _cpu_probe_err(xk.size, xv.size) from None
    t["backend"] = "probe+bsearch"
    return (ok, o1, o2, valid), t
