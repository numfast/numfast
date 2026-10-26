# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""import numfast as nf — packaged boundary.

Boot: kernel assembles from full.toml resolved package-relatively
(wheel: numfast/full.toml + numfast/_ext/*; checkout: repo full.toml +
src/*). Native DLL resolves package-relatively (numfast/_native/*);
NUMFAST_NATIVE_DLL env overrides, NUMFAST_NATIVE_DISABLE=1 forces the
numpy fallback. No hardcoded dev paths, no out-of-wheel builder imports.

Typical:
    import numfast as nf
    s = nf.from_numpy(arr)          # 1D -> Series
    t = nf.from_numpy(mat)          # 2D -> Table
    out = nf.to_numpy((s * 2).filter(s > 0))

Internal contract: numfast._* (including _lib, _builder, adapters
internals and any other underscore modules) is NOT part of the public
API and carries no backward-compat promise; the physical import of
such modules is NOT blocked (introspection still works), but new code
must use only the public nf.* names listed in __all__.
"""

_UNKNOWN_VERSION = "0.0.0+unknown"
_AMBIGUOUS_VERSION = "0.0.0+ambiguous"


def _read_pyproject_version():
    """Version from the checkout's pyproject.toml (cwd-independent).

    Single source of truth is ``pyproject.toml`` next to the package root
    (``<root>/pyproject.toml`` for a checkout, where root holds full.toml).
    Anchored at ``__file__``: the current working directory never
    influences the result. Returns (version|None).
    """
    try:
        from pathlib import Path
        here = Path(__file__).resolve().parent
        cands = [here / "pyproject.toml", here.parents[1] / "pyproject.toml"]
        for cand in cands:
            try:
                text = cand.read_text(encoding="utf-8")
            except OSError:
                continue
            try:
                import tomllib  # py>=3.11
                ver = tomllib.loads(text).get("project", {}).get("version")
            except Exception:
                ver = None
                for line in text.splitlines():
                    s = line.strip()
                    if s.startswith("version") and "=" in s:
                        v = s.split("=", 1)[1].strip().strip("\"'")
                        if v and v[0].isdigit():
                            ver = v
                            break
            if ver:
                return str(ver)
    except Exception:
        pass
    return None


def _read_installed_version():
    """Version from metadata beside the LOADED package (cwd-proof).

    Only the directory holding this ``__file__``'s package is searched
    (``<site>/numfast-*.dist-info/METADATA`` or ``<site>/numfast*.egg-info/
    PKG-INFO`` where ``<site>`` is the parent of the ``numfast`` package
    directory). ``sys.path`` and the current working directory are never
    consulted, so a foreign ``numfast.egg-info`` in the cwd cannot leak in.
    Returns (version, source) with source ``dist-info``/``egg-info``, or
    (None, None) when absent, or (None, "ambiguous") when that one
    directory holds conflicting versions.
    """
    try:
        from pathlib import Path
        pkg = Path(__file__).resolve().parent
        site = pkg.parent
        try:
            entries = list(site.iterdir())
        except OSError:
            return None, None
        found = []
        for entry in entries:
            lname = entry.name.lower()
            if not lname.startswith("numfast"):
                continue
            is_dist = lname.endswith(".dist-info") and entry.is_dir()
            is_egg = lname.endswith(".egg-info") and entry.is_dir()
            if not (is_dist or is_egg):
                continue
            meta = entry / ("METADATA" if is_dist else "PKG-INFO")
            ver = None
            try:
                text = meta.read_text(encoding="utf-8", errors="replace")
            except OSError:
                text = ""
            for line in text.splitlines():
                if line.lower().startswith("version:"):
                    v = line.split(":", 1)[1].strip()
                    if v:
                        ver = v
                    break
            if ver is None:
                # Fall back to the directory name itself
                # (e.g. numfast-0.2.1.dist-info).
                stem = entry.name
                if "-" in stem:
                    tail = stem.rsplit("-", 1)[1]
                    tail = tail[: -len(".dist-info")] if is_dist else tail[: -len(".egg-info")]
                    tail = tail.strip()
                    if tail and tail[0].isdigit():
                        ver = tail
            if ver:
                found.append((str(ver), "dist-info" if is_dist else "egg-info"))
        if not found:
            return None, None
        distinct = sorted({v for v, _ in found})
        if len(distinct) > 1:
            return None, "ambiguous"
        src = sorted({s for v, s in found if v == distinct[0]})[0]
        return distinct[0], src
    except Exception:
        return None, None


def _resolve_version():
    ver = _read_pyproject_version()
    if ver:
        return ver, "pyproject"
    ver2, src2 = _read_installed_version()
    if ver2:
        return ver2, src2
    if src2 == "ambiguous":
        return _AMBIGUOUS_VERSION, "ambiguous"
    return _UNKNOWN_VERSION, "unknown"


__version__, __version_source__ = _resolve_version()

from ._lib.series import Series
from ._lib.table import Table


def _pkg_dir():
    from pathlib import Path
    return Path(__file__).resolve().parent


_PKG = _pkg_dir()
_KERNEL = None


def _package_root():
    from pathlib import Path
    full = _PKG / "full.toml"
    if full.exists():
        return _PKG
    repo = _PKG.parents[1]  # checkout: <root>/src/numfast -> <root>
    if (repo / "full.toml").exists():
        return repo
    raise FileNotFoundError(
        "numfast boot: full.toml not found next to the package nor at the "
        "checkout root. Fix: reinstall the numfast wheel."
    )


def _ensure_native_env():
    """-> the paths native discovery considered, in order.

    Returned rather than dropped: `native_info()` is the surface that reports
    the answer, and it must not be the only way to ask what was considered.
    """
    from ._lib.native_env import ensure_native_env as _impl
    return _impl(_PKG)


def get_kernel(fresh=False):
    """Process kernel singleton (fresh=True rebuilds, e.g. for tests)."""
    global _KERNEL
    if fresh or _KERNEL is None:
        _ensure_native_env()
        from ._builder import build as _build
        root = _package_root()
        kernel = _build(str(root))
        if not fresh:
            _KERNEL = kernel
            return kernel
        return kernel
    return _KERNEL


def native_info():
    """Native backend resolution facts (no private imports cross the boundary).

    Returns {'disabled': bool, 'dll': str|None, 'dll_exists': bool}, plus
    'probed': the paths discovery considered, in order, when it found nothing.
    Whether the engine actually engages the DLL is proven by the native
    enabled/disabled parity tests, not by this probe.
    """
    import os
    get_kernel()
    if os.environ.get("NUMFAST_NATIVE_DISABLE") == "1":
        return {"disabled": True, "dll": None, "dll_exists": False}
    dll = os.environ.get("NUMFAST_NATIVE_DLL")
    if dll is None:
        # The name is the platform's own, derived where the kernel is built --
        # never a list of candidate names, which on Linux picked the Windows
        # .dll that a checkout keeps in src/numfast/_native/.
        from ._lib.native_env import default_native_path, probed_paths
        dll = default_native_path(_PKG)
        if dll is None:
            # Absent is a supported state, but "absent" alone says nothing
            # about WHERE it looked, which is the question a reader then has
            # to ask in prose.
            return {"disabled": False, "dll": None, "dll_exists": False,
                    "probed": [str(p) for p in probed_paths(_PKG)]}
    from pathlib import Path
    return {"disabled": False, "dll": dll,
            "dll_exists": bool(dll and Path(dll).exists())}


def from_numpy(arr, name="v", names=None, validity=None):
    from .adapters.numpy import from_numpy as _f
    return _f(get_kernel(), arr, name=name, names=names, validity=validity)


def to_numpy(obj):
    from .adapters.numpy import to_numpy as _t
    return _t(obj)


def from_pandas(df, names=None):
    from .adapters.pandas import from_pandas as _f
    return _f(get_kernel(), df, names=names)


def to_pandas(obj):
    from .adapters.pandas import to_pandas as _t
    return _t(obj)


def from_arrow(table, names=None):
    from .adapters.arrow import from_arrow as _f
    return _f(get_kernel(), table, names=names)


def to_arrow(obj):
    from .adapters.arrow import to_arrow as _t
    return _t(obj)


def rng_seed(seed):
    from ._lib.rng_api import check_seed as _c
    return _c(seed)


def rng_fill_i32(n, seed, stream=0, offset=0, lo=0, hi=100, name="rng",
                 backend="cpu"):
    from ._lib.rng_api import fill_i32 as _f
    return _f(get_kernel(), n, seed, stream, offset, lo, hi, name, backend)


def rng_fill_f64(n, seed, stream=0, offset=0, lo=0.0, hi=1.0, name="rng",
                 backend="cpu"):
    from ._lib.rng_api import fill_f64 as _f
    return _f(get_kernel(), n, seed, stream, offset, lo, hi, name, backend)


def rng_sample(n, k, seed, stream=0, offset=0, name="sample", backend="cpu"):
    from ._lib.rng_api import sample as _s
    return _s(get_kernel(), n, k, seed, stream, offset, name, backend)


def rng_permutation(n, seed, stream=0, offset=0, name="perm", backend="cpu"):
    from ._lib.rng_api import permutation as _p
    return _p(get_kernel(), n, seed, stream, offset, name, backend)


def rng_compat(n, seed, kind="runif", lo=0.0, hi=1.0, m=None, name="compat"):
    from ._lib.rng_api import compat as _c
    return _c(get_kernel(), n, seed, kind, lo, hi, m, name)


def map_round(series, ndigits=0, name=None):
    from ._lib.rng_api import map_round as _m
    return _m(get_kernel(), series, ndigits, name)


def unique(series, name=None):
    from ._lib.rng_api import unique as _u
    return _u(get_kernel(), series, name)


def shift(series, periods, name=None):
    from ._lib.rng_api import shift as _s
    return _s(get_kernel(), series, periods, name)


def cumsum(series, name=None):
    from ._lib.rng_api import cumsum as _c
    return _c(get_kernel(), series, name)


def rolling_mean(series, window, min_periods=None, name=None):
    from ._lib.rng_api import rolling_mean as _r
    return _r(get_kernel(), series, window, min_periods, name)


def returns(series, name=None):
    from ._lib.rng_api import returns as _r
    return _r(get_kernel(), series, name)


def lookup(build, probe, name=None):
    from ._lib.rng_api import lookup as _l
    return _l(get_kernel(), build, probe, name)


def join(left_keys, left_values, right_keys, right_values, how="inner",
         threads=16, name=None):
    from ._lib.join_api import join as _j
    return _j(get_kernel(), left_keys, left_values, right_keys,
              right_values, how=how, threads=threads, name=name)


def fused(series, outputs):
    """One dispatch, K elementwise indicator outputs -> {name: Series}.

    The one-dispatch shape: every op in `outputs` is compiled into a single
    WGSL shader and evaluated by ONE dispatch, instead of K separate ones.
    `series` is a float32 Series (or a rank-1 float32 array); `outputs` is
    Fused's spec list `[{'name', 'op', 'params'?}, ...]`, in dependency
    order. Returns `{name: Series, ..., 'dispatches': int}`.

    Op set, param budget and every refusal belong to the Fused Extension and
    are not re-worded here -- see `docs/API.md` for the contract and the
    explicit list of what it does NOT do (EMA, groupby, sort, join/lookup,
    scalar reductions, cross-output chaining, multi-input, non-float32).
    """
    from ._lib.fused_api import fused as _f
    return _f(get_kernel(), series, outputs)


def app():
    """v0 consumer facade entry point (Extension Semantic/TableExpr).

    One kernel-alias hop, no private import: ``app()`` is the single context
    object that hands out column references, capability facts, the lazy
    nfs-stream reader and the lazy query chain.
    """
    return get_kernel().alias["tableexpr_app"]()


def gpu_capabilities():
    """The GPU backend's own capability facts -- the question, now askable.

    This record existed in the kernel alias and was NOT reachable from
    ``nf.*``, so a user of the public surface had no way to ask which
    operations run on the GPU. ``ops`` is the set that executes on the
    device. Everything outside it executes on the CPU, and
    ``nf.app().capabilities()['cpu_only_ops']`` names each one.

    NAMED ``gpu_capabilities``, not ``gpu_capability``, and the plural is
    load-bearing rather than decorative: DESIGN §3 forbids a module-level
    public name from colliding with an internal alias name (``compile`` is
    the one documented exception), and ``kernel.alias['gpu_capability']`` is
    internal. This mirrors ``capabilities()`` / ``App.gpu_capabilities()``
    -- a curated public name over an internal record.

    Honest scope, measured on this checkout: **15 of 33** operations execute
    on the GPU; the remaining 18 are CPU-only. Requesting ``backend='gpu'``
    for a graph that uses a CPU-only operation raises an error naming it --
    there is no silent CPU fallback. ``backend='auto'`` resolves to the CPU
    unless a measured calibration reports a strictly lower GPU host cost.

    No speedup is claimed and none is implied: this says which operations run
    on the device, not how much faster that is.
    """
    return app().gpu_capabilities()


__all__ = [
    "__version__",
    "__version_source__",
    "Series",
    "Table",
    "get_kernel",
    "native_info",
    "app",
    "gpu_capabilities",
    "from_numpy",
    "to_numpy",
    "from_pandas",
    "to_pandas",
    "from_arrow",
    "to_arrow",
    "rng_seed",
    "rng_fill_i32",
    "rng_fill_f64",
    "rng_sample",
    "rng_permutation",
    "rng_compat",
    "map_round",
    "unique",
    "shift",
    "cumsum",
    "rolling_mean",
    "returns",
    "lookup",
    "join",
    "fused",
]


def __dir__():
    return sorted(__all__)
