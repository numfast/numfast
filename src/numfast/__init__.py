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

AI coding agents: run `python -m numfast.agent` for the agent entry
page, and `python -m numfast.agent --snippet` for a copyable AGENTS.md
block. Their content ships inside the package.
"""

from __future__ import annotations

import threading

import numpy as np

from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    import pandas as pd
    import pyarrow as pa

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
#: Serializes kernel builds: extension entry modules keep their instances in
#: shared `_box` dicts, so two concurrent cold builds would interleave writes
#: and could leave a chain bound to a half-registered kernel.
_KERNEL_LOCK = threading.Lock()
#: Serializes the first lazy adapter import. Two threads entering different
#: adapters at once (from_pandas vs from_numpy) make the import system
#: wait on each other's module locks - CPython raises _DeadlockError.
_IMPORT_LOCK = threading.Lock()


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


def get_kernel(fresh: bool = False) -> Any:
    """Process kernel singleton (fresh=True rebuilds, e.g. for tests)."""
    global _KERNEL
    if not fresh and _KERNEL is not None:
        return _KERNEL
    with _KERNEL_LOCK:
        if not fresh and _KERNEL is not None:
            return _KERNEL
        _ensure_native_env()
        from ._builder import build as _build
        root = _package_root()
        kernel = _build(str(root))
        if not fresh:
            _KERNEL = kernel
            return kernel
        return kernel


def native_info() -> dict[str, Any]:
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


def from_numpy(arr: Any, name: str = "v", names: list[str] | None = None,
               validity: Any = None) -> Series | Table:
    """1D -> Series, 2D (n, m) -> Table. `validity` overrides auto detection.

    Parameters
    ----------
    arr : array-like
        1D input becomes a Series, 2D input becomes a Table.
    name : str, optional
        Series name for the 1D path (default "v").
    names : list[str] | None, optional
        Column names for the 2D path.
    validity : array-like | None, optional
        Override auto-detected validity mask.

    Returns
    -------
    Series | Table
    """
    with _IMPORT_LOCK:
        from .adapters.numpy import from_numpy as _f
    return _f(get_kernel(), arr, name=name, names=names, validity=validity)


def tensor(data=None, **opts):
    """Create a resident GPU Tensor (Stage S5-A TensorGPU Extension).

    Mirrors the JS runtime ``nf.tensor(data, opts)``: data is a numpy
    array (float32/uint32/int32) or a python sequence (f32), or None
    with ``length=``/``shape=``. Options: ``dtype`` ('f32'|'u32'|'i32'),
    ``shape``, ``length``, ``usage`` (subset of 'storage', 'copySrc',
    'copyDst', 'uniform', 'vertex', 'index'). No CPU fallback: without
    a WebGPU adapter this raises explicitly.
    """
    return get_kernel().alias["tensor_create"](data, **opts)


def run_into(shader, inputs, out, **kw):
    """Record one compute pass into `out` (JS ``runInto`` contract).

    ``shader`` is WGSL source; bindings follow inputs -> output ->
    extras -> uniforms. Keyword options: ``extras``, ``uniforms``,
    ``workgroups`` (required), ``dispatch``, ``encoder`` (record-only
    composition, see ``Kernel``/``Graph``). Synchronous submission in
    Python; collect results with ``Tensor.download()``.
    """
    return get_kernel().alias["tensor_run_into"](shader, inputs, out, **kw)


def kernel(shader):
    """Create a reusable compiled-once Kernel (JS ``Kernel`` mirror).

    ``prepare(types)`` compiles through the shared driver pipeline
    cache; ``encode(encoder, spec)`` records one pass; ``run(spec)``
    records and submits. Specs are dicts (or kwargs) with ``inputs``,
    ``output``, ``extras``, ``uniforms``, ``workgroups``/``dispatch``.
    """
    return get_kernel().alias["tensor_kernel_create"](shader)


def graph():
    """Create an ordered Graph of kernel passes (JS ``Graph`` mirror).

    ``pass_(kernel_or_shader, spec)`` appends (alias ``add``);
    ``encode(encoder)`` records all passes into one encoder;
    ``run()`` encodes and submits once.
    """
    return get_kernel().alias["tensor_graph_create"]()


def groups(size, workgroup_size):
    """Dispatch group counts for `size` at `workgroup_size` (JS ``groups``)."""
    return get_kernel().alias["tensor_groups"](size, workgroup_size)


def to_numpy(obj: Series | Table) -> np.ndarray:
    """Convert a Series or Table to a NumPy array (copies; caller owns result).

    Parameters
    ----------
    obj : Series | Table
        NumFast object to convert.

    Returns
    -------
    np.ndarray
    """
    with _IMPORT_LOCK:
        from .adapters.numpy import to_numpy as _t
    return _t(obj)


def from_pandas(df: pd.DataFrame | pd.Series, names: list[str] | None = None) -> Series | Table:
    """DataFrame -> Table, Series -> Series. `names` overrides columns.

    Parameters
    ----------
    df : pd.DataFrame | pd.Series
        Pandas object to convert.
    names : list[str] | None, optional
        Override column names.

    Returns
    -------
    Series | Table
    """
    with _IMPORT_LOCK:
        from .adapters.pandas import from_pandas as _f
    return _f(get_kernel(), df, names=names)


def to_pandas(obj: Series | Table) -> pd.Series | pd.DataFrame:
    """Series -> pd.Series, Table -> pd.DataFrame (names/order preserved).

    Parameters
    ----------
    obj : Series | Table
        NumFast object to convert.

    Returns
    -------
    pd.Series | pd.DataFrame
    """
    with _IMPORT_LOCK:
        from .adapters.pandas import to_pandas as _t
    return _t(obj)


def from_arrow(table: pa.Table | pa.Array | pa.ChunkedArray,
               names: list[str] | None = None) -> Series | Table:
    """pa.Table -> Table, pa Array/ChunkedArray -> Series.

    Parameters
    ----------
    table : pa.Table | pa.Array | pa.ChunkedArray
        Arrow object to convert.
    names : list[str] | None, optional
        Override column names.

    Returns
    -------
    Series | Table
    """
    with _IMPORT_LOCK:
        from .adapters.arrow import from_arrow as _f
    return _f(get_kernel(), table, names=names)


def from_parquet(path: str, columns: list[str] | None = None) -> Table:
    """Read a Parquet file into a Table.

    The file declares the schema; types map exactly onto the Series lanes
    (integers -> int32/int64, float/double -> float32/float64, bool, text as
    the dictionary lane). Nulls land in each column's validity mask, never as
    a sentinel value. The returned Table carries ``provenance``: path,
    whole-file SHA-256, row count and the exact row-group slice per column.
    Requires pyarrow.

    Parameters
    ----------
    path : str
        Existing .parquet file (read-only; never created or modified).
    columns : list[str] | None, optional
        Subset to read, in the order given; a name the file does not declare
        is refused. None reads every column in file order.

    Returns
    -------
    Table
    """
    with _IMPORT_LOCK:
        from .adapters.columnar import from_parquet as _f
    return _f(get_kernel(), path, columns=columns)


def from_csv(path: str, columns: list[str] | None = None,
             schema: dict[str, str] | None = None) -> Table:
    """Read a CSV file into a Table.

    Without ``schema`` every column is inferred strictly: NA tokens become
    nulls, integer literals become int32, and any other cell is refused by
    column and row (no silent float-to-int). With ``schema={name: dtype}``
    (dtype in int32/int64/bool/float64/text) the named columns are parsed in
    exactly that lane; the rest keep the strict inference. The header is
    required. The returned Table carries ``provenance`` like ``from_parquet``.

    Parameters
    ----------
    path : str
        Existing .csv file (read-only).
    columns : list[str] | None, optional
        Subset to read, in the order given.
    schema : dict[str, str] | None, optional
        Explicit dtype per column name.

    Returns
    -------
    Table
    """
    with _IMPORT_LOCK:
        from .adapters.columnar import from_csv as _f
    return _f(get_kernel(), path, columns=columns, schema=schema)


def to_arrow(obj: Series | Table) -> pa.Array | pa.Table:
    """Series -> pa.Array, Table -> pa.Table (names/order preserved).

    Parameters
    ----------
    obj : Series | Table
        NumFast object to convert.

    Returns
    -------
    pa.Array | pa.Table
    """
    with _IMPORT_LOCK:
        from .adapters.arrow import to_arrow as _t
    return _t(obj)


def save(obj: Series | Table | np.ndarray, path: str, profile: str = "fast",
         block_rows: int | None = None, page_bytes: int | None = None,
         page_rows: int | None = None, codecs: list[str] | None = None,
         metadata: dict | None = None, atomic: bool = True,
         overwrite: bool = True, as_stream: bool = False) -> dict:
    """Write a Series, Table or dense array to one NFS v1 storage file.

    The file is a canonical physical representation (little-endian buffers,
    validity bitmap, dictionary TEXT as codes + UTF-8 values, timestamp unit),
    not a memory dump: it carries no pointers, ABI or object layout and is
    readable by another process, machine or language. The write is atomic by
    default (temporary file + rename), so an interrupted writer never leaves a
    half-valid snapshot at ``path``.

    Parameters
    ----------
    obj : Series | Table | np.ndarray
        Prepared NumFast data. GPU/device buffers are never accepted.
    path : str
        Destination file (parent directories are created).
    profile : str, optional
        "fast" (raw pages, memory-mappable) or "compact" (page compression
        where it measurably pays). One format, two profiles.
    block_rows : int | None, optional
        Split the data into independent blocks of at most this many rows.
    page_bytes, page_rows : int | None, optional
        Page size targets (defaults chosen by the profile).
    codecs : list[str] | None, optional
        Compact-profile codec candidates ("zstd"/"lz4"/"zlib").
    metadata : dict | None, optional
        User metadata stored in the footer (JSON-serialisable).
    atomic : bool, optional
        Write to a temporary file and rename at the end (default True).
    overwrite : bool, optional
        Replace an existing file (default True).
    as_stream : bool, optional
        Mark the file as a block sequence (nf.open returns a Stream).

    Returns
    -------
    dict
        Writer statistics: rows, blocks, pages, bytes, profile, path.
    """
    with _IMPORT_LOCK:
        from .adapters.snapshot import save as _s
    return _s(get_kernel(), obj, path, profile=profile,
              block_rows=block_rows, page_bytes=page_bytes,
              page_rows=page_rows, codecs=codecs, metadata=metadata,
              atomic=atomic, overwrite=overwrite, as_stream=as_stream)


def open(path: str, columns: list[str] | None = None,
         rows: tuple[int, int] | None = None, mmap: bool = True,
         cache_bytes: int | None = None, verify: bool = True):
    """Open an NFS v1 storage file: Series, Table, ndarray or a block Stream.

    Only the footer is read at open; pages are read when a column or row
    range needs them, through a bounded decoded-page cache. ``columns`` and
    ``rows`` select lazily; a Stream (``save(..., as_stream=True)``) is
    returned as a block iterator instead of being materialized.

    Parameters
    ----------
    path : str
        NFS v1 file written by ``nf.save``.
    columns : list[str] | None, optional
        Column subset, in the given order.
    rows : tuple[int, int] | None, optional
        [start, stop) row range.
    mmap : bool, optional
        Memory-map the file (zero-copy pages in the fast profile).
    cache_bytes : int | None, optional
        Bound for decoded pages (default 64 MiB).
    verify : bool, optional
        Verify per-page CRC32 checksums on read (default True).

    Returns
    -------
    Series | Table | np.ndarray | NfsStream
    """
    with _IMPORT_LOCK:
        from .adapters.snapshot import open_file as _o
    return _o(get_kernel(), path, columns=columns, rows=rows, mmap=mmap,
              cache_bytes=cache_bytes, verify=verify)


def open_stream(path: str, budget_frac: float = 0.25,
                force_lazy: bool = False):
    """Block-sequence view of an NFS v1 file: iterate blocks as Tables.

    Parameters
    ----------
    path : str
        NFS v1 file.
    budget_frac : float, optional
        Fraction of available RAM used by ``plan()``.
    force_lazy : bool, optional
        Accepted for symmetry with the block-stream API; an NFS v1 stream
        is always lazy.

    Returns
    -------
    NfsStream
    """
    with _IMPORT_LOCK:
        from .adapters.snapshot import open_stream as _o
    return _o(get_kernel(), path, budget_frac=budget_frac,
              force_lazy=force_lazy)


def prepare(source, *, format: str | None = None,
            import_params: dict | None = None, cache_dir: str | None = None,
            profile: str = "fast", block_rows: int | None = None,
            page_bytes: int | None = None, page_rows: int | None = None,
            codecs: list[str] | None = None, metadata: dict | None = None,
            verify: str = "content", force: bool = False,
            max_bytes: int | None = None,
            identity: str | None = None,
            incremental: bool = False) -> dict:
    """Prepare a source dataset into the managed persistent cache.

    The source is read once, converted to its optimal NumFast representation
    and saved as an NFS v1 entry keyed by a SHA-256 over the source content,
    the import parameters, the conversion settings, the NFS format version
    and the NumFast logic identity. A later call with the same source and
    parameters reuses the entry without importing or converting again --
    across processes and restarts.

    The cache is separate from user files: it lives under its own root
    (``.numfast-cache`` marker) and clearing it never touches data saved
    with ``nf.save``.

    Parameters
    ----------
    source : str | pathlib.Path | Series | Table | numpy.ndarray | callable
        A file path (CSV/Parquet/Arrow IPC/NFS, by extension or ``format``),
        an in-memory object, or a loader callable (then ``identity`` is
        required and the loader runs only on a miss).
    format : str | None, optional
        "csv", "parquet", "arrow-ipc" or "nfs"; inferred from the extension
        when omitted.
    import_params : dict | None, optional
        Parameters of the importer: CSV ``columns``/``schema``; Parquet
        ``columns``; Arrow IPC ``columns``; NFS ``columns``/``rows``/
        ``mmap``/``cache_bytes``/``verify``.
    cache_dir : str | None, optional
        Cache root; default ``NUMFAST_CACHE_DIR`` or the per-user cache dir.
    profile : str, optional
        NFS profile of the prepared entry: "fast" (default) or "compact".
    block_rows, page_bytes, page_rows : int | None, optional
        NFS layout settings; part of the cache key.
    codecs : list[str] | None, optional
        Compact-profile codec candidates; part of the cache key.
    metadata : dict | None, optional
        User metadata stored in the NFS footer (not part of the key: it
        does not affect results).
    verify : str, optional
        "content" (default): the source is hashed to prove it did not
        change. "stat": opt-in fast path that trusts size+mtime for an
        entry recorded from the same path -- it can miss a same-stat
        change, so it is not the default.
    force : bool, optional
        Rebuild even when a valid entry exists.
    max_bytes : int | None, optional
        Size bound of the managed cache, enforced after the call (hit or
        publication): ``None`` (the default) is unlimited, ``0`` is a zero
        budget that keeps only the entry just used and clears the rest, a
        positive value evicts least-recently-used entries until the cache
        fits. The entry just used is never evicted, even if it alone
        exceeds the bound.
    identity : str | None, optional
        Confirmed content identity for remote/very large sources (an ETag,
        version id or precomputed SHA-256). Skips local hashing; freshness
        is then exactly that identity's equality.
    incremental : bool, optional
        Append-only optimisation: when the source is a CSV that only grew
        since a cached version (proved by hashing the old prefix), import
        only the new rows and reuse the prepared ones. The published entry
        is still a complete immutable snapshot under the new content key;
        it never changes the result, only the build cost.

    Returns
    -------
    dict
        Entry summary: ``hit`` (reused?), ``key``, ``payload`` path, rows,
        columns, bytes, source record, timestamps and writer stats.
    """
    with _IMPORT_LOCK:
        from .adapters import cache as _c
    return _c.prepare(
        get_kernel(), source, format=format, import_params=import_params,
        cache_dir=cache_dir, profile=profile, block_rows=block_rows,
        page_bytes=page_bytes, page_rows=page_rows, codecs=codecs,
        metadata=metadata, verify=verify, force=force, max_bytes=max_bytes,
        identity=identity, incremental=incremental)


def cache_open(source, *, format: str | None = None,
               import_params: dict | None = None, cache_dir: str | None = None,
               profile: str = "fast", block_rows: int | None = None,
               page_bytes: int | None = None, page_rows: int | None = None,
               codecs: list[str] | None = None, metadata: dict | None = None,
               verify: str = "content", force: bool = False,
               max_bytes: int | None = None, identity: str | None = None,
               columns: list[str] | None = None,
               rows: tuple[int, int] | None = None, mmap: bool = True,
               cache_bytes: int | None = None, nfs_verify: bool = True,
               repair: bool = True, incremental: bool = False):
    """Open a source through the managed cache: prepare once, open after.

    Same key parameters as :func:`prepare`; the extra parameters select how
    the prepared NFS entry is opened (``columns``, ``rows``, ``mmap``,
    ``cache_bytes``, ``nfs_verify``). When the cached payload turns out
    unreadable, ``repair=True`` (default) invalidates it and rebuilds from
    the source exactly once.

    Returns
    -------
    Series | Table | numpy.ndarray
    """
    with _IMPORT_LOCK:
        from .adapters import cache as _c
    return _c.open_cached(
        get_kernel(), source, format=format, import_params=import_params,
        cache_dir=cache_dir, profile=profile, block_rows=block_rows,
        page_bytes=page_bytes, page_rows=page_rows, codecs=codecs,
        metadata=metadata, verify=verify, force=force, max_bytes=max_bytes,
        identity=identity, columns=columns, rows=rows, mmap=mmap,
        cache_bytes=cache_bytes, nfs_verify=nfs_verify, repair=repair,
        incremental=incremental)


def cache_check(source, *, format: str | None = None,
                import_params: dict | None = None,
                cache_dir: str | None = None, profile: str = "fast",
                block_rows: int | None = None, page_bytes: int | None = None,
                page_rows: int | None = None, codecs: list[str] | None = None,
                verify: str = "content", identity: str | None = None,
                verify_data: bool = False, probe: bool = True) -> dict:
    """Check whether the prepared entry for a source is current (read-only).

    Hashes the source under ``verify="content"`` (the default), looks the
    entry up, and optionally validates the payload's footer against its
    manifest. Never writes to the cache.

    Returns
    -------
    dict
        ``hit``, ``key``, ``reason``, the source record and, on a hit, the
        entry summary.
    """
    with _IMPORT_LOCK:
        from .adapters import cache as _c
    return _c.check(
        get_kernel(), source, format=format, import_params=import_params,
        cache_dir=cache_dir, profile=profile, block_rows=block_rows,
        page_bytes=page_bytes, page_rows=page_rows, codecs=codecs,
        verify=verify, identity=identity, verify_data=verify_data,
        probe=probe)


def cache_info(cache_dir: str | None = None, entries: bool = True,
               limit: int = 0) -> dict:
    """Metadata and usage stats of the managed cache (read-only).

    Parameters
    ----------
    cache_dir : str | None, optional
        Cache root; default is the per-user cache dir.
    entries : bool, optional
        Include the per-entry list (sorted by last access).
    limit : int, optional
        Keep only the first N entries (0 = all).

    Returns
    -------
    dict
        Root, versions, entry counts, total bytes and the entry rows.
    """
    with _IMPORT_LOCK:
        from .adapters import cache as _c
    return _c.info(get_kernel(), cache_dir=cache_dir, entries=entries,
                   limit=limit)


def cache_clear(cache_dir: str | None = None, key: str | None = None,
                older_than: float | None = None) -> dict:
    """Delete cache-owned entries; never user NFS files.

    Only directories carrying the cache marker are touched, entries locked
    by another process are skipped, and a directory that is not a cache
    root is refused.

    Parameters
    ----------
    cache_dir : str | None, optional
        Cache root; default is the per-user cache dir.
    key : str | None, optional
        Remove only this entry key.
    older_than : float | None, optional
        Remove only entries not accessed for this many seconds.

    Returns
    -------
    dict
        Removed entries, skipped entries, freed bytes, staging cleanup.
    """
    with _IMPORT_LOCK:
        from .adapters import cache as _c
    return _c.clear(get_kernel(), cache_dir=cache_dir, key=key,
                    older_than=older_than)


def profile(source, *, format: str | None = None,
            columns: list[str] | None = None,
            schema: dict[str, str] | None = None, mode: str = "fast",
            sample_rows: int = 65_536, seed: int = 42,
            budget_bytes: int = 2 << 30, cache_dir: str | None = None,
            reuse: bool = True, is_stream: bool = False) -> dict:
    """Profile a dataset: WHAT the data is, with provenance and confidence.

    One pass over the data (fused with the read): types, nulls, ranges,
    distributions, cardinality, duplicates, candidate keys, functional
    dependencies, time ordering and irregularity, text sizes and
    compressibility potential. Every inferential statistic is labelled
    ``exact`` (all rows), ``sampled`` (inference, never a full-row check)
    or ``unknown`` (the value cannot be computed reliably - null, zero
    confidence; an unrepresentable result is never labelled exact).

    Parameters
    ----------
    source : str | pathlib.Path | Series | Table | numpy.ndarray
        A file path (CSV/Parquet/NFS) or an in-memory object.
    format, columns, schema : optional
        Reader parameters for a path source (same meaning as from_csv).
    mode : str, optional
        "fast" (bias-aware stratified sample, default) or "full" (every
        row). Block streams are profiled in streaming mode by the
        DataProfiler's block entry (every row, bounded one-pass state).
    sample_rows : int, optional
        Sample size for "fast" (never only the head of the data).
    seed : int, optional
        Sampling seed (default 42: reproducible).
    budget_bytes : int, optional
        RAM budget for the memory-mode classification.
    cache_dir : str | None, optional
        Profile-reuse cache root (the managed cache; never user data).
    reuse : bool, optional
        Reuse a stored profile of the same source content.
    is_stream : bool, optional
        True when rows arrive over time and are not re-read: the memory
        mode becomes "streaming" (one-pass state, no random access).

    Returns
    -------
    dict
        The profile (JSON-safe): columns with per-statistic provenance,
        row/keys/table/memory sections.
    """
    with _IMPORT_LOCK:
        from .adapters import intelligence as _i
    return _i.profile(get_kernel(), source, format=format, columns=columns,
                      schema=schema, mode=mode, sample_rows=sample_rows,
                      seed=seed, budget_bytes=budget_bytes,
                      cache_dir=cache_dir, reuse=reuse, is_stream=is_stream)


def ingest_plan(source, *, format: str | None = None,
                columns: list[str] | None = None,
                schema: dict[str, str] | None = None,
                workload: dict | None = None, mode: str = "fast",
                sample_rows: int = 65_536, budget_bytes: int = 2 << 30,
                cache_dir: str | None = None, reuse: bool = True,
                storage_profile: str | None = None, trials: bool = True,
                trial_variants: list[dict] | None = None,
                out_path: str | None = None,
                tolerance: float | None = None,
                keep_trials: bool = False,
                trial_tmp_dir: str | None = None,
                related_profiles: dict | None = None,
                seed: int = 42) -> dict:
    """The full preflight: profile -> schema/encoding advice -> Ingest Plan.

    Runs the documented order (discover, profile, logical schema, physical
    alternatives, trials, storage-profile decision, plan, contract
    validation) and, when ``out_path`` is given, writes the plan's NFS v1
    file and verifies the exact round trip. Returns every stage's artifact.

    Parameters
    ----------
    source : str | pathlib.Path | Series | Table | numpy.ndarray
        The dataset.
    workload : dict | None, optional
        Expected computations (column access, predicates, groupby, join
        keys, time range, rolling, backend, memory budget). None means the
        workload is unknown: several storage profiles are offered with
        their trade-offs and a neutral default is recorded, never declared
        optimal.
    storage_profile : str | None, optional
        Force one of the five storage profiles of NFS v1.
    trials : bool, optional
        Run the empirical encoding trials on a sample (real NFS v1 files,
        measured sizes and times, deleted afterwards).
    out_path : str | None, optional
        When given, execute the validated plan and write NFS v1 there.
    tolerance : float | None, optional
        User tolerance for a lossy numeric transform; without it no lossy
        transform is ever proposed.
    related_profiles : dict | None, optional
        Other tables' profiles (already computed with nf.profile) to check
        probable relations between tables.

    Returns
    -------
    dict
        Stages, profile, schema/encoding/numeric advice, trials, plan,
        validation, execution, explain and timing.
    """
    with _IMPORT_LOCK:
        from .adapters import intelligence as _i
    return _i.ingest_plan(
        get_kernel(), source, format=format, columns=columns, schema=schema,
        workload=workload, mode=mode, sample_rows=sample_rows,
        budget_bytes=budget_bytes, cache_dir=cache_dir, reuse=reuse,
        storage_profile=storage_profile, trials=trials,
        trial_variants=trial_variants, out_path=out_path,
        tolerance=tolerance, keep_trials=keep_trials,
        trial_tmp_dir=trial_tmp_dir, related_profiles=related_profiles,
        seed=seed)


def storage_profiles() -> dict:
    """The five storage profiles of NFS v1 and their trade-offs.

    Returns
    -------
    dict
        ``{"profiles": {name: {"knobs", "why", "tradeoffs", "best_for"}}}``
        -- one file format, five designs, no universal optimum.
    """
    with _IMPORT_LOCK:
        from .adapters import intelligence as _i
    return _i.storage_profiles(get_kernel())


def rng_seed(seed: int) -> int:
    """Validate and return a uint64 seed (bool rejected).

    Parameters
    ----------
    seed : int
        Seed in [0, 2**64).

    Returns
    -------
    int
    """
    from ._lib.rng_api import check_seed as _c
    return _c(seed)


def rng_fill_i32(n: int, seed: int, stream: int = 0, offset: int = 0,
                  lo: int = 0, hi: int = 100, name: str = "rng",
                  backend: str = "cpu") -> Series:
    """Fill an int32 Series with RNG values in [lo, hi).

    Parameters
    ----------
    n : int
        Number of values.
    seed : int
        uint64 seed.
    stream, offset : int, optional
        Domain selectors.
    lo, hi : int, optional
        Value range.
    name : str, optional
        Series name.
    backend : str, optional
        "cpu"/"gpu"/"auto".

    Returns
    -------
    Series
    """
    from ._lib.rng_api import fill_i32 as _f
    return _f(get_kernel(), n, seed, stream, offset, lo, hi, name, backend)


def rng_fill_f64(n: int, seed: int, stream: int = 0, offset: int = 0,
                  lo: float = 0.0, hi: float = 1.0, name: str = "rng",
                  backend: str = "cpu") -> Series:
    """Fill a float64 Series with RNG values in [lo, hi).

    Parameters
    ----------
    n : int
        Number of values.
    seed : int
        uint64 seed.
    stream, offset : int, optional
        Domain selectors.
    lo, hi : float, optional
        Value range.
    name : str, optional
        Series name.
    backend : str, optional
        "cpu"/"gpu"/"auto".

    Returns
    -------
    Series
    """
    from ._lib.rng_api import fill_f64 as _f
    return _f(get_kernel(), n, seed, stream, offset, lo, hi, name, backend)


def rng_sample(n: int, k: int, seed: int, stream: int = 0, offset: int = 0,
               name: str = "sample", backend: str = "cpu") -> Series:
    """Sample k indices from n without replacement -> int32 Series.

    Parameters
    ----------
    n : int
        Population size.
    k : int
        Sample size.
    seed : int
        uint64 seed.
    stream, offset : int, optional
        Domain selectors.
    name : str, optional
        Series name.
    backend : str, optional
        "cpu"/"gpu"/"auto".

    Returns
    -------
    Series
    """
    from ._lib.rng_api import sample as _s
    return _s(get_kernel(), n, k, seed, stream, offset, name, backend)


def rng_permutation(n: int, seed: int, stream: int = 0, offset: int = 0,
                    name: str = "perm", backend: str = "cpu") -> Series:
    """Permutation of 0..n-1 -> int32 Series.

    Parameters
    ----------
    n : int
        Length.
    seed : int
        uint64 seed.
    stream, offset : int, optional
        Domain selectors.
    name : str, optional
        Series name.
    backend : str, optional
        "cpu"/"gpu"/"auto".

    Returns
    -------
    Series
    """
    from ._lib.rng_api import permutation as _p
    return _p(get_kernel(), n, seed, stream, offset, name, backend)


def rng_compat(n: int, seed: int, kind: str = "runif", lo: float = 0.0,
               hi: float = 1.0, m: int | None = None,
               name: str = "compat") -> Series:
    """R-compatible draw -> Series (CPU-only by contract).

    Parameters
    ----------
    n : int
        Number of values.
    seed : int
        uint64 seed.
    kind : str, optional
        Distribution kind (default "runif").
    lo, hi : float, optional
        Value range.
    m : int | None, optional
        Extra parameter.
    name : str, optional
        Series name.

    Returns
    -------
    Series
    """
    from ._lib.rng_api import compat as _c
    return _c(get_kernel(), n, seed, kind, lo, hi, m, name)


def map_round(series: Series, ndigits: int = 0,
              name: str | None = None) -> Series:
    """Half-even round of a Series -> float64 Series.

    Parameters
    ----------
    series : Series
        Input series.
    ndigits : int, optional
        Decimal places.
    name : str | None, optional
        Output name.

    Returns
    -------
    Series
    """
    from ._lib.rng_api import map_round as _m
    return _m(get_kernel(), series, ndigits, name)


def unique(series: Series, name: str | None = None) -> dict[str, Any]:
    """Sorted unique + inverse: {'uniq': Series, 'inv': Series, 'ng': int}.

    ``uniq`` is ascending in the input dtype, ``inv`` is int64 with -1 for
    invalid rows (``uniq[inv] == keys`` on every valid row) and ``ng`` is the
    distinct valid count.

    Parameters
    ----------
    series : Series
        Input series.
    name : str | None, optional
        Base name.

    Returns
    -------
    dict[str, Any]
    """
    from ._lib.rng_api import unique as _u
    return _u(get_kernel(), series, name)


def shift(series: Series, periods: int, name: str | None = None) -> Series:
    """Positional shift by periods -> Series.

    Parameters
    ----------
    series : Series
        Input series.
    periods : int
        Shift amount.
    name : str | None, optional
        Output name.

    Returns
    -------
    Series
    """
    from ._lib.rng_api import shift as _s
    return _s(get_kernel(), series, periods, name)


def cumsum(series: Series, name: str | None = None) -> Series:
    """Inclusive prefix sum -> Series.

    Parameters
    ----------
    series : Series
        Input series.
    name : str | None, optional
        Output name.

    Returns
    -------
    Series
    """
    from ._lib.rng_api import cumsum as _c
    return _c(get_kernel(), series, name)


def rolling_mean(series: Series, window: int, min_periods: int | None = None,
                 name: str | None = None) -> Series:
    """Rolling mean -> Series.

    Parameters
    ----------
    series : Series
        Input series.
    window : int
        Window size.
    min_periods : int | None, optional
        Minimum periods.
    name : str | None, optional
        Output name.

    Returns
    -------
    Series
    """
    from ._lib.rng_api import rolling_mean as _r
    return _r(get_kernel(), series, window, min_periods, name)


def returns(series: Series, name: str | None = None) -> Series:
    """Simple returns -> Series.

    Parameters
    ----------
    series : Series
        Input series.
    name : str | None, optional
        Output name.

    Returns
    -------
    Series
    """
    from ._lib.rng_api import returns as _r
    return _r(get_kernel(), series, name)


def lookup(build: Series, probe: Series, name: str | None = None) -> dict[str, Any]:
    """Build-probe lookup -> {'positions': Series, 'hit': Series, 'k': int}.

    Parameters
    ----------
    build : Series
        Build keys (int32 or int64).
    probe : Series
        Probe keys (same width as build).
    name : str | None, optional
        Base name.

    Returns
    -------
    dict[str, Any]
    """
    from ._lib.rng_api import lookup as _l
    return _l(get_kernel(), build, probe, name)


def join(left_keys: Series, left_values: Series, right_keys: Series,
         right_values: Series, how: str = "inner", threads: int = 16,
         name: str | None = None) -> dict[str, Any]:
    """Equi-join on one key column or a composite key -> dict of Series.

    Parameters
    ----------
    left_keys, right_keys : Series or list[Series]
        Join keys; lanes int32/int64/bool/text/timestamp per column (both
        sides of one column the same lane). A list is a composite key.
    left_values, right_values : Series
        int32 payloads.
    how : str, optional
        "inner", "left", "right", "outer", "semi" or "anti".
    threads : int, optional
        Thread count (the general lane is single-threaded today).
    name : str | None, optional
        Base name.

    Returns
    -------
    dict[str, Any]
        keys/left/right/valid (+ backend, ms); `semi`/`anti` have no
        right/valid. `keys` is a list when the key is composite.
    """
    from ._lib.join_api import join as _j
    return _j(get_kernel(), left_keys, left_values, right_keys,
              right_values, how=how, threads=threads, name=name)


def fused(series: Series, outputs: list[dict[str, Any]]) -> dict[str, Any]:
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


def app() -> Any:
    """v0 consumer facade entry point (Extension Semantic/TableExpr).

    One kernel-alias hop, no private import: ``app()`` is the single context
    object that hands out column references, capability facts, the lazy
    nfs-stream reader and the lazy query chain.
    """
    return get_kernel().alias["tableexpr_app"]()


def gpu_capabilities() -> dict[str, Any]:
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

    Honest scope, measured on this checkout: **15 of 41** operations execute
    on the GPU; the remaining 26 are CPU-only. Requesting ``backend='gpu'``
    for a graph that uses a CPU-only operation raises an error naming it --
    there is no silent CPU fallback. ``backend='auto'`` resolves to the CPU
    unless a measured calibration reports a strictly lower GPU host cost.

    No speedup is claimed and none is implied: this says which operations run
    on the device, not how much faster that is.
    """
    return app().gpu_capabilities()


def agent_workflow(op: str, payload: dict[str, Any] | None = None) -> dict:
    """One JSON operation of the S26 AI-facing workflow protocol.

    The canonical interface for an external agent: ``agent_ops()`` lists the
    operations with their formal input/output formats, and this function
    dispatches one of them. Pure stages run in the AgentWorkflow Extension;
    the stages that touch IO compose the same public adapters. No language
    model is called and no operation falls back to NumPy/pandas -- the
    pandas code in the workflow is an independent validation oracle only.

    Parameters
    ----------
    op : str
        One of ``discover``, ``profile``, ``recommend``, ``plan_ingest``,
        ``prepare``, ``inspect_contract``, ``build_plan``, ``explain``,
        ``execute``, ``validate``, ``report``, ``design_schema``,
        ``compare_variants``.
    payload : dict | None, optional
        The operation's input (see ``agent_ops()``).

    Returns
    -------
    dict
        The operation's JSON output; a refusal is
        ``{"status": "refused", "code": <NAMED>, ...}`` with diagnostics
        and without the operation's success payload (e.g. ``prepare`` has
        no ``execution`` on refusal; a refusal may carry shared diagnostic
        fields such as ``errors``/``stages``/``ok``/``found``). Check
        ``status`` before reading any success field.
    """
    with _IMPORT_LOCK:
        from .adapters.agent_workflow import call as _c
    return _c(get_kernel(), op, payload)


def agent_ops() -> dict:
    """The machine-readable S26 interface registry (operations + backends).

    Each operation carries its summary, side effects and formal JSON
    input/output schema. The registry is generated from the one protocol
    table, so the Python API, the CLI and the MCP-compatible tool manifest
    cannot drift.
    """
    with _IMPORT_LOCK:
        from .adapters.agent_workflow import registry as _r
    return _r(get_kernel())


__all__ = [
    "__version__",
    "__version_source__",
    "Series",
    "Table",
    "get_kernel",
    "native_info",
    "app",
    "gpu_capabilities",
    "agent_workflow",
    "agent_ops",
    "from_numpy",
    "to_numpy",
    "from_pandas",
    "to_pandas",
    "from_arrow",
    "to_arrow",
    "from_parquet",
    "from_csv",
    "save",
    "open",
    "open_stream",
    "prepare",
    "cache_open",
    "cache_check",
    "cache_info",
    "cache_clear",
    "profile",
    "ingest_plan",
    "storage_profiles",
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
