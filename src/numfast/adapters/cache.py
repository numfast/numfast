# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""Persistent dataset cache adapter: source -> prepared NFS entry.

The cache turns "read the source, convert it, compute" into "prepare once,
reopen the prepared representation, compute". It is a *managed* cache,
separate from user NFS files: entries live under a cache root carrying the
``.numfast-cache`` marker and are keyed by a SHA-256 over everything that can
change the result:

* the source identity AND content: one streaming whole-file SHA-256 of the
  source, taken before the read because the key must exist before an entry
  can be looked up. A CSV/Parquet import also computes its own provenance
  digest while it reads; the cache compares that digest with the key's hash
  and refuses to publish on a mismatch, but this is not a single-hash-pass
  design: the importer's digest cannot replace the pre-read hash, since a
  hit has to be decided without importing;
* the import format and its parameters (columns, schema, ...);
* the conversion settings (NFS profile, block/page sizes, codecs);
* the NFS format version and minimum reader version;
* the NumFast package version plus this adapter's import/convert logic
  versions and the cache's own logic version;
* the declared schema/column types when they are known before import.

A cache hit is therefore only possible for the exact same bytes and the
exact same transformation. Nothing is keyed on file name, size or mtime
alone; a stat fast path exists only as an explicit opt-in.

The adapter composes existing pieces: the ColumnarIO readers import CSV and
Parquet, the Arrow adapter imports Arrow data, the NfsSnapshot adapter
writes/reads NFS v1, and the NfsCache Extension owns keys, manifests,
locking, atomic publication and eviction. It adds no file format.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import time
from pathlib import Path

import numpy as np

from . import snapshot as _snapshot
from .._lib.series import Series
from .._lib.table import Table

#: Bump these when the corresponding logic changes in a way that can change
#: the prepared bytes. They are part of every cache key, together with the
#: package version and the NFS format version.
IMPORT_LOGIC_VERSION = 1
CONVERT_LOGIC_VERSION = 1

#: File formats a cache source can name, by extension.
_EXT_FORMAT = {
    ".csv": "csv",
    ".parquet": "parquet",
    ".pq": "parquet",
    ".arrow": "arrow-ipc",
    ".ipc": "arrow-ipc",
    ".feather": "arrow-ipc",
    ".nfs": "nfs",
}

#: Import parameters each format understands (unknown parameters are refused
#: rather than silently ignored).
_FORMAT_PARAMS = {
    "csv": {"columns", "schema"},
    "parquet": {"columns"},
    "arrow-ipc": {"columns"},
    "nfs": {"columns", "rows", "mmap", "cache_bytes", "verify"},
}

_HASH_CHUNK = 1 << 22


def _kernel():
    import numfast as nf
    return nf.get_kernel()


def _pkg_version():
    try:
        import numfast
        return str(numfast.__version__)
    except Exception:
        return "unknown"


# -- source identity ----------------------------------------------------------

def _hash_file(path):
    """Streaming SHA-256 of a file: one pass, bounded memory."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            b = fh.read(_HASH_CHUNK)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _file_stat(path):
    st = os.stat(path)
    return {"size": int(st.st_size), "mtime_ns": int(st.st_mtime_ns)}


def _hash_array(h, arr):
    a = np.ascontiguousarray(np.asarray(arr))
    h.update(b"A")
    h.update(a.dtype.str.encode("ascii"))
    h.update(json.dumps(list(a.shape)).encode("ascii"))
    h.update(a.tobytes())


def _hash_validity(h, validity):
    if validity is None:
        h.update(b"V0")
        return
    _hash_array(h, np.asarray(validity, dtype=bool))


def _hash_text_dictionary(h, values):
    if isinstance(values, list):
        h.update(b"Dlist")
        h.update(len(values).to_bytes(8, "little"))
        for v in values:
            b = str(v).encode("utf-8")
            h.update(len(b).to_bytes(8, "little"))
            h.update(b)
        return
    # DictionaryBody carrier: the UTF-8 body and offsets are the values.
    h.update(b"Dbody")
    data = np.ascontiguousarray(np.asarray(values.utf8_data))
    offs = np.asarray(values.offsets)
    h.update(str(int(values.d)).encode("ascii"))
    _hash_array(h, offs)
    _hash_array(h, data)


def _hash_series(h, s):
    h.update(b"S")
    h.update(str(s.name).encode("utf-8"))
    h.update(b"\x00")
    h.update(str(s.dtype).encode("ascii"))
    try:
        sch = json.dumps(_schema_json(s._schema), sort_keys=True)
    except Exception:
        sch = ""
    h.update(sch.encode("utf-8"))
    _hash_array(h, s._values)
    _hash_validity(h, s._validity)
    if s._logical == "text":
        _hash_text_dictionary(h, s._sidecar["values"])


def _schema_json(schema):
    """Schema record -> JSON-stable value (arrays and dtypes as text)."""
    def norm(v):
        if isinstance(v, np.ndarray):
            return {"__ndarray__": [v.dtype.str, list(v.shape),
                                    v.tobytes().hex()]}
        if isinstance(v, np.generic):
            return v.item()
        if isinstance(v, dict):
            return {str(k): norm(x) for k, x in v.items()}
        if isinstance(v, (list, tuple)):
            return [norm(x) for x in v]
        if isinstance(v, (str, int, float, bool)) or v is None:
            return v
        return repr(v)
    return norm(dict(schema or {}))


def object_digest(obj):
    """Content SHA-256 of an in-memory Series/Table/ndarray.

    Covers column order and names, logical types, values, validity, TEXT
    dictionaries and each column's Schema record. Provenance is not data and
    is excluded.
    """
    h = hashlib.sha256()
    if isinstance(obj, Table):
        h.update(b"T")
        names = obj.names
        h.update(json.dumps(names).encode("utf-8"))
        for name in names:
            _hash_series(h, obj.column(name))
    elif isinstance(obj, Series):
        _hash_series(h, obj)
    elif isinstance(obj, np.ndarray):
        h.update(b"N")
        _hash_array(h, obj)
    else:
        raise ValueError(
            f"cache: a source object must be a Series, Table or ndarray, "
            f"got {type(obj).__name__}. Fix: convert it first.")
    return h.hexdigest()


def _object_schema(obj):
    if isinstance(obj, Table):
        return [{"name": n, "logical": obj.column(n).dtype} for n in obj.names]
    if isinstance(obj, Series):
        return [{"name": obj.name, "logical": obj.dtype}]
    return [{"name": "array", "logical": "tensor"}]


# -- incremental append ------------------------------------------------------

def _schema_core(schema):
    """The fields that make two columns the same logical column."""
    s = dict(schema or {})
    return {"logical": s.get("logical"), "scale": s.get("scale"),
            "offset": s.get("offset"), "unit": s.get("unit"),
            "timezone": s.get("timezone")}


def _concat_validity(a, b, na, nb):
    if a is None and b is None:
        return None
    a = np.ones(na, dtype=bool) if a is None else a
    b = np.ones(nb, dtype=bool) if b is None else b
    return np.concatenate([a, b])


def _dict_values(v):
    if isinstance(v, list):
        return [str(x) for x in v]
    return [str(x) for x in v.to_list()]


def _concat_series(kernel, a, b):
    """Two same-schema Series -> one Series (TEXT dictionaries merged)."""
    if a.dtype != b.dtype:
        raise ValueError(
            f"cache: cannot append a {b.dtype} column to a {a.dtype} column "
            f"({b.name!r}). Fix: the appended rows must have the base schema.")
    if _schema_core(a._schema) != _schema_core(b._schema):
        raise ValueError(
            f"cache: column {a.name!r} schema changed between base and "
            "appended rows. Fix: keep the same schema.")
    na, nb = len(a), len(b)
    validity = _concat_validity(a._validity, b._validity, na, nb)
    if a.dtype == "text":
        av = _dict_values(a._sidecar["values"])
        bv = _dict_values(b._sidecar["values"])
        combined = sorted(set(av) | set(bv))
        index = {v: i for i, v in enumerate(combined)}
        mapa = np.asarray([index[v] for v in av], dtype=np.int32) \
            if av else np.zeros(0, np.int32)
        mapb = np.asarray([index[v] for v in bv], dtype=np.int32) \
            if bv else np.zeros(0, np.int32)
        codes = np.concatenate([mapa[np.asarray(a._values, dtype=np.int64)],
                               mapb[np.asarray(b._values, dtype=np.int64)]])
        return Series(kernel, a.name, codes.astype(np.int32), "text",
                      validity=validity, sidecar={"values": combined},
                      schema=a._schema)
    values = np.concatenate([np.asarray(a._values), np.asarray(b._values)])
    return Series(kernel, a.name, values, a.dtype, validity=validity,
                  schema=a._schema)


def _concat_tables(kernel, base, more):
    """Append rows of ``more`` to ``base``; column order and names kept."""
    if base.names != more.names:
        raise ValueError(
            f"cache: cannot append columns {more.names} to {base.names}. "
            "Fix: the appended rows must have the base schema.")
    cols = {}
    for name in base.names:
        cols[name] = _concat_series(kernel, base.column(name),
                                    more.column(name))
    return Table(kernel, cols)


def _find_append_base(kernel, root, src, key_fields):
    """An existing CSV entry whose source is a byte prefix of this source.

    Everything except the source identity must match exactly (same import
    parameters, conversion, format and logic versions), so reusing its
    prepared rows is the same computation, only cheaper.
    """
    if src.format != "csv" or getattr(src, "identity", None) is not None:
        return None
    try:
        stat = src.stat()
    except OSError:
        return None
    if stat is None:
        return None
    info = kernel.alias["nfs_cache_info"](str(root), entries=True, limit=0)
    want = {k: v for k, v in key_fields.items() if k != "source"}
    best = None
    for row in info.get("entries") or []:
        s = row.get("source") or {}
        if s.get("kind") != "file" or s.get("path") != src.path:
            continue
        if s.get("format") != "csv" or not s.get("sha256"):
            continue
        try:
            st_size = int((s.get("stat") or {}).get("size") or 0)
        except (TypeError, ValueError):
            continue  # a corrupt manifest row is just not a base
        if st_size >= int(stat["size"]):
            continue
        fields = row.get("key_fields")
        if not isinstance(fields, dict):
            continue
        if {k: v for k, v in fields.items() if k != "source"} != want:
            continue
        if not row.get("payload") or not Path(row["payload"]).is_file():
            continue
        if best is not None:
            try:
                best_size = int(
                    (best["source"].get("stat") or {})["size"])
            except (KeyError, TypeError, ValueError):
                best_size = -1
            if st_size <= best_size:
                continue
        best = row
    return best


def _import_tail(kernel, src, base, new_sha, work_dir):
    """Import only the bytes appended after ``base``'s source; None if unsafe.

    The prefix is hashed and compared with the base entry's recorded source
    SHA-256 -- that is what proves the old rows are unchanged -- and the
    combined hash of the very bytes used for the import must equal the new
    source hash, so there is no window where a changed file is appended.
    """
    base_size = int((base["source"].get("stat") or {})["size"])
    base_sha = base["source"]["sha256"]
    h = hashlib.sha256()
    last = b""
    with open(src.path, "rb") as fh:
        remaining = base_size
        while remaining:
            b = fh.read(min(_HASH_CHUNK, remaining))
            if not b:
                return None
            last = b[-1:]
            h.update(b)
            remaining -= len(b)
        if h.hexdigest() != base_sha:
            return None
        tail = fh.read()
    h.update(tail)
    if h.hexdigest() != new_sha or not tail:
        return None
    if last != b"\n":
        return None  # the base did not end on a record boundary
    with open(src.path, "rb") as fh:
        header = fh.readline()
    tail_path = Path(work_dir) / "tail.csv"
    tail_path.write_bytes(header + tail)
    from .columnar import from_csv
    params = src.params
    tail_table = from_csv(kernel, str(tail_path),
                          columns=params.get("columns"),
                          schema=params.get("schema"))
    return tail_table


class _FileSource:
    """A file on this machine: content identity by streaming SHA-256."""

    kind = "file"

    def __init__(self, path, fmt, params, identity=None):
        self.path = str(Path(path).expanduser().resolve())
        if not os.path.isfile(self.path):
            raise FileNotFoundError(
                f"cache: source file {self.path!r} does not exist. "
                "Fix: check the path.")
        self.format = fmt
        self.params = params
        self.identity = identity

    def stat(self):
        return _file_stat(self.path)

    def content_sha(self):
        return _hash_file(self.path)

    def key_source(self, sha):
        if self.identity is not None:
            return {"kind": self.kind, "identity": str(self.identity)}
        return {"kind": self.kind, "sha256": sha}

    def source_record(self, sha):
        rec = {"kind": self.kind, "path": self.path, "format": self.format,
               "stat": self.stat()}
        if sha is not None:
            rec["sha256"] = sha
        if self.identity is not None:
            rec["identity"] = str(self.identity)
        return rec

    def declared_schema(self):
        return self.params.get("schema")

    def load(self, kernel):
        """(obj, observed content sha or None) for the current file."""
        if self.format == "csv":
            from .columnar import from_csv
            t = from_csv(kernel, self.path,
                         columns=self.params.get("columns"),
                         schema=self.params.get("schema"))
            prov = getattr(t, "_provenance", None) or {}
            return t, prov.get("sha256")
        if self.format == "parquet":
            from .columnar import from_parquet
            t = from_parquet(kernel, self.path,
                             columns=self.params.get("columns"))
            prov = getattr(t, "_provenance", None) or {}
            return t, prov.get("sha256")
        if self.format == "arrow-ipc":
            import pyarrow as pa
            import pyarrow.ipc as ipc
            from .arrow import from_arrow
            with pa.memory_map(self.path, "rb") as src:
                table = ipc.open_file(src).read_all()
            cols = self.params.get("columns")
            if cols:
                table = table.select(cols)
            # Same reason as NFS: hash after the read, so the stored payload
            # cannot differ from the content the key names.
            return from_arrow(kernel, table), _hash_file(self.path)
        if self.format == "nfs":
            rows = self.params.get("rows")
            kw = {"columns": self.params.get("columns"),
                  "rows": None if rows is None else (int(rows[0]),
                                                    int(rows[1])),
                  "mmap": bool(self.params.get("mmap", True)),
                  "verify": bool(self.params.get("verify", True))}
            if self.params.get("cache_bytes") is not None:
                kw["cache_bytes"] = int(self.params["cache_bytes"])
            obj = _snapshot.open_file(kernel, self.path, **kw)
            if isinstance(obj, _snapshot.NfsStream):
                obj.close()
                raise ValueError(
                    "cache: an NFS stream source is a block sequence, not one "
                    "Table. Fix: pass the stream's rows as a normal block "
                    "sequence file (as_stream=False) or iterate it yourself.")
            # No provenance SHA exists for NFS: hash AFTER the read too, so a
            # file changed during the read cannot be stored under the old key.
            return obj, _hash_file(self.path)
        raise ValueError(f"cache: unsupported source format {self.format!r}")

    def nfs_schema(self, kernel):
        """Schema of an NFS source read from its footer (no data pages)."""
        if self.format != "nfs":
            return None
        a = kernel.alias
        handle = a["nfs_snapshot_open"](self.path)
        try:
            info = a["nfs_snapshot_info"](handle)
        finally:
            a["nfs_snapshot_close"](handle)
        return [{"name": c["name"], "logical": c["logical"]}
                for c in info["columns"]]


class _ObjectSource:
    """An in-memory Series/Table/ndarray: identity is its content digest."""

    kind = "object"
    format = "object"

    def __init__(self, obj):
        self.obj = obj
        self._sha = None

    def stat(self):
        return None

    def content_sha(self):
        if self._sha is None:
            self._sha = object_digest(self.obj)
        return self._sha

    def key_source(self, sha):
        return {"kind": self.kind, "sha256": sha}

    def source_record(self, sha):
        return {"kind": self.kind, "sha256": sha,
                "columns": _object_schema(self.obj)}

    def declared_schema(self):
        return _object_schema(self.obj)

    def load(self, kernel):
        # The digest computed for the key is the one recorded: one pass over
        # the in-memory data per prepare call, not two.
        return self.obj, self.content_sha()

    def nfs_schema(self, kernel):
        return None


class _ExternalSource:
    """A loader whose content identity the caller confirms.

    For remote or very large sources that cannot be hashed locally: the
    caller passes ``identity`` (an ETag, a version id, a precomputed hash)
    and the loader is only called on a cache miss.
    """

    kind = "external"

    def __init__(self, loader, identity):
        self.loader = loader
        self.identity = str(identity)
        self.format = "external"

    def stat(self):
        return None

    def content_sha(self):
        return None

    def key_source(self, sha):
        return {"kind": self.kind, "identity": self.identity}

    def source_record(self, sha):
        return {"kind": self.kind, "identity": self.identity}

    def declared_schema(self):
        return None

    def load(self, kernel):
        obj = self.loader()
        if not isinstance(obj, (Series, Table, np.ndarray)):
            raise ValueError(
                "cache: a loader must return a Series, Table or ndarray, "
                f"got {type(obj).__name__}")
        return obj, object_digest(obj)

    def nfs_schema(self, kernel):
        return None


def _format_of(path, fmt):
    if fmt is not None:
        fmt = str(fmt).lower()
        if fmt in ("csv", "parquet", "arrow", "arrow-ipc", "nfs"):
            return "arrow-ipc" if fmt == "arrow" else fmt
        raise ValueError(
            f"cache: unknown format {fmt!r}. Fix: one of csv, parquet, "
            "arrow-ipc, nfs.")
    ext = Path(path).suffix.lower()
    if ext not in _EXT_FORMAT:
        raise ValueError(
            f"cache: cannot infer the format of {path!r} (extension "
            f"{ext!r}). Fix: pass format='csv'|'parquet'|'arrow-ipc'|'nfs'.")
    return _EXT_FORMAT[ext]


def _resolve_source(source, fmt, params, identity):
    if isinstance(source, (Series, Table, np.ndarray)):
        if identity is not None:
            raise ValueError(
                "cache: identity= is for external sources; an in-memory "
                "object is identified by its content.")
        if params:
            raise ValueError(
                "cache: import parameters do not apply to an in-memory "
                "object source.")
        return _ObjectSource(source)
    if callable(source):
        if identity is None:
            raise ValueError(
                "cache: a callable source needs a confirmed identity. Fix: "
                "pass identity=<ETag, version id or SHA-256> so a cache hit "
                "can be decided without calling the loader.")
        if params:
            raise ValueError(
                "cache: import parameters do not apply to a callable source; "
                "they are the loader's own business.")
        return _ExternalSource(source, identity)
    if isinstance(source, (str, os.PathLike)):
        fmt = _format_of(source, fmt)
        p = dict(params or {})
        allowed = _FORMAT_PARAMS[fmt]
        unknown = sorted(set(p) - allowed)
        if unknown:
            raise ValueError(
                f"cache: import parameters {unknown} are not supported for "
                f"format {fmt!r}. Fix: supported: {sorted(allowed)}.")
        return _FileSource(source, fmt, p, identity=identity)
    raise ValueError(
        f"cache: source must be a path, a Series/Table/ndarray or a callable, "
        f"got {type(source).__name__}")


# -- key ----------------------------------------------------------------------

def _conversion(profile, block_rows, page_bytes, page_rows, codecs):
    if profile not in ("fast", "compact"):
        raise ValueError(
            f"cache: profile must be 'fast' or 'compact', got {profile!r}")
    return {"profile": profile,
            "block_rows": None if block_rows is None else int(block_rows),
            "page_bytes": None if page_bytes is None else int(page_bytes),
            "page_rows": None if page_rows is None else int(page_rows),
            "codecs": None if codecs is None else sorted(str(c) for c in codecs)}


def _format_fields(kernel):
    return kernel.alias["nfs_snapshot_format_info"]()


def _key_fields(kernel, src, source_field, conversion, schema):
    ver = kernel.alias["nfs_cache_version"]()
    return {
        "cache": {"version": ver["cache_version"],
                  "logic": ver["logic_version"]},
        "source": source_field,
        "import": {"format": src.format, "params": getattr(src, "params", {}),
                   "logic": IMPORT_LOGIC_VERSION},
        "conversion": {**conversion, "logic": CONVERT_LOGIC_VERSION},
        "format": _format_fields(kernel),
        "schema": schema,
        "producer": {"numfast": _pkg_version()},
    }


def _prepare_fields(kernel, src, conversion, verify, identity):
    if getattr(src, "identity", None) is not None:
        # The caller confirmed the identity (remote/large source): no local
        # hashing pass, freshness is the identity's own equality.
        sha = None
    else:
        sha = src.content_sha()
    source_field = src.key_source(sha)
    schema = src.nfs_schema(kernel) if src.format == "nfs" else src.declared_schema()
    return _key_fields(kernel, src, source_field, conversion, schema), sha


def _declared_schema(kernel, src):
    return src.nfs_schema(kernel) if src.format == "nfs" \
        else src.declared_schema()


def _stat_hit(kernel, root, src, conversion, touch=False):
    """Opt-in fast path: reuse an entry whose recorded stat matches exactly.

    Size and modification time are a *hint* the caller explicitly trusts
    (``verify="stat"``); the default path always re-hashes the content.
    ``touch`` refreshes the entry's LRU record and is therefore only set by
    a mutating caller (prepare), never by the read-only check.
    """
    try:
        stat = src.stat()
    except OSError:
        return None
    if stat is None or getattr(src, "identity", None) is not None:
        return None
    schema = _declared_schema(kernel, src)
    partial = _key_fields(kernel, src, {"kind": src.kind}, conversion, schema)
    want = {k: v for k, v in partial.items() if k != "source"}
    info = kernel.alias["nfs_cache_info"](str(root), entries=True, limit=0)
    for row in info.get("entries") or []:
        src_rec = row.get("source") or {}
        if src_rec.get("kind") != src.kind or src_rec.get("path") != src.path:
            continue
        if src_rec.get("stat") != stat:
            continue
        fields = row.get("key_fields") or {}
        if {k: v for k, v in fields.items() if k != "source"} != want:
            continue
        try:
            man, payload = kernel.alias["nfs_cache_open_entry"](
                str(root), fields, verify_data=False, touch=touch)
        except Exception:  # noqa: BLE001 - a stale candidate is just a miss
            continue
        return {"key": man["key"], "manifest": man, "payload": str(payload)}
    return None


# -- entry summary ------------------------------------------------------------

def _summary(root, key, entry_dir, manifest, hit, payload):
    prepared = manifest["prepared"]
    return {
        "hit": bool(hit),
        "key": key,
        "cache_dir": str(root),
        "entry_dir": str(entry_dir),
        "payload": str(payload),
        "rows": prepared.get("rows"),
        "columns": prepared.get("columns"),
        "object": prepared.get("object"),
        "profile": prepared.get("profile"),
        "bytes": int(prepared.get("data_bytes") or 0),
        "format": prepared.get("format"),
        "format_version": prepared.get("format_version"),
        "dictionary": prepared.get("dictionary") or [],
        "incremental": prepared.get("incremental"),
        "source": manifest.get("source"),
        "created_at": manifest.get("created_at"),
        "last_access": manifest.get("last_access"),
        "access_count": manifest.get("access_count"),
        "stats": prepared.get("stats"),
    }


def _entry_from_check(root, res, hit):
    return _summary(root, res["key"], res["entry_dir"], res["manifest"], hit,
                    res.get("payload"))


# -- write --------------------------------------------------------------------

def _write_prepared(kernel, src, sha, key_fields, conversion, metadata,
                    incremental=None):
    """Build the write callback used by the cache publisher."""
    def write(staging):
        lineage = None
        obj = None
        if incremental is not None:
            try:
                tail = _import_tail(kernel, src, incremental, sha, staging)
                if tail is not None:
                    base_obj = _snapshot.open_file(kernel,
                                                   incremental["payload"])
                    obj = _concat_tables(kernel, base_obj, tail)
                    lineage = {"mode": "append",
                               "base_key": incremental["key"],
                               "base_rows": len(base_obj),
                               "appended_rows": len(tail)}
            except Exception:  # noqa: BLE001 - any doubt: full import below
                obj = None
        if obj is None:
            obj, observed = src.load(kernel)
            if sha is not None and observed is not None and observed != sha:
                raise RuntimeError(
                    "cache: the source changed while it was being prepared "
                    f"(expected {sha[:12]}, read {observed[:12]}). Fix: retry; "
                    "nothing was published.")
        data_path = Path(staging) / "data.nfs"
        user_meta = {"numfast_cache": {
            "key": kernel.alias["nfs_cache_key"](key_fields),
            "source_kind": src.kind,
        }}
        if metadata:
            user_meta["user"] = dict(metadata)
        stats = _snapshot.save(
            kernel, obj, data_path,
            profile=conversion["profile"],
            block_rows=conversion["block_rows"],
            page_bytes=conversion["page_bytes"],
            page_rows=conversion["page_rows"],
            codecs=conversion["codecs"],
            metadata=user_meta)
        a = kernel.alias
        handle = a["nfs_snapshot_open"](str(data_path))
        try:
            info = a["nfs_snapshot_info"](handle)
        finally:
            a["nfs_snapshot_close"](handle)
        return {
            "data_path": data_path,
            "prepared": {
                "format": info["format"],
                "format_version": info["format_version"],
                "min_reader": info["min_reader"],
                "object": info["object"],
                "rows": info["row_count"],
                "columns": [{"name": c["name"], "logical": c["logical"],
                             "physical": c["physical"],
                             "nullable": c["nullable"]}
                            for c in info["columns"]],
                "profile": info["profile"],
                "blocks": info["block_count"],
                "pages": info["page_count"],
                "file_bytes": info["file_bytes"],
                "dictionary": info.get("dictionaries") or [],
                "incremental": lineage,
                "stats": stats,
            },
            "producer": {"numfast": _pkg_version(),
                         "python": platform.python_version()},
        }
    return write


# -- public adapter API -------------------------------------------------------

def _apply_bound(kernel, root, key, max_bytes):
    """Enforce the cache size bound after a hit (publication does it itself).

    ``None`` is unlimited, ``0`` keeps only ``key``, a positive value evicts
    LRU entries until the payload total fits. The entry the caller just used
    is protected, so a hit never evicts its own result.
    """
    if max_bytes is None:
        return
    kernel.alias["nfs_cache_evict"](str(root), int(max_bytes), protect=key)


def prepare(kernel, source, *, format=None, import_params=None, cache_dir=None,
            profile="fast", block_rows=None, page_bytes=None, page_rows=None,
            codecs=None, metadata=None, verify="content", force=False,
            max_bytes=None, identity=None, lock_timeout=None,
            incremental=False):
    """Prepare a source into the managed cache; returns an entry summary."""
    if verify not in ("content", "stat"):
        raise ValueError(
            f"cache: verify must be 'content' or 'stat', got {verify!r}")
    params = dict(import_params or {})
    src = _resolve_source(source, format, params, identity)
    conversion = _conversion(profile, block_rows, page_bytes, page_rows, codecs)
    root = kernel.alias["nfs_cache_ensure_root"](
        str(cache_dir) if cache_dir is not None
        else kernel.alias["nfs_cache_default_root"]())
    if not force and verify == "stat":
        found = _stat_hit(kernel, root, src, conversion, touch=True)
        if found is not None:
            _apply_bound(kernel, root, found["key"], max_bytes)
            return _summary(root, found["key"],
                            Path(found["payload"]).parent, found["manifest"],
                            True, found["payload"])
    key_fields, sha = _prepare_fields(kernel, src, conversion, verify, identity)
    if not force:
        res = kernel.alias["nfs_cache_check"](str(root), key_fields,
                                             verify_data=False, touch=True)
        if res["hit"]:
            _apply_bound(kernel, root, res["key"], max_bytes)
            return _entry_from_check(root, res, True)
    base = None
    if incremental and not force:
        base = _find_append_base(kernel, root, src, key_fields)
    write = _write_prepared(kernel, src, sha, key_fields, conversion, metadata,
                            incremental=base)
    source_record = src.source_record(sha)
    producer = {"numfast": _pkg_version(), "cache_logic":
                kernel.alias["nfs_cache_version"]()["logic_version"]}
    kw = {}
    if max_bytes is not None:
        kw["max_bytes"] = int(max_bytes)
    if lock_timeout is not None:
        kw["lock_timeout"] = float(lock_timeout)
    man, was_hit = kernel.alias["nfs_cache_publish"](
        str(root), key_fields, write, source_record, producer,
        force=bool(force), **kw)
    payload = kernel.alias["nfs_cache_entry_dir"](str(root), man["key"]) \
        / man["prepared"]["data_file"]
    return _summary(root, man["key"], Path(payload).parent, man, was_hit,
                    payload)


def check(kernel, source, *, format=None, import_params=None, cache_dir=None,
          profile="fast", block_rows=None, page_bytes=None, page_rows=None,
          codecs=None, verify="content", identity=None, verify_data=False,
          probe=True):
    """Is the prepared entry for this source current? Read-only."""
    if verify not in ("content", "stat"):
        raise ValueError(
            f"cache: verify must be 'content' or 'stat', got {verify!r}")
    params = dict(import_params or {})
    src = _resolve_source(source, format, params, identity)
    conversion = _conversion(profile, block_rows, page_bytes, page_rows, codecs)
    root = str(cache_dir) if cache_dir is not None \
        else kernel.alias["nfs_cache_default_root"]()
    if verify == "stat":
        found = _stat_hit(kernel, root, src, conversion, touch=False)
        if found is not None:
            man = found["manifest"]
            out = {"hit": True, "key": found["key"], "reason": "hit-stat",
                   "cache_dir": root, "source": src.source_record(None)}
            out.update(_summary(root, found["key"],
                                Path(found["payload"]).parent, man, True,
                                found["payload"]))
            if probe:
                try:
                    _probe_entry(kernel, out)
                except Exception as e:  # noqa: BLE001
                    out["hit"] = False
                    out["reason"] = f"unreadable-payload: {e}"
            return out
    key_fields, sha = _prepare_fields(kernel, src, conversion, verify, identity)
    res = kernel.alias["nfs_cache_check"](root, key_fields,
                                         verify_data=bool(verify_data))
    out = {"hit": bool(res["hit"]), "key": res["key"],
           "reason": res["reason"], "cache_dir": root,
           "source": src.source_record(sha)}
    if res["hit"]:
        entry = _entry_from_check(root, res, True)
        out.update(entry)
        if probe:
            try:
                _probe_entry(kernel, entry)
            except Exception as e:  # noqa: BLE001 - report, never crash a check
                out["hit"] = False
                out["reason"] = f"unreadable-payload: {e}"
                out["probe_error"] = str(e)
    return out


def _probe_entry(kernel, entry):
    """Footer-only validation of a prepared payload against its manifest."""
    a = kernel.alias
    handle = a["nfs_snapshot_open"](str(entry["payload"]))
    try:
        info = a["nfs_snapshot_info"](handle)
    finally:
        a["nfs_snapshot_close"](handle)
    cols = [c["name"] for c in info["columns"]]
    want = [c["name"] for c in entry["columns"] or []]
    if cols != want:
        raise RuntimeError(
            f"payload columns {cols} != manifest {want}")
    if int(info["row_count"]) != int(entry["rows"]):
        raise RuntimeError(
            f"payload rows {info['row_count']} != manifest {entry['rows']}")
    if list(info["format_version"]) != list(entry["format_version"] or []):
        raise RuntimeError(
            f"payload format {info['format_version']} != manifest "
            f"{entry['format_version']}")
    return info


def open_cached(kernel, source, *, format=None, import_params=None,
                cache_dir=None, profile="fast", block_rows=None,
                page_bytes=None, page_rows=None, codecs=None, metadata=None,
                verify="content", force=False, max_bytes=None, identity=None,
                columns=None, rows=None, mmap=True, cache_bytes=None,
                nfs_verify=True, repair=True, incremental=False):
    """Prepare (or reuse) the entry, then open it as Series/Table/array."""
    entry = prepare(kernel, source, format=format,
                    import_params=import_params, cache_dir=cache_dir,
                    profile=profile, block_rows=block_rows,
                    page_bytes=page_bytes, page_rows=page_rows, codecs=codecs,
                    metadata=metadata, verify=verify, force=force,
                    max_bytes=max_bytes, identity=identity,
                    incremental=incremental)
    try:
        return _snapshot.open_file(kernel, entry["payload"], columns=columns,
                                   rows=rows, mmap=mmap,
                                   cache_bytes=cache_bytes, verify=nfs_verify)
    except Exception as first:  # noqa: BLE001 - a cache may always rebuild
        if not repair:
            raise
        kernel.alias["nfs_cache_clear"](entry["cache_dir"],
                                        key=entry["key"])
        entry = prepare(kernel, source, format=format,
                        import_params=import_params, cache_dir=cache_dir,
                        profile=profile, block_rows=block_rows,
                        page_bytes=page_bytes, page_rows=page_rows,
                        codecs=codecs, metadata=metadata, verify=verify,
                        force=True, max_bytes=max_bytes, identity=identity)
        try:
            return _snapshot.open_file(kernel, entry["payload"],
                                       columns=columns, rows=rows, mmap=mmap,
                                       cache_bytes=cache_bytes,
                                       verify=nfs_verify)
        except Exception as second:  # noqa: BLE001
            raise RuntimeError(
                "cache: the cached entry was unreadable and rebuilding it "
                f"did not help. First error: {first}; rebuild error: {second}"
            ) from second


def info(kernel, cache_dir=None, entries=True, limit=0):
    """Metadata and usage stats of the managed cache (read-only)."""
    root = str(cache_dir) if cache_dir is not None \
        else kernel.alias["nfs_cache_default_root"]()
    out = kernel.alias["nfs_cache_info"](root, entries=entries, limit=limit)
    out["version"] = kernel.alias["nfs_cache_version"]()
    return out


def clear(kernel, cache_dir=None, key=None, older_than=None):
    """Delete cache-owned entries only; never user NFS files."""
    root = str(cache_dir) if cache_dir is not None \
        else kernel.alias["nfs_cache_default_root"]()
    return kernel.alias["nfs_cache_clear"](root, key=key,
                                          older_than=older_than)


def evict(kernel, max_bytes, cache_dir=None, protect=None):
    """LRU-evict entries until the cache fits ``max_bytes``.

    ``None`` is unlimited, ``0`` clears all managed cache content (except
    ``protect``), a positive value evicts LRU entries until the payload
    total fits.
    """
    root = str(cache_dir) if cache_dir is not None \
        else kernel.alias["nfs_cache_default_root"]()
    limit = None if max_bytes is None else int(max_bytes)
    return kernel.alias["nfs_cache_evict"](root, limit, protect=protect)
