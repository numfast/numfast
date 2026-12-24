# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""NfsCache: managed persistent cache of prepared NumFast datasets.

This module owns the cache *mechanics* and nothing else: canonical cache
keys, the on-disk entry layout, atomic publication, validation, cross-process
locking, eviction and cleanup. It knows nothing about NFS, Table or Series --
the numfast adapter feeds it a write callback and plain metadata records, so
the same mechanics serve any prepared representation.

Layout under a cache root::

    <root>/.numfast-cache           marker: this directory is cache-owned
    <root>/entries/<k2>/<key>/      one entry, named by its full cache key
        manifest.json              the commit record (written last, atomically)
        data-<id>.nfs              immutable prepared payload(s)
    <root>/tmp/<id>/               in-progress writes (never valid entries)

Invariants:

* An entry is valid only when ``manifest.json`` parses, names this key, and
  its payload file exists with the recorded size. A half-written entry has no
  manifest, so it can never be mistaken for a finished one.
* Payload files are never overwritten: a new write lands under a new name and
  the manifest switches atomically. Readers that already resolved the old
  manifest keep their old file; unreferenced files are collected later.
* Every mutating operation on one entry holds that entry's lock (a real
  OS file lock, released by the OS if the process dies), so concurrent
  processes either wait or observe a complete entry, never a torn one.
* Cleanup only ever deletes inside a directory carrying the marker, so
  clearing the cache can never touch user data saved with ``nf.save``.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import threading
import time
import uuid
import weakref
from pathlib import Path

#: On-disk manifest layout version. A reader refuses a newer manifest.
CACHE_VERSION = 1

#: Version of the caching logic itself (key derivation, validation). It is
#: part of every key: bump it when the meaning of a stored entry changes.
CACHE_LOGIC_VERSION = 1

#: Marker file at the cache root; content identifies the directory owner.
MARKER_NAME = ".numfast-cache"
MARKER_KIND = "numfast-dataset-cache"

MANIFEST_NAME = "manifest.json"
ENTRIES_DIR = "entries"
TMP_DIR = "tmp"

#: Default lock wait and how long an unreferenced payload is kept before the
#: garbage collector may remove it (readers resolve the manifest first).
DEFAULT_LOCK_TIMEOUT = 120.0
DEFAULT_GC_GRACE = 3600.0
#: last_access is rewritten at most once per this many seconds.
TOUCH_INTERVAL = 3600.0

_HASH_CHUNK = 1 << 22


# -- errors -------------------------------------------------------------------

class CacheError(Exception):
    """A controlled cache failure with a user-facing message."""


class CacheMiss(CacheError):
    """No valid entry for the requested key (with a machine reason)."""

    def __init__(self, message, reason="absent"):
        super().__init__(message)
        self.reason = reason


class NotACacheDir(CacheError):
    """The directory is not cache-owned; refusing to adopt or clear it."""


# -- canonical data -----------------------------------------------------------

def canonical(obj):
    """Normalise an object to a JSON-stable value (dict order is irrelevant)."""
    if obj is None or isinstance(obj, (bool, str)):
        return obj
    if isinstance(obj, int):
        return int(obj)
    if isinstance(obj, float):
        if obj != obj or obj in (float("inf"), float("-inf")):
            raise CacheError(f"cache key: non-finite float {obj!r} is not a "
                             "stable parameter. Fix: pass a finite value.")
        return float(obj)
    if isinstance(obj, os.PathLike):
        return os.fspath(obj)
    if isinstance(obj, bytes):
        # Bytes are parameters too (rare): encode losslessly as hex.
        return {"__bytes__": obj.hex()}
    if isinstance(obj, (list, tuple)):
        return [canonical(v) for v in obj]
    if isinstance(obj, (set, frozenset)):
        return {"__set__": sorted(canonical(v) for v in obj)}
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            if not isinstance(k, str):
                raise CacheError(
                    f"cache key: dict key {k!r} is {type(k).__name__}; keys "
                    "must be strings so the canonical form is stable.")
            out[k] = canonical(v)
        return out
    raise CacheError(
        f"cache key: value of type {type(obj).__name__} has no canonical "
        f"form ({obj!r}). Fix: pass JSON-like parameters.")


def canonical_json(obj):
    """Deterministic UTF-8 JSON bytes (sorted keys, no whitespace)."""
    return json.dumps(canonical(obj), sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False).encode("utf-8")


def digest(obj):
    """SHA-256 hex of the canonical JSON form of ``obj``."""
    import hashlib
    return hashlib.sha256(canonical_json(obj)).hexdigest()


def file_digest(path, chunk=_HASH_CHUNK):
    """(size, sha256 hex) of a file, read once in bounded chunks."""
    import hashlib
    h = hashlib.sha256()
    size = 0
    with open(path, "rb") as fh:
        while True:
            b = fh.read(chunk)
            if not b:
                break
            size += len(b)
            h.update(b)
    return size, h.hexdigest()


# -- cache root ---------------------------------------------------------------

def default_root():
    """Where the managed cache lives when the caller names no directory.

    The dataset cache has its own directory under the NumFast cache root:
    ``<root>/cache/datasets``, where ``<root>`` is ``NUMFAST_CACHE_DIR``
    when set, else ``%LOCALAPPDATA%\\numfast`` on Windows or
    ``$XDG_CACHE_HOME/numfast`` (``~/.cache/numfast``) elsewhere. Keeping
    the dataset cache in its own subdirectory keeps it disjoint from the
    other caches in that root (``import-guard/``, ``adaptive/``), so they
    can never make the dataset cache root look like a foreign non-empty
    directory.

    Backward compatibility: a ``NUMFAST_CACHE_DIR`` directory that itself
    carries the ``.numfast-cache`` marker was the dataset cache root in
    older versions; it keeps being used as-is so existing caches survive.
    """
    env = os.environ.get("NUMFAST_CACHE_DIR")
    if env:
        root = Path(env).expanduser()
        if (root / MARKER_NAME).is_file():
            return str(root)
        return str(root / "cache" / "datasets")
    if os.name == "nt":
        base = os.environ.get("LOCALAPPDATA") or str(
            Path.home() / "AppData" / "Local")
    else:
        base = os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
    return str(Path(base) / "numfast" / "cache" / "datasets")


def _marker_record():
    return {"kind": MARKER_KIND, "cache_version": CACHE_VERSION,
            "logic_version": CACHE_LOGIC_VERSION}


def ensure_root(root):
    """Create/validate a cache root; returns the Path.

    A directory without the marker is adopted only when it is empty or does
    not exist. A foreign non-empty directory is refused, never claimed. The
    marker is created with O_EXCL, so concurrent processes converge on one
    owner instead of one of them refusing the directory the other created.
    """
    p = Path(root).expanduser()
    if p.exists() and not p.is_dir():
        raise NotACacheDir(
            f"cache: {p} exists and is not a directory. Fix: pass a "
            "directory path (or let it default).")
    marker = p / MARKER_NAME
    for _ in range(50):
        try:
            raw = marker.read_text(encoding="utf-8")
        except FileNotFoundError:
            raw = None
        except OSError:
            # Windows can transiently deny an open while another process
            # replaces the marker; that is a race, not a foreign directory.
            time.sleep(0.01)
            continue
        if raw is not None:
            try:
                rec = json.loads(raw)
            except ValueError as e:
                raise NotACacheDir(
                    f"cache: marker {marker} is unreadable ({e}). Fix: remove "
                    "the directory or point cache_dir at a fresh one.") from None
            if not isinstance(rec, dict) or rec.get("kind") != MARKER_KIND:
                raise NotACacheDir(
                    f"cache: {p} carries a marker that is not a NumFast cache "
                    f"marker. Fix: choose another directory.")
            try:
                marker_version = int(rec.get("cache_version", 0))
            except (TypeError, ValueError):
                raise NotACacheDir(
                    f"cache: marker {marker} has a non-numeric cache_version "
                    f"({rec.get('cache_version')!r}). Fix: remove the "
                    "directory or point cache_dir at a fresh one.") from None
            if marker_version > CACHE_VERSION:
                raise CacheError(
                    f"cache: {p} was written by a newer cache layout "
                    f"(v{rec.get('cache_version')} > v{CACHE_VERSION}). Fix: "
                    "upgrade numfast or use another cache_dir.")
            (p / ENTRIES_DIR).mkdir(exist_ok=True)
            (p / TMP_DIR).mkdir(exist_ok=True)
            return p
        p.mkdir(parents=True, exist_ok=True)
        foreign = [x.name for x in p.iterdir()
                   if x.name != MARKER_NAME
                   and not x.name.startswith(MARKER_NAME + ".tmp-")]
        if foreign:
            if marker.exists():
                continue  # another process initialised it concurrently
            raise NotACacheDir(
                f"cache: {p} is not empty and has no {MARKER_NAME} marker; "
                "refusing to adopt it. Fix: pass an empty or new directory "
                "(or the default cache dir).")
        # The marker itself is published atomically (full content, then
        # rename): a concurrent reader never sees a half-written marker.
        _atomic_write_bytes(marker, json.dumps(
            _marker_record(), indent=1, sort_keys=True).encode("utf-8")
            + b"\n")
        (p / ENTRIES_DIR).mkdir(exist_ok=True)
        (p / TMP_DIR).mkdir(exist_ok=True)
        return p
    raise CacheError(f"cache: could not initialise {p} (concurrent churn)")


def verify_root(root):
    """Validate an existing cache root without creating anything."""
    p = Path(root).expanduser()
    marker = p / MARKER_NAME
    if not marker.is_file():
        raise NotACacheDir(
            f"cache: {p} is not a NumFast cache directory (no "
            f"{MARKER_NAME} marker). Fix: clearing only ever touches a "
            "cache-owned directory; pass the real cache_dir.")
    try:
        rec = json.loads(marker.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise NotACacheDir(
            f"cache: marker {marker} is unreadable ({e})") from None
    if not isinstance(rec, dict) or rec.get("kind") != MARKER_KIND:
        raise NotACacheDir(f"cache: {p} is not a NumFast cache directory")
    return p


# -- atomic file helpers ------------------------------------------------------

def _fsync_dir(path):
    if os.name == "nt":
        return
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def _atomic_write_bytes(path, payload, fsync=True):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp-{os.getpid()}-{uuid.uuid4().hex[:8]}")
    try:
        with open(tmp, "wb") as fh:
            fh.write(payload)
            fh.flush()
            if fsync:
                os.fsync(fh.fileno())
        # Windows refuses to replace a file another process has open for
        # reading (no FILE_SHARE_DELETE in Python's open). Readers are
        # short-lived, so a bounded retry turns that race into a wait
        # instead of a failed publish.
        last = None
        for attempt in range(200):
            try:
                os.replace(tmp, path)
                last = None
                break
            except PermissionError as e:
                last = e
                time.sleep(0.01)
        if last is not None:
            raise last
        if fsync:
            _fsync_dir(path.parent)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def _atomic_write_json(path, obj, fsync=True):
    _atomic_write_bytes(path, json.dumps(obj, indent=1, sort_keys=True)
                        .encode("utf-8") + b"\n", fsync=fsync)


# -- locks --------------------------------------------------------------------

#: Per-path in-process locks, held weakly: an entry that is no longer in use
#: disappears instead of growing the map for the life of the process. A
#: waiter keeps its lock object alive through its own EntryLock, so the lock
#: can never be collected while someone is blocked on it.
_local_locks = weakref.WeakValueDictionary()
_local_guard = threading.Lock()


def _local_lock(path):
    with _local_guard:
        lock = _local_locks.get(path)
        if lock is None:
            lock = threading.Lock()
            _local_locks[path] = lock
        return lock


def _os_lock(fh, blocking):
    if os.name == "nt":
        import msvcrt
        fh.seek(0)
        try:
            msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK if not blocking
                           else msvcrt.LK_LOCK, 1)
            return
        except OSError:
            raise OSError("locked") from None
    import fcntl
    flags = fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB)
    fcntl.flock(fh.fileno(), flags)


def _os_unlock(fh):
    if os.name == "nt":
        import msvcrt
        fh.seek(0)
        try:
            msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
        except OSError:
            pass
        return
    import fcntl
    try:
        fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
    except OSError:
        pass


class EntryLock:
    """Exclusive lock for one cache entry, across threads and processes.

    The OS releases the file lock when the process dies, so there are no
    stale locks to guess about: a crashed writer never blocks the next one
    forever. The lock file sits NEXT TO the entry directory, not inside it,
    so a held lock never prevents the entry itself from being renamed away.

    ``create=False`` refuses to create the entry directory (a maintenance
    operation on an existing entry must never resurrect an evicted one).
    """

    def __init__(self, entry_dir, timeout=DEFAULT_LOCK_TIMEOUT, create=True):
        self.entry_dir = Path(entry_dir)
        self.lock_path = (self.entry_dir.parent /
                          (self.entry_dir.name + ".lock"))
        self.timeout = float(timeout)
        self.create = bool(create)
        self._fh = None
        self._local = _local_lock(str(self.lock_path))
        self.acquired = False

    def acquire(self):
        if self.acquired:
            return self
        if self.create:
            self.entry_dir.mkdir(parents=True, exist_ok=True)
        elif not self.lock_path.parent.is_dir():
            raise CacheError(
                f"cache: entry {self.entry_dir.name} no longer exists "
                "(its directory was removed)")
        deadline = time.monotonic() + self.timeout
        while True:
            if self._local.acquire(timeout=max(0.0, deadline - time.monotonic())):
                try:
                    fh = open(self.lock_path, "a+b")
                    if fh.tell() == 0:
                        fh.write(b"\0")
                        fh.flush()
                    _os_lock(fh, blocking=False)
                    self._fh = fh
                    self.acquired = True
                    return self
                except OSError:
                    try:
                        fh.close()
                    except Exception:
                        pass
                    self._local.release()
            if time.monotonic() >= deadline:
                raise CacheError(
                    f"cache: entry {self.entry_dir.name} stayed locked for "
                    f"{self.timeout:.0f}s. Fix: another process is using it; "
                    "retry later or raise the timeout.")
            time.sleep(0.02)

    def release(self):
        if not self.acquired:
            return
        try:
            _os_unlock(self._fh)
        finally:
            try:
                self._fh.close()
            except Exception:
                pass
            self._fh = None
            self.acquired = False
            self._local.release()

    def __enter__(self):
        return self.acquire()

    def __exit__(self, exc_type, exc, tb):
        self.release()
        return False


def try_lock(entry_dir):
    """Non-blocking entry lock, or None when someone else holds it."""
    lock = EntryLock(entry_dir, timeout=0)
    try:
        return lock.acquire()
    except CacheError:
        return None


# -- entries ------------------------------------------------------------------

def entry_dir_for(root, key):
    key = str(key)
    if len(key) < 4 or any(c not in "0123456789abcdef" for c in key):
        raise CacheError(f"cache: {key!r} is not a cache key")
    return Path(root) / ENTRIES_DIR / key[:2] / key


def _safe_payload_name(name):
    if not isinstance(name, str) or not name:
        return False
    p = Path(name)
    return (p.name == name and not p.is_absolute()
            and ".." not in p.parts and p.parts and len(p.parts) == 1)


def _inside(base, candidate):
    try:
        Path(candidate).resolve().relative_to(Path(base).resolve())
        return True
    except ValueError:
        return False


_REQUIRED_MANIFEST = ("cache_version", "key", "key_fields", "source",
                      "prepared", "producer", "created_at", "last_access",
                      "access_count")
_REQUIRED_PREPARED = ("data_file", "data_bytes", "data_sha256", "format",
                      "format_version", "object", "rows", "columns", "profile")


def _corrupt(field, value, want):
    return CacheMiss(
        f"cache: manifest field {field} is {type(value).__name__} "
        f"({value!r}), expected {want}", reason="corrupt-manifest")


def _manifest_int(value, field, minimum=None):
    """Strict JSON integer: wrong types are a corrupt manifest, not a crash."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise _corrupt(field, value, "an integer")
    if minimum is not None and value < minimum:
        raise _corrupt(field, value, f"an integer >= {minimum}")
    return value


def _manifest_number(value, field):
    """Strict finite JSON number (int or float, never bool/NaN/Inf)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise _corrupt(field, value, "a number")
    out = float(value)
    if not math.isfinite(out):
        raise _corrupt(field, value, "a finite number")
    return out


def _manifest_str(value, field):
    if not isinstance(value, str):
        raise _corrupt(field, value, "a string")
    return value


def _manifest_dict(value, field):
    if not isinstance(value, dict):
        raise _corrupt(field, value, "an object")
    return value


def _manifest_list(value, field):
    if not isinstance(value, list):
        raise _corrupt(field, value, "a list")
    return value


def read_manifest(entry_dir):
    """Parsed manifest dict, or raise CacheMiss with a file-level reason.

    Every field the cache later parses or indexes is type-checked here, so a
    manifest with wrong-typed JSON (``cache_version: "x"``, ``data_bytes:
    null``, ``columns: "..."``) is a miss that is rebuilt, never a crash.
    """
    path = Path(entry_dir) / MANIFEST_NAME
    try:
        raw = path.read_bytes()
    except FileNotFoundError:
        raise CacheMiss(f"cache: no manifest in {entry_dir}",
                        reason="no-manifest") from None
    except OSError as e:
        raise CacheMiss(f"cache: manifest unreadable ({e})",
                        reason="unreadable-manifest") from None
    try:
        man = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as e:
        raise CacheMiss(f"cache: manifest is not valid JSON ({e})",
                        reason="corrupt-manifest") from None
    if not isinstance(man, dict):
        raise CacheMiss("cache: manifest is not an object",
                        reason="corrupt-manifest")
    missing = [k for k in _REQUIRED_MANIFEST if k not in man]
    if missing:
        raise CacheMiss(f"cache: manifest misses {missing}",
                        reason="corrupt-manifest")
    version = _manifest_int(man["cache_version"], "cache_version")
    if version != CACHE_VERSION:
        raise CacheMiss(
            f"cache: entry layout v{version} != v{CACHE_VERSION}",
            reason="cache-version")
    _manifest_str(man["key"], "key")
    _manifest_dict(man["key_fields"], "key_fields")
    _manifest_dict(man["source"], "source")
    _manifest_dict(man["producer"], "producer")
    _manifest_number(man["created_at"], "created_at")
    _manifest_number(man["last_access"], "last_access")
    _manifest_int(man["access_count"], "access_count", minimum=0)
    prepared = _manifest_dict(man["prepared"], "prepared")
    missing = [k for k in _REQUIRED_PREPARED if k not in prepared]
    if missing:
        raise CacheMiss(f"cache: manifest prepared misses {missing}",
                        reason="corrupt-manifest")
    if not _safe_payload_name(prepared["data_file"]):
        raise CacheMiss(
            f"cache: payload name {prepared['data_file']!r} is not a plain "
            "file name", reason="corrupt-manifest")
    _manifest_int(prepared["data_bytes"], "prepared.data_bytes", minimum=0)
    _manifest_str(prepared["data_sha256"], "prepared.data_sha256")
    _manifest_str(prepared["format"], "prepared.format")
    _manifest_list(prepared["format_version"], "prepared.format_version")
    _manifest_str(prepared["object"], "prepared.object")
    _manifest_int(prepared["rows"], "prepared.rows", minimum=0)
    _manifest_list(prepared["columns"], "prepared.columns")
    _manifest_str(prepared["profile"], "prepared.profile")
    return man


def validate_entry(entry_dir, key=None, verify_data=False):
    """(manifest, payload_path) for a valid entry, or raise CacheMiss.

    A valid entry has a parseable manifest, the expected key, and a payload
    inside the entry directory whose size matches. ``verify_data`` also
    re-hashes the payload (used by explicit freshness checks, not every open).
    """
    entry_dir = Path(entry_dir)
    man = read_manifest(entry_dir)
    if key is not None and man["key"] != key:
        raise CacheMiss(
            f"cache: entry {entry_dir.name} holds key {man['key']}",
            reason="key-mismatch")
    payload = entry_dir / man["prepared"]["data_file"]
    if not _inside(entry_dir, payload):
        raise CacheMiss("cache: payload escapes the entry directory",
                        reason="corrupt-manifest")
    try:
        st = payload.stat()
    except OSError:
        raise CacheMiss(
            f"cache: payload {payload.name} is missing",
            reason="missing-payload") from None
    try:
        want_bytes = int(man["prepared"]["data_bytes"])
    except (KeyError, TypeError, ValueError):
        raise CacheMiss("cache: manifest data_bytes is not a number",
                        reason="corrupt-manifest") from None
    if not st.st_size == want_bytes:
        raise CacheMiss(
            f"cache: payload is {st.st_size} bytes, manifest says "
            f"{man['prepared']['data_bytes']}", reason="truncated-payload")
    if verify_data:
        size, sha = file_digest(payload)
        if sha != man["prepared"]["data_sha256"]:
            raise CacheMiss("cache: payload content hash differs from the "
                            "manifest", reason="corrupt-payload")
    return man, payload


def check(root, key_fields, verify_data=False, touch=False):
    """Look one key up without writing anything (unless ``touch`` is asked).

    Returns ``{"hit": bool, "key", "reason", "entry_dir", "manifest"}``;
    ``manifest`` is None on a miss. Never raises for a missing entry.
    """
    key = digest(key_fields)
    entry_dir = entry_dir_for(root, key)
    try:
        man, payload = validate_entry(entry_dir, key=key,
                                      verify_data=verify_data)
    except CacheMiss as e:
        return {"hit": False, "key": key, "reason": e.reason,
                "entry_dir": str(entry_dir), "manifest": None}
    if man["key_fields"] != canonical(key_fields):
        return {"hit": False, "key": key, "reason": "stale-key-fields",
                "entry_dir": str(entry_dir), "manifest": man}
    if touch:
        touch_entry(entry_dir, man)
    return {"hit": True, "key": key, "reason": "hit",
            "entry_dir": str(entry_dir), "manifest": man,
            "payload": str(payload)}


def open_entry(root, key_fields, verify_data=False, touch=True):
    """(manifest, payload_path) of a valid entry; retries once around a
    concurrent republication (manifest replaced between read and open)."""
    key = digest(key_fields)
    entry_dir = entry_dir_for(root, key)
    last = None
    for _ in range(2):
        try:
            man, payload = validate_entry(entry_dir, key=key,
                                          verify_data=verify_data)
        except CacheMiss as e:
            # A publisher may have replaced the manifest (and renamed the
            # old payload away) between our read and our stat: one retry
            # sees the new complete entry instead of a spurious miss.
            last = e
            continue
        if man["key_fields"] != canonical(key_fields):
            raise CacheMiss("cache: entry key fields differ",
                            reason="stale-key-fields")
        if touch:
            touch_entry(entry_dir, man)
        return man, payload
    raise last or CacheMiss("cache: entry vanished during open",
                            reason="absent")


def _clean_manifest_tmp(entry_dir):
    """Drop temp manifests left by a writer that crashed before its rename.

    Only called while the entry lock is held: no live writer can own one of
    these files then, and a leftover would otherwise stay forever.
    """
    for p in Path(entry_dir).glob(MANIFEST_NAME + ".tmp-*"):
        try:
            p.unlink()
        except OSError:
            pass


def _touch_locked(entry_dir, interval):
    """Refresh usage fields of the CURRENT manifest; caller holds the lock.

    The manifest is re-read here and the increment merged into it, so a
    touch never writes back a stale copy: a concurrent publication or a
    concurrent touch is either seen (and preserved) or waits for the lock.
    """
    entry_dir = Path(entry_dir)
    try:
        current = read_manifest(entry_dir)
    except CacheMiss:
        return False
    now = time.time()
    try:
        last = float(current.get("last_access") or 0)
        count = int(current.get("access_count") or 0)
    except (TypeError, ValueError):
        # A wrong-typed usage field only ages the LRU order: never crash an
        # otherwise valid open because of it.
        return False
    if interval is not None and now - last < float(interval):
        return False
    current["last_access"] = now
    current["access_count"] = count + 1
    _clean_manifest_tmp(entry_dir)
    try:
        _atomic_write_json(entry_dir / MANIFEST_NAME, current, fsync=False)
        return True
    except OSError:
        # The entry may have been evicted concurrently; a lost touch is
        # harmless (only LRU order ages).
        return False


def touch_entry(entry_dir, man=None, interval=TOUCH_INTERVAL, locked=False):
    """Refresh last_access/access_count at most once per interval.

    Every manifest update is a read-modify-write and is serialised by the
    same per-entry OS lock used for publication (Windows ``msvcrt.locking``
    / POSIX ``flock``). ``locked=True`` is only for a caller that already
    holds that entry's lock (the publisher). ``man`` is accepted for
    backward compatibility; the manifest on disk is authoritative.
    """
    entry_dir = Path(entry_dir)
    if not (entry_dir / MANIFEST_NAME).is_file():
        return False
    if locked:
        return _touch_locked(entry_dir, interval)
    try:
        with EntryLock(entry_dir, create=False):
            return _touch_locked(entry_dir, interval)
    except CacheError:
        return False


def invalidate(entry_dir):
    """Remove the commit record: the entry stops being valid immediately."""
    path = Path(entry_dir) / MANIFEST_NAME
    try:
        path.unlink()
        return True
    except FileNotFoundError:
        return False


def _collect_payloads(entry_dir, man, grace=DEFAULT_GC_GRACE):
    """Remove payload files no manifest references and older than grace."""
    keep = man["prepared"]["data_file"] if man else None
    now = time.time()
    removed = []
    for p in Path(entry_dir).glob("data-*"):
        if p.name == keep:
            continue
        try:
            if now - p.stat().st_mtime < grace:
                continue
            p.unlink()
            removed.append(p.name)
        except OSError:
            continue
    return removed


def publish(root, key_fields, write_fn, source, producer,
            max_bytes=None, lock_timeout=DEFAULT_LOCK_TIMEOUT,
            force=False):
    """Create (or return) the entry for ``key_fields``.

    ``write_fn(staging_dir)`` must write the prepared payload into the
    staging directory and return a record with at least::

        {"data_path": <path>, "prepared": {...}, "producer": {...}}

    The payload is moved into the entry directory under a fresh immutable
    name and the manifest is written last: the entry becomes visible only
    when it is complete. Returns ``(manifest, hit)`` where ``hit`` is True
    when a valid entry already existed and ``write_fn`` was not called.
    ``force`` invalidates an existing entry first (a rebuild of a corrupt
    entry), while still keeping the old payload until garbage collection.

    ``max_bytes`` bounds the cache after a publication: ``None`` is
    unlimited, ``0`` keeps only the entry just published, a positive value
    LRU-evicts until the payload total fits (the published entry is never
    evicted, even when it alone exceeds the bound).
    """
    key_fields = canonical(key_fields)
    key = digest(key_fields)
    root = Path(root)
    entry_dir = entry_dir_for(root, key)
    entry_dir.parent.mkdir(parents=True, exist_ok=True)
    with EntryLock(entry_dir, timeout=lock_timeout):
        entry_dir.mkdir(parents=True, exist_ok=True)
        if force:
            invalidate(entry_dir)
        try:
            man, _ = validate_entry(entry_dir, key=key, verify_data=False)
            if man["key_fields"] == key_fields:
                touch_entry(entry_dir, man, locked=True)
                return man, True
        except CacheMiss:
            pass
        staging = root / TMP_DIR / f"{os.getpid()}-{uuid.uuid4().hex}"
        staging.mkdir(parents=True, exist_ok=False)
        try:
            try:
                info = write_fn(staging)
            except BaseException:
                # Nothing was published: drop the empty entry shell so a
                # failed write leaves no misleading directory behind.
                try:
                    if not (entry_dir / MANIFEST_NAME).exists():
                        entry_dir.rmdir()
                except OSError:
                    pass
                raise
            data_path = Path(info["data_path"])
            if not _inside(staging, data_path) or not data_path.is_file():
                raise CacheError(
                    f"cache: write callback returned {data_path} outside its "
                    "staging directory")
            size, sha = file_digest(data_path)
            data_name = f"data-{sha[:16]}.nfs"
            target = entry_dir / data_name
            if target.exists():
                # The name is content-derived: an existing file with this
                # name should already be the same bytes. If it is not (a
                # corrupted payload from an earlier write), it must not
                # silently satisfy this publication.
                try:
                    same = file_digest(target)[1] == sha
                except OSError:
                    same = False
                if not same:
                    try:
                        os.replace(data_path, target)
                    except OSError:
                        # A reader still has it open (Windows): publish
                        # under a unique name instead of overwriting.
                        target = entry_dir / (
                            f"data-{sha[:16]}-{uuid.uuid4().hex[:8]}.nfs")
                        os.replace(data_path, target)
            else:
                os.replace(data_path, target)
            data_name = target.name
            _fsync_dir(entry_dir)
            prepared = dict(info.get("prepared") or {})
            prepared.update(data_file=data_name, data_bytes=size,
                            data_sha256=sha)
            now = time.time()
            manifest = {
                "cache_version": CACHE_VERSION,
                "key": key,
                "key_fields": key_fields,
                "source": canonical(source),
                "prepared": prepared,
                "producer": {**canonical(info.get("producer") or {}),
                             **canonical(producer)},
                "created_at": now,
                "last_access": now,
                "access_count": 0,
            }
            _atomic_write_json(entry_dir / MANIFEST_NAME, manifest)
            _collect_payloads(entry_dir, manifest)
            if max_bytes is not None:
                evict(root, max_bytes, protect=key)
            return manifest, False
        finally:
            shutil.rmtree(staging, ignore_errors=True)


# -- inspection / maintenance -------------------------------------------------

def _entry_manifests(root):
    entries = Path(root) / ENTRIES_DIR
    if not entries.is_dir():
        return []
    out = []
    for p in sorted(entries.glob("*/*")):
        if not p.is_dir():
            continue
        try:
            man = read_manifest(p)
            man, payload = validate_entry(p, verify_data=False)
        except CacheMiss:
            out.append({"entry_dir": str(p), "valid": False, "manifest": None})
            continue
        out.append({"entry_dir": str(p), "valid": True, "manifest": man,
                    "payload": str(payload)})
    return out


def info(root=None, entries=True, limit=0):
    """Aggregate metadata and usage stats of the cache (read-only)."""
    root = str(root or default_root())
    p = Path(root)
    out = {"root": root, "exists": p.exists(),
           "cache_version": CACHE_VERSION,
           "logic_version": CACHE_LOGIC_VERSION,
           "entries": [], "entry_count": 0, "valid_entries": 0,
           "invalid_entries": 0, "total_bytes": 0, "tmp_bytes": 0}
    if not p.exists():
        return out
    tmp = p / TMP_DIR
    if tmp.is_dir():
        out["tmp_bytes"] = sum(f.stat().st_size for f in tmp.rglob("*")
                               if f.is_file())
    found = _entry_manifests(p)
    out["entry_count"] = len(found)
    rows = []
    for item in found:
        if not item["valid"]:
            out["invalid_entries"] += 1
            continue
        man = item["manifest"]
        try:
            data_bytes = int(man["prepared"]["data_bytes"])
        except (KeyError, TypeError, ValueError):
            out["invalid_entries"] += 1
            continue
        out["valid_entries"] += 1
        out["total_bytes"] += data_bytes
        rows.append({
            "key": man["key"],
            "entry_dir": item["entry_dir"],
            "payload": item["payload"],
            "key_fields": man["key_fields"],
            "bytes": data_bytes,
            "rows": man["prepared"].get("rows"),
            "columns": man["prepared"].get("columns"),
            "object": man["prepared"].get("object"),
            "profile": man["prepared"].get("profile"),
            "source": man["source"],
            "created_at": man["created_at"],
            "last_access": man["last_access"],
            "access_count": man["access_count"],
        })
    def _lru_key(r):
        try:
            last = float(r.get("last_access") or 0)
        except (TypeError, ValueError):
            last = 0.0
        return (-last, str(r.get("key")))

    rows.sort(key=_lru_key)
    if entries:
        out["entries"] = rows if not limit else rows[:int(limit)]
    return out


def _remove_entry(root, entry_dir):
    """Remove one entry from the namespace atomically, or leave it intact.

    The directory is renamed into ``tmp/`` first: readers either see the
    whole entry or none. On Windows the rename fails while a reader still
    has the payload open, so nothing is half-deleted; on POSIX open readers
    keep their file alive after the unlink. Returns (removed, bytes).
    """
    entry_dir = Path(entry_dir)
    trash = Path(root) / TMP_DIR / f"trash-{uuid.uuid4().hex}"
    try:
        os.rename(entry_dir, trash)
    except OSError:
        return False, 0
    size = 0
    try:
        size = sum(f.stat().st_size for f in trash.rglob("*") if f.is_file())
    except OSError:
        pass
    shutil.rmtree(trash, ignore_errors=True)
    return True, size


def clear(root=None, key=None, older_than=None, keep_tmp_grace=DEFAULT_GC_GRACE):
    """Delete cache-owned entries (and stale staging dirs) under ``root``.

    Only ever deletes inside a directory carrying the cache marker; entries
    currently locked by another process (or still open by a reader on
    Windows) are skipped, not forced. Returns counts and freed bytes.
    """
    root = Path(root or default_root()).expanduser()
    if not root.exists():
        return {"root": str(root), "removed_entries": 0, "skipped_locked": 0,
                "skipped_filter": 0, "freed_bytes": 0, "removed_tmp": 0,
                "tmp_bytes": 0}
    root = verify_root(root)
    now = time.time()
    out = {"root": str(root), "removed_entries": 0, "skipped_locked": 0,
           "skipped_filter": 0, "freed_bytes": 0, "removed_tmp": 0,
           "tmp_bytes": 0}
    entries = root / ENTRIES_DIR
    if entries.is_dir():
        for p in sorted(entries.glob("*/*")):
            if not p.is_dir():
                continue
            if key is not None and p.name != key:
                continue
            try:
                man = read_manifest(p)
            except CacheMiss:
                man = None
            if older_than is not None:
                try:
                    age_ref = (float(man.get("last_access") or 0) if man
                               else p.stat().st_mtime)
                except (TypeError, ValueError, OSError):
                    age_ref = 0.0  # unreadable usage: treat as old, not crash
                if now - age_ref < float(older_than):
                    out["skipped_filter"] += 1
                    continue
            lock = try_lock(p)
            if lock is None:
                out["skipped_locked"] += 1
                continue
            try:
                removed, size = _remove_entry(root, p)
                if removed:
                    out["removed_entries"] += 1
                    out["freed_bytes"] += size
                else:
                    out["skipped_locked"] += 1
            finally:
                lock.release()
    tmp = root / TMP_DIR
    if tmp.is_dir():
        for d in sorted(tmp.iterdir()):
            try:
                if now - d.stat().st_mtime < keep_tmp_grace:
                    out["tmp_bytes"] += sum(
                        f.stat().st_size for f in d.rglob("*") if f.is_file())
                    continue
                shutil.rmtree(d, ignore_errors=True)
                if not d.exists():
                    out["removed_tmp"] += 1
            except OSError:
                continue
    return out


def _payload_bytes(manifest):
    """Manifest payload size, or None when the field is not a usable int."""
    try:
        return int(manifest["prepared"]["data_bytes"])
    except (KeyError, TypeError, ValueError):
        return None


def _valid_total(root):
    total = 0
    for i in _entry_manifests(root):
        if not i["valid"]:
            continue
        n = _payload_bytes(i["manifest"])
        if n is not None:
            total += n
    return total


def evict(root, max_bytes, protect=None):
    """LRU-evict whole entries until the cache's payload total fits.

    ``max_bytes=None`` means unlimited (nothing is evicted). ``0`` is a
    zero budget: every entry directory, valid or not, is removed except
    ``protect`` -- the whole managed cache content is cleared. A positive
    budget evicts least-recently-used valid entries until the payload total
    fits; ``protect`` (the entry being published) is never evicted, even
    when it alone exceeds the budget. Locked entries are skipped, never
    forced. Returns what happened, never a silent guess.
    """
    root = Path(root)
    limit = None if max_bytes is None else int(max_bytes)
    out = {"max_bytes": limit, "bytes_before": 0, "bytes_after": 0,
           "evicted": [], "skipped_locked": []}
    found = _entry_manifests(root)
    valid = [i for i in found if i["valid"] and _payload_bytes(i["manifest"])
             is not None]
    total = sum(_payload_bytes(i["manifest"]) for i in valid)
    out["bytes_before"] = total
    if limit is None:
        out["bytes_after"] = total
        return out
    if limit == 0:
        # Zero budget: nothing is retained except the protected entry. This
        # also removes invalid entry shells that a positive LRU sweep (which
        # only counts valid entries) deliberately leaves to cache_clear.
        entries = root / ENTRIES_DIR
        for p in sorted(entries.glob("*/*")) if entries.is_dir() else []:
            if not p.is_dir():
                continue
            key = p.name
            if protect is not None and key == protect:
                continue
            lock = try_lock(p)
            if lock is None:
                out["skipped_locked"].append(key)
                continue
            try:
                removed, _ = _remove_entry(root, p)
            finally:
                lock.release()
            if removed:
                out["evicted"].append(key)
            else:
                out["skipped_locked"].append(key)
        out["bytes_after"] = _valid_total(root)
        return out
    if total <= limit:
        out["bytes_after"] = total
        return out

    def _lru_key(i):
        try:
            last = float(i["manifest"].get("last_access") or 0)
        except (TypeError, ValueError):
            last = 0.0
        return (last, str(i["manifest"].get("key")))

    valid.sort(key=_lru_key)
    for item in valid:
        if total <= limit:
            break
        man = item["manifest"]
        if protect is not None and man["key"] == protect:
            continue
        p = Path(item["entry_dir"])
        lock = try_lock(p)
        if lock is None:
            out["skipped_locked"].append(man["key"])
            continue
        try:
            size = int(man["prepared"]["data_bytes"])
            removed, _ = _remove_entry(root, p)
            if not removed:
                out["skipped_locked"].append(man["key"])
                continue
            total -= size
            out["evicted"].append(man["key"])
        finally:
            lock.release()
    out["bytes_after"] = total
    return out


def version_info():
    """The cache's own identity: layout, logic and default location."""
    return {"cache_version": CACHE_VERSION,
            "logic_version": CACHE_LOGIC_VERSION,
            "default_root": default_root(),
            "manifest": MANIFEST_NAME,
            "marker": MARKER_NAME}
