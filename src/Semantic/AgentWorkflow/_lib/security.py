# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""Security and trust for declarative tasks.

A Task Specification is DATA written by an agent, so it is treated like any
other untrusted input: its byte size is bounded BEFORE it is parsed, the
parsed value is bounded in depth, node count, container width, string length
and total string bytes, operations and graph edges are capped, and every file
operation goes through one path policy that resolves symlinks before the
containment check and re-checks the target immediately before a write.

This is NOT a sandbox. The task still runs inside an ordinary Python
process with the caller's credentials; the trusted boundaries are:

* the Python interpreter and the modules it imports (numfast, the stdlib,
  numpy/pandas/pyarrow if installed);
* the process's OS identity -- file permissions are the operating system's,
  not this module's;
* the caller-provided root policy: roots handed in by the embedding
  application are the real boundary, a root list inside an untrusted
  specification is only a request;
* the CSV/Parquet/NFS readers themselves, which are trusted to be correct;
* the source bytes: this module bounds and validates paths, it cannot make
  a hostile file harmless to a parser bug.

What it does guarantee: no path is opened outside the effective roots, no
device-namespace or reserved name is opened, a symlink cannot escape a root,
a spec cannot be huge/deep/wide enough to exhaust memory before validation,
and a write is atomic and re-checked after the policy decision.
"""

from __future__ import annotations

import json
import math
import os
import tempfile

#: Hard limits applied before any work starts.
LIMITS = {
    "max_spec_bytes": 4 << 20,
    "max_json_depth": 32,
    "max_json_nodes": 100_000,
    "max_array_items": 10_000,
    "max_object_keys": 1_000,
    "max_string": 4096,
    "max_total_string_bytes": 8 << 20,
    "max_operations": 64,
    "max_graph_edges": 64,
    "max_columns": 4096,
    "max_rows": 100_000_000,
    "max_memory_bytes": 64 << 30,
    "max_relation_tables": 32,
    "max_allowed_roots": 32,
    "max_file_ops": 256,
    "max_parameter_bytes": 1 << 20,
    "max_expected_result_bytes": 8 << 20,
    "max_expected_values": 100_000,
}

#: Path names that are never data files, whatever a spec says.
_BLOCKED_NAMES = {"con", "prn", "aux", "nul", *(f"com{i}" for i in range(1, 10)),
                  *(f"lpt{i}" for i in range(1, 10))}


class Refusal(Exception):
    """A named refusal: the caller gets a code, not a bare traceback."""

    def __init__(self, code, message, **details):
        super().__init__(message)
        self.code = code
        self.message = message
        self.details = details

    def as_dict(self):
        return {"status": "refused", "code": self.code,
                "message": self.message, "details": self.details}


def refuse(code, message, **details):
    raise Refusal(code, message, **details)


# ----------------------------------------------------------------- JSON input
def _is_number(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _check_json(value, *, path, depth, lim, counts):
    if depth > lim["max_json_depth"]:
        refuse("JSON_TOO_DEEP", f"{path}: nesting exceeds "
               f"{lim['max_json_depth']}")
    counts["nodes"] += 1
    if counts["nodes"] > lim["max_json_nodes"]:
        refuse("JSON_TOO_MANY_NODES", f"{path}: more than "
               f"{lim['max_json_nodes']} JSON nodes")
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            refuse("JSON_NOT_FINITE", f"{path}: {value!r} is not finite; "
                   "JSON has no NaN/Infinity and an evidence document must "
                   "not pretend it does")
        return value
    if isinstance(value, str):
        if len(value) > lim["max_string"]:
            refuse("STRING_TOO_LONG", f"{path}: {len(value)} chars exceeds "
                   f"{lim['max_string']}")
        if any(ord(ch) < 0x20 and ch not in "\t\n\r" for ch in value):
            refuse("STRING_CONTROL_CHARS", f"{path}: control characters")
        counts["string_bytes"] += len(value.encode("utf-8"))
        if counts["string_bytes"] > lim["max_total_string_bytes"]:
            refuse("JSON_STRING_BUDGET",
                   f"{path}: total string bytes exceed "
                   f"{lim['max_total_string_bytes']}")
        return value
    if isinstance(value, (list, tuple)):
        if len(value) > lim["max_array_items"]:
            refuse("JSON_ARRAY_TOO_LONG", f"{path}: {len(value)} items "
                   f"exceeds {lim['max_array_items']}")
        for i, item in enumerate(value):
            _check_json(item, path=f"{path}[{i}]", depth=depth + 1, lim=lim,
                        counts=counts)
        return value
    if isinstance(value, dict):
        if len(value) > lim["max_object_keys"]:
            refuse("JSON_OBJECT_TOO_WIDE", f"{path}: {len(value)} keys "
                   f"exceeds {lim['max_object_keys']}")
        for k, v in value.items():
            if not isinstance(k, str):
                refuse("JSON_NON_STRING_KEY", f"{path}: key {k!r} is not a "
                       "string")
            if len(k) > lim["max_string"]:
                refuse("JSON_KEY_TOO_LONG", f"{path}: key of {len(k)} chars")
            _check_json(v, path=f"{path}.{k}", depth=depth + 1, lim=lim,
                        counts=counts)
        return value
    refuse("JSON_UNSUPPORTED_TYPE", f"{path}: {type(value).__name__} is not "
           "JSON; convert it before sending it to the workflow")


def check_json(value, *, path="$", limits=None):
    """Validate that a value is bounded, finite JSON; returns it unchanged."""
    lim = dict(LIMITS, **(limits or {}))
    _check_json(value, path=path, depth=0, lim=lim,
                counts={"nodes": 0, "string_bytes": 0})
    return value


def _no_constant(token):
    refuse("JSON_NOT_STRICT", f"{token} is not valid JSON: only finite "
           "numbers are accepted")


def _unique_object(pairs):
    out = {}
    for k, v in pairs:
        if k in out:
            refuse("JSON_DUPLICATE_KEY", f"key {k!r} appears twice: "
                   "an ambiguous document is refused, not silently resolved")
        out[k] = v
    return out


def parse_json(raw, *, limits=None, what="input"):
    """Bounded JSON parse: size first, then strict parse, then structure.

    ``raw`` is bytes or str. For bytes the length is checked BEFORE decoding
    or parsing, so an oversized document costs no parse. Duplicate keys and
    NaN/Infinity are refused (they are ambiguous, not merely unusual).
    """
    lim = dict(LIMITS, **(limits or {}))
    if isinstance(raw, (bytes, bytearray, memoryview)):
        if len(raw) > lim["max_spec_bytes"]:
            refuse("SPEC_TOO_LARGE", f"{what}: {len(raw)} bytes exceeds "
                   f"{lim['max_spec_bytes']}")
        try:
            raw = bytes(raw).decode("utf-8", errors="strict")
        except UnicodeDecodeError as e:
            refuse("SPEC_NOT_UTF8", f"{what}: not UTF-8 at byte {e.start}")
    if not isinstance(raw, str):
        refuse("SPEC_NOT_JSON", f"{what}: expected bytes or str, got "
               f"{type(raw).__name__}")
    if len(raw.encode("utf-8")) > lim["max_spec_bytes"]:
        refuse("SPEC_TOO_LARGE", f"{what}: text exceeds "
               f"{lim['max_spec_bytes']} bytes")
    try:
        value = json.loads(raw, parse_constant=_no_constant,
                           object_pairs_hook=_unique_object)
    except Refusal:
        raise
    except json.JSONDecodeError as e:
        refuse("SPEC_NOT_JSON", f"{what}: {e}")
    return check_json(value, limits=lim)


# ----------------------------------------------------------------- file paths
def _norm(p):
    return os.path.normcase(os.path.realpath(os.path.abspath(str(p))))


def _inside(real, root):
    return real == root or real.startswith(root + os.sep)


def check_path(path, *, allowed_roots=None, must_exist=False,
               want_file=False, want_dir=False, limits=None):
    """Resolve one path and prove it stays inside an allowed root.

    Symlinks are resolved BEFORE the containment check, so a link inside a
    root that points outside it is refused. ``allowed_roots`` may be a list
    of roots or a list of root GROUPS (nested lists): with groups, the path
    must be inside at least one root of EVERY group -- the caller policy and
    the specification's request are both enforced, never intersected away.
    """
    lim = dict(LIMITS, **(limits or {}))
    if not isinstance(path, (str, os.PathLike)):
        refuse("PATH_NOT_A_STRING", f"path must be a string, got "
               f"{type(path).__name__}")
    raw = os.fspath(path)
    if "\x00" in raw:
        refuse("PATH_NUL", "path contains a NUL byte")
    if len(raw) > lim["max_string"]:
        refuse("PATH_TOO_LONG", f"{len(raw)} chars")
    if raw.startswith(("\\\\?\\", "\\\\.\\")) or raw.startswith("//?/"):
        refuse("PATH_DEVICE_NAMESPACE", "device namespace paths are refused",
               path=raw)
    full = os.path.abspath(raw)
    stem = os.path.splitext(os.path.basename(full))[0].lower()
    if stem in _BLOCKED_NAMES:
        refuse("PATH_RESERVED_NAME", f"{stem!r} is a reserved device name")
    real = _norm(full)
    if allowed_roots:
        if all(isinstance(g, (str, os.PathLike)) for g in allowed_roots):
            groups = [list(allowed_roots)]
        else:
            groups = [[g] if isinstance(g, (str, os.PathLike)) else list(g)
                      for g in allowed_roots]
        groups = [g for g in groups if g]
        for group in groups:
            roots = [_norm(r) for r in group]
            if not any(_inside(real, r) for r in roots):
                refuse("PATH_OUTSIDE_ALLOWED_ROOT",
                       f"{real} is not inside an allowed root",
                       allowed_roots=roots)
    if must_exist and not os.path.exists(real):
        refuse("PATH_MISSING", f"{real} does not exist")
    if want_file and os.path.exists(real) and not os.path.isfile(real):
        refuse("PATH_NOT_A_FILE", f"{real} is not a regular file")
    if want_dir and os.path.exists(real) and not os.path.isdir(real):
        refuse("PATH_NOT_A_DIRECTORY", f"{real} is not a directory")
    return real


class PathPolicy:
    """One audited file-operation policy: every path, every decision.

    ``roots`` are the caller's real boundary. An operation registers itself
    (read/write/dir), the path is resolved through :func:`check_path`, and a
    write is re-checked immediately before it is made visible. The record is
    returned as ``audit()`` so an Evidence Report can carry what really
    happened instead of a claim that "paths were checked".

    ``overwrite`` is a per-policy decision, never inferred from existence: a
    write that would replace a file is refused unless the caller asked for
    it, so an agent cannot silently overwrite a foreign file.
    """

    def __init__(self, roots, *, limits=None, overwrite=False, label=None):
        for r in roots or []:
            if isinstance(r, (list, tuple, set)):
                refuse("PATH_ROOTS_NESTED",
                       "a root policy is a flat list of paths; nested groups "
                       "belong to check_path's caller, not to a policy",
                       root=repr(r))
            if not isinstance(r, (str, os.PathLike)):
                refuse("PATH_ROOT_NOT_A_STRING",
                       f"a root must be a path, got {type(r).__name__}")
        self.roots = [str(r) for r in (roots or [])]
        self.limits = dict(LIMITS, **(limits or {}))
        self.overwrite = bool(overwrite)
        self.label = label
        self._ops = []
        self._writes = []

    def _record(self, op, path, *, ok, extra=None):
        rec = {"op": op, "path": path, "ok": bool(ok)}
        if extra:
            rec.update(extra)
        self._ops.append(rec)
        if len(self._ops) > self.limits["max_file_ops"]:
            refuse("FILE_OP_BUDGET", f"more than "
                   f"{self.limits['max_file_ops']} file operations")
        return rec

    def _roots_or_refuse(self):
        if not self.roots:
            refuse("PATH_POLICY_MISSING",
                   "no allowed root: a path is never opened without an "
                   "explicit root policy")
        return self.roots

    def read(self, path, *, must_exist=True, want_file=True):
        roots = self._roots_or_refuse()
        try:
            real = check_path(path, allowed_roots=roots, must_exist=must_exist,
                              want_file=want_file, limits=self.limits)
        except Refusal:
            self._record("read", str(path), ok=False)
            raise
        self._record("read", real, ok=True)
        return real

    def dir(self, path, *, create=False):
        roots = self._roots_or_refuse()
        try:
            real = check_path(path, allowed_roots=roots,
                              must_exist=not create, want_dir=True,
                              limits=self.limits)
        except Refusal:
            self._record("dir", str(path), ok=False)
            raise
        if create and not os.path.isdir(real):
            os.makedirs(real, exist_ok=True)
        self._record("dir", real, ok=True, extra={"created": bool(create)})
        return real

    def reserve_write(self, path):
        """Check a target now and again immediately before it is written."""
        roots = self._roots_or_refuse()
        real = check_path(path, allowed_roots=roots, limits=self.limits)
        exists = os.path.exists(real)
        if exists and not self.overwrite:
            self._record("write", real, ok=False, extra={"why": "exists"})
            refuse("PATH_EXISTS",
                   f"{real} already exists; overwriting is an explicit "
                   "decision, not a default", path=real)
        if exists and not os.path.isfile(real):
            self._record("write", real, ok=False, extra={"why": "not a file"})
            refuse("PATH_NOT_A_FILE", f"{real} is not a regular file")
        parent = os.path.dirname(real) or "."
        if not os.path.isdir(parent):
            self._record("write", real, ok=False, extra={"why": "no parent"})
            refuse("PATH_MISSING_PARENT", f"{parent} does not exist")
        # the parent itself must really be inside the root (a symlinked
        # directory component is resolved here, before any bytes are made)
        check_path(parent, allowed_roots=roots, must_exist=True,
                   want_dir=True, limits=self.limits)
        self._record("write", real, ok=True, extra={"exists": exists})
        return real

    def recheck_before_write(self, path):
        """Re-resolve immediately before the rename; refuse a changed target."""
        roots = self._roots_or_refuse()
        real = check_path(path, allowed_roots=roots, limits=self.limits)
        parent = os.path.dirname(real) or "."
        check_path(parent, allowed_roots=roots, must_exist=True,
                   want_dir=True, limits=self.limits)
        if os.path.islink(path):
            refuse("PATH_SYMLINK_TARGET",
                   f"{path} became a symlink after the policy decision")
        if real not in {w for w in self._writes}:
            refuse("PATH_NOT_RESERVED",
                   f"{real} was not reserved through this policy")
        return real

    def atomic_write(self, path, write_fn, *, binary=False):
        """write_fn(target) -> written atomically: temp in the same dir, then
        rename. The target is re-checked after the temp file is complete."""
        real = self.reserve_write(path)
        self._writes.append(real)
        parent = os.path.dirname(real) or "."
        fd, tmp = tempfile.mkstemp(prefix=".s26-tmp-", dir=parent)
        os.close(fd)
        try:
            write_fn(tmp)
            self.recheck_before_write(real)
            if os.path.exists(real) and not self.overwrite:
                refuse("PATH_EXISTS", f"{real} appeared during the write")
            os.replace(tmp, real)
        except BaseException:
            try:
                if os.path.exists(tmp):
                    os.remove(tmp)
            except OSError:
                pass
            raise
        self._record("write-committed", real, ok=True)
        return real

    def audit(self):
        return {"label": self.label, "roots": list(self.roots),
                "overwrite": self.overwrite, "operations": list(self._ops),
                "count": len(self._ops),
                "reads": sum(1 for o in self._ops if o["op"] == "read"),
                "writes": sum(1 for o in self._ops
                              if o["op"] == "write-committed")}


def check_budget(value, *, name, maximum, minimum=0):
    if not isinstance(value, int) or isinstance(value, bool):
        refuse("BUDGET_NOT_AN_INT", f"{name} must be an integer, got "
               f"{type(value).__name__}")
    if value < minimum or value > maximum:
        refuse("BUDGET_OUT_OF_RANGE",
               f"{name}={value} is outside [{minimum}, {maximum}]")
    return value
