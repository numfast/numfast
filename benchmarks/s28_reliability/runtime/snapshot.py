# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""Content snapshot of the local numfast working tree, and runtime identity.

Pure stdlib, self-contained: the S28 runtime copies this file next to the
preflight, so it must not import the benchmark package.

SOURCE SNAPSHOT
---------------
A local state is identified by CONTENT, not by "HEAD + dirty flag":

* ``head`` - the full commit id the worktree is based on;
* ``tracked_changes`` - every tracked path whose worktree content differs
  from HEAD (staged or not), with a SHA-256 of the actual bytes, or a
  deletion marker - minus the documented runtime OUTPUT paths (see
  ``TRACKED_OUTPUT_PATHS``): a benchmark driver writes those files during a
  normal trial, they are never consumed by the wheel build, and hashing them
  would let a trial invalidate its own runtime;
* ``build_inputs`` - every file the wheel build can consume, hashed from
  disk: the whole ``src/`` and ``numfast-native/`` trees (minus generated
  outputs) plus the root build configuration. This includes ignored files
  on purpose - an ignored ``.so`` dropped into ``src/numfast/_native/``
  changes what ``setup.py`` packs even though git says nothing.

Two different local states therefore never share a fingerprint: HEAD alone
cannot distinguish two dirty trees, and this record hashes the bytes.

RUNTIME IDENTITY
----------------
The built wheel, the installed package tree, the native binary and the
interpreter/dependency set are folded into one runtime fingerprint. The
preflight recomputes it from the live process and compares.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from pathlib import Path

SNAPSHOT_SCHEMA = "s28-source-snapshot-v1"
RUNTIME_SCHEMA = "s28-runtime-fingerprint-v1"
RUNTIME_SCHEMA_V2 = "s28-runtime-fingerprint-v2"
NODE_RUNTIME_SCHEMA = "s28-node-runtime-fingerprint-v1"
CONTRACT_SCHEMA = "s28-runtime-contract-v1"

#: Trees whose every file participates in the wheel build.
BUILD_ROOTS = ("src", "numfast-native")

#: Root files the build reads (setup.py, metadata, runtime data, licence).
BUILD_ROOT_FILES = (
    "pyproject.toml", "setup.py", "MANIFEST.in", "full.toml",
    "calibration.toml", "calibration_dataset.json",
    "README_PYPI.md", "README.md", "README.packaging.md",
    "LICENSE", "NOTICE", "CHANGELOG.md", "KNOWN_LIMITATIONS.md",
    "COMMERCIAL-LICENCE.md", "CORRESPONDING-SOURCE.md", "llms.txt",
    "docs/AGENT_GUIDE.md", "docs/AGENT_SNIPPET.md", "docs/API.md",
)

#: Directory names that never contribute source to the build.
EXCLUDED_DIR_NAMES = {
    "target", "__pycache__", ".pytest_cache", ".mypy_cache",
    ".ruff_cache", "node_modules", "dist", "build",
}

#: Relative prefixes that are generated outputs, not source.
EXCLUDED_PREFIXES = (
    "numfast-native/vectors",
    "numfast-native/results",
    "numfast-native/ts/node_modules",
    "numfast-native/ts/dist",
    "numfast-native/ts/artifacts",
    "src/numfast.egg-info",
)

EXCLUDED_SUFFIXES = (".pyc", ".pyo")
EXCLUDED_NAMES = {".DS_Store", "Thumbs.db"}

#: Tracked paths that are benchmark OUTPUTS, not sources or build inputs.
#: The S26 W5 browser driver writes its raw report here when it is invoked
#: without ``--out``; a normal S28 trial runs that driver, so hashing the file
#: would make the trial invalidate the runtime it is proving. The wheel build
#: never reads anything under ``benchmarks/`` - excluding these paths cannot
#: hide a build-input change (see RUNTIME.md, "Outputs, not build inputs").
TRACKED_OUTPUT_PATHS = (
    "benchmarks/s26_ai_execution/results/w5_browser_worker_raw.json",
)


def canonical(obj):
    """Stable JSON: sorted keys, no whitespace, ASCII only."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=True)


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            block = fh.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def sha256_text(text):
    return sha256_bytes(text.encode("utf-8"))


def norm(path):
    """Absolute, forward-slash, resolved-as-far-as-possible path string."""
    p = Path(path)
    try:
        p = p.resolve()
    except OSError:
        p = p.absolute()
    return str(p).replace("\\", "/")


def same_path(a, b):
    if a is None or b is None:
        return False
    return os.path.normcase(os.path.realpath(str(a))) == os.path.normcase(
        os.path.realpath(str(b)))


def _excluded(rel):
    parts = rel.split("/")
    if any(p in EXCLUDED_DIR_NAMES for p in parts[:-1]):
        return True
    if parts[-1] in EXCLUDED_DIR_NAMES:
        return True
    if any(rel == p or rel.startswith(p + "/") for p in EXCLUDED_PREFIXES):
        return True
    if rel.rsplit("/", 1)[-1] in EXCLUDED_NAMES:
        return True
    return rel.endswith(EXCLUDED_SUFFIXES)


def build_file_list(repo):
    """Every file the wheel build can consume, as sorted relative paths."""
    repo = Path(repo)
    out = []
    for root in BUILD_ROOTS:
        base = repo / root
        if not base.is_dir():
            continue
        for dirpath, dirnames, filenames in os.walk(base):
            dirnames[:] = sorted(d for d in dirnames
                                if d not in EXCLUDED_DIR_NAMES)
            for name in sorted(filenames):
                p = Path(dirpath) / name
                rel = p.relative_to(repo).as_posix()
                if not _excluded(rel):
                    out.append(rel)
    for name in BUILD_ROOT_FILES:
        if (repo / name).is_file():
            out.append(name)
    return sorted(set(out))


def _git(repo, *args):
    return subprocess.run(["git", "-C", str(repo), *args],
                          capture_output=True, check=False)


def git_status_lines(repo):
    """Full `git status --porcelain` lines (leading status spaces kept)."""
    p = _git(repo, "status", "--porcelain=v1", "--untracked-files=all")
    if p.returncode != 0:
        raise RuntimeError(p.stderr.decode("utf-8", "replace"))
    return [ln for ln in p.stdout.decode("utf-8", "replace").splitlines()
            if ln]


def head_commit(repo):
    p = _git(repo, "rev-parse", "HEAD")
    if p.returncode != 0:
        raise RuntimeError("not a git worktree: %s (%s)" % (
            repo, p.stderr.decode("utf-8", "replace").strip()))
    return p.stdout.decode("ascii").strip()


def tracked_changes(repo):
    """Every tracked path differing from HEAD, with its worktree hash."""
    p = _git(repo, "status", "--porcelain=v1", "-z",
             "--untracked-files=no")
    if p.returncode != 0:
        raise RuntimeError(p.stderr.decode("utf-8", "replace"))
    raw = p.stdout.decode("utf-8", "surrogateescape").split("\0")
    rows = []
    i = 0
    while i < len(raw):
        entry = raw[i]
        i += 1
        if not entry:
            continue
        status = entry[:2].strip() or "?"
        path = entry[3:]
        orig = None
        if status[0] in ("R", "C") and i < len(raw):
            orig = raw[i]
            i += 1
        full = Path(repo) / path
        row = {"path": path.replace("\\", "/"), "status": status,
               "orig": orig.replace("\\", "/") if orig else None,
               "sha256": None, "size": None}
        if full.is_file():
            row["sha256"] = sha256_file(full)
            row["size"] = full.stat().st_size
        rows.append(row)
    return [r for r in rows if r["path"] not in TRACKED_OUTPUT_PATHS]


def source_snapshot(repo):
    """The content snapshot record (deterministic, JSON-safe)."""
    repo = Path(repo).resolve()
    head = head_commit(repo)
    changes = tracked_changes(repo)
    files = build_file_list(repo)
    inputs = []
    missing = []
    total = 0
    for rel in files:
        p = repo / rel
        if not p.is_file():
            missing.append(rel)
            continue
        size = p.stat().st_size
        total += size
        inputs.append({"path": rel, "sha256": sha256_file(p), "size": size})
    rec = {
        "schema": SNAPSHOT_SCHEMA,
        "repo": norm(repo),
        "head": head,
        "tracked_changes": changes,
        "git_status": git_status_lines(repo),
        "build_inputs": inputs,
        "build_inputs_count": len(inputs),
        "build_inputs_bytes": total,
        "missing_build_inputs": missing,
    }
    rec["fingerprint"] = "sha256:" + sha256_text(canonical(_identity(rec)))
    return rec


def _identity(rec):
    """The content-bearing part of a snapshot (no absolute paths)."""
    return {
        "schema": rec["schema"],
        "head": rec["head"],
        "tracked_changes": [[c["path"], c["status"], c["sha256"]]
                            for c in rec["tracked_changes"]],
        "build_inputs": [[f["path"], f["sha256"], f["size"]]
                         for f in rec["build_inputs"]],
        "missing_build_inputs": rec["missing_build_inputs"],
    }


def tree_sha256(root, skip_pycache=True):
    """Content hash of a directory tree (relative path + bytes).

    ``__pycache__`` and ``*.pyc`` are skipped: importing the package writes
    them, and they are not shipped content.
    """
    root = Path(root)
    rows = []
    for dirpath, dirnames, filenames in os.walk(root):
        if skip_pycache:
            dirnames[:] = sorted(d for d in dirnames if d != "__pycache__")
        for name in sorted(filenames):
            if skip_pycache and name.endswith((".pyc", ".pyo")):
                continue
            p = Path(dirpath) / name
            rows.append((p.relative_to(root).as_posix(), sha256_file(p),
                         p.stat().st_size))
    h = hashlib.sha256()
    for rel, digest, size in rows:
        h.update(("%s\0%s\0%d\n" % (rel, digest, size)).encode("utf-8"))
    return "sha256:" + h.hexdigest(), len(rows)


def runtime_identity(*, source_snapshot_fp, wheel_sha256, installed_tree,
                     native_sha256, native_abi, python, dependencies):
    rec = {
        "schema": RUNTIME_SCHEMA,
        "source_snapshot": source_snapshot_fp,
        "wheel_sha256": wheel_sha256,
        "installed_tree_sha256": installed_tree,
        "native": {"sha256": native_sha256, "abi": native_abi},
        "python": python,
        "dependencies": dependencies,
    }
    return rec, "sha256:" + sha256_text(canonical(rec))


def scripts_identity(scripts_dir):
    """{relative name: sha256} of the deployed runtime scripts.

    These files are mutable copies under ``<runtime>/scripts``; hashing them
    into the contract is what makes an in-place edit visible.
    """
    scripts_dir = Path(scripts_dir)
    out = {}
    if not scripts_dir.is_dir():
        return out
    for p in sorted(scripts_dir.rglob("*")):
        if not p.is_file():
            continue
        if "__pycache__" in p.parts or p.name.endswith((".pyc", ".pyo")):
            continue
        out[p.relative_to(scripts_dir).as_posix()] = sha256_file(p)
    return out


def distribution_versions(skip=("numfast",)):
    """Every installed distribution of THIS interpreter, name -> version.

    The v1 identity pinned six names by hand and missed wgpu/rendercanvas;
    the v2 identity takes the whole installed set instead of a hand list.
    """
    import importlib.metadata as md
    skip = {s.lower() for s in skip}
    out = {}
    for dist in md.distributions():
        name = (dist.metadata or {}).get("Name")
        if not name or name.lower() in skip:
            continue
        out[name] = dist.version
    return dict(sorted(out.items(), key=lambda kv: kv[0].lower()))


def dependency_hashes():
    """Version + content hashes of every installed dependency (except
    numfast): the dist-info METADATA and RECORD (which lists per-file
    hashes) are SHA-256'd so both versions and installed content are pinned.
    """
    import importlib.metadata as md
    out = {}
    for dist in md.distributions():
        meta = dist.metadata or {}
        name = meta.get("Name")
        if not name or name.lower() == "numfast":
            continue
        base = getattr(dist, "_path", None)
        row = {"version": dist.version, "metadata_sha256": None,
               "record_sha256": None}
        if base is not None:
            p = Path(base)
            f = p / "METADATA"
            row["metadata_sha256"] = sha256_file(f) if f.is_file() else None
            f = p / "RECORD"
            row["record_sha256"] = sha256_file(f) if f.is_file() else None
        out[name] = row
    return dict(sorted(out.items(), key=lambda kv: kv[0].lower()))


def assets_manifest(root):
    """Manifest of an immutable asset tree: relpath -> sha256 + size."""
    root = Path(root)
    out = {}
    if not root.is_dir():
        return out
    for p in sorted(root.rglob("*")):
        if not p.is_file() or "__pycache__" in p.parts or p.suffix in (
                ".pyc", ".pyo"):
            continue
        out[p.relative_to(root).as_posix()] = {
            "sha256": sha256_file(p), "size": p.stat().st_size}
    return out


def assets_fingerprint(manifest):
    return "sha256:" + sha256_text(canonical(manifest))


def runtime_identity_v2(*, source_snapshot_fp, wheel_sha256, installed_tree,
                        native, python, dependencies, deployed_scripts,
                        s28_assets_fingerprint=None, s28_assets=None,
                        dependency_hashes=None):
    """The extended identity: v1 fields plus scripts, full deps, native facts.

    It is recorded NEXT TO the v1 fingerprint, never in place of it: the
    historical ``sha256:0e6608bb...`` value is not renamed and not declared
    equivalent to this one.
    """
    rec = {
        "schema": RUNTIME_SCHEMA_V2,
        "source_snapshot": source_snapshot_fp,
        "wheel_sha256": wheel_sha256,
        "installed_tree_sha256": installed_tree,
        "native": native,
        "python": python,
        "dependencies": dependencies,
        "deployed_scripts": deployed_scripts,
    }
    if dependency_hashes is not None:
        rec["dependency_hashes"] = dependency_hashes
    if s28_assets_fingerprint is not None:
        rec["s28_assets_fingerprint"] = s28_assets_fingerprint
    if s28_assets is not None:
        rec["s28_assets"] = s28_assets
    return rec, "sha256:" + sha256_text(canonical(rec))


def node_runtime_identity(*, ts_dist, node_version, config_paths=()):
    """Separate identity of the Node/WASM runtime (NUMFAST_TS_DIST).

    ``ts-relational/dist`` is generated output and was excluded from the
    source snapshot by the generic ``dist`` rule; it is the runtime M02 and
    M03 actually load, so it is hashed on its own instead.
    """
    dist = Path(ts_dist)
    tree, files = tree_sha256(dist) if dist.is_dir() else (None, 0)
    config = {}
    for p in config_paths:
        p = Path(p)
        if p.is_file():
            config[p.name] = sha256_file(p)
    rec = {
        "schema": NODE_RUNTIME_SCHEMA,
        "ts_dist_sha256": tree,
        "ts_dist_files": files,
        "node": node_version,
        "config": config,
    }
    return rec, "sha256:" + sha256_text(canonical(rec))
