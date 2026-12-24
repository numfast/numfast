# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""S28 runtime provenance preflight.

Proves that THIS process - and every real shell context an agent can use -
resolves to the S28 runtime by ABSOLUTE path:

    <runtime>/venv/Scripts/python.exe

For each context (``cmd /c``, ``bash -c``, ``bash -lc``) a probe executed by
that absolute interpreter must report (a) ``sys.executable`` = the runtime
interpreter, (b) ``numfast`` imported from the runtime package, (c) the
pinned native DLL path and SHA-256, and (d) the runtime fingerprint. The
``py`` / ``python3`` aliases are recorded as observations only: a login
shell re-sources profile files that can reorder PATH, so an alias is a
convenience, never the mechanism.

Every invocation writes its own immutable attempt directory::

    <runtime>/evidence/attempts/<task>/<mode>/<attempt_id>/

``attempt_id`` is a UTC timestamp + pid + random suffix; the directory is
created with ``exist_ok=False`` so an existing attempt is never overwritten.

    python preflight.py --mode <mode> --task T01 [--trial <dir>]

Exit codes: 0 = PASS, 2 = BLOCKED_ENVIRONMENT, 3 = EVIDENCE_COLLISION.
A metadata version string alone never decides the verdict: the checks are
wheel/tree/native hashes plus the source snapshot.
"""

from __future__ import annotations

import argparse
import ctypes
import importlib.metadata
import json
import os
import platform
import secrets
import shlex
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import snapshot as snap  # noqa: E402

SCHEMA = "s28-runtime-preflight-v1"
EXIT_PASS = 0
EXIT_BLOCKED = 2
EXIT_EVIDENCE_COLLISION = 3
PROBE_NAME = "shell_probe.py"
PROBE_TIMEOUT = 300

#: Run by one real shell context. argv: <contract.json>. It reports what the
#: context's interpreter really is and only names the runtime fingerprint
#: when every fact matches the contract; the parent re-checks the same facts.
PROBE_TEXT = '''\
"""Probe for one shell context: report the interpreter it actually runs."""
import hashlib
import json
import os
import sys
from pathlib import Path


def same(left, right):
    if not left or not right:
        return False
    return os.path.normcase(os.path.realpath(str(left))) == os.path.normcase(
        os.path.realpath(str(right)))


def main():
    contract = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    out = {
        "executable": sys.executable,
        "prefix": sys.prefix,
        "numfast_file": None,
        "native_dll": None,
        "native_sha256": None,
        "runtime_fingerprint": None,
        "mismatches": [],
        "error": None,
    }
    try:
        import numfast
        out["numfast_file"] = str(Path(numfast.__file__).resolve())
        info = numfast.native_info() or {}
        dll = info.get("dll")
        out["native_dll"] = dll
        if dll and Path(dll).is_file():
            out["native_sha256"] = hashlib.sha256(
                Path(dll).read_bytes()).hexdigest()
        facts = {
            "executable": same(out["executable"], contract["python"]),
            "numfast_file": same(
                out["numfast_file"],
                str(Path(contract["numfast_package"]) / "__init__.py")),
            "native_dll": same(dll, contract["native_dll"]),
            "native_sha256": out["native_sha256"] == contract["native_sha256"],
        }
        out["mismatches"] = sorted(k for k, ok in facts.items() if not ok)
        if not out["mismatches"]:
            out["runtime_fingerprint"] = contract["runtime_fingerprint"]
    except Exception as exc:
        out["error"] = "%s: %s" % (type(exc).__name__, exc)
    print(json.dumps(out))


main()
'''


def _now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _slug(value, default):
    text = str(value or "").strip()
    clean = "".join(ch if (ch.isalnum() or ch in "-_.") else "-"
                    for ch in text)
    clean = clean.strip("-.")
    return clean[:80] or default


def make_attempt_id(when=None):
    """UTC timestamp + pid + short random suffix: unique per invocation."""
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime(when))
    return "%s-p%d-%s" % (stamp, os.getpid(), secrets.token_hex(3))


def create_attempt_dir(attempts_root, task, mode, attempt_id=None):
    """Create the immutable evidence directory for ONE invocation.

    ``mkdir(exist_ok=False)`` is the append-only guarantee: an id that
    already exists raises FileExistsError instead of overwriting history.
    """
    attempt_id = attempt_id or make_attempt_id()
    path = (Path(attempts_root) / _slug(task, "no-task") /
            _slug(mode, "no-mode") / attempt_id)
    path.mkdir(parents=True, exist_ok=False)
    return path, attempt_id


def _default_contract():
    env = os.environ.get("S28_RUNTIME_CONTRACT")
    if env:
        return Path(env)
    return HERE.parent / "runtime.json"


def default_attempts_root(contract_path=None):
    env = os.environ.get("S28_PREFLIGHT_EVIDENCE")
    if env:
        return Path(env)
    contract = Path(contract_path) if contract_path else _default_contract()
    return contract.parent / "evidence" / "attempts"


def _ancestry():
    """The real process chain (child shell -> ... -> agent process)."""
    try:
        import psutil
    except Exception:  # noqa: BLE001 - evidence, not a gate
        return []
    rows = []
    try:
        p = psutil.Process()
    except Exception:  # noqa: BLE001
        return rows
    for _ in range(16):
        try:
            rows.append({"pid": p.pid, "name": p.name(),
                         "exe": snap.norm(p.exe()) if p.exe() else None})
        except Exception:  # noqa: BLE001
            rows.append({"pid": getattr(p, "pid", None)})
            break
        try:
            ppid = p.ppid()
        except Exception:  # noqa: BLE001
            break
        if not ppid:
            break
        try:
            p = psutil.Process(ppid)
        except Exception:  # noqa: BLE001
            break
    return rows


def _loaded_native_modules():
    """Paths of numfast_native binaries mapped into this process."""
    try:
        import psutil
        proc = psutil.Process()
        paths = []
        for m in proc.memory_maps():
            p = getattr(m, "path", "") or ""
            if "numfast_native" in Path(p).name.lower():
                paths.append(snap.norm(p))
        return sorted(set(paths))
    except Exception:  # noqa: BLE001 - reported as unknown
        return None


def _native_abi(dll):
    lib = ctypes.WinDLL(dll) if os.name == "nt" else ctypes.CDLL(dll)
    fn = getattr(lib, "nf_abi_version")
    fn.restype = ctypes.c_int
    return int(fn())


def _pe_machine(dll):
    try:
        with open(dll, "rb") as fh:
            data = fh.read(4096)
        if data[:2] != b"MZ":
            return None
        off = int.from_bytes(data[0x3C:0x40], "little")
        if data[off:off + 4] != b"PE\0\0":
            return None
        machine = int.from_bytes(data[off + 4:off + 6], "little")
        return {0x8664: "x86_64", 0xAA64: "arm64", 0x14C: "x86"}.get(
            machine, "0x%04x" % machine)
    except Exception:  # noqa: BLE001
        return None


class Checks:
    def __init__(self):
        self.rows = []

    def add(self, cid, ok, expected, actual, *, blocking=True, detail=None):
        row = {"id": cid, "ok": bool(ok), "blocking": bool(blocking),
               "expected": expected, "actual": actual}
        if detail is not None:
            row["detail"] = detail
        self.rows.append(row)
        return row

    @property
    def passed(self):
        return all(r["ok"] for r in self.rows if r["blocking"])

    def failed(self):
        return [r["id"] for r in self.rows if r["blocking"] and not r["ok"]]


def _versions(names):
    out = {}
    for name in names:
        try:
            out[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            out[name] = None
    return out


def shell_contexts(python_abs, probe_path, contract_path):
    """The real shell contexts agents use, each running the ABSOLUTE path.

    ``bash -lc`` is included on purpose: it re-sources profile files, so it
    is the context where a PATH-resolved shim is least stable. The command
    itself never depends on PATH - the interpreter is named absolutely.
    """
    rows = []
    if os.name == "nt":
        rows.append(("cmd", ["cmd", "/c", str(python_abs),
                             str(probe_path), str(contract_path)]))
    bash = shutil.which("bash")
    if bash:
        script = " ".join(shlex.quote(str(x)) for x in (
            python_abs, probe_path, contract_path))
        rows.append(("bash-c", [bash, "-c", script]))
        rows.append(("bash-lc", [bash, "-lc", script]))
    return rows


def _run_probe(cmd):
    """Run one probe command and return its facts (never raises)."""
    row = {"command": [str(x) for x in cmd], "code": None,
           "stderr_tail": "", "executable": None, "prefix": None,
           "numfast_file": None, "native_dll": None,
           "native_sha256": None, "runtime_fingerprint": None,
           "mismatches": None, "error": None}
    try:
        p = subprocess.run([str(x) for x in cmd], capture_output=True,
                           text=True, timeout=PROBE_TIMEOUT)
    except (OSError, subprocess.SubprocessError) as exc:
        row["stderr_tail"] = "%s: %s" % (type(exc).__name__, exc)
        return row
    row["code"] = p.returncode
    row["stderr_tail"] = (p.stderr or "")[-1000:]
    facts = None
    for line in reversed((p.stdout or "").splitlines()):
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            facts = json.loads(line)
            break
        except ValueError:
            continue
    for key in ("executable", "prefix", "numfast_file", "native_dll",
                "native_sha256", "runtime_fingerprint", "mismatches",
                "error"):
        if isinstance(facts, dict) and key in facts:
            row[key] = facts[key]
    return row


def _write_once(path, text, newline="\n", readonly=True):
    """Create a file exactly once; an existing file is an error, not a write."""
    with open(path, "x", encoding="utf-8", newline=newline) as fh:
        fh.write(text)
    if readonly:
        os.chmod(path, 0o444)


def blocked_reason(rec):
    if rec.get("status") == "PASS":
        return None
    failed = rec.get("failed_checks") or []
    if failed:
        return ", ".join(failed)
    return rec.get("crash") or "unknown"


def write_attempt(attempt_dir, rec, *, stdout_text, stderr_text, exit_code):
    """Write the immutable attempt record (each file is create-once)."""
    attempt_dir = Path(attempt_dir)

    def dump(name, obj):
        _write_once(attempt_dir / name,
                    json.dumps(obj, indent=1, ensure_ascii=True) + "\n")

    dump("preflight.json", rec)
    _write_once(attempt_dir / "stdout.txt", stdout_text)
    _write_once(attempt_dir / "stderr.txt", stderr_text)
    _write_once(attempt_dir / "exit_code", "%d\n" % exit_code)
    process = rec.get("process") or {}
    dump("runtime_fingerprint.json", {
        "runtime_fingerprint": rec.get("runtime_fingerprint"),
        "runtime_fingerprint_v2": rec.get("runtime_fingerprint_v2"),
        "node_runtime_fingerprint": rec.get("node_runtime_fingerprint"),
        "expected_runtime_fingerprint":
            rec.get("expected_runtime_fingerprint"),
        "source_snapshot_fingerprint": rec.get("source_snapshot_fingerprint"),
        "expected_source_snapshot_fingerprint":
            rec.get("expected_source_snapshot_fingerprint"),
        "process": {k: process.get(k) for k in ("pid", "cwd", "argv")},
        "ancestry": process.get("ancestry"),
    })
    dump("native.json", rec.get("native") or {})
    dump("invocation.json", rec.get("invocation") or {})
    reason = blocked_reason(rec)
    if reason:
        _write_once(attempt_dir / "blocked_reason.txt", reason + "\n")


def run(contract_path, mode, task, trial, attempt_dir=None):
    """Run every check and return the record (no file is written here)."""
    contract_path = Path(contract_path)
    contract = json.loads(contract_path.read_text(encoding="utf-8"))
    c = Checks()
    observed = {}

    # ---- interpreter / venv -------------------------------------------
    py = contract["python"]
    venv = contract["venv"]
    pkg_dir = Path(contract["numfast_package"])
    c.add("python.executable", snap.same_path(sys.executable, py),
          py, snap.norm(sys.executable))
    c.add("python.version", platform.python_version() == contract["python_version"],
          contract["python_version"], platform.python_version())
    c.add("python.prefix", snap.same_path(sys.prefix, venv),
          venv, snap.norm(sys.prefix))
    c.add("venv.VIRTUAL_ENV", snap.same_path(os.environ.get("VIRTUAL_ENV"), venv),
          venv, os.environ.get("VIRTUAL_ENV"))

    which_py = shutil.which("python")
    c.add("shell.path-python", snap.same_path(which_py, py), py,
          snap.norm(which_py) if which_py else None,
          detail="resolved by the inherited PATH, i.e. what a child shell gets")

    # ---- real shell contexts: the ABSOLUTE interpreter is the mechanism -
    # A login shell re-sources profile files that can reorder PATH, so a
    # check that resolves `py`/`python3` proves only what that one shell
    # happened to find. Each context below names the interpreter without
    # PATH and reports what it actually ran.
    probe = None
    if attempt_dir is not None:
        probe = Path(attempt_dir) / PROBE_NAME
    else:
        probe = HERE / ("_s28_shell_probe_%d.py" % os.getpid())
    probe.write_text(PROBE_TEXT, encoding="utf-8", newline="\n")
    contexts = {}
    for tag, cmd in shell_contexts(py, probe, contract_path):
        row = _run_probe(cmd)
        contexts[tag] = row
        ok_code = row.get("code") == 0
        c.add("shell.%s.executable" % tag,
              ok_code and snap.same_path(row.get("executable"), py),
              snap.norm(py), row.get("executable"),
              detail={"command": row["command"],
                      "stderr_tail": row.get("stderr_tail")})
        c.add("shell.%s.numfast-origin" % tag,
              ok_code and snap.same_path(
                  row.get("numfast_file"), pkg_dir / "__init__.py"),
              snap.norm(pkg_dir / "__init__.py"),
              row.get("numfast_file"))
        c.add("shell.%s.native" % tag,
              ok_code and snap.same_path(
                  row.get("native_dll"), contract["native_dll"]) and
              row.get("native_sha256") == contract["native_sha256"],
              {"dll": contract["native_dll"],
               "sha256": contract["native_sha256"]},
              {"dll": row.get("native_dll"),
               "sha256": row.get("native_sha256")})
        c.add("shell.%s.runtime-fingerprint" % tag,
              ok_code and row.get("runtime_fingerprint") ==
              contract["runtime_fingerprint"],
              contract["runtime_fingerprint"],
              row.get("runtime_fingerprint"))
    observed["shell_contexts"] = contexts
    if attempt_dir is not None:
        os.chmod(probe, 0o444)

    # ---- aliases: recorded, NOT the mechanism --------------------------
    aliases = {}
    if os.name == "nt":
        for alias in ("py", "python3"):
            got = shutil.which(alias)
            aliases[alias] = {"resolved": snap.norm(got) if got else None}
            c.add("shell.path-%s" % alias,
                  got is not None and snap.norm(got).startswith(
                      snap.norm(venv).rstrip("/") + "/"),
                  snap.norm(Path(venv) / "Scripts" / (alias + ".cmd")),
                  snap.norm(got) if got else None, blocking=False,
                  detail="observation only: the absolute interpreter is "
                         "the mechanism; this alias is a convenience")
        aliases["py"]["cmd"] = _run_probe(
            ["cmd", "/c", "py", str(probe), str(contract_path)])
        bash = shutil.which("bash")
        if bash:
            aliases["py"]["bash-lc"] = _run_probe(
                [bash, "-lc", "py %s %s" % (
                    shlex.quote(probe.as_posix()),
                    shlex.quote(contract_path.as_posix()))])
        c.add("shell.py-import",
              aliases["py"]["cmd"].get("code") == 0 and snap.same_path(
                  aliases["py"]["cmd"].get("numfast_file"),
                  pkg_dir / "__init__.py"),
              snap.norm(pkg_dir / "__init__.py"),
              aliases["py"]["cmd"].get("numfast_file"), blocking=False,
              detail={"code": aliases["py"]["cmd"].get("code"),
                      "stderr_tail":
                          aliases["py"]["cmd"].get("stderr_tail"),
                      "note": "observation: py alias, not the mechanism"})
        if "bash-lc" in aliases["py"]:
            c.add("shell.bash-py-import",
                  aliases["py"]["bash-lc"].get("code") == 0 and snap.same_path(
                      aliases["py"]["bash-lc"].get("numfast_file"),
                      pkg_dir / "__init__.py"),
                  snap.norm(pkg_dir / "__init__.py"),
                  aliases["py"]["bash-lc"].get("numfast_file"),
                  blocking=False,
                  detail={"code": aliases["py"]["bash-lc"].get("code"),
                          "stderr_tail":
                              aliases["py"]["bash-lc"].get("stderr_tail"),
                          "note": "observation: py alias through bash -lc"})
    observed["aliases"] = aliases
    if attempt_dir is None:
        probe.unlink(missing_ok=True)

    py_path = os.environ.get("PYTHONPATH", "")
    c.add("pythonpath.empty", py_path == "", "", py_path)

    # ---- import origin -------------------------------------------------
    source_root = Path(contract["source_root"])
    published = contract.get("published_candidates") or []
    other_dirs = []
    for entry in sys.path:
        if not entry:
            continue
        try:
            cand = Path(entry) / "numfast" / "__init__.py"
        except OSError:
            continue
        if cand.is_file() and not snap.same_path(cand.parent, pkg_dir):
            other_dirs.append(snap.norm(cand.parent))
    c.add("syspath.no-other-numfast", not other_dirs, [], sorted(other_dirs))

    bad_entries = []
    forbidden = [snap.norm(source_root / "src"), snap.norm(source_root)]
    source_copy = (contract.get("build") or {}).get("source_copy")
    if source_copy:
        forbidden.append(snap.norm(source_copy))
    for p in published:
        forbidden.append(snap.norm(Path(p["path"]).parent))
    for entry in sys.path:
        if not entry:
            continue
        e = snap.norm(entry)
        for f in forbidden:
            if e == f or e.startswith(f.rstrip("/") + "/"):
                bad_entries.append(e)
    c.add("syspath.no-checkout-or-published", not bad_entries, [],
          sorted(set(bad_entries)))

    nf = None
    try:
        import numfast as nf
        origin = nf.__file__
    except Exception as exc:  # noqa: BLE001 - the failure is the evidence
        origin = None
        observed["import_error"] = "".join(
            traceback.format_exception_only(type(exc), exc)).strip()
    c.add("import.numfast-origin",
          origin is not None and snap.same_path(origin, pkg_dir / "__init__.py"),
          snap.norm(pkg_dir / "__init__.py"),
          snap.norm(origin) if origin else None)
    if nf is not None:
        observed["numfast_file"] = snap.norm(nf.__file__)
        observed["numfast_version_attr"] = getattr(nf, "__version__", None)

    # ---- metadata ------------------------------------------------------
    dist = None
    try:
        dist = importlib.metadata.distribution("numfast")
        dist_path = getattr(dist, "_path", None)
        dist_version = dist.version
    except Exception as exc:  # noqa: BLE001
        dist_path, dist_version = None, None
        observed["metadata_error"] = repr(exc)
    observed["metadata_version"] = dist_version
    c.add("metadata.location",
          dist_path is not None and snap.same_path(Path(dist_path).parent,
                                                   contract["site_packages"]),
          contract["site_packages"],
          snap.norm(Path(dist_path).parent) if dist_path else None)
    c.add("metadata.matches-wheel",
          dist_version == contract["wheel_metadata_version"],
          contract["wheel_metadata_version"], dist_version,
          detail="the number is cross-checked against the built wheel, "
                 "never against a hardcoded release")
    site = Path(contract["site_packages"])
    infos = sorted(str(p) for p in site.glob("numfast-*.dist-info")) \
        if site.is_dir() else []
    c.add("metadata.single-dist-info", len(infos) == 1, 1, len(infos),
          detail={"dist_infos": infos,
                  "resolved": snap.norm(dist_path) if dist_path else None})
    origin_published = None
    if origin:
        for p in published:
            if snap.same_path(origin, Path(p["path"]) / "__init__.py") or \
                    snap.norm(origin).startswith(
                        snap.norm(Path(p["path"]).parent).rstrip("/") + "/"):
                origin_published = p
                break
    c.add("import.not-published", origin_published is None, None,
          origin_published,
          detail="published 0.2.1 must not be the import origin")

    # ---- native --------------------------------------------------------
    disable = os.environ.get("NUMFAST_NATIVE_DISABLE")
    c.add("native.no-disable", disable != "1", "unset", disable,
          detail="a disabled native path is a silent fallback")
    env_dll = os.environ.get("NUMFAST_NATIVE_DLL")
    c.add("native.env-pin", snap.same_path(env_dll, contract["native_dll"]),
          contract["native_dll"], snap.norm(env_dll) if env_dll else None)
    dll = contract["native_dll"]
    dll_exists = Path(dll).is_file()
    c.add("native.file", dll_exists, dll, dll if dll_exists else None)
    dll_sha = snap.sha256_file(dll) if dll_exists else None
    c.add("native.sha256", dll_sha == contract["native_sha256"],
          contract["native_sha256"], dll_sha)
    abi = None
    if dll_exists:
        try:
            abi = _native_abi(dll)
        except Exception as exc:  # noqa: BLE001
            observed["native_load_error"] = repr(exc)
    c.add("native.abi", abi == contract["native_abi"],
          contract["native_abi"], abi)
    observed["native_pe_machine"] = _pe_machine(dll) if dll_exists else None
    c.add("native.pe-machine",
          observed["native_pe_machine"] == contract.get("native_machine"),
          contract.get("native_machine"), observed["native_pe_machine"])

    # ---- live package facts ------------------------------------------
    info = None
    if nf is not None:
        try:
            info = nf.native_info()
        except Exception as exc:  # noqa: BLE001
            observed["native_info_error"] = repr(exc)
    observed["native_info"] = info
    c.add("native.reported-path",
          info is not None and snap.same_path(info.get("dll"),
                                             contract["native_dll"]),
          contract["native_dll"], (info or {}).get("dll"))
    effective_dll = ((info or {}).get("dll") or env_dll)
    effective_sha = (snap.sha256_file(effective_dll)
                     if effective_dll and Path(effective_dll).is_file()
                     else None)
    c.add("native.effective-sha256", effective_sha == contract["native_sha256"],
          contract["native_sha256"], effective_sha,
          detail={"effective_dll": snap.norm(effective_dll)
                  if effective_dll else None})

    module_paths = []
    for name, mod in sorted(sys.modules.items()):
        if name == "numfast" or name.startswith("numfast."):
            f = getattr(mod, "__file__", None)
            if f:
                module_paths.append(snap.norm(f))
    outside = [p for p in module_paths
               if not (p == snap.norm(pkg_dir) or
                       p.startswith(snap.norm(pkg_dir).rstrip("/") + "/"))]
    c.add("modules.all-under-installed", not outside, [], outside,
          detail={"modules": len(module_paths)})

    smoke = None
    if nf is not None:
        try:
            got = nf.to_numpy(nf.from_numpy([1, 2, 3]) * 2)
            smoke = [int(x) for x in got]
        except Exception as exc:  # noqa: BLE001
            observed["smoke_error"] = repr(exc)
    c.add("compute.smoke", smoke == [2, 4, 6], [2, 4, 6], smoke)

    loaded = _loaded_native_modules()
    observed["loaded_native_modules"] = loaded
    expected_loaded = contract["native_dll"]
    c.add("native.loaded-modules",
          loaded is not None and all(
              snap.same_path(p, expected_loaded) for p in loaded),
          [expected_loaded], loaded,
          detail="every mapped numfast_native binary must be the pinned one")

    # ---- wheel + installed tree ---------------------------------------
    wheel = Path(contract["wheel"])
    wheel_sha = snap.sha256_file(wheel) if wheel.is_file() else None
    c.add("wheel.file", wheel.is_file(), contract["wheel"], snap.norm(wheel))
    c.add("wheel.sha256", wheel_sha == contract["wheel_sha256"],
          contract["wheel_sha256"], wheel_sha)
    tree, tree_files = snap.tree_sha256(
        Path(origin).resolve().parent if origin else pkg_dir)
    observed["installed_tree_files"] = tree_files
    c.add("install.tree-sha256", tree == contract["installed_tree_sha256"],
          contract["installed_tree_sha256"], tree)

    # ---- source snapshot agreement ------------------------------------
    source_fp = None
    source_error = None
    try:
        source = snap.source_snapshot(source_root)
        source_fp = source["fingerprint"]
        observed["source_head"] = source["head"]
        observed["source_changed"] = len(source["tracked_changes"])
        observed["source_build_inputs"] = source["build_inputs_count"]
    except Exception as exc:  # noqa: BLE001
        source_error = "".join(
            traceback.format_exception_only(type(exc), exc)).strip()
    c.add("source.snapshot", source_fp == contract["source_snapshot_fingerprint"],
          contract["source_snapshot_fingerprint"], source_fp,
          detail=source_error)

    # ---- frozen S28 assets --------------------------------------------
    assets_root = Path(contract["runtime_root"]) / "s28_assets"
    assets = snap.assets_manifest(assets_root)
    assets_fp = snap.assets_fingerprint(assets)
    expected_assets = contract.get("s28_assets") or {}
    observed["s28_assets_fingerprint"] = assets_fp
    c.add("assets.manifest", assets == expected_assets,
          {"files": len(expected_assets)},
          {"files": len(assets),
           "missing": sorted(set(expected_assets) - set(assets))[:5],
           "extra": sorted(set(assets) - set(expected_assets))[:5]})
    c.add("assets.fingerprint",
          assets_fp == contract.get("s28_assets_fingerprint"),
          contract.get("s28_assets_fingerprint"), assets_fp)

    # ---- runtime identity ---------------------------------------------
    python_identity = {
        "version": platform.python_version(),
        "executable": snap.norm(sys.executable),
        "platform": platform.platform(),
        "implementation": platform.python_implementation(),
    }
    observed["python"] = python_identity
    dep_names = list((contract.get("dependencies") or {}).keys())
    deps = _versions(dep_names)
    observed["dependencies"] = deps
    identity, fp = snap.runtime_identity(
        source_snapshot_fp=source_fp, wheel_sha256=wheel_sha,
        installed_tree=tree, native_sha256=dll_sha, native_abi=abi,
        python=python_identity, dependencies=deps)
    observed["runtime_identity"] = identity
    c.add("runtime.fingerprint", fp == contract["runtime_fingerprint"],
          contract["runtime_fingerprint"], fp,
          detail="historical v1 identity; kept unchanged next to v2")

    # ---- extended runtime identity (v2) -------------------------------
    # v1 pinned six dependency names and no deployed script; v2 covers the
    # whole installed dependency set (wgpu/rendercanvas included), the
    # mutable files under <runtime>/scripts and the native facts.
    scripts = snap.scripts_identity(Path(contract["runtime_root"]) /
                                    "scripts")
    observed["deployed_scripts"] = scripts
    all_deps = snap.distribution_versions()
    observed["dependencies_all"] = all_deps
    dep_hashes = snap.dependency_hashes()
    observed["dependency_hashes"] = dep_hashes
    c.add("dependencies.hashes",
          dep_hashes == (contract.get("dependency_hashes") or {}),
          {"packages": len(contract.get("dependency_hashes") or {})},
          {"packages": len(dep_hashes)})
    native_identity = {"sha256": dll_sha, "abi": abi,
                       "machine": observed.get("native_pe_machine")}
    identity_v2, fp_v2 = snap.runtime_identity_v2(
        source_snapshot_fp=source_fp, wheel_sha256=wheel_sha,
        installed_tree=tree, native=native_identity, python=python_identity,
        dependencies=all_deps, deployed_scripts=scripts,
        s28_assets_fingerprint=assets_fp, s28_assets=assets,
        dependency_hashes=dep_hashes)
    observed["runtime_identity_v2"] = identity_v2
    c.add("runtime.fingerprint-v2",
          fp_v2 == contract.get("runtime_fingerprint_v2"),
          contract.get("runtime_fingerprint_v2"), fp_v2,
          detail={"schema": snap.RUNTIME_SCHEMA_V2,
                  "note": "a separate identity: never equivalent to v1"})

    # ---- node/wasm runtime identity -----------------------------------
    # The TS relational build is generated output outside the source
    # snapshot; M02/M03 load it through NUMFAST_TS_DIST.
    ts_dist = (Path(contract["source_root"]) / "numfast-native" /
               "ts-relational" / "dist")
    node_version = None
    try:
        p = subprocess.run(["node", "--version"], capture_output=True,
                           text=True, timeout=60)
        node_version = p.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        node_version = None
    node_identity, node_fp = snap.node_runtime_identity(
        ts_dist=ts_dist, node_version=node_version,
        config_paths=[ts_dist.parent / "package.json",
                      ts_dist.parent / "tsconfig.json"])
    observed["node_runtime_identity"] = node_identity
    c.add("runtime.node-identity",
          node_fp == contract.get("node_runtime_fingerprint"),
          contract.get("node_runtime_fingerprint"), node_fp,
          blocking=task in ("M02", "M03"),
          detail={"ts_dist": snap.norm(ts_dist), "node": node_version})

    status = "PASS" if c.passed else "BLOCKED_ENVIRONMENT"
    process = {
        "pid": os.getpid(),
        "cwd": os.getcwd(),
        "argv": sys.argv,
        "ancestry": _ancestry(),
    }
    native_summary = {
        "dll": contract["native_dll"],
        "sha256": dll_sha,
        "expected_sha256": contract["native_sha256"],
        "abi": abi,
        "expected_abi": contract["native_abi"],
        "machine": observed.get("native_pe_machine"),
        "reported_path": (info or {}).get("dll"),
        "effective_sha256": effective_sha,
        "loaded_modules": loaded,
    }
    rec = {
        "schema": SCHEMA,
        "status": status,
        "attempt_id": Path(attempt_dir).name if attempt_dir else None,
        "attempt_dir": snap.norm(attempt_dir) if attempt_dir else None,
        "mode": mode,
        "task": task,
        "trial": str(trial) if trial else None,
        "generated_at": _now(),
        "contract": snap.norm(contract_path),
        "runtime_root": contract["runtime_root"],
        "source_root": contract["source_root"],
        "runtime_fingerprint": fp,
        "runtime_fingerprint_v2": fp_v2,
        "s28_runtime_fingerprint": fp_v2,
        "s28_assets_fingerprint": assets_fp,
        "node_runtime_fingerprint": node_fp,
        "expected_runtime_fingerprint": contract["runtime_fingerprint"],
        "source_snapshot_fingerprint": source_fp,
        "expected_source_snapshot_fingerprint":
            contract["source_snapshot_fingerprint"],
        "failed_checks": c.failed(),
        "checks": c.rows,
        "observed": observed,
        "native": native_summary,
        "process": process,
        "invocation": {
            "attempt_id": Path(attempt_dir).name if attempt_dir else None,
            "attempt_dir": snap.norm(attempt_dir) if attempt_dir else None,
            "contract": snap.norm(contract_path),
            "task": task,
            "mode": mode,
            "trial": str(trial) if trial else None,
            "cwd": os.getcwd(),
            "argv": sys.argv,
            "command": subprocess.list2cmdline([sys.executable] + sys.argv),
            "python": snap.norm(sys.executable),
            "finished_at": _now(),
        },
    }
    return rec


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--contract", default=None)
    ap.add_argument("--mode", default=None)
    ap.add_argument("--task", default=None)
    ap.add_argument("--trial", default=None)
    ap.add_argument("--attempts-root", default=None)
    args = ap.parse_args(argv)
    contract_path = Path(args.contract) if args.contract else _default_contract()
    attempts_root = (Path(args.attempts_root) if args.attempts_root
                     else default_attempts_root(contract_path))
    try:
        attempt_dir, attempt_id = create_attempt_dir(
            attempts_root, args.task, args.mode)
    except OSError as exc:
        sys.stderr.write(
            "S28 preflight evidence collision under %s: %s\n"
            % (attempts_root, exc))
        return EXIT_EVIDENCE_COLLISION
    stderr_text = ""
    try:
        rec = run(contract_path, args.mode, args.task, args.trial,
                  attempt_dir)
        exit_code = EXIT_PASS if rec["status"] == "PASS" else EXIT_BLOCKED
    except Exception as exc:  # noqa: BLE001 - a crash is a blocked trial
        stderr_text = traceback.format_exc()
        rec = {
            "schema": SCHEMA,
            "status": "BLOCKED_ENVIRONMENT",
            "attempt_id": attempt_id,
            "attempt_dir": snap.norm(attempt_dir),
            "mode": args.mode,
            "task": args.task,
            "trial": str(args.trial) if args.trial else None,
            "generated_at": _now(),
            "crash": "".join(traceback.format_exception_only(
                type(exc), exc)).strip(),
            "traceback": stderr_text,
            "failed_checks": ["crash"],
            "checks": [],
            "observed": {},
            "native": {},
            "process": {"pid": os.getpid(), "cwd": os.getcwd(),
                        "argv": sys.argv, "ancestry": _ancestry()},
            "invocation": {
                "attempt_id": attempt_id,
                "attempt_dir": snap.norm(attempt_dir),
                "contract": snap.norm(contract_path),
                "task": args.task,
                "mode": args.mode,
                "trial": str(args.trial) if args.trial else None,
                "cwd": os.getcwd(),
                "argv": sys.argv,
                "command": subprocess.list2cmdline(
                    [sys.executable] + sys.argv),
                "python": snap.norm(sys.executable),
                "finished_at": _now(),
            },
        }
        exit_code = EXIT_BLOCKED
    stdout_text = json.dumps({
        "status": rec["status"],
        "runtime_fingerprint": rec.get("runtime_fingerprint"),
        "runtime_fingerprint_v2": rec.get("runtime_fingerprint_v2"),
        "node_runtime_fingerprint": rec.get("node_runtime_fingerprint"),
        "failed": rec.get("failed_checks"),
        "attempt_id": rec.get("attempt_id"),
        "evidence": rec.get("attempt_dir"),
    }, ensure_ascii=True) + "\n"
    write_attempt(attempt_dir, rec, stdout_text=stdout_text,
                  stderr_text=stderr_text, exit_code=exit_code)
    sys.stdout.write(stdout_text)
    sys.stdout.flush()
    if stderr_text:
        sys.stderr.write(stderr_text)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
