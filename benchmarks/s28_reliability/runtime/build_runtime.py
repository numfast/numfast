# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""Build the hermetic S28 runtime from the current numfast working tree.

    python build_runtime.py [--repo C:/App/numfast/numfast] \
        [--root C:/Users/<u>/AppData/Local/Temp/opencode/s28-runtime] \
        [--rebuild]

What it does, all under ``--root`` (never in the repository):

1. hashes the working tree (``snapshot.py``) - the SOURCE SNAPSHOT;
2. copies exactly the hashed build inputs into ``<root>/source``;
3. creates ``<root>/venv`` from the given Python and installs the pinned
   dependency set;
4. builds a wheel FROM THE COPY (so the wheel is provably the hashed
   content, not something the repository changed underneath) and installs
   it into the venv;
5. probes the installed package, the native DLL and the interpreter, then
   writes ``runtime.json`` (the one environment contract),
   ``source_snapshot.json`` and ``build_record.json``;
6. writes the shell launchers (``s28_env.cmd`` / ``.sh``,
   ``s28_preflight.cmd`` / ``.sh``) and copies ``preflight.py`` +
   ``snapshot.py`` into ``<root>/scripts``.

No file of the repository is created or modified.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import snapshot as snap  # noqa: E402

DEFAULT_REPO = "C:/App/numfast/numfast"
DEFAULT_ROOT = str(Path(os.environ.get("TEMP") or os.environ.get("TMP") or
                        "/tmp") / "opencode" / "s28-runtime")
DEFAULT_PYTHON = ("C:/Users/Mikech/AppData/Local/Programs/Python/"
                  "Python314/python.exe")

#: Exact dependency set of the runtime (versions pinned at build time; the
#: recorded ones in runtime.json are the source of truth for a run).
#: wgpu/rendercanvas are the WebGPU stack the GPU trials actually load - the
#: v1 identity missed them, the v2 identity covers the whole installed set.
DEPENDENCIES = [
    "numpy==2.5.1",
    "pandas==3.0.3",
    "pyarrow==25.0.1",
    "pytest==9.1.1",
    "psutil",
    "setuptools==84.2.1",
    "wheel",
    "wgpu==0.33.0",
    "rendercanvas==3.1.2",
]

#: Names of the v1 identity. Kept exactly as they were: v1 is historical and
#: is never recomputed to equal an extended identity (see runtime_identity_v2).
DEP_NAMES = ["numpy", "pandas", "pyarrow", "pytest", "psutil", "setuptools"]


def log(msg):
    print("[s28-runtime] " + msg, flush=True)


def node_version():
    """The Node.js version the TS runtime is exercised with, or None."""
    import shutil
    exe = shutil.which("node")
    if not exe:
        return None
    p = subprocess.run([exe, "--version"], capture_output=True, text=True)
    return p.stdout.strip() or None


def run(cmd, *, cwd=None, env=None):
    log("$ " + " ".join(str(c) for c in cmd))
    base = dict(os.environ if env is None else env)
    for key in ("PYTHONPATH", "PYTHONHOME", "NUMFAST_NATIVE_DLL",
                "NUMFAST_NATIVE_DISABLE"):
        base.pop(key, None)
    p = subprocess.run([str(c) for c in cmd], cwd=cwd, env=base,
                       capture_output=True, text=True)
    if p.returncode != 0:
        sys.stderr.write(p.stdout[-4000:])
        sys.stderr.write(p.stderr[-4000:])
        raise SystemExit("command failed (%d): %s" % (p.returncode, cmd))
    return p


def posix_path(win):
    p = str(Path(win))
    if len(p) >= 2 and p[1] == ":":
        return "/" + p[0].lower() + p[2:].replace("\\", "/")
    return p.replace("\\", "/")


def win_path(path):
    return snap.norm(path).replace("/", "\\")


def write_text(path, text, newline="\n"):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline=newline) as fh:
        fh.write(text)


def metadata_version(dist_infos):
    for info in dist_infos:
        meta = info / "METADATA"
        if meta.is_file():
            for line in meta.read_text(encoding="utf-8",
                                      errors="replace").splitlines():
                if line.startswith("Version:"):
                    return line.split(":", 1)[1].strip()
    return None


def wheel_metadata_version(wheel):
    """Version read from the wheel itself, never from the installed copy."""
    with zipfile.ZipFile(wheel) as z:
        name = next(n for n in z.namelist()
                    if n.endswith(".dist-info/METADATA"))
        for line in z.read(name).decode("utf-8").splitlines():
            if line.startswith("Version:"):
                return line.split(":", 1)[1].strip()
    return None


def published_candidates():
    """Other numfast installs this machine can import - never the origin."""
    out = []
    roots = [
        Path(os.environ.get("LOCALAPPDATA") or "") /
        "Programs/Python",
    ]
    seen = set()
    for base in roots:
        if not base.is_dir():
            continue
        for py in sorted(base.glob("Python*/Lib/site-packages")):
            pkg = py / "numfast"
            if not pkg.is_dir():
                continue
            key = snap.norm(pkg)
            if key in seen:
                continue
            seen.add(key)
            infos = sorted(py.glob("numfast-*.dist-info"))
            out.append({"path": key, "site_packages": snap.norm(py),
                        "version": metadata_version(infos),
                        "discovered_by": "site-packages scan"})
    return out


def probe_python(py):
    code = r"""
import json, platform, sys
import numfast as nf
import importlib.metadata as md
import hashlib
from pathlib import Path
pkg = Path(nf.__file__).resolve().parent
def _sha(p):
    if p is None or not p.is_file():
        return None
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()
dep_hashes = {}
for dist in md.distributions():
    name = (dist.metadata or {}).get("Name")
    if not name or name.lower() == "numfast":
        continue
    base = getattr(dist, "_path", None)
    p = Path(base) if base else None
    dep_hashes[name] = {"version": dist.version,
                        "metadata_sha256": _sha(p / "METADATA") if p else None,
                        "record_sha256": _sha(p / "RECORD") if p else None}
dep_hashes = dict(sorted(dep_hashes.items(), key=lambda kv: kv[0].lower()))
deps = {}
for name in %r:
    try:
        deps[name] = md.version(name)
    except md.PackageNotFoundError:
        deps[name] = None
deps_all = {}
for dist in md.distributions():
    name = (dist.metadata or {}).get("Name")
    if name and name.lower() != "numfast":
        deps_all[name] = dist.version
deps_all = dict(sorted(deps_all.items(), key=lambda kv: kv[0].lower()))
try:
    dist = md.distribution("numfast")
    dist_path = str(dist._path)
    dist_version = dist.version
except Exception as exc:
    dist_path, dist_version = None, None
print(json.dumps({
    "executable": sys.executable,
    "version": platform.python_version(),
    "implementation": platform.python_implementation(),
    "compiler": platform.python_compiler(),
    "platform": platform.platform(),
    "machine": platform.machine(),
    "package": str(pkg),
    "package_file": str(Path(nf.__file__).resolve()),
    "version_attr": getattr(nf, "__version__", None),
    "native_info": nf.native_info(),
    "dist_path": dist_path,
    "dist_version": dist_version,
    "dependencies": deps,
    "dependencies_all": deps_all,
    "dependency_hashes": dep_hashes,
}))
""" % (DEP_NAMES,)
    p = run([py, "-c", code])
    return json.loads(p.stdout.strip().splitlines()[-1])


def native_facts(dll):
    code = r"""
import ctypes, json, sys
dll = sys.argv[1]
lib = ctypes.WinDLL(dll) if sys.platform.startswith("win") else ctypes.CDLL(dll)
fn = getattr(lib, "nf_abi_version")
fn.restype = ctypes.c_int
data = open(dll, "rb").read(4096)
machine = None
if data[:2] == b"MZ":
    off = int.from_bytes(data[0x3C:0x40], "little")
    if data[off:off+4] == b"PE\0\0":
        m = int.from_bytes(data[off+4:off+6], "little")
        machine = {0x8664: "x86_64", 0xAA64: "arm64", 0x14C: "x86"}.get(
            m, "0x%04x" % m)
print(json.dumps({"abi": int(fn()), "machine": machine}))
"""
    p = run([sys.executable, "-c", code, str(dll)])
    return json.loads(p.stdout.strip().splitlines()[-1])


def write_launchers(root, contract):
    """Write <root>/scripts + the shell launchers from a runtime contract."""
    root = Path(root)
    scripts = root / "scripts"
    scripts.mkdir(parents=True, exist_ok=True)
    for name in ("preflight.py", "snapshot.py"):
        shutil.copyfile(HERE / name, scripts / name)
    rt = win_path(root)
    dllw = win_path(Path(contract["native_dll"]))
    runtime_fp = contract["runtime_fingerprint"]
    repo = Path(contract["source_root"])
    cmd = f"""@echo off
rem S28 runtime contract - generated by build_runtime.py. Do not edit.
set "S28_RUNTIME_ROOT={rt}"
set "S28_RUNTIME_CONTRACT=%S28_RUNTIME_ROOT%\\runtime.json"
set "S28_SOURCE_ROOT={win_path(repo)}"
set "S28_RUNTIME_FINGERPRINT={runtime_fp}"
set "VIRTUAL_ENV=%S28_RUNTIME_ROOT%\\venv"
set "S28_RUNTIME_PYTHON=%VIRTUAL_ENV%\\Scripts\\python.exe"
set "PATH=%VIRTUAL_ENV%\\Scripts;%PATH%"
set "PYTHONPATH="
set "PYTHONHOME="
set "PYTHONNOUSERSITE=1"
set "NUMFAST_NATIVE_DLL={dllw}"
set "NUMFAST_NATIVE_DISABLE="
if not "%~1"=="" (
  %*
  exit /b %ERRORLEVEL%
)
exit /b 0
"""
    write_text(root / "s28_env.cmd", cmd, newline="\r\n")
    pre_cmd = """@echo off
rem S28 runtime preflight - generated by build_runtime.py. Do not edit.
call "%~dp0s28_env.cmd"
"%S28_RUNTIME_PYTHON%" "%S28_RUNTIME_ROOT%\\scripts\\preflight.py" %*
exit /b %ERRORLEVEL%
"""
    write_text(root / "s28_preflight.cmd", pre_cmd, newline="\r\n")

    posix_root = posix_path(root)
    posix_venv = posix_path(root / "venv")
    sh = f"""# S28 runtime contract - generated by build_runtime.py. Do not edit.
# Usage: . "{posix_root}/s28_env.sh"
export S28_RUNTIME_ROOT="{posix_root}"
export S28_RUNTIME_CONTRACT="$S28_RUNTIME_ROOT/runtime.json"
export S28_SOURCE_ROOT="{posix_path(repo)}"
export S28_RUNTIME_FINGERPRINT="{runtime_fp}"
export VIRTUAL_ENV="{posix_venv}"
export S28_RUNTIME_PYTHON="$VIRTUAL_ENV/Scripts/python.exe"
export PATH="$VIRTUAL_ENV/Scripts:$PATH"
export PYTHONPATH=""
unset PYTHONHOME
export PYTHONNOUSERSITE=1
export NUMFAST_NATIVE_DLL="{dllw}"
unset NUMFAST_NATIVE_DISABLE
"""
    write_text(root / "s28_env.sh", sh)
    pre_sh = """#!/usr/bin/env bash
# S28 runtime preflight - generated by build_runtime.py. Do not edit.
set -uo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
. "$here/s28_env.sh"
exec "$S28_RUNTIME_PYTHON" "$S28_RUNTIME_ROOT/scripts/preflight.py" "$@"
"""
    write_text(root / "s28_preflight.sh", pre_sh)
    os.chmod(root / "s28_preflight.sh", 0o755)


def build_s28_assets(root, repo):
    """Copy the frozen S28 assets (tasks/oracles/runner, fixtures, workflow
    materials) into ``<root>/s28_assets`` and hash every file."""
    dest = root / "s28_assets"
    shutil.rmtree(dest, ignore_errors=True)
    base = repo / "benchmarks" / "s28_reliability"
    pairs = []
    for name in ("tasks_v2.py", "oracles_v2.py", "runner_v2.py",
                 "reevaluate.py"):
        pairs.append((base / name, name))
    for name in ("nulls.csv", "retail.csv"):
        pairs.append((base / "fixtures" / name, "fixtures/" + name))
    docs = [("llms.txt", "docs/llms.txt")]
    for name in ("AGENT_GUIDE.md", "API.md", "INSTALL.md", "QUICKSTART.md",
                 "CONTRACTS.md", "EVIDENCE_MODEL.md"):
        docs.append((f"docs/{name}", f"docs/{name}"))
    docs.append(("KNOWN_LIMITATIONS.md", "docs/KNOWN_LIMITATIONS.md"))
    for src_rel, dst_rel in docs:
        pairs.append((repo / src_rel, dst_rel))
    for skill in ("numfast", "table", "series", "tensor-gpu", "node-browser"):
        pairs.append((repo / "skills" / skill / "SKILL.md",
                      f"skills/{skill}/SKILL.md"))
    for ex in ("quickstart.py", "quickstart_join.py", "app_aggregate.py"):
        pairs.append((repo / "examples" / ex, f"examples/{ex}"))
    for name in ("agent_ops.json", "workflow_guide.md"):
        pairs.append((base / "materials" / name, f"agent/{name}"))
    for src, dst in pairs:
        if not src.is_file():
            raise SystemExit("missing S28 asset: %s" % src)
        target = dest / dst
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, target)
    manifest = snap.assets_manifest(dest)
    return dest, manifest, snap.assets_fingerprint(manifest)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=DEFAULT_REPO)
    ap.add_argument("--root", default=DEFAULT_ROOT)
    ap.add_argument("--python", default=DEFAULT_PYTHON)
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--skip-deps", action="store_true")
    ap.add_argument("--refresh-launchers", action="store_true",
                    help="rewrite <root>/scripts and the launchers from the "
                         "existing runtime.json; no venv/wheel work")
    args = ap.parse_args(argv)

    repo = Path(args.repo).resolve()
    root = Path(args.root).resolve()
    if args.refresh_launchers:
        contract_file = root / "runtime.json"
        if not contract_file.is_file():
            raise SystemExit("no runtime.json under %s; build it first" % root)
        write_launchers(
            root, json.loads(contract_file.read_text(encoding="utf-8")))
        log("scripts + launchers refreshed under %s" % root)
        return 0
    host_py = Path(args.python)
    if not host_py.is_file():
        raise SystemExit("host python not found: %s" % host_py)
    if (root / "runtime.json").exists() and not args.rebuild:
        raise SystemExit("%s already holds a runtime; pass --rebuild to "
                         "replace it" % root)

    started = time.time()
    root.mkdir(parents=True, exist_ok=True)
    if args.rebuild:
        for name in ("venv", "wheelhouse", "source", "scripts"):
            shutil.rmtree(root / name, ignore_errors=True)
        for name in ("runtime.json", "source_snapshot.json",
                     "build_record.json"):
            (root / name).unlink(missing_ok=True)

    # 1. source snapshot -------------------------------------------------
    log("hashing the working tree %s" % repo)
    source = snap.source_snapshot(repo)
    if source["missing_build_inputs"]:
        raise SystemExit("build inputs vanished during the scan: %s"
                         % source["missing_build_inputs"])
    log("source fingerprint %s (%d build inputs, %d bytes)" % (
        source["fingerprint"], source["build_inputs_count"],
        source["build_inputs_bytes"]))
    write_text(root / "source_snapshot.json",
               json.dumps(source, indent=1, ensure_ascii=True) + "\n")

    # 2. exact copy of the hashed build inputs ---------------------------
    src_copy = root / "source"
    shutil.rmtree(src_copy, ignore_errors=True)
    for row in source["build_inputs"]:
        dst = src_copy / row["path"]
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(repo / row["path"], dst)
    log("copied %d build inputs to %s" % (len(source["build_inputs"]), src_copy))

    # 2b. frozen S28 assets (tasks/oracles/runner, fixtures, materials) --
    assets_dir, assets_manifest, assets_fp = build_s28_assets(root, repo)
    log("frozen S28 assets under %s (%d files, %s)" % (
        assets_dir, len(assets_manifest), assets_fp))

    # 3. venv + dependencies --------------------------------------------
    venv = root / "venv"
    if not (venv / "Scripts" / "python.exe").is_file() and not (
            venv / "bin" / "python").is_file():
        log("creating venv with %s" % host_py)
        run([host_py, "-m", "venv", venv])
    py = venv / ("Scripts" if os.name == "nt" else "bin") / (
        "python.exe" if os.name == "nt" else "python")
    if not py.is_file():
        raise SystemExit("venv python missing: %s" % py)
    if os.name == "nt":
        # The Windows launchers are a real bypass: `py` and `python3` resolve
        # to other interpreters with the published 0.2.1 installed. Shadow
        # them inside the venv's own Scripts directory, which is first on the
        # contract PATH.
        for alias in ("py.cmd", "python3.cmd"):
            write_text(venv / "Scripts" / alias,
                       '@echo off\n"%~dp0python.exe" %*\nexit /b %ERRORLEVEL%\n',
                       newline="\r\n")
        # Git Bash does not use PATHEXT: it would exec the Windows launcher
        # `py.exe`. An extensionless bash shim next to the .cmd shadows it for
        # bash while cmd.exe keeps using py.cmd.
        for alias in ("py", "python3"):
            shim = venv / "Scripts" / alias
            write_text(shim,
                       '#!/usr/bin/env bash\n'
                       'exec "$(dirname "$0")/python.exe" "$@"\n')
            shim.chmod(0o755)
    if not args.skip_deps:
        run([py, "-m", "pip", "install", "--disable-pip-version-check",
             "--no-input"] + DEPENDENCIES)

    # 4. wheel from the copy, then install ------------------------------
    wheelhouse = root / "wheelhouse"
    wheelhouse.mkdir(parents=True, exist_ok=True)
    for old in wheelhouse.glob("*.whl"):
        old.unlink()
    run([py, "-m", "pip", "wheel", str(src_copy), "--no-deps",
         "--no-build-isolation", "-w", str(wheelhouse)])
    wheels = sorted(wheelhouse.glob("numfast-*.whl"))
    if len(wheels) != 1:
        raise SystemExit("expected one numfast wheel, got %s" % wheels)
    wheel = wheels[0]
    run([py, "-m", "pip", "install", "--disable-pip-version-check",
         "--no-input", "--force-reinstall", "--no-deps", str(wheel)])

    # 5. probe the installed runtime ------------------------------------
    facts = probe_python(py)
    package = Path(facts["package"])
    dll = package / "_native" / "numfast_native.dll"
    if not dll.is_file():
        dll = package / "_native" / "libnumfast_native.so"
    if not dll.is_file():
        raise SystemExit("installed package carries no native binary: %s"
                         % (package / "_native"))
    native = native_facts(dll)
    dll_sha = snap.sha256_file(dll)
    wheel_sha = snap.sha256_file(wheel)
    tree, tree_files = snap.tree_sha256(package)
    site_packages = Path(facts["dist_path"]).parent if facts["dist_path"] \
        else package.parent
    deps = facts["dependencies"]
    dependency_hashes = facts["dependency_hashes"]
    python_identity = {
        "version": facts["version"],
        "executable": snap.norm(py),
        "platform": facts["platform"],
        "implementation": facts["implementation"],
    }
    identity, runtime_fp = snap.runtime_identity(
        source_snapshot_fp=source["fingerprint"], wheel_sha256=wheel_sha,
        installed_tree=tree, native_sha256=dll_sha,
        native_abi=native["abi"], python=python_identity,
        dependencies=deps)
    published = published_candidates()
    log("runtime fingerprint %s" % runtime_fp)

    contract = {
        "schema": snap.CONTRACT_SCHEMA,
        "runtime_root": snap.norm(root),
        "source_root": snap.norm(repo),
        "source_head": source["head"],
        "git_dirty": bool(source.get("git_status")),
        "git_status": source.get("git_status", []),
        "venv": snap.norm(venv),
        "python": snap.norm(py),
        "python_version": facts["version"],
        "python_compiler": facts["compiler"],
        "site_packages": snap.norm(site_packages),
        "numfast_package": snap.norm(package),
        "numfast_file": facts["package_file"],
        "native_dll": snap.norm(dll),
        "native_sha256": dll_sha,
        "native_abi": native["abi"],
        "native_machine": native["machine"],
        "wheel": snap.norm(wheel),
        "wheel_filename": wheel.name,
        "wheel_sha256": wheel_sha,
        "wheel_metadata_version": wheel_metadata_version(wheel),
        "installed_metadata_version": facts["dist_version"],
        "installed_tree_sha256": tree,
        "installed_tree_files": tree_files,
        "source_snapshot_fingerprint": source["fingerprint"],
        "source_snapshot_file": snap.norm(root / "source_snapshot.json"),
        "runtime_fingerprint": runtime_fp,
        "runtime_identity": identity,
        "dependencies": deps,
        "dependency_hashes": dependency_hashes,
        "dependency_requirements": DEPENDENCIES,
        "s28_assets_root": snap.norm(assets_dir),
        "s28_assets_fingerprint": assets_fp,
        "s28_assets": assets_manifest,
        "published_candidates": published,
        "forbidden_roots": sorted(
            {snap.norm(Path(p["site_packages"])) for p in published} |
            {snap.norm(repo), snap.norm(repo.parent / "app-builder")}),
        "build": {
            "host_python": snap.norm(host_py),
            "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(started)),
            "finished": None,
            "wheel_builder": "pip wheel --no-build-isolation from "
                             "<runtime>/source",
            "source_copy": snap.norm(src_copy),
        },
    }
    contract["build"]["finished"] = time.strftime(
        "%Y-%m-%dT%H:%M:%SZ", time.gmtime())

    # 6. scripts + launchers --------------------------------------------
    # The scripts are written first: their hashes are part of the v2 identity.
    write_launchers(root, contract)
    deployed = snap.scripts_identity(root / "scripts")
    native_identity = {"sha256": dll_sha, "abi": native["abi"],
                       "machine": native["machine"]}
    identity_v2, fp_v2 = snap.runtime_identity_v2(
        source_snapshot_fp=source["fingerprint"], wheel_sha256=wheel_sha,
        installed_tree=tree, native=native_identity,
        python=python_identity, dependencies=facts["dependencies_all"],
        deployed_scripts=deployed,
        s28_assets_fingerprint=assets_fp, s28_assets=assets_manifest,
        dependency_hashes=dependency_hashes)
    contract["s28_runtime_fingerprint"] = fp_v2
    ts_dist = repo / "numfast-native" / "ts-relational" / "dist"
    node_identity, node_fp = snap.node_runtime_identity(
        ts_dist=ts_dist, node_version=node_version(),
        config_paths=[ts_dist.parent / "package.json",
                      ts_dist.parent / "tsconfig.json"])
    contract["runtime_identity_v2"] = identity_v2
    contract["runtime_fingerprint_v2"] = fp_v2
    contract["node_runtime_identity"] = node_identity
    contract["node_runtime_fingerprint"] = node_fp
    log("runtime fingerprint v2 %s" % fp_v2)
    log("node runtime fingerprint %s" % node_fp)
    write_text(root / "runtime.json",
               json.dumps(contract, indent=1, ensure_ascii=True) + "\n")

    record = {
        "schema": "s28-runtime-build-record-v1",
        "built_at": contract["build"]["finished"],
        "source_snapshot": source,
        "contract": contract,
        "host_python": snap.norm(host_py),
        "repo_status_after_build": status_lines(repo),
    }
    write_text(root / "build_record.json",
               json.dumps(record, indent=1, ensure_ascii=True) + "\n")
    log("runtime ready: %s" % root)
    print(json.dumps({
        "runtime_root": snap.norm(root),
        "runtime_fingerprint": runtime_fp,
        "source_snapshot_fingerprint": source["fingerprint"],
        "native_sha256": dll_sha,
        "wheel": wheel.name,
    }, indent=1))
    return 0


def status_lines(repo):
    p = subprocess.run(["git", "-C", str(repo), "status", "--porcelain"],
                       capture_output=True, text=True)
    return [line for line in p.stdout.splitlines() if line.strip()]


if __name__ == "__main__":
    raise SystemExit(main())
