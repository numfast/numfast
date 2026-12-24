# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""S28 runtime contract for the harness.

One reader of ``<runtime_root>/runtime.json`` (written by
``runtime/build_runtime.py``), one child-environment overlay, one preflight
invocation. Every trial subprocess - the agent CLI and everything it
spawns - gets the same local NumFast through this overlay, and no trial
starts without a passing provenance preflight.

No runtime configured is NOT a reason to fall back to the checkout: an
agent trial is blocked instead (``NO SILENT FALLBACK``).
"""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

DEFAULT_ROOT = str(Path(os.environ.get("TEMP") or os.environ.get("TMP") or
                        "/tmp") / "opencode" / "s28-runtime")
CONTRACT_ENV = "S28_RUNTIME_CONTRACT"
ROOT_ENV = "S28_RUNTIME_ROOT"
EVIDENCE_ENV = "S28_PREFLIGHT_EVIDENCE"


def runtime_root():
    return Path(os.environ.get(ROOT_ENV) or DEFAULT_ROOT)


def contract_path():
    p = os.environ.get(CONTRACT_ENV)
    return Path(p) if p else runtime_root() / "runtime.json"


def configured():
    return contract_path().is_file()


def contract():
    return json.loads(contract_path().read_text(encoding="utf-8"))


def fingerprint():
    return contract()["runtime_fingerprint"]


def fingerprint_v2():
    """The extended identity, recorded separately from the v1 fingerprint."""
    return contract().get("runtime_fingerprint_v2")


def node_fingerprint():
    return contract().get("node_runtime_fingerprint")


def evidence_root():
    """Root of the immutable per-attempt evidence tree.

    Each preflight creates its own ``<task>/<mode>/<attempt_id>/`` below
    this root, so parallel trials never share a file.
    """
    p = os.environ.get(EVIDENCE_ENV)
    return Path(p) if p else runtime_root() / "evidence" / "attempts"


def child_env(base):
    """Overlay the runtime contract on a trial environment.

    PATH and VIRTUAL_ENV make a child SHELL resolve the same interpreter;
    NUMFAST_NATIVE_DLL pins the native binary so no cargo build tree can be
    picked up; PYTHONPATH is emptied so the checkout cannot leak in.
    """
    c = contract()
    env = dict(base)
    scripts = str(Path(c["venv"]) / "Scripts")
    env["PATH"] = scripts + os.pathsep + env.get("PATH", "")
    env["VIRTUAL_ENV"] = c["venv"]
    env["PYTHONPATH"] = ""
    env["PYTHONNOUSERSITE"] = "1"
    env.pop("PYTHONHOME", None)
    env["NUMFAST_NATIVE_DLL"] = c["native_dll"]
    env.pop("NUMFAST_NATIVE_DISABLE", None)
    env[ROOT_ENV] = c["runtime_root"]
    env[CONTRACT_ENV] = str(contract_path().resolve())
    env["S28_SOURCE_ROOT"] = c["source_root"]
    env["S28_RUNTIME_FINGERPRINT"] = c["runtime_fingerprint"]
    if c.get("runtime_fingerprint_v2"):
        env["S28_RUNTIME_FINGERPRINT_V2"] = c["runtime_fingerprint_v2"]
    if c.get("node_runtime_fingerprint"):
        env["S28_NODE_RUNTIME_FINGERPRINT"] = c["node_runtime_fingerprint"]
    return env


def _shell(cmd):
    if os.name == "nt":
        return ["cmd", "/c", subprocess.list2cmdline(cmd)]
    return ["/bin/sh", "-c", shlex.join(cmd)]


def run_preflight(env, *, mode, task, trial, attempts_root=None, timeout=600):
    """Run the provenance preflight through a real shell; return its record.

    The shell is the point: the environment must be inherited by a real
    subprocess, not just set inside this Python process. The interpreter is
    the contract's ABSOLUTE path, and the preflight writes its own
    immutable attempt directory under ``attempts_root`` (task and mode are
    part of that path, the trial is recorded inside).
    """
    c = contract()
    root = Path(attempts_root) if attempts_root else evidence_root()
    cmd = [c["python"], str(Path(c["runtime_root"]) / "scripts" /
                           "preflight.py"),
           "--mode", str(mode), "--task", str(task or ""),
           "--trial", str(trial) if trial else "",
           "--attempts-root", str(root)]
    shell = _shell(cmd)
    p = subprocess.run(shell, env=env, cwd=str(trial) if trial else None,
                       capture_output=True, text=True, timeout=timeout)
    entry = None
    for line in reversed((p.stdout or "").splitlines()):
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            entry = json.loads(line)
        except ValueError:
            continue
        break
    rec = None
    evidence = Path(entry["evidence"]) / "preflight.json" \
        if entry and entry.get("evidence") else None
    if evidence is not None and evidence.is_file():
        try:
            rec = json.loads(evidence.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            rec = None
    return {
        "status": (rec or {}).get("status", "BLOCKED_ENVIRONMENT"),
        "runtime_fingerprint": (rec or {}).get("runtime_fingerprint"),
        "runtime_fingerprint_v2": (rec or {}).get("runtime_fingerprint_v2"),
        "node_runtime_fingerprint": (rec or {}).get(
            "node_runtime_fingerprint"),
        "failed_checks": (rec or {}).get("failed_checks"),
        "attempt_id": (rec or {}).get("attempt_id"),
        "evidence": str(evidence) if evidence is not None else None,
        "attempt_dir": str(evidence.parent) if evidence is not None else None,
        "shell": shell,
        "code": p.returncode,
        "stdout_tail": p.stdout[-2000:],
        "stderr_tail": p.stderr[-2000:],
    }


def blocked_reason(pre):
    return ("runtime preflight %s: %s (evidence %s)" % (
        pre.get("status"), ", ".join(pre.get("failed_checks") or []) or "-",
        pre.get("evidence")))


if __name__ == "__main__":  # tiny diagnostic: python runtime.py
    print(json.dumps({"contract": str(contract_path()),
                      "configured": configured(),
                      "fingerprint": fingerprint() if configured() else None,
                      "python": sys.executable}, indent=1))
