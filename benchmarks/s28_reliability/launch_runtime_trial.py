# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""Launcher for one S28 blind trial with process-level cwd isolation.

The previous subagent launcher inherited the parent session directory
(``C:\\App\\numfast``) as the shell cwd for some trials. This launcher
spawns the real OpenCode CLI with ``cwd=<trial workspace>`` so the CLI
session directory and every shell call inheriting it are rooted in the
workspace. No cwd instruction is added to the prompt; the fix is here.

The launcher records its own SHA-256 and a distinct execution-contract
identity (``s28-cli-launcher-cwd-workspace-v1``) so this configuration is
not presented as identical to the earlier subagent launcher.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

LAUNCHER_VERSION = "s28-cli-launcher-cwd-workspace-v3"
PREVIOUS_LAUNCHER_VERSION = "s28-cli-launcher-cwd-workspace-v2"
LEGACY_LAUNCHER_VERSION = "s28-subagent-inherited-session-cwd-v1"
REMOVE_ENV = ("PYTHONPATH", "PYTHONHOME", "NUMFAST_NATIVE_DLL",
              "NUMFAST_NATIVE_DISABLE", "NUMFAST_CACHE_DIR",
              "OPENCODE", "OPENCODE_PASSWORD", "OPENCODE_SERVER_PASSWORD",
              "OPENCODE_SESSION_ID", "OPENCODE_TERMINAL",
              "INIT_CWD", "OLDPWD", "PWD")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def now_utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def resolve_opencode_exe():
    """Resolve the real CLI binary, bypassing the npm .cmd wrapper.

    The .cmd shim expands %* through cmd.exe, which truncates a multiline
    prompt at the first newline (attempt-03 was invalidated by that).
    """
    found = shutil.which("opencode") or "opencode"
    p = Path(found)
    if p.suffix.lower() in (".cmd", ".bat"):
        cand = (p.parent / "node_modules" / "@opencode" / "cli" / "bin" /
                "opencode.exe")
        if cand.is_file():
            return str(cand), "direct-exe (bypassing %s)" % p.name
    return found, "which"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--attempt-id", required=True)
    ap.add_argument("--task", required=True)
    ap.add_argument("--mode", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--trial-dir", required=True)
    ap.add_argument("--workspace", required=True)
    ap.add_argument("--prompt-file", required=True)
    ap.add_argument("--record-out", required=True)
    ap.add_argument("--events-out", required=True)
    ap.add_argument("--stdout-out", required=True)
    ap.add_argument("--stderr-out", required=True)
    ap.add_argument("--runtime-contract", required=True)
    args = ap.parse_args(argv)

    here = Path(__file__).resolve()
    trial_dir = Path(args.trial_dir).resolve()
    workspace = Path(args.workspace).resolve()
    prompt_file = Path(args.prompt_file).resolve()
    record_out = Path(args.record_out).resolve()
    events_out = Path(args.events_out).resolve()
    stdout_out = Path(args.stdout_out).resolve()
    stderr_out = Path(args.stderr_out).resolve()
    contract = json.loads(
        Path(args.runtime_contract).read_text(encoding="utf-8"))
    launcher_sha = sha256_file(here)
    prompt_text = prompt_file.read_text(encoding="utf-8")
    prompt_sha = hashlib.sha256(prompt_text.encode("utf-8")).hexdigest()

    if not workspace.is_dir():
        raise SystemExit("workspace not found: %s" % workspace)
    exe, exe_resolution = resolve_opencode_exe()
    env = dict(os.environ)
    for key in REMOVE_ENV:
        env.pop(key, None)
    env["PWD"] = str(workspace)
    env["PYTHONDONTWRITEBYTECODE"] = "1"

    cmd = [exe, "run", "--standalone", "--format", "json",
           "--title", args.attempt_id, "--model", args.model, prompt_text]
    record = {
        "schema": "s28-launch-record-v1",
        "attempt_id": args.attempt_id,
        "task": args.task,
        "mode": args.mode,
        "model": args.model,
        "started_at_utc": now_utc(),
        "launcher": {
            "path": here.as_posix(),
            "sha256": launcher_sha,
            "version": LAUNCHER_VERSION,
            "previous_version": PREVIOUS_LAUNCHER_VERSION,
            "legacy_version": LEGACY_LAUNCHER_VERSION,
        },
        "execution_contract": {
            "id": LAUNCHER_VERSION,
            "differs_from_previous": True,
            "previous_id": PREVIOUS_LAUNCHER_VERSION,
            "legacy_id": LEGACY_LAUNCHER_VERSION,
            "difference": "previous subagent launcher inherited the parent "
                          "session directory; v1 CLI launcher still "
                          "inherited OPENCODE_SESSION_ID/PWD from the "
                          "harness (attempt-02 BLOCKED); v2 removed all "
                          "OPENCODE_* and PWD/INIT_CWD/OLDPWD variables and "
                          "set PWD=workspace; v3 invokes opencode.exe "
                          "directly instead of the .cmd shim so the "
                          "multiline prompt is delivered intact (attempt-03 "
                          "BLOCKED from .cmd newline truncation)",
            "cwd_policy": "subprocess cwd = trial workspace; OpenCode "
                          "session directory = workspace; shell calls "
                          "default to the session directory",
            "trial_dir": trial_dir.as_posix(),
            "workspace": workspace.as_posix(),
            "prompt_file": prompt_file.as_posix(),
            "prompt_sha256": prompt_sha,
            "runtime_contract": Path(args.runtime_contract).resolve().as_posix(),
            "runtime_contract_sha256": sha256_file(
                Path(args.runtime_contract).resolve()),
            "runtime_fingerprint_v2": contract["runtime_fingerprint_v2"],
            "s28_assets_fingerprint": contract["s28_assets_fingerprint"],
            "env_removed": list(REMOVE_ENV),
            "env_pwd": str(workspace),
        },
        "command": {
            "executable": exe,
            "executable_resolution": exe_resolution,
            "args": ["run", "--standalone", "--format", "json",
                     "--title", args.attempt_id, "--model", args.model,
                     "<prompt:%s>" % prompt_sha[:12]],
            "cwd": workspace.as_posix(),
        },
        "pre_launch_cwd": os.getcwd(),
    }
    for p in (events_out, stdout_out, stderr_out, record_out):
        p.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    with open(stdout_out, "w", encoding="utf-8", newline="\n") as out_fh, \
            open(stderr_out, "w", encoding="utf-8", newline="\n") as err_fh:
        proc = subprocess.run(
            cmd, cwd=str(workspace), env=env, capture_output=True, text=True,
            encoding="utf-8", errors="replace")
        out_fh.write(proc.stdout or "")
        err_fh.write(proc.stderr or "")
    duration_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    events = []
    session_id = None
    for line in (proc.stdout or "").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            ev = {"raw": line}
        events.append(ev)
        if session_id is None and isinstance(ev, dict):
            part = ev.get("part")
            cand = ev.get("sessionID") or (
                part.get("sessionID") if isinstance(part, dict) else None)
            if cand:
                session_id = cand
    with open(events_out, "w", encoding="utf-8", newline="\n") as fh:
        for ev in events:
            fh.write(json.dumps(ev, ensure_ascii=True) + "\n")
    record.update({
        "finished_at_utc": now_utc(),
        "duration_ms": duration_ms,
        "exit_code": proc.returncode,
        "session_id": session_id,
        "events_count": len(events),
        "events_file": events_out.as_posix(),
        "stdout_file": stdout_out.as_posix(),
        "stderr_file": stderr_out.as_posix(),
        "record_file": record_out.as_posix(),
    })
    record_out.write_text(
        json.dumps(record, indent=1, ensure_ascii=True) + "\n",
        encoding="utf-8", newline="\n")
    print(json.dumps({
        "attempt_id": args.attempt_id,
        "launcher_sha256": launcher_sha,
        "execution_contract_id": LAUNCHER_VERSION,
        "cwd": workspace.as_posix(),
        "session_id": session_id,
        "exit_code": proc.returncode,
        "duration_ms": duration_ms,
        "events_count": len(events),
    }, indent=1))
    return proc.returncode


if __name__ == "__main__":
    raise SystemExit(main())
