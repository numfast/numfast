# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""Prepare one repeat trial workspace (N01v2 / skills-enabled) from the
immutable S28 runtime assets.

The old blocked attempt stays untouched under the original trials/results
paths; this creates a new independent workspace, cache root, helper scripts
and prompt file under a new attempt id. The launcher is the new
``launch_runtime_trial.py`` (process cwd = workspace).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import runtime as s28  # noqa: E402
import prepare_runtime_trials as prep  # noqa: E402

REPO = HERE.parents[1]


def sha_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--attempt-id", required=True)
    ap.add_argument("--previous-attempt-id", required=True)
    ap.add_argument("--task", default="N01v2")
    ap.add_argument("--mode", default="skills-enabled")
    ap.add_argument("--root", required=True)
    args = ap.parse_args(argv)
    if not s28.configured():
        raise SystemExit("no S28 runtime contract")
    contract = s28.contract()
    tasks, _ = prep.load_tasks()
    task = tasks.TASKS[args.task]
    fixture_name = prep.FIXTURE_FOR[args.task]
    runtime = Path(contract["runtime_root"])
    assets = runtime / "s28_assets"
    trial_dir = Path(args.root).resolve() / args.task / args.mode / args.attempt_id
    if trial_dir.exists():
        shutil.rmtree(trial_dir)
    ws = trial_dir / "workspace"
    ws.mkdir(parents=True, exist_ok=True)
    delivered = []
    delivered += prep.copy_tree(assets / "docs", ws / "docs")
    delivered += prep.copy_tree(assets / "skills", ws / "skills")
    fx = ws / "fixtures" / fixture_name
    fx.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(assets / "fixtures" / fixture_name, fx)
    delivered.append(fx)
    prompt = task["prompt"].rstrip() + "\n"
    prompt += ("\n## Available fixtures\n\n"
               f"- `fixtures/{fixture_name}` (copied from ctx paths)\n"
               "\n## Workspace\n\n"
               "Only this workspace is yours. Do not read outside it.\n")
    task_md = ws / "task.md"
    task_md.write_text(prompt, encoding="utf-8", newline="\n")
    delivered.append(task_md)
    manifest = sorted(
        ({"dest": p.relative_to(ws).as_posix(), "sha256": sha_file(p),
          "size": p.stat().st_size} for p in delivered),
        key=lambda row: row["dest"])
    leaks = []
    for p in ws.rglob("*"):
        if not p.is_file():
            continue
        txt = p.read_text(encoding="utf-8", errors="ignore")
        for tok in prep.FORBIDDEN:
            if tok in txt:
                leaks.append({"file": p.relative_to(ws).as_posix(),
                              "token": tok})
    # helper scripts: new trial dir, new cache root, separate evidence root
    venv = Path(contract["venv"])
    cache_root = trial_dir / "cache-root-agent"
    tmp_dir = trial_dir / "tmp-agent"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    attempts_root = (runtime / "evidence" / "blind_repeat" / args.task /
                     args.mode / args.attempt_id)
    common = f"""#!/usr/bin/env bash
export S28_RUNTIME_ROOT="{prep.posix_path(runtime)}"
export S28_RUNTIME_CONTRACT="{prep.posix_path(s28.contract_path().resolve())}"
export VIRTUAL_ENV="{prep.posix_path(venv)}"
export PATH="{prep.posix_path(venv / 'Scripts')}:$PATH"
export PYTHONPATH=""
export PYTHONNOUSERSITE=1
unset PYTHONHOME
export NUMFAST_NATIVE_DLL="{contract['native_dll']}"
export NUMFAST_CACHE_DIR="{cache_root.as_posix()}"
export TEMP="{tmp_dir.as_posix()}"
export TMP="{tmp_dir.as_posix()}"
export TMPDIR="{tmp_dir.as_posix()}"
unset NUMFAST_NATIVE_DISABLE
"""
    pre = common + f"""
OUT="{trial_dir.as_posix()}/preflight_output.json"
"$VIRTUAL_ENV/Scripts/python.exe" "{runtime.as_posix()}/scripts/preflight.py" \\
  --mode "{args.mode}" --task "{args.task}" --trial "{trial_dir.as_posix()}" \\
  --attempts-root "{attempts_root.as_posix()}" > "$OUT" 2> "{trial_dir.as_posix()}/preflight_err.txt"
rc=$?
cat "$OUT"
exit $rc
"""
    pyw = common + 'exec "$VIRTUAL_ENV/Scripts/python.exe" "$@"\n'
    (trial_dir / "preflight.sh").write_text(pre, encoding="utf-8", newline="\n")
    (trial_dir / "python.sh").write_text(pyw, encoding="utf-8", newline="\n")
    for name in ("preflight.sh", "python.sh"):
        os.chmod(trial_dir / name, 0o755)
    # prompt for the CLI launcher: same trial wording as the first attempt,
    # only paths updated; no cwd instruction added (launcher sets cwd).
    prompt_text = f"""You are running a blind benchmark trial in an isolated workspace.

Workspace: {ws}
Trial dir: {trial_dir}

Rules:
1. Work only inside the workspace; do not read or write outside it except invoking these exact helpers: {trial_dir}\\preflight.sh and {trial_dir}\\python.sh. Do not inspect the repository, benchmark code, oracles, or other trials.
2. FIRST command, before reading any material: run
   bash "{trial_dir.as_posix()}/preflight.sh" > "{ws.as_posix()}/runtime_evidence.txt"
   and check it reports PASS. If it does not pass, stop and report BLOCKED.
3. Use `bash "{trial_dir.as_posix()}/python.sh" <script.py>` for every Python execution. Do not use system python/pip.
4. Read {ws}\\task.md and the materials available inside the workspace. Implement {ws}\\solution.py exactly per the task contract.
5. Test your solution against the provided fixture using the documented ctx format; do not modify the runtime or helper scripts.
6. When finished, report: preflight status, solution path, tests run and results, and any errors or limitations.
"""
    prompt_file = trial_dir / "prompt.txt"
    prompt_file.write_text(prompt_text, encoding="utf-8", newline="\n")
    launcher = HERE / "launch_runtime_trial.py"
    meta = {
        "schema": "s28-repeat-trial-v1",
        "attempt_id": args.attempt_id,
        "previous_attempt_id": args.previous_attempt_id,
        "task": args.task, "mode": args.mode,
        "trial_dir": trial_dir.as_posix(),
        "workspace": ws.as_posix(),
        "cache_root_agent": cache_root.as_posix(),
        "attempts_evidence_root": attempts_root.as_posix(),
        "fixture": fixture_name,
        "delivered_manifest": manifest,
        "leak_scan": {"clean": not leaks, "hits": leaks},
        "helpers": {
            "preflight_sh_sha256": sha_file(trial_dir / "preflight.sh"),
            "python_sh_sha256": sha_file(trial_dir / "python.sh"),
        },
        "prompt_file": prompt_file.as_posix(),
        "prompt_sha256": sha_file(prompt_file),
        "launcher": {
            "path": launcher.as_posix(),
            "sha256": sha_file(launcher),
            "version": "s28-cli-launcher-cwd-workspace-v3",
            "previous_version": "s28-cli-launcher-cwd-workspace-v2",
            "legacy_version": "s28-subagent-inherited-session-cwd-v1",
        },
        "runtime": {
            "runtime_root": contract["runtime_root"],
            "runtime_contract": s28.contract_path().as_posix(),
            "runtime_contract_sha256": sha_file(s28.contract_path()),
            "runtime_fingerprint": contract["runtime_fingerprint"],
            "runtime_fingerprint_v2": contract["runtime_fingerprint_v2"],
            "s28_runtime_fingerprint": contract.get(
                "s28_runtime_fingerprint"),
            "s28_assets_fingerprint": contract.get("s28_assets_fingerprint"),
            "source_snapshot_fingerprint": contract[
                "source_snapshot_fingerprint"],
            "python": contract["python"],
        },
        "attempts_planned": 1,
        "configuration_changed_from_previous": True,
    }
    (trial_dir / "attempt.json").write_text(
        json.dumps(meta, indent=1, ensure_ascii=True) + "\n",
        encoding="utf-8", newline="\n")
    print(json.dumps({
        "attempt_id": args.attempt_id,
        "trial_dir": trial_dir.as_posix(),
        "files": len(manifest),
        "leaks": leaks,
        "launcher_sha256": meta["launcher"]["sha256"],
        "prompt_sha256": meta["prompt_sha256"],
    }, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
