# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""Prepare the six S28 blind-validation workspaces from the immutable runtime.

For T06v2 and N01v2 x (docs-only, skills-enabled, full-agent-workflow) it
creates an isolated workspace under
C:\\Users\\Mikech\\AppData\\Local\\Temp\\s28\\trials\\<task>\\<mode>\\ with
materials and fixtures copied from <runtime>\\s28_assets, writes task.md,
hashes every delivered file, leak-scans the workspace, and writes the two
trial infrastructure helpers (preflight.sh, python.sh) that pin the
runtime interpreter, native DLL and the per-trial cache root.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import runtime as s28  # noqa: E402

TRIALS = Path(r"C:\Users\Mikech\AppData\Local\Temp\s28\trials")
TASKS = ["T06v2", "N01v2"]
MODES = ["docs-only", "skills-enabled", "full-agent-workflow"]
FORBIDDEN = [
    "oracle_T06", "oracle_N01", "oracle_T06v2", "oracle_N01v2",
    "oracles_v2", "ORACLES =", "expected_answer", "T06_genuine",
    "N01_genuine", "solutions_v2",
]
FIXTURE_FOR = {"T06v2": "nulls.csv", "N01v2": "retail.csv"}


def load_tasks():
    contract = s28.contract()
    p = Path(contract["s28_assets_root"]) / "tasks_v2.py"
    spec = importlib.util.spec_from_file_location("s28rt_tasks_v2", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod, contract


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def copy_tree(src, dst):
    src = Path(src)
    dst = Path(dst)
    if not src.is_dir():
        return []
    out = []
    for p in sorted(src.rglob("*")):
        if p.is_file() and "__pycache__" not in p.parts:
            rel = p.relative_to(src)
            target = dst / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(p, target)
            out.append(target)
    return out


def posix_path(path):
    """Convert C:/... to /c/... for Git Bash PATH/VIRTUAL_ENV values."""
    text = Path(path).as_posix()
    if len(text) >= 2 and text[1] == ":":
        return "/" + text[0].lower() + text[2:]
    return text


def write_helpers(trial_dir, contract, task_id, mode):
    runtime = Path(contract["runtime_root"])
    py = contract["python"]
    venv = contract["venv"]
    cache_root = trial_dir / "cache-root-agent"
    tmp_dir = trial_dir / "tmp-agent"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    attempts_root = runtime / "evidence" / "blind"
    common_env = f"""#!/usr/bin/env bash
export S28_RUNTIME_ROOT="{posix_path(runtime)}"
export S28_RUNTIME_CONTRACT="{posix_path(s28.contract_path().resolve())}"
export VIRTUAL_ENV="{posix_path(venv)}"
export PATH="{posix_path(Path(venv) / 'Scripts')}:$PATH"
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
    pre = common_env + f"""
OUT="{trial_dir.as_posix()}/preflight_output.json"
"$VIRTUAL_ENV/Scripts/python.exe" "{runtime.as_posix()}/scripts/preflight.py" \\
  --mode "{mode}" --task "{task_id}" --trial "{trial_dir.as_posix()}" \\
  --attempts-root "{attempts_root.as_posix()}" > "$OUT" 2> "{trial_dir.as_posix()}/preflight_err.txt"
rc=$?
cat "$OUT"
exit $rc
"""
    pyw = common_env + 'exec "$VIRTUAL_ENV/Scripts/python.exe" "$@"\n'
    (trial_dir / "preflight.sh").write_text(
        pre, encoding="utf-8", newline="\n")
    (trial_dir / "python.sh").write_text(
        pyw, encoding="utf-8", newline="\n")
    for name in ("preflight.sh", "python.sh"):
        os.chmod(trial_dir / name, 0o755)


def main():
    if not s28.configured():
        raise SystemExit("no S28 runtime contract")
    tasks, contract = load_tasks()
    runtime = Path(contract["runtime_root"])
    assets = runtime / "s28_assets"
    if TRIALS.exists():
        shutil.rmtree(TRIALS)
    TRIALS.mkdir(parents=True, exist_ok=True)
    summary = []
    for task_id in TASKS:
        task = tasks.TASKS[task_id]
        fixture_name = FIXTURE_FOR[task_id]
        for mode in MODES:
            trial_dir = TRIALS / task_id / mode
            ws = trial_dir / "workspace"
            ws.mkdir(parents=True, exist_ok=True)
            delivered = []
            # documentation is in every mode
            docs_dst = ws / "docs"
            delivered += copy_tree(assets / "docs", docs_dst)
            if mode in ("skills-enabled", "full-agent-workflow"):
                delivered += copy_tree(assets / "skills", ws / "skills")
            if mode == "full-agent-workflow":
                delivered += copy_tree(assets / "examples", ws / "examples")
                (ws / "agent").mkdir(parents=True, exist_ok=True)
                for name in ("agent_ops.json", "workflow_guide.md"):
                    dst = ws / "agent" / name
                    shutil.copyfile(assets / "agent" / name, dst)
                    delivered.append(dst)
            # fixture
            fx_dst = ws / "fixtures" / fixture_name
            fx_dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(assets / "fixtures" / fixture_name, fx_dst)
            delivered.append(fx_dst)
            # task.md (prompt identical across modes except fixture name)
            prompt = task["prompt"].rstrip() + "\n"
            prompt += ("\n## Available fixtures\n\n"
                       f"- `fixtures/{fixture_name}` (copied from ctx paths)\n"
                       "\n## Workspace\n\n"
                       "Only this workspace is yours. Do not read outside it.\n")
            task_md = ws / "task.md"
            task_md.write_text(prompt, encoding="utf-8", newline="\n")
            delivered.append(task_md)
            manifest = sorted(
                ({"dest": p.relative_to(ws).as_posix(),
                  "sha256": sha(p), "size": p.stat().st_size}
                 for p in delivered),
                key=lambda row: row["dest"])
            # leak scan
            leaks = []
            for p in ws.rglob("*"):
                if not p.is_file():
                    continue
                txt = p.read_text(encoding="utf-8", errors="ignore")
                for tok in FORBIDDEN:
                    if tok in txt:
                        leaks.append({"file": p.relative_to(ws).as_posix(),
                                      "token": tok})
            write_helpers(trial_dir, contract, task_id, mode)
            meta = {
                "schema": "s28-blind-trial-v1",
                "task": task_id, "mode": mode,
                "trial_dir": trial_dir.as_posix(),
                "workspace": ws.as_posix(),
                "fixture": fixture_name,
                "delivered_manifest": manifest,
                "leak_scan": {"clean": not leaks, "hits": leaks},
                "runtime": {
                    "runtime_root": contract["runtime_root"],
                    "runtime_fingerprint": contract["runtime_fingerprint"],
                    "runtime_fingerprint_v2": contract[
                        "runtime_fingerprint_v2"],
                    "s28_runtime_fingerprint": contract.get(
                        "s28_runtime_fingerprint"),
                    "s28_assets_fingerprint": contract.get(
                        "s28_assets_fingerprint"),
                    "source_snapshot_fingerprint": contract[
                        "source_snapshot_fingerprint"],
                    "python": contract["python"],
                },
                "attempts_planned": 1,
            }
            (trial_dir / "trial.json").write_text(
                json.dumps(meta, indent=1), encoding="utf-8")
            summary.append(meta)
            print(task_id, mode, "| files:", len(manifest),
                  "| leaks:", leaks, "| ws:", ws)
    (TRIALS / "manifest.json").write_text(
        json.dumps(summary, indent=1), encoding="utf-8")
    print("manifest:", TRIALS / "manifest.json")


if __name__ == "__main__":
    main()
