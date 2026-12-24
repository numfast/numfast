# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""S28 Stage C: control re-execution of saved S27 submissions on the
immutable S28 runtime snapshot (no LLM sessions).

The runtime interpreter runs the frozen assets runner
(`<runtime>/s28_assets/runner_v2.py`) against the frozen fixtures with a
fresh isolated workspace, HOME/TEMP and NUMFAST_CACHE_DIR per job; the
oracle is loaded from the frozen assets copy. Every job requires a PASS
preflight from the runtime; results are new S28 records under
benchmarks/s28_reliability/results/runtime_control/.
"""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import runtime as s28  # noqa: E402

RESULTS = HERE / "results" / "runtime_control"
MANUAL = Path(os.environ.get(
    "S27_MANUAL", str(Path(tempfile.gettempdir()) / "s27" / "manual")))

JOBS = {
    "T06v2": [
        ("docs-only", MANUAL / "t06" / "T06_docs-only_solution.py", 0.889),
        ("skills-enabled", MANUAL / "t06" / "T06_skills-enabled_solution.py",
         0.889),
        ("skills-plus-examples",
         MANUAL / "t06" / "T06_full-agent-workflow_solution.py", 1.0),
        ("genuine-full",
         MANUAL / "phase_d" / "T06_full_genuine_solution.py", 0.778),
    ],
    "N01v2": [
        ("docs-only", MANUAL / "n01" / "N01_docs-only_solution.py", 0.75),
        ("skills-plus-examples",
         MANUAL / "n01" / "N01_full-agent-workflow_solution.py", 0.75),
        ("genuine-full",
         MANUAL / "phase_d" / "N01_full_genuine_solution.py", 0.0),
    ],
}
KEEP = ["PATH", "SYSTEMROOT", "WINDIR", "COMSPEC", "PATHEXT",
        "SYSTEMDRIVE", "PROCESSOR_ARCHITECTURE", "NUMBER_OF_PROCESSORS",
        "PROGRAMFILES", "PROGRAMFILES(X86)", "PROGRAMDATA",
        "LOCALAPPDATA", "USERPROFILE", "APPDATA"]


def _load_asset(name, runtime):
    p = Path(runtime["s28_assets_root"]) / name
    spec = importlib.util.spec_from_file_location("s28rt_" + name, p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _base_env(job, cache_root, home, tmp):
    base = {k: os.environ[k] for k in KEEP if k in os.environ}
    base.update({
        "HOME": str(home), "USERPROFILE": str(home),
        "TEMP": str(tmp), "TMP": str(tmp), "TMPDIR": str(tmp),
        "NUMFAST_CACHE_DIR": str(cache_root), "SEED": "42",
    })
    return s28.child_env(base)


def _job(task_id, label, src, s27_score, tasks, oracles):
    contract = s28.contract()
    runtime = Path(contract["runtime_root"])
    assets = runtime / "s28_assets"
    task = tasks.TASKS[task_id]
    fixture_key = next(iter(task["fixtures"]))
    job = RESULTS / task_id / label
    if job.exists():
        shutil.rmtree(job)
    workspace = job / "workspace"
    out_dir = job / "out"
    run_dir = job / "run"
    home = job / "home"
    tmp = job / "tmp"
    cache_root = job / "cache-root"
    for d in (workspace, out_dir, run_dir, home, tmp):
        d.mkdir(parents=True, exist_ok=True)
    row = {"task": task_id, "label": label, "submission": str(src),
           "s27_baseline_oracle": s27_score,
           "runtime": {
               "contract": s28.contract_path().as_posix(),
               "runtime_root": contract["runtime_root"],
               "runtime_fingerprint": contract["runtime_fingerprint"],
               "runtime_fingerprint_v2": contract["runtime_fingerprint_v2"],
               "s28_runtime_fingerprint": contract.get(
                   "s28_runtime_fingerprint"),
               "s28_assets_fingerprint": contract.get(
                   "s28_assets_fingerprint"),
               "source_snapshot_fingerprint": contract.get(
                   "source_snapshot_fingerprint"),
               "python": contract["python"],
               "python_version": contract["python_version"],
               "wheel_sha256": contract["wheel_sha256"],
               "native_sha256": contract["native_sha256"],
               "native_abi": contract["native_abi"],
           }}
    if not src.is_file():
        row["status"] = "MISSING_SUBMISSION"
        return row
    # preflight from the runtime (real shell) for this cell
    pre_env = _base_env(job, cache_root, home, tmp)
    pre = s28.run_preflight(
        pre_env, mode=label if label in (
            "docs-only", "skills-enabled", "full-agent-workflow")
        else "docs-only", task=task_id, trial=job,
        attempts_root=runtime / "evidence" / "runtime_control" / task_id)
    row["preflight"] = pre
    if pre.get("status") != "PASS":
        row["status"] = "BLOCKED_ENVIRONMENT"
        return row
    fixture_src = assets / "fixtures" / Path(task["fixtures"][
        fixture_key]).name
    fixture_copy = workspace / fixture_src.name
    shutil.copyfile(fixture_src, fixture_copy)
    ctx = {"paths": {fixture_key: str(fixture_copy)}, "out": str(out_dir)}
    ctx_path = job / "ctx.json"
    ctx_path.write_text(json.dumps(ctx, indent=1), encoding="utf-8")
    run_env = _base_env(job, cache_root, home, tmp)
    runner = assets / "runner_v2.py"
    t0 = time.perf_counter()
    proc = subprocess.run(
        [contract["python"], str(runner), "--submission", str(src),
         "--ctx", str(ctx_path), "--run-out", str(run_dir)],
        cwd=str(workspace), env=run_env, capture_output=True, text=True,
        timeout=900)
    ms = (time.perf_counter() - t0) * 1000.0
    (job / "runner_stdout.txt").write_text(proc.stdout, encoding="utf-8")
    (job / "runner_stderr.txt").write_text(proc.stderr, encoding="utf-8")
    answer = None
    error = None
    probe = []
    prov = {}
    if (run_dir / "answer.json").is_file():
        answer = json.loads((run_dir / "answer.json").read_text(
            encoding="utf-8"))
    if (run_dir / "error.json").is_file():
        error = json.loads((run_dir / "error.json").read_text(
            encoding="utf-8"))
    if (run_dir / "probe.jsonl").is_file():
        probe = [json.loads(x) for x in
                 (run_dir / "probe.jsonl").read_text(
                     encoding="utf-8").splitlines() if x.strip()]
    if (run_dir / "provenance.json").is_file():
        prov = json.loads((run_dir / "provenance.json").read_text(
            encoding="utf-8"))
    graded = oracles.run(
        task_id, {"paths": {fixture_key: str(fixture_src)},
                  "out": str(out_dir)},
        {"answer": answer, "table": None, "error": error, "probe": probe})
    row.update({
        "status": "RAN",
        "exit_code": proc.returncode,
        "duration_ms": round(ms, 1),
        "error": ({"type": error.get("type"),
                   "message": error.get("message")} if error else None),
        "answer": answer,
        "probe_apis": [p.get("api") for p in probe],
        "solution_out_files": sorted(os.listdir(out_dir)),
        "runner_provenance": prov,
        "cache_evidence": {
            "import_guard_files": len(list(
                (cache_root / "import-guard").glob("*")))
            if (cache_root / "import-guard").is_dir() else 0,
            "dataset_cache_marker": (
                cache_root / "cache" / "datasets" / ".numfast-cache"
            ).is_file(),
        },
        "oracle_v2": graded,
    })
    (job / "record.json").write_text(
        json.dumps(row, indent=1, default=str), encoding="utf-8")
    for d in (home, tmp, cache_root):
        shutil.rmtree(d, ignore_errors=True)
    return row


def main():
    contract = s28.contract()
    if not s28.configured():
        raise SystemExit("no S28 runtime contract at %s" % s28.contract_path())
    runtime = Path(contract["runtime_root"])
    tasks = _load_asset("tasks_v2.py", contract)
    oracles = _load_asset("oracles_v2.py", contract)
    RESULTS.mkdir(parents=True, exist_ok=True)
    summary = []
    for task_id, jobs in JOBS.items():
        for label, src, s27_score in jobs:
            row = _job(task_id, label, src, s27_score, tasks, oracles)
            summary.append(row)
            o = row.get("oracle_v2") or {}
            print(task_id, label,
                  "| preflight:", (row.get("preflight") or {}).get("status"),
                  "| exit:", row.get("exit_code"),
                  "| error:", (row.get("error") or {}).get("type"),
                  "| S28 oracle:", o.get("agreement"),
                  "| passed:", o.get("passed"),
                  "| failed:", o.get("failed"),
                  "| cache:", row.get("cache_evidence"))
    (RESULTS.parent / "runtime_control_summary.json").write_text(
        json.dumps(summary, indent=1, default=str), encoding="utf-8")
    print("summary:", RESULTS.parent / "runtime_control_summary.json")


if __name__ == "__main__":
    main()
