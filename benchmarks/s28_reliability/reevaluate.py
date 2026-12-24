# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""S28 re-evaluation of saved S27 solutions with the corrected task versions.

No LLM session is started. Each saved submission is executed in a fresh
isolated workspace with a fresh ``NUMFAST_CACHE_DIR`` and the live local
NumFast checkout on PYTHONPATH, then graded by the S28 oracle:

* T06v2: the genuinely correct 67 and the complete-refusal answers are both
  accepted; a wrong number is rejected.
* N01v2: the six field answer is required. Saved N01 solutions lack the new
  ``contract_found`` field, so they cannot pass N01v2 even in the fixed
  environment; execution there is diagnostic (does the crash disappear?).

Outputs go under `C:\\App\\numfast\\numfast\\benchmarks\\s28_reliability\\results\\reeval\\` (new S28
identifiers; no S27 record is modified). Each record carries provenance:
git HEAD/dirty, a content hash of the live `src/` tree, hashes of the S28
benchmark code, and the runner's interpreter/NumFast version/path and
PYTHONPATH.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
APP_BUILDER = ROOT.parent / "app-builder"
RUNNER = HERE / "runner_v2.py"
RESULTS = HERE / "results" / "reeval"

sys.path.insert(0, str(HERE))
import oracles_v2  # noqa: E402
import tasks_v2  # noqa: E402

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


def _git(args, *, strip=True):
    try:
        p = subprocess.run(["git", *args], cwd=str(ROOT),
                           capture_output=True, text=True, timeout=60)
        if p.returncode != 0:
            return None
        return p.stdout.strip() if strip else p.stdout.rstrip("\r\n")
    except Exception:  # noqa: BLE001 - provenance is best effort
        return None


def _source_tree_sha256():
    """Content hash of every non-pycache file under the live src/ tree."""
    h = hashlib.sha256()
    base = ROOT / "src"
    for p in sorted(base.rglob("*")):
        if not p.is_file() or p.suffix == ".pyc" or "__pycache__" in p.parts:
            continue
        h.update(p.relative_to(ROOT).as_posix().encode("utf-8"))
        h.update(b"\0")
        h.update(p.read_bytes())
        h.update(b"\0")
    return "sha256:" + h.hexdigest()


def _benchmark_code_provenance():
    out = {}
    for name in ("tasks_v2.py", "oracles_v2.py", "runner_v2.py",
                 "reevaluate.py"):
        p = HERE / name
        if p.is_file():
            out[name] = "sha256:" + hashlib.sha256(
                p.read_bytes()).hexdigest()
    return out


def _parent_provenance():
    status = _git(["status", "--porcelain"], strip=False) or ""
    return {
        "git_head": _git(["rev-parse", "HEAD"]),
        "git_dirty": bool(status.strip()),
        "git_status_porcelain": status.splitlines(),
        "source_tree_sha256": _source_tree_sha256(),
        "benchmark_code_sha256": _benchmark_code_provenance(),
        "s27_manual_dir": str(MANUAL),
    }


def _env(cache_root):
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(ROOT / "src"),
                                         str(APP_BUILDER)])
    env["NUMFAST_CACHE_DIR"] = str(cache_root)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


def _run_one(task_id, label, src, s27_score, base_prov):
    task = tasks_v2.TASKS[task_id]
    fixture_key = next(iter(task["fixtures"]))
    src = Path(src)
    job = RESULTS / task_id / label
    if job.exists():
        shutil.rmtree(job)
    workspace = job / "workspace"
    out_dir = job / "out"
    run_dir = job / "run"
    cache_root = job / "cache-root"
    for d in (workspace, out_dir, run_dir):
        d.mkdir(parents=True, exist_ok=True)
    row = {"task": task_id, "label": label, "submission": str(src),
           "s27_baseline_oracle": s27_score}
    if not src.is_file():
        row["status"] = "MISSING_SUBMISSION"
        return row
    fixture = Path(task["fixtures"][fixture_key])
    fixture_copy = workspace / fixture.name
    shutil.copyfile(fixture, fixture_copy)
    ctx = {"paths": {fixture_key: str(fixture_copy)}, "out": str(out_dir)}
    ctx_path = job / "ctx.json"
    ctx_path.write_text(json.dumps(ctx, indent=1), encoding="utf-8")
    env = _env(cache_root)
    try:
        proc = subprocess.run(
            [sys.executable, str(RUNNER), "--submission", str(src),
             "--ctx", str(ctx_path), "--run-out", str(run_dir)],
            cwd=str(workspace), env=env, capture_output=True, text=True,
            timeout=900)
        code = proc.returncode
        (job / "runner_stdout.txt").write_text(proc.stdout, encoding="utf-8")
        (job / "runner_stderr.txt").write_text(proc.stderr, encoding="utf-8")
    except subprocess.TimeoutExpired:
        code = None
        row["timeout"] = True
    answer = None
    error = None
    probe = []
    ans_path = run_dir / "answer.json"
    if ans_path.is_file():
        answer = json.loads(ans_path.read_text(encoding="utf-8"))
    err_path = run_dir / "error.json"
    if err_path.is_file():
        error = json.loads(err_path.read_text(encoding="utf-8"))
    probe_path = run_dir / "probe.jsonl"
    if probe_path.is_file():
        probe = [json.loads(x) for x in
                 probe_path.read_text(encoding="utf-8").splitlines()
                 if x.strip()]
    sub = {"answer": answer, "table": None, "error": error, "probe": probe}
    graded = oracles_v2.run(
        task_id, {"paths": {fixture_key: str(fixture)},
                  "out": str(out_dir)}, sub)
    import_guard = cache_root / "import-guard"
    marker = cache_root / "cache" / "datasets" / ".numfast-cache"
    prov = dict(base_prov)
    runner_prov = run_dir / "provenance.json"
    if runner_prov.is_file():
        prov["runner"] = json.loads(runner_prov.read_text(encoding="utf-8"))
    row.update({
        "status": "RAN",
        "provenance": prov,
        "exit_code": code,
        "error": ({"type": error.get("type"),
                   "message": error.get("message")} if error else None),
        "answer": answer,
        "probe_apis": [p.get("api") for p in probe],
        "solution_out_files": sorted(os.listdir(out_dir)),
        "cache_evidence": {
            "import_guard_files": (len(list(import_guard.glob("*")))
                                   if import_guard.is_dir() else 0),
            "dataset_cache_marker": marker.is_file(),
        },
        "oracle_v2": graded,
    })
    (job / "record.json").write_text(json.dumps(row, indent=1, default=str),
                                     encoding="utf-8")
    return row


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    base_prov = _parent_provenance()
    print("source_tree_sha256:", base_prov["source_tree_sha256"],
          "| git_head:", base_prov["git_head"],
          "| git_dirty:", base_prov["git_dirty"])
    summary = []
    for task_id, jobs in JOBS.items():
        for label, src, s27_score in jobs:
            row = _run_one(task_id, label, src, s27_score, base_prov)
            summary.append(row)
            o = row.get("oracle_v2") or {}
            print(task_id, label,
                  "| exit:", row.get("exit_code"),
                  "| error:", (row.get("error") or {}).get("type"),
                  "| S27:", s27_score,
                  "| S28 oracle:", o.get("agreement"),
                  "| passed:", o.get("passed"),
                  "| failed:", o.get("failed"),
                  "| cache:", row.get("cache_evidence"))
    (RESULTS.parent / "reeval_summary.json").write_text(
        json.dumps(summary, indent=1, default=str), encoding="utf-8")
    print("summary:", RESULTS.parent / "reeval_summary.json")


if __name__ == "__main__":
    main()
