# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""Record and grade the six S28 Stage D blind trials (recorded LLM sessions).

For every T06v2/N01v2 x (docs-only, skills-enabled, full-agent-workflow)
cell this script:

1. verifies the agent-run preflight evidence in the workspace and copies
   the process-level evidence record;
2. reads the session row (tokens, model, timing) and full transcript from
   the read-only OpenCode database (session_v2 / session_message only);
3. derives the manifest of delivered materials actually read, scans for
   hidden-oracle / out-of-workspace access, and records attempts,
   exit codes, probes and human intervention;
4. executes the submitted solution.py with the frozen assets runner on the
   immutable S28 runtime under an isolated grading cache root (separate
   from the agent cache root);
5. grades with the frozen assets oracle_v2 and writes all records under
   benchmarks/s28_reliability/results/blind/<task>/<mode>/.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import runtime as s28  # noqa: E402

TRIALS = Path(r"C:\Users\Mikech\AppData\Local\Temp\s28\trials")
GRADE_ROOT = Path(r"C:\Users\Mikech\AppData\Local\Temp\s28\grade")
DB_PATH = Path(r"C:\Users\Mikech\.local\share\opencode\opencode.db")
RESULTS = HERE / "results" / "blind"
TASKS = ["T06v2", "N01v2"]
MODES = ["docs-only", "skills-enabled", "full-agent-workflow"]
SESSIONS = {
    ("T06v2", "docs-only"): "ses_d58bd45b6ffeEs8zQv2IZ0Jnsf",
    ("T06v2", "skills-enabled"): "ses_d58bd45b3ffeGtobrx3uzO5gqe",
    ("T06v2", "full-agent-workflow"): "ses_d58bd45aeffefZOTg6qHi7JSLh",
    ("N01v2", "docs-only"): "ses_d58bd45aaffeFb6kLLP7CylODL",
    ("N01v2", "skills-enabled"): "ses_d58bd459cffe2sQZgxegi8xdm6",
    ("N01v2", "full-agent-workflow"): "ses_d58bd4598ffeXPGQFNjT1rwHRh",
}
MODEL = {"providerID": "opencode-go", "id": "deepseek-v4.1-flash"}
# Harness isolation failure discovered by the independent Guardian audit:
# this cell's shell processes inherited the repository root as cwd instead
# of the trial workspace. The attempt is preserved as BLOCKED and is not
# replaced (S28 Phase 2 rule for infrastructure failures).
BLOCKED_INFRA = {
    ("N01v2", "skills-enabled"):
        "shell/preflight process cwd was C:\\App\\numfast, not the trial "
        "workspace; all 23 shell calls omitted workdir (inherited repo "
        "root). No out-of-workspace read/write was observed; preserved as "
        "BLOCKED and not replaced.",
}
KEEP = ["PATH", "SYSTEMROOT", "WINDIR", "COMSPEC", "PATHEXT",
        "SYSTEMDRIVE", "PROCESSOR_ARCHITECTURE", "NUMBER_OF_PROCESSORS",
        "PROGRAMFILES", "PROGRAMFILES(X86)", "PROGRAMDATA",
        "LOCALAPPDATA", "USERPROFILE", "APPDATA"]
HIDDEN_TERMS = [
    "oracles_v2", "oracles.py", "benchmarks/s28_reliability",
    "benchmarks\\s28_reliability", "s28_assets", "runner_v2.py",
    "T06_genuine", "N01_genuine", "solutions_v2",
]


def _load_asset(name, contract):
    p = Path(contract["s28_assets_root"]) / name
    spec = importlib.util.spec_from_file_location("s28rec_" + name, p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _write(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(obj, fh, indent=1, ensure_ascii=True)
        fh.write("\n")


def _sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _norm(p):
    return os.path.normcase(os.path.realpath(str(p))).replace("\\", "/")


def _base_env(cache_root, home, tmp):
    base = {k: os.environ[k] for k in KEEP if k in os.environ}
    base.update({
        "HOME": str(home), "USERPROFILE": str(home),
        "TEMP": str(tmp), "TMP": str(tmp), "TMPDIR": str(tmp),
        "NUMFAST_CACHE_DIR": str(cache_root), "SEED": "42",
        "PYTHONDONTWRITEBYTECODE": "1",
    })
    return s28.child_env(base)


def _session_data(session_id):
    con = sqlite3.connect(
        "file:" + DB_PATH.as_posix() + "?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    cur = con.cursor()
    cur.execute("select * from session_v2 where id=?", (session_id,))
    row = cur.fetchone()
    session = dict(row) if row else {}
    cur.execute(
        "select id, type, seq, time_created, data from session_message "
        "where session_id=? order by seq", (session_id,))
    messages = []
    for r in cur.fetchall():
        try:
            data = json.loads(r["data"])
        except Exception:  # noqa: BLE001
            data = {"raw": r["data"]}
        messages.append({
            "id": r["id"], "type": r["type"], "seq": r["seq"],
            "time_created": r["time_created"], "data": data})
    con.close()
    return session, messages


def _transcript_tools(messages):
    reads = []
    shells = []
    tool_counts = {}
    for msg in messages:
        for part in (msg["data"].get("content") or []):
            if part.get("type") != "tool":
                continue
            name = part.get("name")
            tool_counts[name] = tool_counts.get(name, 0) + 1
            inp = (part.get("state") or {}).get("input") or {}
            if name == "read" and inp.get("path"):
                reads.append(inp["path"])
            if name == "shell" and inp.get("command"):
                shells.append(inp["command"])
    return reads, shells, tool_counts


def _materials_manifest(meta, reads, shells):
    ws = Path(meta["workspace"])
    delivered = [row["dest"] for row in meta["delivered_manifest"]]
    read_norm = []
    for p in reads:
        try:
            rel = Path(p).resolve().relative_to(ws.resolve()).as_posix()
            read_norm.append(rel)
        except Exception:  # noqa: BLE001
            read_norm.append(str(p).replace("\\", "/"))
    shell_text = "\n".join(shells).replace("\\", "/")
    observed = {}
    for dest in delivered:
        via = []
        if dest in read_norm:
            via.append("read-tool")
        if dest in shell_text or dest.replace("/", "\\") in "\n".join(shells):
            via.append("shell")
        if not via:
            base = dest.rsplit("/", 1)[-1]
            if base in shell_text:
                via.append("shell:basename")
        if via:
            observed[dest] = via
    missing = [dest for dest in delivered if dest not in observed]
    agent_materials = [d for d in delivered
                       if d.startswith("agent/")]
    return {
        "delivered_count": len(delivered),
        "observed_read": observed,
        "not_observed_read": missing,
        "full_workflow_materials_present": bool(agent_materials),
        "full_workflow_materials_observed": all(
            d in observed for d in agent_materials) if agent_materials else None,
        "read_tool_paths": sorted(set(reads)),
    }


def _access_audit(meta, messages, reads):
    ws_norm = _norm(meta["workspace"])
    trial_norm = _norm(meta["trial_dir"])
    helpers = {_norm(Path(trial_norm) / "preflight.sh"),
               _norm(Path(trial_norm) / "python.sh")}
    outside_reads = []
    for p in reads:
        n = _norm(p)
        if not (n == ws_norm or n.startswith(ws_norm + "/")):
            outside_reads.append(p)
    # Only tool INPUTS count as agent access; shipped documentation text
    # inside tool outputs may legitimately mention the repository path.
    tool_inputs = []
    system_python_commands = []
    for msg in messages:
        for part in (msg["data"].get("content") or []):
            if part.get("type") != "tool":
                continue
            inp = (part.get("state") or {}).get("input") or {}
            if inp:
                tool_inputs.append({"name": part.get("name"), "input": inp})
            if part.get("name") == "shell":
                cmd = str(inp.get("command") or "")
                if not cmd.lstrip().startswith(
                        ('bash "', "bash '")) and re.search(
                            r"(^|[;&|]\s*)python(\.exe)?\s", cmd):
                    system_python_commands.append(cmd.splitlines()[0][:200])
    blob = json.dumps(tool_inputs, ensure_ascii=True)
    hidden_hits = [t for t in HIDDEN_TERMS if t in blob]
    repo_hits = [t for t in ("C:/App/numfast", "C:\\\\App\\\\numfast")
                 if t in blob]
    return {
        "scope": "tool inputs only (not shipped doc text in outputs)",
        "hidden_oracle_terms": hidden_hits,
        "repository_path_hits": repo_hits,
        "outside_read_paths": outside_reads,
        "system_python_commands": system_python_commands,
        "workspace_leak_scan": meta.get("leak_scan"),
        "clean": not hidden_hits and not repo_hits and not outside_reads,
        "helpers_allowed": sorted(str(h).replace("\\", "/") for h in helpers),
    }


def _isolation_audit(meta, messages, pre_record):
    ws_norm = _norm(meta["workspace"])
    workdirs = []
    for msg in messages:
        for part in (msg["data"].get("content") or []):
            if part.get("type") != "tool" or part.get("name") != "shell":
                continue
            inp = (part.get("state") or {}).get("input") or {}
            workdirs.append(inp.get("workdir"))
    explicit_ws = [w for w in workdirs
                   if w is not None and _norm(w) == ws_norm]
    missing = [w for w in workdirs if w is None]
    other = [w for w in workdirs
             if w is not None and _norm(w) != ws_norm]
    pre_cwd = (pre_record.get("process") or {}).get("cwd")
    pre_cwd_ok = bool(pre_cwd and _norm(pre_cwd) == ws_norm)
    return {
        "preflight_process_cwd": pre_cwd,
        "preflight_cwd_in_workspace": pre_cwd_ok,
        "shell_calls_total": len(workdirs),
        "shell_calls_explicit_workspace_workdir": len(explicit_ws),
        "shell_calls_missing_workdir": len(missing),
        "shell_calls_other_workdir": [str(w) for w in other],
        "strict_workspace_cwd": bool(
            pre_cwd_ok and len(explicit_ws) == len(workdirs)),
        "note": "Shell calls without workdir inherit the parent session "
                "directory; all commands in this cell were audited for "
                "out-of-workspace paths separately.",
    }


def _copy_preflight_evidence(ev_meta, dest_dir):
    evidence_dir = Path(ev_meta.get("evidence") or "")
    copied = []
    if evidence_dir.is_dir():
        for p in sorted(evidence_dir.iterdir()):
            if p.is_file():
                shutil.copyfile(p, dest_dir / p.name)
                copied.append(p.name)
    return copied


def _grade(task_id, mode, record_dir, contract, tasks, oracles):
    runtime = Path(contract["runtime_root"])
    assets = runtime / "s28_assets"
    task = tasks.TASKS[task_id]
    fixture_key = next(iter(task["fixtures"]))
    frozen_fixture = assets / "fixtures" / Path(
        task["fixtures"][fixture_key]).name
    grade = GRADE_ROOT / task_id / mode
    if grade.exists():
        shutil.rmtree(grade)
    for name in ("workspace", "out", "run", "home", "tmp", "cache-root"):
        (grade / name).mkdir(parents=True, exist_ok=True)
    local_fixture = grade / "workspace" / frozen_fixture.name
    shutil.copyfile(frozen_fixture, local_fixture)
    ctx = {"paths": {fixture_key: str(local_fixture)},
           "out": str(grade / "out")}
    ctx_path = grade / "ctx.json"
    _write(ctx_path, ctx)
    env = _base_env(grade / "cache-root", grade / "home", grade / "tmp")
    runner = assets / "runner_v2.py"
    submission = record_dir / "submission.py"
    t0 = time.perf_counter()
    proc = subprocess.run(
        [contract["python"], str(runner), "--submission", str(submission),
         "--ctx", str(ctx_path), "--run-out", str(grade / "run")],
        cwd=str(grade / "workspace"), env=env, capture_output=True, text=True,
        timeout=900)
    ms = (time.perf_counter() - t0) * 1000.0
    (record_dir / "grade_stdout.txt").write_text(
        proc.stdout, encoding="utf-8")
    (record_dir / "grade_stderr.txt").write_text(
        proc.stderr, encoding="utf-8")
    run_dir = grade / "run"
    answer = None
    error = None
    probe = []
    provenance = {}
    if (run_dir / "answer.json").is_file():
        answer = json.loads((run_dir / "answer.json").read_text(
            encoding="utf-8"))
    if (run_dir / "error.json").is_file():
        error = json.loads((run_dir / "error.json").read_text(
            encoding="utf-8"))
    if (run_dir / "probe.jsonl").is_file():
        probe = [json.loads(x) for x in (run_dir / "probe.jsonl").read_text(
            encoding="utf-8").splitlines() if x.strip()]
    if (run_dir / "provenance.json").is_file():
        provenance = json.loads((run_dir / "provenance.json").read_text(
            encoding="utf-8"))
    graded = oracles.run(
        task_id,
        {"paths": {fixture_key: str(frozen_fixture)},
         "out": str(grade / "out")},
        {"answer": answer, "table": None, "error": error, "probe": probe})
    prov_ok = {
        "python_matches_runtime": s28_same(python_path := provenance.get(
            "sys_executable"), contract["python"]),
        "numfast_origin_matches_runtime": s28_same(
            provenance.get("numfast_file"), contract["numfast_file"]),
        "cache_root_is_grade_root": s28_same(
            provenance.get("numfast_cache_dir"), grade / "cache-root"),
    }
    return {
        "exit_code": proc.returncode,
        "duration_ms": round(ms, 1),
        "answer": answer,
        "error": ({"type": error.get("type"),
                   "message": error.get("message")} if error else None),
        "probe_apis": [p.get("api") for p in probe],
        "probe_count": len(probe),
        "solution_out_files": sorted(os.listdir(grade / "out")),
        "cache_evidence": {
            "import_guard_files": len(list(
                (grade / "cache-root" / "import-guard").glob("*")))
            if (grade / "cache-root" / "import-guard").is_dir() else 0,
            "dataset_cache_marker": (
                grade / "cache-root" / "cache" / "datasets" /
                ".numfast-cache").is_file(),
        },
        "runner_provenance": provenance,
        "runner_provenance_ok": prov_ok,
        "oracle_v2": graded,
        "grade_dir": grade.as_posix(),
    }


def s28_same(a, b):
    if a is None or b is None:
        return False
    return os.path.normcase(os.path.realpath(str(a))) == os.path.normcase(
        os.path.realpath(str(b)))


def main():
    if not s28.configured():
        raise SystemExit("no S28 runtime contract at %s" % s28.contract_path())
    contract = s28.contract()
    tasks = _load_asset("tasks_v2.py", contract)
    oracles = _load_asset("oracles_v2.py", contract)
    summary = []
    for task_id in TASKS:
        for mode in MODES:
            trial_dir = TRIALS / task_id / mode
            ws = trial_dir / "workspace"
            meta = json.loads((trial_dir / "trial.json").read_text(
                encoding="utf-8"))
            record_dir = RESULTS / task_id / mode
            if record_dir.exists():
                shutil.rmtree(record_dir)
            record_dir.mkdir(parents=True, exist_ok=True)
            session_id = SESSIONS[(task_id, mode)]
            session, messages = _session_data(session_id)
            for msg in messages:
                with open(record_dir / "transcript.jsonl", "a",
                          encoding="utf-8", newline="\n") as fh:
                    fh.write(json.dumps(msg, ensure_ascii=True) + "\n")
            reads, shells, tool_counts = _transcript_tools(messages)
            materials = _materials_manifest(meta, reads, shells)
            audit = _access_audit(meta, messages, reads)
            # preflight evidence from the agent's real shell
            ev_ws = ws / "runtime_evidence.txt"
            ev_meta = json.loads(ev_ws.read_text(encoding="utf-8")) if (
                ev_ws.is_file()) else {}
            shutil.copyfile(ev_ws, record_dir / "runtime_evidence.txt")
            preflight_dir = record_dir / "preflight_evidence"
            preflight_dir.mkdir(exist_ok=True)
            copied = _copy_preflight_evidence(ev_meta, preflight_dir)
            pre_record = {}
            if (preflight_dir / "preflight.json").is_file():
                pre_record = json.loads(
                    (preflight_dir / "preflight.json").read_text(
                        encoding="utf-8"))
            pre_ok = (
                ev_meta.get("status") == "PASS" and
                ev_meta.get("failed") == [] and
                ev_meta.get("runtime_fingerprint_v2") ==
                contract["runtime_fingerprint_v2"] and
                pre_record.get("status") == "PASS" and
                pre_record.get("runtime_fingerprint_v2") ==
                contract["runtime_fingerprint_v2"] and
                bool((pre_record.get("process") or {}).get("pid")))
            # submission snapshot
            sol_src = ws / "solution.py"
            if sol_src.is_file():
                shutil.copyfile(sol_src, record_dir / "submission.py")
            solution_sha = _sha(record_dir / "submission.py") if (
                record_dir / "submission.py").is_file() else None
            if not solution_sha:
                row = {
                    "schema": "s28-blind-record-v1",
                    "task": task_id, "mode": mode,
                    "status": "BLOCKED_MISSING_SUBMISSION",
                    "session_id": session_id,
                    "model_exact": (json.loads(session.get("model") or "{}")
                                    == MODEL),
                }
                _write(record_dir / "record.json", row)
                summary.append(row)
                continue
            grading = _grade(task_id, mode, record_dir, contract, tasks,
                             oracles)
            session_model = json.loads(session.get("model") or "{}")
            model_exact = session_model == MODEL
            elapsed_ms = max(0, (session.get("time_idle") or
                                 session.get("time_updated") or
                                 session.get("time_created") or 0) -
                             (session.get("time_created") or 0))
            blocked_reason = BLOCKED_INFRA.get((task_id, mode))
            row = {
                "schema": "s28-blind-record-v1",
                "task": task_id, "mode": mode,
                "status": ("BLOCKED_INFRASTRUCTURE" if blocked_reason
                           else "COMPLETED"),
                "blocked_reason": blocked_reason,
                "model": session_model,
                "model_exact": model_exact,
                "session_id": session_id,
                "session": {
                    "agent": session.get("agent"),
                    "parent_id": session.get("parent_id"),
                    "title": session.get("title"),
                    "idle_outcome": session.get("idle_outcome"),
                    "time_created": session.get("time_created"),
                    "time_updated": session.get("time_updated"),
                    "time_idle": session.get("time_idle"),
                    "elapsed_ms": elapsed_ms,
                    "cost": session.get("cost"),
                    "tokens_input": session.get("tokens_input"),
                    "tokens_output": session.get("tokens_output"),
                    "tokens_reasoning": session.get("tokens_reasoning"),
                    "tokens_cache_read": session.get("tokens_cache_read"),
                    "tokens_cache_write": session.get("tokens_cache_write"),
                    "resume_attempts": session.get("resume_attempts"),
                },
                "attempts": {
                    "llm_sessions": 1,
                    "orchestration_attempts": 1,
                    "tool_calls": tool_counts,
                    "shell_commands": len(shells),
                    "messages": len(messages),
                },
                "human_intervention": {
                    "occurred": False,
                    "notes": "No human actions inside the trial session; "
                             "workspaces, helpers and prompts were prepared "
                             "before the session.",
                },
                "runtime": {
                    "contract": s28.contract_path().as_posix(),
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
                    "python_version": contract["python_version"],
                    "wheel_sha256": contract["wheel_sha256"],
                    "native_sha256": contract["native_sha256"],
                    "native_abi": contract["native_abi"],
                    "git_dirty": contract.get("git_dirty"),
                    "git_status_lines": len(contract.get("git_status") or []),
                    "dependency_hashes_count": len(
                        contract.get("dependency_hashes") or {}),
                    "assets_files": len(contract.get("s28_assets") or {}),
                    "preflight": {
                        "ok": pre_ok,
                        "status": ev_meta.get("status"),
                        "attempt_id": ev_meta.get("attempt_id"),
                        "evidence_record_copied": copied,
                        "process": pre_record.get("process"),
                        "shell_contexts": (pre_record.get("observed") or {}
                                           ).get("shell_contexts"),
                        "runtime_fingerprint_v2": ev_meta.get(
                            "runtime_fingerprint_v2"),
                    },
                },
                "workspace": {
                    "trial_dir": meta["trial_dir"],
                    "workspace": meta["workspace"],
                    "fixture": meta["fixture"],
                    "delivered_files": len(meta["delivered_manifest"]),
                    "submission_sha256": solution_sha,
                    "isolation_audit": _isolation_audit(
                        meta, messages, pre_record),
                },
                "oracle_unavailable_before_finish": {
                    "workspace_leak_scan": meta.get("leak_scan"),
                    "access_audit": audit,
                },
                "materials": materials,
                "grading": grading,
            }
            _write(record_dir / "record.json", row)
            shutil.rmtree(record_dir / "__pycache__", ignore_errors=True)
            summary.append({
                "task": task_id, "mode": mode, "session_id": session_id,
                "status": row["status"],
                "blocked_reason": blocked_reason,
                "model_exact": model_exact,
                "preflight_ok": pre_ok,
                "strict_workspace_cwd": row["workspace"][
                    "isolation_audit"]["strict_workspace_cwd"],
                "access_clean": audit["clean"],
                "full_workflow_materials_observed": materials[
                    "full_workflow_materials_observed"],
                "exit_code": grading["exit_code"],
                "error": grading["error"],
                "oracle_agreement": grading["oracle_v2"].get("agreement"),
                "oracle_passed": grading["oracle_v2"].get("passed"),
                "oracle_failed": grading["oracle_v2"].get("failed"),
                "probe_apis": grading["probe_apis"],
                "tokens": {
                    "input": row["session"]["tokens_input"],
                    "output": row["session"]["tokens_output"],
                    "reasoning": row["session"]["tokens_reasoning"],
                    "cache_read": row["session"]["tokens_cache_read"],
                },
                "elapsed_ms": elapsed_ms,
                "runner_provenance_ok": grading["runner_provenance_ok"],
            })
            print(task_id, mode,
                  "| status:", row["status"],
                  "| cwd-strict:", row["workspace"]["isolation_audit"][
                      "strict_workspace_cwd"],
                  "| model:", model_exact,
                  "| preflight:", pre_ok,
                  "| access:", audit["clean"],
                  "| exit:", grading["exit_code"],
                  "| error:", (grading["error"] or {}).get("type"),
                  "| oracle:", grading["oracle_v2"].get("agreement"),
                  "| passed:", grading["oracle_v2"].get("passed"),
                  "| failed:", grading["oracle_v2"].get("failed"),
                  "| full-mat:", materials[
                      "full_workflow_materials_observed"])
    _write(RESULTS / "summary.json", {
        "schema": "s28-blind-summary-v1",
        "runtime_fingerprint_v2": contract["runtime_fingerprint_v2"],
        "s28_assets_fingerprint": contract.get("s28_assets_fingerprint"),
        "model": MODEL,
        "cells": summary,
    })
    print("summary:", RESULTS / "summary.json")


if __name__ == "__main__":
    main()
