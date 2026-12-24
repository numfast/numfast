# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""Record the N01v2 / skills-enabled repeat attempt series.

The original blocked attempt (attempt-01) remains under
results/blind/N01v2/skills-enabled and is not modified. This script records
the launcher debug attempts (attempt-02, attempt-03: BLOCKED, preserved,
not counted) and grades the valid CLI-launcher v3 attempt (attempt-04)
with the frozen runtime assets runner/oracle under a separate grade root.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import runtime as s28  # noqa: E402
import record_runtime_trial as recmod  # noqa: E402
import prepare_runtime_trials as prep  # noqa: E402
from prepare_repeat_trial import sha_file  # noqa: E402

REPEAT_ROOT = Path(r"C:\Users\Mikech\AppData\Local\Temp\s28\repeat")
RESULTS = HERE / "results" / "blind_repeat" / "N01v2" / "skills-enabled"
GRADE_ROOT = Path(r"C:\Users\Mikech\AppData\Local\Temp\s28\grade_repeat")
ATTEMPTS = {
    "attempt-02": {
        "status": "BLOCKED_INFRASTRUCTURE",
        "session_id": "ses_d5890657bffe42VYNFYBkK1oa2",
        "launcher_version": "s28-cli-launcher-cwd-workspace-v1",
        "reason": "v1 CLI launcher inherited OPENCODE_SESSION_ID/PWD; "
                  "session directory was C:/App/numfast/numfast and early "
                  "shells/reads accessed repository files outside workspace; "
                  "preserved, not counted, not replaced in ledger as valid",
    },
    "attempt-03": {
        "status": "BLOCKED_INFRASTRUCTURE",
        "session_id": "ses_d588b40d5ffegeM0LBFRqifzUn",
        "launcher_version": "s28-cli-launcher-cwd-workspace-v2",
        "reason": "v2 CLI launcher sanitized env/cwd (session directory = "
                  "workspace) but opencode.CMD truncated the multiline prompt "
                  "to its first sentence; agent skipped preflight/helpers "
                  "and read repository files; preserved, not counted",
    },
    "attempt-04": {
        "status": "COMPLETED",
        "session_id": "ses_d5885ebc2ffeQBnTcGnw9Iy9ny",
        "launcher_version": "s28-cli-launcher-cwd-workspace-v3",
        "reason": "direct opencode.exe launcher v3; session directory = "
                  "workspace; all shell calls with workspace workdir; "
                  "preflight PASS; no outside access; graded",
    },
}


def _write(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(obj, fh, indent=1, ensure_ascii=True)
        fh.write("\n")


def main():
    if not s28.configured():
        raise SystemExit("no S28 runtime contract")
    contract = s28.contract()
    tasks = recmod._load_asset("tasks_v2.py", contract)
    oracles = recmod._load_asset("oracles_v2.py", contract)
    recmod.GRADE_ROOT = GRADE_ROOT
    summary = []
    for attempt_id, spec in ATTEMPTS.items():
        trial_dir = REPEAT_ROOT / "N01v2" / "skills-enabled" / attempt_id
        meta = json.loads((trial_dir / "attempt.json").read_text(
            encoding="utf-8"))
        ws = Path(meta["workspace"])
        record_dir = RESULTS / attempt_id
        record_dir.mkdir(parents=True, exist_ok=True)
        session, messages = recmod._session_data(spec["session_id"])
        with open(record_dir / "transcript.jsonl", "w", encoding="utf-8",
                  newline="\n") as fh:
            for msg in messages:
                fh.write(json.dumps(msg, ensure_ascii=True) + "\n")
        reads, shells, tool_counts = recmod._transcript_tools(messages)
        materials = recmod._materials_manifest(meta, reads, shells)
        audit = recmod._access_audit(meta, messages, reads)
        ev_ws = ws / "runtime_evidence.txt"
        ev_meta = json.loads(ev_ws.read_text(encoding="utf-8")) if (
            ev_ws.is_file()) else {}
        if ev_ws.is_file():
            shutil.copyfile(ev_ws, record_dir / "runtime_evidence.txt")
        preflight_dir = record_dir / "preflight_evidence"
        preflight_dir.mkdir(exist_ok=True)
        copied = recmod._copy_preflight_evidence(ev_meta, preflight_dir)
        pre_record = {}
        if (preflight_dir / "preflight.json").is_file():
            pre_record = json.loads(
                (preflight_dir / "preflight.json").read_text(
                    encoding="utf-8"))
        sol_src = ws / "solution.py"
        if sol_src.is_file():
            shutil.copyfile(sol_src, record_dir / "submission.py")
        solution_sha = sha_file(record_dir / "submission.py") if (
            record_dir / "submission.py").is_file() else None
        launch = json.loads((record_dir / "launch_record.json").read_text(
            encoding="utf-8"))
        session_model = json.loads(session.get("model") or "{}")
        model_exact = session_model == recmod.MODEL
        elapsed_ms = max(0, (session.get("time_idle") or
                             session.get("time_updated") or
                             session.get("time_created") or 0) -
                         (session.get("time_created") or 0))
        first_user = None
        for msg in messages:
            if msg["type"] == "user":
                first_user = (msg["data"] or {}).get("text")
                break
        prompt_expected = (trial_dir / "prompt.txt").read_text(
            encoding="utf-8")
        prompt_contains = {
            "preflight_rule": "FIRST command" in (first_user or ""),
            "python_helper_rule": "python.sh" in (first_user or ""),
            "task_file_rule": "task.md" in (first_user or ""),
            "prompt_wrapped_by_cli": bool(
                first_user and first_user.startswith('"')
                and first_user.endswith('"')),
            "expected_prompt_sha256": sha_file(trial_dir / "prompt.txt"),
            "delivered_prompt_sha256": recmod.hashlib.sha256(
                (first_user or "").encode("utf-8")).hexdigest(),
        }
        pre_ok = (
            ev_meta.get("status") == "PASS" and
            ev_meta.get("failed") == [] and
            ev_meta.get("runtime_fingerprint_v2") ==
            contract["runtime_fingerprint_v2"] and
            pre_record.get("status") == "PASS" and
            pre_record.get("runtime_fingerprint_v2") ==
            contract["runtime_fingerprint_v2"] and
            bool((pre_record.get("process") or {}).get("pid")))
        iso = recmod._isolation_audit(meta, messages, pre_record)
        session_dir_ok = recmod._norm(session.get("directory")) == \
            recmod._norm(ws)
        launcher_current_sha = sha_file(HERE / "launch_runtime_trial.py")
        launcher_matches = (
            launch.get("launcher", {}).get("sha256") ==
            launcher_current_sha ==
            meta.get("launcher", {}).get("sha256"))
        row = {
            "schema": "s28-blind-repeat-record-v1",
            "attempt_id": attempt_id,
            "previous_attempt_id": meta.get("previous_attempt_id"),
            "attempt_series": ["attempt-01 (original BLOCKED)",
                               "attempt-02 (launcher v1 BLOCKED)",
                               "attempt-03 (launcher v2 BLOCKED)",
                               "attempt-04 (launcher v3 final validation)"],
            "task": "N01v2", "mode": "skills-enabled",
            "status": spec["status"],
            "blocked_reason": (spec["reason"] if spec["status"] !=
                               "COMPLETED" else None),
            "model": session_model,
            "model_exact": model_exact,
            "session_id": spec["session_id"],
            "session": {
                "directory": session.get("directory"),
                "directory_is_workspace": session_dir_ok,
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
            "launcher": {
                "version": launch.get("launcher", {}).get("version"),
                "sha256_recorded": launch.get("launcher", {}).get("sha256"),
                "sha256_current_file": launcher_current_sha,
                "sha256_in_attempt_meta": meta.get("launcher", {}).get("sha256"),
                "matches": launcher_matches,
                "execution_contract": launch.get("execution_contract"),
                "command": launch.get("command"),
                "configuration_changed_from_previous": True,
            },
            "attempts": {
                "llm_sessions": 1,
                "orchestration_attempts": 1,
                "tool_calls": tool_counts,
                "shell_commands": len(shells),
                "messages": len(messages),
            },
            "human_intervention": {"occurred": False,
                                   "notes": "No human actions inside trial."},
            "prompt_delivery": prompt_contains,
            "runtime": {
                "runtime_root": contract["runtime_root"],
                "runtime_contract": s28.contract_path().as_posix(),
                "runtime_fingerprint_v2": contract["runtime_fingerprint_v2"],
                "s28_assets_fingerprint": contract[
                    "s28_assets_fingerprint"],
                "source_snapshot_fingerprint": contract[
                    "source_snapshot_fingerprint"],
                "preflight": {
                    "ok": pre_ok,
                    "status": ev_meta.get("status"),
                    "attempt_id": ev_meta.get("attempt_id"),
                    "evidence_record_copied": copied,
                    "process": pre_record.get("process"),
                    "runtime_fingerprint_v2": ev_meta.get(
                        "runtime_fingerprint_v2"),
                },
            },
            "workspace": {
                "trial_dir": meta["trial_dir"],
                "workspace": meta["workspace"],
                "cache_root_agent": meta["cache_root_agent"],
                "fixture": meta["fixture"],
                "delivered_files": len(meta["delivered_manifest"]),
                "submission_sha256": solution_sha,
                "isolation_audit": iso,
            },
            "oracle_unavailable_before_finish": {
                "workspace_leak_scan": meta.get("leak_scan"),
                "access_audit": audit,
            },
            "materials": materials,
            "grading": None,
        }
        if spec["status"] == "COMPLETED":
            grading = recmod._grade("N01v2", "skills-enabled", record_dir,
                                    contract, tasks, oracles)
            row["grading"] = grading
            row["validation"] = {
                "preflight_ok": pre_ok,
                "session_directory_is_workspace": session_dir_ok,
                "all_shell_workdir_workspace": iso[
                    "strict_workspace_cwd"],
                "access_audit_clean": audit["clean"],
                "launcher_sha_matches": launcher_matches,
                "prompt_full_rules_delivered": bool(
                    prompt_contains["preflight_rule"] and
                    prompt_contains["python_helper_rule"] and
                    prompt_contains["task_file_rule"]),
                "valid": bool(
                    pre_ok and session_dir_ok and
                    iso["strict_workspace_cwd"] and audit["clean"] and
                    launcher_matches and
                    prompt_contains["preflight_rule"] and
                    prompt_contains["python_helper_rule"]),
            }
        _write(record_dir / "record.json", row)
        shutil.rmtree(record_dir / "__pycache__", ignore_errors=True)
        summary.append({
            "attempt_id": attempt_id, "status": row["status"],
            "session_id": spec["session_id"],
            "session_directory": session.get("directory"),
            "directory_is_workspace": session_dir_ok,
            "model_exact": model_exact,
            "preflight_ok": pre_ok,
            "strict_workspace_cwd": iso["strict_workspace_cwd"],
            "access_clean": audit["clean"],
            "launcher_version": row["launcher"]["version"],
            "launcher_sha256_recorded": row["launcher"]["sha256_recorded"],
            "launcher_sha256_current_file": launcher_current_sha,
            "launcher_matches": launcher_matches,
            "prompt_full_rules": bool(
                prompt_contains["preflight_rule"] and
                prompt_contains["python_helper_rule"] and
                prompt_contains["task_file_rule"]),
            "blocked_reason": row["blocked_reason"],
            "exit_code": (row["grading"] or {}).get("exit_code"),
            "error": (row["grading"] or {}).get("error"),
            "oracle_agreement": ((row["grading"] or {}).get(
                "oracle_v2") or {}).get("agreement"),
            "oracle_passed": ((row["grading"] or {}).get(
                "oracle_v2") or {}).get("passed"),
            "oracle_failed": ((row["grading"] or {}).get(
                "oracle_v2") or {}).get("failed"),
            "probe_apis": (row["grading"] or {}).get("probe_apis"),
            "validation": row.get("validation"),
        })
        print(attempt_id, "|", row["status"],
              "| dir_ok:", session_dir_ok,
              "| cwd-strict:", iso["strict_workspace_cwd"],
              "| access:", audit["clean"],
              "| preflight:", pre_ok,
              "| oracle:", ((row["grading"] or {}).get("oracle_v2") or
                            {}).get("agreement"))
    _write(RESULTS.parent.parent / "summary.json", {
        "schema": "s28-blind-repeat-summary-v1",
        "task": "N01v2", "mode": "skills-enabled",
        "runtime_fingerprint_v2": contract["runtime_fingerprint_v2"],
        "original_blocked_attempt": {
            "record": (HERE / "results" / "blind" / "N01v2" /
                       "skills-enabled" / "record.json").as_posix(),
            "status": "BLOCKED_INFRASTRUCTURE",
            "preserved": True,
        },
        "attempts": summary,
        "valid_attempt_id": "attempt-04",
    })
    print("summary:", RESULTS.parent.parent / "summary.json")


if __name__ == "__main__":
    main()
