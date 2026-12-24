# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""S28 runtime self-check: positive six cells + provenance negatives.

Positive: preflight passes for T06v2/N01v2 in all three modes and reports
ONE identical S28 runtime fingerprint (v2 + assets fingerprint).

Negative: old published numfast 0.2.1 on PYTHONPATH, a mismatched native
DLL, a planted wrong `python` alias, the live checkout on PYTHONPATH
(silent live-tree fallback), a source-snapshot mismatch and a tampered
S28 asset manifest must all be BLOCKED_ENVIRONMENT.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
S28 = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
if str(S28) not in sys.path:
    sys.path.insert(0, str(S28))

import runtime as s28  # noqa: E402
import snapshot as snap  # noqa: E402

MODES = ["docs-only", "skills-enabled", "full-agent-workflow"]
TASKS = ["T06v2", "N01v2"]
KEEP = ["PATH", "SYSTEMROOT", "WINDIR", "COMSPEC", "PATHEXT",
        "SYSTEMDRIVE", "PROCESSOR_ARCHITECTURE", "NUMBER_OF_PROCESSORS",
        "PROGRAMFILES", "PROGRAMFILES(X86)", "PROGRAMDATA",
        "LOCALAPPDATA", "USERPROFILE", "APPDATA"]


def _write(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(obj, fh, indent=1, ensure_ascii=True)
        fh.write("\n")


def _env(tag, mutate=None):
    trial = s28.runtime_root() / "evidence" / "selfcheck" / tag / "trial"
    trial.mkdir(parents=True, exist_ok=True)
    base = {k: os.environ[k] for k in KEEP if k in os.environ}
    home = trial / "home"
    tmp = trial / "tmp"
    home.mkdir(exist_ok=True)
    tmp.mkdir(exist_ok=True)
    base.update({
        "HOME": str(home), "USERPROFILE": str(home),
        "TEMP": str(tmp), "TMP": str(tmp), "TMPDIR": str(tmp),
        "NUMFAST_CACHE_DIR": str(trial / "cache"), "SEED": "42",
    })
    env = s28.child_env(base)
    if mutate:
        mutate(env)
    return trial, env


def _attempts_root(tag):
    return s28.runtime_root() / "evidence" / "selfcheck" / tag / "attempts"


def _case(tag, mode, task, mutate, expect, must_fail, extra=None):
    trial, env = _env(tag, mutate)
    pre = s28.run_preflight(env, mode=mode, task=task, trial=trial,
                            attempts_root=_attempts_root(tag))
    evidence = Path(pre["evidence"]) if pre.get("evidence") else None
    rec = (json.loads(evidence.read_text(encoding="utf-8"))
           if evidence and evidence.is_file() else {})
    ok = (pre["status"] == expect and
          all(f in (pre.get("failed_checks") or []) for f in must_fail))
    detail = None
    if extra is not None:
        detail = extra(rec)
        ok = ok and bool(detail)
    return {"tag": tag, "mode": mode, "task": task, "expected": expect,
            "status": pre["status"],
            "runtime_fingerprint": pre["runtime_fingerprint"],
            "runtime_fingerprint_v2": pre.get("runtime_fingerprint_v2"),
            "failed_checks": pre.get("failed_checks"),
            "must_fail": must_fail, "ok": ok, "extra": detail,
            "evidence": snap.norm(evidence) if evidence else None}


def _old_021_dir(contract):
    dest = s28.runtime_root() / "negative" / "numfast021"
    pkg = dest / "numfast"
    if pkg.is_dir():
        return dest
    cand = next((p for p in contract.get("published_candidates") or []
                 if p.get("version") == "0.2.1"), None)
    if not cand:
        raise SystemExit("no published 0.2.1 install found to plant")
    src = Path(cand["path"])
    dest.mkdir(parents=True, exist_ok=True)
    shutil.copytree(src, pkg)
    for info in Path(cand["site_packages"]).glob("numfast-*.dist-info"):
        shutil.copytree(info, dest / info.name, dirs_exist_ok=True)
    return dest


def _mismatched_dll(contract):
    dest = s28.runtime_root() / "negative" / "mismatched_native.dll"
    if not dest.is_file():
        data = bytearray(Path(contract["native_dll"]).read_bytes())
        data[len(data) // 2] ^= 0xFF
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(bytes(data))
    return dest


def _planted_python(contract):
    d = s28.runtime_root() / "negative" / "planted-python"
    d.mkdir(parents=True, exist_ok=True)
    (d / "python.cmd").write_text(
        '@echo off\r\n"%s" %%*\r\nexit /b %%ERRORLEVEL%%\r\n'
        % contract["build"]["host_python"],
        encoding="utf-8", newline="")
    return d


def _context_checks_ok(rec):
    rows = [r for r in rec.get("checks", [])
            if r["id"].startswith(("shell.cmd.", "shell.bash-c.",
                                  "shell.bash-lc."))]
    return bool(rows) and all(r["ok"] for r in rows)


def main():
    if not s28.configured():
        raise SystemExit("no S28 runtime contract at %s; build it first"
                         % s28.contract_path())
    contract = s28.contract()
    old = _old_021_dir(contract)
    bad_dll = _mismatched_dll(contract)
    planted = _planted_python(contract)
    cases = []
    for task in TASKS:
        for mode in MODES:
            cases.append(_case("positive-%s-%s" % (task, mode), mode, task,
                               None, "PASS", []))
    cases.append(_case(
        "negative-021", "docs-only", "T06v2",
        lambda env: env.__setitem__("PYTHONPATH", str(old)),
        "BLOCKED_ENVIRONMENT", ["import.numfast-origin"]))
    cases.append(_case(
        "negative-native", "docs-only", "T06v2",
        lambda env: env.__setitem__("NUMFAST_NATIVE_DLL", str(bad_dll)),
        "BLOCKED_ENVIRONMENT", ["native.effective-sha256"]))
    cases.append(_case(
        "negative-planted-python", "docs-only", "T06v2",
        lambda env: env.__setitem__(
            "PATH", str(planted) + os.pathsep + env.get("PATH", "")),
        "BLOCKED_ENVIRONMENT", ["shell.path-python"],
        extra=_context_checks_ok))
    live_src = str(Path(contract["source_root"]) / "src")
    cases.append(_case(
        "negative-live-tree", "docs-only", "T06v2",
        lambda env: env.__setitem__("PYTHONPATH", live_src),
        "BLOCKED_ENVIRONMENT", ["syspath.no-checkout-or-published"]))

    # contract tamper cases (copy contract; runtime assets unchanged)
    tamper_dir = s28.runtime_root() / "negative" / "contracts"
    tamper_dir.mkdir(parents=True, exist_ok=True)
    src_contract = json.loads(json.dumps(contract))
    src_contract["source_snapshot_fingerprint"] = "sha256:" + "0" * 64
    src_contract_path = tamper_dir / "source_mismatch.json"
    _write(src_contract_path, src_contract)
    cases.append(_case(
        "negative-source-mismatch", "docs-only", "T06v2",
        lambda env: env.__setitem__("S28_RUNTIME_CONTRACT",
                                    str(src_contract_path)),
        "BLOCKED_ENVIRONMENT", ["source.snapshot"]))
    asset_contract = json.loads(json.dumps(contract))
    key = sorted(asset_contract["s28_assets"])[0]
    asset_contract["s28_assets"][key]["sha256"] = "0" * 64
    asset_contract_path = tamper_dir / "asset_mismatch.json"
    _write(asset_contract_path, asset_contract)
    cases.append(_case(
        "negative-asset-mismatch", "docs-only", "T06v2",
        lambda env: env.__setitem__("S28_RUNTIME_CONTRACT",
                                    str(asset_contract_path)),
        "BLOCKED_ENVIRONMENT", ["assets.manifest"]))

    positives = [c for c in cases if c["tag"].startswith("positive-")]
    fps = {c["runtime_fingerprint_v2"] for c in positives}
    same_runtime = (len(fps) == 1 and
                    all(c["ok"] and c["runtime_fingerprint_v2"] for
                        c in positives))
    all_ok = same_runtime and all(c["ok"] for c in cases)
    out = {
        "schema": "s28-runtime-selfcheck-v1",
        "runtime_fingerprint": contract["runtime_fingerprint"],
        "runtime_fingerprint_v2": contract["runtime_fingerprint_v2"],
        "s28_runtime_fingerprint": contract.get("s28_runtime_fingerprint"),
        "s28_assets_fingerprint": contract.get("s28_assets_fingerprint"),
        "source_snapshot_fingerprint": contract["source_snapshot_fingerprint"],
        "positive_cells_identical": same_runtime,
        "all_cases_ok": all_ok,
        "cases": cases,
    }
    evidence = s28.runtime_root() / "evidence" / "selfcheck.json"
    _write(evidence, out)
    print(json.dumps({
        "all_cases_ok": all_ok,
        "positive_cells_identical": same_runtime,
        "runtime_fingerprint_v2": contract["runtime_fingerprint_v2"],
        "s28_assets_fingerprint": contract.get("s28_assets_fingerprint"),
        "failed_cases": [c["tag"] for c in cases if not c["ok"]],
        "evidence": snap.norm(evidence),
    }, indent=1))
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
