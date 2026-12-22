# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""Acceptance checks + cross-process replay of the S26 artifacts.

The replay is the reproducibility proof: every workload ran in its own
process and wrote JSON artifacts; this process reloads them and re-executes
the saved Task Specifications (or the Node runner), then requires the SAME
output checksum. The W2 replay must hit the persistent compute cache that the
first process wrote.

Run after run_all.py (or after the workloads):  python check.py
"""

from __future__ import annotations

import json
import os

import numfast as nf

from common import RESULTS, TMP, check, read_json, run, write_json


def _read(path):
    return read_json(path) if path.exists() else None


def replay_task(name, *, cache_first=False, cache_dir=None):
    spec = _read(RESULTS / "artifacts" / f"{name}_task_spec.json")
    ev = _read(RESULTS / "artifacts" / f"{name}_evidence.json")
    if spec is None or ev is None:
        return check(f"{name}-replay", False, "missing spec or evidence")
    v = nf.get_kernel().alias["aw_validate"](spec, kind="task")
    if not v["valid"]:
        return check(f"{name}-replay", False, {"spec": v["errors"][:3]})
    if cache_first:
        spec = json.loads(json.dumps(spec))
        spec["compute"]["adaptive"]["enabled"] = False
        spec["compute"]["cache"] = {"policy": "all"}
        spec["digest"] = nf.get_kernel().alias["aw_task_spec_digest"](
            {k: x for k, x in spec.items() if k != "digest"})
    payload = {"task_spec": spec}
    if cache_dir is not None:
        payload["cache_dir"] = str(cache_dir)
    out = nf.agent_workflow("execute", payload)
    if out.get("status") != "ok":
        return check(f"{name}-replay", False,
                     out.get("partial_reasons") or out.get("code") or
                     out.get("message"))
    again = out["evidence"]["output_checksum"]["digest"]
    want = ev["output_checksum"]["digest"]
    ok = again == want
    detail = {"checksum": again, "saved": want}
    if cache_first:
        counts = ((out["evidence"]["cache_decisions"] or {}).get(
            "stage_cache") or {}).get("counts") or {}
        detail["cache"] = counts
        ok = ok and (counts.get("hits") or 0) > 0
    return check(f"{name}-replay-same-checksum", ok, detail)


def replay_ingest(name):
    plan = _read(RESULTS / "artifacts" / f"{name}_plan.json")
    art = _read(RESULTS / "artifacts" / f"{name}_schema_artifact.json")
    if plan is None or art is None:
        return check(f"{name}-ingest-replay", False, "missing plan/artifact")
    v = nf.get_kernel().alias["aw_schema_validate"](art, plan=plan)
    return check(f"{name}-saved-plan-pairs-with-saved-schema", v["valid"],
                 v["errors"][:3])


def main():
    checks = []
    for name in ("w1_tabular", "w2_time_series", "w3_numeric",
                 "w4_node_browser", "w5_browser_worker", "w6_schema_variants"):
        d = _read(RESULTS / f"{name}.json")
        checks.append(check(f"{name}-result-ok", bool(d and d.get("ok")),
                            [c for c in (d or {}).get("checks") or []
                             if not c["ok"]][:3]))
    ev = _read(RESULTS / "ai_evaluation.json")
    checks.append(check("ai-eval-conformance-ok",
                        bool(ev and ev["passed"] == ev["tasks"]),
                        ev and {"passed": ev["passed"], "tasks": ev["tasks"]}))
    checks.append(check("ai-eval-arms-unconfirmed",
                        bool(ev) and all(
                            v["status"] == "unconfirmed"
                            for kk, v in ev["arms"].items()
                            if kk != "offline_conformance")))
    cons = _read(RESULTS / "consistency.json")
    checks.append(check("consistency-ok", bool(cons and cons.get("ok"))))

    # -- replay in THIS process (a restart relative to each workload) ------
    checks.append(replay_task("w1"))
    checks.append(replay_ingest("w1"))
    checks.append(replay_task("w2", cache_first=True,
                              cache_dir=TMP / "w2" / "cache"))
    checks.append(replay_task("w3"))
    checks.append(replay_ingest("w3"))

    node_fixture = RESULTS / "w4_fixture"
    w4 = _read(RESULTS / "w4_node_browser.json")
    if node_fixture.exists() and w4 is not None:
        out = RESULTS / "w4_node_replay.json"
        r = run(["node", "w4_node.mjs", "--fixture", str(node_fixture),
                 "--out", str(out)], timeout=600)
        if r["ok"]:
            first = json.loads((RESULTS / "w4_node.json").read_text(
                encoding="utf-8"))
            again = json.loads(out.read_text(encoding="utf-8"))
            checks.append(check("w4-node-replay-same-result",
                                first.get("result_sha256") ==
                                again.get("result_sha256"),
                                {"first": first.get("result_sha256"),
                                 "again": again.get("result_sha256")}))
        else:
            checks.append(check("w4-node-replay-same-result", False,
                                (r["stderr"] or "")[-500:]))
    else:
        checks.append(check("w4-node-replay-same-result", False,
                            "no W4 fixture/result to replay"))

    # -- W5: the same browser run in a NEW Chromium process --------------
    browser_fixture = RESULTS / "w5_fixture"
    w5 = _read(RESULTS / "w5_browser_worker.json")
    if browser_fixture.exists() and w5 is not None:
        out = RESULTS / "w5_browser_worker_replay_raw.json"
        r = run(["node", "w5_browser_run.mjs", "--fixture",
                 str(browser_fixture), "--out", str(out)], timeout=900)
        first = _read(RESULTS / "w5_browser_worker_raw.json") or {}
        again = _read(out) or {}
        same = ((first.get("result") or {}).get("columns") ==
                (again.get("result") or {}).get("columns"))
        checks.append(check("w5-browser-replay-same-result",
                            bool(r["ok"] and again.get("ok") and same),
                            {"same_columns": same,
                             "worker_runtime": (again.get("backend") or {}).get(
                                 "worker", {}).get("runtime"),
                             "is_worker": (again.get("backend") or {}).get(
                                 "is_worker"),
                             "stderr": (r["stderr"] or "")[-300:]}))
    else:
        checks.append(check("w5-browser-replay-same-result", False,
                            "no W5 fixture/result to replay"))

    # -- the persistent cache is a real on-disk artifact ------------------
    cache_dir = str(TMP / "w2" / "cache")
    if os.path.exists(cache_dir):
        info = nf.cache_info(cache_dir=cache_dir, entries=False)
        checks.append(check("persistent-cache-has-entries",
                            (info.get("entries") or info.get("entry_count")
                             or 0) > 0, {k: info.get(k) for k in
                                         ("entries", "entry_count", "bytes",
                                          "total_bytes") if k in info}))
    else:
        checks.append(check("persistent-cache-has-entries", False,
                            "cache dir missing: run w2 first"))
    out = {"stage": "S26", "kind": "acceptance-replay", "checks": checks,
           "ok": all(c["ok"] for c in checks),
           "reproduce": "python run_all.py && python check.py"}
    write_json(RESULTS / "replay.json", out)
    print(f"replay {'OK' if out['ok'] else 'FAIL'} "
          f"({sum(c['ok'] for c in checks)}/{len(checks)})")
    for c in checks:
        if not c["ok"]:
            print("  FAILED:", c)
    return 0 if out["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
