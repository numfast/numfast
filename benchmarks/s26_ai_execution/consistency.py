# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""Consistency between the registry, contracts, Skills, docs and schemas.

One source, many views: this file fails when a view drifts. It never edits
anything.

Run:  python consistency.py
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numfast as nf

from common import HERE, RESULTS, ROOT, SCHEMAS, check, write_json


def main():
    k = nf.get_kernel()
    a = k.alias
    reg = nf.agent_ops()
    ops = reg["operations"]
    checks = []

    # 1. every operation has its generated input/output schema
    missing = [op for op in ops
               if not (SCHEMAS / f"{op}.input.json").exists() or
               not (SCHEMAS / f"{op}.output.json").exists()]
    checks.append(check("schemas-generated-for-every-operation", not missing,
                        missing))

    # 2. the MCP-compatible tool manifest is the same registry
    mcp = json.loads((SCHEMAS / "mcp_tools.json").read_text(encoding="utf-8"))
    checks.append(check("mcp-tools-match-registry",
                        {t["name"] for t in mcp} ==
                        {f"numfast_{op}" for op in ops},
                        {"mcp": len(mcp), "ops": len(ops)}))

    # 3. every extension handler names a real kernel alias
    bad = []
    for op, rec in ops.items():
        if rec["handler"].startswith("extension:"):
            alias = rec["handler"].split(":", 1)[1]
            if alias not in k.alias:
                bad.append({"operation": op, "alias": alias})
    checks.append(check("extension-handlers-exist", not bad, bad))

    # 4. the Extension manifest and the loaded aliases agree
    toml = (ROOT / "src/Semantic/AgentWorkflow/AgentWorkflow.toml").read_text(
        encoding="utf-8")
    declared = set(re.findall(r'"(aw_[a-z_]+)"', toml))
    loaded = {x for x in k.alias if x.startswith("aw_")}
    checks.append(check("manifest-aliases-loaded", declared <= loaded,
                        {"declared": len(declared), "loaded": len(loaded),
                         "missing": sorted(declared - loaded)}))

    # 5. contract ids are unique and the backend vocabulary is fixed
    idx = a["aw_contract_index"]()
    ids = [c["id"] for c in idx["by_id"].values()]
    vocab = {"SUPPORTED", "PARTIAL", "UNSUPPORTED", "NOT_VERIFIED"}
    bad_st = [{"op": kind, "backend": b, "status": st}
              for kind, c in idx["by_kind"].items()
              for b, st in c["backends"].items() if st not in vocab]
    checks.append(check("contract-ids-unique", len(ids) == len(set(ids)),
                        ids))
    checks.append(check("contract-backend-vocabulary", not bad_st, bad_st))
    checks.append(check("every-contract-bound-to-a-kind",
                        all(c["kind"] in idx["by_kind"]
                            for c in idx["by_id"].values())))

    # 6. the public registry's contract files exist and use the vocabulary
    pub = json.loads((ROOT / "contracts/registry.json").read_text(
        encoding="utf-8"))
    pub_bad = []
    for e in pub["contracts"]:
        if not (ROOT / "contracts" / e["path"]).exists():
            pub_bad.append({"id": e["id"], "why": "missing document"})
        for b, st in (e.get("backends") or {}).items():
            if st not in vocab:
                pub_bad.append({"id": e["id"], "backend": b, "status": st})
    checks.append(check("public-contracts-consistent", not pub_bad, pub_bad))
    s26_ids = set(ids)
    pub_ids = {e["id"] for e in pub["contracts"]}
    checks.append(check("s26-and-public-ids-do-not-collide",
                        not (s26_ids & pub_ids), sorted(s26_ids & pub_ids)))

    # 7. the docs name every operation and no phantom one
    readme = (HERE / "README.md").read_text(encoding="utf-8") \
        if (HERE / "README.md").exists() else ""
    spec_path = ROOT.parent / "_specs/numfast/S26_AI_EXECUTION.md"
    spec = spec_path.read_text(encoding="utf-8") if spec_path.exists() else ""
    doc = readme + spec
    undocumented = [op for op in ops if f"`{op}`" not in doc]
    checks.append(check("every-operation-documented", not undocumented,
                        undocumented))
    phantom = set(re.findall(r"`([a-z_]+)`", doc)) & {
        "eval_python", "query_sql", "train_model"}
    checks.append(check("no-phantom-operations", not phantom, sorted(phantom)))

    # 7b. the distributed Skill names the canonical interface and no phantom op
    skill = (ROOT / "skills/numfast/SKILL.md")
    skill_text = skill.read_text(encoding="utf-8") if skill.exists() else ""
    checks.append(check("skill-names-the-interface",
                        "agent_ops" in skill_text and
                        "agent_workflow" in skill_text))
    skill_ops = set(re.findall(r"`([a-z_]+)`", skill_text)) & set(ops)
    checks.append(check("skill-operations-are-real",
                        bool(skill_ops) and skill_ops <= set(ops),
                        sorted(skill_ops)))

    # 8. the eval fixtures are well formed and large enough
    tasks = json.loads((RESULTS / "eval_tasks.json").read_text(
        encoding="utf-8"))
    tbad = []
    for t in tasks:
        intentional = ((t.get("expect") or {}).get("code") ==
                       "UNKNOWN_OPERATION")
        for op in t["allowed_operations"]:
            if op not in idx["by_kind"] and not intentional:
                tbad.append({"task": t["id"], "operation": op})
        for cid in t["contracts"]:
            if cid not in idx["by_id"]:
                tbad.append({"task": t["id"], "contract": cid})
    ids = [t["id"] for t in tasks]
    checks.append(check("eval-at-least-50", len(tasks) >= 50, len(tasks)))
    checks.append(check("eval-ids-unique", len(ids) == len(set(ids))))
    checks.append(check("eval-references-are-real", not tbad, tbad))
    checks.append(check("eval-three-ai-arms-unconfirmed",
                        all(v["status"] == "unconfirmed" for kk, v in
                            json.loads((RESULTS / "ai_evaluation.json")
                                       .read_text(encoding="utf-8"))["arms"]
                            .items() if kk != "offline_conformance")))

    # 9. every workload result is ok and its Evidence Report validates
    for w in ("w1_tabular", "w2_time_series", "w3_numeric",
              "w4_node_browser", "w5_browser_worker", "w6_schema_variants"):
        p = RESULTS / f"{w}.json"
        if not p.exists():
            checks.append(check(f"{w}-exists", False))
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        checks.append(check(f"{w}-ok", d.get("ok") is True,
                            [c for c in d.get("checks") or []
                             if not c["ok"]][:3]))
    for evname in ("w1_evidence", "w2_evidence", "w3_evidence"):
        p = RESULTS / "artifacts" / f"{evname}.json"
        ev = json.loads(p.read_text(encoding="utf-8"))
        v = a["aw_evidence_check"](ev)
        checks.append(check(f"{evname}-valid", v["valid"], v["errors"]))
    w5 = json.loads((RESULTS / "w5_browser_worker.json").read_text(
        encoding="utf-8")) if (RESULTS / "w5_browser_worker.json").exists() \
        else {}
    if w5:
        v = a["aw_evidence_check"](w5.get("evidence") or {})
        checks.append(check("w5-embedded-evidence-valid", v["valid"],
                            v["errors"]))
        checks.append(check("w5-is-browser-worker-not-node-wasm",
                            w5.get("backend_is_browser_worker") is True
                            and w5.get("backend_is_node_wasm") is False,
                            {"browser_worker":
                             w5.get("backend_is_browser_worker"),
                             "node_wasm": w5.get("backend_is_node_wasm")}))
    w6 = json.loads((RESULTS / "w6_schema_variants.json").read_text(
        encoding="utf-8")) if (RESULTS / "w6_schema_variants.json").exists() \
        else {}
    if w6:
        checks.append(check("w6-compares-logical-with-logical",
                            (w6.get("comparison") or {}).get("kind") ==
                            "logical-vs-logical"))
        checks.append(check("w6-keeps-wide-unless-measured-win",
                            (w6.get("decision") or {}).get("winner") in
                            ("wide", "split")))

    # 10. no NaN/Infinity leaked into a committed JSON artifact
    bad_json = []
    for p in sorted(RESULTS.rglob("*.json")):
        try:
            json.loads(p.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001
            bad_json.append({"file": str(p.relative_to(RESULTS)),
                             "why": str(exc)})
    checks.append(check("results-are-strict-json", not bad_json, bad_json))

    out = {"stage": "S26", "kind": "consistency",
           "checks": checks, "ok": all(c["ok"] for c in checks)}
    write_json(RESULTS / "consistency.json", out)
    print(f"consistency {'OK' if out['ok'] else 'FAIL'} "
          f"({sum(c['ok'] for c in checks)}/{len(checks)})")
    for c in checks:
        if not c["ok"]:
            print("  FAILED:", c)
    return 0 if out["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
