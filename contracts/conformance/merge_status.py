# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""Fold the per-backend runner outputs into one measured status matrix.

    python contracts/conformance/merge_status.py

Reads results_cpu.json (run_python.py) and results_wasm.json
(run_wasm.mjs) if present and writes status.json:

  SUPPORTED     every applicable case passed
  PARTIAL       some cases passed and some were UNSUPPORTED by the backend
  UNSUPPORTED   every applicable case was refused as unsupported
  FAILED        at least one case contradicted the contract
  NOT_VERIFIED  no case was run

A FAILED status is never renamed PASS. A backend that was not run is not
listed at all (build.py warns when a contract declares one).
"""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCES = [HERE / "results_cpu.json", HERE / "results_wasm.json"]
OUT = HERE / "status.json"


def verdict(statuses):
    # SKIP means the case is inapplicable to this backend by construction
    # (e.g. a Python-only reduce form); it is recorded but decides nothing.
    s = {x for x in statuses if x != "SKIP"}
    if "FAIL" in s:
        return "FAILED"
    if s == {"PASS"}:
        return "SUPPORTED"
    if "PASS" in s and ("UNSUPPORTED" in s or "SKIP" in s):
        return "PARTIAL"
    if s == {"UNSUPPORTED"}:
        return "UNSUPPORTED"
    return "NOT_VERIFIED"


def main():
    cases: dict[str, str] = {}
    detail: dict[str, dict] = {}
    entries = []
    for src in SOURCES:
        if src.exists():
            entries += json.loads(src.read_text(encoding="utf-8"))
    for e in entries:
        key = f"{e['contract']}|{e['backend']}"
        detail.setdefault(key, {"cases": {}, "reasons": []})
        detail[key]["cases"][e["case"]] = e["status"]
        if e["status"] not in ("PASS", "SKIP") and e.get("detail"):
            detail[key]["reasons"].append(f"{e['case']}: {e['detail']}")
    for key, d in detail.items():
        cases[key] = verdict(d["cases"].values())
    doc = {
        "schema": "numfast-conformance-status/1.0",
        "note": "Measured by contracts/conformance runners. SUPPORTED is "
                "not a proof: it is the shared vectors passing on that "
                "backend. Unlisted backend = not run in this environment.",
        "cases": cases,
        "detail": detail,
    }
    OUT.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
    for key in sorted(cases):
        print(f"{key}: {cases[key]}")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
