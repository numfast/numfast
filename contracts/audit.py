# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""Independent contract audit: run every contract's examples against the API.

The audit is independent of the conformance vectors: it executes the
positive and negative examples written in the contract itself, with the
public API as the only subject. A contract is ACCEPTED only when every
positive example runs and every negative example is refused with the named
reason.

    python contracts/audit.py               # audit all contracts
    python contracts/audit.py --self-check  # prove a weakened contract FAILS

--self-check is the negative control: it weakens one example's expected
refusal to a string no error can contain and requires the audit to report a
failure for that contract. An audit that cannot fail is not an audit.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import numfast as nf  # noqa: E402

ENV = {"nf": nf, "np": np, "pd": pd, "math": math}


def contracts():
    for family in ("tabular", "series", "numeric"):
        for p in sorted((HERE / family).glob("*.json")):
            yield p, json.loads(p.read_text(encoding="utf-8"))


def run_example(ex):
    """-> (ok, detail) for one example, judged by its own declared kind."""
    ns = dict(ENV)
    try:
        exec(compile(ex["program"], f"<{ex['id']}>", "exec"), ns)  # noqa: S102
    except Exception as e:  # noqa: BLE001
        msg = f"{type(e).__name__}: {e}"
        if ex["kind"] == "negative":
            needle = ex["expect"]
            first = needle.split(":")[-1].strip() if ":" in needle else needle
            if first.lower() in msg.lower() or needle.lower() in msg.lower():
                return True, "refused as specified"
            return False, f"refused but not as specified: {msg[:200]}"
        return False, msg[:300]
    if ex["kind"] == "negative":
        return False, "expected a refusal, got a result"
    return True, ""


def audit(contracts_override=None):
    """-> {contract id: {"verdict": ACCEPTED|REJECTED, "examples": {...}}}."""
    out = {}
    for path, c in (contracts_override or contracts()):
        results = {}
        for ex in c["examples"]:
            ok, detail = run_example(ex)
            results[ex["id"]] = {"ok": ok, "detail": detail,
                                 "kind": ex["kind"]}
        accepted = all(r["ok"] for r in results.values())
        out[c["id"]] = {
            "path": str(path.relative_to(HERE)),
            "verdict": "ACCEPTED" if accepted else "REJECTED",
            "source": c["source"]["kind"],
            "examples": results,
        }
    return out


def self_check():
    """Weaken one contract in memory and require the audit to reject it."""
    items = list(contracts())
    path, c = items[0]
    weak = copy.deepcopy(c)
    # Weaken: a negative example now expects a refusal text no error contains.
    for ex in weak["examples"]:
        if ex["kind"] == "negative":
            ex["expect"] = "this refusal text does not exist"
            break
    else:
        raise SystemExit("self-check needs a contract with a negative example")
    result = audit([(path, weak)])
    verdict = result[weak["id"]]["verdict"]
    print(f"self-check on {weak['id']}: weakened contract -> {verdict}")
    if verdict != "REJECTED":
        raise SystemExit("the audit did NOT detect the weakened contract: "
                         "the audit is not a check")
    print("self-check PASSED: the audit detects a weakened contract")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--self-check", action="store_true")
    ap.add_argument("--out", default=str(HERE / "audit" / "audit_result.json"))
    args = ap.parse_args()
    if args.self_check:
        self_check()
        return
    result = audit()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=1) + "\n",
                              encoding="utf-8")
    bad = 0
    for cid, r in result.items():
        print(f"{r['verdict']:8s} {cid} ({r['source']})")
        for eid, e in r["examples"].items():
            if not e["ok"]:
                bad += 1
                print(f"    {eid}: {e['detail']}")
    if bad:
        raise SystemExit(f"{bad} example(s) failed the audit")


if __name__ == "__main__":
    main()
