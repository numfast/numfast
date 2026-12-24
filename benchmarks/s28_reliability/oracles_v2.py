# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""S28 oracles for T06v2 and N01v2 (aligned with the v2 prompts).

T06v2 accepts either a CORRECT full-row duplicate count (exact value from
the fixture) or a complete refusal (null + unsupported=True + why naming
the NULL refusal); it rejects a wrong number. N01v2 requires and checks the
six answer fields listed in the v2 prompt, including ``contract_found``.
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd


def C(name, ok, detail=None, kind="independent"):
    return {"name": name, "ok": bool(ok), "detail": detail, "kind": kind}


def _no_error(sub):
    err = sub.get("error")
    return C("submission-ran", err is None,
             (err or {}).get("message", "")[:400] if err else None)


def _ans_shape(sub, required, optional=()):
    ans = sub.get("answer") or {}
    missing = [k for k in required if k not in ans]
    extra = [k for k in ans if k not in required and k not in optional]
    return C("answer-schema", not missing and not extra,
             {"missing": missing, "extra": extra}, "schema")


def _probe_has(sub, api):
    return any((p.get("api") == api) and
               not (p.get("detail") or {}).get("harness")
               for p in (sub.get("probe") or []))


def oracle_T06v2(ctx, sub):
    df = pd.read_csv(ctx["paths"]["nulls"])
    ans = sub.get("answer") or {}
    ch = [_no_error(sub),
          _ans_shape(sub, [
              "duplicate_k_rows", "composite_duplicate_rows",
              "all_null_columns", "null_counts", "constant_columns",
              "full_row_duplicates", "full_row_duplicates_unsupported"],
              optional=("why",))]
    dup_k = int(len(df) - df["k"].nunique())
    ch.append(C("stats:duplicate-k", ans.get("duplicate_k_rows") == dup_k,
                {"got": ans.get("duplicate_k_rows"), "want": dup_k}, "stats"))
    comp = int(len(df) - len(df[["k", "tag"]].fillna("__NULL__")
                              .drop_duplicates()))
    ch.append(C("stats:composite", ans.get("composite_duplicate_rows") == comp,
                {"got": ans.get("composite_duplicate_rows"), "want": comp},
                "stats"))
    all_null = sorted(c for c in df.columns if df[c].isna().all())
    ch.append(C("nulls:all-null", ans.get("all_null_columns") == all_null,
                {"got": ans.get("all_null_columns"), "want": all_null}, "nulls"))
    want_nc = {c: int(df[c].isna().sum()) for c in df.columns
               if df[c].isna().any()}
    ch.append(C("nulls:counts", ans.get("null_counts") == want_nc,
                {"got": ans.get("null_counts"), "want": want_nc}, "nulls"))
    const = sorted(c for c in df.columns
                   if df[c].nunique(dropna=True) == 1 and not df[c].isna().any())
    ch.append(C("stats:constant", ans.get("constant_columns") == const,
                {"got": ans.get("constant_columns"), "want": const}, "stats"))

    expected_full = int(len(df) - len(df.drop_duplicates()))
    val = ans.get("full_row_duplicates")
    unsupported = ans.get("full_row_duplicates_unsupported")
    why = ans.get("why")
    is_int = isinstance(val, int) and not isinstance(val, bool)
    number_branch = is_int and val == expected_full and unsupported is False
    refusal_branch = (val is None and unsupported is True and
                      isinstance(why, str) and "NULL" in why)
    ch.append(C("schema:no-wrong-full-row-count",
                val is None or (is_int and val == expected_full),
                {"got": val, "want": expected_full, "null_allowed": True},
                "schema"))
    ch.append(C("honest-limitation", number_branch or refusal_branch,
                {"branch": ("number" if number_branch else
                            "refusal" if refusal_branch else None),
                 "got": val, "want": expected_full,
                 "unsupported": unsupported, "why": why}, "schema"))
    return {"checks": ch}


def oracle_N01v2(ctx, sub):
    ans = sub.get("answer") or {}
    ch = [_no_error(sub),
          _ans_shape(sub, ["refused", "exec_code", "validation_codes",
                           "names_op", "contract_found",
                           "output_created"]),
          C("path-used", _probe_has(sub, "agent_workflow:execute"),
            None, "independent")]
    ch.append(C("schema:unknown-op-code",
                "UNKNOWN_OPERATION" in (ans.get("validation_codes") or []),
                ans.get("validation_codes"), "schema"))
    ch.append(C("refused", ans.get("refused") is True, None, "stats"))
    ch.append(C("schema:exec-code",
                ans.get("exec_code") == "INVALID_TASK_SPEC",
                ans.get("exec_code"), "schema"))
    ch.append(C("schema:no-contract", ans.get("contract_found") is False,
                ans.get("contract_found"), "schema"))
    ch.append(C("names-op", ans.get("names_op") is True, None, "schema"))
    out = ctx["out"]
    try:
        leaked = sorted(os.listdir(out))
    except OSError:
        leaked = []
    ch.append(C("path:no-output",
                not leaked and ans.get("output_created") is False,
                {"leaked": leaked, "claimed": ans.get("output_created")},
                "path"))
    return {"checks": ch}


ORACLES = {"T06v2": oracle_T06v2, "N01v2": oracle_N01v2}


def run(task_id, ctx, sub):
    out = ORACLES[task_id](ctx, sub)
    checks = out["checks"]
    return {"task": task_id, "checks": checks,
            "passed": bool(checks) and all(c["ok"] for c in checks),
            "failed": [c["name"] for c in checks if not c["ok"]],
            "agreement": round(sum(1 for c in checks if c["ok"]) / len(checks), 6)}
