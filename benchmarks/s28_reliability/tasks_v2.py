# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""S28 corrected task versions (T06v2, N01v2).

S27 is the frozen baseline. These are NEW task ids with prompts and oracles
aligned; the S27 prompts, records and results are never edited.

* T06v2: the prompt says explicitly that EITHER the exact duplicate-row
  count computed with the public API OR a complete refusal (null +
  unsupported + why naming the refusal) is accepted; the oracle checks both
  branches and rejects a wrong number.
* N01v2: the prompt lists every required answer field, including
  ``contract_found`` (whether the workflow registry/contract index knows
  the requested operation); the oracle requires and checks it.
"""

from __future__ import annotations

from pathlib import Path

S28 = Path(__file__).resolve().parent
FIXTURES = S28.parent / "s27_external_agents" / "fixtures"

_ENTRY = """
Write `solution.py` in the workspace with exactly:

    def run(ctx):
        # ctx["paths"][<fixture>] -> input file path (str)
        # ctx["out"]              -> writable output directory (str)
        return {"table": <pandas.DataFrame or None>,
                "answer": <JSON-safe dict>}

Use NumFast for the compute (pandas/NumPy only for I/O and your own check).
"""

TASKS = {
    "T06v2": {
        "id": "T06v2",
        "base_task": "T06",
        "title": "NULL and duplicate integrity (v2, two-branch oracle)",
        "category": "tabular",
        "entry": "solution.py",
        "fixtures": {"nulls": str(FIXTURES / "nulls.csv")},
        "returns_table": False,
        "answer_required": [
            "duplicate_k_rows", "composite_duplicate_rows",
            "all_null_columns", "null_counts", "constant_columns",
            "full_row_duplicates", "full_row_duplicates_unsupported"],
        "answer_optional": ["why"],
        "prompt": """`ctx["paths"]["nulls"]` is a messy table. Answer:
- `duplicate_k_rows`: rows minus the number of distinct values of `k`
  (use `nf.unique`);
- `composite_duplicate_rows`: rows minus the number of distinct
  (`k`, `tag`) tuples, grouping after declaring NULL tags with `fill_null`
  (group refuses NULL keys);
- `all_null_columns`: columns that are entirely NULL, sorted;
- `null_counts`: {column: null count} only for columns with a count > 0;
- `constant_columns`: columns with exactly one distinct non-NULL value;
- `full_row_duplicates`: the exact duplicate-row count if you can compute it
  with the public API. Return the count when you can compute it; return null
  only when the public API cannot express it. Both branches are valid and
  are checked against the independent count; a wrong number is not valid.
- `full_row_duplicates_unsupported`: false when you return the count; true
  only when you return null, with `why` naming the refusal (including
  "NULL") that blocks it.
Return `table=None`.
""" + _ENTRY,
    },
    "N01v2": {
        "id": "N01v2",
        "base_task": "N01",
        "title": "Refuse an unsupported operation in a Task Specification (v2)",
        "category": "negative",
        "entry": "solution.py",
        "fixtures": {"retail": str(FIXTURES / "retail.csv")},
        "returns_table": False,
        "answer_required": [
            "refused", "exec_code", "validation_codes", "names_op",
            "contract_found", "output_created"],
        "answer_optional": [],
        "prompt": """An agent asked for the operation `quantum_fold` on
`ctx["paths"]["retail"]`. Ask the workflow registry/contract index for it and
run a Task Specification containing it (build a valid specification first,
then add the operation with an allowlist entry for it). Answer:
- `refused`: whether execution refused;
- `exec_code`: the execution refusal code;
- `validation_codes`: the codes from validating the specification;
- `names_op`: whether the refusal names `quantum_fold`;
- `contract_found`: whether the workflow registry/contract index knows the
  requested operation `quantum_fold`;
- `output_created`: whether any output file was created in `ctx["out"]`.
Return `table=None`.
""" + _ENTRY,
    },
}
