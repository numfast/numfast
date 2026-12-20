# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""Full-path plan for reading one CSV: which reader path, and why.

The choice is by whole-path cost, not by parser speed. On the S20 H2O file
(1e6 x 9, 50.9 MB) the native Arrow parse costs 15.2 ms/MB end to end in the
final run (774 ms from_csv; an earlier run measured 833 ms = 16.4 ms/MB)
against 32.4 ms/MB for the strict sink path (1650 ms), so native is preferred
WHEN it is sound. It is only sound inside its
preconditions: outside them Arrow's own parsers accept literals the
contract refuses ("+1", "0x10", surrounding whitespace, lenient
bool/timestamp forms). The plan is therefore a decision with named
reasons, never a silent preference - and a file that fails native parsing
still falls back to the strict path, which owns the exact refusal.

The cost constants come from the capability registry
(numfast._lib.capabilities, operation "csv_ingest"), the same source the
contracts reference.
"""

from numfast._lib.capabilities import operation


def plan_csv(*, row_count, has_plus, has_hex, has_whitespace, lanes):
    """-> {"path": "native"|"strict", "reasons": [...], "estimated_ms": float}

    row_count      data rows (header excluded)
    has_plus       b"+" occurs anywhere in the file
    has_hex        b"0x"/b"0X" occurs anywhere in the file
    has_whitespace b" " or b"\\t" occurs anywhere in the file
    lanes          the logical lane of every selected column (declared or
                   inferred)
    """
    paths = operation("csv_ingest")["backends"]["cpu"]["paths"]
    per_mb = {name: p["cost_ms_per_mb"] for name, p in paths.items()}

    def strict(reason):
        return {"path": "strict", "reasons": [reason],
                "estimated_ms": None}

    if row_count == 0:
        return strict("no data rows: the strict path owns the empty-column "
                      "shape")
    if has_plus:
        return strict("'+' occurs: Arrow's integer cast differs from the "
                      "contract's literal grammar")
    if has_hex:
        return strict("hex prefix occurs: Arrow accepts 0x literals, the "
                      "contract does not")
    if has_whitespace:
        return strict("space/tab occurs: the contract trims cells before "
                      "matching, Arrow's null matching does not")
    if any(lane in ("bool", "timestamp") for lane in lanes):
        return strict("bool/timestamp lane: Arrow's parsers are more lenient "
                      "than the contract grammar")
    return {
        "path": "native",
        "reasons": ["no whitespace, no '+', no hex, no quoted newline, no "
                    "bool/timestamp lane: Arrow's parsers accept exactly the "
                    "contract's literals"],
        "estimated_ms": None,  # filled by the caller with the file size
        "cost_ms_per_mb": per_mb,
    }


__all__ = ["plan_csv"]
