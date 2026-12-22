# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""Memory-mode classification: fits in memory, chunked, or true streaming.

The profile answers a second question besides WHAT the data is: HOW it has
to be held. Three modes, decided from the measured/estimated resident bytes
and an explicit RAM budget -- never from a file extension:

``fits-memory``
    the whole dataset fits the budget: one resident representation, one
    pass, no block bookkeeping.
``chunked``
    the dataset is finite but larger than the budget: it is processed in
    bounded row blocks (by month/day, by block_rows) and each block is
    independent. NFS v1 supports this natively (blocks + page independence).
``streaming``
    rows arrive over time and are never re-read: a one-pass profile and a
    streaming execution, with state kept per column (running min/max,
    HLL, heavy hitters), not per row.

The NFS block/chunk parameters are derived from the budget, so the storage
design and the execution plan agree on the same block size.
"""

MEMORY_MODES = ("fits-memory", "chunked", "streaming")


def classify_memory(*, row_count, row_bytes, budget_bytes,
                    is_stream=False, column_bytes=None):
    """-> {"mode", "resident_bytes", "budget_bytes", "block_rows", ...}

    ``row_bytes`` is the estimated resident bytes per row (values + validity
    + amortised dictionary); ``column_bytes`` optionally overrides the total
    with an exact per-column sum.
    """
    rows = max(0, int(row_count))
    per_row = max(1, int(row_bytes))
    total = int(column_bytes) if column_bytes is not None \
        else rows * per_row
    budget = max(1, int(budget_bytes))
    if is_stream:
        mode = "streaming"
        why = ("rows arrive over time and are not re-read: one-pass state, "
               "no random access assumed")
    elif total <= budget:
        mode = "fits-memory"
        why = (f"{total} resident bytes fit the {budget}-byte budget: one "
               "pass, no block bookkeeping")
    else:
        mode = "chunked"
        why = (f"{total} resident bytes exceed the {budget}-byte budget: "
               "process bounded row blocks, each independent")
    # A block must fit comfortably in the budget; leave a quarter for the
    # working set of the operators on top of the block itself.
    block_budget = max(1, int(budget * 0.75))
    block_rows = max(1, block_budget // per_row)
    if rows:
        block_rows = min(block_rows, rows)
    # Power-of-two-ish friendly size, at least one 64-row unit.
    if block_rows > 64:
        unit = 1 << (max(1, block_rows).bit_length() - 1)
        block_rows = max(64, (block_rows // unit) * unit)
    page_bytes = 1 << 20
    page_rows = max(1, min(block_rows, page_bytes // per_row)) \
        if per_row else block_rows
    return {
        "mode": mode,
        "why": why,
        "resident_bytes": total,
        "budget_bytes": budget,
        "row_bytes": per_row,
        "block_rows": int(block_rows),
        "blocks": (int((rows + block_rows - 1) // block_rows) if rows
                   else 0),
        "page_bytes": int(page_bytes),
        "page_rows": int(page_rows),
        "is_stream": bool(is_stream),
    }


__all__ = ["MEMORY_MODES", "classify_memory"]
