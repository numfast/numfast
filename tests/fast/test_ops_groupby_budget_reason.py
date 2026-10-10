# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""Dense-GroupBy refusal must be detectable by the calling code (O1).

The Planner decision ({strategy, reason}) already exists, and the CPU
driver already publishes it under bufs["<out>#groupindex"]. These tests
pin the existing diagnostic contract:

- dense chosen  -> strategy dense_by_code, reason names the direct path;
- dense refused on the 256 MiB budget -> planner says hash with a reason
  citing total>budget (pure planner probe, no arrays allocated);
- budget_bytes=None (observables incomplete) -> unique, never dense;
- the TableExpr Chain surfaces the same decision via group_diagnostic.

Budget value and memory-estimate formula are pinned unchanged; strategy
order and numerics are asserted exact versus hand-computed values.
Seed 42 where randomness could matter (no randomness used here).
"""

from pathlib import Path

import pytest

APP_DIR = str(Path(__file__).resolve().parents[2])

MEM_256 = 256 * 1024 * 1024


@pytest.fixture(scope="module")
def kernel():
    from builder import MAIN

    return MAIN["build"](APP_DIR)


def _bufs(a, jobs):
    graph = a["optimize"](a["compile"](jobs))
    return a["cpu_execute"](graph["nodes"])


def test_dense_selection_reason_reachable(kernel):
    """Small resident codes -> dense_by_code, reason names the direct path."""
    a = kernel.alias
    import numpy as np  # noqa: PLC0415

    keys = np.array([0, 1, 0, 2, 1, 0, 3, 2, 1, 0], dtype=np.int32)
    vals = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], dtype=np.int32)
    jobs = [a["ir_series"]("v", vals, "int32"),
            a["ir_series"]("k", keys, "int32"),
            a["ir_groupby_multi"]("g", ["v"], "k", {"v": ("sum",)},
                                  result="carry")]
    bufs = _bufs(a, jobs)
    gi = bufs["g#groupindex"]
    assert gi["strategy"] == "dense_by_code"
    assert "resident code" in gi["reason"]
    assert bufs["g#strategy"] == "dense_by_code"
    got = {int(k): int(s) for k, s in
           zip(np.asarray(bufs["g"].ukeys).tolist(),
               np.asarray(bufs["g"].sums["v"]).tolist())}
    assert got == {0: 20, 1: 16, 2: 12, 3: 7}


def test_budget_value_and_formula_unchanged():
    """The 256 MiB literal and the estimate formulas are source-pinned."""
    src = (Path(__file__).resolve().parents[2] / "src" / "Drivers" / "CPU"
           / "_lib" / "groupindex.py").read_text(encoding="utf-8")
    assert "MEM_BUDGET_BYTES = 256 * 1024 * 1024" in src
    assert "16 * int(r) + 8 * int(n)" in src
    assert "16 * int(m) + (0 if keys_is_int64 else 8 * int(n))" in src


def test_budget_rejection_picks_fallback_with_reason(kernel):
    """Same observables, only the budget changes: 256 MiB refuses dense."""
    a = kernel.alias

    n, span = 10_000_000, 20_000_000
    # Inline the READ-pinned formulas (groupindex.py): shift-dense transient
    # 16*R+8*N, by-code transient 16*M+8*N for non-int64 keys. No arrays.
    est = 16 * span + 8 * n
    est_code = 16 * span + 8 * n
    refuse = a["plan_groupby"](n, False, span=span, est_dense_bytes=est,
                               budget_bytes=MEM_256, kmin=0,
                               est_code_bytes=est_code, naggs=1)
    assert refuse["strategy"] == "hash"
    assert "budget" in refuse["reason"]
    allow = a["plan_groupby"](n, False, span=span, est_dense_bytes=est,
                              budget_bytes=2 * 1024 * 1024 * 1024, kmin=0,
                              est_code_bytes=est_code, naggs=1)
    assert allow["strategy"] == "dense_by_code"


def test_none_budget_means_observables_incomplete(kernel):
    """budget_bytes=None is not unlimited: without observables -> unique."""
    a = kernel.alias

    dec = a["plan_groupby"](100, False)
    assert dec["strategy"] == "unique"


def test_span_over_cap_falls_back_without_huge_alloc(kernel):
    """N=10, span=101 > cap=4*N=40: dense refused, exact small result."""
    a = kernel.alias
    import numpy as np  # noqa: PLC0415

    keys = np.array([100, 0, 50, 100, 0, 50, 100, 0, 50, 3], dtype=np.int64)
    vals = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], dtype=np.int32)
    jobs = [a["ir_series"]("v", vals, "int32"),
            a["ir_series"]("k", keys, "int64"),
            a["ir_groupby_multi"]("g", ["v"], "k", {"v": ("sum",)},
                                  result="carry")]
    bufs = _bufs(a, jobs)
    gi = bufs["g#groupindex"]
    assert gi["strategy"] != "dense_by_code"
    assert gi["reason"]
    got = {int(k): int(s) for k, s in
           zip(np.asarray(bufs["g"].ukeys).tolist(),
               np.asarray(bufs["g"].sums["v"]).tolist())}
    assert got == {0: 15, 3: 10, 50: 18, 100: 12}


def test_chain_group_exposes_diagnostic(kernel):
    """Calling code reads strategy+reason off the grouped chain."""
    import pandas as pd  # noqa: PLC0415

    import numfast as nf  # noqa: PLC0415

    frame = pd.DataFrame({"k": [0, 1, 0, 2, 1, 0, 3, 2, 1, 0],
                          "v": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]})
    grouped = nf.from_pandas(frame).query().group("k", {"v": ("sum",)})
    diag = grouped.group_diagnostic
    assert diag is not None
    assert diag["strategy"] == "dense_by_code"
    assert "resident code" in diag["reason"]
    diag["strategy"] = "mutated"
    assert grouped.group_diagnostic["strategy"] == "dense_by_code"
    got = grouped.compile().to_pandas().set_index("k")["v.sum"].to_dict()
    assert got == {0: 20, 1: 16, 2: 12, 3: 7}


def test_chain_without_group_has_no_diagnostic(kernel):
    """A chain that did not come from group() reports None, not garbage."""
    import pandas as pd  # noqa: PLC0415

    import numfast as nf  # noqa: PLC0415

    frame = pd.DataFrame({"k": [0, 1, 0], "v": [1, 2, 3]})
    assert nf.from_pandas(frame).query().group_diagnostic is None


def test_hash_branch_carries_planner_refusal_reason(kernel):
    """ADR-006 L2: delegation to unique must not report a 2^30 overflow.

    N=10, span=10M > cap=4*N: Planner refuses dense with a hash+reason
    decision; the hash lane delegates to unique. The published reason
    must carry the Planner refusal text, never a hash-table-overflow
    message (no overflow is observed on this path). Pre-fix FAIL:
    reason was "hash table overflowed 2^30 slots; unique fallback".
    """
    a = kernel.alias
    import numpy as np  # noqa: PLC0415

    group_index = a["cpu_capability"].__globals__["_generic_group_index"]
    keys = np.array([0, 10_000_000] * 5, dtype=np.int64)
    gi, dec = group_index(keys, plan_fn=a["plan_groupby"],
                          budget_bytes=MEM_256)
    assert gi["strategy"] == "unique"
    assert dec["strategy"] == "unique"
    assert "2^30" not in dec["reason"]
    assert "overflowed" not in dec["reason"]
    assert "dense rejected" in dec["reason"] and "R=" in dec["reason"]
    assert "delegated to unique" in dec["reason"]
    assert np.asarray(gi["ukeys"]).tolist() == [0, 10_000_000]
    inv = np.asarray(gi["inverse"])
    assert np.asarray(gi["ukeys"])[inv].tolist() == keys.tolist()
    assert np.bincount(inv).tolist() == [5, 5]


def test_hash_except_arm_preserves_prior_reason(kernel, monkeypatch):
    """ADR-006 L2 except arm: a hash-lane failure appends, not replaces.

    Smallest harness: file-loaded groupindex with hash_dynamic_index
    forced to raise. The published reason must contain BOTH the prior
    Planner refusal AND the exception text. Pre-fix FAIL: only the
    exception text survived.
    """
    import importlib.util as _ilu  # noqa: PLC0415

    import numpy as np  # noqa: PLC0415

    a = kernel.alias
    mod_path = (Path(__file__).resolve().parents[2] / "src" / "Drivers"
                / "CPU" / "_lib" / "groupindex.py")
    spec = _ilu.spec_from_file_location("nf_groupindex_adr006", str(mod_path))
    mod = _ilu.module_from_spec(spec)
    spec.loader.exec_module(mod)

    def _boom(*args, **kwargs):
        raise MemoryError("simulated table pressure")

    monkeypatch.setattr(mod, "hash_dynamic_index", _boom)
    keys = np.array([0, 10_000_000] * 5, dtype=np.int64)
    gi, dec = mod.group_index(keys, plan_fn=a["plan_groupby"],
                              budget_bytes=MEM_256)
    assert gi["strategy"] == "unique"
    assert dec["strategy"] == "unique"
    assert "dense rejected" in dec["reason"]
    assert "simulated table pressure" in dec["reason"]
    assert np.asarray(gi["ukeys"]).tolist() == [0, 10_000_000]
    inv = np.asarray(gi["inverse"])
    assert np.asarray(gi["ukeys"])[inv].tolist() == keys.tolist()
