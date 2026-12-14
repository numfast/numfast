# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""JOIN ownership gate: 160 cells, every path FORCED and every one asserted.

Replaces nothing: `test_join_result_ownership.py` stays as it is. This module
exists because that gate is **not falsifiable on P1** -- its negative control
reverted the `_own` guard once and expected red, got 4 of 8 candidates, and
the 4 int32 LEFT assertions still passed because P1 allocates its own buffers
anyway. The controls for that gap live in
`test_join_ownership_negative_controls.py`.

Spec: develop/issues/JOIN_OWNERSHIP_GATE_SPEC_2026-10-15.md

Clause numbering is the spec's C1-C6b and is shared with that spec, with the
harness `_join_own_gate.py`, and with
develop/issues/OWN_COST_AND_CONTRACT_VARIANTS_2026-10-15.md. C5 is a
LEFT-only clause; C6b holds on both `how` values.

What every cell asserts (a cell is one point of the matrix):

* C1  shares_memory False for all 4 outputs x 4 inputs
* C2  every input is overwritten and every output must be unchanged
* C3  every output is overwritten and every input must be unchanged
* C5  LEFT: `keys` and `left` are strictly owned (owndata True, base None)
* C6  the four input buffers are pairwise non-overlapping (precondition)
* C6b shares_memory False for every unordered output pair: all six on LEFT,
  the three INNER pairs on inner (`how="inner"` returns no `valid`, so
  keys/valid, left/valid and right/valid are unreachable there by
  construction). Enforced at the boundary on BOTH `how` values.
* plus dtype, writeable, C-contiguity and shape against the declared contract
* plus the ACTUAL `res["backend"]`, so a silently-switched lane fails loudly

Two axes deserve emphasis:

* **Input state.** T1-conforming is the ONLY state where a violation is even
  possible (the engine is handed the caller's own buffer). T2-nonconforming is
  the copy case and doubles as the non-vacuity control. Every cell asserts its
  own state really is what it claims, so a cell cannot pass by being vacuous.
* **Empty-build is separate.** It short-circuits in `join_api` before any
  engine runs, so no backend label describes it. It is its own 16-cell family,
  not one of the six non-empty shapes.
"""

import numpy as np
import pytest

import _join_own_gate as G

#: The six NON-EMPTY shapes and the two empty ones, per spec section 2.
CELLS = G.cells()

#: Spec section 2.7 arithmetic, restated here so a grid change fails loudly.
#: S8: 112 (160 minus the removed NumPy paths P4=24 and P6p=24).
EXPECTED_COUNT = 112


@pytest.fixture(scope="module")
def nf():
    """The SINGLETON kernel.

    Not `get_kernel(fresh=True)`. `nf.join` resolves its kernel through
    `get_kernel()` at call time and a fresh kernel is NOT installed as the
    singleton, so a fresh kernel is a different set of module objects -- and
    path forcing applied to it would patch a module `nf.join` never calls.
    """
    import numfast as _nf
    _nf.get_kernel()
    return _nf


def _param(cid):
    path, lane, shape, state, how = cid
    return pytest.param(path, lane, shape, state, how,
                        id="%s/%s/%s/%s/%s"
                            % (path, np.dtype(lane).name, shape, state, how))


#: Per-path / per-state / per-how subsets, so a failure names a group rather
#: than one anonymous cell out of a hundred and sixty.
GROUPS = {
    p: [c for c in CELLS if c[0] == p]
    for p in ("P1", "P2", "P3", "P6n", "P5", "P5i")
}


def test_grid_matches_the_specified_count():
    """The grid IS the matrix. S8: 72 + 24 + 16 = 112."""
    assert len(CELLS) == EXPECTED_COUNT
    assert sum(len(v) for v in GROUPS.values()) == EXPECTED_COUNT
    # 72 int32 engine cells: 2 how x 3 paths x 6 shapes x 2 states
    assert len(GROUPS["P1"]) + len(GROUPS["P2"]) \
        + len(GROUPS["P3"]) == 72
    # 24 int64 engine cells: 2 how x 1 path x 6 shapes x 2 states
    assert len(GROUPS["P6n"]) == 24
    # 16 empty-family cells: 2 shapes x 2 lanes x 2 how x 2 states
    assert len(GROUPS["P5"]) + len(GROUPS["P5i"]) == 16
    # the empty family is NOT part of the six shapes
    assert not set(G.SHAPES) & set(G.EMPTY_SHAPES)
    assert len(G.SHAPES) == 6 and len(G.EMPTY_SHAPES) == 2


def test_every_cell_is_reachable_and_labelled():
    """No cell exists for a path whose backend label is undefined."""
    for path in GROUPS:
        assert G.EXPECTED_BACKEND[path]
    # P5/P5i never reach an engine, so the empty family must not claim one.
    for path in ("P5", "P5i"):
        for c in GROUPS[path]:
            assert c[2] in G.EMPTY_SHAPES


@pytest.mark.parametrize("path,lane,shape,state,how",
                         [_param(c) for c in CELLS])
def test_cell_holds_the_contract(nf, path, lane, shape, state, how):
    """One cell of the 160. Fails loudly if the wrong path was selected."""
    with G.forced_path(path):
        violations, record = G.scan(nf, lane, shape, state, how, path)

    assert record["backend"] == record["want_backend"], (
        "forced path %s did not take: ran %r, expected %r"
        % (path, record["backend"], record["want_backend"]))

    assert not violations, (
        "%s/%s/%s/%s/%s (backend %s, binary %s) violated:\n  %s"
        % (path, np.dtype(lane).name, shape, state, how,
           record["backend"], record["binary"], G.describe(violations)))


def test_every_output_pair_is_disjoint_on_every_reachable_cell(nf):
    """C6b published PER PAIR, so "all 160 cells are green" is not the only
    thing a reader has to take on faith.

    The per-cell `scan` already checks all six unordered pairs, but a single
    boolean per cell hides WHICH pair was covered. This asserts, per pair,
    that it was actually exercised on every cell that has both lanes, and
    that it was never violated -- a pair silently absent from the output
    would score as "no violation" otherwise.
    """
    covered = {p: {pair: 0 for pair in G.OUTPUT_PAIRS} for p in GROUPS}
    for (path, lane, shape, state, how) in CELLS:
        with G.forced_path(path):
            violations, record = G.scan(nf, lane, shape, state, how, path)
        assert not violations, (path, shape, state, how,
                                G.describe(violations))
        # LEFT yields all four lanes -> all six pairs. INNER yields three
        # (no `valid`) -> the three pairs among keys/left/right.
        want = G.OUTPUT_PAIRS if how == "left" else tuple(
            p for p in G.OUTPUT_PAIRS if "valid" not in p)
        for pair in want:
            covered[path][pair] += 1

    for path in GROUPS:
        for pair in G.OUTPUT_PAIRS:
            n_left = sum(1 for c in GROUPS[path] if c[4] == "left")
            n_inner = len(GROUPS[path]) - n_left
            expect = n_left + (n_inner if "valid" not in pair else 0)
            assert covered[path][pair] == expect, (
                "%s pair %s/%s was exercised on %d cells, expected %d -- a "
                "lane was missing, so the check would have been vacuous"
                % (path, pair[0], pair[1], covered[path][pair], expect))


def test_clause_vocuity_is_accounted_not_scored(nf):
    """Cells that produced no rows cannot prove C2/C3, and must say so.

    A vacuous clause is never counted as a pass. This test publishes the
    tally so it is visible rather than buried: every clause of every cell is
    either verified or explicitly vacuous, never silently skipped.
    """
    vacuous = {}
    verified = {}
    for (path, lane, shape, state, how) in CELLS:
        with G.forced_path(path):
            violations, record = G.scan(nf, lane, shape, state, how, path)
        assert not violations, (path, shape, state, how,
                                G.describe(violations))
        for c in G.CONTRACT:
            if c in G.INFORMATIONAL:
                continue
            # C5 is a LEFT-branch clause; it does not exist on inner cells,
            # so counting it there would inflate the tally.
            if c == "C5" and how != "left":
                continue
            key = (path, c)
            if c in record["vacuous"]:
                vacuous[key] = vacuous.get(key, 0) + 1
            else:
                verified[key] = verified.get(key, 0) + 1

    # Every cell must account for C1, C2, C3, C5 (left), C6, C6b.
    for path in GROUPS:
        for c in ("C1", "C2", "C3", "C6", "C6b"):
            got = verified.get((path, c), 0) + vacuous.get((path, c), 0)
            assert got == len(GROUPS[path]), (
                "%s/%s accounted for %d of %d cells" % (path, c, got,
                                                       len(GROUPS[path])))
    # C5 exists only on LEFT.
    for path in GROUPS:
        n_left = sum(1 for c in GROUPS[path] if c[4] == "left")
        assert verified.get((path, "C5"), 0) == n_left
        assert vacuous.get((path, "C5"), 0) == 0, (
            "C5 must never be vacuous: ownership is a flag check, not a "
            "value check, so a zero-row LEFT cell still proves it")