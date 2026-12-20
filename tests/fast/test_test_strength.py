# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""Test-strength check: do the conformance vectors catch deliberate breaks?

Two directions, both required for the mechanism to mean anything:

  implementation mutants  break the engine on purpose through the kernel
                          alias seam (descending flipped, shift off by one,
                          rolling window changed, reduce op changed) and
                          require the matching contract's cases to FAIL;
  negative controls       break the EXPECTED values instead (NULL placed
                          first, tied rows reordered, a group row dropped)
                          and require the same cases to FAIL - this proves
                          the vectors are sensitive to NULL order and
                          stability, which a value-level mutant cannot show.

A mutation score is not a correctness guarantee: what is proven here is
only that these specific breaks are detected. Missed mutations are
reported, not hidden.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

import numfast as nf
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT / "contracts" / "conformance"))

import run_python  # noqa: E402


def _family_doc(contract: str) -> dict:
    doc = json.loads((ROOT / "contracts" / "conformance" / "vectors"
                      / "families.json").read_text(encoding="utf-8"))
    doc["families"] = [f for f in doc["families"] if f["contract"] == contract]
    assert doc["families"], contract
    return doc


def _run(tmp_path, doc) -> dict:
    p = tmp_path / "vectors.json"
    p.write_text(json.dumps(doc), encoding="utf-8")
    entries = run_python.run_all(p)
    return {e["case"]: e["status"] for e in entries}


@pytest.mark.fast
@pytest.mark.parametrize("contract,alias,wrapper", [
    ("tabular.sort", "ir_sort",
     lambda real: lambda out, *keys, descending=False: real(
         out, *keys, descending=not descending)),
    ("series.shift", "ir_shift",
     lambda real: lambda out, inp, periods: real(out, inp, periods + 1)),
    ("series.rolling", "ir_rolling_agg",
     lambda real: lambda out, inp, agg, window, min_periods=None, partition=None:
     real(out, inp, agg, window + 1, min_periods, partition)),
    # Validity propagation: min_periods forced to 1 makes the leading window
    # rows valid where the contract says NULL.
    ("series.rolling", "ir_rolling_agg",
     lambda real: lambda out, inp, agg, window, min_periods=None, partition=None:
     real(out, inp, agg, window, 1, partition)),
    ("numeric.reduce_sum", "ir_reduce",
     lambda real: lambda out, inp, op="sum", skipna=False, ddof=0:
     real(out, inp, "count" if op == "sum" else op, skipna, ddof)),
    # Mean answered as sum: this was MISSED by the vector set until
    # reduce-mean-int32 was added (contracts/MUTATION_RECORD.md, M7).
    ("numeric.reduce_sum", "ir_reduce",
     lambda real: lambda out, inp, op="sum", skipna=False, ddof=0:
     real(out, inp, "sum" if op == "mean" else op, skipna, ddof)),
    # Overflow: an int64 sum is accumulated through an int32 lane first, so
    # values above 2^31 wrap instead of staying exact.
    ("numeric.reduce_sum", "ir_reduce",
     lambda real: lambda out, inp, op="sum", skipna=False, ddof=0: real(
         out, nf.get_kernel().alias["ir_cast"]("__mutant_narrow", inp, "int32")
         if op == "sum" else inp, op, skipna, ddof)),
])
def test_implementation_mutant_is_detected(tmp_path, monkeypatch,
                                          contract, alias, wrapper):
    kernel = nf.get_kernel()
    real = kernel.alias[alias]
    monkeypatch.setitem(kernel.alias, alias, wrapper(real))
    statuses = _run(tmp_path, _family_doc(contract))
    caught = [case for case, st in statuses.items() if st == "FAIL"]
    assert caught, (f"mutant of {alias} was NOT detected by {contract}: "
                    f"{statuses}")


@pytest.mark.fast
def test_null_order_negative_control(tmp_path):
    """If the vector said 'NULL first', the engine's NULL-last answer must
    be reported as a failure - the case really checks NULL placement."""
    doc = _family_doc("tabular.sort")
    fam = doc["families"][0]
    target = [c for c in fam["cases"] if c["id"] == "sort-float-null-desc"][0]
    k = target["expect"]["columns"]["k"]
    values = k["values"]
    nulls = [v for v in values if v is None]
    rest = [v for v in values if v is not None]
    assert nulls and rest, "the case must contain NULLs and values"
    k["values"] = nulls + rest
    k["validity"] = [False] * len(nulls) + [True] * len(rest)
    statuses = _run(tmp_path, doc)
    assert statuses["sort-float-null-desc"] == "FAIL", (
        f"the vector still passes with NULL placed first: it does not check "
        f"NULL order ({statuses})")


@pytest.mark.fast
def test_stability_negative_control(tmp_path):
    """Reversing the tied rows in the expected answer must be caught."""
    doc = _family_doc("tabular.sort")
    fam = doc["families"][0]
    target = [c for c in fam["cases"] if c["id"] == "sort-stable-ties"][0]
    i_col = target["expect"]["columns"]["i"]
    i_col["values"] = list(reversed(i_col["values"]))
    statuses = _run(tmp_path, doc)
    assert statuses["sort-stable-ties"] == "FAIL", statuses


@pytest.mark.fast
def test_group_row_drop_negative_control(tmp_path):
    """Dropping one expected group row must be caught."""
    doc = _family_doc("tabular.group")
    fam = doc["families"][0]
    target = [c for c in fam["cases"] if c["id"] == "group-int64-all-aggs-with-null"][0]
    target["expect"]["columns"]["v.sum"]["values"].pop()
    statuses = _run(tmp_path, doc)
    assert statuses["group-int64-all-aggs-with-null"] == "FAIL", statuses


@pytest.mark.fast
def test_contract_weakening_is_caught():
    """The independent contract audit rejects a weakened contract."""
    sys.path.insert(0, str(ROOT / "contracts"))
    import audit
    audit.self_check()  # raises SystemExit when the audit cannot detect it
