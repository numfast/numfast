# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""Execution planner: full-path cost, locality and honest unknowns.

The planner is a decision helper, not a scheduler: these tests pin the
decisions the measured S19/S20 costs imply (a GPU device bring-up is 2.1 s
and must amortize; data that already sits in a backend is not moved for a
kernel-only win) and that an unmeasured cost is reported, never invented.
"""

import json
import statistics
from pathlib import Path

import pytest

from numfast._lib import capabilities as caps
from numfast._lib import exec_plan

#: Checkout root: recorded benchmark artifacts live under benchmarks/.
ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.fast
def test_cpu_is_chosen_for_host_data():
    p = exec_plan.plan("group", rows=1_000_000, location="host")
    assert p["backend"] == "cpu"
    assert any(s["stage"] == "compute" for s in p["stages"])


@pytest.mark.fast
def test_gpu_init_is_not_amortized_by_one_small_call():
    p = exec_plan.plan("reduce", rows=1000, location="host")
    assert p["backend"] == "cpu", p
    gpu = p["alternatives"].get("webgpu")
    assert gpu is None or gpu["estimate_ms"] > 0


@pytest.mark.fast
def test_gpu_wins_when_data_is_already_there_and_init_is_paid():
    p = exec_plan.plan("group", rows=1_000_000, location="webgpu",
                       warm={"webgpu"})
    assert p["backend"] == "webgpu", p
    assert not any(s["stage"] == "backend_init" for s in p["stages"])
    # Moving the data back to the CPU was never measured: it is reported as
    # unknown, not assumed free.
    assert p["alternatives"]["cpu"]["unknowns"]


@pytest.mark.fast
def test_unsupported_backend_is_never_a_candidate():
    p = exec_plan.plan("rolling", rows=1_000_000, location="host")
    assert "webgpu" not in p["alternatives"]
    assert caps.status("rolling", "webgpu") == "UNSUPPORTED"


@pytest.mark.fast
def test_unknown_cost_is_reported_not_invented():
    p = exec_plan.plan("group", rows=1_000_000, location="host")
    assert "webgpu" in p["alternatives"]
    assert p["alternatives"]["webgpu"]["unknowns"], p


@pytest.mark.fast
def test_unknown_operation_is_refused():
    with pytest.raises(KeyError):
        exec_plan.plan("no_such_op", rows=1)


@pytest.mark.fast
def test_capability_registry_is_complete_for_every_contract_op():
    for op in ("csv_ingest", "group", "sort", "join", "rolling", "shift",
               "reduce"):
        entry = caps.operation(op)
        assert set(entry["backends"]) == {"cpu", "wasm", "worker", "webgpu"}
        for backend, b in entry["backends"].items():
            assert b["status"] in ("SUPPORTED", "PARTIAL", "UNSUPPORTED",
                                   "NOT_VERIFIED")
            if b["status"] in ("PARTIAL", "UNSUPPORTED"):
                assert b["limits"], f"{op}/{backend} needs a documented limit"
        assert caps.describe(op)


@pytest.mark.fast
def test_recorded_costs_match_their_artifact():
    """A cost constant that names an artifact must equal the recorded value.

    The registry feeds the planner, so a stale or rounded number is a wrong
    decision input, not a cosmetic drift. Every cost entry with "artifact"
    is resolved against the benchmark JSON it cites, and the cited field is
    also checked to be the median it claims to be.
    """
    if not Path(caps.__file__).resolve().is_relative_to(ROOT):
        pytest.skip("capability registry is the installed copy, not this "
                    "checkout's: no benchmark artifacts to compare against")
    pinned = 0
    for op, entry in caps.OPS.items():
        for backend, cap in entry["backends"].items():
            cost = cap.get("cost_ms") or {}
            art = cost.get("artifact")
            if art is None:
                continue
            pinned += 1
            path = ROOT / art["path"]
            assert path.is_file(), f"{op}/{backend}: missing artifact {art['path']}"
            data = json.loads(path.read_text(encoding="utf-8"))
            node = data["queries"][art["query"]]
            value = node[art["field"]]
            assert round(value, 1) == cost[art["key"]], (
                f"{op}/{backend} {art['key']}={cost[art['key']]} but "
                f"{art['path']} {art['query']}.{art['field']}={value}")
            if art.get("repeats"):
                median = statistics.median(node[art["repeats"]])
                assert median == pytest.approx(value), (
                    f"{art['path']} {art['query']}.{art['field']} is not the "
                    f"median of {art['repeats']}")
    assert pinned, "no cost constant carries artifact provenance"
