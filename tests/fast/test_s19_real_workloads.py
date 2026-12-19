# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""S19 real-workload smoke tests (fast; the large benchmarks stay out of CI).

The workloads themselves live in ``benchmarks/s19_real_workloads`` and are
orchestrated by ``run_all.py``. These fast tests keep the correctness spine in
normal CI:

  tabular  a 100k-row H2O-shaped table through CSV -> NumFast -> the five
           groupby questions, checked against pandas;
  wigner   the direct Fock-basis oracle against analytic states, then the
           real WGSL kernel at grid 17 against that oracle (skipped inside
           the check, not here, when no tensor backend exists);
  filter   the Wigner environment-skip filter accepts only a missing wgpu or
           adapter and never masks a real backend/compile error.
"""
import importlib.util
import sys
from pathlib import Path

import pytest

BENCH = Path(__file__).resolve().parents[2] / "benchmarks" / "s19_real_workloads"


def _load(name):
    if str(BENCH) not in sys.path:
        sys.path.insert(0, str(BENCH))
    spec = importlib.util.spec_from_file_location(f"s19_{name}", BENCH / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.fast
def test_s19_tabular_pipeline_matches_pandas():
    res = _load("check").check_tabular()
    assert res["ok"], res["problems"]


@pytest.mark.fast
def test_s19_wigner_oracle_and_kernel():
    res = _load("check").check_wigner(grid=17)
    assert res["ok"], res["problems"]


@pytest.mark.fast
def test_s19_wigner_skip_filter_is_narrow():
    check = _load("check")
    # environment limits: skipped, not failed
    assert check.is_environment_limit(ImportError("No module named 'wgpu'"))
    assert check.is_environment_limit(RuntimeError("No suitable GPU adapter found"))
    # real errors: must NEVER be masked as an environment skip
    assert not check.is_environment_limit(
        AssertionError("tensor backend is numpy, not webgpu"))
    assert not check.is_environment_limit(
        RuntimeError("shader compile failed: backend pipeline error"))
    assert not check.is_environment_limit(
        ValueError("buffer binding 3 exceeds max binding size"))
