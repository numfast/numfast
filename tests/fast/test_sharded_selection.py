# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""Sharded build selection in the main join path (stage 1).

The sharded lane is chosen only for large tables, >= 2 threads, a binary
that exports the symbol, and T dividing cap; every other case (and any
failure) runs the serial build. These tests pin the decision function;
end-to-end parity is in the dev-env stress artifacts.
"""
import importlib.util
import os
from pathlib import Path

_LIB = (Path(__file__).resolve().parents[2] / "src" / "Relational" / "Join"
        / "_lib" / "native.py")
_spec = importlib.util.spec_from_file_location("_nf_join_native_test", _LIB)
JN = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(JN)


class _FakeLib:
    def __init__(self, has_symbol):
        if has_symbol:
            self.nf_join_build_sharded = lambda *a: 0


def _with_threads(t, fn, opt_in=True):
    old = os.environ.get("NUMFAST_THREADS")
    old_o = os.environ.get("NUMFAST_SHARDED_BUILD")
    os.environ["NUMFAST_THREADS"] = str(t)
    if opt_in:
        os.environ["NUMFAST_SHARDED_BUILD"] = "1"
    else:
        os.environ.pop("NUMFAST_SHARDED_BUILD", None)
    try:
        return fn()
    finally:
        for k, v in (("NUMFAST_THREADS", old), ("NUMFAST_SHARDED_BUILD", old_o)):
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def test_plan_engages_for_large_tables_at_t16():
    lib = _FakeLib(True)
    assert _with_threads(16, lambda: JN._sharded_plan(2_000_000, 2 ** 22, lib)) == 16


def test_plan_serial_for_small_tables_t1_and_missing_symbol():
    lib = _FakeLib(True)
    assert _with_threads(16, lambda: JN._sharded_plan(500_000, 2 ** 20, lib)) == 0
    assert _with_threads(1, lambda: JN._sharded_plan(2_000_000, 2 ** 22, lib)) == 0
    assert _with_threads(16, lambda: JN._sharded_plan(2_000_000, 2 ** 22, _FakeLib(False))) == 0


def test_plan_serial_when_t_does_not_divide_cap():
    lib = _FakeLib(True)
    # cap=2 with T=16: the documented JOIN_GEOM case must never engage.
    assert _with_threads(16, lambda: JN._sharded_plan(2_000_000, 2, lib)) == 0


def test_default_path_is_serial_without_env():
    lib = _FakeLib(True)
    old = os.environ.pop("NUMFAST_THREADS", None)
    old_o = os.environ.pop("NUMFAST_SHARDED_BUILD", None)
    try:
        assert JN._sharded_plan(10_000_000, 2 ** 25, lib) == 0
        # threads alone never activate the experimental lane
        os.environ["NUMFAST_THREADS"] = "16"
        assert JN._sharded_plan(10_000_000, 2 ** 25, lib) == 0
    finally:
        os.environ.pop("NUMFAST_THREADS", None)
        for k, v in (("NUMFAST_THREADS", old), ("NUMFAST_SHARDED_BUILD", old_o)):
            if v is not None:
                os.environ[k] = v
