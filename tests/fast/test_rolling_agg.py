# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""ir_rolling_agg proof through the CPU driver (WINDOW_CONTRACT.md).

Oracle is written here from the contract (skip NULLs, min_periods counts valid
observations, mean divides by that count, NaN propagates window-locally).

The Window production path is the native Rust kernels: these tests pin
NUMFAST_NATIVE_DLL to the freshly built DLL (the committed package copy
predates the rolling FFI) and assert the chain
IR -> CPU Driver -> native_cpu -> ctypes -> DLL -> Rust kernel.
"""
import math
import os
import time
from pathlib import Path

import numpy as np
import pytest

from _native_rolling import fresh_native_dll  # noqa: F401 (pytest fixture)

APP_DIR = str(Path(__file__).resolve().parents[2])

R_SUM, R_MEAN, R_MIN, R_MAX, R_STDDEV = 0, 1, 2, 3, 4


@pytest.fixture(scope="module", autouse=True)
def _fresh_dll(fresh_native_dll):
    return fresh_native_dll


@pytest.fixture(scope="module")
def kernel():
    from builder import MAIN

    return MAIN["build"](APP_DIR)


def _bufs(a, jobs):
    s = time.perf_counter()
    graph = a["optimize"](a["compile"](jobs))
    t_compile = (time.perf_counter() - s) * 1000
    s = time.perf_counter()
    bufs = a["cpu_execute"](graph["nodes"])
    t_exec = (time.perf_counter() - s) * 1000
    print(f"\nstages ms: compile+optimize={t_compile:.3f} execute={t_exec:.3f}")
    return bufs


def _run(a, values, dtype, w, code, mp=None, validity=None):
    series = (a["ir_series"]("s", values, dtype) if validity is None
              else a["ir_series"]("s", values, dtype, validity))
    node = (a["ir_rolling_agg"]("r", "s", code, w) if mp is None
            else a["ir_rolling_agg"]("r", "s", code, w, min_periods=mp))
    bufs = _bufs(a, [series, node])
    val = bufs.get("r#validity")
    return np.asarray(bufs["r"]), (None if val is None
                                  else np.asarray(val, dtype=bool))


def _oracle(values, w, mp, valid, kind):
    """Contract oracle: per row, over the valid observations of the window."""
    mp = w if mp is None else mp
    out = []
    for i in range(len(values)):
        lo = max(0, i - w + 1)
        obs = [values[j] for j in range(lo, i + 1) if valid[j]]
        if len(obs) < mp:
            out.append((None, False))
            continue
        if kind == "sum":
            out.append((sum(int(v) for v in obs), True))
        elif kind == "mean":
            out.append((sum(int(v) for v in obs) / len(obs), True))
        elif kind == "min":
            if any(isinstance(v, float) and math.isnan(v) for v in obs):
                out.append((float("nan"), True))
            else:
                out.append((min(obs), True))
        elif kind == "max":
            if any(isinstance(v, float) and math.isnan(v) for v in obs):
                out.append((float("nan"), True))
            else:
                out.append((max(obs), True))
    return out


def _assert_matches(got, val, exp):
    for i, (want, present) in enumerate(exp):
        got_present = True if val is None else bool(val[i])
        assert got_present == present, (i, got_present, present)
        if not present:
            assert got[i] == 0, (i, got[i])  # absent rows: data lane fill 0
        elif isinstance(want, float) and math.isnan(want):
            assert math.isnan(float(got[i])), (i, got[i])
        else:
            assert float(got[i]) == float(want), (i, got[i], want)


# --- integer sum -------------------------------------------------------------

@pytest.mark.fast
def test_int_sum_guarded_full_windows(kernel):
    a = kernel.alias
    vals = [3, -1, 7, 2, -5, 4]
    got, val = _run(a, vals, "int32", 3, R_SUM)
    _assert_matches(got, val, _oracle(vals, 3, None, [True] * 6, "sum"))
    assert got.dtype == np.int64  # int32 input -> int64 sum lane


@pytest.mark.fast
def test_int_sum_min_periods_counts_valid_observations(kernel):
    a = kernel.alias
    vals = [5, 6, 7, 8, 9]
    valid = [1, 0, 1, 1, 0]
    for mp in (1, 2, 3):
        got, val = _run(a, vals, "int64", 3, R_SUM, mp=mp, validity=valid)
        _assert_matches(got, val, _oracle(vals, 3, mp, [bool(v) for v in valid], "sum"))


@pytest.mark.fast
def test_int_sum_exact_above_2_53(kernel):
    a = kernel.alias
    vals = [2 ** 53, 1, 5]
    got, _ = _run(a, vals, "int64", 2, R_SUM)
    assert int(got[1]) == 2 ** 53 + 1  # v1 returns 2**53 here


@pytest.mark.fast
def test_int_sum_guard_failure_uses_exact_path(kernel):
    # sum|x| > INT64_MAX (guard fails), but the window sum is representable:
    # an int64 prefix WOULD overflow at row 1, the exact path must not.
    a = kernel.alias
    m = 2 ** 63 - 1
    vals = [m, 1, -1]
    got, _ = _run(a, vals, "int64", 3, R_SUM)
    assert int(got[2]) == m


@pytest.mark.fast
def test_int_sum_overflow_is_loud(kernel):
    a = kernel.alias
    m = 2 ** 63 - 1
    with pytest.raises(ValueError, match=r"row 1.*window 2"):
        _run(a, [m, m], "int64", 2, R_SUM)


@pytest.mark.fast
def test_int_sum_int64_min_guard_does_not_overflow(kernel):
    a = kernel.alias
    mn = -(2 ** 63)
    got, _ = _run(a, [mn, 1, 2], "int64", 2, R_SUM)
    assert int(got[1]) == mn + 1
    assert int(got[2]) == 3


# --- integer mean ------------------------------------------------------------

@pytest.mark.fast
def test_mean_divides_by_valid_count_not_window(kernel):
    a = kernel.alias
    vals = [1, 2, 4, 8]
    valid = [1, 1, 0, 1]
    got, val = _run(a, vals, "int64", 3, R_MEAN, mp=1, validity=valid)
    # row 3: observations [2, 8] -> 5.0, NOT (2+8)/3
    assert float(got[3]) == 5.0
    _assert_matches(got, val, _oracle(vals, 3, 1, [bool(v) for v in valid], "mean"))


@pytest.mark.fast
def test_mean_uses_exact_division_above_2_53(kernel):
    a = kernel.alias
    vals = [2 ** 53 + 2, 1]
    got, _ = _run(a, vals, "int64", 2, R_MEAN)
    exp = (2 ** 53 + 3) / 2
    assert float(got[1]) == exp


# --- min / max ---------------------------------------------------------------

@pytest.mark.fast
def test_minmax_int_full_and_partial(kernel):
    a = kernel.alias
    vals = [4, -2, 9, 1, 5]
    for code, kind in ((R_MIN, "min"), (R_MAX, "max")):
        got, val = _run(a, vals, "int64", 3, code)
        _assert_matches(got, val, _oracle(vals, 3, None, [True] * 5, kind))


@pytest.mark.fast
def test_minmax_skips_null_and_keeps_dtype(kernel):
    a = kernel.alias
    vals = [3, 99, 1, 7]
    valid = [1, 0, 1, 1]
    got, val = _run(a, vals, "int32", 3, R_MIN, mp=1, validity=valid)
    _assert_matches(got, val, _oracle(vals, 3, 1, [bool(v) for v in valid], "min"))
    assert got.dtype == np.int32


@pytest.mark.fast
def test_minmax_float_nan_is_window_local(kernel):
    a = kernel.alias
    vals = [1.0, float("nan"), 2.0, 3.0, float("inf")]
    for code, kind in ((R_MIN, "min"), (R_MAX, "max")):
        got, val = _run(a, vals, "float64", 2, code)
        _assert_matches(got, val, _oracle(vals, 2, None, [True] * 5, kind))
        assert math.isnan(float(got[1])) and math.isnan(float(got[2]))
        # a clean window after the NaN window is unaffected (window-local)
        assert float(got[3]) == (2.0 if kind == "min" else 3.0)
        # inf is an ordinary value for the ordering
        assert float(got[4]) == (3.0 if kind == "min" else math.inf)


@pytest.mark.fast
def test_minmax_null_and_nan_are_independent(kernel):
    # NULL is skipped; a VALID NaN is an observation that propagates only to
    # the windows that contain it. The two mechanisms never convert into
    # each other.
    a = kernel.alias
    vals = [5.0, float("nan"), 1.0, 7.0, 2.0]
    valid = [0, 1, 1, 1, 0]
    got_mn, val = _run(a, vals, "float64", 3, R_MIN, mp=1, validity=valid)
    got_mx, _ = _run(a, vals, "float64", 3, R_MAX, mp=1, validity=valid)
    # row0: no observation -> absent; rows 1-3: a valid NaN in the window;
    # row4: [1, 7, NULL] -> two valid, NaN-free observations
    assert val.tolist() == [False, True, True, True, True]
    for i in (1, 2, 3):
        assert math.isnan(float(got_mn[i])) and math.isnan(float(got_mx[i]))
    assert float(got_mn[4]) == 1.0 and float(got_mx[4]) == 7.0
    assert got_mn[0] == 0.0 and got_mx[0] == 0.0  # absent data lane


@pytest.mark.fast
def test_minmax_w_gt_n_and_empty(kernel):
    a = kernel.alias
    got, val = _run(a, [1, 2, 3], "int64", 10, R_MAX)
    assert val is not None and not val.any()
    assert list(got) == [0, 0, 0]
    got, val = _run(a, [], "int64", 3, R_MIN)
    assert got.size == 0 and val is None


# --- sidecar / refusal contract ----------------------------------------------

@pytest.mark.fast
def test_validity_sidecar_only_when_a_row_is_absent(kernel):
    a = kernel.alias
    # w=1: every row has a full window -> no sidecar
    _, val = _run(a, [1, 2, 3], "int64", 1, R_SUM)
    assert val is None
    # w=2, validity [1,1,0]: row0 k=1 (absent), row1 k=2 (present),
    # row2 k=1 (absent)
    got, val = _run(a, [1, 5, 3], "int64", 2, R_SUM, validity=[1, 1, 0])
    assert val is not None and val.tolist() == [False, True, False]
    assert int(got[1]) == 6 and got[0] == 0 and got[2] == 0


@pytest.mark.fast
def test_float_sum_and_stddev_run_natively(kernel):
    # Previously refused; now the native kernels own them and the driver
    # returns contract results (the full dtype matrix is in
    # test_rolling_native.py - this asserts the driver wiring).
    a = kernel.alias
    vals = [1.0, 2.0, 3.0, 4.0]
    got, val = _run(a, vals, "float32", 2, R_SUM, mp=1)
    assert got.dtype == np.float32 and val is None
    assert got.tolist() == [1.0, 3.0, 5.0, 7.0]
    got, val = _run(a, vals, "float64", 3, R_STDDEV, mp=1)
    assert got.dtype == np.float64 and val is None
    # ddof=0: [1]->0, [1,2]->0.5, [1,2,3] and [2,3,4]->sqrt(2/3)
    exp = [0.0, 0.5, math.sqrt(2.0 / 3.0), math.sqrt(2.0 / 3.0)]
    for i, want in enumerate(exp):
        assert abs(got[i] - want) <= 4 * np.spacing(want), (i, got[i], want)


@pytest.mark.fast
def test_missing_rolling_symbol_is_a_loud_capability_error(
        kernel, tmp_path, monkeypatch):
    """A REAL DLL without the rolling exports: loud error, no fallback.

    The working release DLL is copied and its export-name strings are
    renamed in place (same length, valid PE): the loaded binary genuinely
    has no nf_rolling_* exports, so this is not a monkeypatched attribute.
    """
    import ctypes

    from _native_rolling import load_native_cpu

    native_cpu = load_native_cpu()

    dll = Path(os.environ["NUMFAST_NATIVE_DLL"])
    data = dll.read_bytes()
    assert b"nf_rolling_sum_i32" in data
    patched = tmp_path / "numfast_native_no_rolling.dll"
    patched.write_bytes(data.replace(b"nf_rolling_", b"nf_rollinx_"))
    monkeypatch.setenv("NUMFAST_NATIVE_DLL", str(patched))
    lib = ctypes.CDLL(str(patched))  # the DLL itself loads fine
    with pytest.raises(AttributeError):
        lib.nf_rolling_sum_i32
    assert native_cpu.rolling_available() is False
    a = kernel.alias
    with pytest.raises(ValueError, match="native rolling capability is missing"):
        _run(a, [1, 2, 3], "int64", 2, R_SUM)
    # The production DLL still has it once the env is restored.
    monkeypatch.setenv("NUMFAST_NATIVE_DLL", str(dll))
    assert native_cpu.rolling_available() is True


@pytest.mark.fast
def test_bad_params_refused(kernel):
    a = kernel.alias
    with pytest.raises(ValueError, match="agg must be one of the int codes"):
        a["ir_rolling_agg"]("r", "s", 99, 2)
    with pytest.raises(ValueError, match="window must be int"):
        a["ir_rolling_agg"]("r", "s", R_SUM, 0)
    with pytest.raises(ValueError, match="window must be int"):
        a["ir_rolling_agg"]("r", "s", R_SUM, True)
    with pytest.raises(ValueError, match="min_periods"):
        a["ir_rolling_agg"]("r", "s", R_SUM, 3, min_periods=4)
    with pytest.raises(ValueError, match="min_periods"):
        a["ir_rolling_agg"]("r", "s", R_SUM, 3, min_periods=0)


@pytest.mark.fast
def test_bool_and_text_refused_by_the_driver(kernel):
    a = kernel.alias
    with pytest.raises(ValueError, match="int32/int64/float32/float64"):
        _run(a, [True, False], "bool", 2, R_SUM)
    # encode_pattern is a text-domain column at the IR level
    with pytest.raises(ValueError, match="TEXT column"):
        _bufs(a, [a["ir_encode_pattern"]("e", ["a1", "a2"], "a"),
                  a["ir_rolling_agg"]("r", "e", R_SUM, 2)])
