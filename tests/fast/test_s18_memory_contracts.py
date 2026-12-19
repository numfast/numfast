# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""S18 memory-engineering contracts, pinned after the Guardian review.

Each test names the finding it closes:

  F1  `nf_where_i32` defines ``t == out`` (in-place) and refuses any other
      overlap instead of forming aliasing Rust slices (UB);
  F2  the all-ones lane initialises under ONE module-level lock, cold and
      concurrently;
  F3  the grow-only all-ones lane reuses only up to a byte cap and allocates
      per call above it (no unbounded retained peak);
  F4  explicit ``backend='cpu'`` reports the GPU state as UNCHECKED
      (``gpu_eligible=None``, ``coverage.ok=None``), never False/True;
  F5  `Series._valid_view` is read-only, and never freezes the array the
      caller passed in;
  F6  `dict_encode_arrow` codes are always a writable int32 array.

The measurements behind F3 live in ``benchmarks/s18_memory`` (README).
"""
import os
import threading
from pathlib import Path

import numpy as np
import pytest

APP_DIR = str(Path(__file__).resolve().parents[2])
SEED = 42


@pytest.fixture(scope="module")
def kernel():
    from builder import MAIN

    return MAIN["build"](APP_DIR)


def _general_globals(kernel):
    """Module globals of the live ``Relational/Join/_lib/general.py``."""
    return kernel.alias["join_general"].__globals__


def _cpu_globals(kernel):
    """Module globals of ``_lib/cpu``, reached without importing it."""
    return kernel.alias["cpu_execute"].__globals__[
        "_cpu_execute_impl"].__globals__


def _native_globals(kernel):
    """Module globals of the ``native_cpu`` instance the driver really uses."""
    return _cpu_globals(kernel)["_native_compare"].__globals__


# ---------------------------------------------------------------- F1

@pytest.mark.fast
def test_where_i32_in_place_alias_matches_out_of_place(kernel):
    """``t is out`` is a defined in-place select, not aliasing UB."""
    ng = _general_globals(kernel)
    where = ng["where_i32"]
    rng = np.random.default_rng(SEED)
    for n in (0, 1, 7, 4096, 100_003):
        mask = rng.integers(0, 2, n).astype(np.uint8)
        t = rng.integers(-10 ** 6, 10 ** 6, n).astype(np.int32)
        f = rng.integers(-10 ** 6, 10 ** 6, n).astype(np.int32)
        want = where(mask, t.copy(), f)
        dest = t.copy()
        got = where(mask, dest, f, out=dest)
        assert n == 0 or np.shares_memory(got, dest), n
        assert np.array_equal(got, want), n
        # The same call through the real kernel's ffi, with the mask
        # all-true and all-false (the two ends of the pick).
        for m in (np.ones(n, np.uint8), np.zeros(n, np.uint8)):
            want = where(m, t.copy(), f)
            dest = t.copy()
            where(m, dest, f, out=dest)
            assert np.array_equal(dest, want), n


# ---------------------------------------------------------------- F2

def _cold_concurrent(globals_, fn_name, n, threads=8, rounds=25):
    fn = globals_[fn_name]
    old = globals_["_ONES_U8"]
    try:
        for _ in range(rounds):
            globals_["_ONES_U8"] = None
            barrier = threading.Barrier(threads)
            results = [None] * threads
            errors = []

            def work(i):
                try:
                    barrier.wait()
                    results[i] = fn(n)
                except BaseException as e:  # noqa: BLE001 -- reported below
                    errors.append(e)

            ts = [threading.Thread(target=work, args=(i,))
                  for i in range(threads)]
            for t in ts:
                t.start()
            for t in ts:
                t.join()
            assert not errors, errors
            buf = globals_["_ONES_U8"]
            assert buf is not None and buf.size >= n
            # Every thread must have seen the ONE final buffer: with a racy
            # lazily-created lock, two threads can allocate two buffers and
            # one of them is silently dropped from the global.
            assert all(np.shares_memory(r, buf) for r in results)
            assert all(int(r[0]) == 1 and int(r[-1]) == 1 for r in results)
    finally:
        globals_["_ONES_U8"] = old


@pytest.mark.fast
def test_ones_cold_concurrent_init_general_join(kernel):
    _cold_concurrent(_general_globals(kernel), "_ones", 1 << 18)


@pytest.mark.fast
def test_ones_cold_concurrent_init_cpu_driver(kernel):
    _cold_concurrent(_native_globals(kernel), "_ones_u8", 1 << 18)


# ---------------------------------------------------------------- F3

def _bounded_reuse(globals_, fn_name):
    fn = globals_[fn_name]
    cap = int(globals_["_ONES_REUSE_MAX"])
    old = globals_["_ONES_U8"]
    try:
        globals_["_ONES_U8"] = None
        small = fn(1024)
        buf = globals_["_ONES_U8"]
        assert buf is not None and np.shares_memory(small, buf)
        assert buf.flags.writeable is False
        # At the cap: still retained and reused.
        at = fn(cap)
        assert np.shares_memory(at, globals_["_ONES_U8"])
        buf = globals_["_ONES_U8"]
        # Above the cap: a fresh read-only lane per call, never retained.
        big = fn(cap + 1)
        assert big.size == cap + 1 and big.flags.writeable is False
        assert globals_["_ONES_U8"] is buf
        assert not np.shares_memory(big, buf)
        big2 = fn(cap + 1)
        assert not np.shares_memory(big, big2)
    finally:
        globals_["_ONES_U8"] = old


@pytest.mark.fast
def test_ones_reuse_is_byte_capped_general_join(kernel):
    _bounded_reuse(_general_globals(kernel), "_ones")


@pytest.mark.fast
def test_ones_reuse_is_byte_capped_cpu_driver(kernel):
    _bounded_reuse(_native_globals(kernel), "_ones_u8")


# ---------------------------------------------------------------- F4

@pytest.mark.fast
def test_explicit_cpu_reports_unchecked_gpu_state(kernel):
    a = kernel.alias
    jobs = [a["ir_series"]("s", [1, 2, 3, 4]),
            a["ir_map"]("m", "s", "mul", 2),
            a["ir_reduce"]("r", "m", "sum")]
    g = a["compile"](jobs)
    calls = []
    real = a["select_backend"]
    a["select_backend"] = lambda *args, **kw: (
        calls.append(1), real(*args, **kw))[1]
    try:
        res = a["evaluate"](g, "cpu", 4)
    finally:
        a["select_backend"] = real
    assert calls == [], "explicit cpu must not probe the GPU"
    info = res["execution_info"]
    assert info["actual"] == "cpu"
    # None is "not checked"; False/True would claim an answer never asked.
    assert info["gpu_eligible"] is None, info
    assert info["coverage"]["ok"] is None, info
    assert info["coverage"]["status"] == "unchecked", info
    txt = a["explain"](g, info)
    assert "GPU eligible=not-probed" in txt, txt
    assert "GPU eligible=None" not in txt, txt
    # auto still takes the full decision, with a boolean answer.
    auto = a["evaluate"](g, "auto", 4)
    assert isinstance(auto["execution_info"]["gpu_eligible"], bool)
    assert isinstance(auto["execution_info"]["coverage"]["ok"], bool)


# ---------------------------------------------------------------- F5

@pytest.mark.fast
def test_valid_view_is_read_only_and_never_freezes_the_input(kernel):
    import numfast as nf

    user_mask = np.array([True, False, True, True])
    s = nf.from_numpy(np.array([1, 2, 3, 4], dtype=np.int32),
                      validity=user_mask)
    v = s._valid_view()
    assert v is not None and v.flags.writeable is False
    with pytest.raises(ValueError):
        v[0] = False
    # The view's flag is the view's: neither the caller's array nor the
    # Series' own storage may be frozen by handing out a read-only view.
    assert user_mask.flags.writeable is True
    assert s._validity.flags.writeable is True
    user_mask[0] = False  # still writable
    # The public property keeps its copy contract (independent + writable).
    pub = s.validity
    assert pub is not v and pub.flags.writeable is True
    pub[0] = True
    assert bool(s._valid_view()[0]) is False


# ---------------------------------------------------------------- F6

@pytest.mark.fast
def test_dict_encode_arrow_codes_are_writable(kernel):
    pa = pytest.importorskip("pyarrow")
    a = kernel.alias
    rng = np.random.default_rng(SEED)
    with_nulls = pa.array(rng.choice(["a", "bb", "ccc", None], 10_000)
                          .astype(object))
    no_nulls = pa.array(rng.choice(["a", "bb", "ccc"], 10_000).astype(object))
    cases = [("sorted", with_nulls), ("sorted", no_nulls),
             ("first_seen", with_nulls), ("first_seen", no_nulls),
             ("sorted", pa.array([None] * 10))]
    for order, arr in cases:
        enc = a["dict_encode_arrow"](arr, order=order)
        codes = np.asarray(enc["codes"])
        assert codes.dtype == np.int32
        assert codes.flags.writeable, (order, arr.null_count)
        before = int(codes[0]) if codes.size else 0
        codes[0] = before  # a write must not raise
    # The parallel lane (fresh np.empty) obeys the same contract.
    old = os.environ.get("NUMFAST_THREADS")
    os.environ["NUMFAST_THREADS"] = "16"
    try:
        vals = pa.array(rng.choice(["a", "bb", "ccc"], 1_000_000)
                        .astype(object))
        enc = a["dict_encode_arrow"](vals)
        assert np.asarray(enc["codes"]).flags.writeable
    finally:
        if old is None:
            os.environ.pop("NUMFAST_THREADS", None)
        else:
            os.environ["NUMFAST_THREADS"] = old
