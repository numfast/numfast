# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""Chunked parallel dictionary encode: bitwise parity with the serial path.

The parallel lane in Storage/Dictionary is gated by NUMFAST_THREADS and
input size, so each case is encoded twice: threads=1 (the proven serial
path) and threads=16 (the parallel lane), and the envelopes are
compared bitwise (codes, dictionary values, validity, metadata). NULL
rows, low and high cardinality, and the below-threshold path are covered.
"""
import os
from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest

APP_DIR = str(Path(__file__).resolve().parents[2])
SEED = 42


@pytest.fixture(scope="module")
def kernel():
    from builder import MAIN

    return MAIN["build"](APP_DIR)


def _encode(kernel, values, threads, validity=None):
    old = os.environ.get("NUMFAST_THREADS")
    os.environ["NUMFAST_THREADS"] = str(threads)
    try:
        return kernel.alias["dict_encode_arrow"](
            values, validity=validity, materialize_values=True)
    finally:
        if old is None:
            os.environ.pop("NUMFAST_THREADS", None)
        else:
            os.environ["NUMFAST_THREADS"] = old


def _assert_same(serial, parallel):
    assert np.array_equal(np.asarray(serial["codes"]), np.asarray(parallel["codes"]))
    assert list(serial["values"]) == list(parallel["values"])
    assert serial["metadata"] == parallel["metadata"]
    sv, pv = serial["validity"], parallel["validity"]
    assert (sv is None and pv is None) or np.array_equal(np.asarray(sv), np.asarray(pv))


@pytest.mark.fast
def test_parallel_matches_serial_low_cardinality(kernel):
    rng = np.random.default_rng(SEED)
    n = 2_000_000
    values = pa.array(rng.choice(["a", "bb", "ccc", "dddd"], n).astype(object))
    _assert_same(_encode(kernel, values, 1), _encode(kernel, values, 16))


@pytest.mark.fast
def test_parallel_matches_serial_high_cardinality(kernel):
    rng = np.random.default_rng(SEED)
    n = 2_000_000
    values = pa.array([f"v{i}" for i in rng.integers(0, 50_000, n)])
    _assert_same(_encode(kernel, values, 1), _encode(kernel, values, 16))


@pytest.mark.fast
def test_parallel_matches_serial_with_nulls(kernel):
    rng = np.random.default_rng(SEED)
    n = 2_000_000
    raw = rng.choice(["x", "yy", "zzz", None], n).astype(object)
    values = pa.array(raw)
    _assert_same(_encode(kernel, values, 1), _encode(kernel, values, 16))


@pytest.mark.fast
def test_parallel_matches_serial_explicit_validity(kernel):
    rng = np.random.default_rng(SEED)
    n = 2_000_000
    values = pa.array(rng.choice(["p", "q", "r"], n).astype(object))
    validity = np.where(rng.random(n) < 0.2, False, True)
    _assert_same(_encode(kernel, values, 1, validity=validity),
                 _encode(kernel, values, 16, validity=validity))


@pytest.mark.fast
def test_high_distinct_falls_back_to_serial_gate(kernel):
    # Above the sampled-distinct cap the serial path must run even at t=16:
    # the envelope must equal the t=1 envelope exactly (same path).
    rng = np.random.default_rng(SEED)
    n = 1_100_000
    values = pa.array([f"u{i}" for i in rng.integers(0, 900_000, n)])
    _assert_same(_encode(kernel, values, 1), _encode(kernel, values, 16))


@pytest.mark.fast
def test_below_size_threshold_serial(kernel):
    rng = np.random.default_rng(SEED)
    values = pa.array(rng.choice(["k", "l"], 100_000).astype(object))
    _assert_same(_encode(kernel, values, 1), _encode(kernel, values, 16))

@pytest.mark.fast
def test_parallel_matches_serial_contiguous_null_runs(kernel):
    # A fully-NULL chunk (continuous null run >= chunk length) used to
    # crash the merge (empty chunk dictionary); positions at start,
    # middle and end plus an all-NULL column must match t=1 bitwise.
    n = 1_000_000
    for where in ("start", "middle", "end"):
        raw = np.array(["x"] * n, dtype=object)
        run = n // 8 + 1
        lo = {"start": 0, "middle": n // 2, "end": n - run}[where]
        raw[lo:lo + run] = None
        values = pa.array(raw)
        _assert_same(_encode(kernel, values, 1), _encode(kernel, values, 16))
    all_null = pa.array(np.array([None] * n, dtype=object))
    _assert_same(_encode(kernel, all_null, 1), _encode(kernel, all_null, 16))


@pytest.mark.fast
def test_from_arrow_with_contiguous_null_run(kernel):
    import numfast as nf
    n = 1_000_000
    raw = np.array(["y"] * n, dtype=object)
    raw[: n // 8 + 1] = None
    col = pa.array(raw)
    old = os.environ.get("NUMFAST_THREADS")
    os.environ["NUMFAST_THREADS"] = "16"
    try:
        series = nf.from_arrow(pa.table({"c": col})).column("c")
        got = np.asarray(series.to_numpy(), dtype=object)
    finally:
        if old is None:
            os.environ.pop("NUMFAST_THREADS", None)
        else:
            os.environ["NUMFAST_THREADS"] = old
    exp = raw
    assert [None if g is None or (isinstance(g, float) and g != g) else g for g in got] ==         [None if e is None else e for e in exp]

