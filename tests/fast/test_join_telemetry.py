# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""nf.join telemetry: ms["build"] is the real build time, e2e includes it."""
import numpy as np

import numfast as nf


def _join(n=200_000, seed=42):
    rng = np.random.default_rng(seed)
    right = np.arange(n, dtype=np.int32)
    left = rng.integers(0, n, n).astype(np.int32)
    return nf.join(nf.from_numpy(left), nf.from_numpy(np.arange(n, dtype=np.int32)),
                   nf.from_numpy(right), nf.from_numpy(np.arange(n, dtype=np.int32)),
                   how="left")


def test_ms_build_is_measured_and_e2e_includes_it():
    res = _join()
    ms = res["ms"]
    assert ms["build"] > 0.0, ms
    assert ms["e2e"] >= ms["build"], ms
    fused = ms.get("fused", 0.0)
    assert ms["e2e"] >= ms["build"] + fused * 0.5, ms


def test_ms_build_inner_lane():
    rng = np.random.default_rng(42)
    n = 200_000
    res = nf.join(nf.from_numpy(rng.integers(0, n, n).astype(np.int32)),
                  nf.from_numpy(np.arange(n, dtype=np.int32)),
                  nf.from_numpy(np.arange(n, dtype=np.int32)),
                  nf.from_numpy(np.arange(n, dtype=np.int32)), how="inner")
    assert res["ms"]["build"] > 0.0
    assert res["ms"]["e2e"] >= res["ms"]["build"]


def test_int64_lane_e2e_is_not_just_build():
    n = 200_000
    keys = np.arange(n, dtype=np.int64)
    res = nf.join(nf.from_numpy(keys), nf.from_numpy(np.arange(n, dtype=np.int32)),
                  nf.from_numpy(keys), nf.from_numpy(np.arange(n, dtype=np.int32)),
                  how="left")
    ms = res["ms"]
    assert ms["build"] > 0.0, ms
    # e2e is the wall of the whole call: it must exceed build alone
    # (the probe/gather/own work is real on the i64 lane too).
    assert ms["e2e"] > ms["build"], ms


def test_empty_input_ms_shape_is_uniform():
    res = nf.join(nf.from_numpy(np.zeros(0, dtype=np.int32)),
                  nf.from_numpy(np.zeros(0, dtype=np.int32)),
                  nf.from_numpy(np.zeros(0, dtype=np.int32)),
                  nf.from_numpy(np.zeros(0, dtype=np.int32)), how="left")
    assert res["ms"]["build"] == 0.0
    assert res["ms"]["e2e"] >= 0.0
