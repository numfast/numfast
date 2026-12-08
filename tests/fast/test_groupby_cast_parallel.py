# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""Parallel int64->int32 key cast in _native_mt (Q4 waiver gates).

Serial oracle runs in-process with NUMFAST_THREADS=1 (driver reads
the env per call). Parallel runs in a subprocess with
NUMFAST_THREADS=16 over 4M int64 keys (32 MB, exactly the pinned
threshold) with dense-range keys 0..999, so the dense lane and
its cast actually engage; the child also asserts the driver
diagnostic backend is native_mt16 and records zero copied
ascontiguousarray calls from _native_mt (the serial cast would
appear there exactly once per groupby). Cast-level wrap parity
(>2^31 values) is covered by q4_cast_sweep.py's array_equal
asserts; at groupby level out-of-range keys take the fallback
path (dense gate rejects), pinned by the last test here.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import numfast as nf

SRC = Path(__file__).resolve().parents[2] / "src"
APP_BUILDER = Path(__file__).resolve().parents[2].parent / "app-builder"

CHILD = r"""
import inspect, json, time
import numpy as np, pandas as pd, numfast as nf
orig = np.ascontiguousarray
copied = []
def wrapped(a, dtype=None, **kw):
    t0 = time.perf_counter()
    out = orig(a, dtype=dtype, **kw) if dtype is not None else orig(a, **kw)
    if isinstance(a, np.ndarray) and not np.shares_memory(out, a):
        fr = inspect.currentframe().f_back
        copied.append({"caller": fr.f_code.co_name, "line": fr.f_lineno,
                       "ms": (time.perf_counter() - t0) * 1000})
    return out
np.ascontiguousarray = wrapped
rng = np.random.default_rng(42)
n = 4_000_000
df = pd.DataFrame({"k": rng.integers(0, 1000, n).astype(np.int64),
                   "v": rng.integers(0, 100, n).astype(np.int64)})
ch = nf.from_pandas(df).query().group("k", {"v": ("sum", "count")})
diag = ch.group_diagnostic or {}
r = ch.compile()
k = np.asarray(nf.to_numpy(r.column("k")))
s = np.asarray(nf.to_numpy(r.column("v.sum")))
c = np.asarray(nf.to_numpy(r.column("v.count")))
o = np.argsort(k)
print(json.dumps({"k": k[o].astype(int).tolist(), "s": s[o].astype(int).tolist(),
                  "c": c[o].astype(int).tolist(), "copied": copied,
                  "backend": diag.get("backend"), "threads": diag.get("threads"),
                  "strategy": diag.get("strategy")}))
"""


def _serial_group(df):
    old = os.environ.get("NUMFAST_THREADS")
    os.environ["NUMFAST_THREADS"] = "1"
    try:
        r = (nf.from_pandas(df).query()
             .group("k", {"v": ("sum", "count")}).compile())
        k = np.asarray(nf.to_numpy(r.column("k")))
        s = np.asarray(nf.to_numpy(r.column("v.sum")))
        c = np.asarray(nf.to_numpy(r.column("v.count")))
        o = np.argsort(k)
        return k[o], s[o], c[o]
    finally:
        if old is None:
            os.environ.pop("NUMFAST_THREADS", None)
        else:
            os.environ["NUMFAST_THREADS"] = old


def _frame(n=4_000_000):
    rng = np.random.default_rng(42)
    return pd.DataFrame({
        "k": rng.integers(0, 1000, n).astype(np.int64),
        "v": rng.integers(0, 100, n).astype(np.int64),
    })


def test_parallel_cast_matches_serial_and_engages():
    df = _frame()
    exp_k, exp_s, exp_c = _serial_group(df)
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(SRC), str(APP_BUILDER)])
    env["NUMFAST_THREADS"] = "16"
    # The child must exercise the native parallel lane even when the
    # parent suite runs with native disabled (reference mode): the
    # comparison then also covers native-vs-reference parity.
    env.pop("NUMFAST_NATIVE_DISABLE", None)
    proc = subprocess.run([sys.executable, "-c", CHILD], capture_output=True,
                          text=True, env=env, timeout=600)
    assert proc.returncode == 0, proc.stderr[-2000:]
    got = json.loads(proc.stdout.strip().splitlines()[-1])
    assert got["k"] == list(exp_k.astype(int))
    assert got["s"] == list(exp_s.astype(int))
    assert got["c"] == list(exp_c.astype(int))
    # Activation proof: dense native lane ran, and no serial cast copy
    # from _native_mt occurred (the serial cast would appear exactly
    # there, once per groupby).
    assert got["backend"] == "native"
    assert got["threads"] == 16
    assert got["strategy"] == "dense_by_code"
    assert [c for c in got["copied"] if c["caller"] == "_native_mt"] == []


def test_groupby_parity_small_cases():
    # n=0, n=1, two groups, NULL measure values: parity vs pandas
    # (serial path; cast threshold not met, semantics must not drift).
    cases = [
        pd.DataFrame({"k": np.array([], dtype=np.int64),
                      "v": np.array([], dtype=np.int64)}),
        pd.DataFrame({"k": np.array([7], dtype=np.int64),
                      "v": np.array([42], dtype=np.int64)}),
        pd.DataFrame({"k": np.array([1, 2, 1, 2], dtype=np.int64),
                      "v": np.array([10, 20, 30, 40], dtype=np.int64)}),
    ]
    null_v = pd.DataFrame({"k": np.array([1, 1, 2], dtype=np.int64),
                           "v": pd.array([10, None, 5], dtype="Int64")})
    cases.append(null_v)
    for df in cases:
        exp = (df.groupby("k", sort=True)["v"].agg(["sum", "count"])
               .reset_index())
        r = (nf.from_pandas(df).query()
             .group("k", {"v": ("sum", "count")}).compile())
        keys = np.asarray(nf.to_numpy(r.column("k")))
        sums = np.asarray(nf.to_numpy(r.column("v.sum")))
        counts = np.asarray(nf.to_numpy(r.column("v.count")))
        assert list(keys.astype(int)) == list(exp["k"].astype(int))
        assert np.array_equal(sums.astype(np.int64), exp["sum"].to_numpy())
        assert np.array_equal(counts, exp["count"].to_numpy())


def test_out_of_int32_range_keys_fallback_semantics():
    df = pd.DataFrame({
        "k": np.array([2**31 + 5, 5, -(2**31) - 7, 5], dtype=np.int64),
        "v": np.array([1, 2, 3, 4], dtype=np.int64),
    })
    result = (nf.from_pandas(df).query()
              .group("k", {"v": ("sum", "count")}).compile())
    keys = np.asarray(nf.to_numpy(result.column("k")))
    sums = np.asarray(nf.to_numpy(result.column("v.sum")))
    exp = df.groupby("k", sort=True)["v"].agg(["sum", "count"]).reset_index()
    assert list(keys.astype(int)) == list(exp["k"].astype(int))
    assert np.array_equal(sums, exp["sum"].to_numpy())
    assert len(result.column("v.count")) == len(exp)
