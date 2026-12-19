# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""RB1 (S16): concurrent callers must be safe - no shared scratch, no abort.

Before the fix two threads shared one set of native scratch buffers and the
unlocked probe memos: cold start raised `ArgumentError` / a false
"backend unavailable", and a warm 8-thread sort reached a Rust panic in
`sort.rs` (with `panic = "abort"` the whole interpreter died, exit 127).
Every test here checks values against an independent NumPy/pandas oracle;
the cold-start one runs in a child process so a regression is reported as a
failed subprocess instead of killing the test run.
"""

import os
import subprocess
import sys
import threading
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_SRC = Path(__file__).resolve().parents[2] / "src"


def _nc():
    from Drivers.CPU._lib import native_cpu
    return native_cpu


def _hash_oracle(keys, probe):
    pos = np.searchsorted(keys, probe)
    hit = (pos < keys.size) & (keys[np.clip(pos, 0, max(keys.size - 1, 0))] == probe)
    return np.where(hit, pos, -1).astype(np.int32)


_COLD_CHILD = r"""
import sys, threading
import numpy as np
sys.path.insert(0, %(src)r)
from Drivers.CPU._lib import native_cpu as nc

NT, ROUNDS = 8, 6
barrier = threading.Barrier(NT)
fails = []

def worker(seed):
    rng = np.random.default_rng(seed)
    try:
        barrier.wait(timeout=120)
        for _ in range(ROUNDS):
            m = int(rng.integers(1, 30000))
            keys = np.unique(rng.integers(0, 1 << 30, m)).astype(np.int32)
            q = rng.integers(0, 1 << 30, 2000).astype(np.int32)
            q[:500] = keys[rng.integers(0, keys.size, 500)]
            got = nc.hash_positions(keys, q)
            pos = np.searchsorted(keys, q)
            hit = (pos < keys.size) & (keys[np.clip(pos, 0, keys.size - 1)] == q)
            assert np.array_equal(got, np.where(hit, pos, -1).astype(np.int32)), "hash"
            k = rng.integers(0, 1000, m).astype(np.int32)
            step, _ = nc.sort_perm_step(k, False)
            assert np.array_equal(step, np.argsort(k, kind="stable")), "sort"
            u, inv, _ = nc.unique_inverse(k)
            wu, wi = np.unique(k, return_inverse=True)
            assert np.array_equal(u, wu) and np.array_equal(inv, wi), "unique"
    except BaseException as e:
        fails.append((seed, type(e).__name__, str(e)[:200]))

ts = [threading.Thread(target=worker, args=(42 + i,)) for i in range(NT)]
[t.start() for t in ts]
[t.join() for t in ts]
assert not fails, fails
assert nc._lib_gen == 1, "native_cpu initialized %%r times" %% (nc._lib_gen,)
sys.stdout.write("OK")
""" % {"src": str(_SRC)}


@pytest.mark.fast
def test_cold_start_first_native_calls_from_eight_threads():
    """Every thread's FIRST call races: one init path, all results exact."""
    env = dict(os.environ)
    env.pop("NUMFAST_NATIVE_DISABLE", None)
    done = subprocess.run([sys.executable, "-c", _COLD_CHILD], env=env,
                          capture_output=True, text=True)
    assert done.returncode == 0, (
        "cold child died (exit %r); stderr tail: %s"
        % (done.returncode, (done.stderr or "")[-600:]))
    assert done.stdout.strip() == "OK", done.stdout


@pytest.mark.fast
def test_warm_mixed_native_calls_from_threads_are_isolated():
    """Shared-scratch race: 8 threads mix sort/hash/unique of many sizes.

    Each thread checks its own oracle, keeps its last sort permutation alive,
    and after join no two threads' results may share memory (they would if
    the scratch cache were still shared) and no input may be mutated.
    """
    nc = _nc()
    if not nc.available():
        pytest.skip("native backend not loaded here")
    fails = []
    last = {}
    barrier = threading.Barrier(8)

    def worker(seed):
        rng = np.random.default_rng(seed)
        try:
            barrier.wait(timeout=120)
            for i in range(6):
                n = int(rng.integers(1, 60_000))
                k = rng.integers(-40, 40, n).astype(np.int32)
                ksnap = k.copy()
                step, _ = nc.sort_perm_step(k, False)
                assert np.array_equal(step, np.argsort(k, kind="stable"))
                assert np.array_equal(k, ksnap), "sort mutated its input"
                keys = np.unique(rng.integers(0, 1 << 30, n)).astype(np.int32)
                q = rng.integers(0, 1 << 30, 1000).astype(np.int32)
                got = nc.hash_positions(keys, q)
                assert np.array_equal(got, _hash_oracle(keys, q))
                ki = rng.integers(-100, 100, n).astype(np.int64)
                u, inv, _ = nc.unique_inverse(ki)
                wu, wi = np.unique(ki, return_inverse=True)
                assert np.array_equal(u, wu) and np.array_equal(inv, wi)
                last[seed] = step
        except BaseException as e:  # noqa: BLE001
            fails.append((seed, type(e).__name__, str(e)[:300]))

    ts = [threading.Thread(target=worker, args=(7 + i,)) for i in range(8)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert not fails, fails
    seeds = sorted(last)
    for a in range(len(seeds)):
        for b in range(a + 1, len(seeds)):
            assert not np.shares_memory(last[seeds[a]], last[seeds[b]]), (
                "two threads got views of one scratch buffer")


@pytest.mark.fast
def test_native_sort_step_is_owned_not_a_cache_view():
    """Same dtype AND size: the next call reuses the very same scratch entry.

    A larger second sort would allocate a new entry and could never touch the
    first result, so it proves nothing; equal size is what makes a returned
    view observable as corruption. Held results from two concurrent
    same-size sorts must also be distinct memory.
    """
    nc = _nc()
    if not nc.available():
        pytest.skip("native backend not loaded here")
    rng = np.random.default_rng(1)
    n = 50_000
    k1 = rng.integers(-9, 9, n).astype(np.int32)
    first, _ = nc.sort_perm_step(k1, False)
    snap = first.copy()
    k2 = rng.integers(-9, 9, n).astype(np.int32)  # same dtype and size
    nc.sort_perm_step(k2, False)
    assert np.array_equal(first, snap), "a later sort rewrote an earlier result"
    nc.sort_perm_step(k2, True)
    assert np.array_equal(first, snap), "a descending pass rewrote it"

    barrier = threading.Barrier(2)
    held = {}

    def worker(seed):
        k = np.random.default_rng(seed).integers(-9, 9, n).astype(np.int32)
        barrier.wait(timeout=120)
        held[seed] = nc.sort_perm_step(k, False)[0]

    ts = [threading.Thread(target=worker, args=(5 + i,)) for i in range(2)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert sorted(held) == [5, 6]
    assert not np.shares_memory(held[5], held[6]), (
        "two concurrent same-size sorts returned views of one buffer")


@pytest.mark.fast
def test_refused_native_call_leaves_state_usable():
    """A named error must not poison the shared memos or scratch."""
    nc = _nc()
    if not nc.available():
        pytest.skip("native backend not loaded here")
    with pytest.raises(RuntimeError):
        nc.hash_positions(np.zeros(4, np.int32), np.zeros(4, np.int64))
    k = np.arange(1000, dtype=np.int32)
    assert np.array_equal(nc.hash_positions(k, k), k)
    assert np.array_equal(nc.sort_perm_step(k, False)[0], k)


@pytest.mark.fast
def test_public_chains_in_parallel_threads_match_oracles():
    """Four independent public chains at once, each against pandas."""
    import numfast as nf
    app = nf.app()
    fails = []
    barrier = threading.Barrier(4)

    def group_sort(seed):
        rng = np.random.default_rng(seed)
        for _ in range(2):
            n = int(rng.integers(2000, 8000))
            df = pd.DataFrame({
                "k": rng.integers(0, 97, n).astype(np.int32),
                "v": rng.integers(-50, 50, n).astype(np.int32)})
            snap = df.copy()
            got = (nf.from_pandas(df).query()
                   .derive("z", app.c("v") * 2)
                   .group("k", {"z": ("sum", "count")})
                   .sort("z.sum", "k", desc=True)
                   .compile()).to_pandas().reset_index(drop=True)
            want = (df.assign(z=df["v"] * 2)
                    .groupby("k", as_index=False)["z"].agg(["sum", "count"])
                    .sort_values(["sum", "k"], ascending=False)
                    .rename(columns={"sum": "z.sum", "count": "z.count"})
                    .reset_index(drop=True))
            np.testing.assert_allclose(
                got["z.sum"].to_numpy(dtype=np.float64),
                want["z.sum"].to_numpy(dtype=np.float64), rtol=0, atol=0)
            assert np.array_equal(got["k"].to_numpy(), want["k"].to_numpy())
            assert np.array_equal(got["z.count"].to_numpy(),
                                  want["z.count"].to_numpy())
            pd.testing.assert_frame_equal(df, snap)

    def filter_sort(seed):
        rng = np.random.default_rng(seed)
        for _ in range(2):
            n = int(rng.integers(1000, 5000))
            df = pd.DataFrame({
                "id": np.arange(n, dtype=np.int64),
                "x": rng.normal(size=n),
                "y": rng.integers(0, 500, n).astype(np.int64)})
            got = (nf.from_pandas(df).query()
                   .filter(app.c("x") > 0)
                   .derive("z", app.c("y") * 2)
                   .sort("z", "id")
                   .compile()).to_pandas().reset_index(drop=True)
            want = (df[df["x"] > 0].assign(z=lambda d: d["y"] * 2)
                    .sort_values(["z", "id"], kind="stable")
                    .reset_index(drop=True))
            assert np.array_equal(got["id"].to_numpy(), want["id"].to_numpy())
            assert np.array_equal(got["z"].to_numpy(), want["z"].to_numpy())

    def text_group(seed):
        rng = np.random.default_rng(seed)
        words = np.array(["alpha", "beta", "gamma", "delta", "omega"])
        for _ in range(2):
            n = int(rng.integers(500, 3000))
            df = pd.DataFrame({
                "s": words[rng.integers(0, words.size, n)],
                "v": rng.integers(0, 100, n).astype(np.int64)})
            got = (nf.from_pandas(df).query()
                   .group("s", {"v": ("sum", "count")})
                   .sort("s").compile()).to_pandas().reset_index(drop=True)
            want = (df.groupby("s", as_index=False)["v"].agg(["sum", "count"])
                    .rename(columns={"sum": "v.sum", "count": "v.count"})
                    .sort_values("s").reset_index(drop=True))
            assert np.array_equal(got["s"].to_numpy(), want["s"].to_numpy())
            assert np.array_equal(got["v.sum"].to_numpy(),
                                  want["v.sum"].to_numpy())
            assert np.array_equal(got["v.count"].to_numpy(),
                                  want["v.count"].to_numpy())

    def numpy_roundtrip(seed):
        rng = np.random.default_rng(seed)
        for _ in range(3):
            a = rng.normal(size=1000)
            s = nf.from_numpy(a)
            back = nf.to_numpy(s)
            np.testing.assert_allclose(back, a)
            mat = rng.normal(size=(100, 4))
            t = nf.from_numpy(mat)
            np.testing.assert_allclose(nf.to_numpy(t), mat)

    def wrap(fn, seed):
        try:
            barrier.wait(timeout=120)
            fn(seed)
        except BaseException as e:  # noqa: BLE001
            fails.append((fn.__name__, seed, type(e).__name__, str(e)[:300]))

    ts = [threading.Thread(target=wrap, args=(fn, 100 + i))
          for i, fn in enumerate((group_sort, filter_sort, text_group,
                                  numpy_roundtrip))]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert not fails, fails
