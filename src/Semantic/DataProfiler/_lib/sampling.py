# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""Bias-aware sampling for profiling.

A profiler that only looks at the first N rows is blind exactly where data
is ordered: a time series, a sorted id column or an append-only log has all
its structure outside the head. Two deterministic schemes are provided:

``stratified_indices(n, k, seed)``
    Split ``[0, n)`` into ``k`` equal blocks and take one random position per
    block. Every region of the row space is represented, whatever the order,
    and the result is unbiased for any per-row statistic. Used for in-memory
    or mmap-able columns where arbitrary rows can be gathered.

``Reservoir(k, seed)``
    Algorithm R over a stream: every row has equal probability of being
    kept, without knowing ``n`` in advance. Used for the bounded quantile
    state when the data arrives in blocks (streaming).

Both are seeded (default 42) so a profile is reproducible. The caller gets
the indices (or rows) it drew, so the provenance can record exactly which
rows were seen.
"""

import zlib

import numpy as np

DEFAULT_SEED = 42


def _rng(seed, stream=0):
    # One generator per (seed, stream): independent draws without sharing
    # mutable global state between columns.
    return np.random.default_rng(np.array([int(seed) & 0xFFFFFFFF,
                                          int(stream) & 0xFFFFFFFF],
                                         dtype=np.uint32))


def stratified_indices(n, k, seed=DEFAULT_SEED, stream=0):
    """k stratified positions over [0, n), sorted, without replacement.

    Deterministic for the same (n, k, seed, stream). Returns all indices in
    order when n <= k.
    """
    n = int(n)
    k = int(k)
    if k <= 0:
        return np.empty(0, dtype=np.int64)
    if n <= k:
        return np.arange(n, dtype=np.int64)
    rng = _rng(seed, stream)
    edges = (np.arange(k + 1, dtype=np.int64) * n) // k
    lo = edges[:-1]
    hi = np.maximum(edges[1:], lo + 1)
    take = lo + (rng.random(k) * (hi - lo)).astype(np.int64)
    take = np.minimum(take, n - 1)
    # Blocks are disjoint, so positions are already unique and increasing.
    return take.astype(np.int64)


class Reservoir:
    """Algorithm R: uniform sample of at most ``k`` rows from a stream."""

    def __init__(self, k, seed=DEFAULT_SEED, stream=0):
        self.k = int(k)
        self.seen = 0
        self._rng = _rng(seed, stream)
        self._buf = {}
        self._idx = np.empty(0, dtype=np.int64)

    def add(self, rows, indices=None):
        """Add a batch of rows (any indexable) to the reservoir."""
        rows = list(rows) if not isinstance(rows, np.ndarray) else rows
        m = len(rows)
        if m == 0:
            return
        start = self.seen
        self.seen += m
        if len(self._idx) < self.k:
            room = self.k - len(self._idx)
            head = np.arange(min(room, m), dtype=np.int64)
            base = len(self._idx)
            for j, i in enumerate(head):
                # Slots continue after the ones already filled: a second
                # batch must never overwrite the first batch's sample.
                self._buf[base + int(j)] = rows[int(i)]
            self._idx = np.concatenate([self._idx, start + head])
            off = len(head)
        else:
            off = 0
        # For each remaining arriving row j (global position t), accept it
        # with probability k/t and replace a uniform slot.
        t = np.arange(start + off, self.seen, dtype=np.int64)
        if t.size == 0:
            return
        draw = self._rng.random(t.size)
        accept = draw * (t + 1) < self.k
        for pos, ok in zip(range(off, m), accept):
            if not ok:
                continue
            slot = int(self._rng.integers(0, self.k))
            self._buf[slot] = rows[int(pos)]
            self._idx[slot] = start + int(pos)

    def values(self):
        """Kept rows, in slot order (uniform, unordered by construction)."""
        return [self._buf[i] for i in range(len(self._idx))]

    def indices(self):
        return np.array(sorted(int(i) for i in self._idx), dtype=np.int64)

    def __len__(self):
        return len(self._idx)


def stable_hash_bytes(values):
    """uint64 hash of an arbitrary numpy array, deterministic across runs."""
    a = np.ascontiguousarray(values)
    raw = a.tobytes()
    h = zlib.crc32(raw)
    return np.uint64(h)


def spread_gather(values, k, seed=DEFAULT_SEED, stream=0):
    """(sampled values, indices) via stratified sampling."""
    idx = stratified_indices(len(values), k, seed=seed, stream=stream)
    return values[idx], idx


__all__ = ["DEFAULT_SEED", "stratified_indices", "Reservoir",
           "spread_gather", "stable_hash_bytes"]
