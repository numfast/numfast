# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""CPU driver: numpy-oracle, exact on small N (spec 06).

Hot paths (H2O 10M gate) are fully vectorized — no Python per-row loops:
- encode_pattern: Arrow bulk (starts_with/slice/ascii-predicates/cast);
  no-pyarrow fallback is pure-NumPy vectorized (codepoint matrix + Horner,
  same contract, no per-row Python loop at any N);
  strict digit-body validation; int32 overflow raises, never wraps; nullable.
- groupby/groupby_multi: Planner-chosen group_index strategy (sorted-run via
  vectorized probe, memory-gated dense direct, unique fallback), one grouping
  traversal, fused sum+count state.
- group_count_distinct: CPU-op (no IR): valid-mask compact + _sort_perm over
  (keys, values) + one vector scan (group bounds + distinct transitions);
  {key: nunique} dict, keys sorted, counts int64, #strategy="sorted_dedup".
- pack_keys: pack (bit), radix (mixed-radix), hash (tuple-hash reference).
Zero-copy: series/pack reuse buffers (asarray/astype(copy=False)); no
tolist/list()/object-array copies on hot paths.
Dtype mapping derived from Core.canonical_dtype (single source); errors use
Core.format_error contract (injected via kernel.alias, no private imports).
"""

import numpy as np

import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from _lib.carry import ColumnCarry as _ColumnCarry
from _lib.bitpack import BitPack as _BitPack
from _lib.bitpack import check_width as _check_width
from _lib.bitpack import pack_bits as _pack_bits
from _lib.bitpack import to_bool_array as _to_bool_array
from _lib.groupindex import bycode_estimate_bytes as _bycode_est
from _lib.groupindex import composite_tuple_index as _composite_tuple_index
from _lib.groupindex import dense_estimate_bytes as _dense_est
from _lib.groupindex import fused_dense_aggregate as _fused_dense_aggregate
from _lib.groupindex import group_index as _generic_group_index
from _lib.groupindex import range_probe as _range_probe
from _lib.groupindex import routed_aggregate as _routed_aggregate
from _lib.groupindex import MEM_BUDGET_BYTES as _MEM_BUDGET
from _lib.groupindex import sorted_fused_aggregate as _sorted_fused_aggregate
from _lib.native_cpu import abi_refusal as _native_abi_refusal
from _lib.native_cpu import available as _native_available
from _lib.native_cpu import bsearch_positions as _native_bsearch
from _lib.native_cpu import carry_build as _native_carry
from _lib.native_cpu import compare_scatter as _native_compare
from _lib.native_cpu import count_only as _native_count_only
from _lib.native_cpu import cumsum_scatter as _native_cumsum
from _lib.native_cpu import fused_available as _fused_available
from _lib.native_cpu import fused_sum_count as _native_fused1
from _lib.native_cpu import gather_take as _native_gather
from _lib.native_cpu import group_accum as _native_group_accum
from _lib.native_cpu import group_ids_sorted as _native_group_ids
from _lib.native_cpu import group_var as _native_group_var
from _lib.native_cpu import group_minmax_f32_to_f64 as _native_mm_f32_f64
from _lib.native_cpu import group_minmax_to_f64 as _native_mm_i64_f64
from _lib.native_cpu import group_run_count as _native_group_run_count
from _lib.native_cpu import cast_values as _native_cast
from _lib.native_cpu import i32_gate_ok as _i32_gate_ok
from _lib.native_cpu import kleene_valid as _native_kleene
from _lib.native_cpu import map_scatter as _native_map
from _lib.native_cpu import mask_and as _native_mask_and
from _lib.native_cpu import mask_not as _native_mask_not
from _lib.native_cpu import mask_or as _native_mask_or
from _lib.native_cpu import mask_u8_bits as _native_mask_bits
from _lib.native_cpu import mixed_sum_count as _native_mixed
from _lib.native_cpu import mixed_sum_only_count as _native_sumonly
from _lib.native_cpu import multi_sum_count as _native_fusedN
from _lib.native_cpu import owner_available as _owner_available
from _lib.native_cpu import owner_shard_into as _owner_shard
from _lib.native_cpu import pack_i32_direct as _native_pack
from _lib.native_cpu import pack_sum_count_f64 as _fused_f64
from _lib.native_cpu import pack_sum_count_i32 as _fused_i32
from _lib.native_cpu import reduce_scalar as _native_reduce
from _lib.native_cpu import resolve_on_worse as _resolve_on_worse
from _lib.native_cpu import rolling_agg as _native_rolling
from _lib.native_cpu import ewm_agg as _native_ewm
from _lib.native_cpu import rng_available as _rng_native_available
from _lib.native_cpu import rng_compat_runif_native as _rng_compat_runif_n
from _lib.native_cpu import rng_compat_sample_native as _rng_compat_sample_n
from _lib.native_cpu import rng_fill_f64_native as _rng_fill_f64_n
from _lib.native_cpu import rng_fill_i32_native as _rng_fill_i32_n
from _lib.native_cpu import rng_map_round_native as _rng_map_round_n
from _lib.native_cpu import rng_permutation_native as _rng_permutation_n
from _lib.native_cpu import rng_sample_native as _rng_sample_n
from _lib.native_cpu import select_scatter as _native_select
from _lib.native_cpu import shift_scatter as _native_shift
from _lib.native_cpu import shift_validity as _native_shift_validity
from _lib.native_cpu import sort_perm_step as _native_sort_step
from _lib.native_cpu import text_available as _text_available
from _lib.native_cpu import build_text_buffers as _native_build_text
from _lib.native_cpu import text_contains_buffers as _native_text_hit
from _lib.native_cpu import text_endswith_buffers as _native_text_tail
from _lib.native_cpu import text_equals_buffers as _native_text_eq
from _lib.native_cpu import text_length_buffers as _native_text_len
from _lib.native_cpu import text_startswith_buffers as _native_text_head
from _lib.native_cpu import unique_inverse as _native_unique_inv
from _lib.native_cpu import unique_sorted_required as _native_unique_sorted
from _lib.native_cpu import where_scatter as _native_where
from _lib.native_cpu import why as _native_why
from _lib.native_cpu import zero_invalid_scatter as _native_zero_invalid
from _lib.rng import compat_runif as _rng_compat_runif_fb
from _lib.rng import compat_sample as _rng_compat_sample_fb
from _lib.rng import fill_f64 as _rng_fill_f64_fb
from _lib.rng import fill_i32 as _rng_fill_i32_fb
from _lib.rng import map_round as _rng_map_round_fb
from _lib.rng import permutation as _rng_permutation_fb
from _lib.rng import sample_no_replace as _rng_sample_fb

# Host-level MT (ST Rust primitives stay single+reentrant; threads only here).
# NUMFAST_THREADS=1 default: current ST semantics verbatim. Ladder 1/2/4/8/12/16.
_MT_MAX = 64
_POOLS = {}
_POOLS_LOCK = threading.Lock()

# P2 (decoupled sum-only) dispatch: total dense state (counts + one sums
# lane per value column, 8B each) above fast-cache scale. Below it the
# counts RMW is L2-resident (~free) while P2 still pays its fixed
# streaming costs (SoA assembly + keys-only count pass) — measured:
# M=101 multi-lane regresses 2x, M=1M wins 14-21% (100M/16T exact).
# 1MB = L2 scale, generic over queries.
_P2_STATE_MIN = 1 << 20

# M7b native-lane gate. Measured on this host; the threshold is a
# crossover of the SAME work, not a behaviour fork -- below it the proven
# NumPy reference stays the owner, above it the fused DLL lane wins. Both
# sides are bit-identical, so a gate changes speed only, never a value.
#   unique_inverse  n >= 1e5. The 4-pass LSD radix has a fixed ~24 us floor
#       that np.unique beats while cardinality is small; at n >= 1e5 the
#       native lane is neutral-to-faster at EVERY cardinality measured
#       (1.08-2.54x, one 0.94x cell at n=2e5 card=2). The n=1e4..3e4 band is a
#       win for cardinality >= 64 (1.37-1.89x) and a loss for cardinality <= 8
#       (0.62-0.82x), and the driver has no cheap cardinality signal to split
#       it -- see the RISKS section of the audit.
# S8 removed the old cumsum float gate: with no NumPy cumsum lane left there
# is nothing to cross over to, so every lane is native at every n.
_UNIQUE_NATIVE_MIN = 100_000


def _native_cumsum_lane(a):
    """Fused inclusive scan (nf_cumsum_i32/f32/f64) -- the only cumsum compute.

    S8: NO NumPy fallback and no size gate (the old float gate compared the
    native lane against a NumPy lane, which no longer exists). int32 wraps
    mod 2**32 and float32/float64 accumulate sequentially in their own dtype.
    An unsupported dtype or an absent symbol raises a named RuntimeError.
    """
    return _native_cumsum(a)


def _refuse_stale_abi(op):
    """A FOUND but ABI-refused artefact is a NAMED error, never a mirror.

    `_AbiRefusal` exists so that a stale artefact cannot silently select a
    compatibility lane; a broad `except` around a native call would undo
    exactly that. The measured size gates stay untouched: they are speed
    choices on a healthy artefact, not stale-artifact fallbacks.
    """
    msg = _native_abi_refusal()
    if msg is not None:
        raise RuntimeError(f"CPU driver: {op} needs the native backend: {msg}")


def _native_unique_lane(keys):
    """M7b: fused radix unique+inverse (nf_unique_inverse_i32/i64) or None.

    Same contract as `np.unique(keys, return_inverse=True)`: uniq sorted
    ascending, `uniq[inv] == keys`, inv returned in the caller's int32 shape.
    Only entered at `keys.size >= _UNIQUE_NATIVE_MIN`; below that the 4-pass
    LSD radix loses to np.unique at small cardinality (measured 0.62-0.82x).
    None -> NumPy owns it (symbol absent or call failed); an ABI-refused
    artefact raises by name instead.
    """
    _refuse_stale_abi("unique_inverse")
    if keys.size < _UNIQUE_NATIVE_MIN:
        return None
    try:
        uk, inv, backend = _native_unique_inv(keys)
        if backend != "native":
            return None
        return uk, inv.astype(np.int32)
    except Exception:  # noqa: BLE001 -- fallback owns it
        if _native_abi_refusal() is not None:
            raise
        return None


def _p2_worth_it(ncols, m):
    """P2 dispatch on generic observables (lane count + dense domain)."""
    return ncols > 1 and (ncols + 1) * int(m) * 8 > _P2_STATE_MIN


# Q5-P1 (accepted): decouple MT private states from worker threads.
# Total private dense state (S states x (ncols+1) lanes x M x 8B) above
# L3 scale makes merge + cross-core traffic dominate: measured 100M/16T
# exact, Q5 shape (3 lanes, M=1M): S=16 -> 2307ms, S=12 -> 2132ms,
# S=10 -> 2095ms, S=8 -> 2042ms (-11.5%), S=6 -> 2084ms, S=4 wash,
# S<=2 worse (streaming cores starve), S=1 ST 1.8x worse (P2 control).
# Cap total private state at _MT_STATE_BUDGET (generic over lane counts
# + M, never queries): small-M shapes keep S=T (bit-identical slices),
# large-M shapes run fewer, larger slices on the same pool.
_MT_STATE_BUDGET = 256 << 20


def _mt_states(ncols, m, t, n):
    """Private-state count for _native_mt (see _MT_STATE_BUDGET)."""
    per = (int(ncols) + 1) * int(m) * 8
    s = int(t) if per <= 0 else max(1, min(int(t), _MT_STATE_BUDGET // per))
    return max(1, min(s, int(n)))


# Q5-P3 (accepted): owner-group shards for (2xi32 + 1xf) over large dense
# state. Measured 100M/16T exact, Q5 shape (M=1M): owner8 -> 1639ms
# (-30.7% vs 2367.7 baseline, beats 1901 target), owner4 -> 2137ms,
# owner2 -> 3427ms (replication + mispredicts dominate). 8 owners on a
# 16-lane pool: each scans all rows, writes disjoint group ranges of
# shared state (no privates, no merge, no atomics, no partition pass).
_OWNER_SHARDS = 8


def _owner_worth_it(cols, m):
    """Owner-group dispatch on generic observables (lane signature + M-class).

    Exactly 2 int32 + 1 float lanes over large dense state (same L2-scale
    split as _p2_worth_it): owner threads own disjoint group ranges.
    Small-M shapes keep S-states (replication pointless); other lane
    mixes keep their proven paths. Never query names, never cardinalities.
    """
    if len(cols) != 3 or int(m) <= 0:
        return False
    if (np.asarray(cols[0]).dtype != np.dtype(np.int32)
            or np.asarray(cols[1]).dtype != np.dtype(np.int32)
            or np.asarray(cols[2]).dtype.kind != "f"):
        return False
    return (len(cols) + 1) * int(m) * 8 > _P2_STATE_MIN


def _owner_mt(keys, cols, m, t, _bd):
    """Owner-group MT (Q5-P3): disjoint group ranges of shared dense state.

    S_owner threads (see _OWNER_SHARDS) each scan all rows (zero-copy
    views) and accumulate only owned groups: no private states, no merge,
    no atomics, no partition/materialization pass. Shared outputs are
    np.empty (each owner zeroes its own lanes exactly once in-kernel).
    i32 lanes hold GLOBAL totals: the shared bounds probe gates them
    (no rescan); overflow/range/backend failure -> None (S-states path
    owns the query, never wraps). Returns same shape as _native_mt with
    merge_ms=0.0. _bd reuses one concurrent bounds pass (same guard).
    """
    try:
        if not _owner_available():
            return None
        k = np.ascontiguousarray(keys, dtype=np.int32)
        a = np.ascontiguousarray(cols[0], dtype=np.int32)
        b = np.ascontiguousarray(cols[1], dtype=np.int32)
        c = np.ascontiguousarray(cols[2], dtype=np.float64)
        n = int(k.size)
        m = int(m)
        if n == 0 or m <= 0:
            return None
        _b0 = _bd[0] if _bd is not None and len(_bd) > 0 else None
        _b1 = _bd[1] if _bd is not None and len(_bd) > 1 else None
        if not _i32_gate_ok(a, n, _b=_b0) or not _i32_gate_ok(b, n, _b=_b1):
            return None
        so = max(1, min(int(t), _OWNER_SHARDS, n))
        s1 = np.empty(m, dtype=np.int32)
        s2 = np.empty(m, dtype=np.int32)
        s3 = np.empty(m, dtype=np.float64)
        cc = np.empty(m, dtype=np.int64)
        gb = np.linspace(0, m, so + 1).astype(np.int64)
        ex = _pool(t)
        t0 = time.perf_counter()
        futs = [ex.submit(_owner_shard, k, a, b, c,
                          int(gb[w]), int(gb[w + 1]), m,
                          s1, s2, s3, cc) for w in range(so)]
        oks = [f.result() for f in futs]
        agg_ms = (time.perf_counter() - t0) * 1000
        if not all(oks):
            return None
    except Exception:  # noqa: BLE001 -- S-states path owns it
        return None
    try:
        ukeys, counts, out, cms = None, None, [], 0.0
        for s_m in (s1, s2, s3):
            uk, c, s, cm = _native_compact(cc, s_m)
            if ukeys is None:
                ukeys, counts = uk, c
            cms += cm
            out.append(s)
        return ukeys, counts, out, agg_ms, cms, 0.0
    except Exception:  # noqa: BLE001
        return None


def _mt_threads():
    try:
        t = int(os.environ.get("NUMFAST_THREADS", "1"))
    except (TypeError, ValueError):
        return 1
    return max(1, min(_MT_MAX, t))


def _pool(t):
    p = _POOLS.get(t)
    if p is None:
        with _POOLS_LOCK:
            p = _POOLS.get(t)
            if p is None:
                p = ThreadPoolExecutor(max_workers=t)
                _POOLS[t] = p
    return p


def parallel_copy_impl(arr):
    """Snapshot copy of a C-contiguous array (Wave-1 slice 4).

    Always returns a fresh array (snapshot semantics unchanged); large
    buffers (>= 8 MB, measured break-even) are copied by the existing
    `_pool` into disjoint slices of one preallocated output, smaller
    ones serially. Non-contiguous input falls back to a numpy copy.
    Threads come from `_mt_threads()` (NUMFAST_THREADS, default 1);
    workers are capped at one per ~4 MB so small copies stay serial
    in effect even when many threads are configured.
    """
    a = np.asarray(arr)
    if a.size == 0 or not a.flags["C_CONTIGUOUS"]:
        return a.copy()
    if a.nbytes < 8_000_000:
        return a.copy()
    t = _mt_threads()
    if t <= 1:
        return a.copy()
    workers = min(t, max(1, a.nbytes // 4_000_000))
    if workers <= 1:
        return a.copy()
    flat = a.reshape(-1)
    out = np.empty_like(flat)
    n = flat.size

    def _work(i):
        lo = (i * n) // workers
        hi = ((i + 1) * n) // workers
        out[lo:hi] = flat[lo:hi]

    list(_pool(workers).map(_work, range(workers)))
    return out.reshape(a.shape)


_SENT = object()


def _mm_one(a):
    a = np.asarray(a)
    return int(a.min()), int(a.max())


def _probe_all(keys, vcols, t):
    """One concurrent bounds pass for the native path (MT win; ST identical).

    min/max per array are independent numpy reductions (GIL released on mass
    data); results bit-identical to the sequential scans. Returns
    (kbounds, vbounds): kbounds=(kmin,kmax) or None (probe failed -> proven
    chain, same as the old _dense_gate exception path); vbounds[i]=(mn,mx),
    None (non-int/empty col, skipped like before) or the whole list is None
    (a value probe failed -> int-exact guard fails, same as before)."""
    kas = np.asarray(keys)
    vas = [np.asarray(v) for v in vcols]
    need = [kas] + [v for v in vas
                    if v.dtype.kind in "iu" and v.size > 0]
    try:
        if len(need) > 1 and int(t) > 1:
            got = list(_pool(int(t)).map(_mm_one, need))
        else:
            got = [_mm_one(a) for a in need]
    except Exception:  # noqa: BLE001 -- same fallback as proven scans
        return None, None
    kb = got[0]
    vb, it = [], iter(got[1:])
    for v in vas:
        vb.append(next(it) if v.dtype.kind in "iu" and v.size > 0 else None)
    return kb, vb


def _exact_from(vcols, vb):
    """int-exact predicate on precomputed bounds (same math as _int_exact_ok)."""
    if vb is None:
        return False
    for v, b in zip(vcols, vb):
        v = np.asarray(v)
        if v.dtype.kind in "iu":
            if v.size == 0 or b is None:
                continue
            mn, mx = b
            if int(v.size) * max(abs(mn), abs(mx)) >= 2 ** 53:
                return False
    return True


def _intlane_ok(vcols, _vb=_SENT):
    """int-lane gate: every int col servable exactly without f64.

    int32 passing the i32 gate -> int32-direct lane; any other int with
    n*maxabs < 2**63-1 -> int64-direct lane (checked add: OverflowError
    falls back, never wraps). Bounds reuse the shared concurrent probe
    (_vb, same numbers); missing entries probe C-speed here (rare).
    Beyond int64 range -> False (proven chain owns it, as before).
    """
    for i, v in enumerate(vcols):
        v = np.asarray(v)
        if v.dtype.kind not in "iu" or v.size == 0:
            continue
        b = None
        if _vb is not _SENT and _vb is not None and i < len(_vb):
            b = _vb[i]
        if b is None:
            try:
                mn, mx = int(v.min()), int(v.max())
            except (ValueError, OverflowError):
                return False
        else:
            mn, mx = b
        if int(v.size) * max(abs(mn), abs(mx)) >= 2 ** 63 - 1:
            return False
    return True


def _dense_gate(keys, plan_groupby, naggs=1, _kb=_SENT):
    """Planner-owned dense_by_code gate (probe here, decide in Planner).

    Returns (dec, m_code, probe_ms) or (None, None, ms) when the gate does
    not apply (no Planner / Planner rejects dense). Never raises: any probe
    failure means 'fall through to the proven chain'.
    _kb=(kmin,kmax) reuses one concurrent probe pass (same numbers).
    """
    t0 = time.perf_counter()
    try:
        n = int(np.asarray(keys).size)
        if _kb is _SENT:
            kmin, kmax, r = _range_probe(keys)
        elif _kb is None:
            raise ValueError("shared probe failed")
        else:
            kmin, kmax = _kb
            r = kmax - kmin + 1
        est = _dense_est(r, n)
        m_code = int(kmax) + 1 if kmin >= 0 else None
        ki64 = np.asarray(keys).dtype == np.int64
        est_code = (_bycode_est(m_code, n, ki64)
                    if m_code is not None else None)
        try:
            dec = plan_groupby(n, False, span=r, est_dense_bytes=est,
                               budget_bytes=_MEM_BUDGET, kmin=kmin,
                               est_code_bytes=est_code, naggs=naggs)
        except TypeError:
            try:
                dec = plan_groupby(n, False, span=r, est_dense_bytes=est,
                                   budget_bytes=_MEM_BUDGET)
            except TypeError:
                dec = plan_groupby(n, False)
    except Exception:  # noqa: BLE001 -- gate failure = proven chain
        return None, None, (time.perf_counter() - t0) * 1000
    ms = (time.perf_counter() - t0) * 1000
    if not isinstance(dec, dict) or dec.get("strategy") != "dense_by_code":
        return None, None, ms
    if m_code is None:
        return None, None, ms
    return dec, int(m_code), ms


def _int_exact_ok(vcols, _vb=_SENT):
    """int cols via native f64 path stay exact iff totals < 2**53.

    All partial sums are then representable: each sequential f64 addition is
    exact. Beyond that the proven int64 bincount path owns the query.
    One abs/max scan per int col (C-speed, outside agg timing).
    _vb reuses one concurrent bounds pass (same predicate)."""
    if _vb is not _SENT:
        return _exact_from(vcols, _vb)
    for v in vcols:
        v = np.asarray(v)
        if v.dtype.kind in "iu":
            if v.size == 0:
                continue
            try:
                # No widening copy: min/max on the narrow dtype (C-speed),
                # abs() on Python ints (no INT_MIN wrap).
                mn, mx = int(v.min()), int(v.max())
            except (ValueError, OverflowError):
                return False
            if int(v.size) * max(abs(mn), abs(mx)) >= 2 ** 53:
                return False
    return True


def _native_compact(counts_m, sums_m):
    """ColumnCarry compact (native aggregate -> ColumnCarry -> explicit dict).

    counts_m/sums_m are dense M states; returns (ukeys, counts, sums) compact
    and carry_ms. _native_carry falls back to numpy when the DLL is absent,
    so semantics never depend on backend presence."""
    t0 = time.perf_counter()
    uk, c, s = _native_carry(np.ascontiguousarray(counts_m),
                             np.ascontiguousarray(sums_m))
    return uk, c, s, (time.perf_counter() - t0) * 1000


def _native_var_only(keys, m):
    """Dense var/std-only state: occupancy, no accumulator pass (S15 T2).

    A measure whose ops are a subset of {var, std} never reads sum, count or
    mean: the var kernel owns its exact moments and the group set comes from
    the KEY codes (nf_group_count_only), never from the measure. Returns
    (ukeys, counts, [], agg_ms, carry_ms) shaped like `_native_st`, with an
    empty sums list so the carry holds no sum lane. None = fallback owns it.
    """
    try:
        keys = np.ascontiguousarray(keys, dtype=np.int32)
        t0 = time.perf_counter()
        counts_m = _native_count_only(keys, m)
        agg_ms = (time.perf_counter() - t0) * 1000
    except Exception:  # noqa: BLE001 -- fallback must never raise
        return None
    try:
        t0 = time.perf_counter()
        uk, c, _ = _native_carry(counts_m, counts_m)
        carry_ms = (time.perf_counter() - t0) * 1000
    except Exception:  # noqa: BLE001
        return None
    return uk, c, [], agg_ms, carry_ms


def _native_st(keys, vcols, m, _vb=_SENT):
    """Single-thread native dense aggregate + per-column carry.

    keys: int32 resident codes 0<=k<m. Returns
    (ukeys, counts, sums_list, agg_ms, carry_ms) or None (fallback owns it).
    _vb reuses one concurrent bounds pass (same guard)."""
    try:
        keys = np.ascontiguousarray(keys, dtype=np.int32)
        cols = [np.ascontiguousarray(v) for v in vcols]
        _bd = None if _vb is _SENT else _vb
        if any(c.dtype.kind in "iu" for c in cols):
            # Int fast lane: zero-copy int kernels when gated; any lane
            # failure (gate/overflow/backend) -> legacy f64 path verbatim.
            t0 = time.perf_counter()
            _mx = None
            if _p2_worth_it(len(cols), m):
                # P2: decoupled counts + single sum-only pass over all
                # lanes (measured win on large-state multi-lane at 16T).
                # Small-state / single-col keeps the proven paths below.
                _mx = _native_sumonly(keys, cols, m, _bounds=_bd)
            if _mx is None:
                _mx = _native_mixed(keys, cols, m, _bounds=_bd)
            if _mx is not None:
                sums_list, counts_m = _mx
                agg_ms = (time.perf_counter() - t0) * 1000
                try:
                    ukeys, counts, out, cms = None, None, [], 0.0
                    for s_m in sums_list:
                        uk, c, s, cm = _native_compact(counts_m, s_m)
                        if ukeys is None:
                            ukeys, counts = uk, c
                        cms += cm
                        out.append(s)
                    return ukeys, counts, out, agg_ms, cms
                except Exception:  # noqa: BLE001
                    return None
        if not _int_exact_ok(cols, _vb):
            return None
        t0 = time.perf_counter()
        if len(cols) == 1:
            sums_dense, counts_m = _native_fused1(keys, cols[0], m)
            sums_list = [sums_dense]
        else:
            sums_list, counts_m = _native_fusedN(keys, cols, m)
        agg_ms = (time.perf_counter() - t0) * 1000
    except Exception:  # noqa: BLE001 -- fallback must never raise
        return None
    try:
        ukeys, counts, out, cms = None, None, [], 0.0
        for s_m in sums_list:
            uk, c, s, cm = _native_compact(counts_m, s_m)
            if ukeys is None:
                ukeys, counts = uk, c
            cms += cm
            out.append(s)
        return ukeys, counts, out, agg_ms, cms
    except Exception:  # noqa: BLE001
        return None


def _native_mt(keys, vcols, m, t, _vb=_SENT):
    """Host MT: contiguous row partition, worker-private native states.

    Each worker runs the ST native primitive on its slice (Rust never sees
    threads); merge is a deterministic sequential sum w=0..s-1, then one
    ColumnCarry. Private-state count S comes from _mt_states (decoupled
    from the thread pool: fewer, larger slices for large dense state).
    Returns same shape as _native_st + (merge_ms).
    _vb reuses one concurrent bounds pass (same guard)."""
    try:
        keys = np.ascontiguousarray(keys)
        cols = [np.ascontiguousarray(v) for v in vcols]
        _bd = None if _vb is _SENT else _vb
        _mix = any(c.dtype.kind in "iu" for c in cols)
        # P2: int-bearing multi-lane aggregates with large dense state
        # take the decoupled sum-only path first (small-state / single-col
        # keeps the proven one-pass / fused SoA paths — see _p2_worth_it).
        _mixMulti = _mix and _p2_worth_it(len(cols), m)
        if not _mix and not _int_exact_ok(cols, _vb):
            return None
        if _mix and not _intlane_ok(cols, _vb):
            return None
        n = int(keys.size)
        t = max(1, min(int(t), n))
        if t == 1:
            r = _native_st(keys, cols, m)
            return (*r, 0.0) if r else None
        # Q5-P3: owner-group path for (2xi32 + 1xf) over large dense state
        # (disjoint group ranges of shared state, merge_ms=0). Any doubt
        # (backend/gate/shard failure) -> S-states below run verbatim.
        if _mix and _owner_worth_it(cols, m):
            _ow = _owner_mt(keys, cols, m, t, _bd)
            if _ow is not None:
                return _ow
        s = _mt_states(len(cols), m, t, n)
        bounds = np.linspace(0, n, s + 1).astype(np.int64)
        # int64->int32 key cast (waiver Q4_CAST_WAIVER.md): chunked
        # over the SAME _pool(t) the lane workers use next, fully
        # consumed before any lane submit (no nested parallelism).
        # Serial cast verbatim below the pinned thresholds. astype
        # wrap semantics are per-element, identical under chunking;
        # a chunk failure propagates to the outer except -> None
        # fallback, and the partially filled buffer is discarded.
        if (t >= 8 and keys.dtype != np.int32
                and keys.nbytes >= 32_000_000):
            _workers = min(t, max(1, keys.nbytes // 4_000_000))
            _flat = np.ascontiguousarray(keys).reshape(-1)
            k32 = np.empty(_flat.size, dtype=np.int32)

            def _cast_i(w):
                a = (w * _flat.size) // _workers
                b = ((w + 1) * _flat.size) // _workers
                k32[a:b] = _flat[a:b].astype(np.int32)

            list(_pool(t).map(_cast_i, range(_workers)))
        else:
            k32 = np.ascontiguousarray(keys, dtype=np.int32)
        ex = _pool(t)
        t0 = time.perf_counter()
        futs = []
        for w in range(s):
            a, b = int(bounds[w]), int(bounds[w + 1])
            kk = k32[a:b]
            vv = [c[a:b] for c in cols]

            def _work(kk=kk, vv=vv):
                if _mixMulti:
                    r = _native_sumonly(kk, vv, m, _bounds=_bd)
                    if r is not None:
                        return r
                if _mix:
                    r = _native_mixed(kk, vv, m, _bounds=_bd)
                    if r is not None:
                        return r
                if len(vv) == 1:
                    sums_dense, cc = _native_fused1(kk, vv[0], m)
                    return [sums_dense], cc
                return _native_fusedN(kk, vv, m)

            futs.append(ex.submit(_work))
        parts = [f.result() for f in futs]
        agg_ms = (time.perf_counter() - t0) * 1000
        t1 = time.perf_counter()
        ncols = len(parts[0][0])
        # Merge lanes stay exact: int32 worker states widen to int64 on
        # merge (per-slice i32 gate covers the kernel only; global totals
        # can exceed int32 -- numpy would wrap silently). f64 lanes merge
        # in f64 (same order -> bit-identical to the sequential merge).
        _mdt = [np.int64 if s.dtype.kind in "iu" else s.dtype
                for s in parts[0][0]]
        sums_m = [np.zeros(m, dtype=dt) for dt in _mdt]
        counts_m = np.zeros(m, dtype=np.int64)
        # Row-sharded deterministic merge (numpy releases GIL): M-lanes
        # split into ns shards, each shard accumulates states w=0..s-1 in
        # order -> bit-identical to the sequential merge. Shard count grows
        # with M (64K lanes/shard): small M stays at ~column-parallel
        # overhead, large M scales with core count. Pool is free here
        # (workers already joined).
        _ns = max(1, min(int(t), (int(m) // 65536) + 1))
        _mb = np.linspace(0, int(m), _ns + 1).astype(np.int64)

        def _mshard(dst, outs, s0, s1):
            sl = slice(int(s0), int(s1))
            if sl.start >= sl.stop:
                return
            x = dst[sl]
            for o in outs:
                x += o[sl]

        _mf = []
        for j in range(ncols):
            _outs = [ss[j] for ss, _ in parts]
            for w in range(_ns):
                _mf.append(ex.submit(_mshard, sums_m[j], _outs,
                                     _mb[w], _mb[w + 1]))
        _cout = [cc for _, cc in parts]
        for w in range(_ns):
            _mf.append(ex.submit(_mshard, counts_m, _cout,
                                 _mb[w], _mb[w + 1]))
        for _f in _mf:
            _f.result()
        merge_ms = (time.perf_counter() - t1) * 1000
    except Exception:  # noqa: BLE001
        return None
    try:
        ukeys, counts, out, cms = None, None, [], 0.0
        for s_m in sums_m:
            uk, c, s, cm = _native_compact(counts_m, s_m)
            if ukeys is None:
                ukeys, counts = uk, c
            cms += cm
            out.append(s)
        return ukeys, counts, out, agg_ms, cms, merge_ms
    except Exception:  # noqa: BLE001
        return None


def _native_mt_direct(keys, vcols, m, t, _bd):
    """Fail-fast MT over caller-cached bounds (Q4-B path, additive).

    Zero scans inside: int-lane gates run on _bd (cached (mn,mx) per int
    col, None for float/empty); a missing entry -> None (the verbatim
    chain owns it, never a rescan here). int32 lanes run FIRST: the
    range-checked i32 kernel validates every key before any unchecked
    lane (f64 single / int64 V_DENSE) runs, so a wrong cache degrades to
    None (BAD_RANGE/OVERFLOW -> fallback), never to a wrong answer. Lane
    reorder is exact (per-lane sums independent, shared counts identical;
    slice/merge order verbatim -> bit-identical f64). Requires >=1 int32
    lane (the validator); otherwise None. Slices/merges like _native_mt
    (S from _mt_states, iu widened to int64 on merge). Returns the same
    shape as _native_mt, or None (caller runs the verbatim chain).
    Measured 100M/16T exact, Q4 shape (M=101, 2xi32+1xf64): 184.7->93.5ms
    (-49%, beats 118 Polars target); Q1/Q2/Q3/Q5 paths untouched.
    """
    try:
        if _bd is None:
            return None
        if np.asarray(keys).dtype != np.dtype(np.int32):
            return None
        cols = [np.ascontiguousarray(v) for v in vcols]
        if any(np.asarray(c).dtype.kind not in "iuf" for c in cols):
            return None
        if any(np.asarray(c).dtype.kind in "iu"
               and np.asarray(c).dtype != np.dtype(np.int32) for c in cols):
            # Only int32 int lanes: the checked i32 kernel is the validator
            # (int64 V_DENSE is unchecked, so int64 lanes could wrap on an
            # understated cache instead of failing -> verbatim owns them).
            return None
        n = int(np.asarray(keys).size)
        m = int(m)
        if n == 0 or m <= 0:
            return None
        if len(_bd) != len(cols):
            return None
        for c, b in zip(cols, _bd):
            c = np.asarray(c)
            if c.dtype.kind in "iu":
                if b is None:
                    return None
                mn, mx = b
                if int(c.size) * max(abs(int(mn)), abs(int(mx))) >= 2 ** 63 - 1:
                    return None
        _ord = ([i for i, c in enumerate(cols)
                 if np.asarray(c).dtype == np.dtype(np.int32)]
                + [i for i, c in enumerate(cols)
                   if np.asarray(c).dtype != np.dtype(np.int32)])
        # Validator rule: >=1 int32 lane must take the CHECKED i32 path
        # under the cached bounds. It runs first and range-validates every
        # key before any unchecked lane (f64 single) runs; a wrong cache
        # (OOB key / real overflow) fails inside the checked kernel ->
        # None -> verbatim. Without a validator no unchecked lane may run
        # (int64 V_DENSE / f64 single never see unvalidated keys).
        _valid = [i for i in _ord
                  if np.asarray(cols[i]).dtype == np.dtype(np.int32)
                  and _i32_gate_ok(cols[i], n, _b=_bd[i])]
        if not _valid:
            return None
        _ord = _valid + [i for i in _ord if i not in _valid]
        _ocol = [cols[i] for i in _ord]
        _obd = [_bd[i] for i in _ord]
        t = max(1, min(int(t), n))
        if t == 1:
            _r = _native_mixed(np.ascontiguousarray(keys, dtype=np.int32),
                               _ocol, m, _bounds=_obd)
            if _r is None:
                return None
            _sums_o, _cc = _r
            _back = [None] * len(cols)
            for rank, i in enumerate(_ord):
                _back[i] = _sums_o[rank]
            try:
                ukeys, counts, out, cms = None, None, [], 0.0
                for s_m in _back:
                    uk, c, s, cm = _native_compact(_cc, s_m)
                    if ukeys is None:
                        ukeys, counts = uk, c
                    cms += cm
                    out.append(s)
                return ukeys, counts, out, 0.0, cms, 0.0
            except Exception:  # noqa: BLE001
                return None
        s = _mt_states(len(cols), m, t, n)
        bounds = np.linspace(0, n, s + 1).astype(np.int64)
        k32 = np.ascontiguousarray(keys, dtype=np.int32)
        ex = _pool(t)
        t0 = time.perf_counter()
        futs = []
        for w in range(s):
            a, b = int(bounds[w]), int(bounds[w + 1])
            kk = k32[a:b]
            vv = [c[a:b] for c in _ocol]

            def _work(kk=kk, vv=vv):
                return _native_mixed(kk, vv, m, _bounds=_obd)

            futs.append(ex.submit(_work))
        parts = [f.result() for f in futs]
        agg_ms = (time.perf_counter() - t0) * 1000
        if any(p is None for p in parts):
            return None
        t1 = time.perf_counter()
        ncols = len(parts[0][0])
        _mdt = [np.int64 if s.dtype.kind in "iu" else s.dtype
                for s in parts[0][0]]
        sums_m = [np.zeros(m, dtype=dt) for dt in _mdt]
        counts_m = np.zeros(m, dtype=np.int64)
        _ns = max(1, min(int(t), (int(m) // 65536) + 1))
        _mb = np.linspace(0, int(m), _ns + 1).astype(np.int64)

        def _mshard(dst, outs, s0, s1):
            sl = slice(int(s0), int(s1))
            if sl.start >= sl.stop:
                return
            x = dst[sl]
            for o in outs:
                x += o[sl]

        _mf = []
        for j in range(ncols):
            _outs = [ss[j] for ss, _ in parts]
            for w in range(_ns):
                _mf.append(ex.submit(_mshard, sums_m[j], _outs,
                                     _mb[w], _mb[w + 1]))
        _cout = [cc for _, cc in parts]
        for w in range(_ns):
            _mf.append(ex.submit(_mshard, counts_m, _cout,
                                 _mb[w], _mb[w + 1]))
        for _f in _mf:
            _f.result()
        merge_ms = (time.perf_counter() - t1) * 1000
    except Exception:  # noqa: BLE001
        return None
    try:
        _back_m = [None] * len(cols)
        for rank, i in enumerate(_ord):
            _back_m[i] = sums_m[rank]
        ukeys, counts, out, cms = None, None, [], 0.0
        for s_m in _back_m:
            uk, c, s, cm = _native_compact(counts_m, s_m)
            if ukeys is None:
                ukeys, counts = uk, c
            cms += cm
            out.append(s)
        return ukeys, counts, out, agg_ms, cms, merge_ms
    except Exception:  # noqa: BLE001
        return None


def _fused_pack_st(k1, k2, m2, v, m):
    """Single-thread fused pack+aggregate + carry (P4, generic one lane).

    k1/k2 int32 codes, m2 Python int, v int32 (i32-gated) or float
    (f64 lane); other dtypes -> None (proven path owns them, never a
    silent lossy route). Returns (ukeys, counts, sums, agg_ms,
    carry_ms) or None (fallback owns it).
    """
    try:
        k1 = np.ascontiguousarray(k1, dtype=np.int32)
        k2 = np.ascontiguousarray(k2, dtype=np.int32)
        v = np.ascontiguousarray(v)
        t0 = time.perf_counter()
        if v.dtype == np.dtype(np.int32):
            if not _i32_gate_ok(v, int(k1.size)):
                return None
            sums_m, counts_m = _fused_i32(k1, k2, m2, v, m)
        elif v.dtype.kind == "f":
            sums_m, counts_m = _fused_f64(k1, k2, m2, v, m)
        else:
            return None
        agg_ms = (time.perf_counter() - t0) * 1000
    except Exception:  # noqa: BLE001 -- fallback must never raise
        return None
    try:
        uk, c, s, cm = _native_compact(counts_m, sums_m)
        return uk, c, s, agg_ms, cm
    except Exception:  # noqa: BLE001
        return None


def _fused_pack_mt(k1, k2, m2, v, m, t):
    """Host MT fused pack+aggregate (P4): row-sharded fused workers.

    Same shape as _native_mt for one value column: worker-private i32
    states merged widened to int64 (global totals can exceed int32 --
    numpy would wrap silently), then one ColumnCarry. Returns
    (ukeys, counts, sums, agg_ms, carry_ms, merge_ms) or None.
    """
    try:
        k1 = np.ascontiguousarray(k1, dtype=np.int32)
        k2 = np.ascontiguousarray(k2, dtype=np.int32)
        v = np.ascontiguousarray(v)
        lane32 = v.dtype == np.dtype(np.int32)
        if lane32:
            if not _i32_gate_ok(v, int(k1.size)):
                return None
        elif v.dtype.kind != "f":
            return None
        n = int(k1.size)
        t = max(1, min(int(t), n)) if n else 1
        if t == 1:
            r = _fused_pack_st(k1, k2, m2, v, m)
            return (*r, 0.0) if r else None
        bounds = np.linspace(0, n, t + 1).astype(np.int64)
        ex = _pool(t)
        t0 = time.perf_counter()
        futs = []
        for w in range(t):
            a, b = int(bounds[w]), int(bounds[w + 1])

            def _work(a=a, b=b):
                if lane32:
                    return _fused_i32(k1[a:b], k2[a:b], m2, v[a:b], m)
                return _fused_f64(k1[a:b], k2[a:b], m2, v[a:b], m)

            futs.append(ex.submit(_work))
        parts = [f.result() for f in futs]
        agg_ms = (time.perf_counter() - t0) * 1000
        t1 = time.perf_counter()
        sums_m = np.zeros(m, dtype=np.int64)
        counts_m = np.zeros(m, dtype=np.int64)
        _ns = max(1, min(int(t), (int(m) // 65536) + 1))
        _mb = np.linspace(0, int(m), _ns + 1).astype(np.int64)

        def _mshard(dst, outs, s0, s1):
            sl = slice(int(s0), int(s1))
            if sl.start >= sl.stop:
                return
            x = dst[sl]
            for o in outs:
                x += o[sl]

        _mf = []
        _outs = [ss for ss, _ in parts]
        for w in range(_ns):
            _mf.append(ex.submit(_mshard, sums_m, _outs, _mb[w], _mb[w + 1]))
        _cout = [cc for _, cc in parts]
        for w in range(_ns):
            _mf.append(ex.submit(_mshard, counts_m, _cout, _mb[w], _mb[w + 1]))
        for _f in _mf:
            _f.result()
        merge_ms = (time.perf_counter() - t1) * 1000
    except Exception:  # noqa: BLE001
        return None
    try:
        uk, c, s, cm = _native_compact(counts_m, sums_m)
        return uk, c, s, agg_ms, cm, merge_ms
    except Exception:  # noqa: BLE001
        return None


def _fused_pack_consume(p, gnode, k1, k2, m2, kmin1, kmax1, kmin2, kmax2,
                        bufs, plan_groupby):
    """P4 fused pack+groupby (generic producer-consumer fusion, no queries).

    Guards (all generic observables; any failure -> None, proven pack +
    groupby run verbatim): consumer is one groupby sum/count/mean over
    this pack output; no validity sidecars on pack inputs/output, values
    or keys; values int32 (i32-gated) or float (f64 lane); Planner dense
    gate accepts the composite domain; fused backend present. Returns
    (ukeys, counts, sums, gi_dec, gi_ms, agg_ms, carry_ms, merge_ms,
    threads) or None.
    """
    try:
        if plan_groupby is None or gnode is None:
            return None
        if gnode.get("kernel_id", gnode.get("op")) != "groupby":
            return None
        if gnode["params"].get("op") not in ("sum", "count", "mean"):
            return None
        gins = gnode.get("inputs") or []
        if len(gins) != 2 or gins[1] != p["out"]:
            return None
        vname = gins[0]
        if vname not in bufs:
            return None
        for _n in (p["inputs"][0], p["inputs"][1], p["out"], vname, gins[1]):
            if _n + "#validity" in bufs:
                return None
        v = np.ascontiguousarray(bufs[vname])
        n = int(np.ascontiguousarray(k1).size)
        if int(v.size) != n:
            return None
        if int(kmin1) < 0 or int(kmin2) < 0:
            return None
        if not _fused_available():
            return None
        if v.dtype == np.dtype(np.int32):
            if not _i32_gate_ok(v, n):
                return None
        elif v.dtype.kind != "f":
            return None
        pkmin = int(kmin1) * int(m2) + int(kmin2)
        pkmax = int(kmax1) * int(m2) + int(kmax2)
        dec, mm, pms = _dense_gate(k1, plan_groupby, naggs=1,
                                   _kb=(pkmin, pkmax))
        if dec is None:
            return None
        t = _mt_threads()
        if t > 1:
            r = _fused_pack_mt(k1, k2, m2, v, int(mm), t)
            if r is None:
                return None
            uk, cc, ss, ams, cms, mms = r
            return uk, cc, ss, dec, pms, ams, cms, mms, t
        r = _fused_pack_st(k1, k2, m2, v, int(mm))
        if r is None:
            return None
        uk, cc, ss, ams, cms = r
        return uk, cc, ss, dec, pms, ams, cms, 0.0, 1
    except Exception:  # noqa: BLE001 -- proven path owns it
        return None

try:
    import pyarrow as pa
    import pyarrow.compute as pc

    _HAS_PA = True
except ImportError:  # correctness-only numpy fallback below
    pa, pc, _HAS_PA = None, None, False


def _fallback_err(what, fix="", doc=""):
    msg = str(what)
    if fix:
        msg += f" Fix: {fix}."
    if doc:
        msg += f" See {doc}"
    return ValueError(msg)


def _as_dtype(name, canonical_dtype):
    try:
        return np.dtype(canonical_dtype(name)["logical"])
    except (ValueError, KeyError):
        pass
    # Accumulator-only names (e.g. int64 from Core.accum_dtype) are not raw
    # series dtypes; still derived from Core, converted directly, never stored.
    if name in ("int64",):
        return np.dtype(name)
    raise _fallback_err(
        f"CPU driver: unsupported dtype '{name}': use int32/float32/float64",
        fix="pass dtype='int32'/'float32'/'float64'",
    ) from None


_PACK_I32_MAX = 2 ** 31 - 1


def _pack_i32_direct(k1, k2, m2, k1max, k2max, err):
    """One-alloc int32 mixed-radix composite c0*M2+c1 (production Q2 path).

    k1/k2 int32 codes, m2/k1max/k2max Python ints (probed once by caller).
    Bound k1max*m2+k2max <= 2**31-1 enforced on Python ints first: overflow
    raises an explicit error, never wraps. Single int32 alloc, no casts.
    Output bit-identical to the int64 radix composite by construction.
    """
    bound = int(k1max) * int(m2) + int(k2max)
    if bound > _PACK_I32_MAX:
        raise err(
            "CPU driver: pack_keys int32-direct composite overflows int32 "
            f"({k1max}*{m2}+{k2max}={bound}>2**31-1)",
            fix="Planner routes unsafe shapes to int64 radix; pass "
                "mode='pack' for stable bitpack labels",
        )
    # Native pack primitive (same contract, one API); numpy below is the
    # fallback when the backend is absent. Bit-identical by construction.
    try:
        if _native_available():
            return _native_pack(np.ascontiguousarray(k1, dtype=np.int32),
                                np.ascontiguousarray(k2, dtype=np.int32),
                                int(m2))
    except Exception:  # noqa: BLE001 -- fallback owns it
        pass
    out = np.empty(k1.size, dtype=np.int32)
    np.multiply(k1, np.int32(m2), out=out)
    np.add(out, k2, out=out)
    return out


def _pack_radix_i64(ins, rad, err):
    """Legacy int64 mixed-radix composite (verbatim fallback, any range).

    Bound checked on Python ints before any int64 arithmetic: overflow
    raises an explicit error, never wraps; wide composites (e.g. Q36
    4-col) use the generic tuple path via pack_keys(mode='hash').
    """
    comp = ins[0].astype(np.int64, copy=False)
    cur = int(np.abs(comp).max(initial=0))
    for ci, mi in zip(ins[1:], rad[1:]):
        ci64 = ci.astype(np.int64, copy=False)
        cur = cur * int(mi) + int(np.abs(ci64).max(initial=0))
        if cur > 2**63 - 1:
            raise err(
                "CPU driver: pack_keys radix composite overflows int64",
                fix="use pack_keys(mode='hash') tuple path for wide composites",
            )
        comp = comp * np.int64(mi) + ci64
    return comp


def _mask_bits(x):
    """Mask operand -> (packed uint8 bytes, n bits); BitPack stays packed."""
    if isinstance(x, _BitPack):
        if x.width != 1:
            raise TypeError(f"mask input must be bool, got width-{x.width} enum")
        return np.ascontiguousarray(x.packed[:(x.n + 7) // 8]), x.n
    a = np.asarray(x)
    if a.dtype != np.dtype(bool):
        raise TypeError(f"mask input must be bool, got {a.dtype}")
    a = np.ascontiguousarray(a.ravel())
    return _pack_bits(a), a.size


def _native_mask(a, b, op):
    """Native mask combine (same contract as _mask_ref); NO NumPy fallback.

    Returns the same packed BoolMask buffer type the reference returns.
    A missing select/mask symbol raises the named RuntimeError from
    native_cpu -- never a silent fallback result.
    """
    if op == "not":
        # nf_mask_not normalizes each byte, so a packed input must be
        # unpacked once; the output is packed once (S8 kernel unchanged).
        src = a.to_array() if isinstance(a, _BitPack) else a
        return _BitPack.from_bool(_native_mask_not(src))
    if op == "and" or op == "or":
        if isinstance(a, _BitPack) or isinstance(b, _BitPack):
            # Packed fast path: the bitwise kernel combines the packed bytes
            # directly, so there is no unpack and no repack at all.
            pa, na = _mask_bits(a)
            pb, nb = _mask_bits(b)
            if na != nb:
                raise ValueError(f"mask size mismatch {na} != {nb}")
            return _BitPack(_native_mask_bits(pa, pb, op), na, 1)
        return _BitPack.from_bool(
            _native_mask_and(a, b) if op == "and" else _native_mask_or(a, b))
    raise ValueError(f"unknown mask op '{op}'")


def _filter_ref(values, mask, mask_valid=None):
    """Python reference: boolean selection, order preserved (WHERE semantics).

    Invalid mask rows (3VL) are excluded: effective = mask & mask_valid.
    Empty / all-true / all-false valid. Fancy-index copy (correctness first;
    zero-copy impossible for compacting selection -- output is a new compact
    buffer by construction). Returns (selected_values, effective_mask).
    Packed BitPack masks unpack bits -> bool once here (proven-necessary:
    the take needs a materialized row selector; never int32).
    """
    m = _to_bool_array(mask)
    if not isinstance(values, _BitPack):
        values = np.asarray(values)
    if m.size != values.size:
        raise ValueError(
            f"filter values/mask size mismatch {values.size} != {m.size}")
    eff = m if mask_valid is None else m & np.asarray(mask_valid, dtype=bool)
    return values[eff], eff


def _mask_ref(a, b, op):
    """Python reference: boolean combine (AND/OR/NOT -> BoolMask)."""
    a = np.asarray(a)
    if a.dtype != np.dtype(bool):
        raise TypeError(f"mask input must be bool, got {a.dtype}")
    if op == "not":
        if b is not None:
            raise ValueError("mask 'not' takes a single input")
        return ~a
    b = np.asarray(b)
    if b.dtype != np.dtype(bool):
        raise TypeError(f"mask input must be bool, got {b.dtype}")
    if a.size != b.size:
        raise ValueError(f"mask size mismatch {a.size} != {b.size}")
    if op == "and":
        return a & b
    if op == "or":
        return a | b
    raise ValueError(f"unknown mask op '{op}'")


def _gather_ref(values, indices, err):
    """Python reference: positional take, output order = indices order.

    Fast path: contiguous range [s, s+1, ..., s+k) -> zero-copy slice view.
    """
    values = np.asarray(values)
    idx = np.asarray(indices)
    if idx.dtype.kind not in "iu":
        raise err(
            f"CPU driver: gather needs integer indices, got {idx.dtype}",
            fix="pass int32/int64 positions",
        )
    n = values.size
    if idx.size and (bool((idx < 0).any()) or bool((idx >= n).any())):
        raise err(
            "CPU driver: gather index out of range",
            fix="pass 0 <= i < n",
        )
    # Fast path: contiguous range -> zero-copy slice (O(1), no alloc).
    if idx.size > 0:
        s = int(idx[0])
        k = idx.size
        if s >= 0 and s + k <= n:
            # Contiguous if: first + size - 1 == last AND step from first to
            # second is +1 (sort perm is always sorted so first two suffice).
            if k <= 1 or (int(idx[-1]) == s + k - 1
                          and int(idx[1]) - s == 1):
                return values[s:s + k]
    return values[idx]


def _first_bad_code(codes, d):
    """First int32 code outside [0, d), or None (the named isin error detail)."""
    a = np.asarray(codes)
    bad = np.flatnonzero((a < 0) | (a >= int(d)))
    return int(a[bad[0]]) if bad.size else None


def _bcast1(buf, n):
    """Length-1 buffer -> length `n` (the scalar-literal rule of `where`).

    None passes through (an absent validity stays absent) and any other length
    is returned untouched: the equal-length contract belongs to the kernels.
    """
    if buf is None:
        return None
    a = np.asarray(buf)
    if a.size == 1 and n != 1:
        return np.full(n, a.reshape(-1)[0], dtype=a.dtype)
    return buf


def _sort_key_array(col, err, what):
    """Sortable key column normalized to a Rust sort lane (C-speed).

    Supported lanes: int32, int64, float32, float64, bool (TEXT travels as
    its int32 dictionary rank codes -- sort never sees strings). Narrow
    integer/float widths are widened exactly and order-preservingly here
    (adaptation only, no sort compute); exotic kinds are rejected with an
    explicit error.
    """
    a = col.to_array() if isinstance(col, _BitPack) else np.asarray(col)
    if a.dtype.kind in "iufb":
        a = np.ascontiguousarray(a.reshape(-1))
        if (a.dtype.kind == "b" or a.dtype in (np.int32, np.int64,
                                              np.float32, np.float64)):
            return a
        if a.dtype.kind in "iu" and a.dtype.itemsize < 4:
            return np.ascontiguousarray(a, dtype=np.int32)  # exact widen
        if a.dtype.kind == "u" and a.dtype.itemsize == 4:
            return np.ascontiguousarray(a, dtype=np.int64)  # exact widen
        if a.dtype.kind == "u" and a.dtype.itemsize == 8:
            # uint64 -> int64 with the sign bit flipped: same order.
            return np.ascontiguousarray(
                (a ^ np.uint64(1 << 63)).view(np.int64))
        if a.dtype.kind == "f" and a.dtype.itemsize < 8:
            return np.ascontiguousarray(a, dtype=np.float64)  # exact widen
    raise err(
        f"CPU driver: sort needs numeric keys, got {a.dtype} for {what}",
        fix="encode TEXT via dictionary_encode and sort its int32 rank codes",
    )


def _sort_perm(cols, descending, valid_mask, err):
    """Stable permutation for one (or lexicographic multi-) key sort.

    Successive stable passes from the LAST key to the first (lexicographic by
    stability), each pass the Rust radix lane (`nf_sort_perm_*`). Invalid
    rows (valid_mask False) go last in input order, always. There is NO
    NumPy argsort alternative: a dtype without a Rust lane is refused by
    name and a missing symbol is a named error.
    Returns int32 positions (int64 only if n exceeds int32 -- impossible on
    chunked backends, guarded by construction).
    """
    n = cols[0].size
    for c in cols:
        if c.size != n:
            raise err(
                f"CPU driver: sort keys size mismatch {c.size} != {n}",
                fix="pass equal-length key columns",
            )
    if valid_mask is not None:
        m = np.asarray(valid_mask, dtype=bool).reshape(-1)
        if m.size != n:
            raise err(
                f"CPU driver: sort validity size {m.size} != keys {n}",
                fix="pass validity matching key length",
            )
    if n == 0:
        return np.zeros(0, dtype=np.int32)
    if valid_mask is not None and not m.all():
        # int32 positions directly: every kernel below takes int32 indices.
        # flatnonzero returns int64 (intp), so the old code held TWO int64
        # index arrays plus their int32 copies (~24 bytes/row at 10M). One
        # int32 arange indexed by the mask gives the same positions in the
        # lane the kernels take, without the int64 intermediates.
        # Beyond int32 the int64 lane stays (guarded, same as before).
        if n > 2 ** 31 - 1:
            vpos = np.flatnonzero(m)
            ipos = np.flatnonzero(~m)
        else:
            allpos = np.arange(n, dtype=np.int32)
            vpos = allpos[m]
            ipos = allpos[~m]
            del allpos
    else:
        vpos = None
        ipos = None
    nv = n if vpos is None else int(vpos.size)
    # int32 positions: the native lane refuses n > 2**31-1 anyway, and every
    # kernel below takes int32 indices -- half the memory of the int64 lane
    # and no widening copy per pass (S15 sort memory).
    # idx is the accumulated permutation, or None while it is still the
    # identity: the first non-identity pass IS the permutation, so the
    # arange(nv) base and one n-sized gather are never allocated.
    idx = None
    for c, desc in zip(reversed(cols), reversed(descending)):
        # While idx is the identity the key needs no permuted copy at all;
        # with a validity split the valid rows are compacted once per key.
        k = (c if (idx is None and vpos is None)
             else c[vpos] if idx is None
             else c[vpos][idx] if vpos is not None else c[idx])
        _s_step, _s_be = _native_sort_step(k, bool(desc))
        if _s_step is None:
            raise err(
                f"CPU driver: sort has no Rust lane for dtype {k.dtype} "
                f"({_s_be})",
                fix="pass int32/int64/float32/float64/bool keys",
            )
        if _s_be != "ident":
            # The native step is an OWNED array (native_cpu.sort_perm_step):
            # the first pass takes it as idx, later passes gather from idx.
            idx = _s_step if idx is None else idx[_s_step]
        # "ident": same-dir monotonic -> idx unchanged (exact stable perm,
        # M2 guard design), skip the idx copy.
    if vpos is None:
        # Every row valid: idx IS the permutation (int32 by construction).
        if idx is None:
            return np.arange(n, dtype=np.int32)
        return idx if n <= 2 ** 31 - 1 else idx.astype(np.int64)
    # Valid rows first, then invalid rows in input order.
    perm = np.empty(n, dtype=np.int32 if vpos.dtype == np.int32 else np.int64)
    perm[:nv] = vpos if idx is None else vpos[idx]
    perm[nv:] = ipos
    return perm


def _slice_take(values, limit, offset, err):
    """Row-range take values[offset:offset+limit] (limit None -> to end).

    Offset beyond n yields an empty column (SQL semantics). Basic slice =
    view (zero-copy); BitPack stays packed via its own getitem.
    """
    n = values.n if isinstance(values, _BitPack) else np.asarray(values).size
    if offset >= n:
        return values[:0]
    end = n if limit is None else min(n, offset + limit)
    return values[offset:end]


def _shift_ref(values, validity, periods, err):
    """Positional shift N->N right by periods through the Rust lanes.

    values: int32/int64/float32/float64/bool ndarray. validity: None (all
    valid) or bool mask. NaN is a value and rides with its row; only the
    sidecar decides NA. The data shift is `nf_shift_*` and the validity
    carry is `nf_shift_u8` -- no NumPy compute path. Returns
    (out_values, out_validity_or_None): out_validity None iff input had
    none AND periods == 0 (identity keeps the no-sidecar shape);
    otherwise a bool mask (head periods False). Data fill for new head
    rows is 0 (DELTA-3: invalid rows hold fill 0/0.0). Empty -> empty.
    """
    if isinstance(values, _BitPack):
        raise err(
            "CPU driver: shift needs numeric series, got packed bool/enum",
            fix="shift v1 covers int32/int64/float32/float64",
        )
    a = np.ascontiguousarray(np.asarray(values))
    if a.ndim != 1:
        raise err(
            f"CPU driver: shift needs rank-1, got shape {a.shape}",
            fix="pass a flat column",
        )
    n = int(a.size)
    if validity is not None:
        m = np.ascontiguousarray(np.asarray(validity, dtype=bool))
        if m.size != n:
            raise err(
                f"CPU driver: shift validity size {m.size} != values {n}",
                fix="pass validity matching values length",
            )
    else:
        m = None
    out = _native_shift(a, int(periods))
    if n == 0:
        return np.ascontiguousarray(out), (
            None if m is None else np.zeros(0, dtype=bool))
    if periods == 0 and m is None:
        return np.ascontiguousarray(out), None
    if m is None:
        m = np.ones(n, dtype=bool)
    ov = _native_shift_validity(m, int(periods))
    return np.ascontiguousarray(out), np.ascontiguousarray(ov)


def _cumsum_ref(values, validity, err):
    """Inclusive prefix sum N->N through the Rust scan (nf_cumsum_*).

    values: int32/float32/float64 ndarray (rank-1). Other dtypes
    (packed bool/enum, text codes, int64 raw) are explicit errors.
    validity: None (all valid) or bool mask (DELTA-3 sidecar).
    NaN is a value: rides in data with IEEE forward propagation;
    never a validity signal. Invalid rows contribute 0 to the
    running sum (nf_zero_invalid_*); output validity is a per-row
    copy of the input (downstream valid rows resume, like shift
    carry). Data at invalid rows holds the prefix value (0-fill
    contribution); Series.to_numpy restores NaN at invalid float rows.
    int32 wraps mod 2**32 (two's complement, never saturate/trap --
    GPU scan lane policy). Floats accumulate sequentially in their own
    dtype (f32 stays f32). Empty -> empty (same dtype).
    Returns (out, out_valid_or_None): out_validity None iff input had
    none (all-valid, no sidecar). No NumPy compute fallback.
    """
    if isinstance(values, _BitPack):
        raise err(
            "CPU driver: cumsum needs numeric series, got packed bool/enum",
            fix="cumsum v1 covers int32/float32/float64 only",
        )
    a = np.ascontiguousarray(np.asarray(values))
    if a.ndim != 1:
        raise err(
            f"CPU driver: cumsum needs rank-1, got shape {a.shape}",
            fix="pass a flat column",
        )
    if a.dtype != np.dtype(np.int32) and a.dtype != np.dtype(np.float32) \
            and a.dtype != np.dtype(np.float64):
        raise err(
            f"CPU driver: cumsum needs int32/float32/float64, got {a.dtype}",
            fix="cumsum v1 covers int32/float32/float64 only "
            "(bool/text/int64 have no cumsum semantics)",
        )
    n = int(a.size)
    if validity is None:
        return np.ascontiguousarray(_native_cumsum_lane(a)), None
    m = np.ascontiguousarray(np.asarray(validity, dtype=bool))
    if m.size != n:
        raise err(
            f"CPU driver: cumsum validity size {m.size} != values {n}",
            fix="pass validity matching values length",
        )
    # 0-fill invalid rows in Rust (`nf_zero_invalid_*`), then scan in Rust.
    filled = _native_zero_invalid(a, m)
    return (np.ascontiguousarray(_native_cumsum_lane(filled)),
            np.ascontiguousarray(m.copy()))


def _valid_mask(bufs, *names):
    """AND of validity sidecars (DELTA-3); None if no NA present."""
    masks = [bufs[n + "#validity"] for n in names if n + "#validity" in bufs]
    if not masks:
        return None
    m = masks[0]
    for extra in masks[1:]:
        m = m & extra
    return m


def _kleene_mask_valid(bufs, a_name, b_name, op):
    """Kleene 3VL validity for ir_mask AND/OR; None if both sides dense.

    The DELTA-3 AND of sidecars is correct for value ops (a NULL operand
    makes the value unknown) but wrong for boolean connectives:
    F AND U is a known FALSE and T OR U is a known TRUE. AND-ing marked
    both UNKNOWN, so ir_filter dropped rows it must keep. The data bits
    are read only under their own validity, so an UNKNOWN row's arbitrary
    data never leaks into the answer.
    """
    va = bufs.get(a_name + "#validity")
    vb = bufs.get(b_name + "#validity")
    if va is None and vb is None:
        return None
    # S9: the Kleene formula runs in Rust (nf_kleene_valid), one pass; the
    # operands are materialized per row only for this validity computation.
    def _rows(x):
        if isinstance(x, _BitPack):
            return x.to_u8()
        return np.ascontiguousarray(np.asarray(x, dtype=np.uint8)).ravel()

    out = _native_kleene(
        _rows(bufs[a_name]),
        None if va is None else np.asarray(va, dtype=bool),
        _rows(bufs[b_name]),
        None if vb is None else np.asarray(vb, dtype=bool),
        op)
    return out.view(np.bool_)


# rolling_agg agg codes: the ABI v2 typed discriminator, mirroring
# IR.ROLLING_AGG_CODE (the driver never imports Semantic).
_R_SUM, _R_MEAN, _R_MIN, _R_MAX, _R_STDDEV = 0, 1, 2, 3, 4
_R_NAMES = {_R_SUM: "sum", _R_MEAN: "mean", _R_MIN: "min",
            _R_MAX: "max", _R_STDDEV: "stddev"}


def _text_arg(p, bufs, params):
    """TEXT expression source: the input node's values, or embedded values.

    The input form is the current-row-space path (a text_decode output);
    embedded values stay for direct IR callers (NFIX).
    """
    if p["inputs"]:
        return bufs[p["inputs"][0]]
    return params["values"]


def _segmented_rolling(src, valid, agg_name, w, mp, part, err):
    """A rolling aggregate WITHIN partitions, in the ORIGINAL row order.

    One stable native sort of the partition key, one kernel call per
    contiguous segment on zero-copy views (`w=None` means expanding: the
    window is the segment length), then one scatter back. No per-group copy
    of the whole column: total extra memory is the permutation plus the
    output. `part` is NULL-free (the facade refuses a NULL key).
    """
    src = np.asarray(src)
    valid = np.asarray(valid, dtype=bool)
    part = np.asarray(part)
    n = int(src.size)
    if n == 0:
        got = _native_rolling(src, valid, agg_name, max(1, mp), mp)
        if got is None:
            raise err("CPU driver: native rolling capability is missing",
                      fix="rebuild numfast-native")
        return got
    order = _sort_perm([part], [False], None, err)
    already = bool(np.array_equal(order, np.arange(n, dtype=order.dtype)))
    if already:
        sp, sv, pk = src, valid, part
    else:
        sp, sv, pk = src[order], valid[order], part[order]
    starts = np.flatnonzero(np.concatenate(
        (np.ones(1, dtype=bool), pk[1:] != pk[:-1])))
    ends = np.append(starts[1:], n)
    outs, ovals = [], []
    for a0, b0 in zip(starts.tolist(), ends.tolist()):
        # Expanding: window = the segment length, but never below min_periods
        # (the kernel's mp <= window rule; a larger window still covers [0,i]).
        ww = max(b0 - a0, mp) if w is None else int(w)
        got = _native_rolling(sp[a0:b0], sv[a0:b0], agg_name, ww, mp)
        if got is None:
            raise err("CPU driver: native rolling capability is missing",
                      fix="rebuild numfast-native")
        outs.append(got[0])
        ovals.append(got[1])
    o = np.concatenate(outs) if len(outs) > 1 else outs[0]
    ov = np.concatenate(ovals) if len(ovals) > 1 else ovals[0]
    if not already:
        res = np.empty_like(o)
        res[order] = o
        rev = np.empty_like(ov)
        rev[order] = ov
        o, ov = res, rev
    return o, ov


def _rolling_sum_v1_surface(src, out, ovalid):
    """Map the native (data, validity) result onto ir_rolling_sum's v1 surface.

    Owner-authorized contract unification (2026-12-14): the OBSERVATION
    semantics are the Window contract (NULL rows skipped, a valid NaN poisons
    its window, min_periods counts valid rows) and the values come from the
    native `nf_rolling_sum_*` kernels. The v1 REPRESENTATION is kept because
    `Series.rolling_mean` composes on it: an int32 source is ALWAYS float64
    with NaN where a row is absent (owner decision F4, 2026-12-14 - the int64
    kernel sum is never narrowed back to int32), an int64 source whose every
    row is present keeps int64 (the kernel sum is already exact int64), and a
    float source whose every row is present keeps its lane (the v1 node has
    no validity sidecar).

    This is a dtype/absence projection, NOT an aggregation: the only sum on
    the path is the Rust kernel's. The int32 source is widened to float64 at
    this legacy boundary, so a window sum beyond the int32 range is the
    correct value instead of a wraparound (float64 is exact for every int64
    up to 2**53). For an exact integer result use `Expr.rolling`, whose sum
    widens an int32 source to int64 (verified against `_ROLLING_OUT` and the
    public contract tests).
    """
    if src.dtype == np.int64 and bool(ovalid.all()):
        return out if out.dtype == src.dtype else out.astype(src.dtype)
    if src.dtype.kind == "f" and bool(ovalid.all()):
        return out if out.dtype == src.dtype else out.astype(src.dtype)
    f = np.asarray(out, dtype=np.float64)
    f[~ovalid] = np.nan
    return f

# REFERENCE PROTOTYPES ONLY - the dispatch below NEVER calls these.
# The Window production path is the native Rust kernels through
# `_native_rolling` (WINDOW_CONTRACT.md); these Python/NumPy mirrors of the
# contract remain as readable references, never as a runtime fallback.
_INT64_MIN, _INT64_MAX = -(2 ** 63), 2 ** 63 - 1
_TWO53 = 2 ** 53


def _abs_sum_exact(x, valid):
    """sum(|x_i|) over valid rows as a Python int (INT64_MIN-safe).

    |x| is taken on the uint64 two's-complement magnitude, so INT64_MIN
    (magnitude 2**63) cannot overflow; the hi/lo 32-bit split keeps each
    uint64 partial exact for n < 2**32.
    """
    if x.size >= 2 ** 32:
        # The uint64 partial sums below are exact only for n < 2**32
        # (hi <= n*2**31, lo <= n*(2**32-1)). Do not rely on the row-count
        # format: answer "not provably small" and let the caller take the
        # exact path.
        return _INT64_MAX + 1
    xv = np.where(valid, np.asarray(x), 0).astype(np.int64, copy=False)
    u = xv.view(np.uint64)
    mag = np.where(xv < 0, (~u) + np.uint64(1), u)
    hi = int(np.sum(mag >> np.uint64(32), dtype=np.uint64))
    lo = int(np.sum(mag & np.uint64(0xFFFFFFFF), dtype=np.uint64))
    return hi * 2 ** 32 + lo


def _exact_div(num, den):
    """Correctly rounded num/den for Python ints.

    If both operands are exactly representable in float64 the IEEE division
    is correctly rounded by definition; otherwise CPython's int/int true
    division (correctly rounded) is used. This is the measured 41 ms vs
    575 ms hybrid that keeps the 0.5/4 ulp bounds.
    """
    if -_TWO53 <= num <= _TWO53 and den <= _TWO53:
        return float(num) / float(den)
    return num / den


def _rolling_counts(valid, w, mp):
    """(k_i, present_i): valid observations per window and the gate."""
    n = valid.size
    pref = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(valid, out=pref[1:])
    idx = np.arange(n)
    lo = np.maximum(0, idx - w + 1)
    k = pref[idx + 1] - pref[lo]
    return k, k >= mp


def _rolling_int_sum(x, valid, present, k, w, mean):
    """Rolling integer sum/mean: guarded int64 prefix + exact fallback.

    Guard G1: sum|x| <= INT64_MAX makes every int64 prefix and window
    difference exact (a window sum is bounded by sum|x|). Outside the guard
    the Python-int prefix is used with a per-row int64 range check.
    """
    n = x.size
    if _abs_sum_exact(x, valid) <= _INT64_MAX:
        xv = np.where(valid, np.asarray(x), 0).astype(np.int64, copy=False)
        pref = np.zeros(n + 1, dtype=np.int64)
        np.cumsum(xv, out=pref[1:])
        lo = np.maximum(0, np.arange(n) - w + 1)
        totals = pref[1:] - pref[lo]
        out = np.zeros(n, dtype=np.float64 if mean else np.int64)
        if mean:
            safe = present & (np.abs(totals) <= _TWO53)
            out[safe] = (totals[safe].astype(np.float64)
                         / k[safe].astype(np.float64))
            for i in np.nonzero(present & ~safe)[0]:
                out[i] = _exact_div(int(totals[i]), int(k[i]))
        else:
            out[present] = totals[present]
        return out
    ints = [int(v) for v in np.asarray(x).tolist()]
    vv = np.asarray(valid, dtype=bool).tolist()
    pref = [0] * (n + 1)
    acc = 0
    for i in range(n):
        if vv[i]:
            acc += ints[i]
        pref[i + 1] = acc
    out = np.zeros(n, dtype=np.float64 if mean else np.int64)
    for i in np.nonzero(present)[0]:
        total = pref[i + 1] - pref[max(0, i - w + 1)]
        if mean:
            out[i] = _exact_div(total, int(k[i]))
        elif not (_INT64_MIN <= total <= _INT64_MAX):
            raise ValueError(
                f"rolling_agg sum row {i}, window {w}: exact total {total} "
                f"is outside int64 [{_INT64_MIN}, {_INT64_MAX}] "
                "Fix: use a narrower window or scale the values down")
        else:
            out[i] = total
    return out


def _rolling_minmax(x, valid, present, w, is_max):
    """Rolling min/max via monotonic deque (O(n)); NaN-window propagates.

    A valid NaN is an observation but is never pushed into the ordering
    structure; a per-window NaN counter forces the result to NaN and the
    propagation is window-local (no sticky state).
    """
    from collections import deque
    a = np.asarray(x)
    n = a.size
    out = np.zeros(n, dtype=a.dtype)
    is_float = a.dtype.kind == "f"
    nan_pref = None
    if is_float:
        nan_pref = np.zeros(n + 1, dtype=np.int64)
        np.cumsum(valid & np.isnan(a), out=nan_pref[1:])
    dq = deque()
    for i in range(n):
        if bool(valid[i]) and not (is_float and np.isnan(a[i])):
            v = a[i]
            if is_max:
                while dq and a[dq[-1]] <= v:
                    dq.pop()
            else:
                while dq and a[dq[-1]] >= v:
                    dq.pop()
            dq.append(i)
        lo = max(0, i - w + 1)
        while dq and dq[0] < lo:
            dq.popleft()
        if present[i]:
            if is_float and nan_pref[i + 1] - nan_pref[lo]:
                out[i] = np.nan
            else:
                out[i] = a[dq[0]]
    return out


def _measure_masks(bufs, cols, keep):
    """Per-measure-column validity, over the KEY-compacted row set.

    The group set is decided by the key alone (see the caller): a measure
    column says what is MEASURED, not who is in a group. Each column keeps
    the key-compacted rows it can actually measure, and the lanes below read
    one of these per column instead of one shared row set for all of them.
    Sharing one row set is what made a multi-measure group with NULLs
    silently wrong: every column got its columns' INTERSECTION, and therefore
    the same count and mutually-losing sums.

    None = no NULLs, the column rides the shared lanes and costs nothing.
    A bool array = this column sees these rows and only these. With no NULLs
    anywhere the whole list is None and every fused lane runs verbatim, with
    zero added work -- which is the case the H2O lane is in.
    """
    out = []
    for c in cols:
        v = bufs.get(c + "#validity")
        if v is None:
            out.append(None)
            continue
        sub = np.asarray(v, dtype=bool)
        if keep is not None:
            sub = sub[keep]
        out.append(None if sub.all() else sub)
    return out


def _measure_fill(v, valid, which):
    """`v` with the rows this measure cannot see replaced by the IDENTITY of
    `which`: 0 for a sum, the dtype's top for a min, its floor for a max.

    Filling rather than subsetting is what keeps ONE grouping index serving
    every column: no second traversal, no re-indexing, same ukeys, same group
    order, and a group with no valid row for this measure reduces to the
    identity -- which is exactly what an empty reduction is.
    """
    out = np.array(np.asarray(v), copy=True)
    bad = ~np.asarray(valid, dtype=bool)
    if out.dtype.kind in "iu":          # same convention as _group_minmax
        info = np.iinfo(out.dtype)
        top, bot = info.max, info.min
    else:
        top, bot = np.inf, -np.inf
    out[bad] = 0 if which == "sum" else (top if which == "min" else bot)
    return out


def _empty_as_nan(lane, counts, any_empty):
    """A group with no valid row for this measure has no min/max either.

    The identity fill leaves +inf (or the dtype's top, on an int lane, which
    is worse: a real value that is indistinguishable from data). An empty
    reduction is NaN, exactly as an empty mean is. Only a column that
    actually has such a group is touched, so the common lane is returned
    unchanged and keeps its dtype.
    """
    if not any_empty:
        return lane
    out = np.array(np.asarray(lane), dtype=np.float64, copy=True)
    out[np.asarray(counts) == 0] = np.nan
    return np.ascontiguousarray(out)


def _measure_counts(gi, valid):
    """Valid-row count per group, over the SHARED grouping index.

    The count lane is the one that cannot be expressed by filling: 0 is not
    the identity of "how many", so it needs the group's own rows. All three
    index shapes are covered here, which is why the callers below build a
    real index (_group_index) instead of a native lane's summary.
    """
    ng = int(gi["ukeys"].size)
    if ng == 0:
        return np.zeros(0, dtype=np.int64)
    vi = np.asarray(valid)
    inv = gi.get("inverse")
    if inv is not None:
        return np.bincount(np.asarray(inv)[vi],
                           minlength=ng).astype(np.int64)
    k64 = gi.get("k64")
    if k64 is not None:
        pos = np.asarray(gi["ukeys"], dtype=np.int64)
        return np.bincount(np.asarray(k64)[vi],
                           minlength=int(gi["m"]))[pos].astype(np.int64)
    starts = gi["starts"]
    if starts is None:
        raise ValueError(
            "grouping index carries no reusable row map "
            f"(strategy={gi.get('strategy')!r}); a multi-measure aggregate "
            "with NULLs needs per-group row positions")
    ends = np.empty(starts.size, dtype=np.int64)
    ends[:-1] = starts[1:]
    ends[-1] = int(gi["n"])
    return np.add.reduceat(vi.astype(np.int64), starts).astype(np.int64)


def _gi_sums(v, gi):
    """Per-group sums over whichever grouping index the Planner chose.

    dense_by_code holds no inverse and no sorted runs -- it aggregates
    code-direct, through _fused_soa_by_code. The other two shapes are
    _fused_sums_only's contract, verbatim. Anything else is refused rather
    than fed to a lane that would read a shape it does not understand.
    """
    if gi.get("k64") is not None:
        (_u, _c, (s,)) = _fused_soa_by_code(gi["k64"], [np.asarray(v)],
                                           gi["m"], gi["ukeys"],
                                           gi["counts_m"])
        return s
    if gi.get("inverse") is None and gi.get("starts") is None:
        raise ValueError(
            "grouping index carries no reusable row map "
            f"(strategy={gi.get('strategy')!r}); a multi-measure aggregate "
            "with NULLs needs per-group row positions")
    return _fused_sums_only(np.asarray(v), gi)


def _packed_width(name, canonical_dtype):
    """Packed bit-width for bool/enum dtypes; None for numeric (verbatim path)."""
    try:
        info = canonical_dtype(name)
    except (ValueError, KeyError):
        return None
    return info.get("width") if isinstance(info, dict) else None


def _series_packed(values, width, err, what):
    """Series materialize for packed dtypes: validated once, stored as BitPack.

    bool accepts bool arrays or 0/1 ints (other values -> explicit error, no
    silent 2->True coercion); enum:W accepts int codes in [0, 2**W).
    BitPack input of matching width is kept by reference (zero-copy).
    """
    try:
        w = _check_width(width)
    except (ValueError, TypeError):
        raise err(
            f"CPU driver: {what} has unsupported packed width {width!r}",
            fix="pass dtype='bool'/'enum:2'/'enum:4'/'enum:8'",
        ) from None
    if isinstance(values, _BitPack):
        if values.width != w:
            raise err(
                f"CPU driver: {what} packed width {values.width} != dtype width {w}",
                fix="repack to the series dtype width first",
            )
        return values
    if _HAS_PA and isinstance(values, (pa.ChunkedArray, pa.Array)):
        values = values.to_numpy(zero_copy_only=False)
    arr = np.asarray(values)
    if arr.size == 0:
        base = np.zeros(0, dtype=bool if w == 1 else np.uint8)
        return _BitPack.from_bool(base) if w == 1 else _BitPack.from_codes(base, w)
    if arr.ndim != 1:
        raise err(
            f"CPU driver: {what} must be rank-1, got shape {arr.shape}",
            fix="pass a flat column",
        )
    if w == 1:
        if arr.dtype == np.dtype(bool):
            return _BitPack.from_bool(np.ascontiguousarray(arr.ravel()))
        if arr.dtype.kind in "iu":
            v = np.ascontiguousarray(arr.ravel())
            if v.min(initial=0) < 0 or v.max(initial=0) > 1:
                raise err(
                    f"CPU driver: {what} bool series needs 0/1 values",
                    fix="pass bools or 0/1 ints (2 does not mean True)",
                )
            return _BitPack.from_bool(v.astype(bool, copy=False))
        raise err(
            f"CPU driver: {what} bool series needs bool/0/1 values, "
            f"got {arr.dtype}",
            fix="pass bools or 0/1 ints",
        )
    if arr.dtype.kind not in "iu":
        raise err(
            f"CPU driver: {what} enum:{w} series needs int codes, got {arr.dtype}",
            fix="pass int codes in [0, 2**w)",
        )
    try:
        return _BitPack.from_codes(np.ascontiguousarray(arr.ravel()), w)
    except ValueError as e:
        raise err(
            f"CPU driver: {what} {e}",
            fix=f"pass int codes in [0, {(1 << w) - 1}]",
        ) from None


def _as_column(values, dtype, err, what, check_int32_range=None):
    """Bulk column materialize: ndarray/arrow by view (no copy when dtype
    matches), lists copied once. Never tolist()/object-array round-trips.

    Invariant #1: int64->int32 narrowing is range-checked first (OverflowError
    with what+range+value+fix, never a silent wrap). The checker arrives via
    kernel.alias (Core, injected by the entry); None keeps the legacy coerce
    path for standalone use only. int64 dtype stays int64 (no check, no
    narrow) for int64-capable ops (group/filter/sort/compare/agg-payload);
    execution codes stay int32 (sort positions, gather indices, pack_keys
    codes, inv codes, group key codes).
    """
    if _HAS_PA and isinstance(values, pa.ChunkedArray):
        values = values.combine_chunks()
    if _HAS_PA and isinstance(values, pa.Array):
        values = values.to_numpy(zero_copy_only=False)
    if np.dtype(dtype) == np.dtype(np.int64):
        arr = np.asarray(values, dtype=np.dtype(np.int64))
    elif check_int32_range is not None and np.dtype(dtype) == np.dtype(np.int32):
        # Single-pass narrowing guard (no discovery overhead): int32 input is a
        # view; other ndarrays are probed in place (C-speed min/max); lists are
        # filled once as int64 (same single fill as the legacy direct cast),
        # probed, then cast. OverflowError before any wrap, never a silent wrap.
        if isinstance(values, np.ndarray) and values.dtype == np.dtype(np.int32):
            arr = values
        elif isinstance(values, np.ndarray):
            check_int32_range(values, what)
            arr = values.astype(np.int32, copy=False)
        else:
            wide = np.asarray(values, dtype=np.int64)
            check_int32_range(wide, what)
            arr = wide.astype(np.int32, copy=False)
    else:
        arr = np.asarray(values, dtype=dtype)
    if arr.ndim != 1:
        raise err(
            f"CPU driver: {what} must be rank-1, got shape {arr.shape}",
            fix="pass a flat column",
        )
    return arr


def _as_pa_string(values, err):
    """Bulk string view for encode_pattern (Arrow zero-copy when input is
    already an Arrow string column; one C-speed bulk copy from numpy <U)."""
    if not _HAS_PA:
        raise err(
            "CPU driver: encode_pattern needs pyarrow for bulk strings",
            fix="install pyarrow or pass small lists (fallback path)",
        )
    if isinstance(values, pa.ChunkedArray):
        s = values.combine_chunks()
    elif isinstance(values, pa.Array):
        s = values
    elif isinstance(values, np.ndarray) and values.dtype.kind == "U":
        s = pa.array(values)
    elif isinstance(values, np.ndarray) and values.dtype.kind == "O":
        try:
            s = pa.array(values, type=pa.string())
        except (pa.ArrowInvalid, pa.ArrowTypeError, TypeError) as e:
            raise err(
                f"CPU driver: encode_pattern needs a string column, got object mix ({e})",
                fix="pass prefix+int strings or None (nullable), never raw numbers",
            ) from None
    elif isinstance(values, (list, tuple)):
        try:
            s = pa.array(values, type=pa.string())
        except (pa.ArrowInvalid, pa.ArrowTypeError, TypeError) as e:
            raise err(
                f"CPU driver: encode_pattern needs a string column ({e})",
                fix="pass prefix+int strings or None (nullable), never raw numbers",
            ) from None
    else:
        raise err(
            f"CPU driver: encode_pattern needs a string column, got {type(values).__name__}",
            fix="pass a numpy <U / arrow string / list[str|None] column",
        )
    if not (pa.types.is_string(s.type) or pa.types.is_large_string(s.type)):
        raise err(
            f"CPU driver: encode_pattern needs a string column, got {s.type}",
            fix="encode categoricals as prefix+int strings first",
        )
    return s


def _encode_pattern_vec(values, prefix, err):
    """Generic prefix+int -> (codes int32, validity bool, width|None). Bulk.

    Contract: exact prefix match; numeric body strictly optional '-' +
    digits (whitespace/underscore forms -> invalid, no silent coercion);
    int32 overflow -> explicit error (no silent wrap);
    non-matching/None -> invalid (None-equivalent), never an error.
    Width sidecar = max digit-width of valid rows; lossless restore
    f"{prefix}{code:0{width}d}" is exact for fixed-width patterns.
    """
    if _HAS_PA:
        s = _as_pa_string(values, err)
        n = len(s)
        codes = np.zeros(n, dtype=np.int32)
        valid = np.zeros(n, dtype=bool)
        width = None
        if n == 0:
            return codes, valid, width
        starts = pc.fill_null(pc.starts_with(s, pattern=prefix), False)
        nbytes = len(prefix.encode("utf-8"))
        suffix = pc.utf8_slice_codeunits(s, start=nbytes)
        # Sign-aware digit core: optional single leading '-' stripped, then
        # ALL-ASCII-decimal + non-empty (regex-free: ~13x faster than RE2).
        neg = pc.fill_null(pc.starts_with(suffix, pattern="-"), False)
        core = pc.if_else(neg, pc.utf8_slice_codeunits(suffix, start=1), suffix)
        ok_digits = pc.fill_null(pc.ascii_is_decimal(core), False)
        ok_len = pc.fill_null(pc.greater(pc.utf8_length(core), 0), False)
        ok = pc.and_(pc.and_(starts, ok_digits), ok_len)
        ok_np = ok.to_numpy(zero_copy_only=False)
        idx = np.nonzero(ok_np)[0]
        if idx.size:
            # Width recorded for lossless restore of fixed-width patterns
            # (H2O id%03d/id%010d); variable-width bodies stay valid, the
            # sidecar keeps max width and decode pads explicitly (documented).
            core_len = pc.utf8_length(core).to_numpy(zero_copy_only=False)
            width = int(core_len[idx].max())
        if idx.size:
            safe = pc.if_else(ok, suffix, pa.scalar("0"))
            try:
                ints = pc.cast(safe, pa.int32(), safe=True)
            except pa.ArrowInvalid as e:
                raise err(
                    f"CPU driver: encode_pattern int32 overflow for prefix '{prefix}': {e}",
                    fix="use a wider code dtype path or shorter pattern ints",
                ) from None
            codes_all = ints.to_numpy(zero_copy_only=False)
            codes[idx] = codes_all[idx]
            valid[idx] = True
        return codes, valid, width
    # No-pyarrow path: pure-NumPy vectorized bulk encode (no per-row Python
    # loop at any N). Contract mirrors the Arrow branch exactly: exact prefix
    # match; numeric body = optional single '-' + non-empty ASCII digits
    # (non-ASCII decimals rejected, same as ascii_is_decimal); int32 overflow
    # raises; non-matching/None/non-str -> invalid. Work:
    #   1. normalize to 1-D object (C-speed, one pass, no list() blowup);
    #   2. None mask (elementwise C loop);
    #   3. one astype('<U') (C loop) + zero-copy uint32 codepoint view;
    #   4. prefix/body/digit validation as integer matrix masks;
    #   5. values via vectorized Horner in int64 (exact: non-negative partials
    #      bounded by the final magnitude, <=18 digits always fit; >=19 digits
    #      always overflow int32 -> explicit error, same as safe Arrow cast).
    # Width sidecar = max digit-width of valid rows (codepoints, same unit as
    # Arrow utf8_length). <U input skips the str-identity check (provably all
    # str); object/list input checks it via one elementwise compare.
    if not isinstance(values, (np.ndarray, list, tuple)):
        try:
            values = list(values)
        except TypeError:
            raise err(
                f"CPU driver: encode_pattern needs a string column, got {type(values).__name__}",
                fix="pass a numpy <U / list[str|None] column",
            ) from None
    arr = np.asarray(values, dtype=object)
    if arr.ndim != 1:
        raise err(
            f"CPU driver: encode_pattern needs a rank-1 column, got shape {arr.shape}",
            fix="pass a flat string column",
        )
    n = arr.size
    codes = np.zeros(n, dtype=np.int32)
    valid = np.zeros(n, dtype=bool)
    width = None
    if n == 0:
        return codes, valid, width
    try:
        nonnull = np.asarray(arr != None, dtype=bool)  # noqa: E711 -- elementwise C loop
    except TypeError as e:
        raise err(
            f"CPU driver: encode_pattern needs a string column (exotic scalars: {e})",
            fix="pass prefix+int strings or None (nullable), never raw numbers",
        ) from None
    if not bool(nonnull.any()):
        return codes, valid, width
    s = arr[nonnull]
    try:
        U = s.astype("U")
    except (TypeError, ValueError) as e:
        raise err(
            f"CPU driver: encode_pattern needs a string column ({e})",
            fix="pass prefix+int strings or None (nullable), never raw numbers",
        ) from None
    if isinstance(values, np.ndarray) and values.dtype.kind == "U":
        is_str = np.ones(s.size, dtype=bool)
    else:
        try:
            is_str = np.asarray(s == U, dtype=bool)
        except TypeError as e:
            raise err(
                f"CPU driver: encode_pattern needs a string column (exotic scalars: {e})",
                fix="pass prefix+int strings or None (nullable), never raw numbers",
            ) from None
    if not bool(is_str.any()):
        return codes, valid, width
    Uc = U[is_str]
    Lc = np.char.str_len(Uc)
    W = int(U.itemsize // 4)
    C = Uc.view(np.uint32).reshape(Uc.size, W)
    P = len(prefix)
    if P > W:
        return codes, valid, width  # no row can even hold the prefix
    pfx = np.array([ord(c) for c in prefix], dtype=np.uint32)
    prefix_ok = (Lc >= P) & np.all(C[:, :P] == pfx, axis=1)
    body_len = np.where(prefix_ok, Lc - P, 0)
    has_body = body_len >= 1
    sign = has_body & (C[:, P] == np.uint32(45))
    core_start = P + sign.astype(np.int64)
    core_len = np.where(has_body, body_len - sign.astype(np.int64), 0)
    has_core = core_len >= 1
    JR = np.arange(W)
    valid_pos = (JR >= core_start[:, None]) & (JR < (core_start + core_len)[:, None])
    dig = (C >= np.uint32(48)) & (C <= np.uint32(57))
    valid_c = has_core & np.all(dig | ~valid_pos, axis=1)
    if bool(valid_c.any()):
        clen_v = core_len[valid_c]
        if bool((clen_v >= 19).any()):
            bad = Uc[is_str][valid_c][np.nonzero(clen_v >= 19)[0][0]]
            raise err(
                f"CPU driver: encode_pattern int32 overflow for value '{bad}'",
                fix="use a wider code dtype path or shorter pattern ints",
            )
        # Vectorized Horner over absolute codepoint columns (W vector steps,
        # no N loop). Each row's core is contiguous and columns ascend, so a
        # masked per-column update keeps digit order per row; where() discards
        # inactive columns (both branches evaluated, garbage never scattered).
        Cv = C[valid_c]
        cstart_v = core_start[valid_c]
        clen_all = core_len[valid_c]
        pos_v = (JR >= cstart_v[:, None]) & (JR < (cstart_v + clen_all)[:, None])
        mag = np.zeros(valid_c.sum(), dtype=np.int64)
        for j in range(W):
            step = np.where(
                pos_v[:, j], (Cv[:, j].astype(np.int64) - np.int64(48)), np.int64(0))
            mag = np.where(pos_v[:, j], mag * np.int64(10) + step, mag)
        neg_v = sign[valid_c]
        over = (~neg_v & (mag > np.int64(2 ** 31 - 1))) | (neg_v & (mag > np.int64(2 ** 31)))
        if bool(over.any()):
            bad = Uc[is_str][valid_c][np.nonzero(over)[0][0]]
            raise err(
                f"CPU driver: encode_pattern int32 overflow for value '{bad}'",
                fix="use a wider code dtype path or shorter pattern ints",
            )
        value = np.where(neg_v, -mag, mag).astype(np.int32)
        full_idx = np.nonzero(nonnull)[0][np.nonzero(is_str)[0][np.nonzero(valid_c)[0]]]
        codes[full_idx] = value
        valid[full_idx] = True
        width = int(clen_v.max())
    return codes, valid, width


def _text_norm(values, err):
    """Shared TEXT normalization: 1-D str|None column -> (n, full_idx, U).

    full_idx: positions of valid str rows; U: <U array of those rows.
    Non-str scalars -> explicit error (no silent coercion, same rule as
    dictionary_encode). None -> invalid (DELTA-3), never an error.
    Dict ENC shapes never reach here (each op routes them to its D-scale
    path first); a stray dict is an explicit error, never a key-list.
    """
    if isinstance(values, dict):
        raise err(
            "CPU driver: TEXT op got a dict carrier (ENC shape or mapping).",
            fix="pass the flat str column, or route ENC shapes via the op's "
            "dictionary path (text_contains / text_regex_replace)",
        )
    if not isinstance(values, (np.ndarray, list, tuple)):
        try:
            values = list(values)
        except TypeError:
            raise err(
                f"CPU driver: TEXT op needs a string column, got {type(values).__name__}",
                fix="pass a numpy <U / list[str|None] column",
            ) from None
    arr = np.asarray(values, dtype=object)
    if arr.ndim != 1:
        raise err(
            f"CPU driver: TEXT op needs a rank-1 column, got shape {arr.shape}",
            fix="pass a flat string column",
        )
    n = arr.size
    if n == 0:
        return 0, np.zeros(0, dtype=np.int64), np.zeros(0, dtype="U1")
    try:
        nonnull = np.asarray(arr != None, dtype=bool)  # noqa: E711 -- elementwise C loop
    except TypeError as e:
        raise err(
            f"CPU driver: TEXT op needs a string column (exotic scalars: {e})",
            fix="pass str or None per row, never raw numbers",
        ) from None
    if not bool(nonnull.any()):
        return n, np.zeros(0, dtype=np.int64), np.zeros(0, dtype="U1")
    s = arr[nonnull]
    try:
        U = s.astype("U")
    except (TypeError, ValueError) as e:
        raise err(
            f"CPU driver: TEXT op needs a string column ({e})",
            fix="pass str or None per row, never raw numbers",
        ) from None
    if isinstance(values, np.ndarray) and values.dtype.kind == "U":
        is_str = np.ones(s.size, dtype=bool)
    else:
        try:
            is_str = np.asarray(s == U, dtype=bool)
        except TypeError as e:
            raise err(
                f"CPU driver: TEXT op needs a string column (exotic scalars: {e})",
                fix="pass str or None per row, never raw numbers",
            ) from None
    if not bool(is_str.all()):
        bad = s[np.nonzero(~is_str)[0][0]]
        raise err(
            f"CPU driver: TEXT op needs a string column, got "
            f"{type(bad).__name__} value {bad!r}",
            fix="pass str or None per row, never raw numbers",
        )
    full_idx = np.nonzero(nonnull)[0]
    return n, full_idx, U


def _text_data_offs(U):
    """Valid-row strs -> (data, offs) for the data+offs ABI (bulk, no per-row loop).

    Arrow path: one C-speed bulk transcode <U/object -> UTF-8 + zero-copy
    buffer views (no .tolist(), no per-row .encode, no b"".join, no cumsum).
    Byte-identical to build_text_buffers(U.tolist()). No-pyarrow path keeps
    the old prep verbatim (fallback/WASM parity). True zero-copy from <U is
    impossible (UCS4 4B/char layout); the remaining copy is the mandatory
    UTF-8 transcode, done once in C++.
    """
    if _HAS_PA:
        bufs = pa.array(U).buffers()
        return bufs[2], np.ascontiguousarray(
            np.frombuffer(bufs[1], dtype=np.int32))
    return _native_build_text(list(U))


def _native_text_length(U, data_offs=None):
    """Native TEXT length over valid-row U (<U array, no tolist); None -> reference owns it."""
    try:
        if _text_available():
            data, offs = data_offs if data_offs is not None else _text_data_offs(U)
            return _native_text_len(data, offs)
    except Exception:  # noqa: BLE001 -- fallback owns it
        pass
    return None


def _native_text_contains(U, substr):
    """Native TEXT contains over valid-row U (<U array, no tolist); None -> reference owns it."""
    try:
        if _text_available():
            data, offs = _text_data_offs(U)
            return _native_text_hit(data, offs, substr)
    except Exception:  # noqa: BLE001 -- fallback owns it
        pass
    return None


def _native_text_affix(U, needle, kind):
    """Native TEXT affix/equals over valid-row U (<U array, no tolist); None -> reference owns it."""
    try:
        if _text_available():
            data, offs = _text_data_offs(U)
            if kind == "startswith":
                return _native_text_head(data, offs, needle)
            if kind == "endswith":
                return _native_text_tail(data, offs, needle)
            return _native_text_eq(data, offs, needle)
    except Exception:  # noqa: BLE001 -- fallback owns it
        pass
    return None


def _text_length_vec(values, err):
    """TEXT length (code points, NOT bytes) -> (lens int32[N], valid bool[N]).

    Native first (Rust nf_text_length over UTF-8 buffers); numpy
    np.char.str_len reference owns every native failure. None/non-str
    rows -> 0 + invalid (DELTA-3), never an error. Dictionary ENC
    shapes run the D-scale path (length over D uniques once, numeric
    broadcast over codes); flat columns keep the verbatim path below.
    Zero-copy: header-only split (no strings list) + buffer-direct
    Arrow scan (no eager full-body decode); strings materialize only
    on the numpy fallback.
    """
    hdr = _dict_header(values)
    if hdr is not None:
        ca, row_valid, data, offs, d = hdr
        n = int(ca.size)
        lens = np.zeros(n, dtype=np.int32)
        if d == 0 or not bool(row_valid.any()):
            return lens, np.ascontiguousarray(row_valid)
        dl = None
        arr = _dict_arrow_array(data, offs, d)
        if arr is not None:
            try:
                m = pc.utf8_length(arr).to_numpy(zero_copy_only=False)
                dl = np.ascontiguousarray(
                    np.asarray(m, dtype=np.int32))
            except Exception:  # noqa: BLE001 -- numpy fallback owns it
                dl = None
        if dl is None:
            full = _dict_column_parts(values)
            if full is not None:
                dl = np.ascontiguousarray(
                    np.char.str_len(np.asarray(full[0], dtype=str)),
                    dtype=np.int32)
        if dl is not None:
            ix = np.nonzero(row_valid)[0]
            lens[ix] = dl[ca[ix].astype(np.intp)]
            return lens, np.ascontiguousarray(row_valid)
        # else: unusable dict shape after all -> flat path owns it (as before)
    n, full_idx, U = _text_norm(values, err)
    lens = np.zeros(n, dtype=np.int32)
    valid = np.zeros(n, dtype=bool)
    if full_idx.size == 0:
        return lens, valid
    got = _native_text_length(U)
    if got is None:
        got = np.char.str_len(U).astype(np.int32)
    lens[full_idx] = np.ascontiguousarray(got, dtype=np.int32)
    valid[full_idx] = True
    return lens, valid


def _dict_header(values):
    """ENC header split -> (codes int32[N], row_valid, data, offs, d) or None.

    No strings-list materialization (40ms/2.6M @10M): D-scale Arrow
    consumers scan buffers directly; strings are built lazily only on
    the numpy fallback. TEXT-shape validation matches
    _dict_column_parts exactly (non-TEXT dicts and malformed offset
    shapes -> None, caller keeps its flat path verbatim).
    """
    if not isinstance(values, dict):
        return None
    codes = values.get("codes")
    if codes is None:
        return None
    body = values.get("dictionary")
    dvals = values.get("values")
    data = offs = None
    if body is not None:
        data = getattr(body, "utf8_data", None)
        if data is None:
            data = getattr(body, "data", None)
        offs = getattr(body, "offsets", None)
    if data is None or offs is None:
        data = values.get("utf8_data") or values.get("data")
        offs = values.get("offsets")
    d = None
    if isinstance(dvals, (list, tuple)):
        if len(dvals) == 0:
            d = 0
        elif all(isinstance(x, str) for x in dvals[:8]):
            d = len(dvals)
        else:
            return None  # non-TEXT (e.g. int64) dict: flat path owns the error
    if d is None:
        if data is None or offs is None or not isinstance(data, (bytes, bytearray)):
            return None  # not an ENC shape: flat path owns it
        try:
            o = np.asarray(offs, dtype=np.int32)
            if o.size == 0 or int(o[0]) != 0 or int(o[-1]) != len(data):
                return None
            if bool((o[1:] < o[:-1]).any()):
                return None
            d = int(o.size) - 1
        except (UnicodeDecodeError, ValueError):
            return None
    ca = np.ascontiguousarray(np.asarray(codes, dtype=np.int32))
    n = int(ca.size)
    row_valid = (ca >= 0) & (ca < d) if d > 0 else np.zeros(n, dtype=bool)
    row_valid = np.ascontiguousarray(row_valid)
    vma = values.get("validity")
    if vma is not None:
        vma = np.asarray(vma, dtype=bool)
        if vma.size == n:
            row_valid = row_valid & vma
    return ca, row_valid, data, offs, d


def _dict_arrow_array(data, offs, d):
    """Zero-copy Arrow string array over dictionary body buffers or None.

    No eager full-body UTF-8 decode (675ms/302MB @10M): ENC bodies are
    valid UTF-8 by construction and Arrow validates during the scan;
    any failure returns None and the caller keeps its numpy fallback
    (which owns every error explicitly). Buffers wrap by reference
    (bytes/bytearray/int32-contiguous pass without copy).
    """
    if not _HAS_PA:
        return None
    if not isinstance(data, (bytes, bytearray)):
        return None
    if offs is None or d <= 0:
        return None
    try:
        o = np.asarray(offs, dtype=np.int32)
        if o.size != d + 1 or int(o[0]) != 0 or int(o[-1]) != len(data):
            return None
        if bool((o[1:] < o[:-1]).any()):
            return None
        o = np.ascontiguousarray(o)
        return pa.Array.from_buffers(pa.string(), d,
                                     [None, pa.py_buffer(o),
                                      pa.py_buffer(data)])
    except Exception:  # noqa: BLE001 -- numpy fallback owns it
        return None


def _dict_bytescan(data, offs, d, substr):
    """Native byte-substring scan over (data, offs) -> bool[D] or None.

    Byte search == code-point contains for valid UTF-8 (self-synchronizing);
    ENC bodies arrive valid from dictionary_encode. Zero-copy read views, no
    per-string objects, no UTF-8 re-validation pass. Any doubt (native
    unavailable, malformed offsets, matcher error) -> None: Arrow lane owns
    it next. Lanes: (1) Rust nf_text_contains via _lib.native_cpu
    (ctypes ABI, bit-exact vs the retired JIT lane, ~9.5x over numpy on
    100k/seed-42 parity probe); (2) Arrow match_substring; (3) numpy
    char.find oracle. Generic over needle length and D.
    """
    try:
        o = np.ascontiguousarray(np.asarray(offs, dtype=np.int32))
        if o.size != int(d) + 1 or int(o[0]) != 0:
            return None
        if int(o[-1]) != len(data) or bool((o[1:] < o[:-1]).any()):
            return None
        nb = substr.encode("utf-8")
        if len(nb) == 0:
            return np.ones(int(d), dtype=bool)
        try:
            from _lib.native_cpu import text_contains_buffers as _tcb
        except ImportError:
            return None
        try:
            out = _tcb(data, o, nb)
        except RuntimeError:
            return None
        return np.ascontiguousarray(np.asarray(out, dtype=bool))
    except Exception:  # noqa: BLE001 -- Arrow lane owns it
        return None


def _dict_column_parts(values):
    """ENC-shape split -> (strings[D], codes int32[N], row_valid, data, offs).

    Accepts (a) ENC output {codes, dictionary body|values[D], validity}
    and (b) raw body dict {utf8_data|data, offsets, codes, validity}.
    Row validity = codes in range AND ENC validity (DELTA-3).
    Returns None when values is not a TEXT dict ENC shape: non-dict
    carriers, missing codes, non-TEXT (e.g. int64) dictionaries and
    malformed bodies all return None and the caller keeps its flat
    path (which owns every error explicitly). Self-contained (no
    cross-Extension import).
    """
    hdr = _dict_header(values)
    if hdr is None:
        return None
    ca, row_valid, data, offs, _d = hdr
    dvals = values.get("values")
    strings = None
    if isinstance(dvals, (list, tuple)):
        strings = [] if len(dvals) == 0 else list(dvals)
    if strings is None:
        try:
            o = np.ascontiguousarray(np.asarray(offs, dtype=np.int32))
            mv = memoryview(bytes(data))
            strings = [bytes(mv[int(a):int(b)]).decode("utf-8")
                       for a, b in zip(o[:-1].tolist(), o[1:].tolist())]
        except (UnicodeDecodeError, ValueError):
            return None
    return strings, ca, row_valid, data, offs


def _dict_contains_codes(values, substr):
    """D-scale contains over ENC shapes -> (hit, valid) or None.

    String work happens on D unique strings only (native byte-scan first,
    Arrow vector second, one numpy pass fallback), broadcast to rows via
    numeric fancy-indexing over codes (no Python loop over N). Row validity =
    codes in range AND ENC validity; invalid rows never match (3VL).
    Returns None when values is not a dict ENC shape (caller keeps the
    flat path verbatim). Self-contained (no cross-Extension import).
    Zero-copy: header-only split (no strings list) + buffer-direct
    scans (no eager full-body decode); strings materialize only
    on the numpy fallback.
    """
    hdr = _dict_header(values)
    if hdr is None:
        return None
    ca, row_valid, data, offs, d = hdr
    n = int(ca.size)
    hit = np.zeros(n, dtype=bool)
    if substr == "":
        hit[row_valid] = True
        return hit, row_valid
    if d == 0:
        return hit, row_valid
    allow = _dict_bytescan(data, offs, d, substr)
    if allow is None:
        arr = _dict_arrow_array(data, offs, d)
        if arr is not None:
            try:
                m = pc.match_substring(arr, substr).to_numpy(zero_copy_only=False)
                allow = np.ascontiguousarray(np.asarray(m, dtype=bool))
            except Exception:  # noqa: BLE001 -- numpy fallback owns it
                allow = None
    if allow is None:
        full = _dict_column_parts(values)
        if full is None:
            return None  # not a usable dict shape: flat path owns the error
        try:
            allow = (np.char.find(np.asarray(full[0], dtype=str), substr) != -1)
        except (TypeError, ValueError):
            return None  # non-str dictionary: flat path owns the error
        allow = np.ascontiguousarray(allow, dtype=bool)
    ix = np.nonzero(row_valid)[0]
    if ix.size > 0:
        hit[ix] = allow[ca[ix].astype(np.intp)]
    return hit, row_valid


def _text_contains_vec(values, substr, err):
    """TEXT contains (UTF-8 substring, case-sensitive) -> (hit, valid).

    Empty substr matches every valid row. Invalid rows never match
    (3VL). Dictionary ENC shapes run the D-scale path (string work on D
    uniques, numeric broadcast over codes); flat columns keep the
    native-first verbatim path below.
    """
    if not isinstance(substr, str):
        raise err(
            f"CPU driver: text_contains substr must be str, got {type(substr).__name__}",
            fix="pass a str literal",
        )
    via_dict = _dict_contains_codes(values, substr)
    if via_dict is not None:
        return via_dict
    n, full_idx, U = _text_norm(values, err)
    hit = np.zeros(n, dtype=bool)
    valid = np.zeros(n, dtype=bool)
    if full_idx.size == 0:
        return hit, valid
    got = _native_text_contains(U, substr)
    if got is None:
        if substr == "":
            got = np.ones(full_idx.size, dtype=np.uint8)
        else:
            got = (np.char.find(U, substr) != -1).astype(np.uint8)
    hit[full_idx] = np.ascontiguousarray(got, dtype=np.uint8).astype(bool)
    valid[full_idx] = True
    return hit, valid


def _dict_affix_codes(values, needle, kind):
    """D-scale startswith/endswith/equals over ENC shapes -> (hit, valid).

    String work happens on the D unique strings only, broadcast to rows via
    numeric fancy-indexing over codes (no Python loop over N). Row validity =
    codes in range AND ENC validity; invalid rows never match (3VL).
    Returns None when values is not a TEXT dict ENC shape (caller keeps the
    flat path verbatim). Zero-copy header split; strings materialize only
    for the D side.
    """
    hdr = _dict_header(values)
    if hdr is None:
        return None
    ca, row_valid, _data, _offs, d = hdr
    n = int(ca.size)
    hit = np.zeros(n, dtype=bool)
    if d == 0 or not bool(row_valid.any()):
        return hit, row_valid
    parts = _dict_column_parts(values)
    if parts is None:
        return None
    try:
        strings = np.asarray(parts[0], dtype=str)
    except (TypeError, ValueError):
        return None  # non-str dictionary: flat path owns the error
    if kind == "startswith":
        allow = np.char.startswith(strings, needle)
    elif kind == "endswith":
        allow = np.char.endswith(strings, needle)
    else:
        allow = strings == needle
    allow = np.ascontiguousarray(allow, dtype=bool)
    ix = np.nonzero(row_valid)[0]
    if ix.size > 0:
        hit[ix] = allow[ca[ix].astype(np.intp)]
    return hit, row_valid


def _text_affix_vec(values, needle, kind, err):
    """TEXT startswith/endswith/equals -> (hit, valid). Native first."""
    if not isinstance(needle, str):
        raise err(
            f"CPU driver: text_{kind} needle must be str, got {type(needle).__name__}",
            fix="pass a str literal",
        )
    via_dict = _dict_affix_codes(values, needle, kind)
    if via_dict is not None:
        return via_dict
    n, full_idx, U = _text_norm(values, err)
    hit = np.zeros(n, dtype=bool)
    valid = np.zeros(n, dtype=bool)
    if full_idx.size == 0:
        return hit, valid
    got = _native_text_affix(U, needle, kind)
    if got is None:
        if kind == "startswith":
            got = np.char.startswith(U, needle).astype(np.uint8)
        elif kind == "endswith":
            got = np.char.endswith(U, needle).astype(np.uint8)
        else:
            got = (U == needle).astype(np.uint8)
    hit[full_idx] = np.ascontiguousarray(got, dtype=np.uint8).astype(bool)
    valid[full_idx] = True
    return hit, valid


def _text_regex_replace_vec(values, pattern, repl, err):
    """TEXT regexp_replace -> (out object[N], valid bool[N]).

    CPU-only v2: dictionary fast path (D-scale regex + codes broadcast)
    + flat list-comprehension fallback.

    DuckDB regexp_replace parity (frozen): first match only, backrefs,
    empty-pattern-at-0, case-sensitive. Invalid (None/non-str)
    rows -> None + invalid (DELTA-3), never a match, never an
    error. Bad pattern -> explicit error (never silent NULL).
    pattern/repl must be str (else explicit error).

    Dictionary fast path: if values is a dict with utf8_data+offsets+codes
    (DictionaryBody representation), decode D unique strings, apply regex
    to D only, broadcast result via numpy fancy-indexing over codes.
    Flat fallback: list comprehension over object array (eliminates
    per-row np.asarray overhead and explicit loop index).
    """
    import re as _re
    import time as _t
    _tv = _t.perf_counter()
    if not isinstance(pattern, str):
        raise err(
            f"CPU driver: text_regex_replace pattern must be str, got {type(pattern).__name__}",
            fix="pass a str literal",
        )
    if not isinstance(repl, str):
        raise err(
            f"CPU driver: text_regex_replace repl must be str, got {type(repl).__name__}",
            fix="pass a str literal",
        )
    try:
        rx = _re.compile(pattern)
    except _re.error as e:
        raise err(
            f"CPU driver: text_regex_replace bad pattern {pattern!r}: {e}",
            fix="pass a valid Python/DuckDB-compatible regex",
        ) from None
    _tv_ms = (_t.perf_counter() - _tv) * 1000

    # --- Dictionary fast path: D-scale regex, broadcast via codes ---
    # Accepts (a) raw body dict {utf8_data|data, offsets, codes, validity}
    # and (b) ENC output {codes, values[D list], dictionary body, validity}.
    # String work happens on values[D] only, never on rows[N]; broadcast
    # to rows is numeric fancy-indexing over codes (no Python loop over N).
    _dd = _do = _dc = _dv = None
    _dvals = None
    if isinstance(values, dict):
        if "dictionary" in values and "codes" in values:
            _body = values.get("dictionary")
            _dd = getattr(_body, "utf8_data", None)
            if _dd is None:
                _dd = getattr(_body, "data", None)
            _do = getattr(_body, "offsets", None)
            _dc = values.get("codes")
            _dv = values.get("validity")
            _vv = values.get("values")
            if isinstance(_vv, (list, tuple)) and len(_vv) > 0 and all(
                    isinstance(_x, str) for _x in _vv[:8]):
                _dvals = list(_vv)
        else:
            _dd = values.get("utf8_data") or values.get("data")
            _do = values.get("offsets")
            _dc = values.get("codes")
            _dv = values.get("validity")
    else:
        for _dk, _ok in (("utf8_data", "offsets"), ("data", "offsets")):
            _gd = getattr(values, _dk, None)
            _go = getattr(values, _ok, None)
            if _gd is not None and _go is not None:
                _dd, _do = _gd, _go
                break
        _dc = getattr(values, "codes", None)
        _dv = getattr(values, "validity", None)
    if (_dd is not None and _do is not None and _dc is not None
            and isinstance(_dd, (bytes, bytearray))) or (
            _dvals is not None and _dc is not None):
        # DECODE phase: D unique strings from values list (preferred, no
        # re-decode) or utf8 body (D-scale boundary materialization).
        _t0 = _t.perf_counter()
        _ca = np.ascontiguousarray(np.asarray(_dc, dtype=np.int32))
        _n = int(_ca.size)
        if _dvals is not None:
            _ds = _dvals
            _d = len(_ds)
        else:
            _db = bytes(_dd)
            _oa = np.ascontiguousarray(np.asarray(_do, dtype=np.int32))
            _d = int(_oa.size - 1)
            _mv = memoryview(_db)
            _ds = [bytes(_mv[int(_oa[_k]):int(_oa[_k + 1])]).decode("utf-8")
                   for _k in range(_d)]
        _td = (_t.perf_counter() - _t0) * 1000

        # MATCH phase: regex on D unique strings only
        _t0 = _t.perf_counter()
        _rd = [None] * _d
        for _k in range(_d):
            try:
                _rd[_k] = rx.sub(repl, _ds[_k], count=1)
            except _re.error as e:
                raise err(
                    f"CPU driver: text_regex_replace repl failed: {e}",
                    fix="pass a valid replacement string",
                ) from None
        _tm = (_t.perf_counter() - _t0) * 1000

        # ALLOC + OUTPUT: broadcast via codes (numpy fancy indexing)
        _t0 = _t.perf_counter()
        _out = np.empty(_n, dtype=object)
        _out[:] = None
        _val = np.zeros(_n, dtype=bool)
        _vm = (_ca >= 0) & (_ca < _d)
        if _dv is not None:
            _vma = np.asarray(_dv, dtype=bool)
            if _vma.size == _n:
                _vm = _vm & _vma
        _ix = np.nonzero(_vm)[0]
        if _ix.size > 0:
            _ra = np.empty(_d, dtype=object)
            for _k in range(_d):
                _ra[_k] = _rd[_k]
            _out[_ix] = _ra[_ca[_ix].astype(np.intp)]
            _val[_ix] = True
        _ta = (_t.perf_counter() - _t0) * 1000
        print(f"  [regex_dict] decode={_td:.3f} match={_tm:.3f} "
              f"alloc={_ta:.3f} total={_tv_ms + _td + _tm + _ta:.3f} "
              f"D={_d} N={_n}")
        return np.ascontiguousarray(_out, dtype=object), np.ascontiguousarray(_val)

    # --- Flat fallback: list comprehension (no per-row index overhead) ---
    if not isinstance(values, (np.ndarray, list, tuple)):
        try:
            values = list(values)
        except TypeError:
            raise err(
                f"CPU driver: TEXT op needs a string column, got {type(values).__name__}",
                fix="pass a numpy <U / list[str|None] column",
            ) from None
    arr = np.asarray(values, dtype=object)
    if arr.ndim != 1:
        raise err(
            f"CPU driver: TEXT op needs a rank-1 column, got shape {arr.shape}",
            fix="pass a flat string column",
        )
    n = int(arr.size)

    _t0 = _t.perf_counter()
    try:
        raw = [rx.sub(repl, v, count=1) if isinstance(v, str) else None
               for v in arr]
    except _re.error as e:
        raise err(
            f"CPU driver: text_regex_replace repl failed: {e}",
            fix="pass a valid replacement string",
        ) from None
    _tm = (_t.perf_counter() - _t0) * 1000

    _t0 = _t.perf_counter()
    out = np.empty(n, dtype=object)
    out[:] = raw
    valid = np.fromiter((r is not None for r in raw), dtype=bool, count=n)
    _ta = (_t.perf_counter() - _t0) * 1000
    print(f"  [regex_flat] match={_tm:.3f} alloc={_ta:.3f} "
          f"total={_tv_ms + _tm + _ta:.3f} N={n}")
    return np.ascontiguousarray(out, dtype=object), np.ascontiguousarray(valid)


def _group_index(keys, plan_groupby, naggs=1):
    """Grouping traversal (strategy owned by Planner, executed by groupindex).

    Private helper: returns (gi, decision, gi_ms). gi keeps the frozen shape
    {strategy, ukeys(sorted), starts|inverse, n}; decision carries the
    Planner reason; gi_ms times probe+traversal only (aggregate excluded).
    State is minimal: ukeys + starts|inverse only, never per-row index lists.
    naggs = value aggregates sharing this grouping (generic Planner
    observable for fused-state sizing).
    """
    t0 = time.perf_counter()
    gi, decision = _generic_group_index(keys, plan_groupby, naggs=naggs)
    return gi, decision, (time.perf_counter() - t0) * 1000


def _carry_result(out, bufs, carry, params, to_dict):
    """Primary internal result is ColumnCarry; dict is explicit compat only.

    bufs[out+"#carry"] always holds the carry (observable stages). bufs[out]
    holds the carry when params result='carry', else the explicit dict
    materialization (compat_threads>1 chunks the key range). Default 'dict'
    keeps the frozen output shape; hot path skips dict via result='carry'.
    """
    bufs[out + "#carry"] = carry
    if params.get("result", "dict") == "carry":
        bufs[out] = carry
        return
    try:
        ct = int(params.get("compat_threads", 1) or 1)
    except (TypeError, ValueError):
        ct = 1
    bufs[out] = to_dict(max(1, ct))


def _group_key_i64(col, err):
    """Exact int64 view of a key column for nf_group_id_sorted_i64.

    int32/int64 codes (TEXT travels as its int32 dictionary codes) widen
    exactly; uint64 flips its sign bit first so the signed view keeps the
    unsigned order. Anything else is refused by name.
    """
    a = np.asarray(col)
    if a.dtype == np.dtype(np.int64):
        return np.ascontiguousarray(a)
    if a.dtype.kind == "u" and a.dtype.itemsize == 8:
        return np.ascontiguousarray((a ^ np.uint64(1 << 63)).view(np.int64))
    if a.dtype.kind in "iu" and a.dtype.itemsize <= 4:
        return np.ascontiguousarray(a, dtype=np.int64)
    raise err(
        f"CPU driver: group key has no int64 lane: {a.dtype}",
        fix="pass int32/int64 keys (TEXT as its int32 dictionary codes)",
    )


def _native_minmax_lane(mins, maxs, found, empty, meas_dtype, kind):
    """One min/max lane in the measure's own dtype, NaN when a group is empty.

    The dense accumulator always produces int64/f64/f32 lanes with found
    flags; this maps them back to the CPU's grouped min/max contract: the
    MEASURE lane when every group has a row, and f64 with NaN for an empty
    group (the accepted `_empty_as_nan` rule) otherwise.
    """
    is_min = kind == "min"
    if meas_dtype == np.dtype(np.float32):
        if empty:
            mn, mx = _native_mm_f32_f64(mins, maxs, found)
            return mn if is_min else mx
        return mins if is_min else maxs
    if meas_dtype == np.dtype(np.float64):
        return mins if is_min else maxs
    if empty:
        mn, mx = _native_mm_i64_f64(mins, maxs, found)
        return mn if is_min else mx
    lane = mins if is_min else maxs
    if meas_dtype.kind == "b":
        return np.ascontiguousarray(lane != 0)
    return np.ascontiguousarray(lane.astype(meas_dtype, copy=False))


def _native_measure_lanes(v, valid, gid, ng, ops, ddof=0):
    """One measure's dense native lanes: (sums, mins, maxs, counts, var).

    The accumulator pass runs unless the measure's ops are a subset of
    {var, std}: no output of such a measure reads sum/count/mean (the var
    kernel owns its exact moments, and the group counts come from the gid
    runs, not from this pass). sums/counts are then None and the carry
    leaves those lanes out. Otherwise sums is always produced (the carry's
    shape contract needs it even when only count/min/max were asked); the
    accumulator lane per aggregate matches the Node executor: integer
    sum/mean in int64, float sum/mean in f64, min/max in the measure lane
    (f32 stays f32, bool rides int64). var is the variance already carrying
    ddof (None unless var/std asked).
    """
    ops = set(ops)
    var_only = bool(ops) and ops <= {"var", "std"}
    kind = v.dtype.kind
    sum_lane = "i64" if kind in "iu" else "f64"
    acc = None if var_only else _native_group_accum(gid, v, valid, ng, sum_lane)
    need_mm = "min" in ops or "max" in ops
    mm_lane = ("f32" if v.dtype == np.dtype(np.float32)
               else "f64" if v.dtype == np.dtype(np.float64) else "i64")
    macc = acc if (need_mm and mm_lane == sum_lane) else (
        _native_group_accum(gid, v, valid, ng, mm_lane) if need_mm else None)
    mn = mx = None
    if need_mm:
        empty = macc["empty"] > 0
        mn = _native_minmax_lane(macc["mins"], macc["maxs"], macc["found"],
                                 empty, v.dtype, "min")
        mx = _native_minmax_lane(macc["mins"], macc["maxs"], macc["found"],
                                 empty, v.dtype, "max")
    var = None
    if "var" in ops or "std" in ops:
        var = _native_group_var(
            gid, v, valid, ng, int(ddof),
            lane=("f64" if kind == "f" else "i64"))["var"]
    return (None if acc is None else acc["sums"]), mn, mx, \
        (None if acc is None else acc["counts"]), var


def _native_group_carry(kk, vks, cols, ops_map, pv, err, tuple_keys=False,
                        ddof=0):
    """Native sorted-tuple group ids + dense aggregation (S4 kernel set).

    kk: key columns over the SAME rows (already compacted by the key
    validity), integer lanes; TEXT travels as its int32 dictionary codes
    already remapped to sorted-dictionary ranks.
    vks: measure columns; cols: their names; ops_map: {col: (ops...)}.
    pv: per-measure validity over those rows (None = all valid).
    tuple_keys: keep the (ngroups, nkeys) key matrix even for one key (the
        composite/tuple lane's key representation is a tuple, never a scalar).
    ddof: denominator offset for var/std (one number for the call).

    One stable native sort of the key tuple, nf_group_id_sorted_i64 for the
    dense ids, then one nf_group_accum_* pass per measure lane (plus the run
    count for nunique is a separate op) and one nf_group_var_* pass for a
    measure that asked var/std. Returns
    (carry, decision, gi_ms, agg_ms). No NumPy grouping: a missing symbol is
    a named error and a dtype without a lane is refused.
    """
    kk = [np.asarray(k) for k in kk]
    nkeys = len(kk)
    n = int(kk[0].size) if kk else 0
    vks = [np.asarray(v) for v in vks]
    pv = list(pv)
    if n == 0:
        uk = (np.zeros((0, nkeys), dtype=np.int64) if tuple_keys or nkeys > 1
              else np.zeros(0, dtype=np.int64))
        sums_d, mins_d, maxs_d, counts_d, vars_d = {}, {}, {}, {}, {}
        for c, v, sub in zip(cols, vks, pv):
            ops = set(ops_map[c])
            var_only = bool(ops) and ops <= {"var", "std"}
            if not var_only:
                sums_d[c] = np.zeros(0, dtype=(
                    np.int64 if v.dtype.kind in "iu" else np.float64))
                if sub is not None:
                    counts_d[c] = np.zeros(0, dtype=np.int64)
            if "min" in ops:
                mins_d[c] = np.zeros(0, dtype=v.dtype)
            if "max" in ops:
                maxs_d[c] = np.zeros(0, dtype=v.dtype)
            if "var" in ops or "std" in ops:
                vars_d[c] = np.zeros(0, dtype=np.float64)
        carry = _ColumnCarry(uk, np.zeros(0, dtype=np.int64), sums_d,
                             mins_d or None, maxs_d or None,
                             counts_d or None, vars_d or None)
        return carry, {"strategy": "native_sorted",
                       "reason": "empty input"}, 0.0, 0.0
    t0 = time.perf_counter()
    # Sort in the narrowest exact lane: an int64 key whose whole range fits
    # int32 has the same order as its int32 cast (adaptation only -- the
    # permutation itself stays in Rust).
    ksort = []
    for col in kk:
        col = np.asarray(col)
        if col.dtype == np.dtype(np.int64) and col.size:
            mn, mx = int(col.min()), int(col.max())
            if -(2 ** 31) <= mn and mx <= 2 ** 31 - 1:
                col = col.astype(np.int32)
        ksort.append(col)
    perm = _sort_perm(ksort, [False] * nkeys, None, err)
    n = int(perm.size)
    block = np.empty((nkeys, n), dtype=np.int64)
    for c, col in enumerate(kk):
        block[c] = _group_key_i64(np.asarray(col)[perm], err)
    gid, ukey_c, ng = _native_group_ids(block.reshape(-1), n, nkeys)
    if n:
        starts = np.flatnonzero(np.concatenate(
            (np.ones(1, dtype=bool), gid[1:] != gid[:-1])))
        counts = np.diff(np.append(starts, n)).astype(np.int64)
    else:
        counts = np.zeros(0, dtype=np.int64)
    gi_ms = (time.perf_counter() - t0) * 1000
    t1 = time.perf_counter()
    sums_d, mins_d, maxs_d, counts_d, vars_d = {}, {}, {}, {}, {}
    for c, v, sub in zip(cols, vks, pv):
        ops = ops_map[c]
        vs = v[perm]
        vs_valid = None if sub is None else np.asarray(sub, dtype=bool)[perm]
        sums, mn, mx, cnt, va = _native_measure_lanes(
            vs, vs_valid, gid, ng, ops, ddof)
        if sums is not None:
            sums_d[c] = sums
        if sub is not None and cnt is not None:
            counts_d[c] = cnt
        if mn is not None:
            mins_d[c] = mn
        if mx is not None:
            maxs_d[c] = mx
        if va is not None:
            vars_d[c] = va
    agg_ms = (time.perf_counter() - t1) * 1000
    uk = (np.ascontiguousarray(ukey_c.T) if tuple_keys or nkeys > 1
          else ukey_c[0])
    carry = _ColumnCarry(uk, counts, sums_d, mins_d or None,
                         maxs_d or None, counts_d or None, vars_d or None)
    dec = {"strategy": "native_sorted",
           "reason": "native key sort + nf_group_id_sorted_i64 + dense "
                     "nf_group_accum_* lanes"}
    return carry, dec, gi_ms, agg_ms


def _exact_group_sums(codes, values, ng):
    """Exact per-group int64 sums with two's-complement wrapping.

    ``np.bincount(weights=...)`` always accumulates in float64, so an int64
    measure above 2**53 silently rounds (2**60 + 1 -> 2**60). Group ids are
    sorted first (stable), each run is summed by ``np.add.reduceat`` in true
    int64 arithmetic (overflow wraps, NumPy's integer rule), and the run sums
    are scattered back to group order. Empty groups stay 0, exactly like the
    bincount lane it replaces.
    """
    codes = np.asarray(codes)
    vals = np.asarray(values, dtype=np.int64)
    ng = int(ng)
    out = np.zeros(ng, dtype=np.int64)
    if codes.size == 0:
        return out
    order = np.argsort(codes, kind="stable")
    sc = codes[order]
    starts = np.flatnonzero(np.r_[True, sc[1:] != sc[:-1]])
    out[sc[starts]] = np.add.reduceat(vals[order], starts)
    return out


def _fused_soa_by_code(k64, vcols, m, ukeys, counts_m):
    """Fused SoA multi-aggregate over resident codes (dense_by_code groups).

    One grouping traversal (counts bincount, computed once in group_index and
    carried in gi -- never recomputed here), one generic aggregate state:
    shared counts (SoA, one array) + one sums array per value column. Layout
    is SoA (separate arrays) by measurement (SoA wins over interleaved AoS on
    the 10M fused matrix), not by legacy. Mean is always derived sum/count,
    never a second pass. k64/counts_m are read-only shared working buffers
    (fresh per grouping, never caller inputs); compaction is forward-only;
    hash/unique paths keep their two-buffer flow (arbitrary permutation is
    never done in place).
    """
    k64 = np.asarray(k64)
    m = int(m)
    pos = np.asarray(ukeys, dtype=np.int64)
    counts = np.asarray(counts_m)[pos]
    sums_list = []
    for v in vcols:
        v = np.asarray(v)
        if np.issubdtype(v.dtype, np.integer):
            w = v.astype(np.int64, copy=False)
            s = _exact_group_sums(k64, w, m)[pos]
        else:
            w = v.astype(np.float64, copy=False)
            s = np.bincount(k64, weights=w, minlength=m)[pos]
        sums_list.append(s)
    return ukeys, counts, sums_list

def _fused_sums_counts(v, gi):
    """One generic state per column: exact int64 sums / float64 sums + counts.

    Single traversal of the value column (reduceat on sorted runs or bincount
    on inverse codes). Mean is always derived sum/count, never a second pass.
    """
    ng = gi["ukeys"].size
    if ng == 0:  # empty input: no groups (sorted-run ends[-1] would crash)
        zd = np.int64 if np.issubdtype(v.dtype, np.integer) else np.float64
        return np.zeros(0, dtype=zd), np.zeros(0, dtype=np.int64)
    if np.issubdtype(v.dtype, np.integer):
        w = v.astype(np.int64, copy=False)
        if gi["inverse"] is None:
            sums = np.add.reduceat(w, gi["starts"])
        else:
            sums = _exact_group_sums(gi["inverse"], w, ng)
    else:
        w = v.astype(np.float64, copy=False)
        if gi["inverse"] is None:
            sums = np.add.reduceat(w, gi["starts"])
        else:
            sums = np.bincount(gi["inverse"], weights=w, minlength=ng)
    if gi["inverse"] is None:
        ends = np.empty(gi["starts"].size, dtype=np.int64)
        ends[:-1] = gi["starts"][1:]
        ends[-1] = gi["n"]
        counts = (ends - gi["starts"]).astype(np.int64)
    else:
        counts = np.bincount(gi["inverse"], minlength=ng).astype(np.int64)
    return sums, counts


def _fused_sums_only(v, gi):
    """Sums lane only; counts are shared (computed once per grouping).

    Same sums contract as _fused_sums_counts (int64 exact / float64,
    reduceat on sorted runs, bincount on inverse codes). gi with
    inverse None requires starts (sorted_run_index shape); fused
    single-pass gi (starts None) is single-column only and never
    reaches here (caller guards).
    """
    v = np.asarray(v)
    ng = gi["ukeys"].size
    if ng == 0:
        zd = np.int64 if np.issubdtype(v.dtype, np.integer) else np.float64
        return np.zeros(0, dtype=zd)
    if np.issubdtype(v.dtype, np.integer):
        w = v.astype(np.int64, copy=False)
        if gi["inverse"] is None:
            return np.add.reduceat(w, gi["starts"])
        return _exact_group_sums(gi["inverse"], w, ng)
    w = v.astype(np.float64, copy=False)
    if gi["inverse"] is None:
        return np.add.reduceat(w, gi["starts"])
    return np.bincount(gi["inverse"], weights=w, minlength=ng)


def _group_counts(gi):
    """Shared group sizes (same math as _fused_sums_counts counts lane)."""
    ng = gi["ukeys"].size
    if ng == 0:
        return np.zeros(0, dtype=np.int64)
    if "k64" in gi and gi.get("k64") is not None:
        pos = np.asarray(gi["ukeys"], dtype=np.int64)
        return np.asarray(gi["counts_m"])[pos].astype(np.int64)
    if gi["inverse"] is None:
        ends = np.empty(gi["starts"].size, dtype=np.int64)
        ends[:-1] = gi["starts"][1:]
        ends[-1] = gi["n"]
        return (ends - gi["starts"]).astype(np.int64)
    return np.bincount(gi["inverse"], minlength=ng).astype(np.int64)


def _lex_vals(dictionary):
    """D-scale dictionary values -> [str] or None (local copy, no imports)."""
    try:
        if isinstance(dictionary, dict):
            if isinstance(dictionary.get("values"), (list, tuple)):
                return list(dictionary["values"])
            for _dk, _ok in (("utf8_data", "offsets"), ("data", "offsets")):
                if _dk in dictionary and _ok in dictionary:
                    o = np.ascontiguousarray(
                        np.asarray(dictionary[_ok], dtype=np.int32))
                    mv = memoryview(bytes(dictionary[_dk]))
                    return [bytes(mv[int(a):int(b)]).decode("utf-8")
                            for a, b in zip(o[:-1].tolist(), o[1:].tolist())]
            return None
        if isinstance(dictionary, (list, tuple)):
            return list(dictionary)
        if hasattr(dictionary, "to_list"):
            return list(dictionary.to_list())
    except (UnicodeDecodeError, ValueError, TypeError, IndexError):
        return None
    return None


def _group_minmax(v, gi, kind, dictionary=None):
    """Single-pass O(N) grouped min/max via traversal codes (C-speed).

    Reuses the grouping traversal (gi from _group_index/_routed_aggregate):
    sorted runs -> minimum/maximum.reduceat; inverse codes -> minimum.at /
    maximum.at scatter; dense_by_code (k64/m) -> dense scatter + compact.
    Validity already filtered by the caller (keep/compact); empty -> empty
    (same dtype). Dtype preserved (int32/int64/float32/float64); NaN is a
    value (minimum/maximum propagate, same as global a.min()/a.max()).
    String path (TEXT codes or str arrays): lexical rank, not raw codes --
    dictionary lexical order (argsort once, D-scale) maps codes to ranks,
    min/max runs over ranks, then maps back to the original code space;
    str arrays use their sorted-unique rank the same way. Numeric path
    below is verbatim (dictionary None + numeric dtype).
    """
    v = np.asarray(v)
    ng = gi["ukeys"].size
    if ng == 0:
        return np.zeros(0, dtype=v.dtype)
    if kind not in ("min", "max"):
        raise ValueError(f"unknown minmax kind '{kind}'")
    is_min = kind == "min"
    # String values (str arrays): lexical rank path (Q22 correctness).
    if v.dtype.kind in "USO":
        try:
            if v.size == 0:
                return np.ascontiguousarray(v[:0])
            uniq, rank = np.unique(v, return_inverse=True)
            rank = np.ascontiguousarray(rank.astype(np.int64, copy=False))
        except (TypeError, ValueError):
            rank = None
        if rank is not None:
            if "k64" in gi and gi.get("k64") is not None:
                k64 = np.asarray(gi["k64"])
                m = int(gi["m"])
                pos = np.asarray(gi["ukeys"], dtype=np.int64)
                fill = int(rank.max()) + 1 if is_min else -1
                dense = np.full(m, fill, dtype=np.int64)
                if is_min:
                    np.minimum.at(dense, k64, rank)
                else:
                    np.maximum.at(dense, k64, rank)
                return np.ascontiguousarray(uniq[dense[pos]])
            if gi["inverse"] is None:
                w = np.ascontiguousarray(rank)
                rr = (np.minimum.reduceat(w, gi["starts"]) if is_min
                      else np.maximum.reduceat(w, gi["starts"]))
                return np.ascontiguousarray(uniq[rr])
            inv = np.asarray(gi["inverse"])
            fill = int(rank.max()) + 1 if is_min else -1
            out = np.full(ng, fill, dtype=np.int64)
            if is_min:
                np.minimum.at(out, inv, rank)
            else:
                np.maximum.at(out, inv, rank)
            return np.ascontiguousarray(uniq[out])
    # Integer codes with an unsorted dictionary carrier: lexical rank over
    # the dictionary order (Q22 raw-code vs lexical fix); codes returned in
    # the original code space so decode stays valid. No dictionary (None)
    # -> legacy numeric path verbatim below.
    if dictionary is not None and v.dtype.kind in "iu":
        vals = _lex_vals(dictionary)
        if vals:
            try:
                order = np.argsort(np.array(vals, dtype=str),
                                   kind="stable").astype(np.int64)
                rank_of = np.empty(len(vals), dtype=np.int64)
                rank_of[order] = np.arange(len(vals), dtype=np.int64)
                if int(v.min()) >= 0 and int(v.max()) < len(vals):
                    rank = np.ascontiguousarray(rank_of[np.asarray(v)])
                    if "k64" in gi and gi.get("k64") is not None:
                        k64 = np.asarray(gi["k64"])
                        m = int(gi["m"])
                        pos = np.asarray(gi["ukeys"], dtype=np.int64)
                        fill = int(rank.max()) + 1 if is_min else -1
                        dense = np.full(m, fill, dtype=np.int64)
                        if is_min:
                            np.minimum.at(dense, k64, rank)
                        else:
                            np.maximum.at(dense, k64, rank)
                        back = np.ascontiguousarray(order[dense[pos]])
                        return np.ascontiguousarray(back.astype(v.dtype,
                                                               copy=False))
                    if gi["inverse"] is None:
                        w = np.ascontiguousarray(rank)
                        rr = (np.minimum.reduceat(w, gi["starts"]) if is_min
                              else np.maximum.reduceat(w, gi["starts"]))
                        return np.ascontiguousarray(
                            order[rr].astype(v.dtype, copy=False))
                    inv = np.asarray(gi["inverse"])
                    fill = int(rank.max()) + 1 if is_min else -1
                    out = np.full(ng, fill, dtype=np.int64)
                    if is_min:
                        np.minimum.at(out, inv, rank)
                    else:
                        np.maximum.at(out, inv, rank)
                    return np.ascontiguousarray(
                        order[out].astype(v.dtype, copy=False))
            except (TypeError, ValueError, IndexError):
                pass
    if "k64" in gi and gi.get("k64") is not None:
        k64 = np.asarray(gi["k64"])
        m = int(gi["m"])
        pos = np.asarray(gi["ukeys"], dtype=np.int64)
        if v.dtype.kind in "iu":
            info = np.iinfo(v.dtype)
            fill = info.max if is_min else info.min
        else:
            fill = np.inf if is_min else -np.inf
        dense = np.full(m, fill, dtype=v.dtype)
        if is_min:
            np.minimum.at(dense, k64, v)
        else:
            np.maximum.at(dense, k64, v)
        return np.ascontiguousarray(dense[pos])
    if gi["inverse"] is None:
        w = np.ascontiguousarray(v)
        return np.ascontiguousarray(
            np.minimum.reduceat(w, gi["starts"]) if is_min
            else np.maximum.reduceat(w, gi["starts"]))
    inv = np.asarray(gi["inverse"])
    if v.dtype.kind in "iu":
        info = np.iinfo(v.dtype)
        fill = info.max if is_min else info.min
    else:
        fill = np.inf if is_min else -np.inf
    out = np.full(ng, fill, dtype=v.dtype)
    if is_min:
        np.minimum.at(out, inv, v)
    else:
        np.maximum.at(out, inv, v)
    return np.ascontiguousarray(out)


def _tuple_sums(v, inverse, ng):
    """Sums lane over composite inverse codes (Q36 tuple path).

    Integer columns accumulate in true int64 (exact); float columns in
    float64 (same as bincount weights path). Vectorized single pass.
    """
    v = np.asarray(v)
    ng = int(ng)
    if ng == 0:
        zd = np.int64 if np.issubdtype(v.dtype, np.integer) else np.float64
        return np.zeros(0, dtype=zd)
    if np.issubdtype(v.dtype, np.integer):
        w = v.astype(np.int64, copy=False)
        return _exact_group_sums(inverse, w, ng)
    w = v.astype(np.float64, copy=False)
    return np.bincount(np.asarray(inverse), weights=w, minlength=ng)


def _where_ref(mask, true_v, false_v, mask_valid=None):
    """Fused row-wise select (CASE): where(mask, true, false), C-speed.

    mask: BoolMask (BitPack or bool array); mask_valid: sidecar (3VL:
    invalid mask rows select the false branch, never an error). true_v /
    false_v: equal-length value columns (any numeric/bool dtype; promotion
    follows np.where). Empty / all-true / all-false valid. Returns
    (out_values, out_valid_or_None): validity = chosen-branch validity
    per row (None iff all chosen rows valid).
    """
    m = _to_bool_array(mask)
    n = m.size
    if np.asarray(true_v).size != n or np.asarray(false_v).size != n:
        raise ValueError(
            f"where values/mask size mismatch {np.asarray(true_v).size}/"
            f"{np.asarray(false_v).size} != {n}")
    eff = m if mask_valid is None else m & np.asarray(mask_valid, dtype=bool)
    eff = np.ascontiguousarray(eff, dtype=bool)
    t = true_v.to_array() if isinstance(true_v, _BitPack) else np.asarray(true_v)
    f = false_v.to_array() if isinstance(false_v, _BitPack) else np.asarray(false_v)
    out = np.where(eff, t, f)
    return np.ascontiguousarray(out), eff


def _count_distinct_sorted_dedup(kc, vc, err):
    """COUNT DISTINCT per group: native sort + nf_group_run_count_*.

    kc/vc: compact int arrays (validity already filtered by caller).
    1. Two stable native sort passes (by value, then by key) ==
       np.lexsort((vc, kc)): rows ordered by group with the values of each
       group ascending.
    2. Dense group ids from the sorted keys (nf_group_id_sorted_i64) and the
       distinct run counts per group (nf_group_run_count_*).
    Returns (ukeys sorted int64, nunique int64, sort_ms, scan_ms).
    Empty -> empty (no-group edge, same as groupby).
    """
    kc = np.ascontiguousarray(np.asarray(kc)).ravel()
    vc = np.ascontiguousarray(np.asarray(vc)).ravel()
    n = int(kc.size)
    if n == 0:
        return (np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64),
                0.0, 0.0)
    t0 = time.perf_counter()
    perm = _sort_perm([vc], [False], None, err)
    perm = perm[_sort_perm([kc[perm]], [False], None, err)]
    sort_ms = (time.perf_counter() - t0) * 1000
    t1 = time.perf_counter()
    sk = kc[perm]
    sv = vc[perm]
    gid, ukey_c, ng = _native_group_ids(
        _group_key_i64(sk, err).reshape(1, -1), n, 1)
    lane = "i32" if vc.dtype == np.dtype(np.int32) else "i64"
    nunique = _native_group_run_count(gid, sv, ng, lane)
    scan_ms = (time.perf_counter() - t1) * 1000
    return ukey_c[0], nunique, sort_ms, scan_ms


def _unique_sorted(keys):
    """Sorted unique ascending (np.unique parity) -> int array.

    Above the shared native gate (see _UNIQUE_NATIVE_MIN) the values-only
    Rust radix kernel owns int32 keys (nf_unique_sorted_i32) and the fused
    radix unique+inverse owns int64 keys. Below the gate,
    np.unique is the oracle: it beats both the Rust radix and the old
    argsort+adjacent-dedup chain on small input (measured n=1e4: 0.10-0.91 ms
    vs 0.18-0.20 native vs 0.03-0.73 argsort; n=1e6 low cardinality: 9.8 ms
    vs 16.2 native vs 28.9 argsort; n=1e6 all-distinct: 242 ms vs 17.9
    native). Any failure -> proven np.unique owns it, EXCEPT a refused ABI:
    a stale artefact raises by name instead of selecting the mirror.
    """
    keys = np.asarray(keys)
    n = int(keys.size)
    if n == 0:
        return np.unique(keys)
    _refuse_stale_abi("unique")
    if n >= _UNIQUE_NATIVE_MIN:
        try:
            if keys.dtype == np.dtype(np.int32):
                return _native_unique_sorted(keys)
            if keys.dtype == np.dtype(np.int64):
                uk, _inv, backend = _native_unique_inv(keys)
                if backend == "native":
                    return uk
        except Exception:  # noqa: BLE001 -- fallback must never raise
            if _native_abi_refusal() is not None:
                raise
    return np.unique(keys)


_US_PER_DAY = 86_400_000_000
_US_PER_HOUR = 3_600_000_000
_US_PER_MINUTE = 60_000_000
_US_PER_SECOND = 1_000_000
#: Mirrors Semantic/IR DATETIME_COMPONENTS: the driver owns its copy of the
#: discriminator exactly like ROLLING_AGG codes.
_DATETIME_COMPONENTS = ("year", "month", "day", "hour", "minute", "second")


def _datetime_extract(values, component):
    """Calendar field of an int64 microsecond lane (S14 B3 contract section 5).

    Proleptic Gregorian, floor arithmetic (negative instants included), no
    tables and no loop: every step is a Rust map/compare/where call over the
    existing ABI, and intermediates are local so memory stays O(1) buffers.
    """
    if component not in _DATETIME_COMPONENTS:
        raise ValueError(f"unknown component {component!r}")
    x = np.ascontiguousarray(np.asarray(values).ravel())
    if x.dtype != np.dtype(np.int64):
        raise TypeError(f"needs an int64 timestamp lane, got {x.dtype}")

    def m(v, fn, s):
        return np.ascontiguousarray(_native_map(v, fn, s))

    day = m(x, "floor_div", _US_PER_DAY)
    sod = m(x, "mod", _US_PER_DAY)
    if component == "hour":
        return m(sod, "floor_div", _US_PER_HOUR)
    if component == "minute":
        return m(m(sod, "mod", _US_PER_HOUR), "floor_div", _US_PER_MINUTE)
    if component == "second":
        return m(m(sod, "mod", _US_PER_MINUTE), "floor_div", _US_PER_SECOND)
    # civil_from_days (Hinnant), every division a floor division.
    z = m(day, "add", 719468)
    era = m(z, "floor_div", 146097)
    doe = m(z, "sub", m(era, "mul", 146097))
    yoe = m(doe, "sub", m(doe, "floor_div", 1460))
    yoe = m(yoe, "add", m(doe, "floor_div", 36524))
    yoe = m(yoe, "sub", m(doe, "floor_div", 146096))
    yoe = m(yoe, "floor_div", 365)
    y0 = m(yoe, "add", m(era, "mul", 400))
    doy = m(m(m(yoe, "mul", 365), "add", m(yoe, "floor_div", 4)),
            "sub", m(yoe, "floor_div", 100))
    doy = m(doe, "sub", doy)
    mp = m(m(m(doy, "mul", 5), "add", 2), "floor_div", 153)
    if component == "year" or component == "month":
        lt10 = _native_compare(mp, 10, "<", need_valid=False)[0]
        month = _native_where(lt10, m(mp, "add", 3), m(mp, "sub", 9),
                              need_valid=False)[0]
        if component == "month":
            return month
        le2 = _native_compare(month, 2, "<=", need_valid=False)[0]
        return _native_where(le2, m(y0, "add", 1), y0, need_valid=False)[0]
    # component == "day"
    return m(m(doy, "sub", m(m(m(mp, "mul", 153), "add", 2), "floor_div", 5)),
             "add", 1)


def cpu_execute_impl(nodes, accum_dtype, canonical_dtype=None, format_error=None,
                     plan_groupby=None, plan_pack=None, check_int32_range=None,
                     grouped_distinct_hash=None, GroupedHashMiss=None):
    """execute(packets) -> {out: buffer}; packets are Planner nodes (single chunk)."""
    if canonical_dtype is None:
        # Standalone fallback (same shape as Core table); injected Core wins.
        def canonical_dtype(name):
            table = {"int32": "int32", "float32": "float32", "f32": "float32",
                      "float64": "float64", "f64": "float64"}
            if name == "bool":
                return {"logical": "bool", "width": 1}
            if isinstance(name, str) and name.startswith("enum:"):
                try:
                    w = int(name.split(":")[1])
                except (IndexError, ValueError):
                    w = -1
                if w in (1, 2, 4, 8):
                    return {"logical": name, "width": w}
            if name not in table:
                raise ValueError(f"unknown dtype '{name}'")
            return {"logical": table[name]}
    err = format_error or _fallback_err

    def as_dtype(name):
        return _as_dtype(name, canonical_dtype)

    # P4: producer-consumer map for fused pack+groupby (generic IR shapes,
    # never query names; Planner untouched). _uses counts readers of each
    # buffer; _consumer lists them. _fused_done marks groupby outs already
    # computed at their pack node; _fused_pack_outs marks pack outs with
    # no materialized packed-key buffer (single consumer fused away).
    _consumer = {}
    _uses = {}
    for _q in nodes:
        if not isinstance(_q, dict):
            continue
        for _i in (_q.get("inputs") or []):
            _uses[_i] = _uses.get(_i, 0) + 1
            _consumer.setdefault(_i, []).append(_q)
    _fused_done = set()
    _fused_pack_outs = set()
    # P5: fuse map→reduce pairs (single-consumer chain; Planner untouched).
    # When a map node's output is consumed by exactly one reduce node, the
    # intermediate buffer allocation is avoided by inlining the map into the
    # reduce handler.  Safe for any map fn × any reduce op (validity
    # propagated from map's inputs; dtype follows the original map output).
    _fused_mr_skip = set()          # map outs to skip in main loop
    _fused_mr = {}                  # reduce_out → {fn, value, map_inputs}
    for _p in nodes:
        if not isinstance(_p, dict):
            continue
        if _p.get("kernel_id", _p.get("op")) != "reduce":
            continue
        _inp = (_p.get("inputs") or [None])[0]
        if _inp is None:
            continue
        _prods = _consumer.get(_inp, [])
        if len(_prods) != 1:
            continue
        _mapn = _prods[0]
        if _mapn.get("kernel_id", _mapn.get("op")) != "map":
            continue
        # Fuse: skip map node, annotate reduce with map params.
        _fused_mr_skip.add(_mapn["out"])
        _fused_mr[_p["out"]] = {
            "fn": _mapn["params"]["fn"],
            "value": _mapn["params"].get("value"),
            "map_inputs": list(_mapn["inputs"]),
        }
    bufs = {}
    for p in nodes:
        op = p.get("kernel_id", p.get("op"))
        params = p["params"]
        # P5: skip map nodes fused into a downstream reduce.
        if op == "map" and p["out"] in _fused_mr_skip:
            continue
        if op == "series":
            dtype_name = params.get("dtype", "int32")
            if isinstance(dtype_name, str) and dtype_name.startswith("enum:"):
                # Packed-enum names validate here: bad widths raise the
                # width-specific contract (never the generic numeric error).
                width = canonical_dtype(dtype_name).get("width")
                bufs[p["out"]] = _series_packed(
                    params["values"], width, err, f"series '{p['out']}'")
            else:
                width = _packed_width(dtype_name, canonical_dtype)
                if width is not None:
                    bufs[p["out"]] = _series_packed(
                        params["values"], width, err, f"series '{p['out']}'")
                else:
                    want = as_dtype(dtype_name)
                    arr = _as_column(params["values"], want, err,
                                     f"series '{p['out']}'", check_int32_range)
                    bufs[p["out"]] = arr
            if params.get("validity") is not None:
                mask = _as_column(params["validity"], np.dtype(bool), err,
                                  f"series '{p['out']}' validity")
                if mask.size != bufs[p["out"]].size:
                    raise err(
                        f"CPU driver: series validity size {mask.size} != values {bufs[p['out']].size}",
                        fix="pass validity matching values length",
                    )
                bufs[p["out"] + "#validity"] = mask
        elif op == "encode_pattern":
            codes, valid, width = _encode_pattern_vec(
                params["values"], params["prefix"], err)
            bufs[p["out"]] = codes
            bufs[p["out"] + "#validity"] = valid
            bufs[p["out"] + "#pattern"] = {"prefix": params["prefix"], "width": width}
        elif op == "text_decode":
            # Dictionary codes -> the ENC carrier (codes + dictionary +
            # validity) in the CURRENT row space. The D-scale TEXT ops
            # (length/contains/affix) do their string work on the D uniques
            # once and broadcast over codes; no per-row Python strings are
            # materialized (S15: 1M rows over a 1000-value dictionary used
            # to build 1M objects and re-encode them to UTF-8 per op).
            # The dictionary is a bind-time param (a row-space op preserves
            # it); a VALID row must carry a code in [0, D), never an index
            # wrap.
            codes = np.asarray(bufs[p["inputs"][0]]).reshape(-1)
            valid = bufs.get(p["inputs"][0] + "#validity")
            valid = (None if valid is None
                     else np.asarray(valid, dtype=bool).reshape(-1))
            dic = list(params["dictionary"] or [])
            d = len(dic)
            bad = (codes < 0) | (codes >= d)
            if valid is not None:
                bad &= valid
            if bad.any():
                row = int(np.flatnonzero(bad)[0])
                raise err(
                    f"CPU driver: TEXT row {row} has dictionary code "
                    f"{int(codes[row])} outside [0, {d}); a valid row must "
                    "carry a real dictionary code",
                    fix="rebuild the column with dictionary_encode so the "
                        "codes index the column's own dictionary",
                )
            enc = {"codes": codes, "values": dic}
            if valid is not None:
                enc["validity"] = valid
            bufs[p["out"]] = enc
            if valid is not None:
                bufs[p["out"] + "#validity"] = valid
        elif op == "text_length":
            lens, valid = _text_length_vec(_text_arg(p, bufs, params), err)
            bufs[p["out"]] = lens
            bufs[p["out"] + "#validity"] = valid
        elif op == "text_contains":
            hit, valid = _text_contains_vec(
                _text_arg(p, bufs, params), params["substr"], err)
            bufs[p["out"]] = hit
            bufs[p["out"] + "#validity"] = valid
        elif op == "text_startswith":
            hit, valid = _text_affix_vec(
                _text_arg(p, bufs, params), params["prefix"], "startswith", err)
            bufs[p["out"]] = hit
            bufs[p["out"] + "#validity"] = valid
        elif op == "text_endswith":
            hit, valid = _text_affix_vec(
                _text_arg(p, bufs, params), params["suffix"], "endswith", err)
            bufs[p["out"]] = hit
            bufs[p["out"] + "#validity"] = valid
        elif op == "text_equals":
            hit, valid = _text_affix_vec(
                _text_arg(p, bufs, params), params["key"], "equals", err)
            bufs[p["out"]] = hit
            bufs[p["out"] + "#validity"] = valid
        elif op == "text_regex_replace":
            out, valid = _text_regex_replace_vec(
                params["values"], params["pattern"], params["repl"], err)
            bufs[p["out"]] = out
            bufs[p["out"] + "#validity"] = valid
        elif op == "pack_keys":
            ins = [bufs[i] for i in p["inputs"]]
            for arr in ins:
                if not np.issubdtype(arr.dtype, np.integer):
                    raise err(
                        "CPU driver: pack_keys needs int32 code series",
                        fix="encode categoricals to int32 codes first (encode_pattern)",
                    )
            mode = params.get("mode", "pack")
            if mode == "pack":
                if len(ins) == 1:
                    bufs[p["out"]] = ins[0].astype(np.int64, copy=False)
                else:
                    # In-place composite (E-track: 2 allocs + 5 passes instead
                    # of 3 allocs + temp chains; measured 1.8x on 10M pack).
                    # astype() defaults copy=True: fresh buffers, inputs never
                    # mutated (copy=False would alias int64 inputs -> no).
                    # The 0xFFFFFFFF mask is semantics (negative int32 keys
                    # stay bijective); dropping it collides hi bits.
                    comp = ins[0].astype(np.int64)
                    np.left_shift(comp, np.int64(32), out=comp)
                    lo = ins[1].astype(np.int64)
                    np.bitwise_and(lo, np.int64(0xFFFFFFFF), out=lo)
                    np.bitwise_or(comp, lo, out=comp)
                    bufs[p["out"]] = comp
            elif mode == "radix":
                auto = params.get("radix") is None
                rad = params.get("radix")
                _prod2 = (len(ins) == 2 and ins[0].dtype == np.int32
                          and ins[1].dtype == np.int32 and ins[0].size)
                if rad is None and not (auto and _prod2):
                    rad = [int(a.max()) + 1 for a in ins]
                if rad is not None and len(rad) != len(ins):
                    raise err(
                        f"CPU driver: pack_keys radix len {len(rad)} != inputs {len(ins)}",
                        fix="pass radix per input or radix=None for auto",
                    )
                comp = None
                if _prod2:
                    # Production int32-direct path: Planner-gated on generic
                    # observables (column minima/maxima + M2, no dataset
                    # branches); legacy int64 radix stays the fallback.
                    # Minima+maxima come from one concurrent pass (same
                    # numbers as the sequential scans); auto radix reuses
                    # the maxima, explicit radix keeps its own (maxima only
                    # re-probed for the gate, same values as before).
                    k1, k2 = ins[0], ins[1]
                    _tpack = _mt_threads()
                    if int(_tpack) > 1:
                        (_kmin1, _kmax1), (_kmin2, _kmax2) = [
                            b for b in _pool(int(_tpack)).map(
                                _mm_one, (k1, k2))]
                    else:
                        _kmin1, _kmax1 = _mm_one(k1)
                        _kmin2, _kmax2 = _mm_one(k2)
                    if auto:
                        rad = [_kmax1 + 1, _kmax2 + 1]
                    m2 = int(rad[1])
                    kmax1 = int(rad[0]) - 1 if auto else _kmax1
                    kmax2 = int(rad[1]) - 1 if auto else _kmax2
                    kmin1, kmin2 = _kmin1, _kmin2
                    if plan_pack is not None:
                        try:
                            dec = plan_pack(kmin1, kmax1, kmin2, kmax2, m2)
                        except TypeError:
                            dec = {"strategy": "radix",
                                   "reason": "plan_pack gate unavailable: "
                                             "legacy int64 radix"}
                    else:
                        dec = {"strategy": "radix",
                               "reason": "no Planner gate: legacy int64 radix"}
                    bufs[p["out"] + "#pack"] = {
                        "strategy": dec.get("strategy", "radix"),
                        "reason": dec.get("reason", "")}
                    if dec.get("strategy") == "int32_direct":
                        # P4: fused pack+groupby (single-consumer groupby
                        # sum/count/mean, generic guards inside; any doubt
                        # -> proven pack below, groupby branch verbatim).
                        _gnode = None
                        if _uses.get(p["out"], 0) == 1:
                            _cands = _consumer.get(p["out"], [])
                            if (len(_cands) == 1 and _cands[0].get(
                                    "kernel_id", _cands[0].get("op")) == "groupby"):
                                _gnode = _cands[0]
                        _fz = (_fused_pack_consume(
                            p, _gnode, k1, k2, m2, kmin1, kmax1, kmin2,
                            kmax2, bufs, plan_groupby)
                            if _gnode is not None else None)
                        if _fz is not None:
                            _uk, _cc, _ss, _gdec, _gi_ms, _ams, _cms, \
                                _mms, _tn = _fz
                            _gop = _gnode["params"].get("op", "sum")
                            if np.issubdtype(np.asarray(_ss).dtype,
                                             np.integer):
                                _ss = np.ascontiguousarray(_ss).astype(
                                    np.int64, copy=False)
                            _carry = _ColumnCarry(_uk, _cc, {"v": _ss})
                            _carry_result(
                                _gnode["out"], bufs, _carry,
                                _gnode["params"],
                                lambda ct, _gop=_gop: _carry.to_dict_flat(
                                    _gop, threads=ct))
                            bufs[_gnode["out"] + "#strategy"] = "dense_by_code"
                            bufs[_gnode["out"] + "#groupindex"] = {
                                "strategy": "dense_by_code",
                                "reason": _gdec.get("reason", "") +
                                f"; backend=native_{'mt%d' % _tn if _tn > 1 else 'st'} "
                                "fused-pack carry->dict explicit",
                                "gi_ms": _gi_ms, "agg_ms": _ams,
                                "carry_ms": _cms, "merge_ms": _mms,
                                "threads": _tn, "backend": "native_fused"}
                            bufs[p["out"] + "#pack"] = {
                                "strategy": "int32_direct",
                                "reason": dec.get("reason", "") +
                                "; fused pack+aggregate, no packed buffer"}
                            _fused_done.add(_gnode["out"])
                            _fused_pack_outs.add(p["out"])
                        else:
                            comp = _pack_i32_direct(k1, k2, m2, kmax1, kmax2,
                                                   err)
                if comp is None and p["out"] not in _fused_pack_outs:
                    comp = _pack_radix_i64(ins, rad, err)
                if p["out"] not in _fused_pack_outs:
                    bufs[p["out"]] = comp
            elif mode == "hash":
                # Generic exact path: tuple sidecar first (composite
                # groupby/groupby_multi prefer it; never an int64 scalar
                # pack as the sole grouping path). The int64 hash below
                # is a measurement baseline only: exact per-row Python
                # loop on small N, skipped on wide N where the O(N)
                # Python overhead dominates (sidecar stays exact).
                bufs[p["out"] + "#tuple_cols"] = [np.asarray(a) for a in ins]
                n = int(ins[0].size)
                if n > 65536:
                    bufs[p["out"]] = np.zeros(n, dtype=np.int64)
                else:
                    hs = np.empty(n, dtype=np.int64)
                    cols = [np.asarray(a).tolist() for a in ins]
                    for i, tup in enumerate(zip(*cols)):
                        hs[i] = hash(tup) & 0x7FFFFFFFFFFFFFFF
                    bufs[p["out"]] = hs
            else:
                raise err(
                    f"CPU driver: unknown pack_keys mode '{mode}'",
                    fix="use one of pack/radix/hash",
                )
            m = _valid_mask(bufs, *p["inputs"])
            if m is not None:
                bufs[p["out"] + "#validity"] = m
        elif op == "map":
            a = bufs[p["inputs"][0]]
            fn = params["fn"]
            b = bufs[p["inputs"][1]] if len(p["inputs"]) > 1 else params.get("value")
            if fn == "pow" and len(p["inputs"]) > 1:
                raise err(
                    "CPU driver: map pow with array exponent: '**' scalar-exp only (spec 01)",
                    fix="pass a scalar exponent",
                )
            # S8: the Rust lane is the only compute path. The wrapper raises a
            # named error for a missing symbol or an unsupported dtype -- it
            # never returns a NumPy reference result.
            r = _native_map(a, fn, b)
            bufs[p["out"]] = r.astype(a.dtype, copy=False) if fn in ("add", "sub", "mul") else r
            m = _valid_mask(bufs, *p["inputs"])
            if m is not None:
                bufs[p["out"] + "#validity"] = m
        elif op == "cast":
            # S14: explicit lane cast over the existing nf_cast_* kernels. The
            # frontend promotes an operand here instead of letting `map`
            # truncate to its left operand. Row validity is preserved.
            a = bufs[p["inputs"][0]]
            try:
                bufs[p["out"]] = _native_cast(a, params["dtype"])
            except (TypeError, ValueError) as e:
                raise err(
                    f"CPU driver: cast {e}",
                    fix="cast a numeric/bool column to "
                        "int32/int64/float32/float64/bool",
                ) from None
            v = bufs.get(p["inputs"][0] + "#validity")
            if v is not None:
                bufs[p["out"] + "#validity"] = v
        elif op == "compare":
            a = bufs[p["inputs"][0]]
            b = bufs[p["inputs"][1]] if len(p["inputs"]) > 1 else params.get("value")
            cop = params["op"]
            if cop not in ("==", "!=", "<", "<=", ">", ">="):
                raise err(
                    f"CPU driver: unknown compare op '{cop}'",
                    fix="use one of ==/!=/</<=/>/>=",
                )
            # S8: Rust compare lanes own the compute (AND-of-operands validity
            # stays on the driver's existing sidecar path).
            r, _ = _native_compare(
                a, b, cop,
                bufs.get(p["inputs"][0] + "#validity"),
                bufs.get(p["inputs"][1] + "#validity")
                if len(p["inputs"]) > 1 else None,
                need_valid=False)
            bufs[p["out"]] = _BitPack.from_bool(r)
            m = _valid_mask(bufs, *p["inputs"])
            if m is not None:
                bufs[p["out"] + "#validity"] = m
        elif op == "filter":
            a = bufs[p["inputs"][0]]
            mk = bufs[p["inputs"][1]]
            mk_valid = bufs.get(p["inputs"][1] + "#validity")
            try:
                eff = _to_bool_array(mk)
                if eff.size != a.size:
                    raise ValueError(
                        f"filter values/mask size mismatch {a.size} != {eff.size}")
                if mk_valid is not None:
                    eff = _native_mask_and(
                        eff, np.asarray(mk_valid, dtype=bool))
                # S8: native compaction only; a missing symbol or an
                # unsupported dtype raises instead of a NumPy take.
                r = _native_select(a, eff)
            except (TypeError, ValueError) as e:
                raise err(
                    f"CPU driver: filter {e}",
                    fix="pass a BoolMask (compare output) matching values length",
                ) from None
            bufs[p["out"]] = r
            v_valid = bufs.get(p["inputs"][0] + "#validity")
            if v_valid is not None:
                bufs[p["out"] + "#validity"] = _native_select(v_valid, eff)
        elif op == "mask":
            mop = params["op"]
            if mop not in ("and", "or", "not"):
                raise err(
                    f"CPU driver: unknown mask op '{mop}'",
                    fix="use one of and/or/not",
                )
            a = bufs[p["inputs"][0]]
            b = bufs[p["inputs"][1]] if len(p["inputs"]) > 1 else None
            try:
                r = _native_mask(a, b, mop)
            except (TypeError, ValueError) as e:
                raise err(
                    f"CPU driver: mask {e}",
                    fix="pass BoolMask inputs (compare outputs) of equal length",
                ) from None
            bufs[p["out"]] = r
            if mop == "not":
                # NOT preserves the input's validity (U stays U).
                m = _valid_mask(bufs, *p["inputs"])
            else:
                m = _kleene_mask_valid(bufs, p["inputs"][0],
                                       p["inputs"][1], mop)
            if m is not None:
                bufs[p["out"] + "#validity"] = m
        elif op == "where":
            if len(p["inputs"]) != 3:
                raise err(
                    f"CPU driver: where needs [mask, true, false], got {p['inputs']!r}",
                    fix="pass ir_where(out, 'm', 't', 'f')",
                )
            mk, tv, fv = (bufs[p["inputs"][0]], bufs[p["inputs"][1]],
                          bufs[p["inputs"][2]])
            mk_valid = bufs.get(p["inputs"][0] + "#validity")
            t_valid = bufs.get(p["inputs"][1] + "#validity")
            f_valid = bufs.get(p["inputs"][2] + "#validity")
            # A length-1 branch is a scalar literal and broadcasts to the
            # mask's length. The Rust where kernels index every branch by the
            # mask row, so a short branch must never reach them (it would read
            # past its allocation); materializing here is the one place that
            # knows the mask length.
            _n = int(np.asarray(mk).size)
            mk = _bcast1(mk, _n)
            tv, fv = _bcast1(tv, _n), _bcast1(fv, _n)
            mk_valid = _bcast1(mk_valid, _n)
            t_valid, f_valid = _bcast1(t_valid, _n), _bcast1(f_valid, _n)
            # The chosen-branch validity is only consumed when a branch has
            # one; otherwise the Rust side skips the whole out_valid write.
            need_ov = t_valid is not None or f_valid is not None
            try:
                # S8: Rust where lane owns the compute and the chosen-branch
                # validity; an invalid mask row takes the false branch.
                r, ov = _native_where(mk, tv, fv, mk_valid, t_valid, f_valid,
                                      need_valid=need_ov)
            except (TypeError, ValueError) as e:
                raise err(
                    f"CPU driver: where {e}",
                    fix="pass a BoolMask + equal-length true/false columns",
                ) from None
            bufs[p["out"]] = r
            if ov is not None and not bool(np.all(ov)):
                bufs[p["out"] + "#validity"] = np.ascontiguousarray(ov)
        elif op == "gather":
            a = bufs[p["inputs"][0]]
            idx = bufs[p["inputs"][1]]
            v_valid = bufs.get(p["inputs"][0] + "#validity")
            try:
                # S8: Rust gather lane owns the take (refuses out of range).
                r, ov = _native_gather(a, idx, v_valid)
            except (TypeError, ValueError) as e:
                raise err(
                    f"CPU driver: {e}",
                    fix="pass int32/int64 positions with 0 <= i < n",
                ) from None
            bufs[p["out"]] = r
            if v_valid is not None:
                bufs[p["out"] + "#validity"] = ov
        elif op == "is_null":
            # Validity as a value: the answer is a FACT per row, so the output
            # is fully valid (no sidecar) - a NULL input row answers True.
            src_name = p["inputs"][0]
            src = bufs[src_name]
            n = src.n if isinstance(src, _BitPack) else np.asarray(src).size
            valid = bufs.get(src_name + "#validity")
            if valid is None:
                bufs[p["out"]] = np.zeros(n, dtype=bool)
            else:
                bufs[p["out"]] = np.ascontiguousarray(
                    ~np.asarray(valid, dtype=bool).ravel())
        elif op == "isin":
            # Dictionary membership over int32 codes (Semantic/IR ir_isin):
            # a D-entry u8 LUT gathered by the codes (nf_gather_u8) and gated
            # by the codes' validity (nf_mask_and). Memory is O(D), never
            # O(N) beyond the two output buffers; no new ABI export.
            src_name = p["inputs"][0]
            codes = np.asarray(bufs[src_name])
            if codes.dtype != np.int32:
                raise err(
                    f"isin: input must be int32 dictionary codes, got "
                    f"{codes.dtype}",
                    fix="pass a TEXT column's codes")
            d = int(params["d"])
            ranks = [int(r) for r in params["ranks"]]
            valid = bufs.get(src_name + "#validity")
            valid = (None if valid is None
                     else np.ascontiguousarray(np.asarray(valid, dtype=bool).ravel()))
            n = int(codes.size)
            if n == 0:
                data = np.zeros(0, dtype=bool)
            elif d == 0:
                # Empty dictionary (owner decision): no entry can be a member.
                # An all-NULL column answers all-false and KEEPS its NULL
                # validity. A VALID row carrying a code is an internal
                # contract violation - a valid code would have to be in
                # [0, 0) - and is a NAMED error, never a silent all-false and
                # never an index into a zero-length LUT (none is built here).
                if valid is None:
                    bad = int(codes[0]) if n else 0
                    raise err(
                        f"isin: code {bad} is outside the dictionary (d=0)",
                        fix="pass a column whose dictionary contains its "
                            "valid codes")
                if bool(valid.any()):
                    raise err(
                        f"isin: code {int(codes[valid][0])} is outside the "
                        "dictionary (d=0)",
                        fix="pass a column whose dictionary contains its "
                            "valid codes")
                data = np.zeros(n, dtype=bool)
            else:
                lut = np.zeros(d, dtype=np.uint8)
                lut[ranks] = 1
                try:
                    data_u8, _ = _native_gather(lut, codes)
                except (TypeError, ValueError):
                    # An out-of-range code can sit on a NULL row too, where the
                    # placeholder is meaningless: retry with invalid rows
                    # zeroed, and only then is any out-of-range code a real
                    # violation on a VALID row.
                    if valid is not None:
                        codes_safe = _native_zero_invalid(codes, valid)
                        try:
                            data_u8, _ = _native_gather(lut, codes_safe)
                        except (TypeError, ValueError):
                            bad = _first_bad_code(codes_safe, d)
                            raise err(
                                f"isin: code {bad} is outside the dictionary "
                                f"(d={d})",
                                fix="pass a column whose dictionary contains "
                                    "its valid codes") from None
                    else:
                        bad = _first_bad_code(codes, d)
                        raise err(
                            f"isin: code {bad} is outside the dictionary "
                            f"(d={d})",
                            fix="pass a column whose dictionary contains its "
                                "valid codes") from None
                data = np.asarray(data_u8, dtype=np.uint8).view(np.bool_)
                if valid is not None:
                    data = _native_mask_and(data, valid)
            bufs[p["out"]] = data
            if valid is not None:
                bufs[p["out"] + "#validity"] = valid
        elif op == "datetime_extract":
            # S14 Block 3: calendar field of a timestamp (int64 us). The
            # lowering is a sequence of EXISTING native map/compare/where
            # kernels with local intermediates (never a NumPy reference
            # result, never N buffers resident at once).
            src_name = p["inputs"][0]
            try:
                bufs[p["out"]] = _datetime_extract(
                    bufs[src_name], params.get("component"))
            except (TypeError, ValueError) as e:
                raise err(
                    f"CPU driver: datetime_extract {e}",
                    fix="extract from a timestamp column "
                        "(int64 microseconds since the epoch)",
                ) from None
            v = bufs.get(src_name + "#validity")
            if v is not None:
                bufs[p["out"] + "#validity"] = v
        elif op == "sort":
            cols = [_sort_key_array(bufs[i], err, f"sort key '{i}'")
                    for i in p["inputs"]]
            desc = params.get("descending", [False] * len(cols))
            if len(desc) != len(cols):
                raise err(
                    f"CPU driver: sort descending len {len(desc)} != keys {len(cols)}",
                    fix="pass one bool per sort key",
                )
            bufs[p["out"]] = _sort_perm(cols, [bool(d) for d in desc],
                                        _valid_mask(bufs, *p["inputs"]), err)
        elif op == "slice":
            a = bufs[p["inputs"][0]]
            bufs[p["out"]] = _slice_take(a, params.get("limit"),
                                         params.get("offset", 0), err)
            v_valid = bufs.get(p["inputs"][0] + "#validity")
            if v_valid is not None:
                n = (v_valid.n if isinstance(v_valid, _BitPack)
                     else np.asarray(v_valid).size)
                off = int(params.get("offset", 0))
                if off < n:
                    lim = params.get("limit")
                    end = n if lim is None else min(n, off + int(lim))
                    bufs[p["out"] + "#validity"] = np.asarray(v_valid)[off:end]
                else:
                    bufs[p["out"] + "#validity"] = np.zeros(0, dtype=bool)
        elif op == "rolling_sum":
            # Owner-authorized contract unification (2026-12-14): the v1
            # `rolling_sum` observation semantics ARE the Window contract
            # (WINDOW_CONTRACT.md section 3) - NULL rows are skipped, a valid
            # NaN is an observation that poisons its window, and min_periods
            # counts VALID observations. The compute is the same native Rust
            # kernel `rolling_agg` uses (`nf_rolling_sum_*` with the validity
            # pointer); only the v1 output representation below differs.
            src_name = p["inputs"][0]
            if (src_name + "#dictionary" in bufs
                    or src_name + "#pattern" in bufs):
                raise err(
                    "rolling_sum on a TEXT column: v1 window is numeric only",
                    fix="aggregate a numeric column", doc="")
            if src_name + "#scaled" in bufs:
                raise err(
                    "rolling_sum on a scaled float64 column is not supported",
                    fix="pass a plain float64 column", doc="")
            src = np.asarray(bufs[src_name])
            vin = bufs.get(src_name + "#validity")
            n = int(src.shape[0])
            valid = (np.ones(n, dtype=bool) if vin is None
                     else np.asarray(vin, dtype=bool).ravel())
            w, mp = int(params["window"]), int(params["min_periods"])
            if src.dtype not in (np.int32, np.int64, np.float32, np.float64):
                raise err(
                    f"rolling_sum needs an int32/int64/float32/float64 "
                    f"column, got {src.dtype}",
                    fix="pass a numeric column", doc="")
            got = _native_rolling(src, valid, "sum", w, mp)
            if got is None:
                raise err(
                    "CPU driver: native rolling capability is missing: "
                    f"nf_rolling_* symbols not found ({_native_why()})",
                    fix="rebuild numfast-native (cargo build --release) and "
                        "point NUMFAST_NATIVE_DLL at the fresh DLL",
                    doc="")
            out, ovalid = got
            bufs[p["out"]] = _rolling_sum_v1_surface(src, out, ovalid)
        elif op == "rolling_agg":
            src_name = p["inputs"][0]
            if (src_name + "#dictionary" in bufs
                    or src_name + "#pattern" in bufs):
                raise err(
                    "rolling_agg on a TEXT column: v1 window is numeric only",
                    fix="aggregate a numeric column", doc="")
            if src_name + "#scaled" in bufs:
                raise err(
                    "rolling_agg on a scaled float64 column is not supported",
                    fix="pass a plain float64 column", doc="")
            src = np.asarray(bufs[src_name])
            vin = bufs.get(src_name + "#validity")
            n = int(src.shape[0])
            valid = (np.ones(n, dtype=bool) if vin is None
                     else np.asarray(vin, dtype=bool).ravel())
            code = int(params["agg"])
            w = int(params["window"])
            mp = int(params["min_periods"])
            if src.dtype not in (np.int32, np.int64, np.float32, np.float64):
                raise err(
                    f"rolling_agg needs an int32/int64/float32/float64 "
                    f"column, got {src.dtype}",
                    fix="pass a numeric column", doc="")
            # Window production path: native Rust kernels ONLY. A missing
            # rolling symbol is a loud capability error - never a NumPy or
            # Python fallback (WINDOW_CONTRACT.md).
            if params.get("partition"):
                part = np.asarray(bufs[p["inputs"][1]])
                got = _segmented_rolling(src, valid, _R_NAMES[code], w, mp,
                                         part, err)
            else:
                got = _native_rolling(src, valid, _R_NAMES[code], w, mp)
            if got is None:
                raise err(
                    "CPU driver: native rolling capability is missing: "
                    f"nf_rolling_* symbols not found ({_native_why()})",
                    fix="rebuild numfast-native (cargo build --release) and "
                        "point NUMFAST_NATIVE_DLL at the fresh DLL",
                    doc="")
            out, ovalid = got
            bufs[p["out"]] = out
            if not bool(ovalid.all()):
                bufs[p["out"] + "#validity"] = np.ascontiguousarray(ovalid)
        elif op in ("expanding_agg", "ewm_agg"):
            src_name = p["inputs"][0]
            if (src_name + "#dictionary" in bufs
                    or src_name + "#pattern" in bufs):
                raise err(
                    f"{op} on a TEXT column: the window is numeric only",
                    fix="aggregate a numeric column", doc="")
            if src_name + "#scaled" in bufs:
                raise err(
                    f"{op} on a scaled float64 column is not supported",
                    fix="pass a plain float64 column", doc="")
            src = np.asarray(bufs[src_name])
            vin = bufs.get(src_name + "#validity")
            n = int(src.shape[0])
            valid = (np.ones(n, dtype=bool) if vin is None
                     else np.asarray(vin, dtype=bool).ravel())
            if src.dtype not in (np.int32, np.int64, np.float32, np.float64):
                raise err(
                    f"{op} needs an int32/int64/float32/float64 column, "
                    f"got {src.dtype}",
                    fix="pass a numeric column", doc="")
            if op == "expanding_agg":
                code = int(params["agg"])
                mp = int(params["min_periods"])
                if params.get("partition"):
                    part = np.asarray(bufs[p["inputs"][1]])
                    got = _segmented_rolling(src, valid, _R_NAMES[code], None,
                                             mp, part, err)
                else:
                    # Expanding IS rolling with window = n (never below mp):
                    # [max(0, i-n+1), i] = [0, i] for every i < n.
                    got = _native_rolling(src, valid, _R_NAMES[code],
                                          max(n, mp), mp)
            else:
                got = _native_ewm(src, valid, float(params["alpha"]),
                                  bool(params["adjust"]),
                                  int(params["min_periods"]))
            if got is None:
                raise err(
                    f"CPU driver: native {op} capability is missing "
                    f"({_native_why()})",
                    fix="rebuild numfast-native (cargo build --release) and "
                        "point NUMFAST_NATIVE_DLL at the fresh DLL",
                    doc="")
            out, ovalid = got
            bufs[p["out"]] = out
            if not bool(ovalid.all()):
                bufs[p["out"] + "#validity"] = np.ascontiguousarray(ovalid)
        elif op == "shift":
            a = bufs[p["inputs"][0]]
            periods = params.get("periods", 0)
            if isinstance(periods, bool) or not isinstance(periods, int) \
                    or periods < 0:
                raise err(
                    f"CPU driver: shift needs periods>=0 int, got {periods!r}",
                    fix="pass periods>=0 (negative is explicit v1 error)",
                )
            v_valid = bufs.get(p["inputs"][0] + "#validity")
            r, rv = _shift_ref(a, v_valid, int(periods), err)
            bufs[p["out"]] = r
            if rv is not None:
                bufs[p["out"] + "#validity"] = rv
        elif op == "cumsum":
            if params:
                raise err(
                    f"CPU driver: cumsum takes no params, got {params!r}",
                    fix="pass ir_cumsum(out, inp) (always inclusive, v1)",
                )
            a = bufs[p["inputs"][0]]
            v_valid = bufs.get(p["inputs"][0] + "#validity")
            r, rv = _cumsum_ref(a, v_valid, err)
            bufs[p["out"]] = r
            if rv is not None:
                bufs[p["out"] + "#validity"] = rv
        elif op == "groupby":
            if p["out"] in _fused_done:
                continue  # P4: already computed at the pack node (fused)
            v = bufs[p["inputs"][0]]
            k = bufs[p["inputs"][1]]
            if v.size != k.size:
                raise err(
                    f"CPU driver: groupby values/keys size mismatch {v.size} != {k.size}",
                    fix="pass equal-length values and keys",
                )
            _tcols = bufs.get(p["inputs"][1] + "#tuple_cols")
            if _tcols is not None:
                # Generic tuple/composite path (Q36 4-col, CPU-only):
                # the GROUP SET is the packed key's validity (a NULL key is
                # in no group), then the native sorted-tuple ids + dense
                # aggregation with each measure's own validity. Never an
                # int64 scalar pack as sole path, never a NumPy lexsort.
                gop = params["op"]
                if gop not in ("sum", "count", "mean"):
                    raise err(
                        f"CPU driver: composite groupby op '{gop}' needs single-col keys",
                        fix="use sum/count/mean on tuple keys (min/max stay single-col)",
                    )
                m = _valid_mask(bufs, p["inputs"][1])
                keep = None if m is None else np.nonzero(np.asarray(m, dtype=bool))[0]
                ccols = [(np.asarray(c) if keep is None else np.asarray(c)[keep])
                         for c in _tcols]
                vv = np.asarray(v) if keep is None else np.asarray(v)[keep]
                _pv = _measure_masks(bufs, [p["inputs"][0]], keep)
                # Chain: tuple keys -> native dense carry -> explicit dict.
                # Same result contract as the packed lane below; the tuple
                # ukeys are the key representation, so a carry costs no int64
                # round trip (see _key_store).
                _carry, _tdec, gi_ms, agg_ms = _native_group_carry(
                    ccols, [vv], ["v"], {"v": (gop,)}, _pv, err,
                    tuple_keys=True)
                _carry_result(p["out"], bufs, _carry, params,
                              lambda ct: _carry.to_dict_flat(gop, threads=ct))
                bufs[p["out"] + "#strategy"] = "composite"
                bufs[p["out"] + "#groupindex"] = {
                    "strategy": "composite",
                    "reason": "tuple path: key validity + " +
                              _tdec.get("reason", ""),
                    "gi_ms": gi_ms, "agg_ms": agg_ms}
                continue
            gop = params["op"]
            if gop not in ("sum", "count", "mean", "min", "max", "var", "std"):

                raise err(
                    f"CPU driver: unknown groupby op '{gop}'",
                    fix="use one of sum/count/mean/min/max/var/std (or groupby_multi for fused)",
                )
            _ddof = int(params.get("ddof", 0))
            # The GROUP SET is the key's validity alone (owner contract
            # 2026-12-15): a measure's NULLs decide what that measure sees,
            # never whether its group exists.
            m = _valid_mask(bufs, p["inputs"][1])
            keep = None if m is None else np.nonzero(m)[0]
            kk = k if keep is None else k[keep]
            vv = v if keep is None else v[keep]
            _pv = _measure_masks(bufs, [p["inputs"][0]], keep)
            if not np.issubdtype(kk.dtype, np.integer):
                raise err(
                    "CPU driver: groupby needs integer keys",
                    fix="encode categoricals to int codes first (encode_pattern/pack_keys)",
                )
            if gop in ("min", "max", "var", "std") or _pv[0] is not None:
                # Grouped min/max/var/std, or any aggregate over a measure with
                # NULLs, through the native dense lanes: sorted-tuple ids +
                # nf_group_accum_* / nf_group_var_* with that measure's own
                # valid mask; an empty group promotes to NaN exactly like
                # _empty_as_nan.
                _carry, gi_dec, gi_ms, agg_ms = _native_group_carry(
                    [np.asarray(kk)], [np.asarray(vv)], ["v"], {"v": (gop,)},
                    _pv, err, ddof=_ddof)
                _carry_result(p["out"], bufs, _carry, params,
                              lambda ct: _carry.to_dict_flat(gop, threads=ct))
                bufs[p["out"] + "#strategy"] = gi_dec["strategy"]
                bufs[p["out"] + "#groupindex"] = {
                    "strategy": gi_dec["strategy"],
                    "reason": gi_dec.get("reason", "") + "; per-measure valid",
                    "gi_ms": gi_ms, "agg_ms": agg_ms}
                continue
            # Native dense path (Planner owns selection; native is execution).
            # Chain: native aggregate -> ColumnCarry -> explicit dict only.
            # Planner rejects / backend absent / int-exact guard fails ->
            # proven chain below runs verbatim (one API, one semantics).
            _hit = None
            if plan_groupby is not None and _native_available():
                _t = _mt_threads()
                _karr, _varr = np.asarray(kk), [np.asarray(vv)]
                _kb, _vb = _probe_all(_karr, _varr, _t)
                _dec, _m, _pms = _dense_gate(_karr, plan_groupby,
                                             naggs=1, _kb=_kb)
                if _dec is not None:
                    try:
                        if _t > 1:
                            _r = _native_mt(_karr, _varr,
                                            int(_m), _t, _vb=_vb)
                            if _r is not None:
                                _uk, _cc, (_ss,), _ams, _cms, _mms = _r
                                _pick = _resolve_on_worse(
                                    _ams + _cms + _mms, None, None)
                                _hit = (_uk, _cc, _ss, _dec, _pms, _ams,
                                        _cms, _mms, _t, _pick)
                        else:
                            _r = _native_st(_karr, _varr,
                                            int(_m), _vb=_vb)
                            if _r is not None:
                                _uk, _cc, (_ss,), _ams, _cms = _r
                                _pick = _resolve_on_worse(_ams + _cms,
                                                          None, None)
                                _hit = (_uk, _cc, _ss, _dec, _pms, _ams,
                                        _cms, 0.0, 1, _pick)
                    except Exception:  # noqa: BLE001
                        _hit = None
            if _hit is not None:
                ukeys, counts, sums, gi_dec, gi_ms, agg_ms, carry_ms, \
                    merge_ms, _tn, _pick = _hit
                if np.issubdtype(np.asarray(vv).dtype, np.integer):
                    sums = np.ascontiguousarray(sums).astype(
                        np.int64, copy=False)
                _carry = _ColumnCarry(ukeys, counts, {"v": sums})
                _carry_result(p["out"], bufs, _carry, params,
                              lambda ct: _carry.to_dict_flat(gop, threads=ct))
                bufs[p["out"] + "#strategy"] = "dense_by_code"
                bufs[p["out"] + "#groupindex"] = {
                    "strategy": "dense_by_code",
                    "reason": gi_dec.get("reason", "") +
                    f"; backend=native_{'mt%d' % _tn if _tn > 1 else 'st'} "
                    f"resolve={_pick} carry->dict explicit",
                    "gi_ms": gi_ms, "agg_ms": agg_ms, "carry_ms": carry_ms,
                    "merge_ms": merge_ms, "threads": _tn, "backend": "native"}
            else:
                # E-track: routed single-pass (sorted-run / dense-by-code fused,
                # one probe set + one Planner gate).
                # None -> the native dense group core (no NumPy grouping).
                _kind, _pay, gi_ms, agg_ms = _routed_aggregate(
                    np.asarray(kk), [np.asarray(vv)], plan_groupby, naggs=1)
                if _kind == "sorted":
                    gi, counts, sums = _pay
                    ukeys = gi["ukeys"]
                    gi_dec = {"strategy": "sorted",
                              "reason": "sorted input: single-pass run accumulate"}
                elif _kind == "dense":
                    gi, gi_dec, counts, sums_list = _pay
                    ukeys = gi["ukeys"]
                    (sums,) = sums_list
                else:
                    # 'hash' is absent from this dispatch on purpose:
                    # routed_aggregate never returns it (DEAD-LANE-RETIRED in
                    # groupindex.py), so the single-column arm drops it too.
                    # The remaining shapes run the native dense core: no
                    # NumPy sort/unique/bincount alternative exists.
                    _carry, gi_dec, gi_ms, agg_ms = _native_group_carry(
                        [np.asarray(kk)], [np.asarray(vv)], ["v"],
                        {"v": (gop,)}, [None], err)
                    gi = {"strategy": gi_dec["strategy"]}
                    ukeys, counts = _carry.ukeys, _carry.counts
                    sums = _carry.sums["v"]
                _carry = _ColumnCarry(ukeys, counts, {"v": sums})
                _carry_result(p["out"], bufs, _carry, params,
                              lambda ct: _carry.to_dict_flat(gop, threads=ct))
                bufs[p["out"] + "#strategy"] = gi["strategy"]
                bufs[p["out"] + "#groupindex"] = {
                    "strategy": gi["strategy"], "reason": gi_dec.get("reason", ""),
                    "gi_ms": gi_ms, "agg_ms": agg_ms}
        elif op == "groupby_multi":
            cols = params.get("cols")
            if cols is None:  # legacy single-column: inputs [values, keys]
                cols, multi = [p["inputs"][0]], False
                key_name = p["inputs"][1]
                ops_map = {cols[0]: params["ops"]}
            else:  # multi-column: inputs [*values, keys], one traversal
                multi = True
                key_name = p["inputs"][-1]
                ops_map = params["ops"]
            k = bufs[key_name]
            vs = [bufs[c] for c in cols]
            for vv in vs:
                if vv.size != k.size:
                    raise err(
                        f"CPU driver: groupby_multi values/keys size mismatch {vv.size} != {k.size}",
                        fix="pass equal-length values and keys",
                    )
            if not np.issubdtype(k.dtype, np.integer):
                raise err(
                    "CPU driver: groupby_multi needs integer keys",
                    fix="encode categoricals to int codes first (encode_pattern/pack_keys)",
                )
            _tcols = bufs.get(key_name + "#tuple_cols")
            if _tcols is not None:
                # Generic tuple/composite path (Q36 4-col, CPU-only): one
                # traversal for ALL value columns, validity AND (NULL
                # excluded), then the native sorted-tuple ids + dense
                # aggregation, mean derived. Never an int64 scalar pack as
                # the sole path, never a NumPy lexsort.
                if any("min" in ops_map[c] or "max" in ops_map[c]
                       for c in cols):
                    raise err(
                        "CPU driver: composite groupby_multi needs sum/count/mean",
                        fix="use sum/count/mean on tuple keys (min/max stay single-col)",
                    )
                # GROUP SET = the key's validity: a measure's NULLs decide
                # what that measure sees, never who is in a group.
                m = _valid_mask(bufs, key_name)
                keep = None if m is None else np.nonzero(np.asarray(m, dtype=bool))[0]
                ccols = [(np.asarray(c) if keep is None else np.asarray(c)[keep])
                         for c in _tcols]
                vks = [(np.asarray(vv) if keep is None else np.asarray(vv)[keep])
                       for vv in vs]
                _pv = _measure_masks(bufs, cols, keep)
                # Chain: tuple keys -> native dense carry -> explicit dict
                # only, same result contract as the packed lane below. Mean
                # stays derived sum/count in ColumnCarry (cached).
                _carry, _tdec, gi_ms, agg_ms = _native_group_carry(
                    ccols, vks, cols, ops_map, _pv, err, tuple_keys=True,
                    ddof=int(params.get("ddof", 0)))
                if not multi:
                    _c0 = cols[0]
                    _carry_result(p["out"], bufs, _carry, params,
                                  lambda ct, _c0=_c0: _carry.to_dict_single(
                                      _c0, ops_map[_c0], threads=ct))
                else:
                    _carry_result(p["out"], bufs, _carry, params,
                                  lambda ct: _carry.to_dict_multi(
                                      cols, ops_map, threads=ct))
                bufs[p["out"] + "#strategy"] = "composite"
                bufs[p["out"] + "#groupindex"] = {
                    "strategy": "composite",
                    "reason": "tuple path: validity AND + " +
                              _tdec.get("reason", ""),
                    "gi_ms": gi_ms, "agg_ms": agg_ms}
                continue
            # GROUP SET = the key's validity (3VL: a row with a NULL key is
            # in no group). A measure column says what is MEASURED, not who
            # is in a group, so it is deliberately NOT in this filter -- for
            # ONE measure exactly as for SEVERAL (owner contract 2026-12-15).
            # The AND over measures is what made a group share ONE row set,
            # and therefore one count and mutually-losing sums; with a single
            # measure it made an all-NULL group disappear. Each measure's own
            # validity is applied below, in that measure's aggregate lane.
            m = _valid_mask(bufs, key_name)
            keep = None if m is None else np.nonzero(m)[0]
            kk = k if keep is None else k[keep]
            vks = [(vv if keep is None else vv[keep]) for vv in vs]
            # Per-measure validity, over the rows above. All-None when nothing
            # is NULL, which is every fused lane's normal input.
            _pv = _measure_masks(bufs, cols, keep)
            _partial = any(sub is not None for sub in _pv)
            _need_mm = any("min" in ops_map[c] or "max" in ops_map[c]
                           for c in cols)
            _need_var = any("var" in ops_map[c] or "std" in ops_map[c]
                            for c in cols)
            _ddof = int(params.get("ddof", 0))
            # Native fused path (Planner owns selection; native is execution).
            # Chain: native multi-aggregate -> ColumnCarry per col ->
            # explicit dict only. Fallback below runs verbatim.
            _hit = None
            counts_d = {}
            _vars_d = {}
            _mins_d = {}
            _maxs_d = {}
            if not _partial and plan_groupby is not None and _native_available():
                _t = _mt_threads()
                _karr = np.asarray(kk)
                _varrs = [np.asarray(vk) for vk in vks]
                _kb, _vb = _probe_all(_karr, _varrs, _t)
                _dec, _m, _pms = _dense_gate(_karr, plan_groupby,
                                             naggs=len(cols), _kb=_kb)
                if _dec is not None:
                    try:
                        # var/std-only measures: the accumulator pass is
                        # redundant (no output reads it) - see
                        # _native_var_only. Mixed op sets keep the fused path.
                        _var_only = bool(_need_var) and all(
                            set(ops_map[c]) <= {"var", "std"} for c in cols)
                        if _var_only:
                            _r = _native_var_only(_karr, int(_m))
                            if _r is not None:
                                _uk, _cc, _ss, _ams, _cms = _r
                                _pick = _resolve_on_worse(
                                    _ams + _cms, None, None)
                                _hit = (_uk, _cc, _ss, _dec, _pms, _ams,
                                        _cms, 0.0, 1, _pick)
                        elif _t > 1:
                            _r = _native_mt(
                                _karr, _varrs, int(_m), _t, _vb=_vb)
                            if _r is not None:
                                _uk, _cc, _ss, _ams, _cms, _mms = _r
                                _pick = _resolve_on_worse(
                                    _ams + _cms + _mms, None, None)
                                _hit = (_uk, _cc, _ss, _dec, _pms, _ams,
                                        _cms, _mms, _t, _pick)
                        else:
                            _r = _native_st(
                                _karr, _varrs, int(_m), _vb=_vb)
                            if _r is not None:
                                _uk, _cc, _ss, _ams, _cms = _r
                                _pick = _resolve_on_worse(_ams + _cms,
                                                          None, None)
                                _hit = (_uk, _cc, _ss, _dec, _pms, _ams,
                                        _cms, 0.0, 1, _pick)
                    except Exception:  # noqa: BLE001
                        _hit = None
            if _hit is not None:
                ukeys, counts, sums_list, gi_dec, gi_ms, agg_ms, carry_ms, \
                    merge_ms, _tn, _pick = _hit
                ukeys, ng = ukeys, ukeys.size
                sums_d = {}
                for c, sums, vk in zip(cols, sums_list, vks):
                    if np.issubdtype(np.asarray(vk).dtype, np.integer):
                        sums = np.ascontiguousarray(sums).astype(
                            np.int64, copy=False)
                    sums_d[c] = sums
                _vars_d = {}
                _mins_d = {}
                _maxs_d = {}
                _pos = np.asarray(ukeys, dtype=np.int64)
                if _need_var:
                    # The dense codes ARE the group ids (no sort): one
                    # nf_group_var_* pass in code space, then the compacted
                    # positions put it in sorted-group order. The dense path
                    # only runs with no measure NULLs, so the valid mask is
                    # the all-valid one.
                    _t0 = time.perf_counter()
                    for c, vk in zip(cols, vks):
                        _lane = "f64" if np.asarray(vk).dtype.kind == "f" else "i64"
                        _va = _native_group_var(
                            np.asarray(kk), np.asarray(vk), None, int(_m),
                            _ddof, _lane)["var"]
                        _vars_d[c] = _va[_pos]
                    agg_ms += (time.perf_counter() - _t0) * 1000
                if _need_mm:
                    # min/max in code space, exactly the accumulator lane the
                    # sorted core used, then the compacted positions put it in
                    # sorted-group order. Every ukey group has >= 1 row (no
                    # measure NULLs here), so no empty group exists to promote.
                    _t0 = time.perf_counter()
                    for c, vk in zip(cols, vks):
                        vk = np.asarray(vk)
                        _lane = ("f32" if vk.dtype == np.dtype(np.float32)
                                 else "f64" if vk.dtype == np.dtype(np.float64)
                                 else "i64")
                        _ma = _native_group_accum(
                            np.asarray(kk), vk, None, int(_m), _lane)
                        _mn = _native_minmax_lane(
                            _ma["mins"][_pos], _ma["maxs"][_pos],
                            _ma["found"][_pos], False, vk.dtype, "min")
                        _mx = _native_minmax_lane(
                            _ma["mins"][_pos], _ma["maxs"][_pos],
                            _ma["found"][_pos], False, vk.dtype, "max")
                        _mins_d[c] = _mn
                        _maxs_d[c] = _mx
                    agg_ms += (time.perf_counter() - _t0) * 1000
                gi = {"strategy": "dense_by_code", "ukeys": ukeys}
                gi_dec = {"strategy": "dense_by_code",
                          "reason": gi_dec.get("reason", "") +
                          f"; backend=native_{'mt%d' % _tn if _tn > 1 else 'st'} "
                          f"resolve={_pick} carry->dict explicit"}
                _nmeta = {"carry_ms": carry_ms, "merge_ms": merge_ms,
                          "threads": _tn, "backend": "native",
                          "resolve": _pick}
            else:
                if _need_var or _need_mm:
                    # No dense code space: the sorted-tuple native core,
                    # whose accumulator and nf_group_var_* passes are the
                    # same kernels.
                    _nc, gi_dec, gi_ms, agg_ms = _native_group_carry(
                        [np.asarray(kk)], vks, cols, ops_map, _pv, err,
                        ddof=_ddof)
                    if not multi:
                        c = cols[0]
                        _carry_result(p["out"], bufs, _nc, params,
                                      lambda ct, _c=c: _nc.to_dict_single(
                                          _c, ops_map[_c], threads=ct))
                    else:
                        _carry_result(p["out"], bufs, _nc, params,
                                      lambda ct: _nc.to_dict_multi(
                                          cols, ops_map, threads=ct))
                    bufs[p["out"] + "#strategy"] = gi_dec["strategy"]
                    bufs[p["out"] + "#groupindex"] = {
                        "strategy": gi_dec["strategy"],
                        "reason": gi_dec.get("reason", "") + "; var/minmax dense",
                        "gi_ms": gi_ms, "agg_ms": agg_ms}
                    continue
                # E-track: routed single-pass (one probe set + one Planner gate).
                # Shapes the routed lanes do not serve run the native dense
                # core: there is NO NumPy group_index alternative left.
                if not _partial:
                    _kind, _pay, gi_ms, agg_ms = _routed_aggregate(
                        np.asarray(kk), [np.asarray(vk) for vk in vks],
                        plan_groupby, naggs=len(cols))
                else:
                    _kind = None
                if _kind == "dense":
                    gi, gi_dec, counts, sums_list = _pay
                    ukeys, ng = gi["ukeys"], gi["ukeys"].size
                    sums_d = {}
                    for c, sums in zip(cols, sums_list):
                        sums_d[c] = sums
                elif _kind == "sorted" and len(cols) == 1:
                    gi, counts, sums = _pay
                    gi_dec = {"strategy": "sorted",
                              "reason": "sorted input: single-pass run accumulate"}
                    ukeys, ng = gi["ukeys"], gi["ukeys"].size
                    sums_d = {cols[0]: sums}
                    # agg_ms already times the fused kernel in _pay.
                else:
                    # Native dense core (per-measure validity incl.): sorted
                    # tuple ids + nf_group_accum_* + carry.
                    _nc, gi_dec, gi_ms, agg_ms = _native_group_carry(
                        [np.asarray(kk)], vks, cols, ops_map, _pv, err)
                    if not multi:
                        c = cols[0]
                        _carry_result(p["out"], bufs, _nc, params,
                                      lambda ct, _c=c: _nc.to_dict_single(
                                          _c, ops_map[_c], threads=ct))
                    else:
                        _carry_result(p["out"], bufs, _nc, params,
                                      lambda ct: _nc.to_dict_multi(
                                          cols, ops_map, threads=ct))
                    bufs[p["out"] + "#strategy"] = gi_dec["strategy"]
                    bufs[p["out"] + "#groupindex"] = {
                        "strategy": gi_dec["strategy"],
                        "reason": gi_dec.get("reason", ""),
                        "gi_ms": gi_ms, "agg_ms": agg_ms}
                    continue
                _pick = "fallback"
                carry_ms, merge_ms, _tn = 0.0, 0.0, 1
                _nmeta = None
            _carry = _ColumnCarry(ukeys, counts, sums_d,
                                  _mins_d or None, _maxs_d or None,
                                  counts_d=counts_d or None,
                                  vars=_vars_d or None)
            if not multi:
                c = cols[0]
                _carry_result(p["out"], bufs, _carry, params,
                              lambda ct: _carry.to_dict_single(
                                  c, ops_map[c], threads=ct))
            else:
                _carry_result(p["out"], bufs, _carry, params,
                              lambda ct: _carry.to_dict_multi(
                                  cols, ops_map, threads=ct))
            bufs[p["out"] + "#strategy"] = gi["strategy"]
            _ginfo = {
                "strategy": gi["strategy"], "reason": gi_dec.get("reason", ""),
                "gi_ms": gi_ms, "agg_ms": agg_ms}
            if _nmeta is not None:
                _ginfo.update(_nmeta)
            elif carry_ms or merge_ms or _tn > 1 or _pick != "fallback":
                _ginfo.update({"carry_ms": carry_ms, "merge_ms": merge_ms,
                               "threads": _tn, "backend": "numpy-fallback",
                               "resolve": _pick})
            bufs[p["out"] + "#groupindex"] = _ginfo
        elif op == "group_count_distinct":
            # CPU-op (NOT a new IR): {key: nunique} dict, keys sorted.
            # Contract: _valid_mask -> compact -> _sort_perm(keys,values) ->
            # one vector scan (group bounds + distinct transitions).
            # Co-aggregates (sum/count/mean) are separate nodes, never here.
            # chunkable=false in v1 (spec 12: single-pass order contract,
            # not a math ban -- chunked backends must re-sort per chunk).
            v = bufs[p["inputs"][0]]
            k = bufs[p["inputs"][1]]
            if v.size != k.size:
                raise err(
                    f"CPU driver: group_count_distinct values/keys size mismatch {v.size} != {k.size}",
                    fix="pass equal-length values and keys",
                )
            if not np.issubdtype(np.asarray(k).dtype, np.integer):
                raise err(
                    "CPU driver: group_count_distinct needs integer keys",
                    fix="encode categoricals to int codes first (encode_pattern/pack_keys)",
                )
            if not np.issubdtype(np.asarray(v).dtype, np.integer):
                raise err(
                    f"CPU driver: group_count_distinct needs integer values, got {np.asarray(v).dtype}",
                    fix="encode categoricals (e.g. UserID factorize) to int codes first",
                )
            t_f = time.perf_counter()
            m = _valid_mask(bufs, *p["inputs"])
            keep = None if m is None else np.nonzero(np.asarray(m, dtype=bool))[0]
            kk = k if keep is None else np.asarray(k)[keep]
            vv = v if keep is None else np.asarray(v)[keep]
            filter_ms = (time.perf_counter() - t_f) * 1000
            _gh = grouped_distinct_hash
            _gm = GroupedHashMiss
            if _gh is not None and _gm is not None:
                try:
                    ukeys, nunique, sort_ms, scan_ms = _gh(
                        np.asarray(kk), np.asarray(vv))
                    _dist_strategy = "pair_hash"
                    _dist_reason = ("pair open-addressing hash over (keys,values) "
                                    "as two independent arrays (no domain "
                                    "factorize, full-key compare) + unique over "
                                    "occupied keys")
                except _gm:
                    ukeys, nunique, sort_ms, scan_ms = _count_distinct_sorted_dedup(
                        np.asarray(kk), np.asarray(vv), err)
                    _dist_strategy = "sorted_dedup"
                    _dist_reason = ("valid-mask compact + sort(keys,values) + "
                                    "single vector scan (group bounds + value "
                                    "transitions)")
            else:
                ukeys, nunique, sort_ms, scan_ms = _count_distinct_sorted_dedup(
                    np.asarray(kk), np.asarray(vv), err)
                _dist_strategy = "sorted_dedup"
                _dist_reason = ("valid-mask compact + sort(keys,values) + "
                                "single vector scan (group bounds + value "
                                "transitions)")
            _carry = _ColumnCarry(ukeys, nunique, {"v": nunique})
            _carry_result(p["out"], bufs, _carry, params,
                          lambda ct: _carry.to_dict_flat("count", threads=ct))
            bufs[p["out"] + "#strategy"] = _dist_strategy
            bufs[p["out"] + "#groupindex"] = {
                "strategy": _dist_strategy,
                "reason": _dist_reason,
                "filter_ms": filter_ms, "sort_ms": sort_ms,
                "scan_ms": scan_ms}
        elif op == "reduce":
            rop = params["op"]
            skipna = params.get("skipna", False)
            ddof = params.get("ddof", 0)
            # P5: fused map→reduce — inline map, skip intermediate buffer.
            _fm = _fused_mr.get(p["out"])
            if _fm is not None:
                a = bufs[_fm["map_inputs"][0]]
                _fn = _fm["fn"]
                _bv = (_fm["map_inputs"][1]
                       if len(_fm["map_inputs"]) > 1
                       else _fm.get("value"))
                if _fn not in ("add", "sub", "mul", "div", "pow",
                               "floor_div", "mod"):
                    raise err(
                        f"CPU driver: fused map unknown fn '{_fn}'",
                        fix="use one of add/sub/mul/div/pow/floor_div/mod",
                    )
                # S8: the fused map computes through the same Rust lane as
                # the standalone map branch -- no NumPy compute here either.
                a = _native_map(a, _fn, _bv)
                # Validity: use map's input validity (same mask as the
                # intermediate would have had).
                m = _valid_mask(bufs, *_fm["map_inputs"])
            else:
                a = bufs[p["inputs"][0]]
                m = _valid_mask(bufs, *p["inputs"])
            if m is not None:
                if skipna:
                    # S9: no `a[m]` compaction -- the validity sidecar goes to
                    # the Rust reduce (nf_reduce_* takes it), same semantics.
                    if rop != "count" and not bool(m.any()):
                        import warnings

                        warnings.warn(
                            f"CPU driver: reduce '{rop}' over all-NA input -> NaN "
                            "(delta-3). Fix: ensure at least one valid row."
                        )
                        bufs[p["out"]] = float("nan")
                        continue
                elif not bool(m.all()) and rop != "count" and a.size:
                    import warnings

                    warnings.warn(
                        f"CPU driver: reduce '{rop}' with NA and skipna=False -> NaN "
                        "(delta-3). Fix: pass skipna=True to exclude NA."
                    )
                    bufs[p["out"]] = float("nan")
                    continue
            _is_int = a.dtype.kind in "iu"
            if not skipna:
                # S8: NaN presence from the native counts (valid AND not-NaN
                # vs valid), not a NumPy scan: skipna count < plain count
                # exactly when a valid float observation is NaN.
                has_nan = (a.size > 0 and not _is_int
                           and _native_reduce(a, "count", None, 0, skipna=True)
                           < _native_reduce(a, "count", None, 0, skipna=False))
                if has_nan and rop not in ("count", "median"):
                    import warnings

                    warnings.warn(
                        f"CPU driver: reduce '{rop}' with NaN and skipna=False -> NaN "
                        "(spec 08). Fix: pass skipna=True to exclude NaN."
                    )
                    bufs[p["out"]] = float("nan")
                    continue
            if a.size == 0 and rop in ("min", "max"):
                raise err(
                    f"CPU driver: reduce '{rop}' over an empty column has no identity",
                    fix="guard the empty input or use sum/count/mean",
                )
            # Native-only aggregation (nf_reduce_*). For skipna the validity
            # sidecar is passed straight through (invalid rows are skipped in
            # Rust); the guards above already answered every NA/NaN case for
            # skipna=False. count is the one op where skipna still matters
            # (float NaN counts when False).
            bufs[p["out"]] = _native_reduce(
                a, rop, m if skipna else None, int(ddof),
                skipna=bool(skipna))
        elif op == "rng_fill_i32":
            n = int(params["n"])
            lo, hi = int(params["lo"]), int(params["hi"])
            seed, stream, off = (int(params["seed"]), int(params["stream"]),
                                 int(params["offset"]))
            mode = 0 if params.get("mode", "bits") == "bits" else -1
            try:
                if _rng_native_available():
                    bufs[p["out"]] = _rng_fill_i32_n(n, seed, stream, off, lo, hi, mode)
                else:
                    raise RuntimeError("rng native absent: fallback owns it")
            except RuntimeError:
                rc, arr = _rng_fill_i32_fb(n, seed, stream, off, lo, hi, mode)
                if rc != 0:
                    raise err(
                        f"CPU driver: rng_fill_i32 rc={rc} (n={n} lo={lo} hi={hi})",
                        fix="pass lo<hi with mode='bits'",
                    )
                bufs[p["out"]] = arr
        elif op == "rng_fill_f64":
            n = int(params["n"])
            lo, hi = float(params["lo"]), float(params["hi"])
            seed, stream, off = (int(params["seed"]), int(params["stream"]),
                                 int(params["offset"]))
            try:
                if _rng_native_available():
                    bufs[p["out"]] = _rng_fill_f64_n(n, seed, stream, off, lo, hi)
                else:
                    raise RuntimeError("rng native absent: fallback owns it")
            except RuntimeError:
                rc, arr = _rng_fill_f64_fb(n, seed, stream, off, lo, hi)
                if rc != 0:
                    raise err(
                        f"CPU driver: rng_fill_f64 rc={rc} (n={n} lo={lo} hi={hi})",
                        fix="pass finite lo<hi",
                    )
                bufs[p["out"]] = arr
        elif op == "rng_sample_no_replace":
            n, k = int(params["n"]), int(params["k"])
            seed, stream, off = (int(params["seed"]), int(params["stream"]),
                                 int(params["offset"]))
            try:
                if _rng_native_available():
                    bufs[p["out"]] = _rng_sample_n(n, k, seed, stream, off)
                else:
                    raise RuntimeError("rng native absent: fallback owns it")
            except RuntimeError:
                rc, arr = _rng_sample_fb(n, k, seed, stream, off)
                if arr is None or (isinstance(rc, int) and rc < 0):
                    raise err(
                        f"CPU driver: rng_sample_no_replace rc={rc} (n={n} k={k})",
                        fix="pass 0<=k<=n",
                    )
                bufs[p["out"]] = arr
        elif op == "rng_permutation":
            n = int(params["n"])
            seed, stream, off = (int(params["seed"]), int(params["stream"]),
                                 int(params["offset"]))
            try:
                if _rng_native_available():
                    bufs[p["out"]] = _rng_permutation_n(n, seed, stream, off)
                else:
                    raise RuntimeError("rng native absent: fallback owns it")
            except RuntimeError:
                rc, arr = _rng_permutation_fb(n, seed, stream, off)
                if arr is None or (isinstance(rc, int) and rc < 0):
                    raise err(
                        f"CPU driver: rng_permutation rc={rc} (n={n})",
                        fix="pass n>=0 within int32",
                    )
                bufs[p["out"]] = arr
        elif op == "rng_compat":
            kind = params.get("kind", "runif")
            seed = int(params["seed"])
            if kind == "runif":
                n = int(params["n"])
                lo, hi = float(params["lo"]), float(params["hi"])
                try:
                    if _rng_native_available():
                        bufs[p["out"]] = _rng_compat_runif_n(n, seed, lo, hi)
                    else:
                        raise RuntimeError("rng native absent: fallback owns it")
                except RuntimeError:
                    rc, arr = _rng_compat_runif_fb(n, seed, lo, hi)
                    if rc != 0:
                        raise err(
                            f"CPU driver: rng_compat runif rc={rc} (n={n})",
                            fix="pass finite lo<hi",
                        )
                    bufs[p["out"]] = arr
            else:
                n, m = int(params["n"]), int(params["m"])
                try:
                    if _rng_native_available():
                        bufs[p["out"]] = _rng_compat_sample_n(n, m, seed)
                    else:
                        raise RuntimeError("rng native absent: fallback owns it")
                except RuntimeError:
                    rc, arr = _rng_compat_sample_fb(n, m, seed)
                    if rc != 0:
                        raise err(
                            f"CPU driver: rng_compat sample rc={rc} (n={n} m={m})",
                            fix="pass n>0",
                        )
                    bufs[p["out"]] = arr
            bufs[p["out"] + "#compat"] = {"kind": kind, "chunkable": False}
        elif op == "map_round":
            a = bufs[p["inputs"][0]]
            try:
                x = np.ascontiguousarray(np.asarray(a, dtype=np.float64))
            except (TypeError, ValueError):
                raise err(
                    "CPU driver: map_round needs a numeric column",
                    fix="pass an int/float Series",
                )
            mv = bufs.get(p["inputs"][0] + "#validity")
            vu8 = (None if mv is None
                   else np.ascontiguousarray(np.asarray(mv, dtype=bool)).astype(np.uint8))
            nd = int(params.get("ndigits", 0))
            try:
                if _rng_native_available():
                    vv = (np.ones(x.size, dtype=np.uint8) if vu8 is None else vu8)
                    o, ov = _rng_map_round_n(x, vv, nd)
                else:
                    raise RuntimeError("rng native absent: fallback owns it")
            except RuntimeError:
                rc, o, ov = _rng_map_round_fb(x, vu8, nd)
                if rc != 0:
                    raise err(
                        f"CPU driver: map_round rc={rc} (ndigits={nd})",
                        fix="pass ndigits=0..15",
                    )
            bufs[p["out"]] = o
            bufs[p["out"] + "#validity"] = np.ascontiguousarray(
                np.asarray(ov, dtype=bool))
        elif op == "unique_inverse":
            # Sorted-order unique + inverse (chunkable=false). Callers needing
            # inv (rng_api) use this op explicitly; uniq[inv] == values.
            a = bufs[p["inputs"][0]]
            keys = np.ascontiguousarray(np.asarray(a))
            if keys.dtype.kind == "b":
                keys = keys.astype(np.int32)
            if keys.dtype.kind not in "iu":
                raise err(
                    f"CPU driver: unique_inverse needs int32/int64 keys, got {keys.dtype}",
                    fix="encode categoricals to int32 codes first",
                )
            mv = bufs.get(p["inputs"][0] + "#validity")
            if mv is None:
                # M7b: fused radix lane above _UNIQUE_NATIVE_MIN (measured
                # 1.08-2.54x at n >= 1e5 across cardinality 2..n, EXACT
                # parity with np.unique(return_inverse=True)). The validity
                # path below is untouched -- it compacts rows first, so its
                # key count is not the array length the gate keys on.
                got = _native_unique_lane(keys)
                if got is not None:
                    ukeys, inv = got
                    # S11: the public inverse contract is int64 (-1 for
                    # invalid rows), the kernel's own codes are int32 and
                    # widen losslessly; no narrowing back to int32 here.
                    inv = np.ascontiguousarray(inv.astype(np.int64))
                else:
                    ukeys, inv = np.unique(keys, return_inverse=True)
                    inv = np.ascontiguousarray(inv.astype(np.int64))
            else:
                m = np.ascontiguousarray(np.asarray(mv, dtype=bool))
                ukeys, inv_v = np.unique(keys[m], return_inverse=True)
                inv = np.full(keys.shape, -1, dtype=np.int64)
                inv[m] = inv_v.astype(np.int64)
            ng = int(ukeys.size)
            bufs[p["out"]] = np.ascontiguousarray(ukeys)
            bufs[p["out"] + "#inv"] = np.ascontiguousarray(inv)
            bufs[p["out"] + "#ng"] = ng
        elif op == "unique":
            # DISTINCT set only (no inverse): scalar-distinct compositions
            # (unique+reduce(count)) never consume #inv; skipping the
            # N-sized inverse build plus the radix lane (LSD radix via
            # stable argsort, _unique_sorted) serve all scalar COUNT
            # DISTINCT (grouped counts stay in group_count_distinct).
            # Contract: out (sorted uniq) + #ng.
            a = bufs[p["inputs"][0]]
            keys = np.ascontiguousarray(np.asarray(a))
            if keys.dtype.kind == "b":
                keys = keys.astype(np.int32)
            if keys.dtype.kind not in "iu":
                raise err(
                    f"CPU driver: unique needs int32/int64 keys, got {keys.dtype}",
                    fix="encode categoricals to int32 codes first",
                )
            mv = bufs.get(p["inputs"][0] + "#validity")
            if mv is None:
                ukeys = _unique_sorted(keys)
            else:
                m = np.ascontiguousarray(np.asarray(mv, dtype=bool))
                ukeys = _unique_sorted(keys[m])
            ng = int(ukeys.size)
            bufs[p["out"]] = np.ascontiguousarray(ukeys)
            bufs[p["out"] + "#ng"] = ng
        elif op == "lookup":
            # S8 slice 6: the build side is sorted-unique in Rust and the
            # probe is the serial binary search (nf_bsearch_*). S9: the
            # int32 build side is the value-only radix unique
            # (nf_unique_sorted_i32) -- the inverse codes are not produced at
            # all; the int64 build side reuses the inverse lane
            # (nf_unique_inverse_i64) and discards the inverse, because there
            # is no nf_unique_sorted_i64 export. S11: both key widths travel
            # unchanged from the facade to the kernel. No NumPy
            # argsort/searchsorted lane remains: an absent symbol is a NAMED
            # error, never a silent NumPy result.
            b_raw = np.asarray(bufs[p["inputs"][0]])
            q_raw = np.asarray(bufs[p["inputs"][1]])
            if b_raw.dtype.kind not in "iu" or q_raw.dtype.kind not in "iu":
                raise err(
                    f"CPU driver: lookup needs int32/int64 keys, got "
                    f"{b_raw.dtype}/{q_raw.dtype}",
                    fix="encode categoricals to integer codes first",
                )
            if b_raw.dtype != q_raw.dtype:
                raise err(
                    f"CPU driver: lookup key widths differ: "
                    f"{b_raw.dtype}/{q_raw.dtype}",
                    fix="cast both sides to one width (int32 or int64)",
                )
            if b_raw.dtype not in (np.dtype(np.int32), np.dtype(np.int64)):
                raise err(
                    f"CPU driver: lookup has no Rust lane for key dtype "
                    f"{b_raw.dtype}",
                    fix="encode categoricals to int32/int64 codes first",
                )
            # Keep the key width: the S11 contract accepts int64 keys and
            # the probe/build lanes are bound for both widths. A cast here
            # would silently compare narrowed keys above 2^31.
            b = np.ascontiguousarray(b_raw.ravel())
            q = np.ascontiguousarray(q_raw.ravel())
            u = _native_unique_sorted(b)
            if u.size != b.size:
                raise err(
                    "CPU driver: lookup build keys not unique: dupes collapse",
                    fix="dedupe the build side (unique_inverse) or use "
                        "groupby/Join for many-to-one",
                )
            k = int(u.size)
            pos = _native_bsearch(u, q)  # int32, -1 = miss
            hit = _native_compare(pos, 0, ">=")[0]
            bufs[p["out"]] = np.ascontiguousarray(pos.astype(np.int64))
            bufs[p["out"] + "#hit"] = np.ascontiguousarray(hit)
            bufs[p["out"] + "#k"] = k
        else:
            raise err(
                f"CPU driver: unsupported op '{op}'",
                fix="capability covers series/map/cast/compare/filter/mask/where/gather/sort/slice/reduce/rolling_sum/rolling_agg/expanding_agg/ewm_agg/shift/cumsum/groupby/groupby_multi/group_count_distinct/pack_keys/encode_pattern/text_length/text_decode/text_contains/text_startswith/text_endswith/text_equals/text_regex_replace/rng_fill_i32/rng_fill_f64/rng_sample_no_replace/rng_permutation/rng_compat/map_round/unique_inverse/unique/lookup/isin/is_null/datetime_extract",
            )
    return bufs


def cpu_capability_impl():
    """capability() -> {ops, max_dispatch, max_buffer_bytes, chunkable_hints}."""
    return {
        "ops": ["series", "map", "cast", "compare", "filter", "mask", "where", "gather", "sort", "slice", "reduce",
                "rolling_sum", "rolling_agg", "shift", "cumsum", "groupby", "groupby_multi", "group_count_distinct", "pack_keys", "encode_pattern",
                "text_length", "text_contains", "text_startswith", "text_endswith",
                "text_equals", "text_regex_replace",
                "rng_fill_i32", "rng_fill_f64", "rng_sample_no_replace", "rng_permutation",
                "rng_compat", "map_round", "unique_inverse", "unique", "lookup",
                "isin", "is_null", "datetime_extract", "expanding_agg", "ewm_agg",
                "text_decode"],
        "max_dispatch": {"x": 2 ** 31 - 1, "y": 65535, "z": 65535},
        "max_buffer_bytes": 2 ** 31 - 1,
        "chunkable_hints": {"series": True, "map": True, "cast": True, "compare": True,
                            "filter": True, "mask": True, "gather": True,
                            "sort": False, "slice": False,
                            "reduce": True, "rolling_sum": True, "shift": False, "cumsum": False,
                            "groupby": False,
                            "groupby_multi": False, "group_count_distinct": False, "pack_keys": True,
                            "encode_pattern": True,
                            "text_length": True, "text_contains": True,
                            "text_startswith": True, "text_endswith": True,
                            "text_equals": True, "text_regex_replace": True,
                            "rng_fill_i32": True, "rng_fill_f64": True,
                            "rng_sample_no_replace": False, "rng_permutation": False,
                            "rng_compat": False, "map_round": True,
                            "unique_inverse": False, "unique": False, "lookup": False,
                            "isin": True, "is_null": True, "datetime_extract": True,
                            "expanding_agg": False, "ewm_agg": False, "text_decode": True},
        "note": "skeleton CPU-oracle: permissive placeholder limits",
    }
