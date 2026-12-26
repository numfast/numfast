# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""General equi-join over the native kernels (S14 Block 4, S15 memory pass).

The one-key inner/left hash join in `native.py` keeps its contract and its
speed. This module is the complete join beside it: composite keys, text
keys (already code-remapped by the caller), a non-unique build side
(many-to-many), and `right` / `outer` / `semi` / `anti`.

Everything per row runs in a Rust kernel; this module only moves buffers
and decides sizes:

1. every key column becomes ONE combined code lane in a space shared by
   both sides (text arrives as union-dictionary ranks from the caller,
   integer lanes keep their values); the left rows are the first `n` lanes
   of it, so the probe image is a view, not a second copy;
2. the rows of both sides are stably sorted by the key tuple
   (`nf_sort_perm_*`, one pass per column, last column first - stable
   passes give lexicographic order);
3. `nf_group_id_sorted_i64` assigns dense key ids over the combined rows,
   in bounded chunks (the unique-key scratch never spans all rows), so
   both sides share one numbering;
4. build ranges per key id come from the build rows in that sorted space
   (the stable sort keeps the build's original order inside a key);
5. `nf_join_expand_i32` turns (probe key id, build range) into the output
   (probe row, build position, valid) triples - the Cartesian expansion;
6. every output column is a `nf_gather_*` by those index columns.

No NumPy/Pandas row compute: NumPy moves buffers (`ascontiguousarray`,
`concatenate` of already-computed outputs, the `perm` scatter that undoes a
permutation), pandas is only the oracle.

Memory (S15 join-memory pass, measured against the S14 contract's 3x
gate): code lanes stay in their natural width - int32 for
int32/bool/TEXT-rank lanes, int64 only for int64/timestamp lanes - so the
sort, the combined image and every gather run at 4 bytes per element for
the common shapes. Every buffer is dropped after its last consumer,
`select` outputs are sized exactly, group ids are chunked and the
expansion triples are batched. Ids/masks are int32, payloads int32 (the
public payload contract), validity u8. Row counts must fit int32
positions (2^31-1), the same bound every gather lane has.
"""

import ctypes as _ct
import threading

import numpy as np

from _lib.native import _require_native, _sym

_V = _ct.c_void_p
_Z = _ct.c_size_t
_U8 = _ct.c_uint8
_I32 = _ct.c_int32
_I64 = _ct.c_int64

_I32_NP = np.dtype(np.int32)
_I64_NP = np.dtype(np.int64)
_U8_NP = np.dtype(np.uint8)

# compare op codes (series/relational.rs: EQ NE LT LE GT GE)
_EQ, _LT, _GT, _GE = 0, 2, 4, 5

# The join result kinds (also the declared public `how` names).
HOWS = ("inner", "left", "right", "outer", "semi", "anti")

# Rows per group-id chunk: bounds the i64 SoA block and its unique-key
# scratch at `nk * _GID_CHUNK * 8` bytes each instead of `nk * N * 8`.
_GID_CHUNK = 1 << 18


_ONES_U8 = None
#: The one lock guarding `_ONES_U8`, module-level and created at import: a
#: lazily-created lock is itself a race (two threads can both see None).
_ONES_LOCK = threading.Lock()
#: Idle all-ones mask a process may retain, in bytes. One byte per row, so
#: this covers 16M-row validity lanes; above it a single fill is cheaper
#: than pinning a peak for the life of the process (measured in the S18
#: report). Same policy as the CPU driver's `_ones_u8`.
_ONES_REUSE_MAX = 16 << 20


def _ones(n):
    """A u8 all-valid mask for a kernel that requires a non-null validity.

    Read-only view of one grow-only buffer, the same lifecycle the CPU
    driver's `_ones_u8` already uses: every kernel that receives a validity
    pointer only READS it, so the all-valid sidecar needs no per-call
    allocation. A batched join that gathers dozens of times used to churn a
    source-sized ones array on every pass. The buffer is marked read-only to
    make an accidental write loud, and it only ever grows to the largest
    column seen - up to `_ONES_REUSE_MAX`; above that cap the mask is
    allocated per call and not retained, so one huge column cannot pin its
    peak for the process life.
    """
    global _ONES_U8
    n = int(n)
    if n > _ONES_REUSE_MAX:
        big = np.ones(n, dtype=_U8_NP)
        big.setflags(write=False)
        return big
    buf = _ONES_U8
    if buf is None or n > buf.size:
        with _ONES_LOCK:
            buf = _ONES_U8
            if buf is None or n > buf.size:
                buf = np.ones(max(n, 1 << 16), dtype=_U8_NP)
                buf.setflags(write=False)
                _ONES_U8 = buf
    return buf[:n]


def _bind(name, argtypes, restype=_I32):
    fn = _sym(_require_native(), name)
    fn.argtypes = argtypes
    fn.restype = restype
    return fn


def _p(a):
    return a.ctypes.data


def _is_i32(a):
    return np.asarray(a).dtype == _I32_NP


# --------------------------------------------------------------------------
# primitive wrappers (each one is one Rust kernel)
# --------------------------------------------------------------------------

def sort_perm_i64(keys):
    """Stable ascending permutation of int64 `keys` -> int32 positions."""
    keys = np.ascontiguousarray(keys, dtype=_I64_NP)
    n = int(keys.size)
    perm = np.empty(max(n, 1), dtype=_I32_NP)
    t0 = np.empty(max(n, 1), dtype=np.uint64)
    t1 = np.empty(max(n, 1), dtype=np.uint64)
    tp = np.empty(max(n, 1), dtype=_I32_NP)
    rc = int(_bind("nf_sort_perm_i64", [_V, _Z, _U8, _V, _V, _V, _V])(
        _p(keys), n, 0, _p(perm), _p(t0), _p(t1), _p(tp)))
    if rc != 0:
        raise RuntimeError(f"nf_sort_perm_i64 rc={rc}")
    return perm[:n]


def sort_perm_i32(keys):
    """Stable ascending permutation of int32 `keys` -> int32 positions."""
    keys = np.ascontiguousarray(keys, dtype=_I32_NP)
    n = int(keys.size)
    perm = np.empty(max(n, 1), dtype=_I32_NP)
    t0 = np.empty(max(n, 1), dtype=np.uint32)
    t1 = np.empty(max(n, 1), dtype=np.uint32)
    tp = np.empty(max(n, 1), dtype=_I32_NP)
    rc = int(_bind("nf_sort_perm_i32", [_V, _Z, _U8, _V, _V, _V, _V])(
        _p(keys), n, 0, _p(perm), _p(t0), _p(t1), _p(tp)))
    if rc != 0:
        raise RuntimeError(f"nf_sort_perm_i32 rc={rc}")
    return perm[:n]


def gather_i32(values, idx, out=None, out_valid=None):
    return _gather("i32", np.ascontiguousarray(values, dtype=_I32_NP), idx,
                   _I32_NP, out, out_valid)


def gather_i64(values, idx, out=None, out_valid=None):
    return _gather("i64", np.ascontiguousarray(values, dtype=_I64_NP), idx,
                   _I64_NP, out, out_valid)


def gather_u8(values, idx, out=None, out_valid=None):
    return _gather("u8", np.ascontiguousarray(values, dtype=_U8_NP), idx,
                   _U8_NP, out, out_valid)


def _gather(lane, values, idx, out_dtype, out=None, out_valid=None):
    idx = np.ascontiguousarray(idx, dtype=_I32_NP)
    n = int(idx.size)
    nv = int(values.size)
    if out is None:
        out = np.empty(max(n, 1), dtype=out_dtype)
    if out_valid is None:
        out_valid = np.empty(max(n, 1), dtype=_U8_NP)
    vv = _ones(nv)
    rc = int(_bind("nf_gather_" + lane, [_V, _V, _Z, _V, _Z, _V, _V])(
        _p(values), _p(vv), nv, _p(idx), n, _p(out), _p(out_valid)))
    if rc != 0:
        raise RuntimeError(f"nf_gather_{lane} rc={rc}")
    return out[:n]


def _select(lane, values, mask, out=None):
    dt = {"i32": _I32_NP, "i64": _I64_NP, "u8": _U8_NP}[lane]
    values = np.ascontiguousarray(values, dtype=dt)
    mask = np.ascontiguousarray(mask, dtype=_U8_NP)
    n = int(values.size)
    if out is None:
        out = np.empty(max(n, 1), dtype=dt)
    m = int(_bind("nf_select_scatter_" + lane, [_V, _V, _Z, _V],
                  _ct.c_int64)(_p(values), _p(mask), n, _p(out)))
    if m < 0:
        raise RuntimeError(f"nf_select_scatter_{lane} rc={m}")
    return out[:m]


def select_i32(values, mask, out=None):
    return _select("i32", values, mask, out)


def select_i64(values, mask, out=None):
    return _select("i64", values, mask, out)


def select_u8(values, mask, out=None):
    return _select("u8", values, mask, out)


def group_id_sorted(key_block, n, nkeys, ukeys):
    """Dense key ids over lexicographically sorted SoA int64 key rows."""
    n, nkeys = int(n), int(nkeys)
    key_block = np.ascontiguousarray(key_block, dtype=_I64_NP)
    gid = np.empty(max(n, 1), dtype=_I32_NP)
    ukeys = np.ascontiguousarray(ukeys, dtype=_I64_NP)
    ng = np.zeros(1, dtype=_I64_NP)
    rc = int(_bind("nf_group_id_sorted_i64", [_V, _Z, _Z, _V, _V, _V])(
        _p(key_block), n, nkeys, _p(gid), _p(ukeys), _p(ng)))
    if rc != 0:
        raise RuntimeError(f"nf_group_id_sorted_i64 rc={rc}")
    return gid[:n], int(ng[0])


def group_count(gid, g):
    """Count rows per dense id -> int64 counts of length g (0 for absent)."""
    gid = np.ascontiguousarray(gid, dtype=_I32_NP)
    g = int(g)
    counts = np.zeros(max(g, 1), dtype=_I64_NP)
    rc = int(_bind("nf_group_count_only", [_V, _Z, _V, _Z])(
        _p(gid), int(gid.size), _p(counts), g))
    if rc != 0:
        raise RuntimeError(f"nf_group_count_only rc={rc}")
    return counts[:g]


def compare_scalar_i32(a, scalar, op):
    """u8 mask `a <op> scalar` (the input is treated as fully valid)."""
    a = np.ascontiguousarray(a, dtype=_I32_NP)
    n = int(a.size)
    out = np.empty(max(n, 1), dtype=_U8_NP)
    va = _ones(n)
    rc = int(_bind("nf_compare_scalar_i32",
                   [_V, _V, _Z, _I32, _ct.c_uint32, _V, _V])(
        _p(a), _p(va), n, int(scalar), int(op), _p(out), None))
    if rc != 0:
        raise RuntimeError(f"nf_compare_scalar_i32 rc={rc}")
    return out[:n]


def compare_scalar_i64(a, scalar, op):
    a = np.ascontiguousarray(a, dtype=_I64_NP)
    n = int(a.size)
    out = np.empty(max(n, 1), dtype=_U8_NP)
    va = _ones(n)
    rc = int(_bind("nf_compare_scalar_i64",
                   [_V, _V, _Z, _I64, _ct.c_uint32, _V, _V])(
        _p(a), _p(va), n, int(scalar), int(op), _p(out), None))
    if rc != 0:
        raise RuntimeError(f"nf_compare_scalar_i64 rc={rc}")
    return out[:n]


def select_count(mask):
    """Count the non-zero lanes of a u8 mask through its Rust kernel."""
    mask = np.ascontiguousarray(mask, dtype=_U8_NP)
    return int(_bind("nf_select_count", [_V, _Z], _ct.c_int64)(
        _p(mask), int(mask.size)))


def compare_scalar_u8(a, scalar, op):
    a = np.ascontiguousarray(a, dtype=_U8_NP)
    n = int(a.size)
    out = np.empty(max(n, 1), dtype=_U8_NP)
    va = _ones(n)
    rc = int(_bind("nf_compare_scalar_u8",
                   [_V, _V, _Z, _U8, _ct.c_uint32, _V, _V])(
        _p(a), _p(va), n, int(scalar), int(op), _p(out), None))
    if rc != 0:
        raise RuntimeError(f"nf_compare_scalar_u8 rc={rc}")
    return out[:n]


def mask_and(a, b):
    a = np.ascontiguousarray(a, dtype=_U8_NP)
    b = np.ascontiguousarray(b, dtype=_U8_NP)
    n = int(a.size)
    out = np.empty(max(n, 1), dtype=_U8_NP)
    rc = int(_bind("nf_mask_and", [_V, _V, _Z, _V])(_p(a), _p(b), n, _p(out)))
    if rc != 0:
        raise RuntimeError(f"nf_mask_and rc={rc}")
    return out[:n]


def where_i32(mask, t, f, out=None):
    """`mask ? t : f` over int32 lanes (mask u8, all inputs fully valid)."""
    mask = np.ascontiguousarray(mask, dtype=_U8_NP)
    t = np.ascontiguousarray(t, dtype=_I32_NP)
    f = np.ascontiguousarray(f, dtype=_I32_NP)
    n = int(t.size)
    if out is None:
        out = np.empty(max(n, 1), dtype=_I32_NP)
    # One all-valid mask serves all three validity arguments: they are
    # read-only, so aliasing one buffer is legal and saves 2n bytes.
    v = _ones(n)
    rc = int(_bind("nf_where_i32",
                   [_V, _V, _V, _V, _V, _V, _Z, _V, _V])(
        _p(mask), _p(v), _p(t), _p(v), _p(f), _p(v), n, _p(out), None))
    if rc != 0:
        raise RuntimeError(f"nf_where_i32 rc={rc}")
    return out[:n]


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------

def _and_validity(masks):
    """AND of every non-None validity u8 mask, or None when all are None."""
    out = None
    for m in masks:
        if m is None:
            continue
        out = m if out is None else mask_and(out, m)
    return out


def _select_valid(valid, mask, m):
    if valid is None:
        return None
    return select_u8(valid, mask, np.empty(max(m, 1), dtype=_U8_NP))


def _pad_valid(mask, n):
    """Length-n u8 mask; None becomes all-valid."""
    if mask is None:
        return np.ones(max(n, 1), dtype=_U8_NP)[:n]
    return np.ascontiguousarray(mask[:n], dtype=_U8_NP)


def _tuple_sort(cols):
    """Stable lexicographic sort of code columns -> int32 perm.

    One stable radix pass per column, LAST column first, each pass sorting
    the already-permuted column and the permutations COMPOSED. Radix sort
    is stable, so c_k first and c_0 last gives the lexicographic order of
    (c_0, ..., c_k). A column keeps its lane width: an int32 column sorts
    with the 4-pass int32 kernel instead of the 8-pass int64 one.

    Memory: the running permutation starts as the IDENTITY, not an
    allocated `arange`, so the first pass sorts the column itself and the
    first gather never happens. Later passes keep the original buffer
    lifetimes (gathered column, kernel scratch, new permutation), so the
    peak is the old one minus that first gather.
    """
    n = int(cols[0].size) if cols else 0
    perm = None                      # None is the identity
    for c in range(len(cols) - 1, -1, -1):
        col = cols[c]
        src = col if perm is None else _gather_key(col, perm)
        sub = sort_perm_i32(src) if _is_i32(src) else sort_perm_i64(src)
        if perm is None:
            perm = sub
        else:
            out = np.empty(max(n, 1), dtype=_I32_NP)[:n]
            gather_i32(perm, sub, out=out)
            perm = out
        del sub, src
    if perm is None:
        return np.arange(n, dtype=_I32_NP)
    return perm


def _group_ids(cols, perm):
    """Dense key ids over the sorted rows, in bounded chunks.

    The kernel needs an int64 SoA block and writes one unique key per group;
    running it over all rows would hold `nk * N * 8` bytes twice. Chunking
    bounds both. Chunks are stitched by comparing the boundary tuple: when
    the first tuple of a chunk equals the last of the previous one, the
    first group continues the previous numbering (offset `ng - 1`).
    """
    nk = len(cols)
    N = int(perm.size)
    gid = np.empty(max(N, 1), dtype=_I32_NP)
    ng = 0
    prev_last = None
    for start in range(0, N, _GID_CHUNK):
        stop = min(start + _GID_CHUNK, N)
        ch = stop - start
        p = perm[start:stop]
        block = np.empty(nk * ch, dtype=_I64_NP)
        for c, col in enumerate(cols):
            seg = (gather_i32(col, p) if _is_i32(col)
                   else gather_i64(col, p))
            block[c * ch:(c + 1) * ch] = seg
            del seg
        ukeys = np.empty(nk * ch, dtype=_I64_NP)
        g, nch = group_id_sorted(block, ch, nk, ukeys)
        first = tuple(int(block[c * ch]) for c in range(nk))
        cont = prev_last is not None and first == prev_last
        off = ng - 1 if cont else ng
        if off:
            # Group-label bookkeeping only: the kernel numbers each chunk
            # from 0 and has no offset argument. Touches ids, never keys.
            g += off
        gid[start:stop] = g
        ng = off + nch
        prev_last = tuple(int(block[(ch - 1) + c * ch]) for c in range(nk))
        del block, ukeys, g
    return gid[:N], ng


def _counts32(counts):
    if counts.size and int(counts.max()) > np.iinfo(np.int32).max:
        raise ValueError(
            "join: one key has more than 2^31-1 build rows; the expansion "
            "lane is int32. Fix: dedupe the build side or split the join.")
    return counts.astype(_I32_NP)


def _u8(valid):
    return None if valid is None else np.ascontiguousarray(valid, dtype=_U8_NP)


def _remap_into(dst, codes, valid, lut, d, label):
    """Dictionary codes -> union ranks written into `dst` (one gather).

    A valid row must carry a code in [0, d): anything else is a NAMED error,
    never a silent wrap (same rule as the chain's text key handling).
    """
    codes = np.ascontiguousarray(codes, dtype=_I32_NP)
    n = int(codes.size)
    vmask = None if valid is None else np.asarray(valid, dtype=bool)
    bad = (codes < 0) | (codes >= d)
    if vmask is not None:
        bad &= vmask
    if bad.any():
        row = int(np.flatnonzero(bad)[0])
        raise ValueError(
            f"join {label} TEXT row {row} has dictionary code {int(codes[row])} "
            f"outside [0, {d}). Fix: rebuild the column with "
            "dictionary_encode so the codes index its own dictionary.")
    if d == 0:
        dst[:] = 0
        return _u8(vmask)
    safe = codes if vmask is None else where_i32(
        _u8(vmask), codes, np.zeros(max(n, 1), _I32_NP)[:n])
    gather_i32(np.ascontiguousarray(lut, dtype=_I32_NP), safe, out=dst)
    return _u8(vmask)


def _normalize_combined(left_keys, right_keys):
    """One code lane per key column, shared by both sides: left | right.

    Integer/bool/timestamp columns pass their values through; TEXT columns
    are remapped to the sorted union of both dictionaries, so equal strings
    get equal codes whatever dictionary they came from. A combined lane is
    int32 whenever both sides fit int32 (int32/bool/TEXT-rank always do),
    int64 only for an int64/timestamp source.

    Returns `(cols, dictionaries, left col validities, right col validities,
    left row validity, right row validity)`: the left rows are `col[:n]` and
    the right rows `col[n:]` of each combined column.
    """
    dicts_out = []
    cols = []
    lvcs, rvcs = [], []
    for c, (lk, rk) in enumerate(zip(left_keys, right_keys)):
        dl = lk.get("dictionary")
        dr = rk.get("dictionary")
        lv = np.asarray(lk["values"])
        rv = np.asarray(rk["values"])
        lvcs.append(_u8(lk.get("validity")))
        rvcs.append(_u8(rk.get("validity")))
        if dl is None and dr is None:
            wide = lv.dtype == _I64_NP or rv.dtype == _I64_NP
            col = np.empty(lv.size + rv.size,
                           dtype=_I64_NP if wide else _I32_NP)
            col[:lv.size] = lv
            col[lv.size:] = rv
            cols.append(col)
            dicts_out.append(None)
            continue
        if dl is None or dr is None:
            raise ValueError(
                f"join key column {c}: one side is TEXT and the other is "
                f"not ({'text' if dl is not None else 'non-text'} vs "
                f"{'text' if dr is not None else 'non-text'}). Fix: join "
                "columns of the same logical type.")
        dl, dr = list(dl), list(dr)
        union = sorted(set(dl) | set(dr))
        rank = {v: i for i, v in enumerate(union)}
        lut_l = np.fromiter((rank[v] for v in dl), dtype=np.int32, count=len(dl))
        lut_r = np.fromiter((rank[v] for v in dr), dtype=np.int32, count=len(dr))
        col = np.empty(lv.size + rv.size, dtype=_I32_NP)
        _remap_into(col[:lv.size], lv, lk.get("validity"), lut_l, len(dl),
                    f"column {c} left")
        _remap_into(col[lv.size:], rv, rk.get("validity"), lut_r, len(dr),
                    f"column {c} right")
        cols.append(col)
        dicts_out.append(union)
    return (cols, dicts_out, lvcs, rvcs,
            _and_validity(lvcs), _and_validity(rvcs))


def _gather_key(col, idx, out=None, out_valid=None):
    """Gather a key column in its own lane (no int64 round trip)."""
    return (gather_i32(col, idx, out, out_valid) if _is_i32(col)
            else gather_i64(col, idx, out, out_valid))


def _select_key(col, mask, m):
    if _is_i32(col):
        return select_i32(col, mask, np.empty(max(m, 1), dtype=_I32_NP))
    return select_i64(col, mask, np.empty(max(m, 1), dtype=_I64_NP))


def _select_exact_i32(values, mask):
    """select_i32 sized exactly: one count pass, then the scatter."""
    m = select_count(mask)
    return select_i32(values, mask, np.empty(max(m, 1), dtype=_I32_NP)), m


# Probe rows per expansion batch: the (probe, pos, valid) triples are sized
# per batch instead of for the whole output, so a 10x fan-out does not hold
# 9 bytes x output rows of index lanes beside the output itself.
_BATCH = 1 << 16

_DUMMY_I32 = np.empty(1, dtype=_I32_NP)
_DUMMY_U8 = np.empty(1, dtype=_U8_NP)


def _expand_planner(counts, u, emit_miss):
    """A `call(probe_pos, cap, op, ov, vv)` over one shared prefix plan."""
    counts = np.ascontiguousarray(counts, dtype=_I32_NP)
    u = int(counts.size)
    starts = np.empty(max(u + 1, 1), dtype=_I32_NP)
    fn = _bind("nf_join_expand_i32",
               [_V, _Z, _V, _Z, _I32, _V, _V, _V, _V, _Z], _ct.c_int64)

    def call(pp, cap, op, ov, vv):
        pp = np.ascontiguousarray(pp, dtype=_I32_NP)
        return int(fn(_p(pp), int(pp.size), _p(counts), u,
                      1 if emit_miss else 0, _p(starts),
                      _p(op), _p(ov), _p(vv), cap))
    return call


def _emit(probe_pos, counts, u, emit_miss, key_src, key_vcs,
          left_src, left_by_op, right_src, right_by_op, mask_pos,
          want_valid):
    """Expansion + output gathers for one direction, in bounded batches.

    Key columns gather by `out_probe`. The left payload gathers by
    `out_probe` (`left_by_op`) or by `out_pos`; the right payload by
    `out_pos` or by `out_probe` (`right_by_op`, the mirror direction).
    `mask_pos` zeroes a payload gathered by `out_pos` on a miss (the other
    side is absent there). Row order is the one unbatched expansion gives.

    Returns `(key_pairs, left, right, valid)`.
    """
    n_probe = int(probe_pos.size)
    call = _expand_planner(counts, u, emit_miss)
    plan, total = [], 0
    for start in range(0, n_probe, _BATCH):
        pp = probe_pos[start:start + _BATCH]
        tb = call(pp, 0, _DUMMY_I32, _DUMMY_I32, _DUMMY_U8)
        if tb < 0:
            raise RuntimeError(f"nf_join_expand_i32 rc={tb}")
        plan.append((start, pp, tb))
        total += tb
    keys = [np.empty(max(total, 1), dtype=col.dtype)[:total]
            for col in key_src]
    kvalid = [None if vc is None else
              np.empty(max(total, 1), dtype=_U8_NP)[:total] for vc in key_vcs]
    left = (None if left_src is None else
            np.empty(max(total, 1), dtype=_I32_NP)[:total])
    right = (None if right_src is None else
             np.empty(max(total, 1), dtype=_I32_NP)[:total])
    valid = (np.empty(max(total, 1), dtype=_U8_NP)[:total] if want_valid
             else None)

    def payload(src, idx, mask, tb, dest):
        nonlocal zb
        if src.size:
            r = gather_i32(src, idx, out=dest, out_valid=pvb[:tb])
        else:
            dest[:tb] = 0
            r = dest
        if mask is not None:
            if zb is None:
                zb = np.zeros(max(bs, 1), dtype=_I32_NP)
            # elementwise kernel: out may alias t (reads t[i] before writing)
            r = where_i32(mask, r, zb[:tb], out=dest)
        return r

    # One buffer block for the whole second pass, sized by the largest batch
    # expansion: every batch writes into these, so the loop allocates nothing
    # (the allocator high-water used to grow by the churn of ~10 batch-sized
    # temporaries per batch). Payloads gather straight into their destination.
    bs = max((tb for _, _, tb in plan), default=0)
    opb = np.empty(max(bs, 1), dtype=_I32_NP)
    ovb = np.empty(max(bs, 1), dtype=_I32_NP)
    vvb = np.empty(max(bs, 1), dtype=_U8_NP)
    pvb = np.empty(max(bs, 1), dtype=_U8_NP)
    zb = None                        # only a masked payload needs it
    w = 0
    for start, pp, tb in plan:
        if tb == 0:
            continue
        op = opb[:tb]
        ov = ovb[:tb]
        vv = vvb[:tb]
        got = call(pp, tb, op, ov, vv)
        if got != tb:
            raise RuntimeError(
                f"nf_join_expand_i32 second pass returned {got} != {tb}")
        # The kernel reports the probe row RELATIVE to the slice it was
        # given; the public row index is the batch offset plus that. ID
        # bookkeeping only, never key data.
        if start:
            op += start
        for c, col in enumerate(key_src):
            _gather_key(col, op, out=keys[c][w:w + tb], out_valid=pvb[:tb])
            if kvalid[c] is not None:
                gather_u8(key_vcs[c], op, out=kvalid[c][w:w + tb],
                          out_valid=pvb[:tb])
        if left is not None:
            idx = op if left_by_op else ov
            payload(left_src, idx, vv if mask_pos and not left_by_op else None,
                    tb, left[w:w + tb])
        if right is not None:
            idx = op if right_by_op else ov
            payload(right_src, idx,
                    vv if mask_pos and not right_by_op else None, tb,
                    right[w:w + tb])
        if valid is not None:
            valid[w:w + tb] = vv
        w += tb
    key_pairs = list(zip(keys, kvalid))
    return key_pairs, left, right, valid


def join_many_i32(left_keys, left_values, right_keys, right_values, how,
                  threads=16):
    """Fast single-key int32 many-to-many hash join (inner/left), P2.

    Same row order and values as join_general for one int32 key with no
    validity/dictionaries: probe order primary, build input order inside a
    duplicate key. Returns raw int32 arrays in the same wrapper shape used by
    join_api's fast path.
    """
    if how not in ("inner", "left"):
        raise ValueError("join_many_i32 supports only inner/left")
    rk = np.ascontiguousarray(right_keys, dtype=_I32_NP)
    lk = np.ascontiguousarray(left_keys, dtype=_I32_NP)
    rv = np.ascontiguousarray(right_values, dtype=_I32_NP)
    lv = np.ascontiguousarray(left_values, dtype=_I32_NP)
    m = int(rk.size)
    n = int(lk.size)
    if m == 0 or n == 0:
        return None
    emit_miss = how == "left"
    cap = 1
    need = max(2, 2 * m + 1)
    while cap < need:
        cap <<= 1
    d1 = np.empty(1, dtype=_I32_NP)
    du = np.empty(1, dtype=_U8_NP)
    # Small inputs keep the serial kernel; big inputs use the parallel one.
    use_mt = threads is not None and int(threads) > 1 and n >= 65536
    if use_mt:
        table = np.empty(cap, dtype=np.int64)
        cursor = np.empty(cap, dtype=_I32_NP)
        right_pos = np.empty(m, dtype=_I32_NP)
        left_gid = np.empty(n, dtype=_I32_NP)
        chunk_totals = np.empty(66, dtype=np.int64)
        fn = _bind("nf_join_many_i32_mt", [
            _V, _Z, _V, _Z, _V, _V, _Z,
            _V, _V, _V, _V, _I32,
            _V, _V, _V, _V, _Z, _V, _Z,
        ], _I64)
        common = (
            _p(rk), m, _p(lk), n, _p(lv), _p(rv), cap,
            _p(table), _p(cursor), _p(right_pos), _p(left_gid),
            1 if emit_miss else 0,
        )
        nth = int(threads)
        total = int(fn(*common, _p(d1), _p(d1), _p(d1), _p(du), 0,
                       _p(chunk_totals), nth))
        name = "nf_join_many_i32_mt"
    else:
        tkeys = np.empty(cap, dtype=_I32_NP)
        tgid = np.empty(cap, dtype=_I32_NP)
        counts = np.empty(m, dtype=_I32_NP)
        cursor = np.empty(m, dtype=_I32_NP)
        right_pos = np.empty(m, dtype=_I32_NP)
        left_gid = np.empty(n, dtype=_I32_NP)
        fn = _bind("nf_join_many_i32", [
            _V, _Z, _V, _Z, _V, _V, _Z,
            _V, _V, _V, _V, _V, _V, _I32,
            _V, _V, _V, _V, _Z,
        ], _I64)
        common = (
            _p(rk), m, _p(lk), n, _p(lv), _p(rv), cap,
            _p(tkeys), _p(tgid), _p(counts), _p(cursor), _p(right_pos),
            _p(left_gid), 1 if emit_miss else 0,
        )
        total = int(fn(*common, _p(d1), _p(d1), _p(d1), _p(du), 0))
        name = "nf_join_many_i32"
    if total < 0:
        raise RuntimeError(f"{name} rc={total}")
    if total == 0:
        empty = np.empty(0, dtype=_I32_NP)
        ev = np.empty(0, dtype=_U8_NP)
        return (empty, empty.copy(), empty.copy(), None if not emit_miss else ev)
    ok = np.empty(total, dtype=_I32_NP)
    ol = np.empty(total, dtype=_I32_NP)
    orr = np.empty(total, dtype=_I32_NP)
    if use_mt:
        # MT inner never writes out_valid; pass a one-byte dummy pointer
        # and skip allocating the full validity lane.
        ov = np.empty(total, dtype=bool) if emit_miss else du
        got = int(fn(*common, _p(ok), _p(ol), _p(orr), _p(ov), total,
                     _p(chunk_totals), nth))
    else:
        ov = np.empty(total, dtype=bool)
        got = int(fn(*common, _p(ok), _p(ol), _p(orr), _p(ov), total))
    if got != total:
        raise RuntimeError(f"{name} fill rc={got} != {total}")
    return ok, ol, orr, (ov if emit_miss else None)


# --------------------------------------------------------------------------
# the join
# --------------------------------------------------------------------------

def join_general(left_keys, left_values, right_keys, right_values, how,
                 threads=16):
    """The general equi-join (see the module doc).

    `left_keys` / `right_keys`: lists of key column records
    `{"values": 1-D array, "validity": bool array|None,
    "dictionary": list[str]|None}`; a dictionary marks a TEXT column whose
    values are int32 codes into it. `*_values`: `(int32 values,
    validity|None)` or None.

    Returns `{"keys": [(values, valid|None), ...], "dictionaries":
    [list|None, ...], "left": (int32, valid|None)|None, "right": ...,
    "valid": u8|None}`; `semi`/`anti` return only keys/left. Key codes are
    the shared space values (TEXT: the sorted union of both dictionaries,
    returned per column as `dictionaries`).
    """
    if how not in HOWS:
        raise ValueError(
            f"join how must be one of {'/'.join(HOWS)}, got {how!r}.")
    nk = len(left_keys)
    if nk == 0 or nk != len(right_keys):
        raise ValueError(
            f"join needs the same key column count on both sides, got "
            f"{nk} left and {len(right_keys)} right.")
    n = int(np.asarray(left_keys[0]["values"]).size)
    m = int(np.asarray(right_keys[0]["values"]).size)
    if any(int(np.asarray(k["values"]).size) != n for k in left_keys):
        raise ValueError("join: left key columns must share one length")
    if any(int(np.asarray(k["values"]).size) != m for k in right_keys):
        raise ValueError("join: right key columns must share one length")
    if left_values is not None and int(left_values[0].size) != n:
        raise ValueError("join: left values length != left keys length")
    if right_values is not None and int(right_values[0].size) != m:
        raise ValueError("join: right values length != right keys length")
    if n + m > np.iinfo(np.int32).max:
        raise ValueError(
            "join: more than 2^31-1 rows over both sides; positions are int32.")

    # --- 0. one combined code lane per key column, left rows first
    cols, dicts_out, lvcs, rvcs, lvalid, rvalid = _normalize_combined(
        left_keys, right_keys)

    # --- 1. stable lexicographic sort of the combined rows
    perm = _tuple_sort(cols)
    N = n + m

    # --- 2. shared dense key ids over the combined rows (chunked)
    gid, ng = _group_ids(cols, perm)

    # --- 3. the side masks and validity in the sorted space. `perm[s] >= n`
    # marks a build row: the side label is re-derived from the permutation
    # instead of materialising (and gathering) a label array.
    need_primary = how != "right"
    need_mirror = how in ("right", "outer")
    sorted_valid = None
    if lvalid is not None or rvalid is not None:
        comb_valid = np.concatenate([_pad_valid(lvalid, n),
                                     _pad_valid(rvalid, m)])
        sorted_valid = gather_u8(comb_valid, perm)
        del comb_valid
    if need_primary:
        keep_b = compare_scalar_i32(perm, n, _GE)
        if sorted_valid is not None:
            keep_b = mask_and(keep_b, sorted_valid)
        build_rows, nb = _select_exact_i32(perm, keep_b)
        sel_gid, _nb = _select_exact_i32(gid, keep_b)
        del keep_b
        counts = _counts32(group_count(sel_gid, ng))
        del sel_gid
    if need_mirror:
        keep_l = compare_scalar_i32(perm, n, _LT)
        if sorted_valid is not None:
            keep_l = mask_and(keep_l, sorted_valid)
        left_rows, nl = _select_exact_i32(perm, keep_l)
        sel_gid_l, _ = _select_exact_i32(gid, keep_l)
        del keep_l
        counts_l = _counts32(group_count(sel_gid_l, ng))
        del sel_gid_l
    del sorted_valid

    # --- 4. probe key id back in the original probe order: one scatter
    # (`gid_orig[perm] = gid`) is the inverse permutation without a second
    # sort and without its scratch.
    gid_orig = np.empty(max(N, 1), dtype=_I32_NP)
    gid_orig[perm] = gid
    del perm, gid
    if need_primary:
        probe_gid = gid_orig[:n]
        if lvalid is not None:
            probe_pos = where_i32(
                lvalid, probe_gid, np.full(max(n, 1), -1, dtype=_I32_NP)[:n])
        else:
            probe_pos = probe_gid
    if need_mirror:
        mirror_pos = gid_orig[n:]
        if rvalid is not None:
            mirror_pos = where_i32(
                rvalid, mirror_pos, np.full(max(m, 1), -1, dtype=_I32_NP)[:m])
    del gid_orig

    # --- semi / anti: probe rows by match existence, no expansion
    if how in ("semi", "anti"):
        nvalid = _ones(n) if lvalid is None else lvalid
        hit = mask_and(nvalid, compare_scalar_i64(gather_i64(counts, probe_gid),
                                                  0, _GT))
        keep_p = hit if how == "semi" else compare_scalar_u8(hit, 0, _EQ)
        kp = select_count(keep_p)
        out = {"keys": [(_select_key(col[:n], keep_p, kp),
                         _select_valid(vv, keep_p, kp))
                        for col, vv in zip(cols, lvcs)],
               "dictionaries": dicts_out,
               "left": (None if left_values is None else
                        (select_i32(left_values[0], keep_p,
                                    np.empty(max(kp, 1), dtype=_I32_NP)), None)),
               "right": None, "valid": None}
        return out

    # --- 5. expansion + output gathers, batched per direction
    emit_miss = how in ("left", "right", "outer")
    if need_primary:
        build_payload = (None if right_values is None else
                         gather_i32(right_values[0], build_rows - n))
        del build_rows
        keys_out, left_out, right_out, out_valid = _emit(
            probe_pos, counts, ng, emit_miss,
            [col[:n] for col in cols], lvcs,
            None if left_values is None else left_values[0], True,
            build_payload,
            False, how != "inner", how != "inner")
        del probe_pos, counts, build_payload
        if how == "inner":
            return {"keys": keys_out, "dictionaries": dicts_out,
                    "left": (None if left_out is None else (left_out, None)),
                    "right": (None if right_out is None else (right_out, None)),
                    "valid": None}
        if how == "left":
            return {"keys": keys_out, "dictionaries": dicts_out,
                    "left": (None if left_out is None else (left_out, None)),
                    "right": (None if right_out is None else (right_out, None)),
                    "valid": out_valid}

    # --- 6. mirror direction for right / outer: build rows as probe
    left_payload = (None if left_values is None else
                    gather_i32(left_values[0], left_rows))
    del left_rows
    keys_m, left_m, right_m, m_valid = _emit(
        mirror_pos, counts_l, ng, True,
        [col[n:] for col in cols], rvcs,
        left_payload, False,
        None if right_values is None else right_values[0], True,
        True, True)
    del mirror_pos, counts_l, left_payload

    if how == "right":
        return {"keys": keys_m, "dictionaries": dicts_out,
                "left": (None if left_m is None else (left_m, None)),
                "right": (None if right_m is None else (right_m, None)),
                "valid": m_valid}

    # --- outer: the left result, then the build-only rows in build order
    miss = compare_scalar_u8(m_valid, 0, _EQ)
    n_miss = select_count(miss)
    out = {"keys": [], "dictionaries": dicts_out, "left": None, "right": None}
    for c, (kv, kvalid) in enumerate(keys_out):
        mv, mvalid = keys_m[c]
        mv = _select_key(mv, miss, n_miss)
        mvalid = _select_valid(mvalid, miss, n_miss)
        vals = np.concatenate([kv, mv])
        if kvalid is None and mvalid is None:
            vv = None
        else:
            vv = np.concatenate([_pad_valid(kvalid, kv.size),
                                _pad_valid(mvalid, mv.size)])
        out["keys"].append((vals, vv))
    if left_values is not None:
        lv = left_out
        lv2 = select_i32(left_m, miss,
                        np.empty(max(n_miss, 1), dtype=_I32_NP))
        out["left"] = (np.concatenate([lv, lv2]), None)
    if right_values is not None:
        rv = right_out
        rv2 = select_i32(right_m, miss,
                        np.empty(max(n_miss, 1), dtype=_I32_NP))
        out["right"] = (np.concatenate([rv, rv2]), None)
    out["valid"] = np.concatenate(
        [np.asarray(out_valid, dtype=_U8_NP),
         np.zeros(max(n_miss, 1), dtype=_U8_NP)[:n_miss]])
    return out
