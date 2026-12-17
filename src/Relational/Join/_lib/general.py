# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""General equi-join over the native kernels (S14 Block 4).

The one-key inner/left hash join in `native.py` keeps its contract and its
speed. This module is the complete join beside it: composite keys, text
keys (already code-remapped by the caller), a non-unique build side
(many-to-many), and `right` / `outer` / `semi` / `anti`.

Everything per row runs in a Rust kernel; this module only moves buffers
and decides sizes:

1. every key column is an int64 code lane in ONE space shared by both
   sides (text arrives as union-dictionary ranks from the caller);
2. the rows of both sides are stably sorted by the key tuple
   (`nf_sort_perm_i64`, one pass per column, last column first - stable
   passes give lexicographic order);
3. `nf_group_id_sorted_i64` assigns dense key ids over the combined rows,
   so both sides share one numbering;
4. build ranges per key id come from the build rows in that sorted space
   (the stable sort keeps the build's original order inside a key);
5. `nf_join_expand_i32` turns (probe key id, build range) into the output
   (probe row, build position, valid) triples - the Cartesian expansion;
6. every output column is a `nf_gather_*` by those two index columns.

No NumPy/Pandas row compute: NumPy moves buffers (`ascontiguousarray`,
`concatenate` of already-computed outputs), pandas is only the oracle.

Lanes: key codes int64, ids/masks int32, payloads int32 (the public
payload contract), validity u8. Row counts must fit int32 positions
(2^31-1), the same bound every gather lane has.
"""

import ctypes as _ct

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
_EQ, _GT = 0, 4

# The join result kinds (also the declared public `how` names).
HOWS = ("inner", "left", "right", "outer", "semi", "anti")


def _ones(n):
    """A u8 all-valid mask for a kernel that requires a non-null validity."""
    return np.ones(max(int(n), 1), dtype=_U8_NP)[:n]


def _bind(name, argtypes, restype=_I32):
    fn = _sym(_require_native(), name)
    fn.argtypes = argtypes
    fn.restype = restype
    return fn


def _p(a):
    return a.ctypes.data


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


def gather_i32(values, idx):
    return _gather("i32", np.ascontiguousarray(values, dtype=_I32_NP), idx,
                   _I32_NP)


def gather_i64(values, idx):
    return _gather("i64", np.ascontiguousarray(values, dtype=_I64_NP), idx,
                   _I64_NP)


def gather_u8(values, idx):
    return _gather("u8", np.ascontiguousarray(values, dtype=_U8_NP), idx,
                   _U8_NP)


def _gather(lane, values, idx, out_dtype):
    idx = np.ascontiguousarray(idx, dtype=_I32_NP)
    n = int(idx.size)
    nv = int(values.size)
    out = np.empty(max(n, 1), dtype=out_dtype)
    ov = np.empty(max(n, 1), dtype=_U8_NP)
    vv = _ones(nv)
    rc = int(_bind("nf_gather_" + lane, [_V, _V, _Z, _V, _Z, _V, _V])(
        _p(values), _p(vv), nv, _p(idx), n, _p(out), _p(ov)))
    if rc != 0:
        raise RuntimeError(f"nf_gather_{lane} rc={rc}")
    return out[:n]


def _select(lane, values, mask):
    dt = {"i32": _I32_NP, "i64": _I64_NP, "u8": _U8_NP}[lane]
    values = np.ascontiguousarray(values, dtype=dt)
    mask = np.ascontiguousarray(mask, dtype=_U8_NP)
    n = int(values.size)
    out = np.empty(max(n, 1), dtype=dt)
    m = int(_bind("nf_select_scatter_" + lane, [_V, _V, _Z, _V],
                  _ct.c_int64)(_p(values), _p(mask), n, _p(out)))
    if m < 0:
        raise RuntimeError(f"nf_select_scatter_{lane} rc={m}")
    return out[:m]


def select_i32(values, mask):
    return _select("i32", values, mask)


def select_i64(values, mask):
    return _select("i64", values, mask)


def select_u8(values, mask):
    return _select("u8", values, mask)


def group_id_sorted(key_block, n, nkeys):
    """Dense key ids over lexicographically sorted SoA int64 key rows."""
    n, nkeys = int(n), int(nkeys)
    key_block = np.ascontiguousarray(key_block, dtype=_I64_NP)
    gid = np.empty(max(n, 1), dtype=_I32_NP)
    ukeys = np.empty(max(nkeys * n, 1), dtype=_I64_NP)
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


def where_i32(mask, t, f):
    """`mask ? t : f` over int32 lanes (mask u8, all inputs fully valid)."""
    mask = np.ascontiguousarray(mask, dtype=_U8_NP)
    t = np.ascontiguousarray(t, dtype=_I32_NP)
    f = np.ascontiguousarray(f, dtype=_I32_NP)
    n = int(t.size)
    out = np.empty(max(n, 1), dtype=_I32_NP)
    mv, tv, fv = _ones(n), _ones(n), _ones(n)
    rc = int(_bind("nf_where_i32",
                   [_V, _V, _V, _V, _V, _V, _Z, _V, _V])(
        _p(mask), _p(mv), _p(t), _p(tv), _p(f), _p(fv), n, _p(out), None))
    if rc != 0:
        raise RuntimeError(f"nf_where_i32 rc={rc}")
    return out[:n]


def expand(probe_pos, run_counts, u, emit_miss):
    """Many-to-many expansion -> (out_probe, out_pos, out_valid).

    `probe_pos[i]` is the dense build key id of probe row `i` (-1 = miss);
    `run_counts[p]` is the number of build rows of key id `p`.
    """
    probe_pos = np.ascontiguousarray(probe_pos, dtype=_I32_NP)
    run_counts = np.ascontiguousarray(run_counts, dtype=_I32_NP)
    n, u = int(probe_pos.size), int(run_counts.size)
    starts = np.empty(max(u + 1, 1), dtype=_I32_NP)
    fn = _bind("nf_join_expand_i32",
               [_V, _Z, _V, _Z, _I32, _V, _V, _V, _V, _Z], _ct.c_int64)

    def call(cap, op, ov, vv):
        return int(fn(_p(probe_pos), n, _p(run_counts), u,
                      1 if emit_miss else 0, _p(starts),
                      _p(op), _p(ov), _p(vv), cap))

    total = call(0, np.empty(1, _I32_NP), np.empty(1, _I32_NP),
                 np.empty(1, _U8_NP))
    if total < 0:
        raise RuntimeError(f"nf_join_expand_i32 rc={total}")
    op = np.empty(max(total, 1), dtype=_I32_NP)
    ov = np.empty(max(total, 1), dtype=_I32_NP)
    vv = np.empty(max(total, 1), dtype=_U8_NP)
    got = call(total, op, ov, vv)
    if got != total:
        raise RuntimeError(
            f"nf_join_expand_i32 second pass returned {got} != {total}")
    return op[:total], ov[:total], vv[:total]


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


def _select_valid(valid, mask):
    return None if valid is None else select_u8(valid, mask)


def _gather_valid(valid, idx):
    return None if valid is None else gather_u8(valid, idx)


def _pad_valid(mask, n):
    """Length-n u8 mask; None becomes all-valid."""
    if mask is None:
        return np.ones(max(n, 1), dtype=_U8_NP)[:n]
    return np.ascontiguousarray(mask[:n], dtype=_U8_NP)


def _tuple_sort(cols):
    """Stable lexicographic sort of int64 columns -> int32 perm.

    One stable radix pass per column, LAST column first, each pass sorting
    the already-permuted column and the permutations COMPOSED. Radix sort
    is stable, so c_k first and c_0 last gives the lexicographic order of
    (c_0, ..., c_k).
    """
    n = int(cols[0].size) if cols else 0
    perm = np.arange(n, dtype=_I32_NP)
    for c in range(len(cols) - 1, -1, -1):
        sub = sort_perm_i64(gather_i64(cols[c], perm))
        perm = gather_i32(perm, sub)      # compose: perm[sub]
    return perm


def _sorted_block(cols, perm):
    """Gather every column by `perm` and stack as the SoA i64 block."""
    n = int(perm.size)
    block = np.empty(max(n * len(cols), 1), dtype=_I64_NP)
    for c, col in enumerate(cols):
        block[c * n:(c + 1) * n] = gather_i64(col, perm)
    return block


def _counts32(counts):
    if counts.size and int(counts.max()) > np.iinfo(np.int32).max:
        raise ValueError(
            "join: one key has more than 2^31-1 build rows; the expansion "
            "lane is int32. Fix: dedupe the build side or split the join.")
    return counts.astype(_I32_NP)


def _u8(valid):
    return None if valid is None else np.ascontiguousarray(valid, dtype=_U8_NP)


def _remap_codes(codes, valid, lut, d, label):
    """Dictionary codes -> union ranks through `lut` (one gather pass).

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
        return np.zeros(n, dtype=_I64_NP), np.zeros(max(n, 1), dtype=_U8_NP)[:n]
    safe = codes if vmask is None else where_i32(_u8(vmask), codes,
                                                np.zeros(max(n, 1), _I32_NP)[:n])
    out = gather_i32(np.ascontiguousarray(lut, dtype=_I32_NP), safe)
    return out.astype(_I64_NP), _u8(vmask)


def _normalize_keys(left_keys, right_keys):
    """One int64 code lane per key column, shared by both sides.

    Integer/bool/timestamp columns pass their values through (int64); TEXT
    columns are remapped to the sorted union of both dictionaries, so equal
    strings get equal codes whatever dictionary they came from. Returns
    `(left cols, right cols, output dictionaries)` as `(codes, validity)`.
    """
    lcols, rcols, dicts_out = [], [], []
    for c, (lk, rk) in enumerate(zip(left_keys, right_keys)):
        dl = lk.get("dictionary")
        dr = rk.get("dictionary")
        if dl is None and dr is None:
            lcols.append((np.asarray(lk["values"], dtype=_I64_NP),
                          _u8(lk.get("validity"))))
            rcols.append((np.asarray(rk["values"], dtype=_I64_NP),
                          _u8(rk.get("validity"))))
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
        lc, lv = _remap_codes(lk["values"], lk.get("validity"), lut_l, len(dl),
                             f"column {c} left")
        rc, rv = _remap_codes(rk["values"], rk.get("validity"), lut_r, len(dr),
                             f"column {c} right")
        lcols.append((lc, lv))
        rcols.append((rc, rv))
        dicts_out.append(union)
    return lcols, rcols, dicts_out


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
    int64 in the shared space (TEXT: the sorted union of both dictionaries,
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

    # --- 0. one int64 code lane per key column, shared by both sides
    lcols, rcols, dicts_out = _normalize_keys(left_keys, right_keys)

    # --- 1. validity per row (a row is a valid key only when all are valid)
    lvalid = _and_validity([v for _x, v in lcols])
    rvalid = _and_validity([v for _x, v in rcols])

    # --- 2. combined rows, side label, stable lexicographic sort
    N = n + m
    cols = [np.concatenate([np.asarray(lv, dtype=_I64_NP),
                            np.asarray(rv, dtype=_I64_NP)])
            for lv, rv in zip([x for x, _ in lcols],
                              [x for x, _ in rcols])]
    side = np.zeros(max(N, 1), dtype=_I32_NP)
    side[n:N] = 1
    side = side[:N]
    perm = _tuple_sort(cols)
    block = _sorted_block(cols, perm)
    side_sorted = gather_i32(side, perm)
    # Row validity over the COMBINED rows (left rows then right rows), so a
    # gather by `perm` (which indexes both sides) stays in range.
    if lvalid is None and rvalid is None:
        comb_valid = None
    else:
        comb_valid = np.concatenate([_pad_valid(lvalid, n),
                                    _pad_valid(rvalid, m)])

    # --- 3. shared dense key ids over the combined rows
    gid, ng = group_id_sorted(block, N, nk)

    # --- 4. build rows in the same sorted space and their ranges per id
    keep_b = compare_scalar_i32(side_sorted, 1, _EQ)
    if comb_valid is not None:
        keep_b = mask_and(keep_b, gather_u8(comb_valid, perm))
    build_rows = select_i32(perm, keep_b)        # combined positions
    counts = _counts32(group_count(select_i32(gid, keep_b), ng))

    # --- 5. probe key id in the original probe order (inverse permutation)
    inv = sort_perm_i32(perm)
    gid_orig = gather_i32(gid, inv)
    probe_gid = gid_orig[:n]
    if lvalid is not None:
        probe_pos = where_i32(
            lvalid, probe_gid, np.full(max(n, 1), -1, dtype=_I32_NP)[:n])
    else:
        probe_pos = probe_gid

    # --- semi / anti: probe rows by match existence, no expansion
    if how in ("semi", "anti"):
        nvalid = _ones(n) if lvalid is None else lvalid
        hit = mask_and(nvalid, compare_scalar_i64(gather_i64(counts, probe_gid),
                                                  0, _GT))
        keep_p = hit if how == "semi" else compare_scalar_u8(hit, 0, _EQ)
        out = {"keys": [(select_i64(v, keep_p), _select_valid(vv, keep_p))
                        for v, vv in lcols],
               "dictionaries": dicts_out,
               "left": (None if left_values is None
                        else (select_i32(left_values[0], keep_p), None)),
               "right": None, "valid": None}
        return out

    # --- 6. expansion (misses kept only when one side may be absent)
    emit_miss = how in ("left", "right", "outer")
    out_probe, out_pos, out_valid = expand(probe_pos, counts, ng, emit_miss)

    # --- 7. primary direction: probe rows preserved (inner / left)
    keys_out = [(gather_i64(v, out_probe), _gather_valid(vv, out_probe))
                for v, vv in lcols]
    left_out = (None if left_values is None else
                (gather_i32(left_values[0], out_probe), None))
    right_out = None
    if right_values is not None:
        build_payload = gather_i32(right_values[0], build_rows - n)
        got = (gather_i32(build_payload, out_pos) if build_payload.size
               else np.zeros(max(out_pos.size, 1), dtype=_I32_NP)[:out_pos.size])
        zeros = np.zeros(max(got.size, 1), dtype=_I32_NP)[:got.size]
        right_out = (where_i32(out_valid, got, zeros), None)

    if how == "inner":
        return {"keys": keys_out, "dictionaries": dicts_out,
                "left": left_out, "right": right_out, "valid": None}
    if how == "left":
        return {"keys": keys_out, "dictionaries": dicts_out,
                "left": left_out, "right": right_out, "valid": out_valid}

    # --- 8. mirror direction for right / outer: build rows as probe ------
    mirror_pos = gid_orig[n:]
    if rvalid is not None:
        mirror_pos = where_i32(
            rvalid, mirror_pos, np.full(max(m, 1), -1, dtype=_I32_NP)[:m])
    keep_l = compare_scalar_i32(side_sorted, 0, _EQ)
    if comb_valid is not None:
        keep_l = mask_and(keep_l, gather_u8(comb_valid, perm))
    left_rows = select_i32(perm, keep_l)          # original left positions
    counts_l = _counts32(group_count(select_i32(gid, keep_l), ng))
    m_probe, m_pos, m_valid = expand(mirror_pos, counts_l, ng, True)

    keys_m = [(gather_i64(v, m_probe), _gather_valid(vv, m_probe))
              for v, vv in rcols]
    right_m = (None if right_values is None else
               (gather_i32(right_values[0], m_probe), None))
    left_m = None
    if left_values is not None:
        left_payload = gather_i32(left_values[0], left_rows)
        got_l = (gather_i32(left_payload, m_pos) if left_payload.size
                 else np.zeros(max(m_pos.size, 1), dtype=_I32_NP)[:m_pos.size])
        zeros_l = np.zeros(max(got_l.size, 1), dtype=_I32_NP)[:got_l.size]
        left_m = (where_i32(m_valid, got_l, zeros_l), None)

    if how == "right":
        return {"keys": keys_m, "dictionaries": dicts_out,
                "left": left_m, "right": right_m, "valid": m_valid}

    # --- outer: the left result, then the build-only rows in build order
    miss = compare_scalar_u8(m_valid, 0, _EQ)
    n_miss = select_count(miss)
    out = {"keys": [], "dictionaries": dicts_out, "left": None, "right": None}
    for c, (kv, kvalid) in enumerate(keys_out):
        mv, mvalid = keys_m[c]
        mv = select_i64(mv, miss)
        mvalid = _select_valid(mvalid, miss)
        vals = np.concatenate([kv, mv])
        if kvalid is None and mvalid is None:
            vv = None
        else:
            vv = np.concatenate([_pad_valid(kvalid, kv.size),
                                _pad_valid(mvalid, mv.size)])
        out["keys"].append((vals, vv))
    if left_values is not None:
        lv, _lv_valid = left_out
        lv2 = select_i32(left_m[0], miss)
        out["left"] = (np.concatenate([lv, lv2]), None)
    if right_values is not None:
        rv, _rv_valid = right_out
        rv2 = select_i32(right_m[0], miss)
        out["right"] = (np.concatenate([rv, rv2]), None)
    out["valid"] = np.concatenate(
        [np.asarray(out_valid, dtype=_U8_NP),
         np.zeros(max(n_miss, 1), dtype=_U8_NP)[:n_miss]])
    return out
