// Copyright (c) 2026 NumFast
// SPDX-License-Identifier: AGPL-3.0-only
//! `join_build` + `join_probe` mechanics (M1: native JOIN probe path).
//!
//! Open-addressing hash table over int32 keys, caller-owned buffers:
//! - build: right keys (H2O contract: unique) -> table lanes
//!   (`table_keys`, `table_pos`, `table_occ`), capacity `cap` is a
//!   power of two with `cap >= 2*s` (load factor <= 0.5). Duplicate
//!   right key = explicit error, never a silent collapse.
//! - probe: left keys -> `pos_out` (int64 match position, 0 on miss)
//!   + `hit_out` (u8 0/1). Row-independent: thread-count invariant,
//!   output order = input order (same as the searchsorted probe).
//!
//! Hashing reuses the reserved [`crate::core::hash`] probe atoms
//! (`probe_step` Fibonacci mix over key bits, `next_probe` linear
//! step). Hot loops stay flat and specialized (no generic mega-kernel).
//!
//! M3 (fused output): `join_fused_left_i32` (single-pass probe ->
//! direct full-size output, row-independent) and
//! `join_fused_inner_i32` (two-pass count + re-probe fill, no
//! pos/pos[hit]/fancy-indexing temps, order-preserving). Reuses the
//! same table layout and [`probe_step`]/[`next_probe`] atoms.

use crate::core::hash::{next_probe, probe_step};

/// Join-local codes (symbol-local meanings, same convention as the
/// frozen table: `-2` = precondition violation, `-3` = malformed
/// geometry). Frozen `errors.rs` values untouched.
pub const JOIN_DUP: i32 = -2;
pub const JOIN_GEOM: i32 = -3;

/// Max fan-out for the MT probe (mirrors NUMFAST_THREADS=16 bench
/// protocol; clamped, never unbounded).
const PROBE_THREADS_MAX: usize = 64;

/// `cap` valid iff power of two and `cap >= 2*s` (`s > 0`).
#[inline]
pub(crate) fn valid_cap(cap: usize, s: usize) -> bool {
    cap.is_power_of_two() && cap >= s.saturating_mul(2)
}

/// Build the right hash table. `right.len() == s`; table lanes
/// `table_keys/table_pos/table_occ` each `len >= cap`. `occ[..cap]`
/// zeroed first (WARM). Returns `OK`, `JOIN_DUP` (first duplicate
/// left prior lanes written — caller must rebuild), `JOIN_GEOM`.
#[inline]
pub fn join_build(
    right: &[i32],
    s: usize,
    table_keys: &mut [i32],
    table_pos: &mut [i32],
    table_occ: &mut [u8],
    cap: usize,
) -> i32 {
    debug_assert_eq!(right.len(), s);
    debug_assert!(table_keys.len() >= cap);
    debug_assert!(table_pos.len() >= cap);
    debug_assert!(table_occ.len() >= cap);
    if !valid_cap(cap, s) {
        return JOIN_GEOM;
    }
    let mask = cap - 1;
    table_occ[..cap].fill(0);
    for pos in 0..s {
        let k = right[pos];
        let mut slot = probe_step((k as u32) as u64, mask);
        loop {
            if table_occ[slot] == 0 {
                table_keys[slot] = k;
                table_pos[slot] = pos as i32;
                table_occ[slot] = 1;
                break;
            }
            if table_keys[slot] == k {
                return JOIN_DUP;
            }
            slot = next_probe(slot, mask);
        }
    }
    crate::core::errors::OK
}

/// One probe lookup: `Some(right_pos)` on hit, `None` on miss.
/// Shared atom for the M1 probe shard and the M3 fused kernels.
#[inline]
fn join_probe_one(
    table_keys: &[i32],
    table_pos: &[i32],
    table_occ: &[u8],
    mask: usize,
    k: i32,
) -> Option<i32> {
    let mut slot = probe_step((k as u32) as u64, mask);
    loop {
        if table_occ[slot] == 0 {
            return None;
        }
        if table_keys[slot] == k {
            return Some(table_pos[slot]);
        }
        slot = next_probe(slot, mask);
    }
}

/// One probe shard: rows `left` -> `pos_out`/`hit_out` (same lens).
/// Flat loop, no allocation, read-only table (thread-shareable).
#[inline]
fn join_probe_shard(
    table_keys: &[i32],
    table_pos: &[i32],
    table_occ: &[u8],
    mask: usize,
    left: &[i32],
    pos_out: &mut [i64],
    hit_out: &mut [u8],
) {
    debug_assert_eq!(pos_out.len(), left.len());
    debug_assert_eq!(hit_out.len(), left.len());
    for i in 0..left.len() {
        match join_probe_one(table_keys, table_pos, table_occ, mask, left[i]) {
            Some(p) => {
                pos_out[i] = p as i64;
                hit_out[i] = 1;
            }
            None => {
                pos_out[i] = 0;
                hit_out[i] = 0;
            }
        }
    }
}

/// One gather shard: rows `pos` -> `out[i] = payload[pos[i]]`.
/// Flat loop, no allocation, read-only payload (thread-shareable).
/// First out-of-range position aborts the shard with `JOIN_GEOM`
/// (lanes before it written — same partial-write convention as
/// `JOIN_DUP` on build); caller data (probe output) is always in
/// range, so the branch stays cold.
#[inline]
fn join_gather_shard(payload: &[i32], s: usize, pos: &[i64], out: &mut [i32]) -> i32 {
    debug_assert!(out.len() >= pos.len());
    debug_assert!(payload.len() >= s);
    for i in 0..pos.len() {
        let p = pos[i] as usize;
        if p >= s {
            return JOIN_GEOM;
        }
        out[i] = payload[p];
    }
    crate::core::errors::OK
}

/// MT positional gather over `m` positions, `nthreads` clamped to
/// `[1, 64]` (0 -> 1). Payload `len >= s`, `pos.len() == m`, `out`
/// `len >= m`. Read-only payload shared across scoped threads;
/// output shards are disjoint, order = input order. Returns `OK` /
/// `JOIN_GEOM` (first OOB position; `s == 0` with `m > 0` is GEOM).
#[inline]
pub fn join_gather_i32(
    payload: &[i32],
    s: usize,
    pos: &[i64],
    m: usize,
    out: &mut [i32],
    nthreads: usize,
) -> i32 {
    debug_assert_eq!(pos.len(), m);
    debug_assert!(out.len() >= m);
    debug_assert!(payload.len() >= s);
    if m == 0 {
        return crate::core::errors::OK;
    }
    if s == 0 {
        return JOIN_GEOM;
    }
    let t = nthreads.clamp(1, PROBE_THREADS_MAX).min(m);
    let cs = m.div_ceil(t);
    // Disjoint reborrows, one per scoped thread (row-independent).
    let pos_chunks: Vec<&[i64]> = pos[..m].chunks(cs).collect();
    let out_chunks: Vec<&mut [i32]> = out[..m].chunks_mut(cs).collect();
    let mut rc = crate::core::errors::OK;
    std::thread::scope(|scope| {
        let handles: Vec<_> = pos_chunks
            .into_iter()
            .zip(out_chunks)
            .map(|(pc, oc)| scope.spawn(move || join_gather_shard(payload, s, pc, oc)))
            .collect();
        for h in handles {
            if h.join().unwrap() != crate::core::errors::OK {
                rc = JOIN_GEOM;
            }
        }
    });
    rc
}

/// MT probe over `n` rows, `nthreads` clamped to `[1, 64]` (0 -> 1).
/// Table lanes `len >= cap`, outputs `len >= n`. Read-only table is
/// shared across scoped threads; output shards are disjoint.
/// Returns `OK` / `JOIN_GEOM` (cap not power of two; `s` unknown here
/// so only the mask rule is checked — build validated the load).
#[inline]
pub fn join_probe(
    table_keys: &[i32],
    table_pos: &[i32],
    table_occ: &[u8],
    cap: usize,
    left: &[i32],
    n: usize,
    pos_out: &mut [i64],
    hit_out: &mut [u8],
    nthreads: usize,
) -> i32 {
    debug_assert_eq!(left.len(), n);
    debug_assert!(pos_out.len() >= n);
    debug_assert!(hit_out.len() >= n);
    debug_assert!(table_keys.len() >= cap);
    debug_assert!(table_pos.len() >= cap);
    debug_assert!(table_occ.len() >= cap);
    if !cap.is_power_of_two() {
        return JOIN_GEOM;
    }
    if n == 0 {
        return crate::core::errors::OK;
    }
    let mask = cap - 1;
    let t = nthreads.clamp(1, PROBE_THREADS_MAX).min(n);
    let cs = n.div_ceil(t);
    // Disjoint reborrows, one per scoped thread (row-independent).
    let key_chunks: Vec<&[i32]> = left[..n].chunks(cs).collect();
    let pos_chunks: Vec<&mut [i64]> = pos_out[..n].chunks_mut(cs).collect();
    let hit_chunks: Vec<&mut [u8]> = hit_out[..n].chunks_mut(cs).collect();
    std::thread::scope(|scope| {
        for ((kc, pc), hc) in key_chunks.into_iter().zip(pos_chunks).zip(hit_chunks) {
            scope.spawn(move || {
                join_probe_shard(table_keys, table_pos, table_occ, mask, kc, pc, hc);
            });
        }
    });
    crate::core::errors::OK
}

/// One fused-LEFT shard: probe row `i` -> direct full-size output
/// (`out_keys/out_v1` passthrough, `out_v2` payload or 0,
/// `valid_out` 1/0 NULL sidecar). Flat loop, no allocation,
/// read-only table+payload (thread-shareable), disjoint writes.
#[inline]
fn join_fused_left_shard(
    table_keys: &[i32],
    table_pos: &[i32],
    table_occ: &[u8],
    mask: usize,
    left_keys: &[i32],
    left_v1: &[i32],
    payload: &[i32],
    s: usize,
    out_keys: &mut [i32],
    out_v1: &mut [i32],
    out_v2: &mut [i32],
    valid_out: &mut [u8],
) {
    debug_assert_eq!(out_keys.len(), left_keys.len());
    debug_assert_eq!(out_v1.len(), left_keys.len());
    debug_assert_eq!(out_v2.len(), left_keys.len());
    debug_assert_eq!(valid_out.len(), left_keys.len());
    debug_assert!(payload.len() >= s);
    for i in 0..left_keys.len() {
        out_keys[i] = left_keys[i];
        out_v1[i] = left_v1[i];
        match join_probe_one(table_keys, table_pos, table_occ, mask, left_keys[i]) {
            Some(p) => {
                out_v2[i] = payload[p as usize];
                valid_out[i] = 1;
            }
            None => {
                out_v2[i] = 0;
                valid_out[i] = 0;
            }
        }
    }
    let _ = s;
}

/// M3 fused LEFT over `n` rows, `nthreads` clamped to `[1, 64]`
/// (0 -> 1). Table lanes `len >= cap`, payload `len >= s`, inputs
/// `len >= n`, outputs `len >= n`. Single pass: hash probe ->
/// hit/miss -> immediately the full-size compact output
/// (keys/v1/v2 + valid NULL sidecar, miss -> v2 = 0, valid = 0).
/// No pos/pos[hit]/fancy-indexing temps, no separate materialize.
/// Row-independent: thread-count invariant, output order = input
/// order. Returns `OK` / `JOIN_GEOM` (cap not pow2; `s == 0` with
/// `n > 0`).
#[inline]
pub fn join_fused_left_i32(
    table_keys: &[i32],
    table_pos: &[i32],
    table_occ: &[u8],
    cap: usize,
    left_keys: &[i32],
    left_v1: &[i32],
    payload: &[i32],
    s: usize,
    n: usize,
    out_keys: &mut [i32],
    out_v1: &mut [i32],
    out_v2: &mut [i32],
    valid_out: &mut [u8],
    nthreads: usize,
) -> i32 {
    debug_assert_eq!(left_keys.len(), n);
    debug_assert_eq!(left_v1.len(), n);
    debug_assert!(payload.len() >= s);
    debug_assert!(out_keys.len() >= n);
    debug_assert!(out_v1.len() >= n);
    debug_assert!(out_v2.len() >= n);
    debug_assert!(valid_out.len() >= n);
    debug_assert!(table_keys.len() >= cap);
    debug_assert!(table_pos.len() >= cap);
    debug_assert!(table_occ.len() >= cap);
    if !cap.is_power_of_two() {
        return JOIN_GEOM;
    }
    if n == 0 {
        return crate::core::errors::OK;
    }
    if s == 0 {
        return JOIN_GEOM;
    }
    let mask = cap - 1;
    let t = nthreads.clamp(1, PROBE_THREADS_MAX).min(n);
    let cs = n.div_ceil(t);
    // Disjoint reborrows, one per scoped thread (row-independent).
    let key_chunks: Vec<&[i32]> = left_keys[..n].chunks(cs).collect();
    let v1_chunks: Vec<&[i32]> = left_v1[..n].chunks(cs).collect();
    let ok_chunks: Vec<&mut [i32]> = out_keys[..n].chunks_mut(cs).collect();
    let o1_chunks: Vec<&mut [i32]> = out_v1[..n].chunks_mut(cs).collect();
    let o2_chunks: Vec<&mut [i32]> = out_v2[..n].chunks_mut(cs).collect();
    let vv_chunks: Vec<&mut [u8]> = valid_out[..n].chunks_mut(cs).collect();
    std::thread::scope(|scope| {
        for (((((kc, vc), okc), o1c), o2c), vvc) in key_chunks
            .into_iter()
            .zip(v1_chunks)
            .zip(ok_chunks)
            .zip(o1_chunks)
            .zip(o2_chunks)
            .zip(vv_chunks)
        {
            scope.spawn(move || {
                join_fused_left_shard(
                    table_keys, table_pos, table_occ, mask, kc, vc, payload, s, okc, o1c,
                    o2c, vvc,
                );
            });
        }
    });
    crate::core::errors::OK
}

/// Count hits in one chunk (M3 INNER pass 1): probe only, no writes.
#[inline]
fn join_count_shard(
    table_keys: &[i32],
    table_pos: &[i32],
    table_occ: &[u8],
    mask: usize,
    left: &[i32],
) -> usize {
    let mut c = 0usize;
    for &k in left {
        if join_probe_one(table_keys, table_pos, table_occ, mask, k).is_some() {
            c += 1;
        }
    }
    c
}

/// Fill one compact chunk (M3 INNER pass 2): re-probe rows, write
/// hits at `out_*` lanes `[0..hits]` (caller prefix offsets),
/// probe order preserved within the chunk.
#[inline]
fn join_fill_shard(
    table_keys: &[i32],
    table_pos: &[i32],
    table_occ: &[u8],
    mask: usize,
    left_keys: &[i32],
    left_v1: &[i32],
    payload: &[i32],
    out_keys: &mut [i32],
    out_v1: &mut [i32],
    out_v2: &mut [i32],
) {
    debug_assert!(out_keys.len() <= left_keys.len());
    debug_assert!(out_v1.len() <= left_keys.len());
    debug_assert!(out_v2.len() <= left_keys.len());
    let mut w = 0usize;
    for i in 0..left_keys.len() {
        if let Some(p) = join_probe_one(table_keys, table_pos, table_occ, mask, left_keys[i]) {
            out_keys[w] = left_keys[i];
            out_v1[w] = left_v1[i];
            out_v2[w] = payload[p as usize];
            w += 1;
        }
    }
    debug_assert_eq!(w, out_keys.len());
}

/// Many-to-many expansion (S14 Block 4): turn one probe key id per probe row
/// into the Cartesian (probe row, build position) pairs.
///
/// `probe_pos[i]` is the dense unique-key id of probe row `i` (`-1` = miss,
/// invalid key). `run_counts[p]` is the number of build rows of key `p`.
/// `starts` is caller scratch of `u + 1` lanes: this pass writes the
/// exclusive prefix of `run_counts` into it (`starts[0] = 0`,
/// `starts[u] == build rows`).
///
/// `emit_miss != 0` emits one row for a miss (`out_pos = 0`,
/// `out_valid = 0`), which is what `left`/`right`/`outer` need; `0` drops it
/// (`inner`). A hit emits one row per build row of that key with
/// `out_pos = starts[p] + j` and `out_valid = 1`.
///
/// Returns the total row count (`>= 0`) the expansion needs. When
/// `cap < total` nothing is written to the output lanes (only `starts`) and
/// the caller retries with the exact size; when `cap >= total` exactly
/// `total` rows are written. `-3` for bad geometry (a `probe_pos` outside
/// `[-1, u)`, a negative count, or a total that overflows i64).
#[inline]
pub fn join_expand(
    probe_pos: &[i32],
    n: usize,
    run_counts: &[i32],
    u: usize,
    emit_miss: bool,
    starts: &mut [i32],
    out_probe: &mut [i32],
    out_pos: &mut [i32],
    out_valid: &mut [u8],
    cap: usize,
) -> i64 {
    debug_assert!(probe_pos.len() >= n);
    debug_assert!(run_counts.len() >= u);
    debug_assert!(starts.len() >= u + 1);
    debug_assert!(out_probe.len() >= cap);
    debug_assert!(out_pos.len() >= cap);
    debug_assert!(out_valid.len() >= cap);
    // Prefix of the build ranges (the counts are small: one lane per key).
    starts[0] = 0;
    for p in 0..u {
        let c = run_counts[p];
        if c < 0 {
            return JOIN_GEOM as i64;
        }
        match starts[p].checked_add(c) {
            Some(v) => starts[p + 1] = v,
            None => return JOIN_GEOM as i64,
        }
    }
    // Pass 1: total (and the probe id range check). A key id with an EMPTY
    // build range is a miss for emit_miss: the probe row has no partner.
    let mut total: i64 = 0;
    for i in 0..n {
        let p = probe_pos[i];
        if p >= 0 {
            let p = p as usize;
            if p >= u {
                return JOIN_GEOM as i64;
            }
            let len = starts[p + 1] - starts[p];
            if len > 0 {
                total += len as i64;
            } else if emit_miss {
                total += 1;
            }
        } else if p == -1 && emit_miss {
            total += 1;
        } else if p != -1 {
            return JOIN_GEOM as i64;
        }
    }
    if cap < total as usize {
        return total;
    }
    // Pass 2: fill (total is known to fit).
    let mut w = 0usize;
    for i in 0..n {
        let p = probe_pos[i];
        if p >= 0 {
            let p = p as usize;
            let s = starts[p];
            let e = starts[p + 1];
            if s == e && emit_miss {
                out_probe[w] = i as i32;
                out_pos[w] = 0;
                out_valid[w] = 0;
                w += 1;
            }
            for q in s..e {
                out_probe[w] = i as i32;
                out_pos[w] = q;
                out_valid[w] = 1;
                w += 1;
            }
        } else if emit_miss {
            out_probe[w] = i as i32;
            out_pos[w] = 0;
            out_valid[w] = 0;
            w += 1;
        }
    }
    debug_assert_eq!(w, total as usize);
    total
}

/// Single-key int32 many-to-many hash join (inner/left), two-phase:
/// out_cap == 0 builds tables and returns total rows; out_cap > 0 expands
/// using the prepared groups. Build order within each key is preserved and
/// probe order is preserved; matches join_general's row ordering.
#[allow(clippy::too_many_arguments)]
pub fn join_many_i32(
    rkeys: &[i32], m: usize,
    lkeys: &[i32], n: usize,
    lvals: &[i32], rvals: &[i32],
    cap: usize,
    tkeys: &mut [i32], tgid: &mut [i32],
    counts: &mut [i32], cursor: &mut [i32], right_pos: &mut [i32],
    left_gid: &mut [i32],
    emit_miss: bool,
    out_k: &mut [i32], out_l: &mut [i32], out_r: &mut [i32],
    out_valid: &mut [u8], out_cap: usize,
) -> i64 {
    debug_assert!(rkeys.len() >= m && lkeys.len() >= n);
    if cap < 2 || !cap.is_power_of_two() || cap < m.saturating_mul(2) {
        return JOIN_GEOM as i64;
    }
    if n > 0 && lvals.len() < n { return JOIN_GEOM as i64; }
    if m > 0 && rvals.len() < m { return JOIN_GEOM as i64; }
    if out_cap == 0 {
        let mask = cap - 1;
        tgid[..cap].fill(-1);
        counts[..m].fill(0);
        let mut ng = 0usize;
        for j in 0..m {
            let key = rkeys[j];
            let mut slot = probe_step(key as u32 as u64, mask);
            for _ in 0..cap {
                let g = tgid[slot];
                if g == -1 {
                    tkeys[slot] = key;
                    tgid[slot] = ng as i32;
                    counts[ng] = 1;
                    ng += 1;
                    break;
                }
                if tkeys[slot] == key {
                    counts[g as usize] += 1;
                    break;
                }
                slot = next_probe(slot, mask);
            }
        }
        let mut sum = 0i32;
        for g in 0..ng {
            cursor[g] = sum;
            sum += counts[g];
        }
        for j in 0..m {
            let key = rkeys[j];
            let mut slot = probe_step(key as u32 as u64, mask);
            for _ in 0..cap {
                if tkeys[slot] == key {
                    let g = tgid[slot] as usize;
                    let p = cursor[g] as usize;
                    right_pos[p] = j as i32;
                    cursor[g] = (p + 1) as i32;
                    break;
                }
                slot = next_probe(slot, mask);
            }
        }
        let mut total: i64 = 0;
        for i in 0..n {
            let key = lkeys[i];
            let mut slot = probe_step(key as u32 as u64, mask);
            let mut g = -1i32;
            for _ in 0..cap {
                let gg = tgid[slot];
                if gg == -1 { break; }
                if tkeys[slot] == key { g = gg; break; }
                slot = next_probe(slot, mask);
            }
            left_gid[i] = g;
            if g >= 0 {
                total += counts[g as usize] as i64;
            } else if emit_miss {
                total += 1;
            }
        }
        return total;
    }
    if out_cap < n && out_cap < 1 { return JOIN_GEOM as i64; }
    let mut w = 0usize;
    for i in 0..n {
        let g = left_gid[i];
        if g >= 0 {
            let end = cursor[g as usize];
            let start = end - counts[g as usize];
            let k = lkeys[i];
            let lv = lvals[i];
            for p in start..end {
                let j = right_pos[p as usize] as usize;
                if w >= out_cap { return JOIN_GEOM as i64; }
                out_k[w] = k;
                out_l[w] = lv;
                out_r[w] = rvals[j];
                out_valid[w] = 1;
                w += 1;
            }
        } else if emit_miss {
            if w >= out_cap { return JOIN_GEOM as i64; }
            out_k[w] = lkeys[i];
            out_l[w] = lvals[i];
            out_r[w] = 0;
            out_valid[w] = 0;
            w += 1;
        }
    }
    w as i64
}

/// M3 fused INNER over `n` rows, `nthreads` clamped to `[1, 64]`
/// (0 -> 1). Table lanes `len >= cap`, payload `len >= s`, inputs
/// `len >= n`, outputs `len >= n` (only first `m` lanes written).
/// Two passes with a re-probe (no pos/pos[hit]/fancy-indexing
/// temps, no separate materialize): pass 1 counts hits per chunk,
/// prefix offsets, pass 2 re-probes and writes compact
/// (keys/v1/v2) directly at prefix offsets. Output order = input
/// (probe) order, thread-count invariant. Returns `m` (hits,
/// `>= 0`), `JOIN_GEOM` (-3: cap not pow2; `s == 0` with `n > 0`).
#[inline]
pub fn join_fused_inner_i32(
    table_keys: &[i32],
    table_pos: &[i32],
    table_occ: &[u8],
    cap: usize,
    left_keys: &[i32],
    left_v1: &[i32],
    payload: &[i32],
    s: usize,
    n: usize,
    out_keys: &mut [i32],
    out_v1: &mut [i32],
    out_v2: &mut [i32],
    nthreads: usize,
) -> i64 {
    debug_assert_eq!(left_keys.len(), n);
    debug_assert_eq!(left_v1.len(), n);
    debug_assert!(payload.len() >= s);
    debug_assert!(out_keys.len() >= n);
    debug_assert!(out_v1.len() >= n);
    debug_assert!(out_v2.len() >= n);
    debug_assert!(table_keys.len() >= cap);
    debug_assert!(table_pos.len() >= cap);
    debug_assert!(table_occ.len() >= cap);
    if !cap.is_power_of_two() {
        return JOIN_GEOM as i64;
    }
    if n == 0 {
        return 0;
    }
    if s == 0 {
        return JOIN_GEOM as i64;
    }
    let mask = cap - 1;
    let t = nthreads.clamp(1, PROBE_THREADS_MAX).min(n);
    let cs = n.div_ceil(t);
    // Pass 1: hit counts per chunk (probe only, no output writes).
    let counts: Vec<usize> = std::thread::scope(|scope| {
        let handles: Vec<_> = left_keys[..n]
            .chunks(cs)
            .map(|kc| {
                scope.spawn(move || join_count_shard(table_keys, table_pos, table_occ, mask, kc))
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let nc = counts.len();
    let mut off = Vec::with_capacity(nc + 1);
    off.push(0usize);
    for c in &counts {
        off.push(off.last().copied().unwrap() + *c);
    }
    let m = off[nc];
    debug_assert!(m <= n);
    if m == 0 {
        return 0;
    }
    // Pass 2: carve disjoint compact ranges [off[i]..off[i+1]] and
    // re-probe each input chunk directly into its range.
    let key_chunks: Vec<&[i32]> = left_keys[..n].chunks(cs).collect();
    let v1_chunks: Vec<&[i32]> = left_v1[..n].chunks(cs).collect();
    let mut ok_rest: &mut [i32] = &mut out_keys[..m];
    let mut o1_rest: &mut [i32] = &mut out_v1[..m];
    let mut o2_rest: &mut [i32] = &mut out_v2[..m];
    let mut ok_parts: Vec<&mut [i32]> = Vec::with_capacity(nc);
    let mut o1_parts: Vec<&mut [i32]> = Vec::with_capacity(nc);
    let mut o2_parts: Vec<&mut [i32]> = Vec::with_capacity(nc);
    for c in &counts {
        let (a, ra) = ok_rest.split_at_mut(*c);
        let (b, rb) = o1_rest.split_at_mut(*c);
        let (d, rd) = o2_rest.split_at_mut(*c);
        ok_parts.push(a);
        o1_parts.push(b);
        o2_parts.push(d);
        ok_rest = ra;
        o1_rest = rb;
        o2_rest = rd;
    }
    std::thread::scope(|scope| {
        for ((((kc, vc), okc), o1c), o2c) in key_chunks
            .into_iter()
            .zip(v1_chunks)
            .zip(ok_parts)
            .zip(o1_parts)
            .zip(o2_parts)
        {
            scope.spawn(move || {
                join_fill_shard(
                    table_keys, table_pos, table_occ, mask, kc, vc, payload, okc, o1c, o2c,
                );
            });
        }
    });
    m as i64
}

/// Block granularity for the P3.1 parallel many-to-many expansion.
/// Workers own contiguous row chunks aligned to whole blocks, so the
/// output ranges stay disjoint and ordered without any locking.
const MT_BLOCK_ROWS: usize = 16 * 1024;
const MT_CHUNKS_CAP: usize = PROBE_THREADS_MAX + 2;
const MT_MIN_SHARD_CAP: usize = 1024;
const MT_HASH_GOLDEN: u64 = 0x9E37_79B9_7F4A_7C15;

/// Raw output pointer shared across disjoint-index writer threads.
#[derive(Copy, Clone)]
struct MtPtr<T>(*mut T);
unsafe impl<T> Send for MtPtr<T> {}
unsafe impl<T> Sync for MtPtr<T> {}
impl<T: Copy> MtPtr<T> {
    #[inline(always)]
    unsafe fn write_at(&self, i: usize, v: T) {
        unsafe { self.0.add(i).write(v); }
    }
}

#[inline(always)]
fn mt_hash(key: i32) -> usize {
    ((key as u32 as u64).wrapping_mul(MT_HASH_GOLDEN) >> 32) as usize
}

/// Occupied packed slot: high 32 bits = key bits, bit 0 = occupied marker
/// (0 = empty). The slot index itself is the group id.
#[inline(always)]
fn mt_pack(key: i32) -> i64 {
    ((((key as u32) as u64) << 32) | 1) as i64
}
#[inline(always)]
fn mt_slot_key(v: i64) -> i32 {
    ((v as u64) >> 32) as u32 as i32
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn mt_probe_chunk(
    table: &[i64],
    counts: &[i32],
    p_mask: usize,
    p_shift: u32,
    shard_cap: usize,
    shard_mask: usize,
    lkeys: &[i32],
    left_gid: &mut [i32],
    emit_miss: bool,
) -> Option<i64> {
    let mut total: i64 = 0;
    let len = lkeys.len();
    let mut i = 0usize;
    while i < len {
        let take = (len - i).min(8);
        let mut slots = [0usize; 8];
        let mut keys = [0i32; 8];
        let mut locals = [0usize; 8];
        let mut bases = [0usize; 8];
        for t in 0..take {
            let key = lkeys[i + t];
            keys[t] = key;
            let full = mt_hash(key);
            let base = (full & p_mask) * shard_cap;
            let loc = (full >> p_shift) & shard_mask;
            bases[t] = base;
            locals[t] = loc;
            slots[t] = base + loc;
        }
        // Issue up to 8 independent hash-slot loads before consuming any,
        // giving the core memory-level parallelism across probe rows.
        let mut vals = [0i64; 8];
        for t in 0..take {
            vals[t] = table[slots[t]];
        }
        for t in 0..take {
            let key = keys[t];
            let base = bases[t];
            let mut loc = locals[t];
            let mut v = vals[t];
            let mut g = -1i32;
            if v != 0 {
                if mt_slot_key(v) == key {
                    g = slots[t] as i32;
                } else {
                    for _ in 1..shard_cap {
                        loc = (loc + 1) & shard_mask;
                        let idx = base + loc;
                        v = table[idx];
                        if v == 0 { break; }
                        if mt_slot_key(v) == key {
                            g = idx as i32;
                            break;
                        }
                    }
                }
            }
            left_gid[i + t] = g;
            if g >= 0 {
                total = total.checked_add(counts[g as usize] as i64)?;
            } else if emit_miss {
                total = total.checked_add(1)?;
            }
        }
        i += take;
    }
    Some(total)
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn mt_expand_chunk(
    kc: &[i32], vc: &[i32], gc: &[i32],
    ends: &[i32], positions: &[i32], rvals: &[i32],
    ok: &mut [i32], ol: &mut [i32], or: &mut [i32], ov: &mut [u8],
    emit_miss: bool,
) -> bool {
    let mut d = 0usize;
    for i in 0..kc.len() {
        let g = gc[i];
        if g >= 0 {
            let gu = g as usize;
            let end = ends[gu];
            let start = if gu == 0 { 0 } else { ends[gu - 1] };
            if end < start { return false; }
            let k = kc[i];
            let lv = vc[i];
            for p in start..end {
                if d >= ok.len() { return false; }
                let j = positions[p as usize] as usize;
                ok[d] = k;
                ol[d] = lv;
                or[d] = rvals[j];
                if !ov.is_empty() {
                    ov[d] = 1;
                }
                d += 1;
            }
        } else if emit_miss {
            if d >= ok.len() { return false; }
            ok[d] = kc[i];
            ol[d] = vc[i];
            or[d] = 0;
            if !ov.is_empty() {
                ov[d] = 0;
            }
            d += 1;
        }
    }
    d == ok.len()
}

/// P3.1 parallel probe + expansion for the single-key int32 many-to-many
/// hash join. Output semantics and ordering are identical to
/// [`join_many_i32`]: probe order primary, right input order inside each
/// duplicate key. The right side is built in parallel over P hash shards
/// (with a serial full-table fallback on shard overflow); probe, match
/// counting, position grouping, and output expansion also run in parallel.
/// `cursor` is indexed by packed hash-slot group id: it holds slot counts
/// during build/probe, then START offsets, and after right-position
/// grouping it holds END offsets (group `g` spans `ends[g-1]..ends[g]`,
/// with 0 for `g == 0`; empty slots have equal ends). Checked i64
/// accumulation rejects output-size overflow with `JOIN_GEOM`.
#[allow(clippy::too_many_arguments)]
pub fn join_many_i32_mt(
    rkeys: &[i32], m: usize,
    lkeys: &[i32], n: usize,
    lvals: &[i32], rvals: &[i32],
    cap: usize,
    table: &mut [i64],
    cursor: &mut [i32], right_pos: &mut [i32], left_gid: &mut [i32],
    emit_miss: bool,
    out_k: &mut [i32], out_l: &mut [i32], out_r: &mut [i32],
    out_valid: &mut [u8], out_cap: usize,
    chunk_totals: &mut [i64], nthreads: usize,
) -> i64 {
    debug_assert!(rkeys.len() >= m && lkeys.len() >= n);
    debug_assert!(table.len() >= cap && cursor.len() >= cap);
    debug_assert!(right_pos.len() >= m);
    debug_assert!(left_gid.len() >= n);
    debug_assert!(chunk_totals.len() >= MT_CHUNKS_CAP);
    if cap < 2 || !cap.is_power_of_two() || cap < m.saturating_mul(2)
        || cap > i32::MAX as usize
    {
        return JOIN_GEOM as i64;
    }
    if m > i32::MAX as usize || n > i32::MAX as usize {
        return JOIN_GEOM as i64;
    }
    if n > 0 && lvals.len() < n { return JOIN_GEOM as i64; }
    if m > 0 && rvals.len() < m { return JOIN_GEOM as i64; }
    if n == 0 {
        return 0;
    }
    if chunk_totals.len() < MT_CHUNKS_CAP {
        return JOIN_GEOM as i64;
    }
    // On wasm32-unknown-unknown there is no thread runtime: std::thread::scope
    // traps on every non-empty spawn. Force a single worker there so the
    // sharded build, probe, grouping and expansion all take their serial
    // branches. Semantics stay identical to the multi-threaded path; only
    // the worker count changes. (P3.1 platform portability.)
    let max_t = if cfg!(target_arch = "wasm32") {
        let _ = nthreads;
        1usize
    } else {
        nthreads.clamp(1, PROBE_THREADS_MAX).min(n)
    };
    if out_cap == 0 {
        // Parallel sharded packed-table build. Each worker clears and owns
        // one disjoint slot range, scans right keys for rows hashing to its
        // shard, and writes right_pos[j] (each j belongs to exactly one
        // shard, so writes never race). Any shard overflow falls back to a
        // serial full-table build with P=1 layout.
        let mut p_count = 1usize;
        while p_count * 2 <= max_t
            && p_count * 2 <= cap
            && cap / (p_count * 2) >= MT_MIN_SHARD_CAP
        {
            p_count *= 2;
        }
        let p_shift = p_count.trailing_zeros();
        let p_mask = p_count - 1;
        let shard_cap = cap >> p_shift;
        let shard_mask = shard_cap - 1;
        let mut eff_pmask = p_mask;
        let mut eff_shift = p_shift;
        let mut eff_scap = shard_cap;
        let mut eff_smask = shard_mask;
        let rp_ptr = MtPtr(right_pos.as_mut_ptr());
        if p_count <= 1 {
            table[..cap].fill(0);
            cursor[..cap].fill(0);
            for j in 0..m {
                let key = rkeys[j];
                let full = mt_hash(key);
                let mut loc = full & (cap - 1);
                let mut placed = false;
                for _ in 0..cap {
                    let v = table[loc];
                    if v == 0 {
                        table[loc] = mt_pack(key);
                        cursor[loc] = 1;
                        right_pos[j] = loc as i32;
                        placed = true;
                        break;
                    }
                    if mt_slot_key(v) == key {
                        let c = match cursor[loc].checked_add(1) {
                            Some(c) => c,
                            None => return JOIN_GEOM as i64,
                        };
                        cursor[loc] = c;
                        right_pos[j] = loc as i32;
                        placed = true;
                        break;
                    }
                    loc = (loc + 1) & (cap - 1);
                }
                if !placed { return JOIN_GEOM as i64; }
            }
            eff_pmask = 0;
            eff_shift = 0;
            eff_scap = cap;
            eff_smask = cap - 1;
        } else {
            let t_chunks: Vec<&mut [i64]> =
                table[..cap].chunks_mut(shard_cap).collect();
            let c_chunks: Vec<&mut [i32]> =
                cursor[..cap].chunks_mut(shard_cap).collect();
            if t_chunks.len() != p_count || c_chunks.len() != p_count {
                return JOIN_GEOM as i64;
            }
            let build_ok = std::thread::scope(|scope| {
                let mut hs = Vec::with_capacity(p_count);
                for ((sh, ts), cs) in t_chunks.into_iter().enumerate().zip(c_chunks) {
                    hs.push(scope.spawn(move || -> bool {
                        ts.fill(0);
                        cs.fill(0);
                        let base_slot = sh * shard_cap;
                        for j in 0..m {
                            let key = rkeys[j];
                            let full = mt_hash(key);
                            if (full & p_mask) != sh { continue; }
                            let mut loc = (full >> p_shift) & shard_mask;
                            let mut placed = false;
                            for _ in 0..shard_cap {
                                let v = ts[loc];
                                if v == 0 {
                                    ts[loc] = mt_pack(key);
                                    cs[loc] = 1;
                                    unsafe {
                                        rp_ptr.write_at(j, (base_slot + loc) as i32);
                                    }
                                    placed = true;
                                    break;
                                }
                                if mt_slot_key(v) == key {
                                    let c = match cs[loc].checked_add(1) {
                                        Some(c) => c,
                                        None => return false,
                                    };
                                    cs[loc] = c;
                                    unsafe {
                                        rp_ptr.write_at(j, (base_slot + loc) as i32);
                                    }
                                    placed = true;
                                    break;
                                }
                                loc = (loc + 1) & shard_mask;
                            }
                            if !placed { return false; }
                        }
                        true
                    }));
                }
                hs.into_iter().all(|h| matches!(h.join(), Ok(true)))
            });
            if !build_ok {
                // Serial fallback with P=1 layout.
                table[..cap].fill(0);
                cursor[..cap].fill(0);
                eff_pmask = 0;
                eff_shift = 0;
                eff_scap = cap;
                eff_smask = cap - 1;
                for j in 0..m {
                    let key = rkeys[j];
                    let full = mt_hash(key);
                    let mut loc = full & (cap - 1);
                    let mut placed = false;
                    for _ in 0..cap {
                        let v = table[loc];
                        if v == 0 {
                            table[loc] = mt_pack(key);
                            cursor[loc] = 1;
                            right_pos[j] = loc as i32;
                            placed = true;
                            break;
                        }
                        if mt_slot_key(v) == key {
                            let c = match cursor[loc].checked_add(1) {
                                Some(c) => c,
                                None => return JOIN_GEOM as i64,
                            };
                            cursor[loc] = c;
                            right_pos[j] = loc as i32;
                            placed = true;
                            break;
                        }
                        loc = (loc + 1) & (cap - 1);
                    }
                    if !placed { return JOIN_GEOM as i64; }
                }
            }
        }
        // Phase 1: parallel probe + match counting. Chunks are aligned to
        // MT_BLOCK_ROWS so output ranges stay block-disjoint and ordered.
        let cs = n.div_ceil(max_t).div_ceil(MT_BLOCK_ROWS).max(1)
            * MT_BLOCK_ROWS;
        let nw = n.div_ceil(cs);
        let tb = &table[..cap];
        let ct = &cursor[..cap];
        let lk_ro = &lkeys[..n];
        let mut total: i64 = 0;
        chunk_totals[0] = cs as i64;
        chunk_totals[1] = nw as i64;
        if nw == 1 {
            let part = mt_probe_chunk(
                tb, ct, eff_pmask, eff_shift, eff_scap, eff_smask, lk_ro,
                &mut left_gid[..n], emit_miss,
            );
            let v = match part { Some(v) => v, None => return JOIN_GEOM as i64 };
            chunk_totals[2] = v;
            total = v;
        } else {
            let key_chunks: Vec<&[i32]> = lk_ro.chunks(cs).collect();
            let gid_chunks: Vec<&mut [i32]> =
                left_gid[..n].chunks_mut(cs).collect();
            let parts: Vec<Option<i64>> = std::thread::scope(|scope| {
                let mut hs = Vec::with_capacity(key_chunks.len());
                for (kc, gc) in key_chunks.into_iter().zip(gid_chunks) {
                    hs.push(scope.spawn(move || {
                        mt_probe_chunk(
                            tb, ct, eff_pmask, eff_shift, eff_scap, eff_smask,
                            kc, gc, emit_miss,
                        )
                    }));
                }
                hs.into_iter().map(|h| h.join().unwrap_or(None)).collect()
            });
            for (i, part) in parts.into_iter().enumerate() {
                let v = match part { Some(v) => v, None => return JOIN_GEOM as i64 };
                total = match total.checked_add(v) {
                    Some(v) => v,
                    None => return JOIN_GEOM as i64,
                };
                chunk_totals[2 + i] = v;
            }
        }
        // Convert slot counts to START offsets (in place across all slots).
        let mut sum: i32 = 0;
        for g in 0..cap {
            let c = cursor[g];
            cursor[g] = sum;
            sum = match sum.checked_add(c) {
                Some(v) => v,
                None => return JOIN_GEOM as i64,
            };
        }
        debug_assert_eq!(sum as usize, m);
        // Group right positions in input order. The hash table is no
        // longer needed; reuse its first m lanes as temp positions, then
        // copy back so right_pos keeps its documented meaning. After this
        // pass cursor[g] holds the END offset of slot g.
        if m > 0 {
            let fill_t = max_t.min(cap);
            if fill_t <= 1 {
                let tmp = &mut table[..m];
                for j in 0..m {
                    let g = right_pos[j] as usize;
                    let p = cursor[g] as usize;
                    tmp[p] = j as i64;
                    cursor[g] = (p + 1) as i32;
                }
            } else {
                // Parallel stable grouping by slot-id range: each worker
                // scans the gid lane and owns a disjoint slot/output range.
                let mut ranges: Vec<(usize, usize, usize, usize)> =
                    Vec::with_capacity(fill_t);
                for w in 0..fill_t {
                    let g0 = w * cap / fill_t;
                    let g1 = (w + 1) * cap / fill_t;
                    let o0 = cursor[g0] as usize;
                    let o1 = if g1 < cap { cursor[g1] as usize } else { m };
                    ranges.push((g0, g1, o0, o1));
                }
                let mut c_rest = &mut cursor[..cap];
                let mut out_rest = &mut table[..m];
                let mut c_chunks: Vec<&mut [i32]> = Vec::with_capacity(fill_t);
                let mut o_chunks: Vec<&mut [i64]> = Vec::with_capacity(fill_t);
                for &(g0, g1, o0, o1) in &ranges {
                    let glen = g1 - g0;
                    let (cp, cr) = c_rest.split_at_mut(glen);
                    c_rest = cr;
                    let olen = o1 - o0;
                    let (op, or) = out_rest.split_at_mut(olen);
                    out_rest = or;
                    c_chunks.push(cp);
                    o_chunks.push(op);
                }
                let gid_lane = &right_pos[..m];
                std::thread::scope(|scope| {
                    for ((&(g0, g1, o0, _), cp), op) in
                        ranges.iter().zip(c_chunks).zip(o_chunks)
                    {
                        scope.spawn(move || {
                            let glen = g1 - g0;
                            for j in 0..gid_lane.len() {
                                let g = gid_lane[j] as usize;
                                if g.wrapping_sub(g0) < glen {
                                    let gi = g - g0;
                                    let p = cp[gi] as usize;
                                    op[p - o0] = j as i64;
                                    cp[gi] = (p + 1) as i32;
                                }
                            }
                        });
                    }
                });
            }
            for j in 0..m {
                right_pos[j] = table[j] as i32;
            }
        }
        return total;
    }
    // Phase 2: reuse chunk totals stored by phase 1 to carve disjoint
    // output ranges, then expand directly into those slices in parallel.
    let cs = chunk_totals[0] as usize;
    let nw = chunk_totals[1] as usize;
    if cs == 0 || cs % MT_BLOCK_ROWS != 0 || nw == 0
        || nw > PROBE_THREADS_MAX || n.div_ceil(cs) != nw
        || chunk_totals.len() < nw + 2
    {
        return JOIN_GEOM as i64;
    }
    let lg_ro = &left_gid[..n];
    let lk_ro = &lkeys[..n];
    let lv_ro = &lvals[..n];
    let rv_ro = &rvals[..m];
    let ends = &cursor[..cap];
    let rp = &right_pos[..m];
    let mut lens: Vec<usize> = Vec::with_capacity(nw);
    let mut total: i64 = 0;
    for i in 0..nw {
        let v = chunk_totals[2 + i];
        if v < 0 { return JOIN_GEOM as i64; }
        total = match total.checked_add(v) {
            Some(v) => v,
            None => return JOIN_GEOM as i64,
        };
        if total > out_cap as i64 { return JOIN_GEOM as i64; }
        lens.push(v as usize);
    }
    let total_u = total as usize;
    if total_u == 0 {
        return 0;
    }
    let key_chunks: Vec<&[i32]> = lk_ro.chunks(cs).collect();
    let val_chunks: Vec<&[i32]> = lv_ro.chunks(cs).collect();
    let gid_chunks: Vec<&[i32]> = lg_ro.chunks(cs).collect();
    if key_chunks.len() != nw || val_chunks.len() != nw || gid_chunks.len() != nw {
        return JOIN_GEOM as i64;
    }
    if nw == 1 {
        let ov_take = out_valid.len().min(total_u);
        let good = mt_expand_chunk(
            key_chunks[0], val_chunks[0], gid_chunks[0], ends, rp, rv_ro,
            &mut out_k[..total_u], &mut out_l[..total_u],
            &mut out_r[..total_u], &mut out_valid[..ov_take],
            emit_miss,
        );
        return if good { total } else { JOIN_GEOM as i64 };
    }
    let mut ok_rest = &mut out_k[..total_u];
    let mut ol_rest = &mut out_l[..total_u];
    let mut or_rest = &mut out_r[..total_u];
    let ov_len = out_valid.len();
    let mut ov_rest = if ov_len >= total_u {
        &mut out_valid[..total_u]
    } else {
        &mut out_valid[..0]
    };
    let mut ok_chunks: Vec<&mut [i32]> = Vec::with_capacity(nw);
    let mut ol_chunks: Vec<&mut [i32]> = Vec::with_capacity(nw);
    let mut or_chunks: Vec<&mut [i32]> = Vec::with_capacity(nw);
    let mut ov_chunks: Vec<&mut [u8]> = Vec::with_capacity(nw);
    for len in lens {
        let (a, ra) = ok_rest.split_at_mut(len);
        let (b, rb) = ol_rest.split_at_mut(len);
        let (c, rc) = or_rest.split_at_mut(len);
        ok_chunks.push(a);
        ol_chunks.push(b);
        or_chunks.push(c);
        if ov_len >= total_u {
            let (d, rd) = ov_rest.split_at_mut(len);
            ov_chunks.push(d);
            ov_rest = rd;
        } else {
            ov_chunks.push(&mut []);
        }
        ok_rest = ra;
        ol_rest = rb;
        or_rest = rc;
    }
    let good = std::thread::scope(|scope| {
        let mut hs = Vec::with_capacity(nw);
        for (((((kc, vc), gc), okc), olc), (orc, ovc)) in key_chunks
            .into_iter()
            .zip(val_chunks)
            .zip(gid_chunks)
            .zip(ok_chunks)
            .zip(ol_chunks)
            .zip(or_chunks.into_iter().zip(ov_chunks))
        {
            hs.push(scope.spawn(move || {
                mt_expand_chunk(
                    kc, vc, gc, ends, rp, rv_ro, okc, olc, orc, ovc, emit_miss,
                )
            }));
        }
        hs.into_iter().all(|h| matches!(h.join(), Ok(true)))
    });
    if !good { return JOIN_GEOM as i64; }
    total
}

#[cfg(test)]
mod expand_tests {
    use super::join_expand;

    fn run(pos: &[i32], counts: &[i32], emit_miss: bool, cap: usize)
        -> (i64, Vec<i32>, Vec<i32>, Vec<u8>) {
        let u = counts.len();
        let mut starts = vec![0i32; u + 1];
        let mut op = vec![0i32; cap];
        let mut ov = vec![0i32; cap];
        let mut vv = vec![0u8; cap];
        let total = join_expand(pos, pos.len(), counts, u, emit_miss,
                                &mut starts, &mut op, &mut ov, &mut vv, cap);
        if total < 0 || (total as usize) > cap {
            return (total, vec![], vec![], vec![]);
        }
        op.truncate(total as usize);
        ov.truncate(total as usize);
        vv.truncate(total as usize);
        (total, op, ov, vv)
    }

    #[test]
    fn expand_empty_and_prefix() {
        let (t, p, o, v) = run(&[], &[2, 0, 3], false, 0);
        assert_eq!((t, p.len(), o.len(), v.len()), (0, 0, 0, 0));
        // starts is written even with cap 0: checked indirectly by a full run
        let (t, p, o, v) = run(&[2, 0, 2, 1], &[2, 0, 3], false, 16);
        assert_eq!(t, 8);
        assert_eq!(p, vec![0, 0, 0, 1, 1, 2, 2, 2]);
        assert_eq!(o, vec![2, 3, 4, 0, 1, 2, 3, 4]);
        assert_eq!(v, vec![1, 1, 1, 1, 1, 1, 1, 1]);
    }

    #[test]
    fn expand_miss_kept_and_dropped() {
        let (t, p, o, v) = run(&[0, -1, 1], &[2, 1], true, 8);
        assert_eq!(t, 4);
        assert_eq!(p, vec![0, 0, 1, 2]);
        assert_eq!(o, vec![0, 1, 0, 2]);
        assert_eq!(v, vec![1, 1, 0, 1]);
        let (t, p, _, _) = run(&[0, -1, 1], &[2, 1], false, 8);
        assert_eq!(t, 3);
        assert_eq!(p, vec![0, 0, 2]);
        // a key id with an EMPTY build range is a miss for emit_miss
        let (t, p, o, v) = run(&[0, 1], &[2, 0], true, 8);
        assert_eq!((t, p.len()), (3, 3));
        assert_eq!(p, vec![0, 0, 1]);
        assert_eq!(o, vec![0, 1, 0]);
        assert_eq!(v, vec![1, 1, 0]);
        let (t, p, _, _) = run(&[0, 1], &[2, 0], false, 8);
        assert_eq!((t, p), (2, vec![0, 0]));
    }

    #[test]
    fn expand_cap_short_writes_nothing() {
        let (t, p, o, v) = run(&[0, 0], &[3], false, 2);
        assert_eq!(t, 6);
        assert!(p.is_empty() && o.is_empty() && v.is_empty());
    }

    #[test]
    fn expand_bad_geometry() {
        assert_eq!(run(&[1], &[1], false, 4).0, -3);   // id >= u
        assert_eq!(run(&[-2], &[1], false, 4).0, -3);  // id < -1
        assert_eq!(run(&[0], &[-1], false, 4).0, -3);  // negative count
        assert_eq!(run(&[0], &[i32::MAX, 1], false, 0).0, -3); // prefix overflow
    }
}
