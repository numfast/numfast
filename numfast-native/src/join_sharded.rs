// Copyright (c) 2026 NumFast
// SPDX-License-Identifier: AGPL-3.0-only
//! EXPERIMENTAL sharded parallel join build (not ABI-stable).
//!
//! One global open-addressing table, partitioned into `t` contiguous
//! segments of `seg = cap / t` slots. Ownership is by home slot, so an
//! equal key always belongs to one shard and no two threads ever insert
//! equal keys into different segments.
//!
//! Phases (all inside the measured call):
//! 0a. serial count pass: per-shard key counts (hash once per key);
//! 0b. prefix-sum offsets and serial scatter of (key, pos) pairs;
//! 1.  parallel insert: thread i fills segment i by linear probing
//!     forward; a key whose probe would leave the segment is PARKED;
//! 2.  serial drain: parked keys inserted by the normal global probe
//!     (wrap included) WITH the equality check (duplicates still JOIN_DUP).
//!
//! The probe is unchanged: after phase 2 there is no empty slot between
//! a key's home slot and its stored slot, which is all linear-probe
//! lookup needs. The final slot layout may differ from the serial build;
//! `table_pos` per key does not.

use crate::core::errors::OK;
use crate::core::hash::probe_step;
use crate::join::{valid_cap, JOIN_DUP, JOIN_GEOM};

/// Diagnostic slots written through the optional `diag` pointer.
pub const DIAG_PARKED: usize = 0;
pub const DIAG_SHARD_MIN: usize = 1;
pub const DIAG_SHARD_MAX: usize = 2;
pub const DIAG_LEN: usize = 3;

fn insert_segment(
    seg_start: usize,
    mask: usize,
    keys_seg: &mut [i32],
    pos_seg: &mut [i32],
    occ_seg: &mut [u8],
    bucket_keys: &[i32],
    bucket_pos: &[i32],
    parked: &mut Vec<(i32, i32)>,
) -> i32 {
    let seg = keys_seg.len();
    for (idx, &k) in bucket_keys.iter().enumerate() {
        let pos = bucket_pos[idx];
        let home = probe_step((k as u32) as u64, mask);
        debug_assert!(home >= seg_start && home < seg_start + seg);
        let mut j = home - seg_start;
        loop {
            if j >= seg {
                parked.push((k, pos));
                break;
            }
            if occ_seg[j] == 0 {
                keys_seg[j] = k;
                pos_seg[j] = pos;
                occ_seg[j] = 1;
                break;
            }
            if keys_seg[j] == k {
                return JOIN_DUP;
            }
            j += 1;
        }
    }
    OK
}

/// Sharded build into caller-owned lanes. Returns `OK`, `JOIN_DUP` or
/// `JOIN_GEOM` (cap invalid, or `t` not a power of two dividing cap).
/// `diag` (optional, length >= DIAG_LEN) receives parked count and the
/// min/max keys per shard.
pub fn build_sharded(
    right: &[i32],
    table_keys: &mut [i32],
    table_pos: &mut [i32],
    table_occ: &mut [u8],
    cap: usize,
    nthreads: usize,
    diag: Option<&mut [u64]>,
) -> i32 {
    let s = right.len();
    if !valid_cap(cap, s) {
        return JOIN_GEOM;
    }
    let t = nthreads.clamp(1, 64);
    if !t.is_power_of_two() || cap % t != 0 {
        return JOIN_GEOM;
    }
    if s == 0 {
        return OK;
    }
    let seg = cap / t;
    let mask = cap - 1;
    let seg_shift = seg.trailing_zeros() as usize;
    table_occ[..cap].fill(0);

    // Phase 0a: per-shard counts (serial, one hash per key).
    let mut shard_total = vec![0usize; t];
    for &k in right {
        shard_total[probe_step((k as u32) as u64, mask) >> seg_shift] += 1;
    }
    // Phase 0b: prefix offsets + scatter (serial, deterministic).
    let mut starts = vec![0usize; t];
    let mut acc = 0usize;
    for i in 0..t {
        starts[i] = acc;
        acc += shard_total[i];
    }
    let mut bkeys = vec![0i32; s];
    let mut bpos = vec![0i32; s];
    {
        let mut cursor = starts.clone();
        for (pos, &k) in right.iter().enumerate() {
            let i = probe_step((k as u32) as u64, mask) >> seg_shift;
            bkeys[cursor[i]] = k;
            bpos[cursor[i]] = pos as i32;
            cursor[i] += 1;
        }
    }

    // Phase 1: parallel insert, one thread per segment.
    let bk_chunks: Vec<&[i32]> = (0..t)
        .map(|i| &bkeys[starts[i]..starts[i] + shard_total[i]])
        .collect();
    let bp_chunks: Vec<&[i32]> = (0..t)
        .map(|i| &bpos[starts[i]..starts[i] + shard_total[i]])
        .collect();
    let tk_chunks = table_keys[..cap].chunks_mut(seg);
    let tp_chunks = table_pos[..cap].chunks_mut(seg);
    let to_chunks = table_occ[..cap].chunks_mut(seg);
    let mut rc = OK;
    let parked: Vec<Vec<(i32, i32)>> = std::thread::scope(|scope| {
        let handles: Vec<_> = tk_chunks
            .into_iter()
            .zip(tp_chunks)
            .zip(to_chunks)
            .zip(bk_chunks)
            .zip(bp_chunks)
            .enumerate()
            .map(|(i, ((((tk, tp), to), bk), bp))| {
                scope.spawn(move || {
                    let mut parked = Vec::new();
                    let r = insert_segment(i * seg, mask, tk, tp, to, bk, bp, &mut parked);
                    (r, parked)
                })
            })
            .collect();
        let mut all = Vec::with_capacity(t);
        for h in handles {
            let (r, parked) = h.join().unwrap();
            if r != OK {
                rc = r;
            }
            all.push(parked);
        }
        all
    });
    if rc != OK {
        return rc;
    }

    // Phase 2: serial drain with the full probe (wrap) and dup check.
    let mut parked_total = 0usize;
    for shard_parked in &parked {
        for &(k, pos) in shard_parked {
            parked_total += 1;
            let mut j = probe_step((k as u32) as u64, mask);
            let mut steps = 0usize;
            loop {
                if table_occ[j] == 0 {
                    table_keys[j] = k;
                    table_pos[j] = pos;
                    table_occ[j] = 1;
                    break;
                }
                if table_keys[j] == k {
                    return JOIN_DUP;
                }
                j = (j + 1) & mask;
                steps += 1;
                if steps > cap {
                    return JOIN_GEOM;
                }
            }
        }
    }
    if let Some(d) = diag {
        if d.len() >= DIAG_LEN {
            d[DIAG_PARKED] = parked_total as u64;
            d[DIAG_SHARD_MIN] = shard_total.iter().copied().min().unwrap_or(0) as u64;
            d[DIAG_SHARD_MAX] = shard_total.iter().copied().max().unwrap_or(0) as u64;
        }
    }
    OK
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::hash::probe_step;

    fn find_keys(cap: usize, lo: usize, hi: usize, count: usize) -> Vec<i32> {
        let mask = cap - 1;
        let mut found = Vec::new();
        let mut k = 0i32;
        while found.len() < count && k < 10_000_000 {
            let home = probe_step((k as u32) as u64, mask);
            if home >= lo && home < hi {
                found.push(k);
            }
            k += 1;
        }
        assert_eq!(found.len(), count, "could not find keys homing into [{lo},{hi})");
        found
    }

    fn lookup(keys: &[i32], pos: &[i32], occ: &[u8], cap: usize, k: i32) -> Option<i32> {
        let mask = cap - 1;
        let mut j = probe_step((k as u32) as u64, mask);
        for _ in 0..cap {
            if occ[j] == 0 {
                return None;
            }
            if keys[j] == k {
                return Some(pos[j]);
            }
            j = (j + 1) & mask;
        }
        None
    }

    #[test]
    fn parked_keys_drain_and_all_lookups_succeed() {
        // cap 1024, t = 2 -> seg 512. Keys homing in the last 3 slots of
        // segment 0 must park, then drain into segment 1.
        let cap = 1024usize;
        let s = 6usize;
        let keys = find_keys(cap, 509, 512, s);
        let (mut tk, mut tp, mut to) = (vec![0i32; cap], vec![0i32; cap], vec![0u8; cap]);
        let mut diag = [0u64; DIAG_LEN];
        let rc = build_sharded(&keys, &mut tk, &mut tp, &mut to, cap, 2, Some(&mut diag));
        assert_eq!(rc, OK);
        assert!(diag[DIAG_PARKED] > 0, "test must exercise the drain");
        for (i, k) in keys.iter().enumerate() {
            assert_eq!(lookup(&tk, &tp, &to, cap, *k), Some(i as i32));
        }
    }

    #[test]
    fn duplicate_is_refused_even_when_parked() {
        let cap = 1024usize;
        let k = find_keys(cap, 509, 512, 1)[0];
        let keys = [k, k];
        let (mut tk, mut tp, mut to) = (vec![0i32; cap], vec![0i32; cap], vec![0u8; cap]);
        let rc = build_sharded(&keys, &mut tk, &mut tp, &mut to, cap, 2, None);
        assert_eq!(rc, JOIN_DUP);
    }

    #[test]
    fn parked_keys_from_last_shard_wrap() {
        // Keys homing at the very end of segment 1 (last shard) wrap into 0.
        let cap = 1024usize;
        // Enough keys to fill the tail of the last segment so later
        // ones really park and wrap.
        let keys = find_keys(cap, 1022, 1024, 8);
        let (mut tk, mut tp, mut to) = (vec![0i32; cap], vec![0i32; cap], vec![0u8; cap]);
        let mut diag = [0u64; DIAG_LEN];
        let rc = build_sharded(&keys, &mut tk, &mut tp, &mut to, cap, 2, Some(&mut diag));
        assert_eq!(rc, OK);
        assert!(diag[DIAG_PARKED] > 0);
        for (i, k) in keys.iter().enumerate() {
            assert_eq!(lookup(&tk, &tp, &to, cap, *k), Some(i as i32));
        }
    }
}
