// Copyright (c) 2026 NumFast
// SPDX-License-Identifier: AGPL-3.0-only
//! S9 hash probe for the relational lookup lane (additive).
//!
//! The S8 contract fixes the RESULT of `lookup` (positions into the
//! sorted-unique build order, -1 on a miss, invalid rows never match); it does
//! not fix the probe algorithm. This module is the hash sibling of
//! [`crate::series::bsearch`]: open addressing with linear probing over a
//! caller-owned table, built once and probed many times.
//!
//! Layout:
//! - int32: one `u64` slot per bucket, `(key as u32) << 32 | (rank + 1)`.
//!   Zero means empty, so one cache line answers a probe (key and rank).
//! - int64: `i64` key slots + `i32` rank slots (`rank + 1`, zero = empty).
//!
//! Rank is the position in the build array. The build array is ascending
//! (the lookup driver passes the sorted-unique image), so the first
//! occurrence of a duplicate key is its lower bound - the same position the
//! serial binary search reports. The public `lookup` still refuses duplicate
//! build keys at the driver; this kernel is duplicate-tolerant only so it
//! stays a drop-in for the serial lane on any ascending build.
//!
//! `cap` is caller-chosen and must be a power of two with `n < cap`
//! (at least one empty bucket). No allocation, no collections: caller-owned
//! scratch, same discipline as the other kernels.

use crate::core::hash::{next_probe, probe_step};

/// Software prefetch distance for the probe loop (slots ahead).
const PREFETCH: usize = 8;

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn prefetch_slot<T>(base: *const T, slot: usize) {
    use core::arch::x86_64::{_mm_prefetch, _MM_HINT_T0};
    // SAFETY: a prefetch is a hint - it never faults and never observes the
    // value, so any address derived from the table is acceptable.
    unsafe { _mm_prefetch(base.add(slot) as *const i8, _MM_HINT_T0) };
}

#[cfg(not(target_arch = "x86_64"))]
#[inline(always)]
fn prefetch_slot<T>(_base: *const T, _slot: usize) {}

/// Fill `table[0..cap]` with the rank+1 of every key (first occurrence wins).
/// `cap` must be a power of two `> keys.len()`.
pub fn build_i32(keys: &[i32], cap: usize, table: &mut [u64]) {
    let mask = cap - 1;
    table[..cap].fill(0);
    for (i, &key) in keys.iter().enumerate() {
        if i + PREFETCH < keys.len() {
            prefetch_slot(
                table.as_ptr(),
                probe_step(keys[i + PREFETCH] as i64 as u64, mask),
            );
        }
        let mut slot = probe_step(key as i64 as u64, mask);
        // At most `cap` steps: n < cap guarantees an empty bucket exists.
        for _ in 0..cap {
            let e = table[slot];
            if e == 0 {
                table[slot] = ((key as u32 as u64) << 32) | (i as u64 + 1);
                break;
            }
            if (e >> 32) as u32 as i32 == key {
                break; // duplicate: keep the first (lower-bound) rank
            }
            slot = next_probe(slot, mask);
        }
    }
}

/// `out[i]` = rank of `probe[i]` in the build image, or -1 (miss / invalid).
pub fn probe_i32(
    table: &[u64], cap: usize, probe: &[i32], valid: &[u8], out: &mut [i32],
) {
    let mask = cap - 1;
    let n = probe.len();
    for i in 0..n {
        if i + PREFETCH < n {
            let slot = probe_step(probe[i + PREFETCH] as i64 as u64, mask);
            prefetch_slot(table.as_ptr(), slot);
        }
        if valid[i] == 0 {
            out[i] = -1;
            continue;
        }
        let key = probe[i];
        let mut slot = probe_step(key as i64 as u64, mask);
        out[i] = -1;
        // Bounded by cap so a corrupt/full table can never hang the caller.
        for _ in 0..cap {
            let e = table[slot];
            if e == 0 {
                break;
            }
            if (e >> 32) as u32 as i32 == key {
                out[i] = (e as u32 - 1) as i32;
                break;
            }
            slot = next_probe(slot, mask);
        }
    }
}

/// int64 variant of [`build_i32`]: key and rank live in two caller arrays.
pub fn build_i64(keys: &[i64], cap: usize, tkeys: &mut [i64], ranks: &mut [i32]) {
    let mask = cap - 1;
    ranks[..cap].fill(0);
    for (i, &key) in keys.iter().enumerate() {
        if i + PREFETCH < keys.len() {
            let slot = probe_step(keys[i + PREFETCH] as u64, mask);
            prefetch_slot(ranks.as_ptr(), slot);
            prefetch_slot(tkeys.as_ptr(), slot);
        }
        let mut slot = probe_step(key as u64, mask);
        for _ in 0..cap {
            if ranks[slot] == 0 {
                tkeys[slot] = key;
                ranks[slot] = i as i32 + 1;
                break;
            }
            if tkeys[slot] == key {
                break;
            }
            slot = next_probe(slot, mask);
        }
    }
}

/// int64 variant of [`probe_i32`].
pub fn probe_i64(
    tkeys: &[i64], ranks: &[i32], cap: usize,
    probe: &[i64], valid: &[u8], out: &mut [i32],
) {
    let mask = cap - 1;
    let n = probe.len();
    for i in 0..n {
        if i + PREFETCH < n {
            let slot = probe_step(probe[i + PREFETCH] as u64, mask);
            prefetch_slot(ranks.as_ptr(), slot);
            prefetch_slot(tkeys.as_ptr(), slot);
        }
        if valid[i] == 0 {
            out[i] = -1;
            continue;
        }
        let key = probe[i];
        let mut slot = probe_step(key as u64, mask);
        out[i] = -1;
        for _ in 0..cap {
            let r = ranks[slot];
            if r == 0 {
                break;
            }
            if tkeys[slot] == key {
                out[i] = r - 1;
                break;
            }
            slot = next_probe(slot, mask);
        }
    }
}

/// `cap` is legal for a build of `n` keys: power of two, `n < cap`, rank fits.
#[inline]
pub fn cap_ok(n: usize, cap: usize) -> bool {
    cap.is_power_of_two() && n < cap && n <= i32::MAX as usize
}

/// `cap` is legal for a probe: power of two, non-empty.
#[inline]
pub fn probe_cap_ok(cap: usize) -> bool {
    cap.is_power_of_two()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic xorshift so the property tests need no dependencies.
    fn xs(state: &mut u64) -> u64 {
        let mut x = *state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        *state = x;
        x
    }

    fn check(keys: &[i32], probes: &[i32], valid: &[u8], cap: usize) {
        let mut table = vec![0u64; cap];
        build_i32(keys, cap, &mut table);
        let mut out = vec![0i32; probes.len()];
        probe_i32(&table, cap, probes, valid, &mut out);
        for i in 0..probes.len() {
            let want = if valid[i] == 0 {
                -1
            } else {
                match keys.partition_point(|&v| v < probes[i]) {
                    p if p < keys.len() && keys[p] == probes[i] => p as i32,
                    _ => -1,
                }
            };
            assert_eq!(out[i], want, "probe {} key {}", i, probes[i]);
        }
    }

    #[test]
    fn i32_matches_bsearch_on_ascending_build() {
        let mut s = 42u64;
        for m in [0usize, 1, 2, 7, 64, 257] {
            let mut keys: Vec<i32> = (0..m)
                .map(|_| (xs(&mut s) % 1000) as i32 - 500)
                .collect();
            keys.sort_unstable();
            let cap = (2 * m + 2).next_power_of_two();
            let probes: Vec<i32> =
                (0..500).map(|_| (xs(&mut s) % 1200) as i32 - 600).collect();
            let valid: Vec<u8> = (0..probes.len()).map(|i| (i % 5 != 0) as u8).collect();
            check(&keys, &probes, &valid, cap);
        }
    }

    #[test]
    fn i32_duplicates_keep_lower_bound() {
        let keys = [1i32, 1, 2, 2, 2, 5];
        let cap = 16;
        let probes = [1i32, 2, 5, 3];
        let valid = [1u8; 4];
        check(&keys, &probes, &valid, cap);
    }

    #[test]
    fn i64_matches_bsearch_on_ascending_build() {
        let mut s = 7u64;
        for m in [0usize, 1, 3, 100, 1000] {
            let mut keys: Vec<i64> = (0..m)
                .map(|_| xs(&mut s) as i64 - i64::MAX / 2)
                .collect();
            keys.sort_unstable();
            let cap = (2 * m + 2).next_power_of_two();
            let mut tkeys = vec![0i64; cap];
            let mut ranks = vec![0i32; cap];
            build_i64(&keys, cap, &mut tkeys, &mut ranks);
            let probes: Vec<i64> =
                (0..500).map(|_| xs(&mut s) as i64 - i64::MAX / 2).collect();
            let valid: Vec<u8> = (0..probes.len()).map(|i| (i % 3 != 0) as u8).collect();
            let mut out = vec![0i32; probes.len()];
            probe_i64(&tkeys, &ranks, cap, &probes, &valid, &mut out);
            for i in 0..probes.len() {
                let want = if valid[i] == 0 {
                    -1
                } else {
                    match keys.partition_point(|&v| v < probes[i]) {
                        p if p < keys.len() && keys[p] == probes[i] => p as i32,
                        _ => -1,
                    }
                };
                assert_eq!(out[i], want, "probe {} key {}", i, probes[i]);
            }
        }
    }
}
