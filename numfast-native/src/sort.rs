// Copyright (c) 2026 NumFast
// SPDX-License-Identifier: AGPL-3.0-only
//! Stable LSD radix argsort permutation (Sort M1 research, additive).
//!
//! Replaces `np.argsort(k, kind="stable")` (and the double-argsort
//! `_stable_desc_idx`) with a native O(n) permutation. Exact stable
//! semantics: LSD byte passes with stable scatter = ties keep input
//! order, bit-for-bit identical to `np.argsort(kind="stable")`.
//! Descending folds into the init copy (`!` of the order-preserving
//! word): ascending on inverted words = descending stable, ties still
//! in input order — identical to the group-reverse in `_stable_desc_idx`.
//!
//! Same buffers in/out discipline as the other kernels: caller-owned
//! scratch, no alloc, no collections, `std` only at the FFI wrap.
//! M1 is single-threaded over the passes (matches ST `np.argsort`);
//! no `nthreads` param (no speculative options).

/// One stable counting-scatter pass on byte `shift` of the words.
/// `nxt_*` fully overwritten; `cur_*` read-only. Caller guarantees
/// `len >= n` on all four lanes and that `cur_*` cannot change while the
/// pass runs (exclusive ownership: a concurrent writer would break the
/// histogram/scatter agreement).
///
/// Returns false instead of panicking if that ownership invariant is
/// violated anyway: a mutated `cur_w` can make a bucket receive more
/// elements than its histogram counted, which would index past `n`.
#[inline]
fn scatter_pass_seq<W: Copy + Into<u64>>(
    cur_w: &[W],
    cur_p: &[i32],
    nxt_w: &mut [W],
    nxt_p: &mut [i32],
    n: usize,
    shift: u32,
) -> bool {
    let mut pos = [0usize; 256];
    for i in 0..n {
        pos[((cur_w[i].into() >> shift) & 0xFF) as usize] += 1;
    }
    let mut sum = 0usize;
    for p in pos.iter_mut() {
        let c = *p;
        *p = sum;
        sum += c;
    }
    for i in 0..n {
        let b = ((cur_w[i].into() >> shift) & 0xFF) as usize;
        let d = pos[b];
        if d >= n {
            return false;
        }
        pos[b] = d + 1;
        nxt_w[d] = cur_w[i];
        nxt_p[d] = cur_p[i];
    }
    true
}

/// Stable counting scatter, parallel over contiguous input chunks.
/// Chunk histograms are converted to global start offsets in chunk order;
/// every chunk writes its own disjoint sub-range of each byte bucket, so
/// within-bucket input order (stability) is bit-for-bit unchanged.
#[inline]
fn scatter_pass<W: Copy + Into<u64> + Send + Sync>(
    cur_w: &[W],
    cur_p: &[i32],
    nxt_w: &mut [W],
    nxt_p: &mut [i32],
    n: usize,
    shift: u32,
) -> bool {
    let threads = std::thread::available_parallelism()
        .map(|p| p.get())
        .unwrap_or(1)
        .min(16)
        .min(n / 131_072);
    if threads < 2 {
        return scatter_pass_seq(cur_w, cur_p, nxt_w, nxt_p, n, shift);
    }
    let chunk = (n + threads - 1) / threads;
    let ranges: Vec<(usize, usize)> = (0..threads)
        .map(|t| {
            let st = t * chunk;
            let en = (st + chunk).min(n);
            (st, en)
        })
        .filter(|&(st, en)| st < en)
        .collect();
    let hists: Vec<[usize; 256]> = std::thread::scope(|s| {
        let handles: Vec<_> = ranges
            .iter()
            .map(|&(st, en)| {
                s.spawn(move || {
                    let mut h = [0usize; 256];
                    for i in st..en {
                        let b = ((cur_w[i].into() >> shift) & 0xFF) as usize;
                        h[b] += 1;
                    }
                    h
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().unwrap_or([0usize; 256]))
            .collect()
    });
    let mut totals = [0usize; 256];
    for h in &hists {
        for b in 0..256 {
            totals[b] += h[b];
        }
    }
    let mut base = [0usize; 256];
    let mut run = 0usize;
    for b in 0..256 {
        base[b] = run;
        run += totals[b];
    }
    let mut starts: Vec<[usize; 256]> = Vec::with_capacity(ranges.len());
    let mut running = base;
    for h in &hists {
        let mut off = running;
        let mut row = [0usize; 256];
        for b in 0..256 {
            row[b] = off[b];
            off[b] += h[b];
        }
        starts.push(row);
        running = off;
    }
    #[derive(Copy, Clone)]
    struct SendPtr<T>(*mut T);
    unsafe impl<T> Send for SendPtr<T> {}
    unsafe impl<T> Sync for SendPtr<T> {}
    impl<T: Copy> SendPtr<T> {
        #[inline]
        unsafe fn write(&self, i: usize, v: T) {
            unsafe { self.0.add(i).write(v); }
        }
    }
    let out_w = SendPtr(nxt_w.as_mut_ptr());
    let out_p = SendPtr(nxt_p.as_mut_ptr());
    let cur_p_ref = cur_p;
    let ok: Vec<bool> = std::thread::scope(|s| {
        let handles: Vec<_> = ranges
            .iter()
            .enumerate()
            .map(|(t, &(st, en))| {
                let mut pos = starts[t];
                let ow = out_w;
                let op = out_p;
                s.spawn(move || {
                    for i in st..en {
                        let b = ((cur_w[i].into() >> shift) & 0xFF) as usize;
                        let d = pos[b];
                        if d >= n {
                            return false;
                        }
                        pos[b] = d + 1;
                        // SAFETY: every (chunk, bucket) range is disjoint by
                        // construction and d < n was checked above.
                        unsafe {
                            ow.write(d, cur_w[i]);
                            op.write(d, cur_p_ref[i]);
                        }
                    }
                    true
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().unwrap_or(false))
            .collect()
    });
    ok.into_iter().all(|x| x)
}

/// Stable ascending/descending permutation of int32 keys.
/// Pair buffers ping-pong `A=(tmp0, perm_out)` / `B=(tmp1, tmpp)`;
/// 4 passes (even) land the permutation back in `perm_out`.
/// Caller guarantees `perm_out/tmp0/tmp1/tmpp` each `len >= n`,
/// `n <= i32::MAX`, and exclusive ownership for the duration of the call.
/// Returns false (outputs are then garbage) if a scatter invariant is
/// violated - never panics.
#[inline]
pub fn sort_perm_i32(
    keys: &[i32],
    descending: bool,
    perm_out: &mut [i32],
    tmp0: &mut [u32],
    tmp1: &mut [u32],
    tmpp: &mut [i32],
) -> bool {
    let n = keys.len();
    debug_assert!(perm_out.len() >= n);
    debug_assert!(tmp0.len() >= n);
    debug_assert!(tmp1.len() >= n);
    debug_assert!(tmpp.len() >= n);
    for i in 0..n {
        let mut w = (keys[i] as u32) ^ 0x8000_0000;
        if descending {
            w = !w;
        }
        tmp0[i] = w;
        perm_out[i] = i as i32;
    }
    for pass in 0..4 {
        let shift = (pass * 8) as u32;
        let ok = if pass % 2 == 0 {
            scatter_pass(&tmp0[..n], &perm_out[..n], &mut tmp1[..n], &mut tmpp[..n], n, shift)
        } else {
            scatter_pass(&tmp1[..n], &tmpp[..n], &mut tmp0[..n], &mut perm_out[..n], n, shift)
        };
        if !ok {
            return false;
        }
    }
    true
}

/// Stable ascending/descending permutation of int64 keys.
/// Same layout as [`sort_perm_i32`] with 8 passes (even) over u64 words.
#[inline]
pub fn sort_perm_i64(
    keys: &[i64],
    descending: bool,
    perm_out: &mut [i32],
    tmp0: &mut [u64],
    tmp1: &mut [u64],
    tmpp: &mut [i32],
) -> bool {
    let n = keys.len();
    debug_assert!(perm_out.len() >= n);
    debug_assert!(tmp0.len() >= n);
    debug_assert!(tmp1.len() >= n);
    debug_assert!(tmpp.len() >= n);
    for i in 0..n {
        let mut w = (keys[i] as u64) ^ 0x8000_0000_0000_0000;
        if descending {
            w = !w;
        }
        tmp0[i] = w;
        perm_out[i] = i as i32;
    }
    for pass in 0..8 {
        let shift = (pass * 8) as u32;
        let ok = if pass % 2 == 0 {
            scatter_pass(&tmp0[..n], &perm_out[..n], &mut tmp1[..n], &mut tmpp[..n], n, shift)
        } else {
            scatter_pass(&tmp1[..n], &tmpp[..n], &mut tmp0[..n], &mut perm_out[..n], n, shift)
        };
        if !ok {
            return false;
        }
    }
    true
}

/// Stable ascending/descending permutation of f64 keys (8 passes over the
/// order-preserving u64 word). NaNs map to the top word so they sort LAST
/// ascending and FIRST descending, exactly `np.argsort(kind="stable")`.
#[inline]
pub fn sort_perm_f64(
    keys: &[f64],
    descending: bool,
    perm_out: &mut [i32],
    tmp0: &mut [u64],
    tmp1: &mut [u64],
    tmpp: &mut [i32],
) -> bool {
    let n = keys.len();
    debug_assert!(perm_out.len() >= n);
    debug_assert!(tmp0.len() >= n);
    debug_assert!(tmp1.len() >= n);
    debug_assert!(tmpp.len() >= n);
    for i in 0..n {
        // NumPy's argsort treats -0.0 and 0.0 as EQUAL (stable input order),
        // so both map to the +0.0 word; NaNs map to the top word (last
        // ascending, first descending).
        let b = if keys[i] == 0.0 { 0.0f64.to_bits() } else { keys[i].to_bits() };
        let mut w = if keys[i].is_nan() {
            u64::MAX
        } else {
            b ^ ((((b as i64) >> 63) as u64) | 0x8000_0000_0000_0000)
        };
        if descending {
            w = !w;
        }
        tmp0[i] = w;
        perm_out[i] = i as i32;
    }
    for pass in 0..8 {
        let shift = (pass * 8) as u32;
        let ok = if pass % 2 == 0 {
            scatter_pass(&tmp0[..n], &perm_out[..n], &mut tmp1[..n], &mut tmpp[..n], n, shift)
        } else {
            scatter_pass(&tmp1[..n], &tmpp[..n], &mut tmp0[..n], &mut perm_out[..n], n, shift)
        };
        if !ok {
            return false;
        }
    }
    true
}

/// Reorder a permutation so that rows with `valid == 0` go LAST, in input
/// order, keeping the (already sorted) order of the valid rows. This is the
/// CPU driver's `_sort_perm` rule for NULL keys; `tmp` is caller scratch.
///
/// Returns false when an entry of `perm` is outside `0..n`; `perm` is then
/// left unchanged. This is a RANGE check only:
/// - it does not verify that `perm` is a permutation - duplicated rows inside
///   the range are accepted and the result is then unspecified;
/// - it does not check buffer lengths: `tmp.len() >= n` and `valid.len() >= n`
///   are caller guarantees (debug assertions only), because indexing a short
///   buffer would panic and `panic = "abort"` turns that into process death.
#[inline]
pub fn valid_last(perm: &mut [i32], tmp: &mut [i32], valid: &[u8]) -> bool {
    let n = perm.len();
    debug_assert!(tmp.len() >= n);
    debug_assert!(valid.len() >= n);
    let mut back = n;
    for i in (0..n).rev() {
        if valid[i] == 0 {
            back -= 1;
            tmp[back] = i as i32;
        }
    }
    let mut front = 0;
    for i in 0..n {
        let p = perm[i];
        if p < 0 || p as usize >= n {
            return false;
        }
        if valid[p as usize] != 0 {
            tmp[front] = perm[i];
            front += 1;
        }
    }
    perm.copy_from_slice(&tmp[..n]);
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    fn xorshift(state: &mut u64) -> u64 {
        let mut x = *state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        *state = x;
        x
    }

    fn check_i32(keys: &[i32], descending: bool) {
        let n = keys.len();
        let mut perm = vec![0i32; n];
        let mut t0 = vec![0u32; n];
        let mut t1 = vec![0u32; n];
        let mut tp = vec![0i32; n];
        assert!(sort_perm_i32(
            keys, descending, &mut perm, &mut t0, &mut t1, &mut tp));
        let mut idx: Vec<usize> = (0..n).collect();
        if descending {
            idx.sort_by(|&a, &b| keys[b].cmp(&keys[a]));
        } else {
            idx.sort_by(|&a, &b| keys[a].cmp(&keys[b]));
        }
        assert_eq!(perm, idx.iter().map(|&i| i as i32).collect::<Vec<_>>());
    }

    fn check_i64(keys: &[i64]) {
        let n = keys.len();
        let mut perm = vec![0i32; n];
        let mut t0 = vec![0u64; n];
        let mut t1 = vec![0u64; n];
        let mut tp = vec![0i32; n];
        assert!(sort_perm_i64(
            keys, false, &mut perm, &mut t0, &mut t1, &mut tp));
        let mut idx: Vec<usize> = (0..n).collect();
        idx.sort_by(|&a, &b| keys[a].cmp(&keys[b]));
        assert_eq!(perm, idx.iter().map(|&i| i as i32).collect::<Vec<_>>());
    }

    /// NumPy's argsort order: -0.0 == 0.0 (stable), NaN last ascending.
    fn f64_cmp(a: f64, b: f64) -> std::cmp::Ordering {
        use std::cmp::Ordering;
        match (a.is_nan(), b.is_nan()) {
            (true, true) => Ordering::Equal,
            (true, false) => Ordering::Greater,
            (false, true) => Ordering::Less,
            _ => a.partial_cmp(&b).unwrap(),
        }
    }

    #[test]
    fn sort_perm_matches_stable_argsort() {
        assert!(sort_perm_i32(&[], false, &mut [], &mut [], &mut [], &mut []));
        let mut seed = 42u64;
        for &n in &[0usize, 1, 2, 10, 257, 1000, 4097] {
            let keys: Vec<i32> = (0..n).map(|_| (xorshift(&mut seed) % 7) as i32 - 3).collect();
            check_i32(&keys, false);
            check_i32(&keys, true);
            let keys64: Vec<i64> = (0..n)
                .map(|_| xorshift(&mut seed) as i64 - (1i64 << 62))
                .collect();
            check_i64(&keys64);
        }
        // Already sorted / reversed: no panic, exact stable output.
        let asc: Vec<i32> = (0..1000).collect();
        check_i32(&asc, false);
        let desc: Vec<i32> = (0..1000).rev().collect();
        check_i32(&desc, true);
    }

    #[test]
    fn sort_perm_f64_nan_and_signed_zero() {
        let keys = vec![f64::NAN, 1.0, -0.0, 0.0, f64::NAN, -2.5, f64::INFINITY,
                        f64::NEG_INFINITY];
        let n = keys.len();
        let mut perm = vec![0i32; n];
        let mut t0 = vec![0u64; n];
        let mut t1 = vec![0u64; n];
        let mut tp = vec![0i32; n];
        assert!(sort_perm_f64(
            &keys, false, &mut perm, &mut t0, &mut t1, &mut tp));
        let mut idx: Vec<usize> = (0..n).collect();
        idx.sort_by(|&a, &b| f64_cmp(keys[a], keys[b]));
        assert_eq!(perm, idx.iter().map(|&i| i as i32).collect::<Vec<_>>());
    }

    #[test]
    fn valid_last_orders_invalid_last_and_refuses_non_permutations() {
        let mut perm = vec![0i32, 1, 2, 3];
        let mut tmp = vec![0i32; 4];
        let valid = [1u8, 0, 1, 0];
        assert!(valid_last(&mut perm, &mut tmp, &valid));
        assert_eq!(perm, vec![0, 2, 1, 3]);

        let mut perm = vec![0i32, 1, 2, 9];  // 9 is not a row
        let mut tmp = vec![0i32; 4];
        assert!(!valid_last(&mut perm, &mut tmp, &valid));
        let mut perm = vec![-1i32, 1, 2, 3];
        assert!(!valid_last(&mut perm, &mut tmp, &valid));
    }
}
