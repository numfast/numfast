// Copyright (c) 2026 NumFast
// SPDX-License-Identifier: AGPL-3.0-only
//! Dense per-group variance atoms for the `group var/std` IR ops (S14 B6).
//!
//! One kernel per value family, both writing the same outputs:
//! `var_out[0..g]` (ddof already applied), `counts[0..g]` (observations:
//! valid and not NaN), `found[0..g]` (1 iff the group saw an observation).
//! Empty groups and groups with `count <= ddof` answer NaN. The caller
//! derives `std = sqrt(var)` at group scale.
//!
//! Integer lane: EXACT moments. `S` accumulates in i128 and `Q = sum x^2` in
//! u128 with a 2^128 carry log (folded per group at the end), so
//! `k*M2 = k*Q - S^2` is exact; the only roundings are the final conversion
//! to f64 (correctly rounded) and one division.
//!
//! Float lane: two-pass with a per-group anchor (the first non-NaN value), so
//! the shifted sums stay small and a large common mean never cancels the
//! variance. A valid NaN is never an observation (the `reduce var` rule).
//!
//! Both lanes keep one group's whole state in one cache line-sized record, so
//! a row touches one random cache line per pass instead of two or three; the
//! S15 profile attributed most of the residual to those extra lines.

use crate::core::errors::{BAD_RANGE, OK};
use crate::series::rolling::u256::U256;

/// A moments accumulation left the proven i128/u256 bounds.
pub const ERR_MOMENTS: i32 = -4;

/// Per-group state of the integer lane: exact sum and low 128 bits of the
/// sum of squares (the 2^128 carries are logged, not stored).
#[derive(Clone, Copy)]
struct I64Acc {
    s: i128,
    q: u128,
}

/// Per-group state of the float lane's first pass: shifted sum, observation
/// count, and the anchor (NaN until the group sees its first value).
#[derive(Clone, Copy)]
struct F64First {
    s: f64,
    cnt: i64,
    anchor: f64,
}

/// Per-group state of the float lane's second pass: anchor, shifted mean and
/// the shifted sum of squares.
#[derive(Clone, Copy)]
struct F64Second {
    anchor: f64,
    mean: f64,
    m2: f64,
}

/// Dense per-group variance over int64 values, exact moments.
///
/// `gid[0..n]` dense ids in `[0, g)`, `valid[0..n]` (0 = NULL row, skipped).
/// Returns 0 ok, -2 bad geometry, -4 a moments bound was violated (never a
/// silent wrap).
#[allow(clippy::too_many_arguments)]
pub fn group_var_i64(
    gid: &[i32], values: &[i64], valid: &[u8], n: usize, g: usize, ddof: u32,
    var_out: &mut [f64], counts: &mut [i64], found: &mut [u8],
) -> i32 {
    if gid.len() < n || values.len() < n || valid.len() < n
        || var_out.len() < g || counts.len() < g || found.len() < g {
        return BAD_RANGE;
    }
    for j in 0..g {
        counts[j] = 0;
        found[j] = 0;
        var_out[j] = f64::NAN;
    }
    // One state record per group (s + q in one 32-byte record): a row touches
    // one random cache line. q is the exact low 128 bits; every carry out of
    // it is one 2^128 and is logged (rare: needs |x| close to 2^64 over many
    // rows), then folded per group below.
    let mut acc = vec![I64Acc { s: 0, q: 0 }; g];
    let mut carry_log: Vec<usize> = Vec::new();
    for i in 0..n {
        let gi = gid[i];
        if gi < 0 || gi as usize >= g {
            return BAD_RANGE;
        }
        if valid[i] == 0 {
            continue;
        }
        let j = gi as usize;
        let x = values[i] as i128;
        let e = &mut acc[j];
        e.s += x;
        let sq = (x as u128).wrapping_mul(x as u128);
        let (q, carry) = e.q.overflowing_add(sq);
        e.q = q;
        if carry {
            carry_log.push(j);
        }
        counts[j] += 1;
    }
    // Found is exactly "count > 0": derive it at group scale instead of a
    // second random store per row.
    for j in 0..g {
        found[j] = (counts[j] > 0) as u8;
    }
    // Fold the logged carries: hi[j] counts how many 2^128 units q lacks.
    let mut hi = vec![0u64; g];
    for j in carry_log {
        hi[j] += 1;
    }
    for j in 0..g {
        let k = counts[j] as u64;
        if k == 0 || k <= ddof as u64 {
            continue; // NaN: no observation, or not enough of them
        }
        let denom = k as f64 * (k - ddof as u64) as f64;
        // Fast exact path in u128: almost every call fits (k * Q < 2^128 and
        // S^2 < 2^128), so the u256 widening stays the rare case.
        if hi[j] == 0 {
            if let Some(kq) = acc[j].q.checked_mul(k as u128) {
                let ss = acc[j].s.unsigned_abs().checked_mul(acc[j].s.unsigned_abs());
                if let Some(ss) = ss {
                    if kq >= ss {
                        var_out[j] = (kq - ss) as f64 / denom;
                        continue;
                    }
                }
            }
        }
        let q = U256([acc[j].q as u64, (acc[j].q >> 64) as u64, hi[j], 0]);
        let kq = match q.checked_mul_u64(k) {
            Some(x) => x,
            None => return ERR_MOMENTS,
        };
        let ss = U256::square_u128(acc[j].s.unsigned_abs());
        let num = match kq.checked_sub(ss) {
            Some(x) => x,
            None => return ERR_MOMENTS,
        };
        var_out[j] = num.to_f64() / denom;
    }
    OK
}

/// Dense per-group variance over f64 values (shifted two-pass).
///
/// Same outputs and status codes as [`group_var_i64`]. NaN values are
/// skipped; +-inf is an observation and answers NaN through the arithmetic
/// (as in pandas).
#[allow(clippy::too_many_arguments)]
pub fn group_var_f64(
    gid: &[i32], values: &[f64], valid: &[u8], n: usize, g: usize, ddof: u32,
    var_out: &mut [f64], counts: &mut [i64], found: &mut [u8],
) -> i32 {
    if gid.len() < n || values.len() < n || valid.len() < n
        || var_out.len() < g || counts.len() < g || found.len() < g {
        return BAD_RANGE;
    }
    // The driver always passes a validity mask and may pass NaNs; when the
    // mask is all valid and no value is NaN, the per-row guards are pure
    // overhead in both passes, so the common case gets a guard-free loop.
    // min() over the mask vectorizes (a plain all() over u8 does not on this
    // toolchain: 0.08 ms vs 0.76 ms for 1M rows measured).
    let clean = valid[..n].iter().copied().min() != Some(0)
        && values[..n].iter().all(|x| x == x);
    if clean {
        group_var_f64_impl::<true>(gid, values, valid, n, g, ddof, var_out, counts, found)
    } else {
        group_var_f64_impl::<false>(gid, values, valid, n, g, ddof, var_out, counts, found)
    }
}

#[allow(clippy::too_many_arguments)]
fn group_var_f64_impl<const CLEAN: bool>(
    gid: &[i32], values: &[f64], valid: &[u8], n: usize, g: usize, ddof: u32,
    var_out: &mut [f64], counts: &mut [i64], found: &mut [u8],
) -> i32 {
    for j in 0..g {
        var_out[j] = f64::NAN;
    }
    // Pass 1: observations, anchor and shifted total, all in one record.
    let mut first = vec![F64First { s: 0.0, cnt: 0, anchor: f64::NAN }; g];
    for i in 0..n {
        let gi = gid[i];
        if gi < 0 || gi as usize >= g {
            return BAD_RANGE;
        }
        if !CLEAN && valid[i] == 0 {
            continue;
        }
        let x = values[i];
        if !CLEAN && x != x {
            continue; // NaN is never an observation
        }
        let e = &mut first[gi as usize];
        if e.anchor.is_nan() {
            e.anchor = x;
        }
        e.s += x - e.anchor;
        e.cnt += 1;
    }
    // Group-scale hand-over: the second pass gets anchor, shifted mean and a
    // zeroed m2 in one record.
    let mut second = vec![F64Second { anchor: 0.0, mean: 0.0, m2: 0.0 }; g];
    for j in 0..g {
        let k = first[j].cnt;
        counts[j] = k;
        found[j] = (k > 0) as u8;
        second[j].anchor = first[j].anchor;
        second[j].mean = if k > 0 { first[j].s / k as f64 } else { 0.0 };
    }
    // Pass 2: shifted sum of squares. gid was validated in pass 1.
    for i in 0..n {
        if !CLEAN && valid[i] == 0 {
            continue;
        }
        let x = values[i];
        if !CLEAN && x != x {
            continue;
        }
        let e = &mut second[gid[i] as usize];
        let d = (x - e.anchor) - e.mean;
        e.m2 += d * d;
    }
    for j in 0..g {
        let k = counts[j] as u64;
        if k == 0 || k <= ddof as u64 {
            continue;
        }
        var_out[j] = second[j].m2 / (k - ddof as u64) as f64;
    }
    OK
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn var_i64_exact_at_2p60() {
        // [2^60, 2^60+2] -> var 1 exactly (a float mean cannot see the gap)
        let gid = [0i32, 0];
        let v = [1i64 << 60, (1i64 << 60) + 2];
        let valid = [1u8, 1];
        let (mut va, mut c, mut f) = (vec![0.0f64; 1], vec![0i64; 1], vec![0u8; 1]);
        assert_eq!(group_var_i64(&gid, &v, &valid, 2, 1, 0, &mut va, &mut c, &mut f), OK);
        assert_eq!(va[0], 1.0);
        assert_eq!(c[0], 2);
        assert_eq!(f[0], 1);
    }

    #[test]
    fn var_i64_signed_spread() {
        let gid = [0i32, 0, 0, 0];
        let v = [-(1i64 << 60), 1i64 << 60, 5, -5];
        let valid = [1u8; 4];
        let (mut va, mut c, mut f) = (vec![0.0f64; 1], vec![0i64; 1], vec![0u8; 1]);
        assert_eq!(group_var_i64(&gid, &v, &valid, 4, 1, 0, &mut va, &mut c, &mut f), OK);
        // exact: mean = 0, var = (2*2^120 + 50) / 4
        let want = (2.0 * (2f64.powi(120)) + 50.0) / 4.0;
        assert_eq!(va[0], want, "{} vs {}", va[0], want);
    }

    #[test]
    fn var_i64_carry_log_is_exact() {
        // Five values at i64::MAX: each square is near 2^126, so the u128
        // accumulator carries; the folded high word must restore Q exactly.
        let big = i64::MAX;
        let gid = [0i32, 0, 0, 0, 0];
        let v = [big; 5];
        let valid = [1u8; 5];
        let (mut va, mut c, mut f) = (vec![0.0f64; 1], vec![0i64; 1], vec![0u8; 1]);
        assert_eq!(group_var_i64(&gid, &v, &valid, 5, 1, 0, &mut va, &mut c, &mut f), OK);
        assert_eq!(va[0], 0.0); // all equal: variance is exactly zero
        assert_eq!(c[0], 5);
    }

    #[test]
    fn var_f64_shifted_two_pass() {
        let gid = [0i32, 0, 0, 1];
        let v = [1e8, 1e8 + 1.0, 1e8 + 2.0, 5.0];
        let valid = [1u8, 1, 1, 0];
        let (mut va, mut c, mut f) = (vec![0.0f64; 2], vec![0i64; 2], vec![0u8; 2]);
        assert_eq!(group_var_f64(&gid, &v, &valid, 4, 2, 0, &mut va, &mut c, &mut f), OK);
        assert_eq!(va[0], 2.0 / 3.0);
        assert!(va[1].is_nan());
        assert_eq!(c[1], 0);
    }

    #[test]
    fn var_f64_clean_and_guarded_agree() {
        // The CLEAN specialization is a guard removal only: same arithmetic.
        let gid = [0i32, 1, 0, 1, 0, 1, 1];
        let v = [1.5, -2.0, 3.25, 4.0, -0.5, 1e8, 1e8 + 1.0];
        let valid = [1u8; 7];
        let (mut a1, mut c1, mut f1) = (vec![0.0f64; 2], vec![0i64; 2], vec![0u8; 2]);
        let (mut a2, mut c2, mut f2) = (vec![0.0f64; 2], vec![0i64; 2], vec![0u8; 2]);
        assert_eq!(group_var_f64(&gid, &v, &valid, 7, 2, 1, &mut a1, &mut c1, &mut f1), OK);
        assert_eq!(group_var_f64(&gid, &v, &[1u8, 1, 0, 1, 1, 1, 1], 7, 2, 1,
                                 &mut a2, &mut c2, &mut f2), OK);
        assert_eq!(a2[1], a1[1]); // group 1 has no invalid row in either call
        assert_eq!(c2[1], c1[1]);
        assert_eq!(f2[0], f1[0]);
    }
}
