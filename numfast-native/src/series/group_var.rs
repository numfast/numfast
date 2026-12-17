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
//! u256, so `k*M2 = k*Q - S^2` is exact; the only roundings are the final
//! u256 -> f64 conversion (correctly rounded) and one division.
//!
//! Float lane: two-pass with a per-group anchor (the first non-NaN value), so
//! the shifted sums stay small and a large common mean never cancels the
//! variance. A valid NaN is never an observation (the `reduce var` rule).

use crate::core::errors::{BAD_RANGE, OK};
use crate::series::rolling::u256::U256;

/// A moments accumulation left the proven i128/u256 bounds.
pub const ERR_MOMENTS: i32 = -4;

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
    let mut s = vec![0i128; g];
    let mut q = vec![U256::ZERO; g];
    for j in 0..g {
        counts[j] = 0;
        found[j] = 0;
        var_out[j] = f64::NAN;
    }
    for i in 0..n {
        let gi = gid[i];
        if gi < 0 || gi as usize >= g {
            return BAD_RANGE;
        }
        if valid[i] == 0 {
            continue;
        }
        let j = gi as usize;
        let v = values[i] as i128;
        s[j] += v;
        let sq = U256::from_u128(v.unsigned_abs().pow(2));
        match q[j].checked_add(sq) {
            Some(x) => q[j] = x,
            None => return ERR_MOMENTS,
        }
        counts[j] += 1;
        found[j] = 1;
    }
    for j in 0..g {
        let k = counts[j] as u64;
        if k == 0 || k <= ddof as u64 {
            continue; // NaN: no observation, or not enough of them
        }
        let kq = match q[j].checked_mul_u64(k) {
            Some(x) => x,
            None => return ERR_MOMENTS,
        };
        let ss = U256::square_u128(s[j].unsigned_abs());
        let num = match kq.checked_sub(ss) {
            Some(x) => x,
            None => return ERR_MOMENTS,
        };
        var_out[j] = num.to_f64() / (k as f64 * (k - ddof as u64) as f64);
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
    let mut anchor = vec![0.0f64; g];
    let mut seen = vec![0u8; g];
    let mut s = vec![0.0f64; g];
    for j in 0..g {
        counts[j] = 0;
        found[j] = 0;
        var_out[j] = f64::NAN;
    }
    // Pass 1: observations, anchor and shifted total.
    for i in 0..n {
        let gi = gid[i];
        if gi < 0 || gi as usize >= g {
            return BAD_RANGE;
        }
        if valid[i] == 0 {
            continue;
        }
        let v = values[i];
        if v != v {
            continue; // NaN is never an observation
        }
        let j = gi as usize;
        if seen[j] == 0 {
            anchor[j] = v;
            seen[j] = 1;
        }
        s[j] += v - anchor[j];
        counts[j] += 1;
    }
    let mut mean_shift = vec![0.0f64; g];
    for j in 0..g {
        found[j] = (counts[j] > 0) as u8;
        mean_shift[j] = if counts[j] > 0 {
            s[j] / counts[j] as f64
        } else {
            0.0
        };
    }
    // Pass 2: shifted sum of squares.
    let mut m2 = vec![0.0f64; g];
    for i in 0..n {
        if valid[i] == 0 {
            continue;
        }
        let v = values[i];
        if v != v {
            continue;
        }
        let j = gid[i] as usize;
        let d = (v - anchor[j]) - mean_shift[j];
        m2[j] += d * d;
    }
    for j in 0..g {
        let k = counts[j] as u64;
        if k == 0 || k <= ddof as u64 {
            continue;
        }
        var_out[j] = m2[j] / (k - ddof as u64) as f64;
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
}
