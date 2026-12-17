// Copyright (c) 2026 NumFast
// SPDX-License-Identifier: AGPL-3.0-only
//! `median` reduce atoms (S14 B6): the middle observation of a column.
//!
//! NULL rows and valid IEEE NaN are skipped (the `reduce var` rule; NaN is
//! never an observation, matching `np.nanmedian`, not `np.median`'s NaN
//! propagation). Odd count: the middle value. Even count: the arithmetic
//! mean of the two middle values. No observation: NaN.
//!
//! Algorithm: `select_nth_unstable` (O(k) expected) over a scratch copy of
//! the observations, O(k) memory, no allocation per row.
//!
//! Integer lane: the selection runs in i128, so the order is exact for any
//! int64, and the even-count midpoint is `div_round(lo + hi, 2)` - one
//! correctly rounded division of the EXACT i128 sum. Float lane: total order
//! (`total_cmp`, so -0.0 < +0.0) and an overflow-safe midpoint.

use crate::core::errors::OK;
use crate::series::rolling::div_round;

/// Even-count midpoint without overflow for any finite pair.
#[inline]
fn midpoint_f64(a: f64, b: f64) -> f64 {
    if (a < 0.0) != (b < 0.0) {
        (a + b) / 2.0 // opposite signs: the sum cannot overflow
    } else {
        a + (b - a) / 2.0
    }
}

/// Median over integer values, exact order and exact midpoint.
pub fn median_int<T: Copy + Into<i64>>(
    values: &[T], valid: &[u8], n: usize, out: &mut f64,
) -> i32 {
    let mut obs: Vec<i128> = Vec::new();
    for i in 0..n {
        if valid[i] != 0 {
            obs.push(Into::<i64>::into(values[i]) as i128);
        }
    }
    let k = obs.len();
    if k == 0 {
        *out = f64::NAN;
        return OK;
    }
    let mid = k / 2;
    let (lo_part, m, _) = obs.select_nth_unstable(mid);
    let hi = *m;
    *out = if k % 2 == 1 {
        div_round(hi, 1)
    } else {
        let lo = lo_part.iter().copied().max().unwrap_or(hi);
        div_round(lo + hi, 2)
    };
    OK
}

/// Median over float values (total order, overflow-safe midpoint).
pub fn median_float<T: Copy + Into<f64>>(
    values: &[T], valid: &[u8], n: usize, out: &mut f64,
) -> i32 {
    let mut obs: Vec<f64> = Vec::new();
    for i in 0..n {
        if valid[i] == 0 {
            continue;
        }
        let v = Into::<f64>::into(values[i]);
        if v != v {
            continue; // NaN is never an observation
        }
        obs.push(v);
    }
    let k = obs.len();
    if k == 0 {
        *out = f64::NAN;
        return OK;
    }
    let mid = k / 2;
    let (lo_part, m, _) = obs.select_nth_unstable_by(mid, |a, b| a.total_cmp(b));
    let hi = *m;
    *out = if k % 2 == 1 {
        hi
    } else {
        let lo = lo_part
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, |acc, v| if acc.total_cmp(&v).is_gt() { acc } else { v });
        midpoint_f64(lo, hi)
    };
    OK
}
