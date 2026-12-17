// Copyright (c) 2026 NumFast
// SPDX-License-Identifier: AGPL-3.0-only
//! `ewm_agg` kernel: exponentially weighted moving average (S14 Block 7).
//!
//! Contract: `_specs/numfast/S14_B7_WINDOW_CONTRACT.md` section 3. A NULL row
//! and a NaN value are both MISSING observations. The answer is always f64
//! with a validity sidecar (an output exists from `max(min_periods, 1)`
//! observations on).
//!
//! `adjust=true` is the weighted mean N/W of `b^(t-t_j)` weights;
//! `adjust=false` is the normalized recurrence
//! `y = (w*y + alpha*x) / (w + alpha)` with `w = b^(rows since the last
//! observation)`, which is the classic `y = b*y + alpha*x` when there is no
//! gap. Both are pure sequential recurrences: O(1) state, O(n) time.

use crate::core::errors::{BAD_RANGE, OK};

/// Parameters outside their domain (alpha not in (0, 1]).
pub const ERR_PARAMS: i32 = -1;

/// One ewm configuration.
#[derive(Clone, Copy)]
pub struct EwmSpec {
    pub alpha: f64,
    pub adjust: bool,
    pub min_periods: usize,
}

/// Exponential weighted mean over f64 lanes.
///
/// Returns 0 ok, `BAD_RANGE` on bad geometry, `ERR_PARAMS` on alpha outside
/// `(0, 1]` (a NaN alpha included).
pub fn ewm_f64(
    values: &[f64], valid: &[u8], n: usize, spec: EwmSpec,
    out: &mut [f64], out_valid: &mut [u8],
) -> i32 {
    if valid.len() != n || out.len() < n || out_valid.len() < n {
        return BAD_RANGE;
    }
    let a = spec.alpha;
    if !(a > 0.0 && a <= 1.0) {
        return ERR_PARAMS;
    }
    let b = 1.0 - a;
    let mp = spec.min_periods.max(1);
    let mut nobs: usize = 0;
    let mut started = false;
    let mut y = 0.0f64; // last answer (carried over a missing row)
    let mut num = 0.0f64; // adjust=true weighted numerator
    let mut den = 0.0f64; // adjust=true weight
    let mut w = 1.0f64; // adjust=false old weight, b^gap
    for i in 0..n {
        let x = values[i];
        let is_obs = valid[i] != 0 && !x.is_nan();
        if spec.adjust {
            // Every row advances the decay; an observation adds (x, 1).
            num *= b;
            den *= b;
            if is_obs {
                nobs += 1;
                num += x;
                den += 1.0;
                y = num / den;
                started = true;
            }
        } else {
            // w is b^(rows since the last observation) when the next one
            // arrives, so every row advances it and an observation resets it.
            w *= b;
            if is_obs {
                nobs += 1;
                if !started {
                    y = x;
                    started = true;
                } else {
                    y = (w * y + a * x) / (w + a);
                }
                w = 1.0;
            }
        }
        out[i] = y;
        out_valid[i] = if started && nobs >= mp { 1 } else { 0 };
    }
    OK
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(values: &[f64], valid: &[u8], alpha: f64, adjust: bool, mp: usize)
        -> (Vec<f64>, Vec<u8>) {
        let n = values.len();
        let mut out = vec![0.0f64; n];
        let mut ov = vec![0u8; n];
        let spec = EwmSpec { alpha, adjust, min_periods: mp };
        assert_eq!(ewm_f64(values, valid, n, spec, &mut out, &mut ov), OK);
        (out, ov)
    }

    #[test]
    fn adjust_true_matches_the_weighted_mean() {
        // pandas (alpha=0.5): [1, nan, 2, nan, 4] -> [1, 1, 1.8, 1.8, 3.47619]
        let (out, ov) = run(&[1.0, f64::NAN, 2.0, f64::NAN, 4.0],
                            &[1, 1, 1, 1, 1], 0.5, true, 0);
        let want = [1.0, 1.0, 1.8, 1.8, 3.476190476190476];
        for (g, w) in out.iter().zip(want.iter()) {
            assert!((g - w).abs() <= 1e-12 * w.abs(), "{g} != {w}");
        }
        assert_eq!(ov, vec![1, 1, 1, 1, 1]);
    }

    #[test]
    fn adjust_false_is_the_plain_recursion_without_gaps() {
        let (out, _) = run(&[5.0, 7.0], &[1, 1], 0.5, false, 0);
        assert_eq!(out, vec![5.0, 6.0]);
    }

    #[test]
    fn adjust_false_with_a_gap() {
        // alpha=0.3: w=b^2=0.49 -> y = (0.49*1 + 0.3*2)/0.79 (pandas agrees
        // for alpha != 0.5; at exactly 0.5 pandas has a com==1 special case
        // this engine does not follow - documented in the contract).
        let (out, _) = run(&[1.0, f64::NAN, 2.0], &[1, 1, 1], 0.3, false, 0);
        let want = (0.49 * 1.0 + 0.3 * 2.0) / 0.79;
        assert!((out[2] - want).abs() <= 1e-15 * want.abs());
        assert_eq!(out[1], 1.0); // carried output at the missing row
    }

    #[test]
    fn min_periods_and_lead_missing_rows() {
        let (out, ov) = run(&[f64::NAN, 1.0, 2.0, 3.0], &[1, 1, 1, 1],
                            0.5, true, 2);
        assert_eq!(ov, vec![0, 0, 1, 1]);
        assert_eq!(out[0], 0.0);
        assert_eq!(out[2], 2.5 / 1.5);
    }

    #[test]
    fn null_rows_are_missing_and_alpha_is_validated() {
        let (out, ov) = run(&[2.0, 8.0, 4.0], &[1, 0, 1], 0.5, true, 0);
        assert_eq!(ov, vec![1, 1, 1]);
        assert_eq!(out[1], 2.0);
        assert_eq!(out[2], 4.5 / 1.25);
        let mut o = vec![0.0; 1];
        let mut v = vec![0u8; 1];
        for bad in [0.0, -0.5, 1.5, f64::NAN] {
            let spec = EwmSpec { alpha: bad, adjust: true, min_periods: 0 };
            assert_eq!(ewm_f64(&[1.0], &[1], 1, spec, &mut o, &mut v),
                       ERR_PARAMS);
        }
    }
}
