// Copyright (c) 2026 NumFast
// SPDX-License-Identifier: AGPL-3.0-only
//! `rolling_agg` kernels: trailing-window aggregates (IR `rolling_agg`).
//!
//! Production path: these Rust kernels are the ONLY implementation of the
//! Window aggregates. The Python/NumPy reference in the test tree is the
//! independent oracle and is never used at runtime.
//!
//! Window semantics (WINDOW_CONTRACT.md): row i covers `[i-w+1, i]` of the
//! current order (partial head `[0, i]`). NULL rows are skipped,
//! `min_periods` counts VALID observations, and a valid IEEE NaN is an
//! observation that propagates.
//!
//! Integer sum: under G1 (`sum|x| <= i64::MAX`) every running value is a
//! window sum bounded by `sum|x|`, so an i64 running add/remove is exact;
//! outside G1 an i128 running sum is exact for any slice length
//! (`|sum| <= n * 2^63 < 2^95`). Every WRITTEN sum is checked against the
//! i64 range first. Mean divides the exact total by the valid count with a
//! correctly rounded (round-to-nearest-even) conversion, <= 0.5 ulp.
//!
//! No allocation, no NumPy, no Python: core-only sequential kernels.

/// Status codes for the FFI layer (added in a later increment).
pub const OK: i32 = 0;
pub const ERR_PARAMS: i32 = -1;
pub const ERR_SUM_OVERFLOW: i32 = -2;
pub const ERR_STDDEV: i32 = -3;

/// Trailing-window shape shared by every aggregate.
#[derive(Clone, Copy)]
pub struct WindowSpec {
    pub window: usize,
    pub min_periods: usize,
}

fn params_ok(spec: WindowSpec) -> bool {
    spec.window != 0 && spec.min_periods != 0 && spec.min_periods <= spec.window
}

/// G1: `sum(|x_i|)` over valid rows is <= i64::MAX.
///
/// The magnitude is `(x as i128).unsigned_abs()`, exact for INT64_MIN, and a
/// u128 accumulator cannot overflow for any addressable slice
/// (< 2^95 < 2^128).
fn g1_guard<T: Copy + Into<i64>>(src: &[T], valid: &[u8]) -> bool {
    let mut abs_sum: u128 = 0;
    for (i, v) in src.iter().enumerate() {
        if valid[i] != 0 {
            abs_sum += (Into::<i64>::into(*v) as i128).unsigned_abs();
            if abs_sum > i64::MAX as u128 {
                return false;
            }
        }
    }
    true
}

/// Walk every row, handing `(row, valid_count, exact_window_sum)` to `f`.
///
/// The running add/remove keeps O(1) memory (no prefix array). Under G1 the
/// accumulator is i64 (exact: every value is a window sum bounded by
/// `sum|x|`); otherwise i128 (exact for n < 2^61). `f` returns false to stop
/// early (an overflow was reported).
fn walk_windows<T, F>(src: &[T], valid: &[u8], w: usize, mut f: F)
where
    T: Copy + Into<i64>,
    F: FnMut(usize, usize, i128) -> bool,
{
    if g1_guard(src, valid) {
        let mut acc: i64 = 0;
        let mut k: usize = 0;
        for i in 0..src.len() {
            if valid[i] != 0 {
                acc += Into::<i64>::into(src[i]);
                k += 1;
            }
            if i >= w {
                let j = i - w;
                if valid[j] != 0 {
                    acc -= Into::<i64>::into(src[j]);
                    k -= 1;
                }
            }
            if !f(i, k, acc as i128) {
                return;
            }
        }
    } else {
        let mut acc: i128 = 0;
        let mut k: usize = 0;
        for i in 0..src.len() {
            if valid[i] != 0 {
                acc += Into::<i64>::into(src[i]) as i128;
                k += 1;
            }
            if i >= w {
                let j = i - w;
                if valid[j] != 0 {
                    acc -= Into::<i64>::into(src[j]) as i128;
                    k -= 1;
                }
            }
            if !f(i, k, acc) {
                return;
            }
        }
    }
}

/// Rolling integer sum.
///
/// Writes every row of `out` / `out_valid` (absent rows: data 0, valid 0).
/// Returns OK, ERR_PARAMS, or ERR_SUM_OVERFLOW with `err_row` set to the
/// offending row (the sum must fit i64; rows that are not written are not
/// checked).
pub fn rolling_sum<T: Copy + Into<i64>>(
    src: &[T],
    valid: &[u8],
    spec: WindowSpec,
    out: &mut [i64],
    out_valid: &mut [u8],
    err_row: &mut usize,
) -> i32 {
    let n = src.len();
    if valid.len() != n || out.len() < n || out_valid.len() < n || !params_ok(spec) {
        return ERR_PARAMS;
    }
    let mut rc = OK;
    walk_windows(src, valid, spec.window, |i, k, total| {
        if k >= spec.min_periods {
            if total < i64::MIN as i128 || total > i64::MAX as i128 {
                *err_row = i;
                rc = ERR_SUM_OVERFLOW;
                return false;
            }
            out[i] = total as i64;
            out_valid[i] = 1;
        } else {
            out[i] = 0;
            out_valid[i] = 0;
        }
        true
    });
    rc
}

/// Rolling integer mean (exact total / valid count, correctly rounded).
///
/// The result of a mean is bounded by the input magnitude, so it never
/// overflows; `out_valid` is the min_periods gate.
pub fn rolling_mean<T: Copy + Into<i64>>(
    src: &[T],
    valid: &[u8],
    spec: WindowSpec,
    out: &mut [f64],
    out_valid: &mut [u8],
) -> i32 {
    let n = src.len();
    if valid.len() != n || out.len() < n || out_valid.len() < n || !params_ok(spec) {
        return ERR_PARAMS;
    }
    walk_windows(src, valid, spec.window, |i, k, total| {
        if k >= spec.min_periods {
            out[i] = div_round(total, k as u64);
            out_valid[i] = 1;
        } else {
            out[i] = 0.0;
            out_valid[i] = 0;
        }
        true
    });
    OK
}

use std::cmp::Ordering;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};

/// Value domain of the ordering aggregates.
///
/// The order is TOTAL: for floats it is `total_cmp`, so `-0.0 < +0.0` and a
/// min prefers -0.0 while a max prefers +0.0 (IEEE 754-2019 minimum/maximum
/// for non-NaN inputs). NaN never enters the ordering - the caller excludes
/// it with the per-window counter - but the trait still owns the predicate.
pub trait RollingVal: Copy {
    fn is_nan_val(self) -> bool;
    fn total_cmp_val(self, other: Self) -> Ordering;
    fn zero() -> Self;
    fn nan() -> Self;
}

macro_rules! int_val {
    ($t:ty) => {
        impl RollingVal for $t {
            #[inline]
            fn is_nan_val(self) -> bool { false }
            #[inline]
            fn total_cmp_val(self, other: Self) -> Ordering { self.cmp(&other) }
            #[inline]
            fn zero() -> Self { 0 }
            #[inline]
            fn nan() -> Self { 0 }
        }
    };
}
int_val!(i32);
int_val!(i64);

macro_rules! float_val {
    ($t:ty) => {
        impl RollingVal for $t {
            #[inline]
            fn is_nan_val(self) -> bool { self.is_nan() }
            #[inline]
            fn total_cmp_val(self, other: Self) -> Ordering { self.total_cmp(&other) }
            #[inline]
            fn zero() -> Self { 0.0 }
            #[inline]
            fn nan() -> Self { <$t>::NAN }
        }
    };
}
float_val!(f32);
float_val!(f64);

/// Monotonic-deque rolling min/max: O(n) time, O(window) memory.
///
/// NULL rows are skipped (no value, no count, no deque entry). A VALID NaN
/// counts as an observation and increments a per-window counter but never
/// enters the deque; a window with a NaN and enough observations answers a
/// VALID NaN. Both mechanisms are window-local (add on entry, remove on
/// exit), so a clean window after a NaN window recovers.
fn rolling_minmax_impl<T: RollingVal>(
    src: &[T],
    valid: &[u8],
    spec: WindowSpec,
    is_max: bool,
    out: &mut [T],
    out_valid: &mut [u8],
) -> i32 {
    let n = src.len();
    if valid.len() != n || out.len() < n || out_valid.len() < n || !params_ok(spec) {
        return ERR_PARAMS;
    }
    let w = spec.window;
    let mut dq: VecDeque<usize> = VecDeque::with_capacity(w);
    let mut k: usize = 0; // valid observations in the window (NaN included)
    let mut nan: usize = 0; // valid NaNs in the window
    for i in 0..n {
        if valid[i] != 0 {
            k += 1;
            let v = src[i];
            if v.is_nan_val() {
                nan += 1;
            } else {
                if is_max {
                    while let Some(&j) = dq.back() {
                        if src[j].total_cmp_val(v) == Ordering::Greater {
                            break;
                        }
                        dq.pop_back();
                    }
                } else {
                    while let Some(&j) = dq.back() {
                        if src[j].total_cmp_val(v) == Ordering::Less {
                            break;
                        }
                        dq.pop_back();
                    }
                }
                dq.push_back(i);
            }
        }
        if i >= w {
            let j = i - w;
            if valid[j] != 0 {
                k -= 1;
                if src[j].is_nan_val() {
                    nan -= 1;
                } else if dq.front() == Some(&j) {
                    dq.pop_front();
                }
            }
        }
        let first = (i + 1).saturating_sub(w);
        while let Some(&j) = dq.front() {
            if j < first {
                dq.pop_front();
            } else {
                break;
            }
        }
        if k >= spec.min_periods {
            out_valid[i] = 1;
            out[i] = if nan > 0 {
                T::nan()
            } else if let Some(&j) = dq.front() {
                src[j]
            } else {
                // unreachable by construction (k >= mp >= 1, nan == 0);
                // refuse to panic in a kernel.
                out_valid[i] = 0;
                T::zero()
            };
        } else {
            out[i] = T::zero();
            out_valid[i] = 0;
        }
    }
    OK
}

/// Rolling minimum, dtype preserved (int32/int64/float32/float64).
pub fn rolling_min<T: RollingVal>(
    src: &[T], valid: &[u8], spec: WindowSpec, out: &mut [T], out_valid: &mut [u8],
) -> i32 {
    rolling_minmax_impl(src, valid, spec, false, out, out_valid)
}

/// Rolling maximum, dtype preserved (int32/int64/float32/float64).
pub fn rolling_max<T: RollingVal>(
    src: &[T], valid: &[u8], spec: WindowSpec, out: &mut [T], out_valid: &mut [u8],
) -> i32 {
    rolling_minmax_impl(src, valid, spec, true, out, out_valid)
}

/// Own 256-bit unsigned integer: four u64 limbs, little-endian.
///
/// No external dependency (owner decision N1). Every operation is either
/// checked (`Option`) or carries a proven bound:
///   n < 2^61 (addressable i64 slice) => Q < 2^187, k*Q < 2^250, S^2 < 2^248,
/// all < 2^256.
pub mod u256 {
    /// 256-bit unsigned integer, `[lo, ..., hi]`.
    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    pub struct U256(pub [u64; 4]);

    impl U256 {
        pub const ZERO: U256 = U256([0; 4]);

        pub fn from_u128(v: u128) -> U256 {
            U256([v as u64, (v >> 64) as u64, 0, 0])
        }

        pub fn is_zero(&self) -> bool {
            self.0.iter().all(|&l| l == 0)
        }

        /// Bit length (0 for zero).
        pub fn bit_len(&self) -> u32 {
            for i in (0..4).rev() {
                if self.0[i] != 0 {
                    return 64 * i as u32 + (64 - self.0[i].leading_zeros());
                }
            }
            0
        }

        pub fn checked_add(self, other: U256) -> Option<U256> {
            let mut out = [0u64; 4];
            let mut carry = 0u128;
            for i in 0..4 {
                let t = self.0[i] as u128 + other.0[i] as u128 + carry;
                out[i] = t as u64;
                carry = t >> 64;
            }
            if carry != 0 { None } else { Some(U256(out)) }
        }

        pub fn checked_sub(self, other: U256) -> Option<U256> {
            let mut out = [0u64; 4];
            let mut borrow = 0i128;
            for i in 0..4 {
                let t = self.0[i] as i128 - other.0[i] as i128 - borrow;
                out[i] = t as u64;
                borrow = if t < 0 { 1 } else { 0 };
            }
            if borrow != 0 { None } else { Some(U256(out)) }
        }

        pub fn checked_mul_u64(self, m: u64) -> Option<U256> {
            let mut out = [0u64; 4];
            let mut carry = 0u128;
            for i in 0..4 {
                let t = self.0[i] as u128 * m as u128 + carry;
                out[i] = t as u64;
                carry = t >> 64;
            }
            if carry != 0 { None } else { Some(U256(out)) }
        }

        /// Exact `a * a` for a u128 (<= 256 bits by construction).
        pub fn square_u128(a: u128) -> U256 {
            let a0 = a as u64;
            let a1 = (a >> 64) as u64;
            let p00 = (a0 as u128) * (a0 as u128);
            let p01 = (a0 as u128) * (a1 as u128);
            let p11 = (a1 as u128) * (a1 as u128);
            let o = p01 >> 127; // overflow bit of 2*p01
            let p01_2 = p01 << 1;
            let mut out = [0u64; 4];
            out[0] = p00 as u64;
            let mut acc = (p00 >> 64) + p01_2 as u64 as u128;
            out[1] = acc as u64;
            let mut c = acc >> 64;
            acc = (p01_2 >> 64) + p11 as u64 as u128 + c;
            out[2] = acc as u64;
            c = acc >> 64;
            let hi = (p11 >> 64) + o + c;
            debug_assert!(hi <= u64::MAX as u128);
            out[3] = hi as u64;
            U256(out)
        }

        /// Correctly rounded (nearest-even) f64 conversion.
        pub fn to_f64(self) -> f64 {
            let bits = self.bit_len();
            if bits == 0 {
                return 0.0;
            }
            if bits <= 53 {
                let v = self.0[0] as u128 | ((self.0[1] as u128) << 64);
                return v as f64;
            }
            let top_limb = ((bits - 1) / 64) as usize;
            let lo_limb = top_limb.saturating_sub(1);
            let chunk: u128 = self.0[lo_limb] as u128
                | ((self.0[lo_limb + 1] as u128) << 64);
            let chunk_bits = bits - 64 * lo_limb as u32;
            let drop = chunk_bits - 53;
            let mantissa = (chunk >> drop) as u64;
            let guard = (chunk >> (drop - 1)) & 1 == 1;
            let low_mask = (1u128 << (drop - 1)) - 1;
            let mut sticky = (chunk & low_mask) != 0;
            for i in 0..lo_limb {
                sticky |= self.0[i] != 0;
            }
            let mut m = mantissa;
            if guard && (sticky || m & 1 == 1) {
                m += 1; // may reach 2^53, still exactly representable
            }
            // a child module may use the parent's private helper
            (m as f64) * super::pow2((64 * lo_limb as u32 + drop) as i32)
        }
    }
}

/// G2: every int64 intermediate of the stddev fast path is provable.
///
/// Requirements over the VALID rows: sum|x| <= i64::MAX, Q_total <= i64::MAX,
/// k_max*Q_total <= i64::MAX, and max|S_prefix|^2 <= i64::MAX. Then for any
/// window k*Q <= i64::MAX and S*S <= i64::MAX, so `num = k*Q - S*S` is exact
/// in i64 (both products fit, and their difference lies in [-i64::MAX,
/// i64::MAX]).
fn g2_guard<T: Copy + Into<i64>>(src: &[T], valid: &[u8]) -> bool {
    let mut abs_sum: u128 = 0;
    let mut q: i128 = 0;
    let mut s: i128 = 0;
    let mut s_max: u128 = 0;
    let mut k: i128 = 0;
    let s_limit: u128 = 3037000499; // floor(sqrt(i64::MAX))
    for i in 0..src.len() {
        if valid[i] == 0 {
            continue;
        }
        let v = Into::<i64>::into(src[i]) as i128;
        abs_sum += v.unsigned_abs();
        if abs_sum > i64::MAX as u128 {
            return false;
        }
        s += v;
        s_max = s_max.max(s.unsigned_abs());
        if s_max > s_limit {
            return false;
        }
        // previous q <= i64::MAX and v*v <= 2^126 -> no i128 overflow
        q += v * v;
        if q > i64::MAX as i128 {
            return false;
        }
        k += 1;
        if k * q > i64::MAX as i128 {
            return false;
        }
    }
    true
}

fn rolling_stddev_fast<T: Copy + Into<i64>>(
    src: &[T], valid: &[u8], spec: WindowSpec,
    out: &mut [f64], out_valid: &mut [u8],
) -> i32 {
    let n = src.len();
    let w = spec.window;
    let mut s: i64 = 0;
    let mut q: i64 = 0;
    let mut k: usize = 0;
    for i in 0..n {
        if valid[i] != 0 {
            let v = Into::<i64>::into(src[i]);
            s += v;
            q += (v as i128 * v as i128) as i64;
            k += 1;
        }
        if i >= w {
            let j = i - w;
            if valid[j] != 0 {
                let v = Into::<i64>::into(src[j]);
                s -= v;
                q -= (v as i128 * v as i128) as i64;
                k -= 1;
            }
        }
        if k >= spec.min_periods {
            let num = (k as i64) * q - s * s;
            out[i] = (num as f64).sqrt() / (k as f64);
            out_valid[i] = 1;
        } else {
            out[i] = 0.0;
            out_valid[i] = 0;
        }
    }
    OK
}

fn rolling_stddev_exact<T: Copy + Into<i64>>(
    src: &[T], valid: &[u8], spec: WindowSpec,
    out: &mut [f64], out_valid: &mut [u8], err_row: &mut usize,
) -> i32 {
    let n = src.len();
    let w = spec.window;
    let mut s: i128 = 0;
    let mut q = u256::U256::ZERO;
    let mut k: usize = 0;
    for i in 0..n {
        if valid[i] != 0 {
            let v = Into::<i64>::into(src[i]) as i128;
            s += v;
            let sq = u256::U256::from_u128(v.unsigned_abs().pow(2));
            q = match q.checked_add(sq) {
                Some(x) => x,
                None => { *err_row = i; return ERR_STDDEV; }
            };
            k += 1;
        }
        if i >= w {
            let j = i - w;
            if valid[j] != 0 {
                let v = Into::<i64>::into(src[j]) as i128;
                s -= v;
                let sq = u256::U256::from_u128(v.unsigned_abs().pow(2));
                q = match q.checked_sub(sq) {
                    Some(x) => x,
                    None => { *err_row = i; return ERR_STDDEV; }
                };
                k -= 1;
            }
        }
        if k >= spec.min_periods {
            let kq = match q.checked_mul_u64(k as u64) {
                Some(x) => x,
                None => { *err_row = i; return ERR_STDDEV; }
            };
            let ss = u256::U256::square_u128(s.unsigned_abs());
            // Cauchy-Schwarz: k*Q >= S^2, so the subtraction is defined.
            let num = match kq.checked_sub(ss) {
                Some(x) => x,
                None => { *err_row = i; return ERR_STDDEV; }
            };
            out[i] = num.to_f64().sqrt() / (k as f64);
            out_valid[i] = 1;
        } else {
            out[i] = 0.0;
            out_valid[i] = 0;
        }
    }
    OK
}

/// Rolling integer population stddev (ddof=0), float64 result.
///
/// BOUNDS (n < 2^61 for an addressable i64 slice; x is int32/int64):
///   |x| <= 2^63, x^2 <= 2^126
///   Q = sum x^2   < 2^61 * 2^126 = 2^187        (U256)
///   |S| < 2^61 * 2^63 = 2^124  =>  S^2 < 2^248  (U256)
///   k*Q < 2^61 * 2^187 = 2^248                  (U256)
///   num = k*Q - S^2 >= 0 (Cauchy-Schwarz) and < 2^248
/// All fit in U256 (2^256); every U256 operation is checked anyway, so a
/// proof error becomes a loud status, never a silent wrap. The final
/// conversion is correctly rounded and sqrt/div add at most ~2 ulp, well
/// inside the 4 ulp contract.
pub fn rolling_stddev<T: Copy + Into<i64>>(
    src: &[T], valid: &[u8], spec: WindowSpec,
    out: &mut [f64], out_valid: &mut [u8], err_row: &mut usize,
) -> i32 {
    let n = src.len();
    if valid.len() != n || out.len() < n || out_valid.len() < n || !params_ok(spec) {
        return ERR_PARAMS;
    }
    if g2_guard(src, valid) {
        rolling_stddev_fast(src, valid, spec, out, out_valid)
    } else {
        rolling_stddev_exact(src, valid, spec, out, out_valid, err_row)
    }
}

/// Float lane of the window aggregates (f32 and f64 share the kernels).
pub trait FloatLane: Copy {
    fn to_f64(self) -> f64;
    fn from_f64(v: f64) -> Self;
}

impl FloatLane for f32 {
    #[inline]
    fn to_f64(self) -> f64 { self as f64 }
    #[inline]
    fn from_f64(v: f64) -> Self { v as f32 }
}

impl FloatLane for f64 {
    #[inline]
    fn to_f64(self) -> f64 { self }
    #[inline]
    fn from_f64(v: f64) -> Self { v }
}

/// Error-free transformation: `a + b = s + e` exactly.
#[inline]
fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let bb = s - a;
    let e = (a - (s - bb)) + (b - bb);
    (s, e)
}

/// Error-free transformation for `|a| >= |b|`: `a + b = s + e` exactly.
#[inline]
fn quick_two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let e = b - (s - a);
    (s, e)
}

/// Double-double add of one f64: ~106-bit accurate running prefix.
#[inline]
fn dd_add(hi: f64, lo: f64, x: f64) -> (f64, f64) {
    let (s, e) = two_sum(hi, x);
    let e = e + lo;
    quick_two_sum(s, e)
}

/// Difference of two double-double numbers, kept as a DD pair.
#[inline]
fn dd_sub(a: (f64, f64), b: (f64, f64)) -> (f64, f64) {
    let (s, e) = two_sum(a.0, -b.0);
    let e = e + (a.1 - b.1);
    quick_two_sum(s, e)
}

/// Product of two double-double numbers (relative error < 2^-104).
#[inline]
fn dd_mul(a: (f64, f64), b: (f64, f64)) -> (f64, f64) {
    let (p, pe) = two_prod(a.0, b.0);
    let cross = a.0 * b.1 + a.1 * b.0;
    dd_add(p, pe, cross)
}

/// Double-double times a scalar (relative error < 2^-105).
#[inline]
fn dd_scale(a: (f64, f64), b: f64) -> (f64, f64) {
    let (p, pe) = two_prod(a.0, b);
    dd_add(p, pe, a.1 * b)
}

/// One signed observation into the shifted DD moments.
///
/// `v - r` is represented EXACTLY by two_sum (hi + lo, no rounding), so the
/// accumulator never inherits the subtraction's rounding error -- the defect
/// that let a stale anchor blow the variance up. Squaring the exact value:
/// `(y + yerr)^2 = y^2 + 2*y*yerr + yerr^2`, where `y^2` is exact as a pair and
/// the correction is below the DD resolution.
#[inline]
#[allow(clippy::too_many_arguments)]
fn dd_accumulate(
    sh: &mut f64, sl: &mut f64, qh: &mut f64, ql: &mut f64,
    v: f64, r: f64, sign: f64,
) {
    let (y, yerr) = two_sum(v, -r);
    let (ph, pl) = two_prod(y, y);
    let corr = 2.0 * y * yerr + yerr * yerr;
    let (nh, nl) = dd_add(*sh, *sl, sign * y);
    *sh = nh;
    *sl = nl;
    let (nh, nl) = dd_add(*sh, *sl, sign * yerr);
    *sh = nh;
    *sl = nl;
    let (nh, nl) = dd_add(*qh, *ql, sign * ph);
    *qh = nh;
    *ql = nl;
    let (nh, nl) = dd_add(*qh, *ql, sign * pl);
    *qh = nh;
    *ql = nl;
    let (nh, nl) = dd_add(*qh, *ql, sign * corr);
    *qh = nh;
    *ql = nl;
}

/// (hi + lo) - (b_hi + b_lo), rounded once to f64.
#[inline]
fn dd_diff(hi: f64, lo: f64, b_hi: f64, b_lo: f64) -> f64 {
    let (s, e) = two_sum(hi, -b_hi);
    let e = e + (lo - b_lo);
    let (s, e) = quick_two_sum(s, e);
    s + e
}

/// Shared window bookkeeping for the float aggregates.
///
/// Returns the dd prefix (hi, lo) over FINITE valid values plus the count
/// prefixes for valid observations, NaN, +inf and -inf. Non-finite values are
/// counted, never accumulated: they cannot stick to the prefix, so the
/// special-value behaviour stays window-local like the integer NaN rule.
fn float_prefixes<T: FloatLane>(src: &[T], valid: &[u8])
    -> (Vec<f64>, Vec<f64>, Vec<i64>, Vec<i64>, Vec<i64>, Vec<i64>) {
    let n = src.len();
    let mut hi = vec![0f64; n + 1];
    let mut lo = vec![0f64; n + 1];
    let (mut kp, mut np, mut pp, mut mp) =
        (vec![0i64; n + 1], vec![0i64; n + 1], vec![0i64; n + 1], vec![0i64; n + 1]);
    for i in 0..n {
        let x = src[i].to_f64();
        let ok = valid[i] != 0;
        let fin = ok && x.is_finite();
        let (h, l) = dd_add(hi[i], lo[i], if fin { x } else { 0.0 });
        hi[i + 1] = h;
        lo[i + 1] = l;
        kp[i + 1] = kp[i] + ok as i64;
        np[i + 1] = np[i] + (ok && x.is_nan()) as i64;
        pp[i + 1] = pp[i] + (ok && x == f64::INFINITY) as i64;
        mp[i + 1] = mp[i] + (ok && x == f64::NEG_INFINITY) as i64;
    }
    (hi, lo, kp, np, pp, mp)
}

/// IEEE-faithful window total from the prefixes (finite part + specials).
#[inline]
fn float_window_total(
    hi: &[f64], lo: &[f64], np: &[i64], pp: &[i64], mp: &[i64],
    i: usize, lo_i: usize,
) -> f64 {
    let nan = np[i + 1] - np[lo_i];
    let pinf = pp[i + 1] - pp[lo_i];
    let ninf = mp[i + 1] - mp[lo_i];
    if nan > 0 || (pinf > 0 && ninf > 0) {
        f64::NAN
    } else if pinf > 0 {
        f64::INFINITY
    } else if ninf > 0 {
        f64::NEG_INFINITY
    } else {
        dd_diff(hi[i + 1], lo[i + 1], hi[lo_i], lo[lo_i])
    }
}

/// Rolling float sum (float32 lane stays float32, float64 stays float64).
///
/// The running total is a double-double prefix over the finite valid values
/// (error ~ n * 2^-106 * sum|x|, far below one ulp for ordinary windows);
/// NaN and +-inf ride counters so they never contaminate later windows.
pub fn rolling_sum_float<T: FloatLane>(
    src: &[T], valid: &[u8], spec: WindowSpec, out: &mut [T], out_valid: &mut [u8],
) -> i32 {
    let n = src.len();
    if valid.len() != n || out.len() < n || out_valid.len() < n || !params_ok(spec) {
        return ERR_PARAMS;
    }
    let (hi, lo, kp, np, pp, mp) = float_prefixes(src, valid);
    for i in 0..n {
        let lo_i = (i + 1).saturating_sub(spec.window);
        if kp[i + 1] - kp[lo_i] < spec.min_periods as i64 {
            out[i] = T::from_f64(0.0);
            out_valid[i] = 0;
        } else {
            out[i] = T::from_f64(float_window_total(&hi, &lo, &np, &pp, &mp, i, lo_i));
            out_valid[i] = 1;
        }
    }
    OK
}

/// Rolling float mean (float64 result, divides by the valid count k).
pub fn rolling_mean_float<T: FloatLane>(
    src: &[T], valid: &[u8], spec: WindowSpec, out: &mut [f64], out_valid: &mut [u8],
) -> i32 {
    let n = src.len();
    if valid.len() != n || out.len() < n || out_valid.len() < n || !params_ok(spec) {
        return ERR_PARAMS;
    }
    let (hi, lo, kp, np, pp, mp) = float_prefixes(src, valid);
    for i in 0..n {
        let lo_i = (i + 1).saturating_sub(spec.window);
        let k = kp[i + 1] - kp[lo_i];
        if k < spec.min_periods as i64 {
            out[i] = 0.0;
            out_valid[i] = 0;
        } else {
            out[i] = float_window_total(&hi, &lo, &np, &pp, &mp, i, lo_i) / k as f64;
            out_valid[i] = 1;
        }
    }
    OK
}

/// Rows between two recomputations of the block anchor.
const WELFORD_BLOCK: usize = 256;

/// floor(log2(v)) for a positive finite f64 (exact, from the bits).
#[inline]
fn floor_log2(v: f64) -> i32 {
    let bits = v.to_bits();
    let exp = ((bits >> 52) & 0x7FF) as i32;
    if exp != 0 {
        exp - 1023
    } else {
        let frac = bits & ((1u64 << 52) - 1);
        -1074 + (63 - frac.leading_zeros() as i32)
    }
}

/// 2^e for e in [-1074, 1023], subnormal range included.
#[inline]
fn pow2_any(e: i32) -> f64 {
    if e >= -1022 {
        pow2(e)
    } else {
        f64::from_bits(1u64 << (e + 1074))
    }
}

/// Exactly scales `v` by 2^-e0 (power-of-two multiply or divide, no rounding
/// unless the true result falls below the subnormal range).
///
/// Three branches, because no single power is representable across the range:
/// - e0 in [1, 1023]: divide by 2^e0 (2^e0 is a normal f64; 2^-e0 is not
///   representable below 2^-1022, which is what broke e0 = 1023);
/// - e0 in [-1022, 0]: multiply by 2^-e0 (normal);
/// - e0 in [-1074, -1023]: divide by the subnormal power 2^e0 (multiplying
///   by 2^-e0 would need 2^1024..2^1074, which overflow f64).
#[inline]
fn scale_down(v: f64, e0: i32) -> f64 {
    if e0 > 0 {
        v / pow2_any(e0)
    } else if e0 >= -1022 {
        v * pow2(-e0)
    } else {
        v / pow2_any(e0)
    }
}

/// Exact `a * b = p + e` (Dekker split; no FMA required).
#[inline]
fn two_prod(a: f64, b: f64) -> (f64, f64) {
    let p = a * b;
    let split = |v: f64| {
        let c = 134217729.0 * v; // 2^27 + 1
        let hi = c - (c - v);
        (hi, v - hi)
    };
    let (ah, al) = split(a);
    let (bh, bl) = split(b);
    let e = ((ah * bh - p) + ah * bl + al * bh) + al * bl;
    (p, e)
}

/// Count of executions of the exact fallback (proof that the dispatch runs).
/// Atomic: the crate uses scoped threads and a `static mut` here would be UB.
pub static STDDEV_FALLBACKS: AtomicUsize = AtomicUsize::new(0);

/// Exact sum as a Shewchuk expansion (exact for ANY f64 sequence).
fn exp_grow(e: &mut Vec<f64>, b: f64) {
    let mut q = b;
    let mut out = Vec::new();
    for &ei in e.iter() {
        let (s, err) = two_sum(q, ei);
        if err != 0.0 {
            out.push(err);
        }
        q = s;
    }
    out.push(q);
    *e = out;
}

fn exp_value(e: &[f64]) -> f64 {
    e.iter().sum()
}

/// Exact expansion scaling by a scalar (Shewchuk's scale_expansion).
fn scale_expansion(e: &[f64], b: f64) -> Vec<f64> {
    if e.is_empty() {
        return Vec::new();
    }
    let mut h = Vec::new();
    let (mut q, mut hh) = two_prod(e[0], b);
    if hh != 0.0 {
        h.push(hh);
    }
    for &ei in &e[1..] {
        let (p, pe) = two_prod(ei, b);
        let (sum, se) = two_sum(q, pe);
        if se != 0.0 {
            h.push(se);
        }
        let (sum2, e2) = two_sum(p, sum);
        if e2 != 0.0 {
            h.push(e2);
        }
        q = sum2;
    }
    h.push(q);
    h
}

/// Exact expansion product (Shewchuk's multiply_expansion).
fn multiply_expansion(e: &[f64], f: &[f64]) -> Vec<f64> {
    // e * f = e * sum(f_i) = sum(e * f_i): each scaled copy is added once.
    // (An earlier version also multiplied the accumulated product by f_i,
    // which double-counted the cross terms - caught by the op-level test.)
    let mut product = vec![0.0f64];
    for &fi in f.iter() {
        for &x in scale_expansion(e, fi).iter() {
            exp_grow(&mut product, x);
        }
    }
    product
}

/// Exact two-moment stddev of ONE window (the fallback).
///
/// Replaces the previous normalise-by-smax / divide-by-dmax formula, which
/// amplified the 0.5 ulp error of `x/smax` by `1/dmax` and measured 5.4e9 ULP
/// on nearly constant data. Here `y = x - c` (c = first finite value) and
///   sum((x-c)^2) = k*var + (sum(x-c))^2 / k
/// is evaluated with EXACT expansion sums (Shewchuk) for both moments; the
/// only roundings are y = x - c, the final conversion and the sqrt. The
/// expansion carries ~100 bits, so the remaining cancellation (bounded by
/// the window's own spread ratio) cannot exhaust them.
fn exact_window_stddev<T: FloatLane>(src: &[T], valid: &[u8], lo: usize, hi: usize) -> f64 {
    STDDEV_FALLBACKS.fetch_add(1, AtomicOrdering::Relaxed);
    // Exact power-of-two rescale (as in the fast path): floor_log2(smax)
    // puts |z| in [1, 2), so |y| < 4 and y*y < 16 - it cannot overflow or
    // underflow for ANY finite magnitude. Without it [1e200, -1e200]
    // overflowed to NaN and [1e-200, ...] underflowed to 0.
    let mut smax = 0.0f64;
    for j in lo..=hi {
        if valid[j] != 0 {
            let v = src[j].to_f64();
            if v.is_finite() {
                smax = smax.max(v.abs());
            }
        }
    }
    let e0 = if smax > 0.0 { floor_log2(smax) } else { 0 };
    let mut c = 0.0f64;
    let mut first = true;
    let mut k = 0usize;
    for j in lo..=hi {
        if valid[j] != 0 {
            let v = src[j].to_f64();
            if v.is_finite() {
                let z = scale_down(v, e0);
                if first {
                    c = z;
                    first = false;
                }
                k += 1;
            }
        }
    }
    if k < 2 {
        return 0.0;
    }
    let mut e_sum: Vec<f64> = Vec::new();
    let mut e_sq: Vec<f64> = Vec::new();
    for j in lo..=hi {
        if valid[j] != 0 {
            let v = src[j].to_f64();
            if v.is_finite() {
                let y = scale_down(v, e0) - c;
                exp_grow(&mut e_sum, y);
                let (p, pe) = two_prod(y, y);
                exp_grow(&mut e_sq, p);
                exp_grow(&mut e_sq, pe);
            }
        }
    }
    // num = k*Q - E^2 in EXACT expansion arithmetic (one rounding at the
    // end). The f64 form `q2 - es*es/kf` cancels catastrophically when the
    // window's first value is an outlier: measured ~339 ULP on
    // [1e8, 0 x 4095] before this change.
    let kq = multiply_expansion(&e_sq, &[k as f64]);
    let e2 = multiply_expansion(&e_sum, &e_sum);
    let mut num_e = kq;
    for &v in e2.iter() {
        exp_grow(&mut num_e, -v);
    }
    let num = exp_value(&num_e);
    let kf = k as f64;
    let var = num / (kf * kf);
    let sd = if var <= 0.0 { 0.0 } else { var.sqrt() };
    sd * pow2_any(e0)
}

/// Rolling float population stddev (ddof=0), float64 result.
///
/// Block-anchored DD two-moment over `y = x - ref`, where `ref` is the
/// window mean and the anchor is rebuilt every `WELFORD_BLOCK` rows AND
/// whenever the window's max magnitude changes its exponent (a monotonic
/// deque tracks it, so the scaled window max stays in [1, 2) and every
/// other scaled value in [0, 2)).
///
/// `x - ref` is accumulated EXACTLY: two_sum yields (y, yerr) with
/// y + yerr == x - ref with no rounding, and the square is
/// y^2 + 2*y*yerr + yerr^2 with y^2 exact as a pair. `num = k*Q - S^2` is
/// evaluated in DD (dd_mul/dd_sub), not collapsed to f64 first.
///
/// Accuracy gate: with the scale tied to the window max, the DD state error
/// after at most one block of updates is bounded by ~2^-89 * k^2, so a
/// window is answered by the fast path only when
/// `num > 2^-34 * (k*m)^2` (m = window max, scaled) - relative error of the
/// final f64 `num` below 2^-53, far inside the 32-ulp contract. Every
/// doubtful window goes to `exact_window_stddev`.
///
/// NaN / +-inf are counted per window and answer a valid NaN when the window
/// is present (contract: stddev with a non-finite value is NaN); they never
/// enter the variance state.
pub fn rolling_stddev_float<T: FloatLane>(
    src: &[T], valid: &[u8], spec: WindowSpec, out: &mut [f64], out_valid: &mut [u8],
) -> i32 {
    let n = src.len();
    if valid.len() != n || out.len() < n || out_valid.len() < n || !params_ok(spec) {
        return ERR_PARAMS;
    }
    let w = spec.window;
    let (_, _, kp, np, pp, mp) = float_prefixes(src, valid);
    let (mut shi, mut slo) = (0.0f64, 0.0f64);
    let (mut qhi, mut qlo) = (0.0f64, 0.0f64);
    let mut refv = 0.0f64;
    let mut e0 = 0i32;
    // Monotonic deque of |value| over the window: O(1) amortized window max.
    // It keeps `e0` equal to floor_log2(window max), so every scaled value is
    // in [1, 2). A stale scale is what broke the accuracy contract: the DD
    // error of the state is absolute and set by the largest scaled value ever
    // accumulated, not by the current window's magnitude.
    let mut maxdq: VecDeque<(usize, f64)> = VecDeque::with_capacity(w);
    for i in 0..n {
        let lo_i = (i + 1).saturating_sub(w);
        if valid[i] != 0 {
            let v = src[i].to_f64();
            if v.is_finite() {
                let a = v.abs();
                while let Some(&(_, back)) = maxdq.back() {
                    if back > a {
                        break;
                    }
                    maxdq.pop_back();
                }
                maxdq.push_back((i, a));
            }
        }
        while let Some(&(j, _)) = maxdq.front() {
            if j < lo_i {
                maxdq.pop_front();
            } else {
                break;
            }
        }
        let maxabs = maxdq.front().map(|&(_, a)| a).unwrap_or(0.0);
        let want_e0 = if maxabs > 0.0 { floor_log2(maxabs) } else { 0 };
        if i % WELFORD_BLOCK == 0 || want_e0 != e0 {
            // Anchor: one common power-of-two scale for the window (exact, so
            // squares can neither overflow nor underflow), then ref = mean of
            // the scaled values (DD) and a rebuild of the shifted sums.
            e0 = want_e0;
            let (mut h, mut l) = (0.0f64, 0.0f64);
            let mut c = 0usize;
            for j in lo_i..=i {
                if valid[j] != 0 {
                    let v = src[j].to_f64();
                    if v.is_finite() {
                        let (nh, nl) = dd_add(h, l, scale_down(v, e0));
                        h = nh;
                        l = nl;
                        c += 1;
                    }
                }
            }
            refv = if c > 0 { (h + l) / c as f64 } else { 0.0 };
            let (mut ah, mut al) = (0.0f64, 0.0f64);
            let (mut bh, mut bl) = (0.0f64, 0.0f64);
            for j in lo_i..=i {
                if valid[j] != 0 {
                    let v = src[j].to_f64();
                    if v.is_finite() {
                        dd_accumulate(&mut ah, &mut al, &mut bh, &mut bl,
                                      scale_down(v, e0), refv, 1.0);
                    }
                }
            }
            shi = ah;
            slo = al;
            qhi = bh;
            qlo = bl;
        } else {
            // Incremental add of row i and removal of row i-w.
            for (row, sign) in [(i, 1.0f64), (i.wrapping_sub(w), -1.0f64)] {
                if row < n && valid[row] != 0 {
                    let v = src[row].to_f64();
                    if v.is_finite() {
                        dd_accumulate(&mut shi, &mut slo, &mut qhi, &mut qlo,
                                      scale_down(v, e0), refv, sign);
                    }
                }
            }
        }
        let k = kp[i + 1] - kp[lo_i];
        if k < spec.min_periods as i64 {
            out[i] = 0.0;
            out_valid[i] = 0;
            continue;
        }
        out_valid[i] = 1;
        let nan = np[i + 1] - np[lo_i];
        let pinf = pp[i + 1] - pp[lo_i];
        let ninf = mp[i + 1] - mp[lo_i];
        if nan > 0 || pinf > 0 || ninf > 0 {
            out[i] = f64::NAN;
            continue;
        }
        // num = k*Q - S^2 in DD, not collapsed to f64 first: the f64 form
        // kf*qy - sy*sy spends 53 of the ~106 available bits on the
        // cancellation itself (measured 1,020,266 ULP through the DLL).
        let kf = k as f64;
        let num = dd_sub(dd_scale((qhi, qlo), kf),
                         dd_mul((shi, slo), (shi, slo)));
        let numf = num.0 + num.1;
        // Accuracy gate. With the scale tied to the window max every |x| is
        // in [1, 2), so the DD state error after at most one block of
        // updates is bounded by ~2^-89 * k^2 (per-op rounding 2^-106 times
        // ~5*WELFORD_BLOCK updates, amplified by k^2). Accepting only
        // num > 2^-34 * (k*m)^2 keeps the relative error below 2^-55 - three
        // orders of magnitude inside the 32-ulp contract - and sends every
        // doubtful window to the exact expansion fallback.
        let m = if maxabs > 0.0 { scale_down(maxabs, e0) } else { 1.0 };
        let gate = (kf * m) * (kf * m) * 5.820766091346741e-11; // 2^-34
        out[i] = if numf > gate {
            (numf / (kf * kf)).sqrt() * pow2_any(e0)
        } else {
            exact_window_stddev(src, valid, lo_i, i)
        };
    }
    OK
}

/// Correctly rounded `num / den` (round-to-nearest, ties-to-even).
///
/// `den` is a valid-observation count, so `den < 2^63`; the routine relies on
/// that to shift the remainder without overflowing u128. The fast case is the
/// IEEE division, allowed only when BOTH magnitudes are exactly representable
/// in f64 (then it is correctly rounded by definition). Every other case uses
/// the exact long-division rounding below - no Python, no external crate.
pub fn div_round(num: i128, den: u64) -> f64 {
    debug_assert!(den > 0);
    let mag = div_round_pos(num.unsigned_abs(), den as u128);
    if num < 0 {
        -mag
    } else {
        mag
    }
}

fn div_round_pos(a: u128, b: u128) -> f64 {
    debug_assert!(b > 0 && b < (1u128 << 63));
    if a == 0 {
        return 0.0;
    }
    if a <= (1u128 << 53) && b <= (1u128 << 53) {
        return (a as f64) / (b as f64);
    }
    let mut q = a / b;
    let mut r = a % b;
    let mut exp: i32 = 0;
    if q >= (1u128 << 53) {
        // The integer part already has > 53 bits: round it to 53 bits using
        // the dropped low bits plus the remainder for guard/sticky.
        let drop = 128 - q.leading_zeros() - 53;
        let low = q & ((1u128 << drop) - 1);
        let guard = (low >> (drop - 1)) & 1 == 1;
        let sticky = (low & ((1u128 << (drop - 1)) - 1)) != 0 || r != 0;
        q >>= drop;
        exp += drop as i32;
        if guard && (sticky || q & 1 == 1) {
            q += 1; // q may reach 2^53, still exactly representable
        }
        return (q as f64) * pow2(exp);
    }
    // q < 2^53: pull fraction bits until the mantissa has 53 bits.
    while q < (1u128 << 52) {
        q <<= 1;
        r <<= 1;
        if r >= b {
            r -= b;
            q |= 1;
        }
        exp -= 1;
    }
    r <<= 1;
    let guard = r >= b;
    if guard {
        r -= b;
    }
    let sticky = r != 0;
    if guard && (sticky || q & 1 == 1) {
        q += 1;
    }
    (q as f64) * pow2(exp)
}

fn pow2(e: i32) -> f64 {
    debug_assert!((-1022..=1023).contains(&e));
    f64::from_bits(((e + 1023) as u64) << 52)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spec(w: usize, mp: usize) -> WindowSpec {
        WindowSpec { window: w, min_periods: mp }
    }

    fn run_sum(src: &[i64], valid: &[u8], w: usize, mp: usize)
        -> (Vec<i64>, Vec<u8>, i32, usize) {
        let n = src.len();
        let mut out = vec![0i64; n];
        let mut ov = vec![0u8; n];
        let mut row = 0usize;
        let rc = rolling_sum(src, valid, spec(w, mp), &mut out, &mut ov, &mut row);
        (out, ov, rc, row)
    }

    fn run_mean(src: &[i64], valid: &[u8], w: usize, mp: usize)
        -> (Vec<f64>, Vec<u8>) {
        let n = src.len();
        let mut out = vec![0f64; n];
        let mut ov = vec![0u8; n];
        assert_eq!(rolling_mean(src, valid, spec(w, mp), &mut out, &mut ov), OK);
        (out, ov)
    }

    /// Naive per-window oracle (i128), independent of the running kernel.
    fn oracle_sum(src: &[i64], valid: &[u8], w: usize, mp: usize)
        -> (Vec<i128>, Vec<bool>) {
        let mut vals = Vec::new();
        let mut pres = Vec::new();
        for i in 0..src.len() {
            let lo = (i + 1).saturating_sub(w);
            let mut t: i128 = 0;
            let mut k = 0usize;
            for j in lo..=i {
                if valid[j] != 0 {
                    t += src[j] as i128;
                    k += 1;
                }
            }
            vals.push(t);
            pres.push(k >= mp);
        }
        (vals, pres)
    }

    #[test]
    fn int32_and_int64_lanes() {
        let v32: [i32; 4] = [1, -2, 3, 4];
        let (out, ov, rc, _) = run_sum(&v32.iter().map(|&x| x as i64).collect::<Vec<_>>(),
                                       &[1, 1, 1, 1], 2, 1);
        assert_eq!((rc, ov), (OK, vec![1, 1, 1, 1]));
        assert_eq!(out, vec![1, -1, 1, 7]);
        // the generic kernel really is instantiated for i32
        let mut o32 = vec![0i64; 4];
        let mut ov32 = vec![0u8; 4];
        let mut row = 0usize;
        assert_eq!(rolling_sum(&v32, &[1, 1, 1, 1], spec(2, 1), &mut o32, &mut ov32, &mut row), OK);
        assert_eq!(o32, vec![1, -1, 1, 7]);
    }

    #[test]
    fn exact_around_2_53() {
        let big = 1i64 << 53;
        let (out, _, rc, _) = run_sum(&[big, 1, 5], &[1, 1, 1], 2, 1);
        assert_eq!(rc, OK);
        assert_eq!(out[1], big + 1); // v1 float64 path answers big here
    }

    #[test]
    fn int64_min_and_max() {
        // every window sum fits: MIN, MIN+1, MAX (an int64 prefix would overflow)
        let (out, _, rc, _) = run_sum(&[i64::MIN, 1, i64::MAX - 1], &[1, 1, 1], 2, 1);
        assert_eq!(rc, OK);
        assert_eq!(out[0], i64::MIN);
        assert_eq!(out[1], i64::MIN + 1);
        assert_eq!(out[2], i64::MAX);
        // [1, MAX] is a genuine overflow and must be reported, not wrapped
        let (_, _, rc, row) = run_sum(&[1, i64::MAX], &[1, 1], 2, 1);
        assert_eq!((rc, row), (ERR_SUM_OVERFLOW, 1));
    }

    #[test]
    fn mixed_signs() {
        let (out, _, rc, _) = run_sum(&[10, -3, -7, 5], &[1, 1, 1, 1], 3, 2);
        assert_eq!(rc, OK);
        assert_eq!(out, vec![0, 7, 0, -5]);
    }

    #[test]
    fn g1_fast_and_i128_fallback_agree() {
        // passes G1
        let (a, _, rc, _) = run_sum(&[5, -2, 3, 1], &[1, 1, 1, 1], 2, 1);
        assert_eq!(rc, OK);
        // fails G1 (abs sum > i64::MAX); every window sum is representable
        // (MAX, MAX-1, MAX) even though an int64 running value could not be
        // trusted in general.
        let (b, _, rc, _) = run_sum(&[i64::MAX, -1, 1], &[1, 1, 1], 3, 1);
        assert_eq!(rc, OK);
        assert_eq!(b, vec![i64::MAX, i64::MAX - 1, i64::MAX]);
        assert_eq!(a, vec![5, 3, 1, 4]);
    }

    #[test]
    fn sum_overflow_is_reported_with_row() {
        let (_, _, rc, row) = run_sum(&[i64::MAX, i64::MAX], &[1, 1], 2, 1);
        assert_eq!((rc, row), (ERR_SUM_OVERFLOW, 1));
    }

    #[test]
    fn null_skip_and_min_periods() {
        let src = [5, 6, 7, 8, 9];
        let valid = [1, 0, 1, 1, 0];
        for mp in 1..=3 {
            let (out, ov, rc, _) = run_sum(&src, &valid, 3, mp);
            let (vals, pres) = oracle_sum(&src, &valid, 3, mp);
            assert_eq!(rc, OK);
            for i in 0..src.len() {
                assert_eq!(ov[i] == 1, pres[i], "row {i}");
                if pres[i] {
                    assert_eq!(out[i] as i128, vals[i], "row {i}");
                } else {
                    assert_eq!(out[i], 0, "row {i}");
                }
            }
        }
    }

    #[test]
    fn empty_window_one_and_window_gt_n() {
        let (out, ov, rc, _) = run_sum(&[], &[], 3, 1);
        assert_eq!((rc, out.len(), ov.len()), (OK, 0, 0));
        let (out, ov, _, _) = run_sum(&[7, 8], &[1, 1], 1, 1);
        assert_eq!((out, ov), (vec![7, 8], vec![1, 1]));
        let (out, ov, _, _) = run_sum(&[1, 2, 3], &[1, 1, 1], 10, 10);
        assert_eq!((out, ov), (vec![0, 0, 0], vec![0, 0, 0]));
    }

    #[test]
    fn bad_params() {
        let mut o = vec![0i64; 2];
        let mut v = vec![0u8; 2];
        let mut row = 0usize;
        assert_eq!(rolling_sum(&[1i64, 2], &[1, 1], spec(0, 1), &mut o, &mut v, &mut row), ERR_PARAMS);
        assert_eq!(rolling_sum(&[1i64, 2], &[1, 1], spec(2, 3), &mut o, &mut v, &mut row), ERR_PARAMS);
        assert_eq!(rolling_sum(&[1i64, 2], &[1], spec(2, 1), &mut o, &mut v, &mut row), ERR_PARAMS);
    }

    #[test]
    fn mean_accuracy_against_exact_division() {
        // In the safe range both operands are exactly representable, so the
        // exact oracle is the IEEE division itself.
        let src = [1i64, 2, 4, 8, -3];
        let valid = [1u8, 1, 0, 1, 1];
        let (out, ov) = run_mean(&src, &valid, 3, 1);
        for i in 0..src.len() {
            let lo = (i + 1).saturating_sub(3);
            let obs: Vec<i64> = (lo..=i).filter(|&j| valid[j] != 0).map(|j| src[j]).collect();
            if obs.len() >= 1 {
                assert_eq!(ov[i], 1);
                let s: i128 = obs.iter().map(|&x| x as i128).sum();
                assert_eq!(out[i], (s as f64) / (obs.len() as f64), "row {i}");
            } else {
                assert_eq!(ov[i], 0);
            }
        }
    }

    #[test]
    fn mean_large_values_are_correctly_rounded() {
        // (2^53 + 3) / 2 = (2^52 + 1.5) -> tie -> even -> 2^52 + 2
        assert_eq!(div_round((1i128 << 53) + 3, 2), ((1u64 << 52) + 2) as f64);
        // (2^53 + 1) / 3 is exactly 3002399751580331, while the naive
        // cast-then-divide rounds the numerator first and answers wrong.
        assert_eq!(div_round((1i128 << 53) + 1, 3), 3002399751580331.0);
        assert_ne!(((1i128 << 53) + 1) as f64 / 3.0, 3002399751580331.0);
        // just below / above the tie
        assert_eq!(div_round((1i128 << 53) + 2, 2), ((1u64 << 52) + 1) as f64);
        assert_eq!(div_round((1i128 << 53) + 4, 2), ((1u64 << 52) + 2) as f64);
        // negative side is symmetric
        assert_eq!(div_round(-((1i128 << 53) + 1), 3), -3002399751580331.0);
        // zero
        assert_eq!(div_round(0, 7), 0.0);
    }

    /// Deterministic xorshift64* (no dependency), seed 42.
    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            self.0 = x;
            x.wrapping_mul(0x2545F4914F6CDD1D)
        }
        fn below(&mut self, n: u64) -> u64 {
            self.next() % n
        }
    }

    #[test]
    fn differential_1000_cases_seed_42() {
        let mut rng = Rng(42);
        for case in 0..1000 {
            let n = 1 + rng.below(40) as usize;
            let w = 1 + rng.below(8) as usize;
            let mp = 1 + rng.below(w as u64) as usize;
            let valid: Vec<u8> = (0..n).map(|_| (rng.below(4) != 0) as u8).collect();
            let src: Vec<i64> = (0..n)
                .map(|_| rng.below(2_000_001) as i64 - 1_000_000)
                .collect();
            let (out, ov, rc, _) = run_sum(&src, &valid, w, mp);
            assert_eq!(rc, OK, "case {case}");
            let (vals, pres) = oracle_sum(&src, &valid, w, mp);
            for i in 0..n {
                assert_eq!(ov[i] == 1, pres[i], "case {case} row {i}");
                // out is only the sum on present rows; an absent row may hold
                // anything (the kernel writes 0), so compare the value only
                // when the oracle says the window is present.
                if pres[i] {
                    assert_eq!(out[i] as i128, vals[i], "case {case} row {i}");
                }
            }
            // mean: exact oracle in the safe range (|total|, k < 2^53)
            let (mout, mov) = run_mean(&src, &valid, w, mp);
            for i in 0..n {
                assert_eq!(mov[i] == 1, pres[i], "case {case} row {i}");
                if pres[i] {
                    let k = (0..=i).rev().take(w)
                        .filter(|&j| valid[j] != 0).count();
                    assert_eq!(mout[i], (vals[i] as f64) / (k as f64),
                               "case {case} row {i}");
                }
            }
        }
    }

    // --- min / max ---------------------------------------------------------

    fn run_minmax<T: RollingVal>(
        src: &[T], valid: &[u8], w: usize, mp: usize, is_max: bool,
    ) -> (Vec<T>, Vec<u8>) {
        let n = src.len();
        let mut out = vec![T::zero(); n];
        let mut ov = vec![0u8; n];
        let rc = if is_max {
            rolling_max(src, valid, spec(w, mp), &mut out, &mut ov)
        } else {
            rolling_min(src, valid, spec(w, mp), &mut out, &mut ov)
        };
        assert_eq!(rc, OK);
        (out, ov)
    }

    /// Independent linear scan per window (the kernel uses a deque).
    fn oracle_minmax<T: RollingVal>(
        src: &[T], valid: &[u8], w: usize, mp: usize, is_max: bool,
    ) -> (Vec<T>, Vec<bool>) {
        let mut vals = Vec::new();
        let mut pres = Vec::new();
        for i in 0..src.len() {
            let lo = (i + 1).saturating_sub(w);
            let obs: Vec<T> = (lo..=i).filter(|&j| valid[j] != 0).map(|j| src[j]).collect();
            if obs.len() < mp {
                vals.push(T::zero());
                pres.push(false);
                continue;
            }
            let mut nan = false;
            let mut best: Option<T> = None;
            for v in obs {
                if v.is_nan_val() {
                    nan = true;
                } else {
                    best = Some(match best {
                        None => v,
                        Some(b) => {
                            let c = b.total_cmp_val(v);
                            if (is_max && c == Ordering::Less)
                                || (!is_max && c == Ordering::Greater) {
                                v
                            } else {
                                b
                            }
                        }
                    });
                }
            }
            if nan {
                vals.push(T::nan());
            } else {
                vals.push(best.unwrap());
            }
            pres.push(true);
        }
        (vals, pres)
    }

    fn assert_minmax<T: RollingVal + std::fmt::Debug>(src: &[T], valid: &[u8], w: usize, mp: usize) {
        for is_max in [false, true] {
            let (got, gov) = run_minmax(src, valid, w, mp, is_max);
            let (exp, pres) = oracle_minmax(src, valid, w, mp, is_max);
            for i in 0..src.len() {
                assert_eq!(gov[i] == 1, pres[i], "row {i} presence");
                if pres[i] {
                    let a = got[i];
                    let b = exp[i];
                    assert!(
                        (a.is_nan_val() && b.is_nan_val()) || a.total_cmp_val(b) == Ordering::Equal,
                        "row {i}: {:?} != {:?}", a, b);
                } else {
                    assert_eq!(got[i].total_cmp_val(T::zero()), Ordering::Equal);
                }
            }
        }
    }

    #[test]
    fn minmax_all_four_dtypes() {
        assert_minmax(&[3i32, 1, 7, -2], &[1, 1, 1, 1], 2, 1);
        assert_minmax(&[3i64, 1, 7, -2], &[1, 1, 1, 1], 2, 1);
        assert_minmax(&[3.5f32, 1.5, 7.5, -2.5], &[1, 1, 1, 1], 2, 1);
        assert_minmax(&[3.5f64, 1.5, 7.5, -2.5], &[1, 1, 1, 1], 2, 1);
        let (out, _) = run_minmax(&[3i32, 1, 7], &[1, 1, 1], 2, 1, false);
        let _: Vec<i32> = out; // dtype is the input dtype, no int64 lane
    }

    #[test]
    fn minmax_windows_and_edges() {
        for w in [1usize, 3, 5] {
            for mp in 1..=w {
                assert_minmax(&[5i64, 3, 9, 1, 4], &[1, 1, 1, 1, 1], w, mp);
            }
        }
        assert_minmax::<i64>(&[], &[], 3, 1);
        assert_minmax(&[5i64], &[1], 1, 1);
        // w > n: default mp is all absent, smaller mp allows partial windows
        let (_, ov) = run_minmax(&[1i64, 2, 3], &[1, 1, 1], 10, 10, false);
        assert!(ov.iter().all(|&v| v == 0));
        assert_minmax(&[1i64, 2, 3], &[1, 1, 1], 10, 1);
    }

    #[test]
    fn minmax_null_positions_and_all_null() {
        assert_minmax(&[1i64, 9, 3, 8, 5], &[1, 0, 1, 1, 0], 3, 1);
        assert_minmax(&[1i64, 9, 3, 8, 5], &[0, 1, 0, 1, 0], 2, 1);
        assert_minmax(&[1i64, 9, 3, 8, 5], &[1, 0, 0, 0, 1], 4, 1);
        assert_minmax(&[1i64, 9, 3], &[0, 0, 0], 2, 1);
    }

    #[test]
    fn minmax_nan_is_window_local() {
        let src = [1.0f64, f64::NAN, 2.0, 3.0];
        let (mn, mnv) = run_minmax(&src, &[1, 1, 1, 1], 2, 1, false);
        let (mx, mxv) = run_minmax(&src, &[1, 1, 1, 1], 2, 1, true);
        assert!(mn[1].is_nan() && mn[2].is_nan() && mx[1].is_nan() && mx[2].is_nan());
        assert_eq!(mnv[1], 1); // NaN rows are VALID (sidecar true)
        assert_eq!(mnv[2], 1);
        assert_eq!(mn[3], 2.0);
        assert_eq!(mx[3], 3.0);
        // all-NaN window: valid NaN
        let (out, ov) = run_minmax(&[f64::NAN, f64::NAN], &[1, 1], 2, 2, false);
        assert!(out[1].is_nan() && ov[1] == 1);
        // a NaN counts for min_periods: window [NULL, NaN] has k=1
        let (_, ov) = run_minmax(&[1.0f64, f64::NAN], &[0, 1], 2, 1, false);
        assert_eq!(ov[1], 1);
        let (_, ov) = run_minmax(&[1.0f64, f64::NAN], &[0, 1], 2, 2, false);
        assert_eq!(ov[1], 0); // not enough observations, even with a NaN
    }

    #[test]
    fn minmax_signed_zero_inf_and_duplicates() {
        // total order: min prefers -0.0, max prefers +0.0, independent of order
        for order in [[0.0f64, -0.0], [-0.0f64, 0.0]] {
            let (mn, _) = run_minmax(&order, &[1, 1], 2, 2, false);
            let (mx, _) = run_minmax(&order, &[1, 1], 2, 2, true);
            assert!(mn[1] == 0.0 && mn[1].is_sign_negative());
            assert!(mx[1] == 0.0 && mx[1].is_sign_positive());
        }
        assert_minmax(&[f64::INFINITY, 1.0, f64::NEG_INFINITY], &[1, 1, 1], 2, 1);
        assert_minmax(&[2i64, 2, 2, 2], &[1, 1, 1, 1], 3, 1);
    }

    #[test]
    fn minmax_monotone_and_extremes() {
        let inc = [1i64, 2, 3, 4, 5];
        let dec = [5i64, 4, 3, 2, 1];
        for w in [1, 2, 5] {
            assert_minmax(&inc, &[1, 1, 1, 1, 1], w, 1);
            assert_minmax(&dec, &[1, 1, 1, 1, 1], w, 1);
        }
        assert_minmax(&[i64::MIN, 0, i64::MAX], &[1, 1, 1], 2, 1);
        assert_minmax(&[i32::MIN, 0, i32::MAX], &[1, 1, 1], 3, 1);
    }

    #[test]
    fn minmax_differential_1000_cases_seed_42() {
        let mut rng = Rng(42);
        let pool = [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 0.0, -0.0,
                    1.0, -1.0, 2.5, -2.5, 1e300, -1e300];
        for _ in 0..1000 {
            let n = 1 + rng.below(30) as usize;
            let w = 1 + rng.below(7) as usize;
            let mp = 1 + rng.below(w as u64) as usize;
            let valid: Vec<u8> = (0..n).map(|_| (rng.below(4) != 0) as u8).collect();
            let src: Vec<f64> = (0..n)
                .map(|_| pool[rng.below(pool.len() as u64) as usize])
                .collect();
            assert_minmax(&src, &valid, w, mp);
            let isrc: Vec<i64> = (0..n)
                .map(|_| rng.below(2_000_001) as i64 - 1_000_000)
                .collect();
            assert_minmax(&isrc, &valid, w, mp);
        }
    }

    // --- U256 --------------------------------------------------------------

    #[test]
    fn u256_checked_ops_and_conversion() {
        use u256::U256;
        let a = U256::from_u128(u128::MAX); // 2^128 - 1
        let one = U256::from_u128(1);
        let b = a.checked_add(one).unwrap(); // 2^128
        assert_eq!(b.0, [0, 0, 1, 0]);
        assert_eq!(b.checked_sub(one).unwrap(), a);
        assert!(one.checked_sub(U256::from_u128(2)).is_none());
        assert!(U256([u64::MAX; 4]).checked_add(one).is_none());
        // 2^128 * 2^32 = 2^160 -> limb 2 holds 2^32
        assert_eq!(b.checked_mul_u64(1u64 << 32).unwrap().0,
                   [0, 0, 1u64 << 32, 0]);
        // and * 2^32 again reaches 2^192 -> limb 3
        assert_eq!(b.checked_mul_u64(1u64 << 32).unwrap()
                    .checked_mul_u64(1u64 << 32).unwrap().0, [0, 0, 0, 1]);
        assert!(U256([0, 0, 0, 1u64 << 63]).checked_mul_u64(2).is_none());
        assert_eq!(U256::square_u128(3).to_f64(), 9.0);
        assert_eq!(U256::square_u128(1u128 << 64).0, [0, 0, 1, 0]);
        // correctly rounded conversion: ties to even
        assert_eq!(U256::from_u128((1u128 << 53) + 1).to_f64(), (1u64 << 53) as f64);
        assert_eq!(U256::from_u128((1u128 << 53) + 3).to_f64(), ((1u64 << 53) + 4) as f64);
        assert_eq!(U256([0, 0, 0, 1]).to_f64(), 2f64.powi(192));
        assert_eq!(U256::ZERO.to_f64(), 0.0);
    }

    // --- integer stddev ----------------------------------------------------

    fn run_sd(src: &[i64], valid: &[u8], w: usize, mp: usize)
        -> (Vec<f64>, Vec<u8>, i32, usize) {
        let n = src.len();
        let mut out = vec![0f64; n];
        let mut ov = vec![0u8; n];
        let mut row = 0usize;
        let rc = rolling_stddev(src, valid, spec(w, mp), &mut out, &mut ov, &mut row);
        (out, ov, rc, row)
    }

    fn ulp(x: f64) -> f64 {
        let a = x.abs();
        if a == 0.0 || !a.is_finite() {
            return f64::MIN_POSITIVE;
        }
        f64::from_bits(a.to_bits() + 1) - a
    }

    fn ulp_err(got: f64, exp: f64) -> f64 {
        if got == exp {
            return 0.0;
        }
        (got - exp).abs() / ulp(exp).max(ulp(got))
    }

    #[test]
    fn stddev_constant_single_and_zero_variance() {
        let (out, ov, rc, _) = run_sd(&[7, 7, 7, 7], &[1, 1, 1, 1], 3, 1);
        assert_eq!(rc, OK);
        assert!(out.iter().all(|&v| v == 0.0));
        assert_eq!(ov, vec![1, 1, 1, 1]);
        let (out, _, _, _) = run_sd(&[42], &[1], 1, 1);
        assert_eq!(out[0], 0.0);
        let (out, _, _, _) = run_sd(&[5, 5, 5], &[1, 0, 1], 2, 1);
        assert_eq!((out[1], out[2]), (0.0, 0.0));
    }

    #[test]
    fn stddev_known_values_and_extremes() {
        // [1,2,3], ddof=0: var 2/3
        let (out, _, _, _) = run_sd(&[1, 2, 3], &[1, 1, 1], 3, 3);
        assert!(ulp_err(out[2], (2.0f64 / 3.0).sqrt()) <= 1.0);
        // [MIN, MAX]: sd = (2^64-1)/2 -> correctly rounds to 2^63
        let (out, _, _, _) = run_sd(&[i64::MIN, i64::MAX], &[1, 1], 2, 2);
        assert_eq!(out[1], 2f64.powi(63));
        // symmetric pairs: sd = |a|
        for a in [1i64 << 40, 1 << 53, (1 << 53) + 1] {
            let (out, _, _, _) = run_sd(&[a, -a], &[1, 1], 2, 2);
            assert_eq!(out[1], (a as f64), "a={a}");
        }
        // alternating extremes, w=4: sd = 2^63 * sqrt(1 - 2^-128) -> 2^63
        let (out, _, _, _) = run_sd(
            &[i64::MIN, i64::MAX, i64::MIN, i64::MAX], &[1, 1, 1, 1], 4, 4);
        assert!(ulp_err(out[3], 2f64.powi(63)) <= 4.0, "{}", out[3]);
    }

    #[test]
    fn stddev_fast_and_exact_paths_agree() {
        let src = [3i64, -1, 4, 1, -5, 9, 2, 6];
        let mut a = vec![0f64; src.len()];
        let mut av = vec![0u8; src.len()];
        let mut b = vec![0f64; src.len()];
        let mut bv = vec![0u8; src.len()];
        let mut row = 0usize;
        assert!(g2_guard(&src, &[1; 8]));
        assert_eq!(rolling_stddev_fast(&src, &[1; 8], spec(3, 1), &mut a, &mut av), OK);
        assert_eq!(rolling_stddev_exact(&src, &[1; 8], spec(3, 1), &mut b, &mut bv, &mut row), OK);
        for i in 0..src.len() {
            assert!(ulp_err(b[i], a[i]) <= 2.0, "row {i}: {} vs {}", a[i], b[i]);
            assert_eq!(av[i], bv[i]);
        }
        // huge values force the exact path
        let huge = [i64::MIN, i64::MAX, 0, 1];
        assert!(!g2_guard(&huge, &[1; 4]));
        assert_eq!(rolling_stddev_exact(&huge, &[1; 4], spec(2, 1), &mut b, &mut bv, &mut row), OK);
        assert_eq!(b[1], 2f64.powi(63));
    }

    #[test]
    fn stddev_nulls_min_periods_and_edges() {
        let src = [1i64, 2, 3, 4];
        let valid = [1u8, 0, 1, 1];
        for mp in 1..=3 {
            let (out, ov, rc, _) = run_sd(&src, &valid, 3, mp);
            assert_eq!(rc, OK);
            for i in 0..src.len() {
                let obs: Vec<i64> = (0..src.len())
                    .filter(|&j| j <= i && j + 3 > i && valid[j] != 0)
                    .map(|j| src[j]).collect();
                assert_eq!(ov[i] == 1, obs.len() >= mp, "row {i} mp {mp}");
                if obs.len() >= mp {
                    let k = obs.len() as i128;
                    let s: i128 = obs.iter().map(|&v| v as i128).sum();
                    let q: i128 = obs.iter().map(|&v| (v as i128) * (v as i128)).sum();
                    let exp = (((k * q - s * s) as f64) / ((k * k) as f64)).sqrt();
                    assert!(ulp_err(out[i], exp) <= 2.0, "row {i}: {} vs {}", out[i], exp);
                }
            }
        }
        let (_, ov, _, _) = run_sd(&[1, 2, 3], &[0, 0, 0], 2, 1);
        assert!(ov.iter().all(|&v| v == 0));
        let (out, ov, _, _) = run_sd(&[], &[], 3, 1);
        assert_eq!((out.len(), ov.len()), (0, 0));
        let (out, _, _, _) = run_sd(&[5], &[1], 1, 1);
        assert_eq!(out[0], 0.0);
        let (_, ov, _, _) = run_sd(&[1, 2, 3], &[1, 1, 1], 10, 10);
        assert!(ov.iter().all(|&v| v == 0));
    }

    #[test]
    fn stddev_differential_1000_cases_seed_42() {
        let mut rng = Rng(42);
        for _ in 0..1000 {
            let n = 1 + rng.below(20) as usize;
            let w = 1 + rng.below(6) as usize;
            let mp = 1 + rng.below(w as u64) as usize;
            let valid: Vec<u8> = (0..n).map(|_| (rng.below(4) != 0) as u8).collect();
            let src: Vec<i64> = (0..n)
                .map(|_| rng.below(2001) as i64 - 1000)
                .collect();
            let (out, ov, rc, _) = run_sd(&src, &valid, w, mp);
            assert_eq!(rc, OK);
            for i in 0..n {
                let lo = (i + 1).saturating_sub(w);
                let obs: Vec<i64> = (lo..=i).filter(|&j| valid[j] != 0)
                    .map(|j| src[j]).collect();
                assert_eq!(ov[i] == 1, obs.len() >= mp, "row {i}");
                if obs.len() >= mp {
                    let k = obs.len() as i128;
                    let s: i128 = obs.iter().map(|&v| v as i128).sum();
                    let q: i128 = obs.iter().map(|&v| (v as i128) * (v as i128)).sum();
                    let exp = (((k * q - s * s) as f64) / ((k * k) as f64)).sqrt();
                    assert!(ulp_err(out[i], exp) <= 2.0,
                            "row {i}: got {} oracle {}", out[i], exp);
                }
            }
        }
    }
}
