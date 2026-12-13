// Copyright (c) 2026 NumFast
// SPDX-License-Identifier: AGPL-3.0-only
//! `compare` / `where` / `gather` / `reduce` atoms (IR relational ops).
//!
//! Mirrors the CPU driver's semantics for these ops:
//! - compare: elementwise IEEE/Ord comparison into a bool mask; the mask
//!   VALIDITY is AND of the operands (a NULL operand answers UNKNOWN), so
//!   `filter` keeps only TRUE rows.
//! - where: fused row-wise select. An invalid mask row takes the false
//!   branch (SQL 3VL); the output validity is the CHOSEN branch's validity.
//! - gather: positional take, indices are 0-based and out of range is an
//!   explicit BAD_RANGE, never a wrap.
//! - reduce: lane accumulation atoms; int sums wrap like NumPy's int64
//!   accumulation (documented), mean answers f64.
//!
//! Same no-alloc `core`-only discipline as the other kernels.

use crate::core::errors::{BAD_RANGE, OK};

/// Comparison op codes: the IR order `==, !=, <, <=, >, >=`.
pub const EQ: u32 = 0;
pub const NE: u32 = 1;
pub const LT: u32 = 2;
pub const LE: u32 = 3;
pub const GT: u32 = 4;
pub const GE: u32 = 5;

/// Reduce op codes for the float-output aggregations.
pub const R_MEAN: u32 = 0;
pub const R_MIN: u32 = 1;
pub const R_MAX: u32 = 2;

#[inline]
fn cmp_ok<T: PartialOrd>(a: T, b: T, op: u32) -> bool {
    match op {
        EQ => a == b,
        NE => a != b,
        LT => a < b,
        LE => a <= b,
        GT => a > b,
        GE => a >= b,
        _ => false,
    }
}

#[inline]
fn op_ok(op: u32) -> bool {
    op <= GE
}

/// `out[i] = a[i] op b[i]`, `out_valid[i] = va[i] & vb[i]`.
pub fn compare_array<T: PartialOrd + Copy>(
    a: &[T], b: &[T], va: &[u8], vb: &[u8], op: u32,
    out: &mut [u8], out_valid: &mut [u8],
) -> i32 {
    let n = a.len();
    if !op_ok(op) || b.len() != n || va.len() != n || vb.len() != n
        || out.len() < n || out_valid.len() < n {
        return BAD_RANGE;
    }
    for i in 0..n {
        out[i] = cmp_ok(a[i], b[i], op) as u8;
        out_valid[i] = va[i] & vb[i];
    }
    OK
}

/// `out[i] = a[i] op s`, `out_valid[i] = va[i]`.
pub fn compare_scalar<T: PartialOrd + Copy>(
    a: &[T], va: &[u8], s: T, op: u32, out: &mut [u8], out_valid: &mut [u8],
) -> i32 {
    let n = a.len();
    if !op_ok(op) || va.len() != n || out.len() < n || out_valid.len() < n {
        return BAD_RANGE;
    }
    for i in 0..n {
        out[i] = cmp_ok(a[i], s, op) as u8;
        out_valid[i] = va[i];
    }
    OK
}

/// Fused select: `mask` (data + validity) chooses `t` or `f` per row.
/// An invalid mask row takes `f`; output validity = the chosen branch's.
#[allow(clippy::too_many_arguments)]
pub fn where_select<T: Copy>(
    mask: &[u8], mv: &[u8], t: &[T], tv: &[u8], f: &[T], fv: &[u8],
    out: &mut [T], out_valid: &mut [u8],
) -> i32 {
    let n = mask.len();
    if mv.len() != n || t.len() != n || tv.len() != n || f.len() != n
        || fv.len() != n || out.len() < n || out_valid.len() < n {
        return BAD_RANGE;
    }
    for i in 0..n {
        let pick_t = mask[i] != 0 && mv[i] != 0;
        if pick_t {
            out[i] = t[i];
            out_valid[i] = tv[i];
        } else {
            out[i] = f[i];
            out_valid[i] = fv[i];
        }
    }
    OK
}

/// Positional take with int32 indices: out-of-range is BAD_RANGE.
pub fn gather_i32<T: Copy>(
    values: &[T], vv: &[u8], idx: &[i32], out: &mut [T], out_valid: &mut [u8],
) -> i32 {
    let n = idx.len();
    if vv.len() != values.len() || out.len() < n || out_valid.len() < n {
        return BAD_RANGE;
    }
    for i in 0..n {
        let j = idx[i];
        if j < 0 || j as usize >= values.len() {
            return BAD_RANGE;
        }
        out[i] = values[j as usize];
        out_valid[i] = vv[j as usize];
    }
    OK
}

// ---------------------------------------------------------------- reduce
//
// Int sums accumulate in i64 with WRAPPING addition - the documented NumPy
// int64 contract (the Python driver reduces through NumPy). skipna is the
// caller's validity choice: invalid rows are simply not in `valid`.

/// int32 sum -> i64 (wrapping, NumPy int64 accumulation).
pub fn reduce_sum_i32(values: &[i32], valid: &[u8]) -> i64 {
    let mut acc: i64 = 0;
    for (i, &v) in values.iter().enumerate() {
        if valid[i] != 0 {
            acc = acc.wrapping_add(v as i64);
        }
    }
    acc
}

/// int64 sum -> i64 (wrapping, NumPy int64 accumulation).
pub fn reduce_sum_i64(values: &[i64], valid: &[u8]) -> i64 {
    let mut acc: i64 = 0;
    for (i, &v) in values.iter().enumerate() {
        if valid[i] != 0 {
            acc = acc.wrapping_add(v);
        }
    }
    acc
}

/// Valid-observation count.
pub fn reduce_count(valid: &[u8]) -> i64 {
    valid.iter().filter(|&&v| v != 0).count() as i64
}

/// Exact widening of one lane into the f64 the CPU driver aggregates in.
pub trait ToF64 {
    fn to_f64(self) -> f64;
}
impl ToF64 for i32 { fn to_f64(self) -> f64 { self as f64 } }
impl ToF64 for i64 { fn to_f64(self) -> f64 { self as f64 } }
impl ToF64 for f32 { fn to_f64(self) -> f64 { self as f64 } }
impl ToF64 for f64 { fn to_f64(self) -> f64 { self } }

/// Mean over valid, non-NaN rows (`np.nanmean`); NaN when none.
pub fn reduce_mean<T: Copy + ToF64>(values: &[T], valid: &[u8]) -> f64 {
    let mut s = 0.0f64;
    let mut k = 0u64;
    for (i, &v) in values.iter().enumerate() {
        if valid[i] == 0 {
            continue;
        }
        let x = v.to_f64();
        if x.is_nan() {
            continue;
        }
        s += x;
        k += 1;
    }
    if k == 0 { f64::NAN } else { s / k as f64 }
}

/// Float sum over valid, non-NaN rows (`np.nansum(dtype=float64)`).
/// f32 inputs widen to f64 exactly like the CPU driver's `dtype=np.float64`.
pub fn reduce_sum_f32(values: &[f32], valid: &[u8]) -> f64 {
    let mut s = 0.0f64;
    for (i, &v) in values.iter().enumerate() {
        if valid[i] != 0 && !v.is_nan() {
            s += v as f64;
        }
    }
    s
}

/// f64 sum over valid, non-NaN rows (`np.nansum`).
pub fn reduce_sum_f64(values: &[f64], valid: &[u8]) -> f64 {
    let mut s = 0.0f64;
    for (i, &v) in values.iter().enumerate() {
        if valid[i] != 0 && !v.is_nan() {
            s += v;
        }
    }
    s
}

/// Valid, non-NaN observation count (`np.count_nonzero(~isnan)` after the
/// NULL mask): the `count` aggregate of a float lane.
pub fn reduce_count_f32(values: &[f32], valid: &[u8]) -> i64 {
    values.iter().enumerate()
        .filter(|(i, v)| valid[*i] != 0 && !v.is_nan())
        .count() as i64
}

/// Same as [`reduce_count_f32`] for f64.
pub fn reduce_count_f64(values: &[f64], valid: &[u8]) -> i64 {
    values.iter().enumerate()
        .filter(|(i, v)| valid[*i] != 0 && !v.is_nan())
        .count() as i64
}

/// int min/max over valid rows (None = no valid observation).
pub fn reduce_min_max<T: PartialOrd + Copy>(
    values: &[T], valid: &[u8], op: u32,
) -> Option<T> {
    let mut best: Option<T> = None;
    for (i, &v) in values.iter().enumerate() {
        if valid[i] == 0 {
            continue;
        }
        best = Some(match best {
            None => v,
            Some(b) => if op == R_MAX {
                if v > b { v } else { b }
            } else if v < b { v } else { b },
        });
    }
    best
}

/// float min/max with `np.nanmin`/`np.nanmax` semantics: NaN observations are
/// ignored, and NaN is the answer only when no valid non-NaN observation is
/// left. `-0.0`/`0.0` compare equal and the first seen is kept, like NumPy's
/// reduction order.
pub fn reduce_min_max_f64(values: &[f64], valid: &[u8], op: u32) -> f64 {
    let mut best: Option<f64> = None;
    for (i, &v) in values.iter().enumerate() {
        if valid[i] == 0 || v.is_nan() {
            continue;
        }
        best = Some(match best {
            None => v,
            // Equal values tie-break on signed zero exactly like
            // np.nanmin/np.nanmax: min prefers -0.0, max prefers +0.0.
            Some(b) => if op == R_MAX {
                if v > b || (v == b && v.is_sign_positive() && b.is_sign_negative()) { v } else { b }
            } else if v < b || (v == b && v.is_sign_negative() && b.is_sign_positive()) { v } else { b },
        });
    }
    best.unwrap_or(f64::NAN)
}

/// f32 min/max, same `np.nanmin`/`np.nanmax` semantics as the f64 lane.
pub fn reduce_min_max_f32(values: &[f32], valid: &[u8], op: u32) -> f32 {
    let mut best: Option<f32> = None;
    for (i, &v) in values.iter().enumerate() {
        if valid[i] == 0 || v.is_nan() {
            continue;
        }
        best = Some(match best {
            None => v,
            Some(b) => if op == R_MAX {
                if v > b || (v == b && v.is_sign_positive() && b.is_sign_negative()) { v } else { b }
            } else if v < b || (v == b && v.is_sign_negative() && b.is_sign_positive()) { v } else { b },
        });
    }
    best.unwrap_or(f32::NAN)
}

/// Variance (`std = false`) or standard deviation (`std = true`) over valid,
/// non-NaN rows, two-pass in f64 - the CPU driver's
/// `np.nanvar(a.astype(np.float64), ddof=ddof)` / `np.nanstd`. NaN when fewer
/// than `ddof + 1` observations (NumPy warns and answers NaN).
pub fn reduce_var<T: Copy + ToF64>(
    values: &[T], valid: &[u8], ddof: u32, std: bool,
) -> f64 {
    let mut s = 0.0f64;
    let mut k = 0u64;
    for (i, &v) in values.iter().enumerate() {
        if valid[i] == 0 {
            continue;
        }
        let x = v.to_f64();
        if x.is_nan() {
            continue;
        }
        s += x;
        k += 1;
    }
    if k == 0 || k <= u64::from(ddof) {
        return f64::NAN;
    }
    let mean = s / k as f64;
    let mut ss = 0.0f64;
    for (i, &v) in values.iter().enumerate() {
        if valid[i] == 0 {
            continue;
        }
        let x = v.to_f64();
        if x.is_nan() {
            continue;
        }
        let d = x - mean;
        ss += d * d;
    }
    let var = ss / (k - u64::from(ddof)) as f64;
    if std { var.sqrt() } else { var }
}

// ------------------------------------------------------- executor glue
//
// Small atoms the executor needs so that no per-row logic lives in
// TypeScript. They follow the CPU driver's exact rules.

/// `out[i] = valid[i] ? values[i] : 0` - the 0-fill cumsum/shift apply before
/// scanning an invalid row (`_cumsum_ref`: invalid rows contribute 0).
pub fn zero_invalid<T: Copy + Default>(values: &[T], valid: &[u8], out: &mut [T]) {
    for i in 0..values.len() {
        out[i] = if valid[i] != 0 { values[i] } else { T::default() };
    }
}

/// Kleene 3-valued validity of `mask and/or`, exactly the CPU driver's
/// `_kleene_mask_valid`:
/// - AND: `(Va & ~a) | (Vb & ~b) | (Va & Vb)`
/// - OR:  `(Va &  a) | (Vb &  b) | (Va & Vb)`
pub fn kleene_valid(
    a: &[u8], va: &[u8], b: &[u8], vb: &[u8], and: bool, out: &mut [u8],
) {
    for i in 0..a.len() {
        let av = va[i] != 0;
        let bv = vb[i] != 0;
        let known = if and {
            (av && a[i] == 0) || (bv && b[i] == 0) || (av && bv)
        } else {
            (av && a[i] != 0) || (bv && b[i] != 0) || (av && bv)
        };
        out[i] = known as u8;
    }
}

/// Elementwise `np.rint` (ties to even) on f64. The CPU driver rounds a float
/// map result back to an integer lane with `np.rint` before `astype`; a mixed
/// int/float operand therefore needs the rounding as its own step.
pub fn round_f64(values: &[f64], out: &mut [f64]) {
    for i in 0..values.len() {
        out[i] = values[i].round_ties_even();
    }
}

/// 1 when every validity byte is non-zero: the CPU driver leaves NO sidecar in
/// that case, and the TS driver uses this to do the same without a JS scan.
pub fn all_valid(valid: &[u8]) -> bool {
    valid.iter().all(|&v| v != 0)
}
