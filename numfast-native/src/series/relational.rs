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
fn op_ok(op: u32) -> bool {
    op <= GE
}

/// One comparison loop with the op already specialized away and the validity
/// output optional (a NULL `out_valid` at the FFI skips the whole write).
#[inline]
fn cmp_run<T: PartialOrd + Copy, F: Fn(T, T) -> bool>(
    a: &[T], b: &[T], va: &[u8], vb: &[u8], out: &mut [u8],
    out_valid: Option<&mut [u8]>, f: F,
) {
    let n = a.len();
    match out_valid {
        Some(ov) => {
            for i in 0..n {
                out[i] = f(a[i], b[i]) as u8;
                ov[i] = va[i] & vb[i];
            }
        }
        None => {
            for i in 0..n {
                out[i] = f(a[i], b[i]) as u8;
            }
        }
    }
}

/// `out[i] = a[i] op b[i]`, `out_valid[i] = va[i] & vb[i]` when requested.
pub fn compare_array<T: PartialOrd + Copy>(
    a: &[T], b: &[T], va: &[u8], vb: &[u8], op: u32,
    out: &mut [u8], out_valid: Option<&mut [u8]>,
) -> i32 {
    let n = a.len();
    if !op_ok(op) || b.len() != n || va.len() != n || vb.len() != n
        || out.len() < n || out_valid.as_ref().map_or(false, |ov| ov.len() < n) {
        return BAD_RANGE;
    }
    match op {
        EQ => cmp_run(a, b, va, vb, out, out_valid, |x, y| x == y),
        NE => cmp_run(a, b, va, vb, out, out_valid, |x, y| x != y),
        LT => cmp_run(a, b, va, vb, out, out_valid, |x, y| x < y),
        LE => cmp_run(a, b, va, vb, out, out_valid, |x, y| x <= y),
        GT => cmp_run(a, b, va, vb, out, out_valid, |x, y| x > y),
        _ => cmp_run(a, b, va, vb, out, out_valid, |x, y| x >= y),
    }
    OK
}

/// `out[i] = a[i] op s`, `out_valid[i] = va[i]` when requested.
pub fn compare_scalar<T: PartialOrd + Copy>(
    a: &[T], va: &[u8], s: T, op: u32, out: &mut [u8],
    out_valid: Option<&mut [u8]>,
) -> i32 {
    let n = a.len();
    if !op_ok(op) || va.len() != n || out.len() < n
        || out_valid.as_ref().map_or(false, |ov| ov.len() < n) {
        return BAD_RANGE;
    }
    #[inline]
    fn run<T: PartialOrd + Copy, F: Fn(T, T) -> bool>(
        a: &[T], va: &[u8], s: T, out: &mut [u8], out_valid: Option<&mut [u8]>, f: F,
    ) {
        match out_valid {
            Some(ov) => {
                for i in 0..a.len() {
                    out[i] = f(a[i], s) as u8;
                    ov[i] = va[i];
                }
            }
            None => {
                for i in 0..a.len() {
                    out[i] = f(a[i], s) as u8;
                }
            }
        }
    }
    match op {
        EQ => run(a, va, s, out, out_valid, |x, y| x == y),
        NE => run(a, va, s, out, out_valid, |x, y| x != y),
        LT => run(a, va, s, out, out_valid, |x, y| x < y),
        LE => run(a, va, s, out, out_valid, |x, y| x <= y),
        GT => run(a, va, s, out, out_valid, |x, y| x > y),
        _ => run(a, va, s, out, out_valid, |x, y| x >= y),
    }
    OK
}

/// Branchless `cond ? t : f` per lane: the compiler cannot turn every
/// generic `if` into a select, so each shipped lane spells out the mask
/// select (and stays vectorizable).
pub trait Pick: Copy {
    fn pick(cond: bool, t: Self, f: Self) -> Self;
}

macro_rules! pick_int {
    ($ty:ty) => {
        impl Pick for $ty {
            #[inline]
            fn pick(c: bool, t: Self, f: Self) -> Self {
                // 0 or all-ones mask, then bit-select.
                f ^ ((c as $ty).wrapping_neg() & (t ^ f))
            }
        }
    };
}
pick_int!(u8);
pick_int!(i32);
pick_int!(i64);

macro_rules! pick_float {
    ($ty:ty, $bits:ty) => {
        impl Pick for $ty {
            #[inline]
            fn pick(c: bool, t: Self, f: Self) -> Self {
                Self::from_bits(f.to_bits() ^ ((c as $bits).wrapping_neg()
                    & (t.to_bits() ^ f.to_bits())))
            }
        }
    };
}
pick_float!(f32, u32);
pick_float!(f64, u64);

/// Fused select: `mask` (data + validity) chooses `t` or `f` per row.
/// An invalid mask row takes `f`; output validity (when requested) is the
/// chosen branch's, written branchlessly.
#[allow(clippy::too_many_arguments)]
pub fn where_select<T: Pick>(
    mask: &[u8], mv: &[u8], t: &[T], tv: &[u8], f: &[T], fv: &[u8],
    out: &mut [T], out_valid: Option<&mut [u8]>,
) -> i32 {
    let n = mask.len();
    if mv.len() != n || t.len() != n || tv.len() != n || f.len() != n
        || fv.len() != n || out.len() < n
        || out_valid.as_ref().map_or(false, |ov| ov.len() < n) {
        return BAD_RANGE;
    }
    match out_valid {
        Some(ov) => {
            for i in 0..n {
                let pick = (mask[i] != 0) & (mv[i] != 0);
                out[i] = T::pick(pick, t[i], f[i]);
                ov[i] = fv[i] ^ ((pick as u8) & (tv[i] ^ fv[i]));
            }
        }
        None => {
            for i in 0..n {
                let pick = (mask[i] != 0) & (mv[i] != 0);
                out[i] = T::pick(pick, t[i], f[i]);
            }
        }
    }
    OK
}

/// In-place fused select: `io` is BOTH the true branch and the output.
///
/// The row is read from `io` before it is written, so the result is exactly
/// what [`where_select`] answers when `t` and `out` are the same buffer --
/// but expressed with ONE `&mut [T]` instead of an overlapping `&[T]` and
/// `&mut [T]`, which would be aliasing UB in Rust. Used by the `nf_where_*`
/// FFI when the caller passes `t == out` (the Python `_emit` path masks a
/// gathered payload in place).
#[allow(clippy::too_many_arguments)]
pub fn where_select_inplace<T: Pick>(
    mask: &[u8], mv: &[u8], io: &mut [T], tv: &[u8], f: &[T], fv: &[u8],
    out_valid: Option<&mut [u8]>,
) -> i32 {
    let n = mask.len();
    if mv.len() != n || io.len() < n || tv.len() != n || f.len() != n
        || fv.len() != n || out_valid.as_ref().map_or(false, |ov| ov.len() < n) {
        return BAD_RANGE;
    }
    match out_valid {
        Some(ov) => {
            for i in 0..n {
                let pick = (mask[i] != 0) & (mv[i] != 0);
                let cur = io[i];
                io[i] = T::pick(pick, cur, f[i]);
                ov[i] = fv[i] ^ ((pick as u8) & (tv[i] ^ fv[i]));
            }
        }
        None => {
            for i in 0..n {
                let pick = (mask[i] != 0) & (mv[i] != 0);
                let cur = io[i];
                io[i] = T::pick(pick, cur, f[i]);
            }
        }
    }
    OK
}

/// Positional take with int32 indices: out-of-range is BAD_RANGE.
pub fn gather_i32<T: Copy + Send + Sync>(
    values: &[T], vv: &[u8], idx: &[i32], out: &mut [T], out_valid: &mut [u8],
) -> i32 {
    let n = idx.len();
    if vv.len() != values.len() || out.len() < n || out_valid.len() < n {
        return BAD_RANGE;
    }
    let nv = values.len();
    let threads = std::thread::available_parallelism()
        .map(|p| p.get())
        .unwrap_or(1)
        .min(16)
        .min(n / 131_072);
    if threads >= 2 {
        #[derive(Copy, Clone)]
        struct SendPtr<P>(*mut P);
        unsafe impl<P> Send for SendPtr<P> {}
        unsafe impl<P> Sync for SendPtr<P> {}
        impl<P: Copy> SendPtr<P> {
            #[inline]
            unsafe fn write(&self, i: usize, v: P) {
                unsafe { self.0.add(i).write(v); }
            }
        }
        let chunk = (n + threads - 1) / threads;
        let out_ptr = SendPtr(out.as_mut_ptr());
        let valid_ptr = SendPtr(out_valid.as_mut_ptr());
        let oks: Vec<bool> = std::thread::scope(|s| {
            let handles: Vec<_> = (0..threads)
                .filter_map(|t| {
                    let st = t * chunk;
                    let en = (st + chunk).min(n);
                    if st >= en {
                        return None;
                    }
                    let ow = out_ptr;
                    let vw = valid_ptr;
                    Some(s.spawn(move || {
                        for i in st..en {
                            let j = idx[i];
                            if j < 0 || j as usize >= nv {
                                return false;
                            }
                            let j = j as usize;
                            // SAFETY: chunks are disjoint and in bounds.
                            unsafe {
                                ow.write(i, values[j]);
                                vw.write(i, vv[j]);
                            }
                        }
                        true
                    }))
                })
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().unwrap_or(false))
                .collect()
        });
        return if oks.into_iter().all(|x| x) { OK } else { BAD_RANGE };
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
//
// S9 structure: one word-wise scan of the validity sidecar chooses between
// the unmasked and the masked loop, and both run with eight independent
// accumulators and no per-row branches (a bit-mask or a combined predicate).
// Float sums let NaN poison one accumulator and check once at the end, so the
// hot loop carries no NaN test; a poisoned pass redoes it NaN-aware. Float
// min/max use a plain IEEE compare (NaN never wins, exactly np.nanmin) and
// hand the edges - all-NaN, all at the init extreme, the +0.0/-0.0 tie - to
// the exact scalar loop.

/// True when no byte of `v` is zero (sidecar contract: `!= 0` is valid).
/// Word-wise, 8 bytes per test: one pass over the mask, not over the values.
#[inline]
fn valid_all(v: &[u8]) -> bool {
    const ONES: u64 = 0x0101_0101_0101_0101;
    const HIGH: u64 = 0x8080_8080_8080_8080;
    let mut c = v.chunks_exact(8);
    for w in &mut c {
        // A zero byte exists iff (x - 0x01..) & !x & 0x80.. is nonzero.
        let x = u64::from_ne_bytes(w.try_into().unwrap());
        if (x.wrapping_sub(ONES) & !x & HIGH) != 0 {
            return false;
        }
    }
    c.remainder().iter().all(|&b| b != 0)
}

/// int sum -> i64 over a fully valid slice (8 wrapping accumulators;
/// wrapping addition is associative, so the split is exact).
#[inline]
fn sum_wrapping<T: Copy + Into<i64>>(x: &[T]) -> i64 {
    let mut a = [0i64; 8];
    let mut it = x.chunks_exact(8);
    for c in &mut it {
        for j in 0..8 {
            a[j] = a[j].wrapping_add(c[j].into());
        }
    }
    let mut s = 0i64;
    for v in a {
        s = s.wrapping_add(v);
    }
    for &v in it.remainder() {
        s = s.wrapping_add(v.into());
    }
    s
}

/// int sum -> i64 with the validity mask folded in branch-free: an invalid
/// row contributes `v & 0`, a valid row `v & -1`.
#[inline]
fn sum_wrapping_masked<T: Copy + Into<i64>>(x: &[T], valid: &[u8]) -> i64 {
    let mut a = [0i64; 8];
    let mut xi = x.chunks_exact(8);
    let mut vi = valid.chunks_exact(8);
    for (c, vc) in (&mut xi).zip(&mut vi) {
        for j in 0..8 {
            let m = 0i64.wrapping_sub((vc[j] != 0) as i64);
            a[j] = a[j].wrapping_add(c[j].into() & m);
        }
    }
    let mut s = 0i64;
    for v in a {
        s = s.wrapping_add(v);
    }
    for (&v, &vb) in xi.remainder().iter().zip(vi.remainder()) {
        if vb != 0 {
            s = s.wrapping_add(v.into());
        }
    }
    s
}

/// int32 sum -> i64 (wrapping, NumPy int64 accumulation).
pub fn reduce_sum_i32(values: &[i32], valid: &[u8]) -> i64 {
    if valid_all(valid) {
        sum_wrapping(values)
    } else {
        sum_wrapping_masked(values, valid)
    }
}

/// int64 sum -> i64 (wrapping, NumPy int64 accumulation).
pub fn reduce_sum_i64(values: &[i64], valid: &[u8]) -> i64 {
    if valid_all(valid) {
        sum_wrapping(values)
    } else {
        sum_wrapping_masked(values, valid)
    }
}

/// Valid-observation count.
pub fn reduce_count(valid: &[u8]) -> i64 {
    if valid_all(valid) {
        return valid.len() as i64;
    }
    // Byte compare into 0/1: LLVM turns this into a vectorized reduction.
    valid.iter().map(|&v| (v != 0) as i64).sum()
}

/// Exact widening of one lane into the f64 the CPU driver aggregates in.
pub trait ToF64 {
    fn to_f64(self) -> f64;
}
impl ToF64 for i32 { fn to_f64(self) -> f64 { self as f64 } }
impl ToF64 for i64 { fn to_f64(self) -> f64 { self as f64 } }
impl ToF64 for f32 { fn to_f64(self) -> f64 { self as f64 } }
impl ToF64 for f64 { fn to_f64(self) -> f64 { self } }

/// 8-accumulator float sum with the validity mask folded in branch-free.
/// NaN is NOT tested per row: it poisons one accumulator, and the single
/// end check hands the pass to [`nan_sum_count`]. The hot loop stays a
/// load, a bit-mask and an add.
#[inline]
fn fast_sum_count<T: Copy + ToF64>(x: &[T], valid: &[u8]) -> Option<(f64, u64)> {
    let mut a = [0.0f64; 8];
    let mut s = 0.0f64;
    if valid_all(valid) {
        let mut it = x.chunks_exact(8);
        for c in &mut it {
            for j in 0..8 {
                a[j] += c[j].to_f64();
            }
        }
        for v in a {
            s += v;
        }
        for &v in it.remainder() {
            s += v.to_f64();
        }
        if s.is_nan() {
            return None;
        }
        return Some((s, x.len() as u64));
    }
    let mut k = 0u64;
    let mut xi = x.chunks_exact(8);
    let mut vi = valid.chunks_exact(8);
    for (c, vc) in (&mut xi).zip(&mut vi) {
        for j in 0..8 {
            // Mask the value BITS instead of selecting: an invalid row becomes
            // +0.0, the additive identity, with no branch and no float cmov.
            let m = 0u64.wrapping_sub((vc[j] != 0) as u64);
            a[j] += f64::from_bits(c[j].to_f64().to_bits() & m);
            k += (vc[j] != 0) as u64;
        }
    }
    for v in a {
        s += v;
    }
    for (&v, &vb) in xi.remainder().iter().zip(vi.remainder()) {
        if vb != 0 {
            s += v.to_f64();
            k += 1;
        }
    }
    if s.is_nan() { None } else { Some((s, k)) }
}

/// NaN-aware branchless pass (8 accumulators): the fallback when the poison
/// check found a NaN. Validity and NaN are both selects, never branches.
#[inline]
fn nan_sum_count<T: Copy + ToF64>(x: &[T], valid: &[u8]) -> (f64, u64) {
    let mut a = [0.0f64; 8];
    let mut k = 0u64;
    let mut xi = x.chunks_exact(8);
    let mut vi = valid.chunks_exact(8);
    for (c, vc) in (&mut xi).zip(&mut vi) {
        for j in 0..8 {
            let v = c[j].to_f64();
            // Same bit-mask idea as the fast lane, with the NaN test added:
            // a skipped row becomes +0.0 instead of branching.
            let ok = vc[j] != 0 && !v.is_nan();
            let m = 0u64.wrapping_sub(ok as u64);
            a[j] += f64::from_bits(v.to_bits() & m);
            k += ok as u64;
        }
    }
    let mut s = 0.0f64;
    for v in a {
        s += v;
    }
    for (&v, &vb) in xi.remainder().iter().zip(vi.remainder()) {
        let v = v.to_f64();
        if vb != 0 && !v.is_nan() {
            s += v;
            k += 1;
        }
    }
    (s, k)
}

/// Mean over valid, non-NaN rows (`np.nanmean`); NaN when none.
pub fn reduce_mean<T: Copy + ToF64>(values: &[T], valid: &[u8]) -> f64 {
    let (s, k) = match fast_sum_count(values, valid) {
        Some(r) => r,
        None => nan_sum_count(values, valid),
    };
    if k == 0 { f64::NAN } else { s / k as f64 }
}

/// Float sum over valid, non-NaN rows (`np.nansum(dtype=float64)`).
/// f32 inputs widen to f64 exactly like the CPU driver's `dtype=np.float64`.
pub fn reduce_sum_f32(values: &[f32], valid: &[u8]) -> f64 {
    match fast_sum_count(values, valid) {
        Some((s, _)) => s,
        None => nan_sum_count(values, valid).0,
    }
}

/// f64 sum over valid, non-NaN rows (`np.nansum`).
pub fn reduce_sum_f64(values: &[f64], valid: &[u8]) -> f64 {
    match fast_sum_count(values, valid) {
        Some((s, _)) => s,
        None => nan_sum_count(values, valid).0,
    }
}

/// Count of valid, non-NaN observations: one vectorizable compare pass.
#[inline]
fn count_observations<T: Copy + ToF64>(x: &[T], valid: &[u8]) -> u64 {
    let mut k = 0u64;
    if valid_all(valid) {
        for &v in x {
            k += (!v.to_f64().is_nan()) as u64;
        }
        return k;
    }
    for (i, &v) in x.iter().enumerate() {
        k += (valid[i] != 0 && !v.to_f64().is_nan()) as u64;
    }
    k
}

/// Valid, non-NaN observation count (`np.count_nonzero(~isnan)` after the
/// NULL mask): the `count` aggregate of a float lane.
pub fn reduce_count_f32(values: &[f32], valid: &[u8]) -> i64 {
    count_observations(values, valid) as i64
}

/// Same as [`reduce_count_f32`] for f64.
pub fn reduce_count_f64(values: &[f64], valid: &[u8]) -> i64 {
    count_observations(values, valid) as i64
}

/// Integer lane for min/max: the two extremes are the identity sentinels of
/// the masked loop.
pub trait IntMinMax: Copy + Ord {
    const MIN: Self;
    const MAX: Self;
}
impl IntMinMax for i32 {
    const MIN: Self = i32::MIN;
    const MAX: Self = i32::MAX;
}
impl IntMinMax for i64 {
    const MIN: Self = i64::MIN;
    const MAX: Self = i64::MAX;
}

/// int min/max over valid rows (None = no valid observation).
pub fn reduce_min_max<T: IntMinMax>(
    values: &[T], valid: &[u8], op: u32,
) -> Option<T> {
    if op == R_MAX {
        minmax_int_lane::<T, true>(values, valid)
    } else {
        minmax_int_lane::<T, false>(values, valid)
    }
}

/// One int min/max pass with the op a const generic (the compare is the only
/// per-row work). The update branch is predictable: a running extreme changes
/// O(log n) times on unsorted data and is always/never taken on sorted data.
#[inline]
fn minmax_int_lane<T: IntMinMax, const MAX: bool>(x: &[T], valid: &[u8]) -> Option<T> {
    if x.is_empty() {
        return None;
    }
    let init = if MAX { T::MIN } else { T::MAX };
    let mut a = [init; 8];
    if valid_all(valid) {
        let mut it = x.chunks_exact(8);
        for c in &mut it {
            for j in 0..8 {
                if MAX {
                    if c[j] > a[j] { a[j] = c[j]; }
                } else if c[j] < a[j] {
                    a[j] = c[j];
                }
            }
        }
        let mut best = init;
        for v in a {
            best = if MAX { best.max(v) } else { best.min(v) };
        }
        for &v in it.remainder() {
            best = if MAX { best.max(v) } else { best.min(v) };
        }
        return Some(best);
    }
    let mut f = [false; 8];
    let mut xi = x.chunks_exact(8);
    let mut vi = valid.chunks_exact(8);
    for (c, vc) in (&mut xi).zip(&mut vi) {
        for j in 0..8 {
            // One combined predicate (& not &&) keeps a single branch, and
            // that branch is predictable: the running extreme changes rarely.
            let ok = vc[j] != 0;
            if MAX {
                if ok & (c[j] > a[j]) { a[j] = c[j]; }
            } else if ok & (c[j] < a[j]) {
                a[j] = c[j];
            }
            f[j] |= ok;
        }
    }
    let mut best = init;
    let mut found = false;
    for j in 0..8 {
        best = if MAX { best.max(a[j]) } else { best.min(a[j]) };
        found |= f[j];
    }
    for (&v, &vb) in xi.remainder().iter().zip(vi.remainder()) {
        if vb != 0 {
            if MAX {
                if v > best { best = v; }
            } else if v < best {
                best = v;
            }
            found = true;
        }
    }
    if found { Some(best) } else { None }
}

macro_rules! minmax_float_lanes {
    ($fast:ident, $exact:ident, $ty:ty) => {
        /// One float min/max pass: plain IEEE compare with 8 accumulators.
        /// NaN never wins a compare, which is exactly np.nanmin/np.nanmax,
        /// so the hot loop carries no NaN test at all. None sends the caller
        /// to the exact scalar path for the edges this cannot represent:
        /// empty, all-NaN and every value at the init extreme.
        #[inline]
        fn $fast<const MAX: bool>(x: &[$ty], valid: &[u8]) -> Option<$ty> {
            let init = if MAX { <$ty>::NEG_INFINITY } else { <$ty>::INFINITY };
            let mut a = [init; 8];
            let mut best = init;
            if valid_all(valid) {
                let mut it = x.chunks_exact(8);
                for c in &mut it {
                    for j in 0..8 {
                        if MAX {
                            if c[j] > a[j] { a[j] = c[j]; }
                        } else if c[j] < a[j] {
                            a[j] = c[j];
                        }
                    }
                }
                for v in a {
                    best = if MAX { best.max(v) } else { best.min(v) };
                }
                for &v in it.remainder() {
                    if MAX {
                        if v > best { best = v; }
                    } else if v < best {
                        best = v;
                    }
                }
            } else {
                let mut xi = x.chunks_exact(8);
                let mut vi = valid.chunks_exact(8);
                for (c, vc) in (&mut xi).zip(&mut vi) {
                    for j in 0..8 {
                        // One combined predicate: the validity test costs a
                        // setcc, not an unpredictable branch, and the single
                        // remaining branch is the rarely-taken extreme update.
                        let ok = vc[j] != 0;
                        if MAX {
                            if ok & (c[j] > a[j]) { a[j] = c[j]; }
                        } else if ok & (c[j] < a[j]) {
                            a[j] = c[j];
                        }
                    }
                }
                for v in a {
                    best = if MAX { best.max(v) } else { best.min(v) };
                }
                for (&v, &vb) in xi.remainder().iter().zip(vi.remainder()) {
                    let v = if vb != 0 { v } else { init };
                    if MAX {
                        if v > best { best = v; }
                    } else if v < best {
                        best = v;
                    }
                }
            }
            // No observation beat the identity: empty, all-NaN, or every
            // value at the init extreme. The exact path separates them.
            // The is_nan arm is a guard for a future NaN-propagating loop.
            if best == init || best.is_nan() {
                return None;
            }
            if best == 0.0 {
                // +0.0 and -0.0 compare equal; resolve the tie exactly like
                // the scalar path (min keeps -0.0, max keeps +0.0) with an
                // early-exit scan instead of slowing every row.
                let want_neg = !MAX;
                for (i, &v) in x.iter().enumerate() {
                    if valid[i] != 0 && v == 0.0 && v.is_sign_negative() == want_neg {
                        best = if want_neg { -0.0 } else { 0.0 };
                        break;
                    }
                }
            }
            Some(best)
        }

        /// The pre-S9 scalar loop: per-row validity/NaN branches and the
        /// signed-zero tie-break. It owns every edge the fast path declines.
        fn $exact(x: &[$ty], valid: &[u8], max: bool) -> $ty {
            let mut best: Option<$ty> = None;
            for (i, &v) in x.iter().enumerate() {
                if valid[i] == 0 || v.is_nan() {
                    continue;
                }
                best = Some(match best {
                    None => v,
                    Some(b) => if max {
                        if v > b || (v == b && v.is_sign_positive() && b.is_sign_negative()) { v } else { b }
                    } else if v < b || (v == b && v.is_sign_negative() && b.is_sign_positive()) { v } else { b },
                });
            }
            best.unwrap_or(<$ty>::NAN)
        }
    };
}
minmax_float_lanes!(minmax_f64_fast, minmax_f64_exact, f64);
minmax_float_lanes!(minmax_f32_fast, minmax_f32_exact, f32);

/// float min/max with `np.nanmin`/`np.nanmax` semantics: NaN observations are
/// ignored, and NaN is the answer only when no valid non-NaN observation is
/// left. `-0.0`/`0.0` order like the scalar path: min keeps -0.0, max +0.0.
pub fn reduce_min_max_f64(values: &[f64], valid: &[u8], op: u32) -> f64 {
    let fast = if op == R_MAX {
        minmax_f64_fast::<true>(values, valid)
    } else {
        minmax_f64_fast::<false>(values, valid)
    };
    fast.unwrap_or_else(|| minmax_f64_exact(values, valid, op == R_MAX))
}

/// f32 min/max, same `np.nanmin`/`np.nanmax` semantics as the f64 lane.
pub fn reduce_min_max_f32(values: &[f32], valid: &[u8], op: u32) -> f32 {
    let fast = if op == R_MAX {
        minmax_f32_fast::<true>(values, valid)
    } else {
        minmax_f32_fast::<false>(values, valid)
    };
    fast.unwrap_or_else(|| minmax_f32_exact(values, valid, op == R_MAX))
}

/// Sum of squared deviations from `mean`, 8 accumulators, validity folded in
/// branch-free. NaN is not tested per row: it poisons an accumulator and the
/// single end check sends the caller to the exact path.
#[inline]
fn fast_ss<T: Copy + ToF64>(x: &[T], valid: &[u8], mean: f64) -> Option<f64> {
    let mut a = [0.0f64; 8];
    let mut s = 0.0f64;
    if valid_all(valid) {
        let mut it = x.chunks_exact(8);
        for c in &mut it {
            for j in 0..8 {
                let d = c[j].to_f64() - mean;
                a[j] += d * d;
            }
        }
        for v in a {
            s += v;
        }
        for &v in it.remainder() {
            let d = v.to_f64() - mean;
            s += d * d;
        }
    } else {
        let mut xi = x.chunks_exact(8);
        let mut vi = valid.chunks_exact(8);
        for (c, vc) in (&mut xi).zip(&mut vi) {
            for j in 0..8 {
                let m = 0u64.wrapping_sub((vc[j] != 0) as u64);
                let d = f64::from_bits((c[j].to_f64() - mean).to_bits() & m);
                a[j] += d * d;
            }
        }
        for v in a {
            s += v;
        }
        for (&v, &vb) in xi.remainder().iter().zip(vi.remainder()) {
            if vb != 0 {
                let d = v.to_f64() - mean;
                s += d * d;
            }
        }
    }
    if s.is_nan() { None } else { Some(s) }
}

/// Exact two-pass variance: the pre-S9 scalar loops.
fn exact_var<T: Copy + ToF64>(x: &[T], valid: &[u8], ddof: u32, std: bool) -> f64 {
    let (mut s, mut k) = (0.0f64, 0u64);
    for (i, &v) in x.iter().enumerate() {
        let v = v.to_f64();
        if valid[i] != 0 && !v.is_nan() {
            s += v;
            k += 1;
        }
    }
    if k == 0 || k <= u64::from(ddof) {
        return f64::NAN;
    }
    let mean = s / k as f64;
    let mut ss = 0.0f64;
    for (i, &v) in x.iter().enumerate() {
        let v = v.to_f64();
        if valid[i] != 0 && !v.is_nan() {
            let d = v - mean;
            ss += d * d;
        }
    }
    let var = ss / (k - u64::from(ddof)) as f64;
    if std { var.sqrt() } else { var }
}

/// NaN-aware sum of squared deviations: the fallback when a NaN was found.
#[inline]
fn nan_ss<T: Copy + ToF64>(x: &[T], valid: &[u8], mean: f64) -> f64 {
    let mut a = [0.0f64; 8];
    let mut xi = x.chunks_exact(8);
    let mut vi = valid.chunks_exact(8);
    for (c, vc) in (&mut xi).zip(&mut vi) {
        for j in 0..8 {
            let v = c[j].to_f64();
            let ok = vc[j] != 0 && !v.is_nan();
            let m = 0u64.wrapping_sub(ok as u64);
            let d = f64::from_bits((v - mean).to_bits() & m);
            a[j] += d * d;
        }
    }
    let mut s = 0.0f64;
    for v in a {
        s += v;
    }
    for (&v, &vb) in xi.remainder().iter().zip(vi.remainder()) {
        let v = v.to_f64();
        if vb != 0 && !v.is_nan() {
            let d = v - mean;
            s += d * d;
        }
    }
    s
}

/// Variance (`std = false`) or standard deviation (`std = true`) over valid,
/// non-NaN rows, two-pass in f64 - the CPU driver's
/// `np.nanvar(a.astype(np.float64), ddof=ddof)` / `np.nanstd`. NaN when fewer
/// than `ddof + 1` observations (NumPy warns and answers NaN).
pub fn reduce_var<T: Copy + ToF64>(
    values: &[T], valid: &[u8], ddof: u32, std: bool,
) -> f64 {
    let (k, sq) = match fast_sum_count(values, valid) {
        Some((s, k)) => {
            if k == 0 || k <= u64::from(ddof) {
                return f64::NAN;
            }
            match fast_ss(values, valid, s / k as f64) {
                Some(sq) => (k, sq),
                None => return exact_var(values, valid, ddof, std),
            }
        }
        None => {
            // NaN present: redo both passes with the NaN-aware loops.
            let (s, k) = nan_sum_count(values, valid);
            if k == 0 || k <= u64::from(ddof) {
                return f64::NAN;
            }
            (k, nan_ss(values, valid, s / k as f64))
        }
    };
    let var = sq / (k - u64::from(ddof)) as f64;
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
    // Branchless 0/1 arithmetic: comparisons normalize each lane exactly
    // like the old `!= 0` tests, then the formula is pure bitwise work that
    // the compiler can vectorize (the old per-row `if` mispredicted).
    if and {
        for i in 0..a.len() {
            let av = (va[i] != 0) as u8;
            let bv = (vb[i] != 0) as u8;
            let ak = (a[i] == 0) as u8;
            let bk = (b[i] == 0) as u8;
            out[i] = (av & ak) | (bv & bk) | (av & bv);
        }
    } else {
        for i in 0..a.len() {
            let av = (va[i] != 0) as u8;
            let bv = (vb[i] != 0) as u8;
            let at = (a[i] != 0) as u8;
            let bt = (b[i] != 0) as u8;
            out[i] = (av & at) | (bv & bt) | (av & bv);
        }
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::errors::NULL_OR_ABORT;

    const MASK: [u8; 9] = [1, 0, 1, 1, 0, 0, 1, 0, 1];
    const MV: [u8; 9] = [1, 1, 0, 1, 0, 1, 1, 1, 0];
    const TV: [u8; 9] = [1, 0, 1, 1, 0, 1, 0, 1, 1];
    const FV: [u8; 9] = [0, 1, 0, 1, 1, 0, 1, 0, 1];
    const T: [i32; 9] = [-5, 7, 9, -11, 13, 0, 42, 1, -2];
    const F: [i32; 9] = [100, -100, 5, 6, -7, 8, 9, -10, 11];

    /// The aliasing (in == out) kernel must answer exactly what the
    /// out-of-place kernel answers for the same inputs, validity included.
    #[test]
    fn where_select_inplace_matches_out_of_place() {
        let mut out = [0i32; 9];
        let mut ov = [0u8; 9];
        assert_eq!(
            where_select(&MASK, &MV, &T, &TV, &F, &FV, &mut out, Some(&mut ov)),
            OK);
        let mut io = T;
        let mut iv = [0u8; 9];
        assert_eq!(
            where_select_inplace(&MASK, &MV, &mut io, &TV, &F, &FV, Some(&mut iv)),
            OK);
        assert_eq!(io, out);
        assert_eq!(iv, ov);
        // Without the validity output the chosen values are unchanged.
        let mut io2 = T;
        assert_eq!(
            where_select_inplace(&MASK, &MV, &mut io2, &TV, &F, &FV, None), OK);
        assert_eq!(io2, out);
    }

    /// Short lanes are refused, never read or written past their end.
    #[test]
    fn where_select_inplace_rejects_short_lanes() {
        let mut io = [0i32; 8];
        assert_eq!(
            where_select_inplace(&MASK, &MV, &mut io, &TV, &F, &FV, None),
            BAD_RANGE);
    }

    /// The FFI contract: `t == out` is defined (in-place), a partial overlap
    /// is refused (no UB), and the non-aliasing call is unchanged.
    #[test]
    fn where_ffi_alias_contract() {
        let n = 9usize;
        let mut ov = [0u8; 9];
        let mut dest = T;
        let rc = unsafe {
            crate::nf_where_i32(
                MASK.as_ptr(), MV.as_ptr(), dest.as_ptr(), TV.as_ptr(),
                F.as_ptr(), FV.as_ptr(), n, dest.as_mut_ptr(), ov.as_mut_ptr())
        };
        assert_eq!(rc, OK);
        let mut ref_out = [0i32; 9];
        let mut ref_ov = [0u8; 9];
        assert_eq!(
            where_select(&MASK, &MV, &T, &TV, &F, &FV, &mut ref_out, Some(&mut ref_ov)),
            OK);
        assert_eq!(dest, ref_out);
        assert_eq!(ov, ref_ov);

        // `t` one lane into `out`: an overlap with no defined semantics.
        let mut buf = [0i32; 10];
        buf[1..].copy_from_slice(&T);
        let rc = unsafe {
            crate::nf_where_i32(
                MASK.as_ptr(), MV.as_ptr(), buf[1..].as_ptr(), TV.as_ptr(),
                F.as_ptr(), FV.as_ptr(), n, buf.as_mut_ptr(), ov.as_mut_ptr())
        };
        assert_eq!(rc, BAD_RANGE);

        // Non-aliasing call: unchanged.
        let mut out = [0i32; 9];
        let rc = unsafe {
            crate::nf_where_i32(
                MASK.as_ptr(), MV.as_ptr(), T.as_ptr(), TV.as_ptr(),
                F.as_ptr(), FV.as_ptr(), n, out.as_mut_ptr(), ov.as_mut_ptr())
        };
        assert_eq!(rc, OK);
        assert_eq!(out, ref_out);
    }

    /// Null pointers stay the explicit ABI error, never a dereference.
    #[test]
    fn where_ffi_null_is_explicit() {
        let n = 9usize;
        let mut out = [0i32; 9];
        let rc = unsafe {
            crate::nf_where_i32(
                core::ptr::null(), MV.as_ptr(), T.as_ptr(), TV.as_ptr(),
                F.as_ptr(), FV.as_ptr(), n, out.as_mut_ptr(), core::ptr::null_mut())
        };
        assert_eq!(rc, NULL_OR_ABORT);
    }
}
