// Copyright (c) 2026 NumFast
// SPDX-License-Identifier: AGPL-3.0-only
//! Centered FIR convolution over f32 lanes (Stage S5-B Node WASM path).
//!
//! Semantics mirror the WGSL probe kernel (`stage5_fir.wgsl`) exactly:
//! `y[i] = sum_j x[clamp(i + j - k/2)] * taps[j]`, taps accumulated in
//! sequential order (single f32 accumulator, no reassociation), edges
//! clamped to `[0, n-1]`.
//!
//! Contract (caller-owned buffers, all contiguous):
//! - `x[0..n]`, `taps[0..k]`: inputs (read-only, never mutated)
//! - `y[0..n]`: output, overwritten
//! - returns 0 ok, -1 null pointer (`n == 0` returns 0 without
//!   dereferencing; `k == 0` writes zeros, matching the empty loop)

use crate::core::errors::{NULL_OR_ABORT, OK};

/// Centered FIR convolution with edge clamping (see module docs).
#[no_mangle]
pub unsafe extern "C" fn nf_fir_f32(
    x: *const f32,
    taps: *const f32,
    y: *mut f32,
    n: u32,
    k: u32,
) -> i32 {
    if n == 0 {
        return OK;
    }
    if x.is_null() || taps.is_null() || y.is_null() {
        return NULL_OR_ABORT;
    }
    // SAFETY: upheld by caller contract above.
    let xs = unsafe { std::slice::from_raw_parts(x, n as usize) };
    let ts = unsafe { std::slice::from_raw_parts(taps, k as usize) };
    let ys = unsafe { std::slice::from_raw_parts_mut(y, n as usize) };
    let half = (k as i64) / 2;
    let last = n as i64 - 1;
    for i in 0..n as i64 {
        let mut acc: f32 = 0.0;
        for j in 0..k as i64 {
            let mut src = i + j - half;
            if src < 0 {
                src = 0;
            } else if src > last {
                src = last;
            }
            acc += xs[src as usize] * ts[j as usize];
        }
        ys[i as usize] = acc;
    }
    OK
}

#[cfg(test)]
mod tests {
    use super::nf_fir_f32;

    #[test]
    fn centered_clamped_and_empty() {
        let x = [1.0f32, 2.0, 3.0];
        let taps = [0.0f32, 1.0, 0.0];
        let mut y = [9.0f32; 3];
        let rc = unsafe { nf_fir_f32(x.as_ptr(), taps.as_ptr(), y.as_mut_ptr(), 3, 3) };
        assert_eq!(rc, 0);
        assert_eq!(y, [1.0, 2.0, 3.0]);
        // k=1: pure scale path
        let mut y1 = [0.0f32; 3];
        let rc = unsafe { nf_fir_f32(x.as_ptr(), [2.0f32].as_ptr(), y1.as_mut_ptr(), 3, 1) };
        assert_eq!(rc, 0);
        assert_eq!(y1, [2.0, 4.0, 6.0]);
        // n=0: ok without dereferencing nulls
        let rc = unsafe { nf_fir_f32(std::ptr::null(), std::ptr::null(), std::ptr::null_mut(), 0, 3) };
        assert_eq!(rc, 0);
    }
}
