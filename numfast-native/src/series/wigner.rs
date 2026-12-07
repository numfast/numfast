// Copyright (c) 2026 NumFast
// SPDX-License-Identifier: AGPL-3.0-only
//! Wigner function (Clenshaw) over f32 lanes (Wigner showcase, Node leg).
//!
//! Semantics mirror the demo WGSL `COMPUTE` kernel exactly: per grid
//! point `(x, y)` the backward Clenshaw recursion over L with the
//! inner k-loop, all accumulation in sequential f32 order:
//! `W = w0r * exp(-B/2) * pref`, `B = (g*x)^2 + (g*y)^2`.
//!
//! Contract (caller-owned buffers, all contiguous):
//! - `rho_re[M*M]`, `rho_im[M*M]`, `tab_a[M*M]`, `tab_b[M*M]`,
//!   `tab_s[M]` read-only (f32 packs of the organizer's f64 tables)
//! - `out[ny*nx]` overwritten, layout `[iy][ix]` (index `iy*nx+ix`)
//! - returns 0 ok, -1 null pointer (zero extents return 0 untouched)

use crate::core::errors::{NULL_OR_ABORT, OK};

/// Wigner-Clenshaw grid (see module docs).
#[no_mangle]
pub unsafe extern "C" fn nf_wigner_clenshaw_f32(
    rho_re: *const f32,
    rho_im: *const f32,
    tab_a: *const f32,
    tab_b: *const f32,
    tab_s: *const f32,
    out: *mut f32,
    m: u32,
    nx: u32,
    ny: u32,
    x0: f32,
    dx: f32,
    y0: f32,
    dy: f32,
    g: f32,
    pref: f32,
) -> i32 {
    if m == 0 || nx == 0 || ny == 0 {
        return OK;
    }
    if rho_re.is_null() || rho_im.is_null() || tab_a.is_null() || tab_b.is_null()
        || tab_s.is_null() || out.is_null()
    {
        return NULL_OR_ABORT;
    }
    // SAFETY: upheld by caller contract above.
    let mm = m as usize;
    let (nxu, nyu) = (nx as usize, ny as usize);
    let rre = unsafe { std::slice::from_raw_parts(rho_re, mm * mm) };
    let rim = unsafe { std::slice::from_raw_parts(rho_im, mm * mm) };
    let ta = unsafe { std::slice::from_raw_parts(tab_a, mm * mm) };
    let tb = unsafe { std::slice::from_raw_parts(tab_b, mm * mm) };
    let ts = unsafe { std::slice::from_raw_parts(tab_s, mm) };
    let out = unsafe { std::slice::from_raw_parts_mut(out, nxu * nyu) };
    for iy in 0..nyu {
        let y = y0 + iy as f32 * dy;
        let a2i = g * y;
        for ix in 0..nxu {
            let x = x0 + ix as f32 * dx;
            let a2r = g * x;
            let b = a2r * a2r + a2i * a2i;
            let mut w0r = 2.0f32 * rre[mm - 1];
            let mut w0i = 2.0f32 * rim[mm - 1];
            let mut l = mm as i64 - 2;
            while l >= 0 {
                let lu = l as usize;
                let len = mm - lu;
                let scale: f32 = if lu == 0 { 1.0 } else { 2.0 };
                let (mut y0r, mut y0i, mut y1r, mut y1i);
                if len == 1 {
                    y0r = scale * rre[lu];
                    y0i = scale * rim[lu];
                    y1r = 0.0;
                    y1i = 0.0;
                } else if len == 2 {
                    y0r = scale * rre[lu];
                    y0i = scale * rim[lu];
                    let j = mm + 1 + lu;
                    y1r = scale * rre[j];
                    y1i = scale * rim[j];
                } else {
                    let j0 = len - 2;
                    y0r = scale * rre[j0 * mm + j0 + lu];
                    y0i = scale * rim[j0 * mm + j0 + lu];
                    let j1 = len - 1;
                    y1r = scale * rre[j1 * mm + j1 + lu];
                    y1i = scale * rim[j1 * mm + j1 + lu];
                    let mut k = len;
                    for i in 3..=len {
                        k -= 1;
                        let ta_v = ta[lu * mm + k];
                        let tb_v = tb[lu * mm + k];
                        let t = (lu as f32 + 2.0 * k as f32 - 1.0 - b) * tb_v;
                        let jj = len - i;
                        let cr = scale * rre[jj * mm + jj + lu];
                        let ci = scale * rim[jj * mm + jj + lu];
                        let n0r = cr - y1r * ta_v;
                        let n0i = ci - y1i * ta_v;
                        let n1r = y0r - y1r * t;
                        let n1i = y0i - y1i * t;
                        y0r = n0r;
                        y0i = n0i;
                        y1r = n1r;
                        y1i = n1i;
                    }
                }
                let s = ts[lu];
                let tf = (lu as f32 + 1.0 - b) * s;
                y0r -= y1r * tf;
                y0i -= y1i * tf;
                let (p0r, p0i) = (w0r, w0i);
                w0r = y0r + (p0r * a2r - p0i * a2i) * s;
                w0i = y0i + (p0r * a2i + p0i * a2r) * s;
                l -= 1;
            }
            out[iy * nxu + ix] = w0r * (-b * 0.5).exp() * pref;
        }
    }
    OK
}

#[cfg(test)]
mod tests {
    use super::nf_wigner_clenshaw_f32;

    #[test]
    fn fock1_origin_and_m1_and_guards() {
        // M=1, rho=[0.5]: W(0,0) = exp(0) * pref.
        let rho = [0.5f32];
        let zero = [0.0f32];
        let s = [1.0f32];
        let pref = 1.0 / core::f32::consts::PI;
        let mut out = [0.0f32; 1];
        let rc = unsafe {
            nf_wigner_clenshaw_f32(rho.as_ptr(), zero.as_ptr(), zero.as_ptr(), zero.as_ptr(),
                                   s.as_ptr(), out.as_mut_ptr(), 1, 1, 1,
                                   0.0, 1.0, 0.0, 1.0, core::f32::consts::SQRT_2, pref)
        };
        assert_eq!(rc, 0);
        assert!((out[0] - pref).abs() < 1e-7, "{}", out[0]);
        // Fock state n=1 (M=2, rho[1][1]=1): W(0,0) = -1/pi.
        let rho2_re = [0.0f32, 0.0, 0.0, 1.0];
        let rho2_im = [0.0f32; 4];
        let tab_a = [0.0f32; 4];
        let tab_b = [0.0f32; 4];
        let tab_s2 = [1.0f32, 0.70710678];
        let mut out2 = [0.0f32; 1];
        let rc = unsafe {
            nf_wigner_clenshaw_f32(rho2_re.as_ptr(), rho2_im.as_ptr(), tab_a.as_ptr(), tab_b.as_ptr(),
                                   tab_s2.as_ptr(), out2.as_mut_ptr(), 2, 1, 1,
                                   0.0, 1.0, 0.0, 1.0, core::f32::consts::SQRT_2, pref)
        };
        assert_eq!(rc, 0);
        assert!((out2[0] + pref).abs() < 1e-6, "{}", out2[0]);
        // null pointer with nonzero extent -> -1; zero extent -> 0 untouched
        let rc = unsafe {
            nf_wigner_clenshaw_f32(std::ptr::null(), rho2_im.as_ptr(), tab_a.as_ptr(), tab_b.as_ptr(),
                                   tab_s2.as_ptr(), out2.as_mut_ptr(), 2, 1, 1,
                                   0.0, 1.0, 0.0, 1.0, core::f32::consts::SQRT_2, pref)
        };
        assert_eq!(rc, -1);
        let rc = unsafe {
            nf_wigner_clenshaw_f32(std::ptr::null(), std::ptr::null(), std::ptr::null(),
                                   std::ptr::null(), std::ptr::null(), std::ptr::null_mut(),
                                   0, 0, 0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0)
        };
        assert_eq!(rc, 0);
    }
}
