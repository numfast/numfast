// Copyright (c) 2026 NumFast
// SPDX-License-Identifier: AGPL-3.0-only
//! MNE notch-filter kernels over f32 lanes (frequency estimate scan and
//! batch regression projection).
//!
//! Semantics mirror the demo WGSL kernels (`WGSL_ESTIMATE`,
//! `WGSL_BATCH` in the mne-notch demo) exactly, in sequential f32
//! accumulation order:
//! - estimate: per (window, delta) the summed harmonic Goertzel power
//!   of the non-demeaned channel mean at `nominal[w] + deltas[d]`;
//!   recurrence `(c, s)` advanced per sample, `re += v*c`, `im -= v*s`.
//! - batch: per (window, channel) `aty = B*x`, `coef = Ginv*aty` with
//!   the offset coefficient forced to zero (fitted but never
//!   subtracted, same as the reference), output `(x - B*coef) * taper`.
//!
//! Contract (caller-owned buffers, all contiguous):
//! - estimate: `tapered[n_batch*n_win]`, `deltas[n_delta]`,
//!   `nominal[n_batch]` read-only; `power[n_batch*n_delta]` overwritten
//! - batch: `basis[n_batch*k*n_win]`, `gram_inv[n_batch*k*k]`,
//!   `data[n_batch*n_ch*n_win]`, `taper[n_win]` read-only;
//!   `out[n_batch*n_ch*n_win]` overwritten; `k <= 32` (the WGSL
//!   workgroup-local array bound) else BAD_RANGE
//! - returns 0 ok, -1 null pointer, -2 bad range (zero extents return
//!   0 untouched, without dereferencing)

use crate::core::errors::{BAD_RANGE, NULL_OR_ABORT, OK};

const MAX_K: u32 = 32;

/// Harmonic-power scan for the notch frequency estimate (see module docs).
#[no_mangle]
pub unsafe extern "C" fn nf_notch_estimate_f32(
    tapered: *const f32,
    deltas: *const f32,
    nominal: *const f32,
    power: *mut f32,
    n_win: u32,
    n_delta: u32,
    n_batch: u32,
    n_harm: u32,
    sfreq: f32,
) -> i32 {
    if n_win == 0 || n_delta == 0 || n_batch == 0 {
        return OK;
    }
    if tapered.is_null() || deltas.is_null() || nominal.is_null() || power.is_null() {
        return NULL_OR_ABORT;
    }
    // SAFETY: upheld by caller contract above.
    let tap = unsafe { std::slice::from_raw_parts(tapered, n_batch as usize * n_win as usize) };
    let del = unsafe { std::slice::from_raw_parts(deltas, n_delta as usize) };
    let nom = unsafe { std::slice::from_raw_parts(nominal, n_batch as usize) };
    let out = unsafe { std::slice::from_raw_parts_mut(power, n_batch as usize * n_delta as usize) };
    let n = n_win as usize;
    for w in 0..n_batch as usize {
        let base = w * n;
        for d in 0..n_delta as usize {
            let f0 = nom[w] + del[d];
            let mut total: f32 = 0.0;
            for h in 1..=n_harm {
                // Trig coefficients evaluated in f64 and cast to f32
                // (diagnostic variant 2); the Goertzel recurrence and
                // accumulation below stay f32, mirroring WGSL_ESTIMATE.
                let omega = 6.283185307179586f64 * f0 as f64 * h as f64 / sfreq as f64;
                let cw = omega.cos() as f32;
                let sw = omega.sin() as f32;
                let (mut c, mut s) = (1.0f32, 0.0f32);
                let (mut re, mut im) = (0.0f32, 0.0f32);
                for i in 0..n {
                    let v = tap[base + i];
                    re += v * c;
                    im -= v * s;
                    let nc = c * cw - s * sw;
                    s = s * cw + c * sw;
                    c = nc;
                }
                total += re * re + im * im;
            }
            out[w * n_delta as usize + d] = total;
        }
    }
    OK
}

/// Batch regression projection for the notch filter (see module docs).
#[no_mangle]
pub unsafe extern "C" fn nf_notch_batch_f32(
    basis: *const f32,
    gram_inv: *const f32,
    data: *const f32,
    taper: *const f32,
    out: *mut f32,
    n_win: u32,
    n_ch: u32,
    k: u32,
    n_batch: u32,
) -> i32 {
    if n_win == 0 || n_ch == 0 || k == 0 || n_batch == 0 {
        return OK;
    }
    if basis.is_null() || gram_inv.is_null() || data.is_null() || taper.is_null() || out.is_null() {
        return NULL_OR_ABORT;
    }
    if k > MAX_K {
        return BAD_RANGE;
    }
    // SAFETY: upheld by caller contract above.
    let (n, kk) = (n_win as usize, k as usize);
    let bas = unsafe { std::slice::from_raw_parts(basis, n_batch as usize * kk * n) };
    let gram = unsafe { std::slice::from_raw_parts(gram_inv, n_batch as usize * kk * kk) };
    let dat = unsafe { std::slice::from_raw_parts(data, n_batch as usize * n_ch as usize * n) };
    let tap = unsafe { std::slice::from_raw_parts(taper, n) };
    let out = unsafe { std::slice::from_raw_parts_mut(out, dat.len()) };
    let mut aty = [0.0f32; MAX_K as usize];
    let mut coef = [0.0f32; MAX_K as usize];
    for w in 0..n_batch as usize {
        let basis_base = w * kk * n;
        let gram_base = w * kk * kk;
        for ch in 0..n_ch as usize {
            let row = (w * n_ch as usize + ch) * n;
            for a in 0..kk {
                let base = basis_base + a * n;
                let mut acc: f32 = 0.0;
                for i in 0..n {
                    acc += bas[base + i] * dat[row + i];
                }
                aty[a] = acc;
            }
            for a in 0..kk {
                let base = gram_base + a * kk;
                let mut acc: f32 = 0.0;
                for b in 0..kk {
                    acc += gram[base + b] * aty[b];
                }
                coef[a] = acc;
            }
            // The offset is fitted but never subtracted (reference semantics).
            coef[0] = 0.0;
            for i in 0..n {
                let mut fit: f32 = 0.0;
                for a in 0..kk {
                    fit += coef[a] * bas[basis_base + a * n + i];
                }
                out[row + i] = (dat[row + i] - fit) * tap[i];
            }
        }
    }
    OK
}

#[cfg(test)]
mod tests {
    use super::{nf_notch_batch_f32, nf_notch_estimate_f32};

    #[test]
    fn estimate_picks_true_frequency_and_guards() {
        // Pure cosine at 50 Hz, sfreq 250: power at the true delta peaks.
        let n = 250usize;
        let sig: Vec<f32> = (0..n)
            .map(|i| (6.283185307179586f32 * 50.0 * i as f32 / 250.0).cos())
            .collect();
        let deltas = [-1.0f32, 0.0, 1.0];
        let nominal = [50.0f32];
        let mut power = [0.0f32; 3];
        let rc = unsafe {
            nf_notch_estimate_f32(sig.as_ptr(), deltas.as_ptr(), nominal.as_ptr(),
                                  power.as_mut_ptr(), n as u32, 3, 1, 1, 250.0)
        };
        assert_eq!(rc, 0);
        assert!(power[1] > power[0] && power[1] > power[2], "{power:?}");
        // null pointer with nonzero extent -> -1; zero extent -> 0 untouched
        let rc = unsafe {
            nf_notch_estimate_f32(std::ptr::null(), deltas.as_ptr(), nominal.as_ptr(),
                                  power.as_mut_ptr(), n as u32, 3, 1, 1, 250.0)
        };
        assert_eq!(rc, -1);
        let rc = unsafe {
            nf_notch_estimate_f32(std::ptr::null(), std::ptr::null(), std::ptr::null(),
                                  std::ptr::null_mut(), 0, 0, 0, 0, 250.0)
        };
        assert_eq!(rc, 0);
    }

    #[test]
    fn batch_offset_never_subtracted_and_guards() {
        // k=1: coef[0] forced to zero -> out = data * taper.
        let basis = [1.0f32, 1.0];
        let gram = [1.0f32];
        let data = [3.0f32, -2.0];
        let taper = [0.5f32, 2.0];
        let mut out = [0.0f32; 2];
        let rc = unsafe {
            nf_notch_batch_f32(basis.as_ptr(), gram.as_ptr(), data.as_ptr(), taper.as_ptr(),
                               out.as_mut_ptr(), 2, 1, 1, 1)
        };
        assert_eq!(rc, 0);
        assert_eq!(out, [1.5, -4.0]);
        // k=2 identity basis: fit = [0, 4] after coef[0] = 0 -> out = [3, 0].
        let basis2 = [1.0f32, 0.0, 0.0, 1.0];
        let gram2 = [1.0f32, 0.0, 0.0, 1.0];
        let data2 = [3.0f32, 4.0];
        let taper2 = [1.0f32, 1.0];
        let mut out2 = [0.0f32; 2];
        let rc = unsafe {
            nf_notch_batch_f32(basis2.as_ptr(), gram2.as_ptr(), data2.as_ptr(), taper2.as_ptr(),
                               out2.as_mut_ptr(), 2, 1, 2, 1)
        };
        assert_eq!(rc, 0);
        assert_eq!(out2, [3.0, 0.0]);
        // k > 32 -> BAD_RANGE (-2); null with nonzero extent -> -1
        let rc = unsafe {
            nf_notch_batch_f32(basis2.as_ptr(), gram2.as_ptr(), data2.as_ptr(), taper2.as_ptr(),
                               out2.as_mut_ptr(), 2, 1, 33, 1)
        };
        assert_eq!(rc, -2);
        let rc = unsafe {
            nf_notch_batch_f32(std::ptr::null(), gram2.as_ptr(), data2.as_ptr(), taper2.as_ptr(),
                               out2.as_mut_ptr(), 2, 1, 2, 1)
        };
        assert_eq!(rc, -1);
    }
}
