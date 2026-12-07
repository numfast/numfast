// Copyright (c) 2026 NumFast
// SPDX-License-Identifier: AGPL-3.0-only
//! Delay-and-sum beamforming over f32 lanes (Stage ObsPy cross-runtime).
//!
//! Semantics mirror the demo WGSL kernel exactly: for each
//! (back-azimuth, slowness) grid cell, stations are summed with linear
//! interpolation at the delay-compensated sample position, squared per
//! sample, accumulated sequentially over time, then normalized by
//! n_samples * n_stations^2. Edge samples outside [0, n_samples-2]
//! contribute zero (the WGSL boundary condition).

use crate::core::errors::{NULL_OR_ABORT, OK};

/// Beam power grid. Buffers are caller-owned and contiguous:
/// `positions[2*ns]`, `data[ns*n_samples]`, `out[grid_w*grid_h]`.
/// Returns 0 ok, -1 null pointer (zero extents return 0 untouched).
#[no_mangle]
pub unsafe extern "C" fn nf_beamform_f32(
    positions: *const f32,
    data: *const f32,
    out: *mut f32,
    n_stations: u32,
    n_samples: u32,
    grid_w: u32,
    grid_h: u32,
    sample_rate: f32,
    baz_min: f32,
    baz_step: f32,
    slow_min: f32,
    slow_step: f32,
) -> i32 {
    if n_stations == 0 || n_samples == 0 || grid_w == 0 || grid_h == 0 {
        return OK;
    }
    if positions.is_null() || data.is_null() || out.is_null() {
        return NULL_OR_ABORT;
    }
    // SAFETY: upheld by caller contract above.
    let pos = unsafe { std::slice::from_raw_parts(positions, 2 * n_stations as usize) };
    let dat = unsafe { std::slice::from_raw_parts(data, n_stations as usize * n_samples as usize) };
    let out = unsafe { std::slice::from_raw_parts_mut(out, grid_w as usize * grid_h as usize) };
    let last = n_samples as i32 - 1;
    for gy in 0..grid_h {
        let slow = slow_min + gy as f32 * slow_step;
        for gx in 0..grid_w {
            let baz = (baz_min + gx as f32 * baz_step) * 0.017453292519943295f32;
            let sx = slow * baz.sin();
            let sy = slow * baz.cos();
            let mut acc: f32 = 0.0;
            for t in 0..n_samples {
                let mut sum: f32 = 0.0;
                for i in 0..n_stations as usize {
                    let tau = (pos[2 * i] * sx + pos[2 * i + 1] * sy) * sample_rate;
                    let x = t as f32 + tau;
                    let j = x.floor() as i32;
                    if j >= 0 && j < last {
                        let frac = x - x.floor();
                        let base = i * n_samples as usize;
                        let a = dat[base + j as usize];
                        let b = dat[base + j as usize + 1];
                        sum += a + (b - a) * frac;
                    }
                }
                acc += sum * sum;
            }
            out[(gy * grid_w + gx) as usize] =
                acc / n_samples as f32 / (n_stations as f32 * n_stations as f32);
        }
    }
    OK
}

#[cfg(test)]
mod tests {
    use super::nf_beamform_f32;

    #[test]
    fn single_station_peak_and_guards() {
        // one station at origin: every delay is 0, power is mean(x^2) everywhere
        let pos = [0.0f32, 0.0];
        let dat = [1.0f32, 0.0, 0.0, 0.0];
        let mut out = [0.0f32; 4];
        let rc = unsafe {
            nf_beamform_f32(pos.as_ptr(), dat.as_ptr(), out.as_mut_ptr(), 1, 4, 2, 2,
                            100.0, 0.0, 90.0, 0.0, 0.1)
        };
        assert_eq!(rc, 0);
        assert!(out.iter().all(|v| (*v - 0.25).abs() < 1e-6));
        // null pointer with nonzero extent -> -1; zero extent -> 0 untouched
        let rc = unsafe {
            nf_beamform_f32(std::ptr::null(), dat.as_ptr(), out.as_mut_ptr(), 1, 4, 2, 2,
                            100.0, 0.0, 90.0, 0.0, 0.1)
        };
        assert_eq!(rc, -1);
        let rc = unsafe {
            nf_beamform_f32(std::ptr::null(), std::ptr::null(), std::ptr::null_mut(), 0, 0, 0, 0,
                            100.0, 0.0, 90.0, 0.0, 0.1)
        };
        assert_eq!(rc, 0);
    }
}
