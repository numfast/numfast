// Copyright (c) 2026 NumFast
// SPDX-License-Identifier: AGPL-3.0-only
//! Binary-search probe for the relational join/lookup driver.
//!
//! The existing join kernels use `std::thread::scope` and trap on wasm32, so
//! the executable path is: sort the build keys (existing radix sort), then
//! probe them with this serial search. `sorted` must be ascending (and, for
//! join/lookup, unique - the driver checks that). Invalid probe rows never
//! match, even when their raw value coincides with a build key.
//!
//! Same no-alloc `core`-only discipline as the other kernels.

use crate::core::errors::{BAD_RANGE, OK};

/// `out[i]` = position of `probe[i]` in `sorted`, or -1 (miss / invalid row).
pub fn bsearch_i32(
    sorted: &[i32], probe: &[i32], valid: &[u8], out: &mut [i32],
) -> i32 {
    let n = probe.len();
    if valid.len() < n || out.len() < n {
        return BAD_RANGE;
    }
    for i in 0..n {
        if valid[i] == 0 {
            out[i] = -1;
            continue;
        }
        let x = probe[i];
        let mut lo = 0usize;
        let mut hi = sorted.len();
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if sorted[mid] < x {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        out[i] = if lo < sorted.len() && sorted[lo] == x {
            lo as i32
        } else {
            -1
        };
    }
    OK
}

/// int64 variant of [`bsearch_i32`].
pub fn bsearch_i64(
    sorted: &[i64], probe: &[i64], valid: &[u8], out: &mut [i32],
) -> i32 {
    let n = probe.len();
    if valid.len() < n || out.len() < n {
        return BAD_RANGE;
    }
    for i in 0..n {
        if valid[i] == 0 {
            out[i] = -1;
            continue;
        }
        let x = probe[i];
        let mut lo = 0usize;
        let mut hi = sorted.len();
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if sorted[mid] < x {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        out[i] = if lo < sorted.len() && sorted[lo] == x {
            lo as i32
        } else {
            -1
        };
    }
    OK
}
