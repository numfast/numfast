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
//! S9 added an AVX2 batched variant (level-synchronous over probe lanes) as an
//! EXPERIMENTAL implementation. The production `nf_bsearch_*` exports are
//! scalar unconditionally (owner decision 2026-12-14: AVX2 stays out of the
//! production runtime until it shows a `P`-level win over hash where bsearch
//! is actually used); the AVX2 module is kept for experiments and tests only.
//! Both produce the identical result (rank of the first occurrence, or -1).
//!
//! Same no-alloc `core`-only discipline as the other kernels.

use crate::core::errors::{BAD_RANGE, OK};

/// Smallest int32 probe batch where the AVX2 batched search paid off in the
/// S9 experiments. NOT a production dispatch input: the production export is
/// always scalar (see the module docs).
///
/// Measured (S9 matrix, this host): from 8 probes on the AVX2 path is never
/// slower and is 1.3-2.1x faster than the scalar loop; below 8 both are a
/// few nanoseconds and the scalar path avoids the vector setup.
pub const AVX2_MIN_PROBES_I32: usize = 8;

/// Smallest int64 probe batch where the AVX2 batched search paid off in the
/// S9 experiments. NOT a production dispatch input.
///
/// The int64 variant uses 4 lanes and a 64-bit gather: it only pays off when
/// the build image no longer fits in cache (see [`AVX2_MIN_BUILD_I64`]) and
/// the batch is large enough to amortize the gather; at 1M keys and 512+
/// probes it is 1.15-1.2x faster, while at <= 100k keys the scalar search
/// wins (0.8-0.95x).
pub const AVX2_MIN_PROBES_I64: usize = 512;

/// Smallest int64 build image (keys) where the AVX2 batched search paid off
/// in the S9 experiments: below this the scalar search is cache-resident and
/// faster. NOT a production dispatch input.
pub const AVX2_MIN_BUILD_I64: usize = 1 << 20;

/// `out[i]` = position of `probe[i]` in `sorted`, or -1 (miss / invalid row).
///
/// Production path: always the portable scalar search. The AVX2 batched
/// variant in [`avx2`] is experimental and is never dispatched from here.
pub fn bsearch_i32(
    sorted: &[i32], probe: &[i32], valid: &[u8], out: &mut [i32],
) -> i32 {
    bsearch_i32_scalar(sorted, probe, valid, out)
}

/// Portable scalar reference path for [`bsearch_i32`].
pub fn bsearch_i32_scalar(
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
        // `partition_point` is std's branchless lower-bound: the loop body
        // is a conditional move, not a mispredicting branch. The hand-rolled
        // version measured ~3x slower than numpy.searchsorted on the same
        // data; this is the hot loop of the serial join lane.
        let lo = sorted.partition_point(|&v| v < x);
        out[i] = if lo < sorted.len() && sorted[lo] == x {
            lo as i32
        } else {
            -1
        };
    }
    OK
}

/// int64 variant of [`bsearch_i32`] - same rule: production is scalar.
pub fn bsearch_i64(
    sorted: &[i64], probe: &[i64], valid: &[u8], out: &mut [i32],
) -> i32 {
    bsearch_i64_scalar(sorted, probe, valid, out)
}

/// Portable scalar reference path for [`bsearch_i64`].
pub fn bsearch_i64_scalar(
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
        let lo = sorted.partition_point(|&v| v < x);
        out[i] = if lo < sorted.len() && sorted[lo] == x {
            lo as i32
        } else {
            -1
        };
    }
    OK
}

/// AVX2 batched lower bound: one level of every probe lane per pass.
///
/// EXPERIMENTAL implementation, kept for experiments and unit tests only. It
/// is not reachable from the production `nf_bsearch_*` exports (owner decision
/// 2026-12-14); call it directly from tests when the CPU has AVX2.
///
/// The search interval is shared by all lanes (it depends only on the build
/// length), so each pass is a gather at `base + half`, a signed compare and
/// a masked add. `base` per lane is exactly the scalar lower bound at the
/// end; the rank/miss decision is the same check the scalar path does.
#[cfg(target_arch = "x86_64")]
pub mod avx2 {
    use core::arch::x86_64::*;

    /// 8 int32 probe lanes per pass.
    ///
    /// # Safety
    /// - the CPU must support AVX2 (`crate::isa::has_avx2()`);
    /// - `valid.len() >= probe.len()` and `out.len() >= probe.len()`.
    #[target_feature(enable = "avx2")]
    pub unsafe fn bsearch_i32(
        sorted: &[i32], probe: &[i32], valid: &[u8], out: &mut [i32],
    ) {
        let m = sorted.len();
        let n = probe.len();
        debug_assert!(valid.len() >= n && out.len() >= n);
        if m == 0 || m > i32::MAX as usize {
            super::bsearch_i32_scalar(sorted, probe, valid, out);
            return;
        }
        let mut interval = m;
        let half = interval >> 1;
        interval -= half;
        let midv = _mm256_set1_epi32(*sorted.get_unchecked(half));
        let mut i = 0usize;
        while i + 8 <= n {
            let x = _mm256_loadu_si256(probe.as_ptr().add(i) as *const __m256i);
            let gt = _mm256_cmpgt_epi32(x, midv);
            let mut base = _mm256_and_si256(gt, _mm256_set1_epi32(half as i32));
            let mut iv = interval;
            while iv > 1 {
                let h = iv >> 1;
                iv -= h;
                let idx = _mm256_add_epi32(base, _mm256_set1_epi32(h as i32));
                let v = _mm256_i32gather_epi32::<4>(sorted.as_ptr(), idx);
                let g = _mm256_cmpgt_epi32(x, v);
                base = _mm256_add_epi32(
                    base,
                    _mm256_and_si256(g, _mm256_set1_epi32(h as i32)),
                );
            }
            let v = _mm256_i32gather_epi32::<4>(sorted.as_ptr(), base);
            let g = _mm256_cmpgt_epi32(x, v);
            base = _mm256_add_epi32(
                base,
                _mm256_and_si256(g, _mm256_set1_epi32(1)),
            );
            let mut b = [0i32; 8];
            _mm256_storeu_si256(b.as_mut_ptr() as *mut __m256i, base);
            for j in 0..8 {
                let p = b[j] as usize;
                out[i + j] = if valid[i + j] != 0
                    && p < m
                    && *sorted.get_unchecked(p) == probe[i + j]
                {
                    p as i32
                } else {
                    -1
                };
            }
            i += 8;
        }
        while i < n {
            if valid[i] == 0 {
                out[i] = -1;
            } else {
                let x = probe[i];
                let lo = sorted.partition_point(|&v| v < x);
                out[i] = if lo < m && sorted[lo] == x { lo as i32 } else { -1 };
            }
            i += 1;
        }
    }

    /// 4 int64 probe lanes per pass.
    ///
    /// # Safety
    /// Same contract as [`bsearch_i32`].
    #[target_feature(enable = "avx2")]
    pub unsafe fn bsearch_i64(
        sorted: &[i64], probe: &[i64], valid: &[u8], out: &mut [i32],
    ) {
        let m = sorted.len();
        let n = probe.len();
        debug_assert!(valid.len() >= n && out.len() >= n);
        if m == 0 || m > i32::MAX as usize {
            super::bsearch_i64_scalar(sorted, probe, valid, out);
            return;
        }
        let mut interval = m;
        let half = interval >> 1;
        interval -= half;
        let midv = _mm256_set1_epi64x(*sorted.get_unchecked(half));
        let mut i = 0usize;
        while i + 4 <= n {
            let x = _mm256_loadu_si256(probe.as_ptr().add(i) as *const __m256i);
            let gt = _mm256_cmpgt_epi64(x, midv);
            let mut base = _mm256_and_si256(gt, _mm256_set1_epi64x(half as i64));
            let mut iv = interval;
            while iv > 1 {
                let h = iv >> 1;
                iv -= h;
                let idx = _mm256_add_epi64(base, _mm256_set1_epi64x(h as i64));
                let v = _mm256_i64gather_epi64::<8>(sorted.as_ptr(), idx);
                let g = _mm256_cmpgt_epi64(x, v);
                base = _mm256_add_epi64(
                    base,
                    _mm256_and_si256(g, _mm256_set1_epi64x(h as i64)),
                );
            }
            let v = _mm256_i64gather_epi64::<8>(sorted.as_ptr(), base);
            let g = _mm256_cmpgt_epi64(x, v);
            base = _mm256_add_epi64(
                base,
                _mm256_and_si256(g, _mm256_set1_epi64x(1)),
            );
            let mut b = [0i64; 4];
            _mm256_storeu_si256(b.as_mut_ptr() as *mut __m256i, base);
            for j in 0..4 {
                let p = b[j] as usize;
                out[i + j] = if valid[i + j] != 0
                    && p < m
                    && *sorted.get_unchecked(p) == probe[i + j]
                {
                    p as i32
                } else {
                    -1
                };
            }
            i += 4;
        }
        while i < n {
            if valid[i] == 0 {
                out[i] = -1;
            } else {
                let x = probe[i];
                let lo = sorted.partition_point(|&v| v < x);
                out[i] = if lo < m && sorted[lo] == x { lo as i32 } else { -1 };
            }
            i += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic xorshift so the property tests need no dependencies.
    fn xs(state: &mut u64) -> u64 {
        let mut x = *state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        *state = x;
        x
    }

    /// Batch sizes swept by the experimental AVX2 checks: every length
    /// 0..=1000 (clamped to the probe set). That covers the empty batch, full
    /// vectors, vector tails and the scalar remainder for both lane widths.
    #[cfg(target_arch = "x86_64")]
    const AVX2_SWEEP: usize = 1000;

    fn check_i32(keys: &[i32], probes: &[i32], valid: &[u8]) {
        let mut want = vec![0i32; probes.len()];
        assert_eq!(bsearch_i32_scalar(keys, probes, valid, &mut want), OK);
        // The production export is scalar unconditionally; this also pins it
        // to the scalar reference on every case below.
        let mut got = vec![0i32; probes.len()];
        assert_eq!(bsearch_i32(keys, probes, valid, &mut got), OK);
        assert_eq!(got, want);
        #[cfg(target_arch = "x86_64")]
        if crate::isa::has_avx2() {
            // EXPERIMENTAL AVX2 variant vs the scalar reference, every size.
            for n in 0..=probes.len().min(AVX2_SWEEP) {
                let mut a = vec![0i32; n];
                // SAFETY: AVX2 is present and lengths are n.
                unsafe {
                    avx2::bsearch_i32(keys, &probes[..n], &valid[..n], &mut a)
                };
                assert_eq!(a, want[..n], "avx2 i32 n={n}");
            }
        }
    }

    fn check_i64(keys: &[i64], probes: &[i64], valid: &[u8]) {
        let mut want = vec![0i32; probes.len()];
        assert_eq!(bsearch_i64_scalar(keys, probes, valid, &mut want), OK);
        let mut got = vec![0i32; probes.len()];
        assert_eq!(bsearch_i64(keys, probes, valid, &mut got), OK);
        assert_eq!(got, want);
        #[cfg(target_arch = "x86_64")]
        if crate::isa::has_avx2() {
            for n in 0..=probes.len().min(AVX2_SWEEP) {
                let mut a = vec![0i32; n];
                // SAFETY: AVX2 is present and lengths are n.
                unsafe {
                    avx2::bsearch_i64(keys, &probes[..n], &valid[..n], &mut a)
                };
                assert_eq!(a, want[..n], "avx2 i64 n={n}");
            }
        }
    }

    #[test]
    fn i32_matches_scalar_on_ascending_build() {
        let mut s = 42u64;
        for m in [0usize, 1, 2, 7, 64, 257, 5000] {
            let mut keys: Vec<i32> = (0..m)
                .map(|_| (xs(&mut s) % 100_000) as i32 - 50_000)
                .collect();
            keys.sort_unstable();
            let probes: Vec<i32> =
                (0..2000).map(|_| (xs(&mut s) % 120_000) as i32 - 60_000).collect();
            let valid: Vec<u8> =
                (0..probes.len()).map(|i| (i % 5 != 0) as u8).collect();
            check_i32(&keys, &probes, &valid);
        }
    }

    #[test]
    fn i32_duplicates_keep_lower_bound() {
        let keys = [1i32, 1, 2, 2, 2, 5];
        // Long enough for the 8-lane AVX2 loop, not only its scalar tail.
        let probes: Vec<i32> = (0..40).map(|i| [1i32, 2, 5, 3][i % 4]).collect();
        let valid: Vec<u8> = (0..40).map(|i| (i % 7 != 0) as u8).collect();
        check_i32(&keys, &probes, &valid);
    }

    #[test]
    fn i64_matches_scalar_on_ascending_build() {
        let mut s = 7u64;
        for m in [0usize, 1, 3, 100, 1000] {
            let mut keys: Vec<i64> = (0..m)
                .map(|_| xs(&mut s) as i64 - i64::MAX / 2)
                .collect();
            keys.sort_unstable();
            let probes: Vec<i64> =
                (0..1500).map(|_| xs(&mut s) as i64 - i64::MAX / 2).collect();
            let valid: Vec<u8> =
                (0..probes.len()).map(|i| (i % 3 != 0) as u8).collect();
            check_i64(&keys, &probes, &valid);
        }
    }

    #[test]
    fn i64_duplicates_keep_lower_bound() {
        let keys = [1i64, 1, 2, 2, 2, 5];
        // Long enough for the 4-lane AVX2 loop, not only its scalar tail.
        let probes: Vec<i64> = (0..40).map(|i| [1i64, 2, 5, 3][i % 4]).collect();
        let valid: Vec<u8> = (0..40).map(|i| (i % 5 != 0) as u8).collect();
        check_i64(&keys, &probes, &valid);
    }
}
