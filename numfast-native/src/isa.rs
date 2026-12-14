// Copyright (c) 2026 NumFast
// SPDX-License-Identifier: AGPL-3.0-only
//! Runtime ISA dispatch: one cached capability answer per process.
//!
//! The shipped library is never built with `target-cpu=native`. The baseline
//! is portable scalar code; optimized variants are compiled for a fixed ISA
//! (`#[target_feature(enable = "avx2")]`) and selected at runtime from the
//! CPU features. Detection runs once (CPUID) and is cached in a `OnceLock`,
//! so every later query is an atomic load.
//!
//! No production kernel dispatches on this answer today: the production
//! bsearch exports are scalar unconditionally, and the only AVX2 variant (the
//! batched bsearch) is EXPERIMENTAL and called directly from its tests (owner
//! decision 2026-12-14). The detection infrastructure stays for the ISA
//! matrix work and future variants.
//!
//! Only x86_64 can report a vector level; wasm32 and every other target stay
//! on the portable scalar path and still compile.

use std::sync::OnceLock;

/// Instruction-set level available to one hot loop.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Isa {
    /// Portable baseline: any target, any CPU.
    Scalar,
    /// x86_64 with AVX2 (256-bit integer lanes and gather).
    Avx2,
}

static BEST: OnceLock<Isa> = OnceLock::new();

/// Cached best ISA for this process; detection runs at most once.
#[inline]
pub fn best() -> Isa {
    *BEST.get_or_init(detect)
}

/// True when the AVX2 variant may be called on this CPU.
#[inline]
pub fn has_avx2() -> bool {
    best() == Isa::Avx2
}

#[cold]
fn detect() -> Isa {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") {
            return Isa::Avx2;
        }
    }
    Isa::Scalar
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detection_is_stable_and_cached() {
        let first = best();
        for _ in 0..1000 {
            assert_eq!(best(), first);
        }
        assert_eq!(has_avx2(), first == Isa::Avx2);
    }
}
