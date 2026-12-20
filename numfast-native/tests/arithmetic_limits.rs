// Copyright (c) 2026 NumFast
// SPDX-License-Identifier: AGPL-3.0-only
//! Arithmetic at the type limits of the FFI boundary helpers.
//!
//! These are integration tests (the public crate API only), so they change
//! no library code and no shipped artifact. They pin the three patterns the
//! S20 audit relies on: a sign check before an i32 -> usize cast, a
//! zero-length borrow that never touches the pointer, and a saturated
//! element-count product that is refused instead of wrapping.

use numfast_native::core::{buffers, checks, errors};

#[test]
fn offset_in_bounds_checks_the_sign_before_the_cast() {
    // A negative offset would become a huge usize if cast first.
    assert!(!checks::offset_in_bounds(-1, 0));
    assert!(!checks::offset_in_bounds(i32::MIN, usize::MAX));
    assert!(!checks::offset_in_bounds(i32::MIN, 0));
    // The largest positive offset is still bounded by the length.
    assert!(checks::offset_in_bounds(i32::MAX, i32::MAX as usize));
    assert!(!checks::offset_in_bounds(i32::MAX, i32::MAX as usize - 1));
    assert!(checks::offset_in_bounds(0, 0));
    assert!(!checks::offset_in_bounds(1, 0));
}

#[test]
fn key_in_range_at_the_usize_limits() {
    assert!(checks::key_in_range(0, usize::MAX));
    assert!(!checks::key_in_range(usize::MAX, usize::MAX));
    assert!(!checks::key_in_range(usize::MAX, 0));
    assert!(!checks::key_in_range(0, 0));
}

#[test]
fn zero_length_borrows_never_touch_the_pointer() {
    // Null + 0 is legal input from empty-family FFI calls; the helper must
    // return an empty slice without forming a slice from the null pointer.
    let empty: &[u8] = unsafe { buffers::borrow(std::ptr::null(), 0) };
    assert!(empty.is_empty());
    let empty_mut: &mut [u8] =
        unsafe { buffers::borrow_mut(std::ptr::null_mut(), 0) };
    assert!(empty_mut.is_empty());
}

#[test]
fn saturated_element_count_is_refused_not_wrapped() {
    // n * width saturates to usize::MAX; a wrapping multiply could answer 0
    // and pass the geometry check. The call must refuse with MALFORMED.
    let vecs = [0u32; 4];
    let mut ids = [0u32; 4];
    let mut uniq = [0u32; 4];
    let code = unsafe {
        numfast_native::nf_cost_intern(
            vecs.as_ptr(), usize::MAX, 2,
            ids.as_mut_ptr(), uniq.as_mut_ptr(), 0)
    };
    assert_eq!(code, errors::MALFORMED as i64);
}
