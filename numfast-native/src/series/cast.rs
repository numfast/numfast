// Copyright (c) 2026 NumFast
// SPDX-License-Identifier: AGPL-3.0-only
//! Value casts between the five value lanes (`bool` is `u8`, 0/1).
//!
//! These are NumPy `astype` semantics, because the CPU driver promotes mixed
//! operands with NumPy before running the op and casts the result back with
//! `astype(a.dtype)` for add/sub/mul:
//! - int -> int: truncate to the target width (two's complement wrap);
//! - int -> float: round to nearest even when the mantissa cannot hold it;
//! - float -> float: round to nearest even (f64 -> f32);
//! - float -> int: truncate toward zero; NaN/Inf/out-of-range answer the
//!   x86 `cvttsd2si` result (INT_MIN for the target width);
//! - anything -> bool: `v != 0` (NaN is true, like NumPy);
//! - bool -> anything: 0 or 1.
//!
//! Same no-alloc `core`-only discipline as the other kernels.

use crate::series::map::{npy_i32_from_f64, npy_i64_from_f64};

#[inline]
pub fn u8_to_i32(v: u8) -> i32 { v as i32 }
#[inline]
pub fn u8_to_i64(v: u8) -> i64 { v as i64 }
#[inline]
pub fn u8_to_f32(v: u8) -> f32 { v as f32 }
#[inline]
pub fn u8_to_f64(v: u8) -> f64 { v as f64 }

#[inline]
pub fn i32_to_u8(v: i32) -> u8 { (v != 0) as u8 }
#[inline]
pub fn i32_to_i64(v: i32) -> i64 { v as i64 }
#[inline]
pub fn i32_to_f32(v: i32) -> f32 { v as f32 }
#[inline]
pub fn i32_to_f64(v: i32) -> f64 { v as f64 }

#[inline]
pub fn i64_to_u8(v: i64) -> u8 { (v != 0) as u8 }
#[inline]
pub fn i64_to_i32(v: i64) -> i32 { v as i32 }
#[inline]
pub fn i64_to_f32(v: i64) -> f32 { v as f32 }
#[inline]
pub fn i64_to_f64(v: i64) -> f64 { v as f64 }

#[inline]
pub fn f32_to_u8(v: f32) -> u8 { (v != 0.0) as u8 }
#[inline]
pub fn f32_to_i32(v: f32) -> i32 { npy_i32_from_f64(v as f64) }
#[inline]
pub fn f32_to_i64(v: f32) -> i64 { npy_i64_from_f64(v as f64) }
#[inline]
pub fn f32_to_f64(v: f32) -> f64 { v as f64 }

#[inline]
pub fn f64_to_u8(v: f64) -> u8 { (v != 0.0) as u8 }
#[inline]
pub fn f64_to_i32(v: f64) -> i32 { npy_i32_from_f64(v) }
#[inline]
pub fn f64_to_i64(v: f64) -> i64 { npy_i64_from_f64(v) }
#[inline]
pub fn f64_to_f32(v: f64) -> f32 { v as f32 }
