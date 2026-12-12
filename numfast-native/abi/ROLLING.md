# Window rolling ABI (nf_rolling_*)

Additive ABI v2 exports for the IR `rolling_agg` node (WINDOW_CONTRACT.md).
Implemented in `src/lib.rs`; kernels in `src/series/rolling.rs`. This document
is the C-level contract; the Rust doc comments beside each export repeat it.

The Window production path is these symbols only. The CPU driver refuses
loudly when any of them is missing from the loaded DLL - there is no
NumPy/Python fallback in the runtime path.

## Symbols (20)

| family | symbols | src lane | out lane |
|---|---|---|---|
| integer sum | `nf_rolling_sum_i32`, `nf_rolling_sum_i64` | int32 / int64 | int64 |
| integer mean | `nf_rolling_mean_i32`, `nf_rolling_mean_i64` | int32 / int64 | float64 |
| min | `nf_rolling_min_i32/_i64/_f32/_f64` | same as suffix | same as input |
| max | `nf_rolling_max_i32/_i64/_f32/_f64` | same as suffix | same as input |
| integer stddev | `nf_rolling_stddev_i32`, `nf_rolling_stddev_i64` | int32 / int64 | float64 |
| float sum | `nf_rolling_sum_f32`, `nf_rolling_sum_f64` | float32 / float64 | same as input |
| float mean | `nf_rolling_mean_f32`, `nf_rolling_mean_f64` | float32 / float64 | float64 |
| float stddev | `nf_rolling_stddev_f32`, `nf_rolling_stddev_f64` | float32 / float64 | float64 |

## Signature

Every symbol takes caller-owned contiguous buffers and scalar shape
parameters; nothing is allocated by the callee and no Rust-owned type crosses
the boundary:

```
(src, valid, n, window, min_periods, out, out_valid) -> i32
(src, valid, n, window, min_periods, out, out_valid, err_row) -> i32   # sum_i*, stddev_i*
```

- `src[0..n]`: input lanes (read-only).
- `valid[0..n]`: validity bytes; 0 = NULL (skipped), nonzero = observation.
- `window >= 1`, `1 <= min_periods <= window`.
- `out[0..n]`: result lane, overwritten on every row (absent rows: 0).
- `out_valid[0..n]`: validity lane, overwritten (0 = absent).
- `err_row`: optional (nullable); receives the offending row on -2 / -3.

`n == 0` returns 0 without dereferencing any pointer. The window is capped at
`n` internally (identical results: for `w > n` every window is the full
prefix), and when `min_periods > n` every row is absent, so the output is
zero-filled without running the kernel. Both keep the min/max deque
allocation bounded by `n`.

## Status codes

| code | meaning |
|---|---|
| 0 | ok |
| -1 | null pointer, or invalid window / min_periods |
| -2 | integer sum does not fit int64 (`err_row` set); rows not written are not checked |
| -3 | stddev exact-path arithmetic exceeded its proven bounds (`err_row` set) |

Rust panics cannot cross this ABI: the kernels are panic-free by
construction for validated inputs, and this project builds with
`panic = "abort"`, so the FFI layer validates every pointer, length and
parameter before calling them.

## Semantics

Normative source: `develop/wave0_audit/WINDOW_CONTRACT.md` (§2-§5). In short:
trailing window `[i-w+1, i]`, NULL rows skipped, `min_periods` counts valid
observations, a valid NaN is an observation that propagates, mean and stddev
divide by the valid count, stddev is ddof=0. Accuracy bounds: integer mean
correctly rounded, integer stddev <= 4 ulp, float stddev <= 32 ulp, float
sum/mean measured against the correctly rounded exact value.

The float stddev bound is enforced by an explicit accuracy gate in the
kernel: a window is answered by the fast DD path only when the proven
relative-error bound is far below the contract, otherwise the exact
expansion fallback recomputes it. Native matrix (independent
Fraction/Decimal oracle): 4745 windows, max 1 ulp, 0 violations.
