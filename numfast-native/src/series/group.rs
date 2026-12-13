// Copyright (c) 2026 NumFast
// SPDX-License-Identifier: AGPL-3.0-only
//! Grouping atoms for the relational driver: dense group ids from a sorted
//! key tuple, dense aggregation, and the run counts used by `nunique`.
//!
//! These mirror the CPU driver's `groupby` / `groupby_multi` semantics:
//! keys are integer codes (TEXT travels as its dictionary codes), the group
//! set is sorted ascending by key, and every aggregate is accumulated over
//! the rows the caller passes as valid. Integer sums accumulate in i64 with
//! WRAPPING addition, exactly NumPy's int64 accumulation.
//!
//! Same no-alloc `core`-only discipline as the other kernels.

use crate::core::errors::{BAD_RANGE, OK};

/// Assign dense group ids to rows already sorted lexicographically by the
/// key tuple.
///
/// `keys` is SoA column-major: key column `c`, row `r` is `keys[c*n + r]`.
/// `gid[0..n]` receives the group id of each row (0..ng, non-decreasing).
/// `ukeys[0..nkeys*ng]` receives the first row of each group, column-major
/// (column `c`, group `g` at `c*ng + g`). `ng` receives the group count.
/// Returns 0 ok, -2 bad geometry.
pub fn group_id_sorted(
    keys: &[i64], n: usize, nkeys: usize,
    gid: &mut [i32], ukeys: &mut [i64], ng: &mut i64,
) -> i32 {
    if nkeys == 0 || keys.len() < nkeys * n || gid.len() < n || ukeys.len() < nkeys * n {
        return BAD_RANGE;
    }
    *ng = 0;
    if n == 0 {
        return OK;
    }
    let mut g: usize = 0;
    gid[0] = 0;
    for c in 0..nkeys {
        ukeys[c * n] = keys[c * n];
    }
    for r in 1..n {
        let mut diff = false;
        for c in 0..nkeys {
            if keys[c * n + r] != keys[c * n + r - 1] {
                diff = true;
                break;
            }
        }
        if diff {
            g += 1;
            for c in 0..nkeys {
                ukeys[c * n + g] = keys[c * n + r];
            }
        }
        gid[r] = g as i32;
    }
    let ngroups = g + 1;
    // Compact ukeys from stride n to stride ngroups. Column c's destination
    // [c*ng, c*ng+ng) always lies before its source [c*n, c*n+ng), and before
    // any not-yet-read source column, so copying ascending is safe in place.
    for c in 0..nkeys {
        for gg in 0..ngroups {
            ukeys[c * ngroups + gg] = ukeys[c * n + gg];
        }
    }
    *ng = ngroups as i64;
    OK
}

/// Dense int64 aggregate: per group sum (wrapping), valid count, min, max.
///
/// `gid[0..n]` dense ids, `values[0..n]`, `valid[0..n]` (0 = NULL row: it is
/// skipped, exactly the CPU's per-measure validity). Outputs of length `g`
/// are fully overwritten; `found[j]` is 1 iff group j saw a valid row and
/// `empty` receives the number of groups that did not (the CPU turns an
/// empty min/max group into a float NaN). Returns 0 ok, -2 bad geometry.
#[allow(clippy::too_many_arguments)]
pub fn group_accum_i64(
    gid: &[i32], values: &[i64], valid: &[u8], n: usize, g: usize,
    sums: &mut [i64], counts: &mut [i64], mins: &mut [i64], maxs: &mut [i64],
    found: &mut [u8], empty: &mut i64,
) -> i32 {
    if gid.len() < n || values.len() < n || valid.len() < n
        || sums.len() < g || counts.len() < g || mins.len() < g || maxs.len() < g
        || found.len() < g {
        return BAD_RANGE;
    }
    for j in 0..g {
        sums[j] = 0;
        counts[j] = 0;
        mins[j] = i64::MAX;
        maxs[j] = i64::MIN;
        found[j] = 0;
    }
    for i in 0..n {
        let gi = gid[i];
        if gi < 0 || gi as usize >= g {
            return BAD_RANGE;
        }
        if valid[i] == 0 {
            continue;
        }
        let j = gi as usize;
        let v = values[i];
        sums[j] = sums[j].wrapping_add(v);
        counts[j] += 1;
        found[j] = 1;
        if v < mins[j] {
            mins[j] = v;
        }
        if v > maxs[j] {
            maxs[j] = v;
        }
    }
    *empty = counts.iter().filter(|&&c| c == 0).count() as i64;
    OK
}

/// f64 variant of [`group_accum_i64`]; NaN is a VALUE and propagates through
/// min/max like `np.minimum`/`np.maximum`, which return the SECOND operand on
/// ties (signed zero included: [0.0, -0.0] -> -0.0 for min and max).
#[allow(clippy::too_many_arguments)]
pub fn group_accum_f64(
    gid: &[i32], values: &[f64], valid: &[u8], n: usize, g: usize,
    sums: &mut [f64], counts: &mut [i64], mins: &mut [f64], maxs: &mut [f64],
    found: &mut [u8], empty: &mut i64,
) -> i32 {
    if gid.len() < n || values.len() < n || valid.len() < n
        || sums.len() < g || counts.len() < g || mins.len() < g || maxs.len() < g
        || found.len() < g {
        return BAD_RANGE;
    }
    for j in 0..g {
        sums[j] = 0.0;
        counts[j] = 0;
        mins[j] = f64::NAN;
        maxs[j] = f64::NAN;
        found[j] = 0;
    }
    for i in 0..n {
        let gi = gid[i];
        if gi < 0 || gi as usize >= g {
            return BAD_RANGE;
        }
        if valid[i] == 0 {
            continue;
        }
        let j = gi as usize;
        let v = values[i];
        sums[j] += v;
        counts[j] += 1;
        if found[j] == 0 {
            mins[j] = v;
            maxs[j] = v;
            found[j] = 1;
        } else if v != v {
            mins[j] = f64::NAN;
            maxs[j] = f64::NAN;
        } else if mins[j] == mins[j] {
            // np.minimum/np.maximum return the SECOND operand on ties
            // (measured: [0.0, -0.0] -> -0.0 for both), so <= / >= win.
            if v <= mins[j] {
                mins[j] = v;
            }
            if v >= maxs[j] {
                maxs[j] = v;
            }
        }
    }
    *empty = counts.iter().filter(|&&c| c == 0).count() as i64;
    OK
}

/// f32 variant of [`group_accum_f64`] (f32 sums, min and max).
#[allow(clippy::too_many_arguments)]
pub fn group_accum_f32(
    gid: &[i32], values: &[f32], valid: &[u8], n: usize, g: usize,
    sums: &mut [f32], counts: &mut [i64], mins: &mut [f32], maxs: &mut [f32],
    found: &mut [u8], empty: &mut i64,
) -> i32 {
    if gid.len() < n || values.len() < n || valid.len() < n
        || sums.len() < g || counts.len() < g || mins.len() < g || maxs.len() < g
        || found.len() < g {
        return BAD_RANGE;
    }
    for j in 0..g {
        sums[j] = 0.0;
        counts[j] = 0;
        mins[j] = f32::NAN;
        maxs[j] = f32::NAN;
        found[j] = 0;
    }
    for i in 0..n {
        let gi = gid[i];
        if gi < 0 || gi as usize >= g {
            return BAD_RANGE;
        }
        if valid[i] == 0 {
            continue;
        }
        let j = gi as usize;
        let v = values[i];
        sums[j] += v;
        counts[j] += 1;
        if found[j] == 0 {
            mins[j] = v;
            maxs[j] = v;
            found[j] = 1;
        } else if v != v {
            mins[j] = f32::NAN;
            maxs[j] = f32::NAN;
        } else if mins[j] == mins[j] {
            if v <= mins[j] {
                mins[j] = v;
            }
            if v >= maxs[j] {
                maxs[j] = v;
            }
        }
    }
    *empty = counts.iter().filter(|&&c| c == 0).count() as i64;
    OK
}

/// Mean per group: `sums/counts`, NaN where the count is 0
/// (`_ColumnCarry.means`).
pub fn group_mean(sums: &[f64], counts: &[i64], g: usize, out: &mut [f64]) {
    for j in 0..g {
        out[j] = if counts[j] > 0 {
            sums[j] / counts[j] as f64
        } else {
            f64::NAN
        };
    }
}

/// int64 min/max lanes as f64 with NaN for empty groups - the CPU's
/// `_empty_as_nan` (an int column with any empty group becomes float64).
pub fn minmax_to_f64(
    mins: &[i64], maxs: &[i64], found: &[u8], g: usize,
    min_out: &mut [f64], max_out: &mut [f64],
) {
    for j in 0..g {
        if found[j] != 0 {
            min_out[j] = mins[j] as f64;
            max_out[j] = maxs[j] as f64;
        } else {
            min_out[j] = f64::NAN;
            max_out[j] = f64::NAN;
        }
    }
}

/// Count distinct values per group from rows sorted by value.
///
/// `gid[0..n]` is the group id of each row and `values[0..n]` is sorted
/// ascending by value, with rows of one group kept together inside each equal
/// value run (the stable sort of the already group-ordered input guarantees
/// it). Each maximal run of equal (group, value) is one distinct value.
/// NaN equals NaN here (`np.unique` collapses it). `out[0..g]` is zeroed and
/// receives the counts. Returns 0 ok, -2 bad geometry.
pub fn group_run_count_i32(
    gid: &[i32], values: &[i32], n: usize, g: usize, out: &mut [i64],
) -> i32 {
    if gid.len() < n || values.len() < n || out.len() < g {
        return BAD_RANGE;
    }
    for j in 0..g {
        out[j] = 0;
    }
    for i in 0..n {
        let gi = gid[i];
        if gi < 0 || gi as usize >= g {
            return BAD_RANGE;
        }
        if i == 0 || gid[i] != gid[i - 1] || values[i] != values[i - 1] {
            out[gi as usize] += 1;
        }
    }
    OK
}

/// int64 variant of [`group_run_count_i32`].
pub fn group_run_count_i64(
    gid: &[i32], values: &[i64], n: usize, g: usize, out: &mut [i64],
) -> i32 {
    if gid.len() < n || values.len() < n || out.len() < g {
        return BAD_RANGE;
    }
    for j in 0..g {
        out[j] = 0;
    }
    for i in 0..n {
        let gi = gid[i];
        if gi < 0 || gi as usize >= g {
            return BAD_RANGE;
        }
        if i == 0 || gid[i] != gid[i - 1] || values[i] != values[i - 1] {
            out[gi as usize] += 1;
        }
    }
    OK
}

/// f64 variant of [`group_run_count_i32`]; two NaNs count as equal.
pub fn group_run_count_f64(
    gid: &[i32], values: &[f64], n: usize, g: usize, out: &mut [i64],
) -> i32 {
    if gid.len() < n || values.len() < n || out.len() < g {
        return BAD_RANGE;
    }
    for j in 0..g {
        out[j] = 0;
    }
    for i in 0..n {
        let gi = gid[i];
        if gi < 0 || gi as usize >= g {
            return BAD_RANGE;
        }
        let same = i > 0 && gid[i] == gid[i - 1]
            && (values[i] == values[i - 1]
                || (values[i] != values[i] && values[i - 1] != values[i - 1]));
        if !same {
            out[gi as usize] += 1;
        }
    }
    OK
}

/// float32 min/max lanes as f64 with NaN for empty groups - the CPU's
/// `_empty_as_nan` promotes a float32 column too when a group is empty.
pub fn minmax_f32_to_f64(
    mins: &[f32], maxs: &[f32], found: &[u8], g: usize,
    min_out: &mut [f64], max_out: &mut [f64],
) {
    for j in 0..g {
        if found[j] != 0 {
            min_out[j] = mins[j] as f64;
            max_out[j] = maxs[j] as f64;
        } else {
            min_out[j] = f64::NAN;
            max_out[j] = f64::NAN;
        }
    }
}
