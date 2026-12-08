# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""Stress: internal join materialisation helper vs naive take loop.

1000 randomized cases (seed 42) across shapes, dtypes, validity
patterns, chunking, identity/permuted indices, left/inner joins,
string and dictionary columns. Exact equality (values, dtypes,
null counts, row order) is required on every case.
"""
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

import numfast as nf

materialise_join = nf.get_kernel().alias["materialise_join"]


def naive_materialise(left_tbl, right_tbl, li, ri, jv, how, left_cols, right_cols):
    if how == "inner":
        li_f, ri_f, valid_f = li[jv], ri[jv], None
    else:
        li_f, ri_f, valid_f = li, ri, jv
    cols = [pc.take(left_tbl.column(c), pa.array(li_f)) for c in left_cols]
    for c in right_cols:
        taken = pc.take(right_tbl.column(c), pa.array(ri_f))
        if valid_f is not None:
            taken = pc.if_else(pa.array(valid_f), taken,
                               pa.nulls(len(taken), type=taken.type))
        cols.append(taken)
    return pa.Table.from_arrays(cols, names=list(left_cols) + list(right_cols))


def tables_equal(a, b):
    """Null-aware equality: types, null counts, and values with
    NaN treated as equal only where both sides are NaN."""
    if a.num_rows != b.num_rows:
        return False
    for i in range(a.num_columns):
        ca, cb = a.column(i), b.column(i)
        if not ca.type.equals(cb.type) or ca.null_count != cb.null_count:
            return False
        if pa.types.is_floating(ca.type):
            va = ca.to_numpy(zero_copy_only=False).astype(np.float64)
            vb = cb.to_numpy(zero_copy_only=False).astype(np.float64)
            both_nan = np.isnan(va) & np.isnan(vb)
            if not np.array_equal(np.isnan(va), np.isnan(vb)):
                return False
            if not np.array_equal(va[~both_nan], vb[~both_nan]):
                return False
        elif not ca.equals(cb):
            return False
    return True


def main():
    rng = np.random.default_rng(42)
    cases = 0
    for trial in range(1000):
        n_left = int(rng.integers(0, 300))
        n_right = int(rng.integers(0, 40))
        how = "left" if trial % 2 == 0 else "inner"
        left_tbl = pa.table({
            "lk": pa.array(rng.integers(0, 6, n_left), type=pa.int32()),
            "lv": pa.array(rng.random(n_left)),
        })
        right_vals = rng.random(n_right) if n_right else np.array([], dtype=np.float64)
        if n_right and trial % 3 == 0:
            right_vals[::3] = np.nan
        right_tbl = pa.table({
            "rv": pa.array(right_vals),
            "rs": pa.array([f"s{int(x)}" if rng.random() > 0.1 else None
                            for x in rng.integers(0, 4, n_right)]),
        })
        li = np.arange(n_left, dtype=np.int64)
        if trial % 5 == 4 and n_left > 1:
            rng.shuffle(li)  # permuted: identity fast path must not fire
        ri = np.zeros(n_left, dtype=np.int64)
        jv = np.zeros(n_left, dtype=bool)
        if n_right:
            hit = rng.random(n_left) < 0.65
            ri[hit] = rng.integers(0, n_right, int(hit.sum()))
            jv = hit
        if n_right == 0 and n_left > 0 and how == "left":
            # Left join gathers every probe row (zero-filled slots
            # included), so an empty right table is a loud
            # ValueError; inner with zero matches is a valid
            # 0-row result and falls through to the equality check.
            try:
                materialise_join(left_tbl, right_tbl, li, ri, jv,
                                 left_cols=["lk", "lv"],
                                 right_cols=["rv", "rs"], how=how)
            except ValueError:
                cases += 1
                continue
            raise AssertionError(f"trial {trial}: empty right did not raise")
        if trial % 7 == 3 and n_right:
            _rs = pc.dictionary_encode(right_tbl.column("rs")).combine_chunks()
            right_tbl = right_tbl.set_column(
                right_tbl.schema.get_field_index("rs"), "rs", _rs)
        if trial % 11 == 5 and n_left > 2:
            half = n_left // 2
            left_tbl = pa.Table.from_arrays(
                [pa.chunked_array([left_tbl.column(c).chunk(0)[:half],
                                   left_tbl.column(c).chunk(0)[half:]])
                 for c in left_tbl.column_names],
                names=left_tbl.column_names)
        got, rep = materialise_join(left_tbl, right_tbl, li, ri, jv,
                                    left_cols=["lk", "lv"],
                                    right_cols=["rv", "rs"], how=how)
        exp = naive_materialise(left_tbl, right_tbl, li, ri, jv, how,
                                ["lk", "lv"], ["rv", "rs"])
        assert tables_equal(got, exp), f"trial {trial} mismatch"
        assert rep["matched_rows"] == int(jv.sum())
        assert rep["out_rows"] == got.num_rows
        cases += 1
    print(f"STRESS PASS: {cases} randomized cases exact (seed 42)")


if __name__ == "__main__":
    main()
