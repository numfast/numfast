# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""Generate the shared NFIX conformance fixtures - EXPLICIT operation only.

The expected outputs come from ``oracle.py`` (independent Python semantics),
never from NumFast, its Rust kernels or another runtime. Normal test runs only
READ the checked-in files; run this script deliberately and review the diff:

    cd numfast-native/ts-relational/test
    python gen_nfix.py
"""
import json
import math
from pathlib import Path

from nfix import Column, OPS, write_record
from oracle import (
    astype, compare_values, cumsum_values, filter_rows, gather_cols,
    map_values, mask_not, mask_values, promote, reduce_value, shift_values,
    sort_perm, valid_mask, where_values,
)

HERE = Path(__file__).resolve().parent
OUT = HERE / "fixtures" / "nfix"

I32_MIN, I32_MAX = -(2 ** 31), 2 ** 31 - 1
I64_MIN, I64_MAX = -(2 ** 63), 2 ** 63 - 1


def mask_of(col):
    return col.validity


def map_out_dtype(source, fn, other_dtype):
    if fn in ("add", "sub", "mul"):
        return source
    if fn in ("div", "pow"):
        if source in ("int32", "int64", "bool"):
            return "float64" if source == "bool" else source
        return "float64"
    # floor_div / mod
    if source == "int32" and other_dtype == "scalar-float":
        return "float64"
    if source == "int64" and other_dtype == "scalar-float":
        return "float64"
    if source in ("float32", "float64"):
        return source
    return promote(source, "int64" if other_dtype == "scalar-int" else "float64")


def run_case(op, params, inputs):
    cols = {c.name: c for c in inputs}
    if op == "identity":
        return list(inputs)
    if op == "map_scalar":
        a = cols[params["source"]]
        sd = a.dtype
        val = params["value"]
        kind = "scalar-int" if isinstance(val, int) and not isinstance(val, bool) \
            else "scalar-float" if isinstance(val, float) else str
        vals = map_values(sd, a.values, kind, val, params["fn"])
        return [Column(params["out"], map_out_dtype(sd, params["fn"], kind),
                       vals, mask_of(a))]
    if op == "map_array":
        a, b = cols[params["left"]], cols[params["right"]]
        vals = map_values(a.dtype, a.values, b.dtype, b.values, params["fn"])
        v = valid_mask(a)
        w = valid_mask(b)
        return [Column(params["out"], map_out_dtype(a.dtype, params["fn"], b.dtype),
                       vals, [min(x, y) for x, y in zip(v, w)])]
    if op == "compare_scalar":
        a = cols[params["source"]]
        if a.dtype == "text":
            want = params["value"]
            code = a.dictionary.index(want) if want in a.dictionary else -1
            if code < 0:
                data = [0 if params["op"] == "==" else 1 for _ in a.values]
            else:
                data = compare_values("int32", a.values, "int32", code,
                                      params["op"], scalar=True)
            return [Column(params["out"], "bool", data, mask_of(a))]
        kind = "int32" if isinstance(params["value"], (int, bool)) else "float64"
        if a.dtype in ("int64",) and isinstance(params["value"], int):
            kind = "int64"
        data = compare_values(a.dtype, a.values, kind, params["value"],
                              params["op"], scalar=True)
        return [Column(params["out"], "bool", data, mask_of(a))]
    if op == "compare_array":
        a, b = cols[params["left"]], cols[params["right"]]
        data = compare_values(a.dtype, a.values, b.dtype, b.values, params["op"])
        av, bv = valid_mask(a), valid_mask(b)
        return [Column(params["out"], "bool", data,
                       [min(x, y) for x, y in zip(av, bv)])]
    if op == "mask":
        a = cols[params["left"]]
        av = valid_mask(a)
        if params["op"] == "not":
            data, ov = mask_not(a.values, av)
        else:
            b = cols[params["right"]]
            data, ov = mask_values(a.values, av, b.values, valid_mask(b),
                                   params["op"])
        return [Column(params["out"], "bool", data, ov)]
    if op == "where":
        m = cols[params["mask"]]
        t = cols[params["then"]]
        f = cols[params["else"]]
        data, ov = where_values(m.values, valid_mask(m), t.values, valid_mask(t),
                                f.values, valid_mask(f), t.dtype, f.dtype)
        return [Column(params["out"], promote(t.dtype, f.dtype), data, ov)]
    if op == "filter":
        pred = params["predicate"]
        src = cols[pred["source"]]
        if src.dtype == "text":
            want = pred["value"]
            code = src.dictionary.index(want) if want in src.dictionary else -1
            mask = ([0] * src.rows if code < 0 else
                    compare_values("int32", src.values, "int32", code,
                                   pred["op"], scalar=True))
            mvalid = mask_of(src)
        else:
            kind = "int32" if isinstance(pred["value"], int) else "float64"
            mask = compare_values(src.dtype, src.values, kind, pred["value"],
                                  pred["op"], scalar=True)
            mvalid = mask_of(src)
        return filter_rows(inputs, mask, mvalid)
    if op == "sort":
        key = cols[params["key"]]
        perm = sort_perm(key, mask_of(key), params.get("desc", False))
        return gather_cols(inputs, perm)
    if op == "cumsum":
        a = cols[params["source"]]
        data, ov = cumsum_values(a.dtype, a.values, valid_mask(a))
        return [Column(params["out"], a.dtype, data, ov)]
    if op == "shift":
        a = cols[params["source"]]
        data, ov = shift_values(a.dtype, a.values, valid_mask(a),
                                params["periods"])
        return [Column(params["out"], a.dtype, data, ov)]
    if op == "slice":
        start = min(params["offset"], inputs[0].rows)
        end = inputs[0].rows if params.get("limit") is None else \
            min(inputs[0].rows, start + params["limit"])
        out = []
        for col in inputs:
            v = valid_mask(col)
            out.append(Column(col.name, col.dtype, col.values[start:end],
                              v[start:end] if col.validity is not None else None,
                              col.dictionary))
        return out
    if op == "reduce":
        a = cols[params["source"]]
        r = reduce_value(a.dtype, a.values, valid_mask(a), params["op"],
                         params.get("ddof", 0))
        if params["op"] == "count":
            dtype = "int64"
        elif params["op"] == "sum":
            dtype = "float64" if a.dtype in ("float32", "float64") else "int64"
        elif params["op"] in ("mean", "var", "std"):
            dtype = "float64"
        elif r != r and isinstance(r, float):
            dtype = "float64"
        else:
            dtype = a.dtype
        if dtype == "int64":
            r = int(r)
        elif dtype == "bool":
            r = bool(r)
        elif dtype in ("int32", "float32", "float64"):
            r = astype(r, dtype)
        return [Column("result", dtype, [r])]
    raise ValueError(f"unknown op {op}")


# ------------------------------------------------------------------ cases
INT32 = Column("i", "int32", [1, -2, 3, I32_MIN])
I64 = Column("l", "int64", [I64_MAX, -1, 9007199254740993, I64_MIN])
F32 = Column("f", "float32", [1.5, -0.0, float("inf"), float("-inf")])
F64 = Column("d", "float64", [1.5, -0.0, float("nan"), float("inf")])
BOOL = Column("b", "bool", [1, 0, 1, 0])
TEXT = Column("t", "text", [0, 1, 0, 1], dictionary=["x", "y"])

NUM_TABLE = [INT32, I64, F32, F64, BOOL, TEXT]

CASES = [
    # series identity over every lane
    ("identity", "identity_all_lanes", {}, NUM_TABLE),
    # map
    ("map_scalar", "map_add_i32", {"fn": "add", "value": 7, "source": "i",
                                  "out": "m"}, [INT32]),
    ("map_scalar", "map_mul_i64", {"fn": "mul", "value": 3, "source": "l",
                                  "out": "m"}, [I64]),
    ("map_scalar", "map_div_i32_rint", {"fn": "div", "value": 2,
                                       "source": "i", "out": "m"}, [INT32]),
    ("map_scalar", "map_add_f32", {"fn": "add", "value": 1.5, "source": "f",
                                  "out": "m"}, [F32]),
    ("map_scalar", "map_mod_f64", {"fn": "mod", "value": -2.0, "source": "d",
                                  "out": "m"}, [F64]),
    ("map_array", "map_add_mixed_i32_i64", {"fn": "add", "left": "i",
                                           "right": "l", "out": "m"},
     [INT32, I64]),
    ("map_array", "map_mul_f32", {"fn": "mul", "left": "f", "right": "f",
                                 "out": "m"}, [F32]),
    # compare
    ("compare_scalar", "cmp_i32_gt", {"op": ">", "value": 0, "source": "i",
                                     "out": "p"}, [INT32]),
    ("compare_scalar", "cmp_i64_boundary", {"op": ">=",
                                           "value": 9007199254740993,
                                           "source": "l", "out": "p"}, [I64]),
    ("compare_scalar", "cmp_f64_ne_nan", {"op": "!=", "value": 1.5,
                                         "source": "d", "out": "p"}, [F64]),
    ("compare_scalar", "cmp_bool_eq", {"op": "==", "value": True,
                                      "source": "b", "out": "p"}, [BOOL]),
    ("compare_scalar", "cmp_text_eq", {"op": "==", "value": "x",
                                      "source": "t", "out": "p"}, [TEXT]),
    ("compare_scalar", "cmp_text_missing", {"op": "==", "value": "zzz",
                                           "source": "t", "out": "p"}, [TEXT]),
    ("compare_array", "cmp_array_i32_f64", {"op": "<", "left": "i",
                                           "right": "d", "out": "p"},
     [INT32, F64]),
    # mask
    ("mask", "mask_and_kleene", {"op": "and", "left": "b", "right": "p2",
                                "out": "m"},
     [BOOL, Column("p2", "bool", [1, 1, 0, 0],
                   validity=[1, 0, 1, 0])]),
    ("mask", "mask_not", {"op": "not", "left": "b", "out": "m"}, [BOOL]),
    # where
    ("where", "where_promote", {"mask": "b", "then": "i", "else": "f",
                                "out": "w"}, [BOOL, INT32, F32]),
    ("where", "where_bool", {"mask": "b", "then": "b", "else": "p2",
                             "out": "w"},
     [BOOL, Column("p2", "bool", [0, 1, 0, 1])]),
    # row-changing ops over the full table
    ("filter", "filter_all_lanes",
     {"predicate": {"source": "i", "op": ">", "value": -2}}, NUM_TABLE),
    ("sort", "sort_i32_with_nulls",
     {"key": "k"}, [Column("k", "int32", [5, -1, 3, 0],
                          validity=[1, 0, 1, 0]),
                    Column("v", "int64", [50, 10, 30, 0]),
                    Column("s", "text", [1, 0, 1, 0], dictionary=["a", "b"])]),
    ("sort", "sort_f64_desc_nan", {"key": "d", "desc": True}, [F64, INT32]),
    # cumsum / shift
    ("cumsum", "cumsum_i32_nulls", {"source": "i", "out": "c"},
     [Column("i", "int32", [1, 2, 3, 4], validity=[1, 0, 1, 1])]),
    ("cumsum", "cumsum_f64", {"source": "d", "out": "c"}, [F64]),
    ("shift", "shift_i32", {"source": "i", "periods": 2, "out": "s"},
     [Column("i", "int32", [1, 2, 3, 4], validity=[1, 0, 1, 1])]),
    ("shift", "shift_f32_zero", {"source": "f", "periods": 0, "out": "s"},
     [F32]),
    # slice
    ("slice", "slice_limit", {"limit": 2, "offset": 1}, NUM_TABLE),
    # reduce
    ("reduce", "reduce_sum_i64_wrap", {"op": "sum", "source": "l"},
     [Column("l", "int64", [I64_MAX, 1, -2])]),
    ("reduce", "reduce_count_nulls", {"op": "count", "source": "i"},
     [Column("i", "int32", [1, 2, 3], validity=[1, 0, 1])]),
    ("reduce", "reduce_mean_f32", {"op": "mean", "source": "f"},
     [Column("f", "float32", [1.0, 2.0, 4.0, 8.0])]),
    ("reduce", "reduce_min_all_null", {"op": "min", "source": "i"},
     [Column("i", "int32", [7, 8], validity=[0, 0])]),
    ("reduce", "reduce_max_bool", {"op": "max", "source": "b"},
     [Column("b", "bool", [1, 0, 1])]),
    # ddof stays 0: the public Chain.reduce has no ddof parameter (same as Python)
    ("reduce", "reduce_var", {"op": "var", "source": "d"},
     [Column("d", "float64", [1.0, 2.0, 4.0])]),
]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = []
    for op, fid, params, inputs in CASES:
        outputs = run_case(op, params, inputs)
        path = OUT / f"{fid}.nfix"
        write_record(path, OPS.index(op), params, inputs, outputs)
        manifest.append({"file": f"{fid}.nfix", "op": op,
                         "inputs": [c.name for c in inputs],
                         "outputs": [c.name for c in outputs]})
    (OUT / "manifest.json").write_text(
        json.dumps({"format": "NFIX", "version": 1, "cases": manifest},
                   indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {len(manifest)} fixtures to {OUT}")


if __name__ == "__main__":
    main()
