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
import struct
from pathlib import Path

from nfix import Column, OPS, write_record
from oracle import (
    astype, compare_values, cumsum_values, datetime_extract, filter_rows,
    gather_cols, group,
    is_null, isin, join, lookup, rolling, map_lane as oracle_map_lane,
    map_values, mask_not, mask_values, promote, reduce_value, shift_values,
    sort_perm, sort_perm_multi, valid_mask, where_values,
)

HERE = Path(__file__).resolve().parent
OUT = HERE / "fixtures" / "nfix"

I32_MIN, I32_MAX = -(2 ** 31), 2 ** 31 - 1
I64_MIN, I64_MAX = -(2 ** 63), 2 ** 63 - 1


def mask_of(col):
    return col.validity


def map_out_dtype(source, fn, other_dtype, other):
    """Result lane of one map (S14 promotion contract)."""
    if fn == "div":
        return "float64"          # truediv is always float64
    return oracle_map_lane(source, other_dtype, other)


def apply_pre(columns, pre):
    """Apply a row-space-changing pre-op to the oracle columns.

    The is_null records pin the point that the answer is read in the CURRENT
    row space: the same sort/filter/slice the public chain runs first.
    """
    if not pre:
        return columns
    kind = pre["op"]
    if kind == "sort":
        keys = pre.get("keys") or [pre["key"]]
        desc = pre.get("desc", False)
        descs = [desc] * len(keys) if isinstance(desc, bool) else list(desc)
        return gather_cols(columns, sort_perm_multi(columns, keys, descs))
    if kind == "filter":
        pr = pre["predicate"]
        src = next(c for c in columns if c.name == pr["source"])
        if src.dtype == "text":
            want = pr["value"]
            code = src.dictionary.index(want) if want in src.dictionary else -1
            mask = ([0] * src.rows if code < 0 else
                    compare_values("int32", src.values, "int32", code,
                                   pr["op"], scalar=True))
        else:
            lane = "int32" if isinstance(pr["value"], int) else "float64"
            mask = compare_values(src.dtype, src.values, lane, pr["value"],
                                  pr["op"], scalar=True)
        return filter_rows(columns, mask, src.validity)
    if kind == "slice":
        start = min(pre.get("offset", 0), columns[0].rows)
        end = (columns[0].rows if pre.get("limit") is None
               else min(columns[0].rows, start + pre["limit"]))
        return [Column(c.name, c.dtype, c.values[start:end],
                       None if c.validity is None else c.validity[start:end],
                       c.dictionary) for c in columns]
    raise ValueError(f"oracle: unknown pre-op {kind!r}")


def run_case(op, params, inputs):
    if op == "text" and params.get("pre"):
        # S14 Block 8: a text expression in the CURRENT row space - the same
        # sort/filter/slice the public chain runs first.
        inputs = apply_pre(inputs, params["pre"])
    cols = {c.name: c for c in inputs}
    if op == "identity":
        return list(inputs)
    if op == "cast":
        a = cols[params["source"]]
        vals = [astype(v, params["dtype"]) for v in a.values]
        return [Column(params["out"], params["dtype"], vals, mask_of(a))]
    if op == "map_scalar":
        a = cols[params["source"]]
        sd = a.dtype
        val = params["value"]
        kind = "scalar-int" if isinstance(val, int) and not isinstance(val, bool) \
            else "scalar-float" if isinstance(val, float) else str
        vals = map_values(sd, a.values, kind, val, params["fn"])
        return [Column(params["out"], map_out_dtype(sd, params["fn"], kind, val),
                       vals, mask_of(a))]
    if op == "map_array":
        a, b = cols[params["left"]], cols[params["right"]]
        vals = map_values(a.dtype, a.values, b.dtype, b.values, params["fn"])
        v = valid_mask(a)
        w = valid_mask(b)
        return [Column(params["out"], map_out_dtype(a.dtype, params["fn"], b.dtype, b.values),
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
    if op == "gather":
        idx = cols[params["indices"]]
        values = [c for c in inputs if c.name != params["indices"]]
        return gather_cols(values, idx.values)
    if op == "sort":
        # Single-key records keep the legacy {"key", "desc"} shape; multi-key
        # records carry {"keys": [...], "desc": bool | [bool per key]}.
        keys = params.get("keys") or [params["key"]]
        desc = params.get("desc", False)
        descs = [desc] * len(keys) if isinstance(desc, bool) else list(desc)
        perm = sort_perm_multi(inputs, keys, descs)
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
    if op == "group":
        return group(inputs, params["keys"], params["aggs"],
                     params.get("ddof", 0))
    if op == "join":
        return join(inputs, params.get("how", "inner"))
    if op == "lookup":
        return lookup(inputs)
    if op == "rolling":
        p_ = params
        src = cols[p_["source"]]
        vals, ov = rolling(src.dtype, src.values, mask_of(src), p_["agg"],
                           p_["window"], p_["min_periods"])
        dtype = ("float64" if p_["agg"] in ("mean", "stddev")
                 else "int64" if p_["agg"] == "sum" and src.dtype in ("int32", "int64")
                 else src.dtype)
        if dtype == "float32":
            vals = [struct.unpack("<f", struct.pack("<f", v))[0] if v == v else v
                    for v in vals]
        return [Column(p_["out"], dtype, vals, ov)]
    if op == "text":
        # S11 Block 2: exact code-point text expressions (no collation).
        # Length on a NULL row is 0 + invalid; a predicate on a NULL row is
        # false + invalid (UNKNOWN never matches).
        a = cols[params["source"]]
        v = valid_mask(a)
        fn = params["fn"]
        if fn == "length":
            data = [len(a.dictionary[a.values[i]]) if v[i] else 0
                    for i in range(a.rows)]
            return [Column(params["out"], "int32", data, v)]
        needle = params.get("needle")

        def hit(s):
            if fn == "contains":
                return needle in s
            if fn == "startswith":
                return s.startswith(needle)
            if fn == "endswith":
                return s.endswith(needle)
            if fn == "equals":
                return s == needle
            raise ValueError(f"oracle: unknown text fn {fn!r}")

        data = [1 if v[i] and hit(a.dictionary[a.values[i]]) else 0
                for i in range(a.rows)]
        return [Column(params["out"], "bool", data, v)]
    if op == "unique":
        # S11 Block 3: uniq ascending in the input dtype, inv int64 with -1
        # for invalid rows, ng = distinct valid count.
        a = cols[params["source"]]
        out = params.get("out", params["source"])
        v = valid_mask(a)
        vals = [a.values[i] for i in range(a.rows) if v[i]]
        uniq = sorted(set(vals))
        rank = {x: i for i, x in enumerate(uniq)}
        inv = [rank[a.values[i]] if v[i] else -1 for i in range(a.rows)]
        return [Column(out, a.dtype, uniq),
                Column(out + "#inv", "int64", inv),
                Column(out + "#ng", "int64", [len(uniq)])]
    if op == "isin":
        # S12: decoded-value set membership. The oracle defines the IR node,
        # which is TOTAL for an empty needle set; the public facade's refusal
        # of the empty list is a surface rule, pinned by unit tests.
        return isin(inputs, params["source"], params["needles"],
                    params.get("out"))
    if op == "is_null":
        # S13: validity as a value, read AFTER the optional row-space pre-op.
        return is_null(apply_pre(inputs, params.get("pre")), params["source"],
                       params["out"])
    if op == "datetime":
        # S14 Block 3: a calendar field of a timestamp, read in the CURRENT
        # row space (the same sort/filter/slice pre-op as is_null).
        return datetime_extract(apply_pre(inputs, params.get("pre")),
                                params["source"], params["component"],
                                params["out"])
    if op == "reduce":
        a = cols[params["source"]]
        r = reduce_value(a.dtype, a.values, valid_mask(a), params["op"],
                         params.get("ddof", 0))
        if params["op"] == "count":
            dtype = "int64"
        elif params["op"] == "sum":
            dtype = "float64" if a.dtype in ("float32", "float64") else "int64"
        elif params["op"] in ("mean", "var", "std", "median"):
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
#: Non-ASCII, empty and NULL text rows for the S11 text-expression records.
TEXT_U = Column("t", "text", [0, 1, 2, 3, 4],
                dictionary=["abc", "héllo", "😀x", "", "z"],
                validity=[1, 1, 1, 1, 0])

#: S12 isin fixtures: text columns are int32 dictionary codes.
ISIN_TEXT = Column("t", "text", [0, 1, 2, 0, 1], dictionary=["a", "b", "c"])
ISIN_NULLS = Column("t", "text", [0, 1, 2, 0], validity=[1, 0, 1, 0],
                    dictionary=["a", "b", "c"])
#: non-BMP emoji, a combining sequence vs its precomposed form (no
#: normalization), and the empty string; the last row is NULL.
ISIN_UNICODE = Column("t", "text", [0, 1, 2, 3, 0], validity=[1, 1, 1, 1, 0],
                      dictionary=["😀", "e\u0301", "é", ""])
#: A dictionary whose code order is NOT the text order.
ISIN_UNSORTED = Column("t", "text", [0, 1, 2], dictionary=["z", "a", "m"])
ISIN_K64_DICT = [f"v{i}" for i in range(100)]

#: S13 multi-key sort fixtures: repeats, NULLs and two dictionaries over the
#: SAME strings (the result must not depend on the dictionary build history).
SORT_A = Column("a", "int32", [2, 1, 2, 1, 2, 1])
SORT_B = Column("b", "int32", [1, 2, 0, 1, 1, 2])
SORT_V = Column("v", "int32", [10, 20, 30, 40, 50, 60])
SORT_A_NULL = Column("a", "int32", [2, 0, 1, 2, 0, 1], validity=[1, 0, 1, 1, 0, 1])
SORT_B_NULL = Column("b", "int32", [1, 2, 0, 1, 2, 0], validity=[1, 1, 0, 1, 0, 1])
#: codes [0,1,2,0,2,1] decode to b,a,c,b,c,a under ["b","a","c"]
SORT_T_ASC = Column("t", "text", [0, 1, 2, 0, 2, 1], dictionary=["b", "a", "c"])
#: the same strings under ["c","b","a"]: a different code order for equal values
SORT_T_ALT = Column("t", "text", [1, 2, 0, 1, 0, 2], dictionary=["c", "b", "a"])
SORT_F = Column("f", "float64", [1.5, float("nan"), -2.5, 0.5, 1.5, -2.5])
#: S13 text rank remap: an UNSORTED dictionary plus NULL rows whose placeholder
#: codes are outside [0, d) (-1 and 7 for d=3). A NULL row never participates in
#: rank resolution, so the answer is the valid rows by string VALUE and the
#: NULL rows last in input order -- never an index into the dictionary.
SORT_T_NULL = Column("t", "text", [1, 7, 0, -1, 2, 2],
                     validity=[1, 0, 1, 0, 1, 0],
                     dictionary=["b", "a", "c"])

#: S13 is_null fixtures: validity shapes and a row-space pre-op.
NULL_MIX = Column("k", "int32", [1, 2, 3, 4], validity=[1, 0, 1, 0])
NULL_SORT_KEY = Column("o", "int32", [4, 3, 2, 1])
NULL_MASK = Column("m", "bool", [1, 0, 1, 1], validity=[1, 0, 1, 1])

NUM_TABLE = [INT32, I64, F32, F64, BOOL, TEXT]

#: Datetime fixture: 2024-01-02 03:04:05, 1969-12-31 23:59:59.5, leap day
#: 2000-02-29, a NULL row and the epoch - positive, negative and absent.
DT_MIX = Column("ts", "timestamp",
                [1704150000000000, -500000, 951782400000000, 0, 0],
                validity=[1, 1, 1, 0, 1])

CASES = [
    # series identity over every lane
    ("identity", "identity_all_lanes", {}, NUM_TABLE),
    # map
    ("map_scalar", "map_add_i32", {"fn": "add", "value": 7, "source": "i",
                                  "out": "m"}, [INT32]),
    ("map_scalar", "map_mul_i64", {"fn": "mul", "value": 3, "source": "l",
                                  "out": "m"}, [I64]),
    ("map_scalar", "map_div_i32_true", {"fn": "div", "value": 2,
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
    # cast (S14): every conversion pair whose edge is worth pinning
    ("cast", "cast_i32_f64", {"dtype": "float64", "source": "i",
                             "out": "m"}, [INT32]),
    ("cast", "cast_i64_f64", {"dtype": "float64", "source": "l",
                             "out": "m"}, [I64]),
    ("cast", "cast_f64_i32", {"dtype": "int32", "source": "d",
                             "out": "m"}, [F64]),
    ("cast", "cast_f64_bool", {"dtype": "bool", "source": "d",
                              "out": "m"}, [F64]),
    ("cast", "cast_bool_i64", {"dtype": "int64", "source": "b",
                              "out": "m"}, [BOOL]),
    ("cast", "cast_f32_f64", {"dtype": "float64", "source": "f",
                             "out": "m"}, [F32]),
    ("cast", "cast_f64_f32", {"dtype": "float32", "source": "d",
                             "out": "m"}, [F64]),
    ("cast", "cast_i32_bool", {"dtype": "bool", "source": "i",
                              "out": "m"}, [INT32]),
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
    # mask: OR Kleene validity, NOT copies the input validity, a valid FALSE
    # decides an AND even when the other side is unknown
    ("mask", "mask_or_kleene", {"op": "or", "left": "a", "right": "b",
                               "out": "m"},
     [Column("a", "bool", [1, 0, 1, 0], validity=[1, 1, 0, 0]),
      Column("b", "bool", [0, 1, 0, 1], validity=[1, 0, 1, 0])]),
    ("mask", "mask_not_nulls", {"op": "not", "left": "a", "out": "m"},
     [Column("a", "bool", [1, 0, 1], validity=[0, 1, 1])]),
    ("mask", "mask_and_short_circuit", {"op": "and", "left": "a",
                                       "right": "b", "out": "m"},
     [Column("a", "bool", [0, 1], validity=[1, 0]),
      Column("b", "bool", [1, 1], validity=[0, 1])]),
    # where
    ("where", "where_promote", {"mask": "b", "then": "i", "else": "f",
                                "out": "w"}, [BOOL, INT32, F32]),
    ("where", "where_bool", {"mask": "b", "then": "b", "else": "p2",
                             "out": "w"},
     [BOOL, Column("p2", "bool", [0, 1, 0, 1])]),
    # where: an invalid mask row takes the FALSE branch, the chosen branch
    # carries its own validity, int64+float64 promotes, empty stays empty
    ("where", "where_mask_invalid", {"mask": "m", "then": "t", "else": "f",
                                     "out": "w"},
     [Column("m", "bool", [1, 0, 1, 0], validity=[1, 0, 1, 0]),
      Column("t", "int64", [10, 20, 30, 40], validity=[1, 1, 0, 0]),
      Column("f", "int64", [1, 2, 3, 4], validity=[0, 1, 1, 1])]),
    ("where", "where_promote_i64_f64", {"mask": "m", "then": "l",
                                       "else": "d", "out": "w"},
     [Column("m", "bool", [1, 0, 1]),
      Column("l", "int64", [2 ** 60, -5, 7]),
      Column("d", "float64", [1.5, float("nan"), -0.0])]),
    ("where", "where_empty", {"mask": "m", "then": "t", "else": "f",
                              "out": "w"},
     [Column("m", "bool", []), Column("t", "int32", []),
      Column("f", "float64", [])]),
    # row-changing ops over the full table
    ("filter", "filter_all_lanes",
     {"predicate": {"source": "i", "op": ">", "value": -2}}, NUM_TABLE),
    # filter: text predicate (dictionary value), NULL predicate rows are
    # dropped (only TRUE keeps), NaN never equals, empty input stays empty
    ("filter", "filter_text_pred",
     {"predicate": {"source": "t", "op": "==", "value": "y"}},
     [Column("t", "text", [1, 0, 1, 0], dictionary=["x", "y"]),
      Column("v", "int32", [1, 2, 3, 4])]),
    ("filter", "filter_null_pred",
     {"predicate": {"source": "p", "op": ">", "value": 0}},
     [Column("p", "int32", [1, -1, 2, 0], validity=[1, 1, 1, 0]),
      Column("v", "int32", [1, 2, 3, 4])]),
    ("filter", "filter_f64_nan",
     {"predicate": {"source": "d", "op": "==", "value": 1.0}},
     [Column("d", "float64", [1.0, float("nan"), 1.0, -0.0]),
      Column("v", "int32", [1, 2, 3, 4])]),
    ("filter", "filter_empty",
     {"predicate": {"source": "v", "op": ">", "value": 0}},
     [Column("v", "int32", []), Column("w", "int64", [])]),
    # gather: the take lane. Duplicates and reordering, every lane with
    # NULL/NaN payloads, an empty take and a single row.
    ("gather", "gather_i32_dups", {"indices": "i"},
     [Column("v", "int32", [10, 20, 30, 40]),
      Column("i", "int32", [3, 0, 2, 0])]),
    ("gather", "gather_multi_lane_nulls", {"indices": "i"},
     [Column("vi", "int64", [2 ** 60, -1, 7], validity=[1, 0, 1]),
      Column("vf", "float64", [1.5, float("nan"), -0.0]),
      Column("vt", "text", [1, 0, 1], dictionary=["a", "b"]),
      Column("vb", "bool", [1, 0, 1], validity=[1, 1, 0]),
      Column("i", "int32", [2, 0, 2])]),
    ("gather", "gather_empty", {"indices": "i"},
     [Column("v", "int32", []), Column("i", "int32", [])]),
    ("gather", "gather_single", {"indices": "i"},
     [Column("v", "float32", [7.5]), Column("i", "int32", [0])]),
    ("sort", "sort_i32_with_nulls",
     {"key": "k"}, [Column("k", "int32", [5, -1, 3, 0],
                          validity=[1, 0, 1, 0]),
                    Column("v", "int64", [50, 10, 30, 0]),
                    Column("s", "text", [1, 0, 1, 0], dictionary=["a", "b"])]),
    ("sort", "sort_f64_desc_nan", {"key": "d", "desc": True}, [F64, INT32]),
    # sort: int64 boundary key with NULLs, bool key, descending ties (stable
    # inside a tie group), float32 NaN last, an empty table with a text payload
    ("sort", "sort_i64_nulls",
     {"key": "k"}, [Column("k", "int64", [2 ** 63 - 1, -5, 0, -5],
                          validity=[1, 0, 1, 1]),
                    Column("v", "int32", [10, 20, 30, 40])]),
    ("sort", "sort_bool", {"key": "b"},
     [Column("b", "bool", [1, 0, 1, 0]), Column("v", "int32", [1, 2, 3, 4])]),
    ("sort", "sort_desc_ties", {"key": "k", "desc": True},
     [Column("k", "int32", [2, 1, 2, 1, 2]),
      Column("v", "int32", [10, 20, 30, 40, 50])]),
    ("sort", "sort_f32_nan", {"key": "f"},
     [Column("f", "float32", [1.5, float("nan"), -2.5, float("inf")]),
      Column("v", "int32", [1, 2, 3, 4])]),
    ("sort", "sort_empty", {"key": "k"},
     [Column("k", "int32", []), Column("s", "text", [], dictionary=["a"])]),
    # ---- S13 multi-key sort: the pinned shared semantics -------------------
    # key[0] major (2,0) is after every (1,*) row
    ("sort", "sort_multi_int_asc", {"keys": ["a", "b"]},
     [SORT_A, SORT_B, SORT_V]),
    # per-key direction at the IR: descending on a, ascending on b
    ("sort", "sort_multi_int_desc_mixed",
     {"keys": ["a", "b"], "desc": [True, False], "replay": "ir"},
     [SORT_A, SORT_B, SORT_V]),
    # NULL in key 1 only
    ("sort", "sort_multi_null_key1", {"keys": ["a", "b"]},
     [SORT_A_NULL, SORT_B, SORT_V]),
    # NULL in key 2 only
    ("sort", "sort_multi_null_key2", {"keys": ["a", "b"]},
     [SORT_A, SORT_B_NULL, SORT_V]),
    # NULL in both: the invalid block keeps its INPUT order
    ("sort", "sort_multi_null_both", {"keys": ["a", "b"]},
     [SORT_A_NULL, SORT_B_NULL, SORT_V]),
    # every key equal: the input order survives
    ("sort", "sort_multi_full_ties", {"keys": ["a", "b"]},
     [Column("a", "int32", [1, 1, 1, 2, 2]),
      Column("b", "int32", [1, 1, 1, 1, 1]),
      Column("v", "int32", [1, 2, 3, 4, 5])]),
    # TEXT by VALUE with an unsorted dictionary
    ("sort", "sort_text_unsorted", {"key": "t"}, [SORT_T_ASC, SORT_V]),
    # ... plus NULL rows whose placeholder codes are OUTSIDE [0, d): they must
    # never index the dictionary (no Python rank[-1] wrap, no TS gather rc=-2)
    ("sort", "sort_text_null_placeholder", {"key": "t"},
     [SORT_T_NULL, SORT_V]),
    # ... and the SAME strings through a different dictionary: same v order
    ("sort", "sort_text_alt_dict", {"key": "t"}, [SORT_T_ALT, SORT_V]),
    # text + int multi-key with the unsorted dictionary
    ("sort", "sort_multi_text_int", {"keys": ["t", "a"]},
     [SORT_T_ASC, SORT_A, SORT_V]),
    # K = 3 mixed lanes (int32, float64 with a NaN, text)
    ("sort", "sort_multi_three_mixed", {"keys": ["a", "f", "t"]},
     [SORT_A, SORT_F, SORT_T_ASC]),
    # empty table, several keys
    ("sort", "sort_multi_empty", {"keys": ["a", "t"]},
     [Column("a", "int32", []), Column("t", "text", [], dictionary=["b", "a"])]),
    # cumsum / shift
    ("cumsum", "cumsum_i32_nulls", {"source": "i", "out": "c"},
     [Column("i", "int32", [1, 2, 3, 4], validity=[1, 0, 1, 1])]),
    ("cumsum", "cumsum_f64", {"source": "d", "out": "c"}, [F64]),
    # cumsum: float32 accumulates in its own lane, NaN forward-propagates,
    # all-NULL keeps the 0 prefix with a copied validity, empty stays empty
    ("cumsum", "cumsum_f32", {"source": "f", "out": "c"},
     [Column("f", "float32", [1.5, 2.5, -0.5, 4.0])]),
    ("cumsum", "cumsum_f64_nan", {"source": "d", "out": "c"},
     [Column("d", "float64", [1.0, float("nan"), 3.0])]),
    ("cumsum", "cumsum_all_invalid", {"source": "i", "out": "c"},
     [Column("i", "int32", [5, 6, 7], validity=[0, 0, 0])]),
    ("cumsum", "cumsum_empty", {"source": "i", "out": "c"},
     [Column("i", "int32", [])]),
    ("shift", "shift_i32", {"source": "i", "periods": 2, "out": "s"},
     [Column("i", "int32", [1, 2, 3, 4], validity=[1, 0, 1, 1])]),
    ("shift", "shift_f32_zero", {"source": "f", "periods": 0, "out": "s"},
     [F32]),
    # shift: int64 boundaries, periods >= n (all invalid), periods 0 keeps
    # the input validity, empty input
    ("shift", "shift_i64", {"source": "l", "periods": 1, "out": "s"},
     [Column("l", "int64", [2 ** 63 - 1, -(2 ** 63), 7])]),
    ("shift", "shift_beyond", {"source": "i", "periods": 5, "out": "s"},
     [Column("i", "int32", [1, 2], validity=[1, 0])]),
    ("shift", "shift_zero_nulls", {"source": "i", "periods": 0, "out": "s"},
     [Column("i", "int32", [1, 2, 3], validity=[1, 0, 1])]),
    ("shift", "shift_empty", {"source": "d", "periods": 2, "out": "s"},
     [Column("d", "float64", [])]),
    # slice
    ("slice", "slice_limit", {"limit": 2, "offset": 1}, NUM_TABLE),
    # group: single key, every aggregate
    ("group", "group_single_all_aggs",
     {"keys": ["k"], "aggs": {"v": ["sum", "count", "mean", "min", "max",
                                   "nunique"]}},
     [Column("k", "int32", [3, 1, 3, 2, 1, 3]),
      Column("v", "int32", [10, 20, 30, 40, 50, 60])]),
    # group: NULL measure rows are skipped; an all-NULL group is KEPT with
    # sum 0 / count 0 / mean NaN / min NaN (the group set is the key set)
    ("group", "group_null_measure",
     {"keys": ["k"], "aggs": {"v": ["sum", "count", "mean", "min"]}},
     [Column("k", "int32", [1, 1, 2, 2, 3]),
      Column("v", "int32", [10, 20, 30, 40, 50],
             validity=[1, 0, 1, 0, 0])]),
    # group: two measures keep the key set and per-measure counts
    ("group", "group_multi_measure",
     {"keys": ["k"], "aggs": {"a": ["sum", "count", "mean", "min"],
                             "b": ["sum", "count"]}},
     [Column("k", "int32", [1, 1, 2]),
      Column("a", "int32", [5, 6, 7], validity=[0, 0, 1]),
      Column("b", "int32", [5, 6, 7])]),
    # group: text key
    ("group", "group_text_key",
     {"keys": ["t"], "aggs": {"v": ["sum", "count"]}},
     [Column("t", "text", [1, 0, 1, 0], dictionary=["a", "b"]),
      Column("v", "int32", [1, 2, 3, 4])]),
    # group: composite int keys
    ("group", "group_composite_i32",
     {"keys": ["a", "b"], "aggs": {"v": ["sum", "count", "mean"]}},
     [Column("a", "int32", [1, 2, 1, 2]),
      Column("b", "int32", [10, 10, 20, 10]),
      Column("v", "int32", [1, 2, 3, 4])]),
    # group: composite with a text key
    ("group", "group_composite_text",
     {"keys": ["a", "t"], "aggs": {"v": ["sum", "count"]}},
     [Column("a", "int32", [1, 1, 2, 2]),
      Column("t", "text", [0, 1, 0, 1], dictionary=["x", "y"]),
      Column("v", "int32", [1, 2, 3, 4])]),
    # group: empty input
    ("group", "group_empty",
     {"keys": ["k"], "aggs": {"v": ["sum", "count"]}},
     [Column("k", "int32", []), Column("v", "int32", [])]),
    # group: bool measure
    ("group", "group_bool_measure",
     {"keys": ["k"], "aggs": {"b": ["sum", "count", "mean"]}},
     [Column("k", "int32", [1, 1, 2]),
      Column("b", "bool", [1, 0, 1])]),
    # group: NaN is a value inside a measure
    ("group", "group_nan_measure",
     {"keys": ["k"], "aggs": {"d": ["sum", "count", "min", "max"]}},
     [Column("k", "int32", [1, 1, 2]),
      Column("d", "float64", [1.0, float("nan"), 3.0])]),
    # group: int64 key and measure
    ("group", "group_i64",
     {"keys": ["k"], "aggs": {"v": ["sum", "min", "max"]}},
     [Column("k", "int64", [2, 1, 2]),
      Column("v", "int64", [2 ** 60, 1, 2 ** 60 + 1])]),
    # group: nunique with per-measure NULLs
    ("group", "group_nunique_nulls",
     {"keys": ["k"], "aggs": {"v": ["nunique"]}},
     [Column("k", "int32", [1, 1, 1, 2, 2]),
      Column("v", "int32", [5, 5, 6, 7, 7], validity=[1, 0, 1, 1, 1])]),
    # group: nunique over a multi-measure group skips NULL rows
    ("group", "group_multi_nunique",
     {"keys": ["k"], "aggs": {"v": ["nunique"], "w": ["count"]}},
     [Column("k", "int32", [1, 1, 1, 2, 2]),
      Column("v", "int32", [5, 5, 6, 7, 7], validity=[1, 0, 1, 1, 1]),
      Column("w", "int32", [1, 2, 3, 4, 5])]),
    # group: empty input with every aggregate
    ("group", "group_empty_all_aggs",
     {"keys": ["k"], "aggs": {"v": ["sum", "count", "mean", "min", "max"]}},
     [Column("k", "int32", []), Column("v", "int32", [])]),
    # ---- group semantics closure (owner contract 2026-12-15): the GROUP SET
    # is the grouping KEYS alone; a measure's NULLs never remove a group.
    # group: ONE measure, one all-NULL group kept (sum 0, count 0, NaN mean,
    # NaN min/max in the promoted f64 lane)
    ("group", "group_single_all_null_measure",
     {"keys": ["k"], "aggs": {"v": ["sum", "count", "mean", "min", "max"]}},
     [Column("k", "int32", [1, 1, 2, 2]),
      Column("v", "int32", [0, 0, 30, 40], validity=[0, 0, 1, 1])]),
    # group: ONE measure, all-NULL group under a TEXT key (dictionary rank)
    ("group", "group_single_all_null_measure_text_key",
     {"keys": ["t"], "aggs": {"v": ["sum", "count", "mean"]}},
     [Column("t", "text", [0, 1, 0], dictionary=["a", "b"]),
      Column("v", "int32", [0, 5, 0], validity=[0, 1, 0])]),
    # group: SEVERAL measures with different NULL patterns - one group is
    # all-NULL for a, another for b, a third for both
    ("group", "group_multi_measure_mixed_nulls",
     {"keys": ["k"], "aggs": {"a": ["sum", "count", "mean", "min"],
                             "b": ["sum", "count"]}},
     [Column("k", "int32", [1, 1, 2, 2, 3]),
      Column("a", "int32", [1, 2, 3, 4, 5], validity=[0, 0, 1, 1, 0]),
      Column("b", "int32", [10, 20, 30, 40, 50], validity=[1, 1, 0, 0, 0])]),
    # group: an explicit, all-valid KEY validity sidecar next to an all-NULL
    # measure - the key decides, the measure only gets count 0
    ("group", "group_null_key_vs_null_measure",
     {"keys": ["k"], "aggs": {"v": ["sum", "count"]}},
     [Column("k", "int32", [1, 1, 2], validity=[1, 1, 1]),
      Column("v", "int32", [0, 0, 0], validity=[0, 0, 0])]),
    # group: bool min/max over int64 keys (Python used to be defective here;
    # TS is the reference)
    ("group", "group_bool_minmax_i64_keys",
     {"keys": ["k"], "aggs": {"b": ["min", "max"]}},
     [Column("k", "int64", [2, 1, 2, 1, 3]),
      Column("b", "bool", [1, 0, 0, 1, 1])]),
    # group: nunique ONLY - the all-NULL group still exists and answers 0
    ("group", "group_nunique_only_all_null",
     {"keys": ["k"], "aggs": {"v": ["nunique"]}},
     [Column("k", "int32", [1, 1, 2]),
      Column("v", "int32", [5, 5, 6], validity=[0, 0, 1])]),
    # group: nunique next to a measure that keeps the group alive - the
    # all-NULL group answers 0, not a KeyError
    ("group", "group_nunique_all_null_with_count",
     {"keys": ["k"], "aggs": {"v": ["nunique"], "w": ["count"]}},
     [Column("k", "int32", [1, 1, 2]),
      Column("v", "int32", [5, 5, 6], validity=[0, 0, 1]),
      Column("w", "int32", [1, 2, 3])]),
    # group: ONE measure with a MIX of NULL and valid rows per group
    ("group", "group_single_partial_null_measure",
     {"keys": ["k"], "aggs": {"v": ["sum", "count", "mean", "min", "max"]}},
     [Column("k", "int32", [1, 1, 1, 2, 2]),
      Column("v", "int32", [10, 20, 30, 40, 50], validity=[1, 0, 1, 1, 0])]),
    # group: empty input over int64 key + bool measure (empty stays empty)
    ("group", "group_empty_i64_bool",
     {"keys": ["k"], "aggs": {"b": ["sum", "count", "min", "max"]}},
     [Column("k", "int64", []), Column("b", "bool", [])]),
    # group: SEVERAL measures, every group all-NULL for at least one
    ("group", "group_multi_all_null_measures",
     {"keys": ["k"], "aggs": {"a": ["sum", "count"],
                             "b": ["sum", "count", "mean"]}},
     [Column("k", "int32", [1, 1, 2]),
      Column("a", "int32", [1, 2, 3], validity=[0, 0, 1]),
      Column("b", "int32", [4, 5, 6], validity=[0, 0, 0])]),
    # group: float64 measure, one group entirely NULL - mean/min/max NaN,
    # sum 0.0, count 0
    ("group", "group_float_all_null_measure",
     {"keys": ["k"], "aggs": {"d": ["sum", "count", "mean", "min", "max"]}},
     [Column("k", "int32", [1, 1, 2]),
      Column("d", "float64", [0.0, 0.0, 2.5], validity=[0, 0, 1])]),
    # group: TEXT key with an UNSORTED dictionary and a partially NULL measure
    ("group", "group_text_key_mixed_null_measure",
     {"keys": ["t"], "aggs": {"v": ["sum", "count"]}},
     [Column("t", "text", [0, 1, 0, 1], dictionary=["y", "x"]),
      Column("v", "int32", [1, 2, 3, 4], validity=[1, 0, 1, 0])]),
    # group: int64 measure with an all-NULL group - exact int64 sum lane
    ("group", "group_i64_measure_all_null",
     {"keys": ["k"], "aggs": {"v": ["sum", "count"]}},
     [Column("k", "int64", [2 ** 40, 2 ** 40, 2 ** 40 + 1]),
      Column("v", "int64", [0, 0, 7], validity=[0, 0, 1])]),
    # group: bool measure, all-NULL group - sum 0, count 0, mean NaN,
    # min/max NaN in f64
    ("group", "group_bool_all_null_measure",
     {"keys": ["k"], "aggs": {"b": ["sum", "count", "mean", "min", "max"]}},
     [Column("k", "int32", [1, 1, 2]),
      Column("b", "bool", [1, 0, 1], validity=[0, 0, 1])]),
    # group: float32 min with an empty group promotes to float64
    ("group", "group_f32_empty_min",
     {"keys": ["k"], "aggs": {"f": ["min"], "w": ["count"]}},
     [Column("k", "int32", [1, 2]),
      Column("f", "float32", [1.5, 2.5], validity=[1, 0]),
      Column("w", "int32", [1, 2])]),
    # group: signed zero - the SECOND operand wins ties (np.minimum.reduceat)
    ("group", "group_signed_zero",
     {"keys": ["k"], "aggs": {"z": ["min", "max"]}},
     [Column("k", "int32", [1, 1, 2, 2]),
      Column("z", "float64", [0.0, -0.0, -0.0, 0.0])]),
    # group: signed lexicographic composite order (owner contract)
    ("group", "group_composite_signed",
     {"keys": ["a", "b"], "aggs": {"v": ["sum"]}},
     [Column("a", "int32", [-2, -1, 0, 1]),
      Column("b", "int32", [10, -5, 3, -8]),
      Column("v", "int32", [1, 2, 3, 4])]),
    # group: INT32_MIN/MAX in both components
    ("group", "group_composite_bounds",
     {"keys": ["a", "b"], "aggs": {"v": ["sum", "count"]}},
     [Column("a", "int32", [I32_MIN, 0, I32_MAX, I32_MIN]),
      Column("b", "int32", [I32_MAX, I32_MIN, 0, I32_MIN]),
      Column("v", "int32", [1, 2, 3, 4])]),
    # group: mixed int32/int64/text composite keys
    ("group", "group_composite_mixed",
     {"keys": ["a", "l", "t"], "aggs": {"v": ["sum", "count"]}},
     [Column("a", "int32", [-1, 2, -1, 2]),
      Column("l", "int64", [5, -5, 5, -5]),
      Column("t", "text", [1, 0, 1, 0], dictionary=["x", "y"]),
      Column("v", "int32", [1, 2, 3, 4])]),
    # group: same logical text keys, different (sorted) dictionary codes
    ("group", "group_text_key_alt_dict",
     {"keys": ["t"], "aggs": {"v": ["sum", "count"]}},
     [Column("t", "text", [2, 0, 1, 2], dictionary=["A", "a", "b"]),
      Column("v", "int32", [1, 2, 3, 4])]),
    # group: text key with an UNSORTED dictionary - order follows the text
    # VALUE and the grouped column is normalized to the sorted dictionary
    ("group", "group_text_key_unsorted_dict",
     {"keys": ["t"], "aggs": {"v": ["sum", "count"]}},
     [Column("t", "text", [0, 1, 0], dictionary=["b", "a"]),
      Column("v", "int32", [1, 2, 3])]),
    # group: empty input with a TEXT key whose dictionary is unsorted
    ("group", "group_empty_text_key",
     {"keys": ["t"], "aggs": {"v": ["sum"]}},
     [Column("t", "text", [], dictionary=["b", "a"]),
      Column("v", "int32", [])]),
    # group: int64 sums at the 2^53 boundary
    ("group", "group_i64_2p53",
     {"keys": ["k"], "aggs": {"v": ["sum", "count"]}},
     [Column("k", "int32", [1, 1, 1, 2, 2]),
      Column("v", "int64", [2 ** 53 - 1, 1, 1, 2 ** 53, 2 ** 53 + 1])]),
    # group: int64 sum wraps at both ends
    ("group", "group_i64_bounds",
     {"keys": ["k"], "aggs": {"v": ["sum", "count"]}},
     [Column("k", "int32", [1, 1, 1, 2, 2, 2]),
      Column("v", "int64", [I64_MAX, 1, 2, I64_MIN, -1, -2])]),
    # group: int64 sums with NULLs and two measures
    ("group", "group_i64_multi",
     {"keys": ["k"], "aggs": {"v": ["sum", "count", "mean"],
                             "w": ["sum", "count"]}},
     [Column("k", "int32", [1, 1, 2, 2, 1]),
      Column("v", "int64", [2 ** 60, 2 ** 60 + 1, I64_MAX, 1, 5],
             validity=[1, 1, 1, 0, 1]),
      Column("w", "int64", [1, 2, 3, 4, 5])]),
    # join: inner keeps probe order; left adds the valid mask
    ("join", "join_inner", {"how": "inner"},
     [Column("left_keys", "int32", [3, 1, 2, 5]),
      Column("left_values", "int32", [30, 10, 20, 50]),
      Column("right_keys", "int32", [1, 2, 3]),
      Column("right_values", "int32", [100, 200, 300])]),
    ("join", "join_left", {"how": "left"},
     [Column("left_keys", "int32", [3, 1, 2, 5]),
      Column("left_values", "int32", [30, 10, 20, 50]),
      Column("right_keys", "int32", [1, 2, 3]),
      Column("right_values", "int32", [100, 200, 300])]),
    # join: NULL rows on both sides never match
    ("join", "join_null_keys", {"how": "left"},
     [Column("left_keys", "int32", [3, 1, 2], validity=[1, 0, 1]),
      Column("left_values", "int32", [30, 10, 20]),
      Column("right_keys", "int32", [1, 2, 3], validity=[1, 0, 1]),
      Column("right_values", "int32", [100, 200, 300])]),
    # join: int64 keys at the boundaries
    ("join", "join_i64_keys", {"how": "inner"},
     [Column("left_keys", "int64", [I64_MAX, I64_MIN, 7]),
      Column("left_values", "int32", [1, 2, 3]),
      Column("right_keys", "int64", [I64_MIN, I64_MAX]),
      Column("right_values", "int32", [20, 10])]),
    # join: empty build side on the left lane
    ("join", "join_empty_build_left", {"how": "left"},
     [Column("left_keys", "int32", [1, 2]),
      Column("left_values", "int32", [10, 20]),
      Column("right_keys", "int32", []),
      Column("right_values", "int32", [])]),
    # lookup: positions, hit, k
    ("lookup", "lookup_basic", {},
     [Column("build", "int32", [30, 10, 20]),
      Column("probe", "int32", [10, 20, 99, 30])]),
    ("lookup", "lookup_nulls", {},
     [Column("build", "int32", [30, 10, 20], validity=[1, 0, 1]),
      Column("probe", "int32", [10, 20, 30], validity=[1, 0, 1])]),
    ("lookup", "lookup_empty_build", {},
     [Column("build", "int32", []),
      Column("probe", "int32", [1, 2])]),
    # lookup: int64 keys end to end (S11 Block 1) - above 2^31 and 2^32, the
    # int64 extremes, beyond float64 exactness, NULL sides and empty sides
    ("lookup", "lookup_i64_extremes", {},
     [Column("build", "int64", [I64_MAX, 0, 2 ** 53 + 1, I64_MIN, 2 ** 32]),
      Column("probe", "int64", [2 ** 53 + 1, 2 ** 53, I64_MIN, 0, 7,
                               I64_MAX, 2 ** 32, 2 ** 32])]),
    ("lookup", "lookup_i64_nulls", {},
     [Column("build", "int64", [30, 10, 20], validity=[1, 0, 1]),
      Column("probe", "int64", [10, 20, 30], validity=[1, 0, 1])]),
    ("lookup", "lookup_i64_empty_build", {},
     [Column("build", "int64", []), Column("probe", "int64", [1, 2])]),
    ("lookup", "lookup_i64_empty_probe", {},
     [Column("build", "int64", [1, 2]), Column("probe", "int64", [])]),
    # text expressions (S11 Block 2): code points, Unicode, empty, NULL
    ("text", "text_len_unicode",
     {"fn": "length", "needle": None, "source": "t", "out": "o"}, [TEXT_U]),
    ("text", "text_contains_unicode",
     {"fn": "contains", "needle": "é", "source": "t", "out": "o"}, [TEXT_U]),
    ("text", "text_startswith_unicode",
     {"fn": "startswith", "needle": "😀", "source": "t", "out": "o"}, [TEXT_U]),
    ("text", "text_endswith",
     {"fn": "endswith", "needle": "x", "source": "t", "out": "o"}, [TEXT_U]),
    ("text", "text_equals_empty",
     {"fn": "equals", "needle": "", "source": "t", "out": "o"}, [TEXT_U]),
    ("text", "text_equals_hit",
     {"fn": "equals", "needle": "abc", "source": "t", "out": "o"}, [TEXT_U]),
    # ---- S14 Block 8: a text expression AFTER a row-space change ----------
    # The dictionary rides the codes through sort/filter/slice, so the answer
    # is the CURRENT rows' values, decoded through the column's OWN (unsorted
    # here) dictionary - never the source order and never another dictionary.
    ("text", "text_len_after_sort",
     {"fn": "length", "needle": None, "source": "t", "out": "o",
      "pre": {"op": "sort", "keys": ["r"]}},
     [TEXT_U, Column("r", "int32", [30, 10, 20, 40, 50])]),
    ("text", "text_contains_after_filter",
     {"fn": "contains", "needle": "é", "source": "t", "out": "o",
      "pre": {"op": "filter",
              "predicate": {"source": "r", "op": ">", "value": 15}}},
     [TEXT_U, Column("r", "int32", [5, 15, 25, 35, 45])]),
    ("text", "text_eq_after_slice",
     {"fn": "equals", "needle": "", "source": "t", "out": "o",
      "pre": {"op": "slice", "limit": 3, "offset": 1}}, [TEXT_U]),
    ("text", "text_starts_unsorted_dict_after_sort",
     {"fn": "startswith", "needle": "a", "source": "t", "out": "o",
      "pre": {"op": "sort", "keys": ["t"]}},
     [Column("t", "text", [0, 1, 0, 2], dictionary=["m", "a", "z"]),
      Column("r", "int32", [4, 3, 2, 1])]),
    ("text", "text_endswith_after_sort",
     {"fn": "endswith", "needle": "x", "source": "t", "out": "o",
      "pre": {"op": "sort", "keys": ["r"], "desc": True}},
     [Column("t", "text", [0, 1, 2, 1], dictionary=["qx", "x", ""]),
      Column("r", "int32", [1, 2, 3, 4])]),
    # unique (S11 Block 3): i32, i64 extremes, NULL rows
    ("unique", "unique_i32", {"source": "k", "out": "k"},
     [Column("k", "int32", [3, 1, 3, 2, 1])]),
    ("unique", "unique_i64_extremes", {"source": "k", "out": "k"},
     [Column("k", "int64", [I64_MAX, I64_MIN, 0, 2 ** 53 + 1, 0])]),
    ("unique", "unique_nulls", {"source": "k", "out": "k"},
     [Column("k", "int32", [7, 7, 5, 9], validity=[1, 0, 1, 1])]),
    # rolling: every aggregate over the lanes, NULLs, NaN and the head
    ("rolling", "rolling_sum_i32_nulls",
     {"agg": "sum", "window": 3, "min_periods": 1, "source": "v", "out": "o"},
     [Column("v", "int32", [1, 2, 3, 4, 5], validity=[1, 0, 1, 1, 1])]),
    ("rolling", "rolling_sum_i64_exact",
     {"agg": "sum", "window": 2, "min_periods": 1, "source": "v", "out": "o"},
     [Column("v", "int64", [2 ** 60, 2 ** 60 + 1, 1])]),
    ("rolling", "rolling_sum_f32",
     {"agg": "sum", "window": 2, "min_periods": 1, "source": "v", "out": "o"},
     [Column("v", "float32", [1.5, 2.5, 3.5])]),
    ("rolling", "rolling_sum_f64_nan",
     {"agg": "sum", "window": 2, "min_periods": 1, "source": "v", "out": "o"},
     [Column("v", "float64", [1.0, float("nan"), 3.0, 4.0])]),
    ("rolling", "rolling_mean_f64",
     {"agg": "mean", "window": 2, "min_periods": 2, "source": "v", "out": "o"},
     [Column("v", "float64", [1.0, 2.0, 3.0, 4.0])]),
    ("rolling", "rolling_min_i32",
     {"agg": "min", "window": 2, "min_periods": 1, "source": "v", "out": "o"},
     [Column("v", "int32", [3, 1, 2])]),
    ("rolling", "rolling_max_f64_nan",
     {"agg": "max", "window": 3, "min_periods": 1, "source": "v", "out": "o"},
     [Column("v", "float64", [1.0, float("nan"), 3.0])]),
    # rolling: float32 coverage for mean/min/max/stddev too
    ("rolling", "rolling_mean_f32",
     {"agg": "mean", "window": 2, "min_periods": 1, "source": "v", "out": "o"},
     [Column("v", "float32", [1.0, 2.0, 4.0])]),
    ("rolling", "rolling_min_f32",
     {"agg": "min", "window": 2, "min_periods": 1, "source": "v", "out": "o"},
     [Column("v", "float32", [3.0, 1.0, 2.0])]),
    ("rolling", "rolling_stddev_f32",
     {"agg": "stddev", "window": 3, "min_periods": 1, "source": "v", "out": "o"},
     [Column("v", "float32", [1.0, 2.0, 3.0])]),
    ("rolling", "rolling_stddev_f64",
     {"agg": "stddev", "window": 4, "min_periods": 2, "source": "v", "out": "o"},
     [Column("v", "float64", [1.0, 2.0, 3.0, 4.0])]),
    ("rolling", "rolling_stddev_i32",
     {"agg": "stddev", "window": 3, "min_periods": 1, "source": "v", "out": "o"},
     [Column("v", "int32", [1, 2, 3])]),
    ("rolling", "rolling_min_periods_head",
     {"agg": "sum", "window": 3, "min_periods": 3, "source": "v", "out": "o"},
     [Column("v", "int32", [1, 2, 3])]),
    ("rolling", "rolling_empty",
     {"agg": "mean", "window": 3, "min_periods": 2, "source": "v", "out": "o"},
     [Column("v", "float64", [])]),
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
    # reduce: NaN is skipped, all-NULL mean is NaN, std (ddof 0), min with a
    # NaN, bool sum stays exact int64, int64 boundary max
    ("reduce", "reduce_sum_f64_nan", {"op": "sum", "source": "d"},
     [Column("d", "float64", [1.0, float("nan"), 3.0, -0.5])]),
    ("reduce", "reduce_mean_all_null", {"op": "mean", "source": "i"},
     [Column("i", "int32", [1, 2], validity=[0, 0])]),
    ("reduce", "reduce_std", {"op": "std", "source": "d"},
     [Column("d", "float64", [1.0, 2.0, 4.0, 8.0])]),
    ("reduce", "reduce_min_f64_nan", {"op": "min", "source": "d"},
     [Column("d", "float64", [float("nan"), 3.0, -1.0])]),
    ("reduce", "reduce_sum_bool", {"op": "sum", "source": "b"},
     [Column("b", "bool", [1, 0, 1, 1])]),
    ("reduce", "reduce_max_i64", {"op": "max", "source": "l"},
     [Column("l", "int64", [2 ** 63 - 1, -(2 ** 63), 5])]),
    # ---- isin (S12): dictionary membership over int32 codes ---------------
    # The public isin resolves needle strings against the column's OWN
    # dictionary into ranks; the node stores only {d, ranks}. A valid row is
    # a hit iff its decoded value is in the needle set; a NULL row stays
    # UNKNOWN (data 0, validity 0). `replay: ir` marks the empty needle set,
    # which the PUBLIC facade refuses but the IR node defines.
    ("isin", "isin_basic",
     {"source": "t", "needles": ["a", "c"], "out": "o"}, [ISIN_TEXT]),
    ("isin", "isin_no_dictionary_hit",
     {"source": "t", "needles": ["zzz"], "out": "o"}, [ISIN_TEXT]),
    ("isin", "isin_nulls",
     {"source": "t", "needles": ["a", "b"], "out": "o"}, [ISIN_NULLS]),
    ("isin", "isin_duplicate_needles",
     {"source": "t", "needles": ["b", "b", "a", "a"], "out": "o"},
     [ISIN_TEXT]),
    ("isin", "isin_empty_needles_ir",
     {"source": "t", "needles": [], "out": "o", "replay": "ir"},
     [ISIN_TEXT]),
    ("isin", "isin_empty_column",
     {"source": "t", "needles": ["a"], "out": "o"},
     [Column("t", "text", [], dictionary=["a"])]),
    ("isin", "isin_empty_dictionary",
     {"source": "t", "needles": ["a"], "out": "o"},
     [Column("t", "text", [0, 0], validity=[0, 0], dictionary=[])]),
    ("isin", "isin_empty_strings",
     {"source": "t", "needles": [""], "out": "o"},
     [Column("t", "text", [0, 0], validity=[1, 0], dictionary=[""])]),
    ("isin", "isin_unicode",
     {"source": "t", "needles": ["😀", "é", ""], "out": "o"}, [ISIN_UNICODE]),
    ("isin", "isin_mixed_present_absent",
     {"source": "t", "needles": ["zzz", "a"], "out": "o"}, [ISIN_TEXT]),
    ("isin", "isin_after_filter",
     {"source": "t", "needles": ["c", "a"], "out": "o"},
     [Column("t", "text", [2, 0, 2], dictionary=["a", "b", "c"])]),
    ("isin", "isin_after_sort_slice",
     {"source": "t", "needles": ["b", "c"], "out": "o"},
     [Column("t", "text", [2, 0, 1], validity=[1, 1, 0],
             dictionary=["a", "b", "c"])]),
    ("isin", "isin_k64",
     {"source": "t", "needles": [f"v{i}" for i in range(64)], "out": "o"},
     [Column("t", "text", [0, 64, 63, 5, 99, 1], dictionary=ISIN_K64_DICT)]),
    ("isin", "isin_all_hits",
     {"source": "t", "needles": ["a", "b", "c"], "out": "o"}, [ISIN_TEXT]),
    ("isin", "isin_unsorted_dictionary",
     {"source": "t", "needles": ["a", "z"], "out": "o"}, [ISIN_UNSORTED]),
    ("isin", "isin_null_needle_error",
     {"source": "t", "needles": ["a", None], "out": "o",
      "expect_error": "NULL needle"}, [ISIN_TEXT]),
    # ---- is_null (S13): validity as a value, in every row space -----------
    # Plain: the answer is fully valid (no sidecar) even on NULL rows.
    ("is_null", "is_null_plain", {"source": "k", "out": "n"},
     [NULL_MIX, Column("v", "int32", [10, 20, 30, 40])]),
    # Row space changed by sort: the mask must follow k's rows through the
    # permutation, not the source validity. Sorted by o: k = 4,3,2,1 ->
    # validity 0,1,0,1 -> n = 1,0,1,0 (the source mask was 0,1,0,1).
    ("is_null", "is_null_after_sort",
     {"source": "k", "out": "n", "pre": {"op": "sort", "keys": ["o"]}},
     [NULL_MIX, NULL_SORT_KEY]),
    # ... by filter: kept rows are v > 10 -> k = 2,3,4 (validity 0,1,0).
    ("is_null", "is_null_after_filter",
     {"source": "k", "out": "n",
      "pre": {"op": "filter",
              "predicate": {"source": "v", "op": ">", "value": 10}}},
     [NULL_MIX, Column("v", "int32", [5, 15, 25, 35])]),
    # ... by slice: rows 1-2 -> k = 2,3 (validity 0,1).
    ("is_null", "is_null_after_slice",
     {"source": "k", "out": "n",
      "pre": {"op": "slice", "limit": 2, "offset": 1}}, [NULL_MIX]),
    # A mask column: NULL-ness of a boolean predicate.
    ("is_null", "is_null_on_mask", {"source": "m", "out": "n"}, [NULL_MASK]),
    # Every row NULL, no row NULL, an empty column.
    ("is_null", "is_null_all_null", {"source": "k", "out": "n"},
     [Column("k", "int32", [5, 6, 7], validity=[0, 0, 0])]),
    ("is_null", "is_null_no_null", {"source": "k", "out": "n"},
     [Column("k", "int64", [5, 6, 7])]),
    ("is_null", "is_null_empty", {"source": "k", "out": "n"},
     [Column("k", "float64", [])]),
    # TEXT: the validity sidecar is the answer; the dictionary order is
    # irrelevant (this one is unsorted on purpose).
    ("is_null", "is_null_text", {"source": "t", "out": "n"},
     [Column("t", "text", [0, 1, 2], validity=[1, 0, 1],
             dictionary=["b", "a", "c"])]),
    # ---- datetime (S14 Block 3): calendar fields of a timestamp ----------
    # 2024-01-02T... , 1969-12-31T23:59:59.5, 2000-02-29 (leap), NULL, epoch.
    ("datetime", "datetime_year",
     {"source": "ts", "out": "y", "component": "year"}, [DT_MIX]),
    ("datetime", "datetime_month",
     {"source": "ts", "out": "mo", "component": "month"}, [DT_MIX]),
    ("datetime", "datetime_day",
     {"source": "ts", "out": "d", "component": "day"}, [DT_MIX]),
    ("datetime", "datetime_hour",
     {"source": "ts", "out": "h", "component": "hour"}, [DT_MIX]),
    ("datetime", "datetime_minute",
     {"source": "ts", "out": "mi", "component": "minute"}, [DT_MIX]),
    ("datetime", "datetime_second",
     {"source": "ts", "out": "se", "component": "second"}, [DT_MIX]),
    # The answer is read in the CURRENT row space: sorted by v, the calendar
    # fields must follow the permuted rows, not the source order.
    ("datetime", "datetime_after_sort",
     {"source": "ts", "out": "y", "component": "year",
      "pre": {"op": "sort", "keys": ["v"]}},
     [DT_MIX, Column("v", "int32", [30, 10, 20, 40, 50])]),
    # ---- statistical aggregates (S14 Block 6) ----------------------------
    # group var/std, ddof 0 (the project default) over an int measure with
    # NULLs: a group with one observation has var 0, an all-NULL group NaN.
    ("group", "group_var_std_i32",
     {"keys": ["k"], "aggs": {"v": ["var", "std", "count"]}, "ddof": 0},
     [Column("k", "int32", [1, 1, 1, 2, 2, 3]),
      Column("v", "int32", [1, 2, 4, 10, 12, 7], validity=[1, 1, 1, 1, 1, 0])]),
    # ... ddof 1, float measure with a NaN (skipped) and an empty group:
    # k <= ddof answers NaN.
    ("group", "group_var_std_f64_ddof1",
     {"keys": ["k"], "aggs": {"d": ["var", "std"]}, "ddof": 1},
     [Column("k", "int32", [2, 1, 2, 1, 3]),
      Column("d", "float64", [1.5, 2.0, float("nan"), 4.0, 0.0],
             validity=[1, 1, 1, 1, 0])]),
    # ... int64 measure above 2^53: the exact-moments lane.
    ("group", "group_var_i64_exact",
     {"keys": ["k"], "aggs": {"l": ["var", "std"]}},
     [Column("k", "int32", [1, 1, 2, 2]),
      Column("l", "int64", [2 ** 60, 2 ** 60 + 2, I64_MAX, I64_MIN])]),
    # reduce median: odd (middle value), even (exact midpoint), NaN + NULL
    # skipped, int64 above 2^53, and an all-NULL column (NaN).
    ("reduce", "reduce_median_i32_odd", {"op": "median", "source": "i"},
     [Column("i", "int32", [3, 1, 2])]),
    ("reduce", "reduce_median_i32_even", {"op": "median", "source": "i"},
     [Column("i", "int32", [4, 1, 3, 2])]),
    ("reduce", "reduce_median_f64_gaps", {"op": "median", "source": "d"},
     [Column("d", "float64", [1.0, float("nan"), 5.0, 3.0, 0.0],
             validity=[1, 1, 1, 0, 1])]),
    ("reduce", "reduce_median_i64_boundary", {"op": "median", "source": "l"},
     [Column("l", "int64", [I64_MAX, I64_MIN, 2 ** 53 + 1, -(2 ** 53) - 1])]),
    ("reduce", "reduce_median_all_null", {"op": "median", "source": "i"},
     [Column("i", "int32", [7, 8], validity=[0, 0])]),
]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = []
    for op, fid, params, inputs in CASES:
        if params.get("expect_error"):
            # An error record pins a REFUSAL: no outputs, and the generator
            # itself must see the named error (never a silent value).
            try:
                run_case(op, params, inputs)
            except ValueError as e:
                if params["expect_error"] not in str(e):
                    raise AssertionError(
                        f"{fid}: refusal {e!r} does not name "
                        f"{params['expect_error']!r}") from None
            else:
                raise AssertionError(f"{fid}: expected a refusal, none raised")
            outputs = []
        else:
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
