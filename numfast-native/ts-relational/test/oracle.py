# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""Independent oracle for the relational S3 contract.

It implements the documented NumFast semantics EXPLICITLY over Python
values (integers are exact, floats are IEEE doubles, float32 rounds through
struct) so it never calls NumFast, its Rust kernels, or NumPy. Goldens are
generated from this file once and then checked in: the Node runtime is
compared against them, never against another NumFast runtime.
"""
import math
import struct

I32_MIN, I32_MAX = -(2 ** 31), 2 ** 31 - 1
I64_MIN, I64_MAX = -(2 ** 63), 2 ** 63 - 1

#: dtype promotion rank, the same lattice the CPU driver uses via NumPy
_RANK = {"bool": 0, "int32": 1, "int64": 2, "float32": 3, "float64": 4}


def promote(a, b):
    if a == "text" or b == "text":
        return "text"
    if a == "float32" and b not in ("float32", "bool"):
        return "float64"
    if b == "float32" and a not in ("float32", "bool"):
        return "float64"
    return max((a, b), key=lambda d: _RANK[d])


def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def wrap_i32(x):
    return (int(x) + 2 ** 31) % 2 ** 32 - 2 ** 31


def wrap_i64(x):
    return (int(x) + 2 ** 63) % 2 ** 64 - 2 ** 63


def astype_float_to_int(v, bits):
    """NumPy `astype(intN)` from float64 (x86 cvttsd2si): NaN/Inf/out of range
    answer the target's INT_MIN, in-range truncates toward zero."""
    lo, hi = (-(2 ** 31), 2 ** 31) if bits == 32 else (-(2 ** 63), 2 ** 63)
    if v != v or v in (math.inf, -math.inf) or not (lo <= v < hi):
        return lo
    return int(v)  # truncates toward zero


def astype(value, dtype):
    """NumPy astype between the value lanes."""
    if dtype == "bool":
        if isinstance(value, float) and value != value:
            return 1  # NaN is truthy
        return 1 if value != 0 else 0
    if dtype == "int32":
        if isinstance(value, float):
            return astype_float_to_int(value, 32)
        return wrap_i32(value)
    if dtype == "int64":
        if isinstance(value, float):
            return astype_float_to_int(value, 64)
        return wrap_i64(value)
    if dtype == "float32":
        return f32(float(value))
    return float(value)  # float64


def value_of(dtype, v):
    """The Python value a lane element holds (bool is 0/1 in storage)."""
    if dtype == "bool":
        return bool(v)
    return v


def _is_int(dtype):
    return dtype in ("int32", "int64")


def _is_float(dtype):
    return dtype in ("float32", "float64")


def valid_mask(col):
    return col.validity if col.validity is not None else [1] * col.rows


# --------------------------------------------------------------------- map

def map_values(a_dtype, a, b_dtype, b, fn):
    """One map lane list. `b_dtype` may be 'scalar-int'/'scalar-float'."""
    scalar = b_dtype in ("scalar-int", "scalar-float")
    if scalar:
        kind = "int32" if b_dtype == "scalar-int" else "float64"
        # NumPy value-based casting: an int scalar keeps the array lane and a
        # float scalar stays in a float32 lane for add/sub/mul/floor/mod.
        if b_dtype == "scalar-int":
            p = a_dtype
        elif a_dtype == "float32":
            p = "float32"
        else:
            p = promote(a_dtype, kind)
    else:
        p = promote(a_dtype, b_dtype)
    out = []
    for i, av in enumerate(a):
        bv = b if scalar else b[i]
        if fn in ("add", "sub", "mul"):
            x = _arith(p, fn, float(av) if p.startswith("float") else av,
                       float(bv) if p.startswith("float") else bv)
            if p.startswith("float"):
                x = astype(x, p)
            out.append(astype(x, a_dtype))
        elif fn in ("div", "pow"):
            q = (float(av) / float(bv)) if fn == "div" else float(av) ** float(bv)
            if _is_int(a_dtype):
                out.append(astype(float(_rint(q)), a_dtype))
            elif a_dtype == "float32":
                out.append(q)  # f32 div/pow widen to f64
            else:
                out.append(q)
        elif fn in ("floor_div", "mod"):
            if _is_int(p):
                x = _int_div(p, av, bv, fn)
            else:
                x = _float_div(p, av, bv, fn)
            out.append(astype(x, p))
        else:
            raise ValueError(f"oracle: unknown map fn {fn!r}")
    return out


def _rint(x):
    """np.rint: round half to even."""
    if x != x or x in (math.inf, -math.inf):
        return x
    return float(round(x))  # Python round() on floats is half-to-even


def _arith(p, fn, a, b):
    if fn == "add":
        return a + b
    if fn == "sub":
        return a - b
    return a * b


def _int_div(p, a, b, fn):
    if b == 0:
        return 0
    q = a // b  # Python floor
    r = a - q * b
    return q if fn == "floor_div" else r


def _float_div(p, a, b, fn):
    a, b = float(a), float(b)
    if fn == "floor_div":
        if b == 0.0:
            return a / b
        if not math.isfinite(a):
            return math.nan
        if not math.isfinite(b):
            m = math.fmod(a, b)
            d = (a - m) / b
            if m != 0.0 and (b < 0.0) != (m < 0.0):
                d -= 1.0
            return d
        return math.floor(a / b)
    if b == 0.0 or not math.isfinite(a):
        return math.nan
    m = math.fmod(a, b)
    if m != 0.0:
        return m + b if (b < 0.0) != (m < 0.0) else m
    return math.copysign(0.0, b)


# --------------------------------------------------------------- compare

def compare_values(a_dtype, a, b_dtype, b, op, scalar=False):
    p = promote(a_dtype, b_dtype)
    out = []
    for i, av in enumerate(a):
        bv = b if scalar else b[i]
        x, y = _cmp_pair(p, av, bv)
        out.append(1 if _cmp(x, y, op) else 0)
    return out


def _cmp_pair(p, a, b):
    if p == "bool":
        return bool(a), bool(b)
    if p.startswith("float"):
        return astype(a, p), astype(b, p)
    return int(a), int(b)


def _cmp(x, y, op):
    if op == "==":
        return x == y
    if op == "!=":
        return x != y
    if op == "<":
        return x < y
    if op == "<=":
        return x <= y
    if op == ">":
        return x > y
    return x >= y


# ------------------------------------------------------------------ mask

def mask_values(a, va, b, vb, op):
    out, ov = [], []
    for i in range(len(a)):
        x, y = a[i] != 0, b[i] != 0
        if op == "and":
            out.append(1 if (x and y) else 0)
            known = (va[i] and not x) or (vb[i] and not y) or (va[i] and vb[i])
        else:
            out.append(1 if (x or y) else 0)
            known = (va[i] and x) or (vb[i] and y) or (va[i] and vb[i])
        ov.append(1 if known else 0)
    return out, ov


def mask_not(a, va):
    return [0 if x else 1 for x in a], list(va)


# ----------------------------------------------------------------- where

def where_values(mask, mv, t, tv, f, fv, t_dtype, f_dtype):
    p = promote(t_dtype, f_dtype)
    out, ov = [], []
    for i in range(len(mask)):
        pick_t = mask[i] != 0 and mv[i] != 0
        if pick_t:
            out.append(astype(t[i], p))
            ov.append(tv[i])
        else:
            out.append(astype(f[i], p))
            ov.append(fv[i])
    return out, ov


# ---------------------------------------------------------------- filter

def filter_rows(cols, mask, mask_valid):
    keep = [i for i in range(len(mask))
            if mask[i] != 0 and (mask_valid is None or mask_valid[i])]
    out = []
    for col in cols:
        v = valid_mask(col)
        out.append(type(col)(
            col.name, col.dtype, [col.values[i] for i in keep],
            [v[i] for i in keep] if col.validity is not None else None,
            col.dictionary))
    return out


# ------------------------------------------------------------------ sort

def sort_perm(key, key_valid, desc=False):
    n = key.rows
    valid = key_valid if key_valid is not None else [1] * n
    idx = list(range(n))

    def sortable(i):
        v = key.values[i]
        if key.dtype in ("float32", "float64"):
            return (1 if v != v else 0, v)  # NaN last ascending
        return (1, v)

    valid_idx = [i for i in idx if valid[i]]
    invalid_idx = [i for i in idx if not valid[i]]
    valid_idx.sort(key=sortable)  # ascending; NaN last
    if desc:
        # The CPU driver's _stable_desc_idx reverses GROUPS of equal keys and
        # keeps the input order inside each group (NaN group included).
        groups = []
        for i in valid_idx:
            if groups and _same_key(key.values[groups[-1][0]], key.values[i]):
                groups[-1].append(i)
            else:
                groups.append([i])
        valid_idx = [i for g in reversed(groups) for i in g]
    return valid_idx + invalid_idx


def _same_key(a, b):
    if isinstance(a, float) and isinstance(b, float) and a != a and b != b:
        return True
    return a == b


def gather_cols(cols, perm):
    out = []
    for col in cols:
        v = valid_mask(col)
        out.append(type(col)(
            col.name, col.dtype, [col.values[i] for i in perm],
            [v[i] for i in perm] if col.validity is not None else None,
            col.dictionary))
    return out


# --------------------------------------------------------- cumsum/shift

def cumsum_values(dtype, a, va):
    if dtype == "int32":
        acc, out = 0, []
        for i, x in enumerate(a):
            acc = wrap_i32(acc + (x if va[i] else 0))
            out.append(acc)
    elif dtype == "float32":
        acc, out = 0.0, []
        for i, x in enumerate(a):
            acc = f32(acc + (x if va[i] else 0.0))
            out.append(acc)
    elif dtype == "float64":
        acc, out = 0.0, []
        for i, x in enumerate(a):
            acc = acc + (x if va[i] else 0.0)
            out.append(acc)
    else:
        raise ValueError(f"oracle: cumsum over {dtype} is refused by the contract")
    return out, list(va)


def shift_values(dtype, a, va, periods):
    n = len(a)
    fill = 0 if _is_int(dtype) or dtype == "bool" else 0.0
    out = [fill] * n
    ov = [0] * n
    if periods < n:
        out[periods:] = a[:n - periods]
        ov[periods:] = va[:n - periods]
    if periods == 0:
        return list(a), list(va)
    return out, ov


# ---------------------------------------------------------------- reduce

def reduce_value(dtype, a, va, op, ddof=0):
    obs = [(v, va[i]) for i, v in enumerate(a) if va[i]]
    if _is_float(dtype):
        obs = [(v, m) for (v, m) in obs if not (v != v)]
    vals = [v for (v, _) in obs]
    if op == "count":
        return len(vals)
    if op == "sum":
        if _is_int(dtype) or dtype == "bool":
            return wrap_i64(sum(int(v) for v in vals))
        return math.fsum(vals)
    if op == "mean":
        return math.fsum(vals) / len(vals) if vals else math.nan
    if op == "min":
        return min(vals) if vals else math.nan
    if op == "max":
        return max(vals) if vals else math.nan
    if op in ("var", "std"):
        if not vals or len(vals) <= ddof:
            return math.nan
        mean = math.fsum(vals) / len(vals)
        var = math.fsum((v - mean) ** 2 for v in vals) / (len(vals) - ddof)
        return math.sqrt(var) if op == "std" else var
    raise ValueError(f"oracle: unknown reduce op {op!r}")
