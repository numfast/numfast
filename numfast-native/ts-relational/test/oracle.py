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

def scalar_lane(value, other=None):
    """Lane of a scalar literal (S14 contract section 3)."""
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, int):
        if I32_MIN <= value <= I32_MAX:
            return "int32"
        if I64_MIN <= value <= I64_MAX:
            return "int64"
        raise ValueError(f"oracle: integer literal {value} fits no value lane")
    if isinstance(value, float):
        if other == "float32" and f32(value) == value:
            return "float32"
        return "float64"
    raise ValueError(f"oracle: non-numeric scalar {value!r}")


def map_lane(a_dtype, b_dtype, b):
    """Result lane of one map operand pair (S14 promotion contract)."""
    if b_dtype in ("scalar-int", "scalar-float"):
        return promote(a_dtype, scalar_lane(b, a_dtype))
    return promote(a_dtype, b_dtype)


def map_values(a_dtype, a, b_dtype, b, fn):
    """One map lane list. `b_dtype` may be 'scalar-int'/'scalar-float'.

    S14 contract: the result lane is the promotion matrix; an integer source
    is never rounded back after add/sub/mul, and truediv is always float64.
    """
    scalar = b_dtype in ("scalar-int", "scalar-float")
    p = map_lane(a_dtype, b_dtype, b)
    out = []
    for i, av in enumerate(a):
        bv = b if scalar else b[i]
        if fn in ("add", "sub", "mul"):
            x = _arith(p, fn, astype(av, p), astype(bv, p))
            out.append(astype(x, p))
        elif fn == "div":
            # truediv promotes both operands to float64 (contract section 4).
            out.append(float(astype(av, "float64")) / float(astype(bv, "float64")))
        elif fn == "pow":
            q = float(astype(av, p)) ** float(astype(bv, p))
            out.append(astype(float(_rint(q)), p) if _is_int(p) else q)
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

def _sort_value(col, i):
    """The orderable value of row i: TEXT by its string VALUE, never the code."""
    v = col.values[i]
    if col.dtype in ("float32", "float64"):
        return (1 if v != v else 0, v)  # NaN last ascending
    if col.dtype == "text":
        return (0, col.dictionary[v])
    return (0, v)


def _same_sort_value(col, i, j):
    a, b = col.values[i], col.values[j]
    if col.dtype == "text":
        a, b = col.dictionary[a], col.dictionary[b]
    return _same_key(a, b)


def _sort_pass(col, indices, desc):
    """One stable pass of one key over `indices` (the CPU driver's rule)."""
    ordered = sorted(indices, key=lambda i: _sort_value(col, i))
    if not desc:
        return ordered
    # Descending is the stable inverse: reverse GROUPS of equal keys and keep
    # the input order inside each group (NaN group included).
    groups = []
    for i in ordered:
        if groups and _same_sort_value(col, groups[-1][0], i):
            groups[-1].append(i)
        else:
            groups.append([i])
    return [i for g in reversed(groups) for i in g]


def sort_perm(key, key_valid, desc=False):
    n = key.rows
    valid = key_valid if key_valid is not None else [1] * n
    valid_idx = [i for i in range(n) if valid[i]]
    invalid_idx = [i for i in range(n) if not valid[i]]
    return _sort_pass(key, valid_idx, desc) + invalid_idx


def sort_perm_multi(columns, keys, descs):
    """Lexicographic stable permutation of several keys, the pinned contract.

    key[0] is major; each key has its own direction; a row whose value is NULL
    in AT LEAST ONE key is unsortable and goes LAST in input order (once,
    independent of any desc); TEXT orders by the string value.
    """
    n = columns[0].rows
    by_name = {c.name: c for c in columns}
    key_cols = [by_name[k] for k in keys]
    valid = [all(valid_mask(kc)[i] for kc in key_cols) for i in range(n)]
    idx = [i for i in range(n) if valid[i]]
    for kc, desc in zip(reversed(key_cols), reversed(descs)):
        idx = _sort_pass(kc, idx, desc)
    return idx + [i for i in range(n) if not valid[i]]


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
        if _is_int(dtype) or dtype == "bool":
            # Exact integer moments: a float mean loses the variance of
            # tightly clustered int64 values above 2^53 (the engine is exact).
            from fractions import Fraction
            k = len(vals)
            s = sum(int(v) for v in vals)
            q = sum(int(v) * int(v) for v in vals)
            var = Fraction(k * q - s * s, k * (k - ddof))
            return math.sqrt(float(var)) if op == "std" else float(var)
        mean = math.fsum(vals) / len(vals)
        var = math.fsum((v - mean) ** 2 for v in vals) / (len(vals) - ddof)
        return math.sqrt(var) if op == "std" else var
    if op == "median":
        if not vals:
            return math.nan
        s = sorted(vals)
        k = len(s)
        if k % 2:
            return float(s[k // 2])
        return (s[k // 2 - 1] + s[k // 2]) / 2.0
    raise ValueError(f"oracle: unknown reduce op {op!r}")


# ------------------------------------------------------------------- group

def _np_reduce(vs, op):
    """np.minimum/np.maximum reduction: the SECOND operand wins ties
    (Python's builtin min/max keep the first, which differs on signed zero)."""
    best = vs[0]
    for v in vs[1:]:
        if (v <= best) if op == "min" else (v >= best):
            best = v
    return best


def _valid(col):
    return col.validity if col.validity is not None else [1] * col.rows


def group(columns, keys, aggs, ddof=0):
    """Python contract of Chain.group, over Column lists.

    The group set is the key validity alone, whatever the number of
    measures (owner contract 2026-12-15); each measure keeps its own valid
    rows, so an existing group can have count 0 for a measure. Keys sort
    ascending (text by dictionary rank). ddof applies to var/std.
    """
    cols = {c.name: c for c in columns}
    n = columns[0].rows
    key_cols = [cols[k] for k in keys]
    measures = [(name, cols[name], tuple(ops)) for name, ops in aggs.items()]
    for kc in key_cols:
        for r, ok in enumerate(_valid(kc)):
            if not ok:
                raise ValueError(
                    f"group: key column {kc.name!r} has NULL rows; "
                    "v0 does not group NULL keys")
    # TEXT keys are ordered by their lexicographic VALUE: codes are normalized
    # to ranks in the sorted dictionary (the engine's dictionaries are
    # already sorted, so this is the identity there).
    ranks = {}
    sorted_dicts = {}
    for kc in key_cols:
        if kc.dtype == "text":
            sd = sorted(kc.dictionary)
            sorted_dicts[kc.name] = sd
            ranks[kc.name] = {v: i for i, v in enumerate(sd)}

    def norm(kc, v):
        return ranks[kc.name][kc.dictionary[v]] if kc.dtype == "text" else v

    groups = {}
    for r in range(n):
        tup = tuple(norm(kc, kc.values[r]) for kc in key_cols)
        groups.setdefault(tup, []).append(r)
    tuples = sorted(groups)
    out = []
    for i, kc in enumerate(key_cols):
        vals = [t[i] for t in tuples]
        if kc.dtype == "text":
            out.append(type(kc)(kc.name, "text", vals, None,
                                sorted_dicts[kc.name]))
        else:
            out.append(type(kc)(kc.name, "int64", vals))
    for name, mc, ops in measures:
        rows_per_group = [groups[t] for t in tuples]
        mvalid = _valid(mc)
        counts = [sum(1 for r in rs if mvalid[r]) for rs in rows_per_group]
        for op in ops:
            field = f"{name}.{op}"
            if op == "count":
                out.append(type(mc)(field, "int64", counts))
            elif op == "sum":
                if mc.dtype in ("int32", "int64"):
                    vals = [wrap_i64(sum(mc.values[r] for r in rs if mvalid[r]))
                            for rs in rows_per_group]
                    out.append(type(mc)(field, "int64", vals))
                else:
                    vals = [math.fsum(mc.values[r] for r in rs if mvalid[r])
                            for rs in rows_per_group]
                    out.append(type(mc)(field, "float64", vals))
            elif op == "mean":
                vals = []
                for rs, k in zip(rows_per_group, counts):
                    if k == 0:
                        vals.append(math.nan)
                    else:
                        total = sum(mc.values[r] for r in rs if mvalid[r])
                        vals.append(float(total) / k)
                out.append(type(mc)(field, "float64", vals))
            elif op in ("min", "max"):
                vals = []
                for rs in rows_per_group:
                    vs = [mc.values[r] for r in rs if mvalid[r]]
                    if not vs:
                        vals.append(math.nan)  # CPU _empty_as_nan, per group
                    elif (mc.dtype in ("float32", "float64")
                          and any(v != v for v in vs)):
                        vals.append(math.nan)
                    else:
                        vals.append(_np_reduce(vs, op))


                empty = any(c == 0 for c in counts)
                # an int column with any empty group becomes float64
                dtype = "float64" if empty or mc.dtype == "float64" else mc.dtype
                out.append(type(mc)(field, dtype, vals))
            elif op in ("var", "std"):
                # NaN is never an observation; a group with k <= ddof is NaN.
                vals = []
                for rs in rows_per_group:
                    vs = [mc.values[r] for r in rs if mvalid[r]]
                    if mc.dtype in ("float32", "float64"):
                        vs = [v for v in vs if not (v != v)]
                    if not vs or len(vs) <= ddof:
                        vals.append(math.nan)
                        continue
                    if mc.dtype in ("int32", "int64", "bool"):
                        from fractions import Fraction
                        k = len(vs)
                        s = sum(int(v) for v in vs)
                        q = sum(int(v) * int(v) for v in vs)
                        var = Fraction(k * q - s * s, k * (k - ddof))
                        vals.append(math.sqrt(float(var)) if op == "std"
                                    else float(var))
                        continue
                    mean = math.fsum(vs) / len(vs)
                    var = math.fsum((v - mean) ** 2 for v in vs) / (len(vs) - ddof)
                    vals.append(math.sqrt(var) if op == "std" else var)
                out.append(type(mc)(field, "float64", vals))
            elif op == "nunique":
                vals = [len({v for r in rs if mvalid[r]
                             for v in [mc.values[r]] if not (v != v)}
                            ) + (1 if any((mc.values[r] != mc.values[r])
                                         for r in rs if mvalid[r]) else 0)
                        for rs in rows_per_group]
                out.append(type(mc)(field, "int64", vals))
            else:
                raise ValueError(f"oracle: unknown group agg {op!r}")
    return out


# ------------------------------------------------------------------- join

def join(columns, how="inner"):
    """Python contract of nf.join over Column lists: one int key column,
    int32 payloads, probe order preserved, invalid rows never match."""
    c = {x.name: x for x in columns}
    lk, lv = c["left_keys"], c["left_values"]
    rk, rv = c["right_keys"], c["right_values"]
    rvalid = _valid(rk)
    build = {}
    for i in range(rk.rows):
        if not rvalid[i]:
            continue
        key = rk.values[i]
        if key in build:
            raise ValueError("join: build keys are not unique")
        build[key] = rv.values[i]
    xvalid = _valid(lk)
    keys, left, right, valid = [], [], [], []
    for i in range(lk.rows):
        match = build.get(lk.values[i]) if xvalid[i] else None
        if how == "inner":
            if match is not None:
                keys.append(lk.values[i])
                left.append(lv.values[i])
                right.append(match)
        else:
            keys.append(lk.values[i])
            left.append(lv.values[i])
            right.append(match if match is not None else 0)
            valid.append(1 if match is not None else 0)
    out = [_like(lk, "keys", keys), _like(lv, "left", left),
           _like(rv, "right", right)]
    if how == "left":
        out.append(type(lk)("valid", "bool", valid))
    return out


def _like(src, name, values):
    return type(src)(name, src.dtype if name == "keys" else "int32", values)


# ----------------------------------------------------------------- lookup

def lookup(columns):
    """Python contract of nf.lookup: positions into the sorted-unique build
    order (-1 miss), hit mask, k = distinct valid build keys."""
    c = {x.name: x for x in columns}
    build, probe = c["build"], c["probe"]
    bvalid = _valid(build)
    vals = [build.values[i] for i in range(build.rows) if bvalid[i]]
    if len(set(vals)) != len(vals):
        raise ValueError("lookup: build keys are not unique")
    uniq = sorted(set(vals))
    rank = {v: i for i, v in enumerate(uniq)}
    pvalid = _valid(probe)
    pos, hit = [], []
    for i in range(probe.rows):
        if pvalid[i] and probe.values[i] in rank:
            pos.append(rank[probe.values[i]])
            hit.append(1)
        else:
            pos.append(-1)
            hit.append(0)
    return [type(probe)("positions", "int32", pos),
            type(probe)("hit", "bool", hit),
            type(probe)("k", "int64", [len(uniq)])]


# ------------------------------------------------------------------- isin

def isin(columns, source, needles, out=None):
    """Python contract of the `isin` IR node: decoded-value set membership.

    The node semantics is TOTAL: an empty needle set answers data 0 with the
    input validity (`x in {}` is false). The public facade adds the empty-list
    refusal on top - that is a surface rule, not the node's.

    A valid row is a hit iff its decoded dictionary value is in the needle
    set; a NULL row stays UNKNOWN (data 0, validity 0) and never matches. A
    NULL needle is refused (SQL `IN (NULL)` would be a second 3VL rule).
    """
    col = next(c for c in columns if c.name == source)
    for v in needles:
        if v is None:
            raise ValueError("isin: a NULL needle is refused")
        if not isinstance(v, str):
            raise ValueError(f"isin: needle {v!r} is not a str")
    want = set(needles)
    v = valid_mask(col)
    data = [1 if v[i] and col.dictionary[col.values[i]] in want else 0
            for i in range(col.rows)]
    return [type(col)(out or source, "bool", data, col.validity)]


# ----------------------------------------------------------------- is_null

def is_null(columns, source, out):
    """Python contract of the `is_null` IR node: validity as a value.

    An ordinary boolean per row, True exactly where the input row is NULL,
    with NO validity sidecar on the output: a NULL input row answers True,
    never UNKNOWN. A column without a sidecar answers all-False.
    """
    col = next(c for c in columns if c.name == source)
    v = valid_mask(col)
    return [type(col)(out, "bool", [0 if m else 1 for m in v])]


# ----------------------------------------------------------------- rolling
def rolling(dtype, values, validity, agg, window, min_periods):
    """Trailing-window aggregate (WINDOW_CONTRACT): NULL rows are skipped,
    min_periods counts VALID observations, a valid NaN is an observation and
    poisons the window locally, stddev is ddof=0."""
    n = len(values)
    v = validity if validity is not None else [1] * n
    out, ov = [], []
    for i in range(n):
        obs = [values[j] for j in range(max(0, i - window + 1), i + 1) if v[j]]
        if len(obs) < min_periods:
            out.append(0)
            ov.append(0)
            continue
        ov.append(1)
        if any(x != x for x in obs):
            out.append(math.nan)
            continue
        if agg == "sum":
            if dtype in ("int32", "int64"):
                out.append(wrap_i64(sum(obs)))
            else:
                out.append(math.fsum(obs))
        elif agg == "mean":
            out.append(math.fsum(obs) / len(obs))
        elif agg in ("min", "max"):
            out.append(_np_reduce(obs, agg))
        elif agg == "stddev":
            mean = math.fsum(obs) / len(obs)
            out.append(math.sqrt(
                math.fsum((x - mean) ** 2 for x in obs) / len(obs)))
        else:
            raise ValueError(f"oracle: unknown rolling agg {agg!r}")
    return out, ov


# ----------------------------------------------------------------- datetime

_EPOCH = None


def datetime_extract(columns, source, component, out):
    """Python contract of the `datetime_extract` IR node (S14 Block 3).

    Independent of the engine's integer algorithm: the value is an int64
    microsecond count and the field is read from Python's own datetime
    arithmetic (`datetime(1970,1,1) + timedelta(microseconds=v)`), which is
    the calendar oracle, not a copy of the Hinnant formula. NULL rows stay
    NULL (fill 0); the output is an int64 column with the input validity.
    """
    global _EPOCH
    import datetime as _dt
    if _EPOCH is None:
        _EPOCH = _dt.datetime(1970, 1, 1)
    col = next(c for c in columns if c.name == source)
    v = valid_mask(col)
    fields = {"year": lambda t: t.year, "month": lambda t: t.month,
              "day": lambda t: t.day, "hour": lambda t: t.hour,
              "minute": lambda t: t.minute, "second": lambda t: t.second}
    if component not in fields:
        raise ValueError(f"datetime_extract: unknown component {component!r}")
    data = []
    for x, ok in zip(col.values, v):
        if not ok:
            data.append(0)
            continue
        t = _EPOCH + _dt.timedelta(microseconds=int(x))
        data.append(fields[component](t))
    return [type(col)(out, "int64", data,
                      None if col.validity is None else list(col.validity))]
