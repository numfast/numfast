# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""chain.py -- Table -> query -> filter -> derive -> group -> reduce -> compile.

The 07:60 vocabulary, implemented as a lazy chain over one IR node per
column. Every op appends nodes to `jobs[]`; `compile()` makes exactly ONE
planner call over that list and executes it on the CPU oracle.

Three honest deviations (1, 2, 4), one measured non-deviation (3) and one
contract note (5), all recorded in DESIGN §2.2a / §2.2b / §3.3:

1. `group()` is TWO graphs. `ir_groupby_multi(result='carry')` returns a
   ColumnCarry, which is not a column and cannot re-enter the DAG. So
   `group()` runs the grouping graph, materializes the group result, and the
   following ops build the second graph. That second graph IS the top-k
   recipe (sort -> slice -> gather), so `topk` inherits `group()`'s
   precondition for free.
2. `group()` REFUSES LOUDLY on a NULL in any key column, before
   `groupby_multi` is called. `ir_groupby*` compacts NULL keys away
   (Drivers/CPU/_lib/cpu.py:3325/:3507), so a NULL key is not a wrong
   value, it is a MISSING value, and the consumer cannot tell the difference
   from the answer. The check reads validity OUTSIDE the graph
   (`Series.validity` / `dictionary_encode(...)['validity']`), so no FROZEN
   component changes.
3. `sort()` KEEPS a NULL key and puts the row LAST, in input order. This is
   NOT a deviation -- it is the measured behaviour of `ir_sort`, and it is
   what pandas `sort_values` does (`na_position="last"`, stable). The CPU
   driver partitions the permutation explicitly (`_sort_perm`,
   Drivers/CPU/_lib/cpu.py:1228-1229: `perm[:n_valid] = ...`,
   `perm[n_valid:] = invalid positions`) and the GPU driver does the same
   (`gpu.py:3149`: `concatenate([vpos[sub], ipos])`). GATE_semantics.md §9
   inferred "NULL rows go FIRST" from the rendered `[1, 2, 3, 0]`, which is
   its own evidence of the opposite; the §9 note was corrected on
   2026-10-04 and the false refusal it produced was removed. Parity is pinned
   by `test_sort_null_key_matches_the_pandas_oracle`.

4. `_bind`'s memo is scoped to ONE row space. `filter`, `sort` and `limit`
   rebuild every column node into a different row space (new order or new
   count), so a cached `(expr_key) -> node` entry from before the op still
   names the PRE-op node -- the rebind would return pre-sort data with the
   post-sort column beside it, which is a wrong answer with the right shape
   and no exception (silent). The memo therefore carries a row-space
   epoch: every op that changes row order or row count bumps it, so a
   rebind in a new row space misses the cache instead of hitting it. The
   memo still does its real job inside one row space -- see `_spawn`.

5. `is_null()` is one shared IR node (`is_null`, validity as a value).
   The node reads the column's validity in the CURRENT row space and answers
   a fully valid boolean per row, so the §2.2b advice "filter those rows out
   before group()" is executable from the public surface after any row-space
   change. It is NOT `not_()`: `not_` is a 3VL negation of a predicate and is
   correct as it stands; `is_null` is a null test whose answer is hard
   True/False on every row, so the mask carries no validity sidecar.

`window` is NOT here and must not be added: the v1 `ir_rolling_sum` surface
is float64 with NaN for absent rows (no validity sidecar) and silently loses
exactness on int64 above 2**53 when any row is absent; `Expr.rolling` is the
exact form (DESIGN §3.3).

`or_` lowers through the same `logic` branch as `and_`/`not_`: `ir_mask`
computes Kleene 3VL validity for AND/OR (NOT preserves it), so `filter(a | b)`
keeps every row Kleene keeps. See OR_CONTRACT.md.
"""

import bisect
import json
import re
import threading
import time
import weakref
from itertools import islice
from operator import eq

import numpy as np

from _lib import plan
from _lib.expr import (DT_COMPONENTS, DT_UNITS, Expr, _CMP_TO_NODE, column_name,
                       expr_key, ref)

_NUMERIC_LOGICAL = ("int32", "int64", "float32", "float64", "bool",
                    "timestamp")

# A scalar operand ir_map / ir_compare can actually carry. `bool` is a
# subclass of `int`, so it is deliberately IN: pandas defines `True + 1`, and
# refusing it would be a refusal of something the oracle answers.
_NUMERIC_SCALARS = (bool, int, float)

# The two MAP_FN entries whose operands commute. `sub`, `truediv`, `floor_div`,
# `mod` and `pow` answer a DIFFERENT question if the two are swapped, so a
# scalar on the LEFT of one of those has no lowering at all.
_COMMUTATIVE_BIN = ("add", "mul")

# Every comparison has an exact mirror, so a scalar on the LEFT of a `cmp` is
# normalised by flipping rather than refused: `2 < c('v')` IS `c('v') > 2`.
_CMP_MIRROR = {"lt": "gt", "gt": "lt", "le": "ge", "ge": "le",
               "eq": "eq", "ne": "ne"}


class Col:
    """One column of the chain: DAG node, or host values, or both."""

    __slots__ = ("name", "dtype", "node", "values", "validity", "sidecar",
                 "codes")

    def __init__(self, name, dtype, node=None, values=None, validity=None,
                 sidecar=None, codes=None):
        self.name = name
        self.dtype = dtype
        self.node = node
        self.values = values
        self.validity = validity
        self.sidecar = sidecar
        # Resident dictionary codes of a TEXT source column (Wave-1 slice):
        # int32 codes + this column's OWN sidecar. Codes are meaningless
        # without their dictionary and are never shared across columns --
        # code 5 in one column need not mean what code 5 means in another.
        self.codes = codes

    def __repr__(self):
        return f"Col({self.name!r}, {self.dtype}, node={self.node!r})"


# --- column construction ---------------------------------------------------

def _kernel_table(kernel, cols):
    import numfast as nf
    return nf.Table(kernel, cols)


def _is_body_carrier(vals):
    """Native DictionaryBody carrier (duck-typed) vs the [str] list lane."""
    return (vals is not None and not isinstance(vals, list)
            and hasattr(vals, "utf8_data") and hasattr(vals, "offsets")
            and hasattr(vals, "d"))


def _carrier_from_enc(enc):
    """Encode envelope -> resident dictionary carrier.

    Prefers the envelope's native DictionaryBody (no [str]*D retained);
    falls back to the boundary list (incl. D=0 -> [] here; callers apply
    their placeholder rules)."""
    body = enc.get("dictionary") if isinstance(enc, dict) else None
    if _is_body_carrier(body) and int(getattr(body, "d", 0)) > 0:
        return body
    return list(enc["values"])


def _text_series(kernel, name, values, validity=None):
    """[str|None] -> numfast Series on the dictionary path."""
    import numfast as nf
    enc = plan.prepass("dictionary_encode")(
        list(values), plan.as_validity(validity))
    sidecar = _carrier_from_enc(enc)
    if isinstance(sidecar, list):
        sidecar = sidecar or [""]
    codes = np.ascontiguousarray(np.asarray(enc["codes"], dtype=np.int32))
    enc_valid = plan.as_validity(enc["validity"])
    return nf.Series(kernel, name, codes, "text", validity=enc_valid,
                     sidecar={"values": sidecar})


def _kernel_series(kernel, col, values, validity, backend="cpu"):
    """Buffer + column record -> numfast Series (public boundary type).

    `backend` is the executor that produced `values` -- `compile()` reads
    cpu_execute buffers -- and it is carried onto the Series so a result says
    where it came from. `None` for the text path, whose values come from the
    out-of-graph dictionary pre-pass rather than from any executor.
    """
    import numfast as nf
    buf = np.ascontiguousarray(np.asarray(values))
    valid = plan.as_validity(validity)
    if col.dtype == "text":
        backend = None
        if buf.dtype == object or buf.dtype.kind in "US":
            return _text_series(kernel, col.name, buf.tolist(), valid)
        _sc = col.sidecar
        if _is_body_carrier(_sc):
            sidecar = _sc
        else:
            sidecar = list(_sc or []) or [""]
        return nf.Series(kernel, col.name,
                         buf.astype(np.int32, copy=False), "text",
                         validity=valid, sidecar={"values": sidecar})
    logical = plan.logical_of(buf) or col.dtype
    if col.dtype == "timestamp" and buf.dtype == np.dtype(np.int64):
        # The timestamp lane IS int64; the boundary label must survive.
        logical = "timestamp"
    if logical not in _NUMERIC_LOGICAL:
        raise plan.fail(
            "compile",
            f"column {col.name!r} came back as dtype {buf.dtype}, which has "
            "no logical mapping.",
            "use int32/int64/float32/float64/bool columns")
    return nf.Series(kernel, col.name, buf, logical, validity=valid,
                      backend=backend)


def _source_col(kernel, name, series):
    """Table key + numfast Series -> Col, using PUBLIC observers only.

    `name` is the Table KEY, and the Table key is the authoritative name.
    `Series.name` is a read-only property that defaults to 'v' for every
    `nf.from_numpy(...)` column, so reading it would discard the name the
    user actually wrote in the `Table` constructor dict -- and every
    downstream reader of `col.name` (node tags, the two NULL-key guards,
    group output naming) would then report a column that is not in the
    table.
    """
    dtype = series.dtype
    validity = series.validity
    if dtype == "text":
        # Resident dictionary path (Wave-1 slice): a text Series already
        # stores int32 codes + its own dictionary sidecar. Adopt them
        # directly instead of decoding to Python strings here and letting
        # `_codes_node` re-encode them on first use (measured 8.7 s of
        # decode+encode per group() build on H2O 10M). The sidecar list is
        # copied so this column's dictionary identity stays its own; codes
        # are validated against THIS column's sidecar length and any
        # mismatch falls back to the legacy decode-below path.
        codes = getattr(series, "_values", None)
        sidecar = getattr(series, "_sidecar", None)
        _svals = sidecar.get("values") if isinstance(sidecar, dict) else None
        # Body-backed carriers adopt exactly like lists (same atomic
        # migration as the Series carrier): the native body is carried
        # through untouched -- never coerced to [str]*D here.
        if (codes is not None and isinstance(sidecar, dict)
                and (isinstance(_svals, list) or _is_body_carrier(_svals))
                and np.asarray(codes).dtype == np.dtype("int32")):
            codes_arr = np.ascontiguousarray(
                np.asarray(codes, dtype=np.int32))
            if _is_body_carrier(_svals):
                dict_values = _svals if int(_svals.d) > 0 else [""]
            else:
                dict_values = list(_svals) or [""]
            d = len(dict_values)
            # A NULL row does not participate: only VALID rows are checked.
            # Its placeholder code (-1 or anything) never indexes the
            # dictionary, so it is normalized to 0 before the column is
            # adopted. A VALID out-of-range code is a caller error and falls
            # back to the decode path, which refuses it by name.
            vbool = (None if validity is None
                     else np.asarray(validity, dtype=bool).reshape(-1))
            bad = (codes_arr < 0) | (codes_arr >= d)
            if vbool is not None:
                bad &= vbool
            if codes_arr.size == 0 or not bool(bad.any()):
                if codes_arr.size and bool((codes_arr < 0).any()
                                           or (codes_arr >= d).any()):
                    codes_arr = codes_arr.copy()
                    codes_arr[~vbool] = 0
                return Col(name, dtype, None, validity=validity,
                           sidecar=dict_values, codes=codes_arr)
        values = np.asarray(series.to_numpy(), dtype=object)
    else:
        # Snapshot copy (owner decision 2026-12-07, variant (a)): the copy
        # at query() build is the contract -- later source mutation must
        # not leak in. Large buffers are copied by the CPU driver's
        # existing `_pool` (parallel_copy, threshold inside the driver);
        # small ones stay on the serial path. Either way `values` is a
        # fresh array owned by this Col, exactly as to_masked() gave.
        raw = getattr(series, "_values", None)
        values = None
        if isinstance(raw, np.ndarray) and raw.ndim == 1:
            try:
                values = np.ascontiguousarray(plan.tool("parallel_copy")(raw))
            except Exception:  # noqa: BLE001 -- legacy copy below
                values = None
        if values is None:
            values = np.ascontiguousarray(np.asarray(series.to_masked().data))
    return Col(name, dtype, None, values=values, validity=validity)


def _single_key(keys):
    if isinstance(keys, str):
        return keys
    seq = list(keys) if isinstance(keys, (list, tuple)) else []
    if len(seq) == 1 and isinstance(seq[0], str):
        return seq[0]
    if not seq:
        raise plan.fail(
            "group", "keys is empty.",
            "group('utm', {'price': ('sum',)})")
    raise plan.fail(
        "group",
        f"v0 single-key groupby takes exactly one key column, got {seq!r}.",
        "group by one column here, or pass a list of >=2 key names "
        "for composite groupby")


def _dictionary_list(sidecar):
    """Dictionary sidecar -> plain [str] for an IR param (D-scale only).

    Accepts the list lane and the native DictionaryBody carrier (which
    materializes its D strings explicitly, never per row).
    """
    if sidecar is None:
        return [""]
    if isinstance(sidecar, list):
        return sidecar
    return sidecar.to_list()


def _check_ddof_arg(ddof):
    """ddof domain check at the facade (S14 B6): int >= 0, never a bool."""
    if isinstance(ddof, bool) or not isinstance(ddof, int) or ddof < 0:
        raise plan.fail(
            "group", f"ddof must be a non-negative int, got {ddof!r}.",
            "pass ddof=0 (population) or ddof=1 (sample)")
    return ddof


def _rolling_dtype(src_dtype, agg):
    """Contract result dtype of `rolling(agg)` over `src_dtype`.

    None when the source is not one of the four numeric lanes (bool and text
    are refused at bind). Mirrors WINDOW_CONTRACT.md section 4: integer sum
    widens to int64, mean/stddev are always float64, min/max and float sum
    preserve the source lane.
    """
    if src_dtype not in ("int32", "int64", "float32", "float64"):
        return None
    if agg in (1, 4):  # mean, stddev
        return "float64"
    if agg == 0 and src_dtype in ("int32", "int64"):  # integer sum
        return "int64"
    return src_dtype


def _where_literal(value):
    """(scalar, logical dtype) a `where` literal branch is emitted with.

    ONE source of truth for `_dtype_of` and `_bind_new`: a Python int is
    int32 when it fits (the v0 int32 rule) and int64 otherwise, a float is
    float64, a bool is bool. `np.asarray(int).dtype` is int64 on Windows,
    which would DECLARE a dtype the emitted series does not have -- the
    int32 overflow guard keys on that declaration, so the mismatch would
    be a silent int32 wrap, not a cosmetic one.

    Returns (None, None) for a value with no numeric/bool lowering.
    """
    kind = np.asarray(value).dtype.kind
    if kind in "iu":
        try:
            lit = np.int32(value)
        except OverflowError:
            lit = np.int64(value)
    elif kind == "f":
        lit = np.float64(value)
    elif kind == "b":
        lit = np.bool_(value)
    else:
        return None, None
    return lit, np.dtype(np.asarray(lit).dtype).name


def _timestamp_scalar_us(value):
    """datetime scalar -> int64 us (naive only), or None.

    Mirrors the Series helper deliberately (this Extension cannot import the
    numfast package): np.datetime64 / datetime / date are accepted, a
    tz-aware datetime is refused by name, NaT is None.
    """
    import datetime as _dt
    if isinstance(value, np.datetime64):
        if np.isnat(value):
            return None
        return int(value.astype("datetime64[us]").astype(np.int64))
    if isinstance(value, _dt.datetime):
        if value.tzinfo is not None:
            raise plan.fail(
                "derive",
                f"the tz-aware datetime {value!r} is refused: v1 has no "
                "timezone model, and dropping the offset would change the "
                "instant.",
                "convert it to naive UTC yourself and pass that")
        return int(np.datetime64(value).astype("datetime64[us]").astype(np.int64))
    if isinstance(value, _dt.date):
        return int(np.datetime64(value).astype("datetime64[us]").astype(np.int64))
    return None


# -- S14 Block 5: the str_to_number grammar --------------------------------
#
# Contract section 6: the WHOLE value must match; no surrounding whitespace,
# no inf/nan words, no hex, no underscores, no grouping. One grammar for
# Python and TS so a parsed value can never disagree between runtimes.
_NUM_INT_RE = re.compile(r"[+-]?[0-9]+\Z")
_NUM_FLOAT_RE = re.compile(
    r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?\Z")


def _parse_number(value, dtype):
    """One TEXT value -> a number of `dtype`, or ValueError (never a guess).

    Overflow is a ValueError ("overflow"), so the caller's `errors` rule
    decides between the named error and NULL. Underflow rounds per IEEE.
    """
    if dtype in ("int32", "int64"):
        if not _NUM_INT_RE.match(value):
            raise ValueError("not an integer")
        iv = int(value)
        lo, hi = ((plan.INT32_MIN, plan.INT32_MAX) if dtype == "int32"
                  else (_I64_MIN, _I64_MAX))
        if not lo <= iv <= hi:
            raise ValueError(f"overflow: {iv} does not fit {dtype}")
        return iv
    if not _NUM_FLOAT_RE.match(value):
        raise ValueError("not a number")
    fv = float(value)
    if not np.isfinite(fv):
        raise ValueError(f"overflow: {value!r} is not a finite float64")
    if dtype == "float32":
        f32 = np.float32(fv)
        if not np.isfinite(f32):
            raise ValueError(f"overflow: {value!r} does not fit float32")
        return f32
    return fv


# -- S14: the ONE promotion matrix -------------------------------------------
#
# Contract: _specs/numfast/S14_B1_ARITHMETIC_PROMOTION_CONTRACT.md. The
# primitive `map` computes on its LEFT operand and casts the result back to
# it, so a frontend that needs a wider lane must CAST the operand first --
# never let the primitive truncate. This table is that decision, in one place.
_PROMOTE_RANK = {"bool": 0, "int32": 1, "int64": 2, "float32": 3, "float64": 4}
_I64_MIN, _I64_MAX = -(2 ** 63), 2 ** 63 - 1
#: Logical lane -> numpy dtype of a `series` node carrying it (Block 5).
_LANE_NP = {"int32": np.int32, "int64": np.int64, "float32": np.float32,
            "float64": np.float64, "bool": np.bool_}
#: The exact whitespace set str_trim strips (Block 5 contract section 5).
_ASCII_WS = " \t\n\r\v\f"


def _promote(a, b):
    """The one promotion matrix for two VALUE lanes (text passes through).

    Rules (contract section 2): the higher rank wins, except
    `int32/int64 x float32 -> float64` (a float32 mantissa cannot hold a
    32-bit integer) and `bool x bool -> bool` (boolean arithmetic is logical).
    """
    if a is None or b is None:
        return None
    if a == "text" or b == "text":
        return "text"
    if a == "float32" and b not in ("float32", "bool"):
        return "float64"
    if b == "float32" and a not in ("float32", "bool"):
        return "float64"
    return max((a, b), key=lambda d: _PROMOTE_RANK[d])


def _f32_exact(value):
    """True when `value` survives a float32 round trip exactly."""
    if isinstance(value, float) and value != value:
        return False
    try:
        return float(np.float32(value)) == float(value)
    except (OverflowError, ValueError):
        return False


def _literal_lane(value, other=None):
    """Logical lane of a scalar literal (contract section 3).

    An integer is int32 when it fits that window and int64 otherwise -- it
    NEVER wraps, and beyond int64 it is refused by name. A float is float64,
    except the one weak rule: with a float32 counterpart and an exactly
    representable value it stays float32 (no silent precision loss either
    way). `other` is the counterpart's lane, or None when unknown.
    """
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, int):
        if plan.INT32_MIN <= value <= plan.INT32_MAX:
            return "int32"
        if _I64_MIN <= value <= _I64_MAX:
            return "int64"
        raise plan.fail(
            "derive",
            f"the integer literal {value} fits no value lane (int32 window "
            f"{[plan.INT32_MIN, plan.INT32_MAX]}, int64 "
            f"[{_I64_MIN}, {_I64_MAX}]): it would wrap silently.",
            "split the value across several columns, or use a float when the "
            "approximation is acceptable")
    if isinstance(value, float):
        if other == "float32" and _f32_exact(value):
            return "float32"
        return "float64"
    return None


def _target_lane(ld, rd):
    """The lane a binary op computes in, given the operands' declared lanes.

    Known x known: the matrix. Unknown on one side: float64, the only lane
    that can hold ANY unknown operand without truncating it (an unknown could
    always be float; int64 -> float64 is exact to 2^53 and is the documented
    bound). Both unknown: float64 as well, so the op always has a lane.
    """
    p = _promote(ld, rd)
    if p is not None:
        return p
    if ld is None or rd is None:
        return "float64"
    return None


# --- the chain -------------------------------------------------------------

# -- S12 adaptive needle -> rank resolution ---------------------------
#
# Owner decision 2026-12-16: keep BOTH algorithms. The O(D) map is the
# status-quo path and stays the only one below the threshold; above it the
# dictionary is sorted once into an index and every needle is one bisect.
#
# The threshold comes from the measured sweep (S12_ISIN_BENCH.md
# "Rank resolution"): at D = 1e4 the sorted lane is at cold parity with the
# map lane on both measured dictionary shapes (1.03-1.16x on the engine's
# normal lexicographic dictionary, 0.74x on a maximally unsorted one) and
# 5x (K=1024) to 400x (K=1) faster on every later bind because the index is
# cached. Below 1e4 the whole map lane is sub-millisecond, so there is
# nothing to gain by switching.
_RANK_SORTED_MIN = 10_000

#: Sorted indexes keyed by id(DictionaryBody). Each entry holds a WEAK
#: reference to the body plus a callback that pops it when the dictionary
#: dies: the cache never extends a dictionary's lifetime and a dead id can
#: never be reused by a new dictionary while a stale entry is alive. A
#: DictionaryBody is immutable (it exposes no mutator), which is what makes
#: caching an index for it sound. A plain [str] sidecar is NOT cached: the
#: facade already copies it per query, so each copy has a new identity and
#: a cache would never hit (and mutation of the source list could then go
#: stale).
_RANK_INDEX_CACHE = {}
_RANK_INDEX_CACHE_MAX = 2
#: Guards every mutation of `_RANK_INDEX_CACHE`: the eviction loop iterates
#: and pops in separate steps, and the weakref callback can fire on a GC
#: thread while another thread is inserting.
#: Re-entrant on purpose: a garbage collection triggered inside a guarded
#: section can run `_drop` for a dead carrier ON THIS THREAD, so the callback
#: acquires the lock its caller already holds.
_RANK_INDEX_LOCK = threading.RLock()


class _DuplicateDictionaryEntry(Exception):
    """A dictionary with a repeated value: codes would be ambiguous."""

    def __init__(self, value, rank_a, rank_b):
        super().__init__(value)
        self.value = value
        self.rank_a = rank_a
        self.rank_b = rank_b


class _RankIndex:
    """Sorted dictionary view: `ordered[j]` is the value at rank `order[j]`.

    `order is None` means the dictionary was already ascending, so the
    rank is the sorted position and no permutation is stored.
    """

    __slots__ = ("ref", "d", "ordered", "order")

    def __init__(self, ref, d, ordered, order):
        self.ref = ref
        self.d = d
        self.ordered = ordered
        self.order = order


def _build_rank_index(values):
    """(ordered, order): one value sort; the permutation only if it differs.

    `ordered = sorted(values)` doubles as the ascending test, and Timsort is
    linear on an already-sorted list (the engine's normal dictionary shape)
    as well as on a reversed one. When `ordered == values` the rank IS the
    sorted position, so no permutation is stored. Only a genuinely unsorted
    dictionary pays the index sort, and `ordered` is never rebuilt from it.

    The duplicate pass is one C-level adjacent comparison over the sorted
    view (the error path then walks to name the pair - exceptional only).
    """
    d = len(values)
    ordered = sorted(values)
    if ordered == values:
        order = None
    else:
        order = sorted(range(d), key=values.__getitem__)
    if any(map(eq, ordered, islice(ordered, 1, None))):
        for j, (a, b) in enumerate(zip(ordered, islice(ordered, 1, None))):
            if a == b:
                raise _DuplicateDictionaryEntry(
                    a,
                    j if order is None else order[j],
                    j + 1 if order is None else order[j + 1])
    return ordered, order


def _cached_rank_index(carrier):
    with _RANK_INDEX_LOCK:
        entry = _RANK_INDEX_CACHE.get(id(carrier))
    if entry is None or entry.ref() is not carrier:
        return None
    return entry


def _cache_rank_index(carrier, ordered, order):
    key = id(carrier)

    def _drop(ref):
        with _RANK_INDEX_LOCK:
            cur = _RANK_INDEX_CACHE.get(key)
            if cur is not None and cur.ref is ref:
                del _RANK_INDEX_CACHE[key]

    ref = weakref.ref(carrier, _drop)
    with _RANK_INDEX_LOCK:
        while len(_RANK_INDEX_CACHE) >= _RANK_INDEX_CACHE_MAX:
            _RANK_INDEX_CACHE.pop(next(iter(_RANK_INDEX_CACHE)))
        _RANK_INDEX_CACHE[key] = _RankIndex(ref, len(ordered), ordered, order)


def _bisect_ranks(index, needles):
    """Ranks of the needles present in `index`, ascending and unique."""
    ordered, order, d = index.ordered, index.order, index.d
    out = set()
    for n in needles:
        j = bisect.bisect_left(ordered, n)
        if j < d and ordered[j] == n:
            out.add(j if order is None else order[j])
    return sorted(out)


def _duplicate_fail(colname, dup):
    return plan.fail(
        "filter",
        f"isin: dictionary of text column {colname!r} has the duplicate "
        f"entry {dup.value!r} (ranks {dup.rank_a} and {dup.rank_b}); codes "
        "would be ambiguous.",
        "dedupe the dictionary (dictionary_encode does)")


def _resolve_needle_ranks(colname, sidecar, needles):
    """Needle strings -> canonical ascending dictionary ranks.

    Exact equality only: no case folding, no normalization, no collation.
    The dictionary is never mutated (the sorted index is a new list; the
    permutation is a new range list).
    """
    body = _is_body_carrier(sidecar)
    index = _cached_rank_index(sidecar) if body else None
    if index is not None:
        return _bisect_ranks(index, needles)
    values = sidecar.to_list() if body else list(sidecar)
    d = len(values)
    if d >= _RANK_SORTED_MIN:
        try:
            ordered, order = _build_rank_index(values)
        except _DuplicateDictionaryEntry as dup:
            raise _duplicate_fail(colname, dup) from None
        if body:
            _cache_rank_index(sidecar, ordered, order)
        return _bisect_ranks(_RankIndex(None, d, ordered, order), needles)
    rank = {}
    for i, v in enumerate(values):
        if v in rank:
            raise _duplicate_fail(
                colname, _DuplicateDictionaryEntry(v, rank[v], i))
        rank[v] = i
    return sorted({rank[n] for n in needles if n in rank})

#: Stage-cache policies understood by compile(cache=...).
_STAGE_POLICIES = ("off", "explicit", "auto", "all", "read")

#: Conservative automatic-policy thresholds (the StageCache Extension owns
#: the same defaults; passed explicitly so the chain does not import them).
_STAGE_MIN_ROWS = 65536
_STAGE_MIN_BYTES = 1 << 20


def _stage_cache_spec(cache, cache_dir, policy, verify, max_bytes, min_rows,
                      min_bytes):
    """Normalize compile(cache=...) into one spec dict, or None for off."""
    read = write = True
    if isinstance(cache, dict):
        d = dict(cache)
        enabled = bool(d.get("enabled", True))
        cache_dir = d.get("dir", cache_dir)
        policy = d.get("policy", policy)
        verify = d.get("verify", verify)
        max_bytes = d.get("max_bytes", max_bytes)
        min_rows = d.get("min_rows", min_rows)
        min_bytes = d.get("min_bytes", min_bytes)
        read = bool(d.get("read", True))
        write = bool(d.get("write", True))
    elif cache is None or cache is False:
        enabled = False
    elif cache is True:
        enabled = True
    elif isinstance(cache, str):
        enabled = True
        cache_dir = cache
    else:
        raise plan.fail(
            "compile",
            f"cache= must be None, a bool, a path or a dict, got "
            f"{type(cache).__name__}.",
            "compile(cache=True) or compile(cache='/path/to/cache')")
    if not enabled or policy == "off":
        return None
    if policy not in _STAGE_POLICIES:
        raise plan.fail(
            "compile", f"cache policy must be one of {_STAGE_POLICIES}, "
            f"got {policy!r}.", "compile(cache=True, policy='auto')")
    if verify not in ("manifest", "payload"):
        raise plan.fail(
            "compile", f"verify must be 'manifest' or 'payload', got "
            f"{verify!r}.",
            "verify='payload' re-hashes every reused payload")
    if policy == "read":
        write = False
    return {
        "dir": cache_dir,
        "policy": policy,
        "verify": verify,
        "max_bytes": max_bytes,
        "read": read,
        "write": write,
        "min_rows": _STAGE_MIN_ROWS if min_rows is None else int(min_rows),
        "min_bytes": _STAGE_MIN_BYTES if min_bytes is None else int(min_bytes),
    }


def _adaptive_spec(adaptive):
    """Normalize compile(adaptive=...) into one spec dict, or None for off."""
    if adaptive is None or adaptive is False:
        return None
    if adaptive is True:
        return {"expected_runs": None, "ram_budget_mb": None,
                "block_rows_options": None, "learn": False,
                "learn_path": None,
                "max_bytes": None, "profile": None, "policy": "auto",
                "source": None, "appended_rows": 0, "changed_block": None}
    if not isinstance(adaptive, dict):
        raise plan.fail(
            "compile",
            f"adaptive= must be None, a bool or a dict, got "
            f"{type(adaptive).__name__}.",
            "compile(adaptive=True) or compile(adaptive={'expected_runs': 5})")
    spec = {"expected_runs": adaptive.get("expected_runs"),
            "ram_budget_mb": adaptive.get("ram_budget_mb"),
            "block_rows_options": adaptive.get("block_rows_options"),
            "learn": bool(adaptive.get("learn", False)),
            "learn_path": adaptive.get("learn_path"),
            "max_bytes": adaptive.get("max_bytes"),
            "profile": adaptive.get("profile"),
            "policy": adaptive.get("policy", "auto"),
            "source": adaptive.get("source"),
            "appended_rows": adaptive.get("appended_rows", 0),
            "changed_block": adaptive.get("changed_block")}
    if spec["policy"] not in _STAGE_POLICIES:
        raise plan.fail(
            "compile", f"adaptive policy must be one of {_STAGE_POLICIES}, "
            f"got {spec['policy']!r}.", "adaptive={'policy': 'auto'}")
    return spec


class Chain:
    """Lazy query chain over one IR node per column."""

    def __init__(self, kernel, cols, nrows, jobs=None, pending=None, seq=0,
                 bufs=None, memo=None, space=0, emitted=None, sidecars=None,
                 materialize=None, cache=None, cache_report=None):
        self._kernel = kernel
        self._cols = dict(cols)
        self._order = list(self._cols)
        self._n = int(nrows)
        self._jobs = list(jobs or ())
        self._pending = pending
        self._seq = int(seq)
        self._bufs = bufs
        self._memo = dict(memo or {})
        # row-space epoch -- bumped by every op that changes row order or row
        # count. It is part of the memo key, so the cache is valid inside one
        # row space and unreachable in the next one.
        self._space = int(space)
        # node identity -> node name, for every node this chain has emitted.
        # NOT the row-space epoch's job: this is about the Planner's CSE, which
        # sees IR nodes and not expressions. See `_emit`.
        self._emitted = dict(emitted or {})
        # node name -> dictionary sidecar, for TEXT nodes a bind produced
        # (S14 Block 5). `_bind` answers (node, dtype); the sidecar has no slot
        # there, and `derive` must record it or the column would lose its
        # dictionary the moment it is derived. Keyed by the EFFECTIVE node
        # name `_emit` returned, shared across spawns like the memo.
        self._sidecars = sidecars if sidecars is not None else {}
        # node name -> declared logical dtype of stages the caller marked for
        # materialization (Chain.materialize). Copied per branch in _spawn.
        self._materialize = dict(materialize or {})
        # Persistent compute-cache spec (None = plain in-process execution),
        # set by compile(cache=...). Inherited by spawned children so a
        # group() carry chain executes under the same policy.
        self._cache = cache
        # Diagnostic report of the last cached execution (planner.report).
        self._cache_report = cache_report
        # Diagnostic report of the last blocked execution (blocks.execute).
        self._block_report = None
        # AdaptivePlanner: the decision ledger of the last adaptive compile,
        # its spec and the wall-clock start used to record the actual cost.
        self._adaptive_report = None
        self._adaptive_spec = None
        self._adaptive_t0 = None
        # Stage-cache targets chosen by the adaptive planner (node -> logical
        # dtype): merged into _stage_inputs() without touching the caller's
        # materialize() declarations.
        self._adaptive_target_dtypes = None
        # Block size the adaptive plan decided on; compile() applies it when
        # the caller did not pass an explicit block_rows.
        self._adaptive_block_rows = None

    # -- construction ---------------------------------------------------
    @classmethod
    def from_table(cls, kernel, table):
        import numfast as nf
        if not isinstance(table, nf.Table):
            raise plan.fail(
                "query",
                f"query() needs a numfast Table, got {type(table).__name__}.",
                "nf.from_arrow(...) / nf.from_pandas(...) / nf.from_numpy(2d)")
        cols = {}
        for name in table.names:
            cols[name] = _source_col(kernel, name, table.column(name))
        return cls(kernel, cols, len(table))

    # -- plumbing -------------------------------------------------------
    def _next(self, tag):
        self._seq += 1
        return f"{tag}_{self._seq}"

    def _emit(self, op, out, *args, **kw):
        """Append one node to jobs[] and return the name that survived.

        RETURNS THE EFFECTIVE `out`, which is not always the one passed in: the
        Planner's CSE merges nodes with equal (kernel_id, inputs, params) and
        REWRITES the duplicate's `out` to the earlier node's name, so a graph
        with two such nodes has no buffer under the second name and `compile()`
        raises (`_buffer`). Every caller must use the returned name.

        This is NOT the row-space epoch's job, and it is a DIFFERENT root cause
        from it. The epoch (deviation 4) stops the EXPRESSION MEMO from handing
        back a node bound in a different row space; this stops the facade from
        emitting two IR nodes that are the same node. The memo cannot do it: it
        keys on expression structure, which is strictly finer than node
        identity, and returning one node for one expression is exactly what
        makes two chain columns SHARE a node -- at which point `filter`, `sort`
        and `limit`, which each emit one node per column, emit the shared node
        twice. `ir_text_*` walks into the same room from the other side: it
        carries its decoded `values` as a param and takes no input node, so two
        text columns with equal values build identical nodes.

        Reusing an identical node is value-preserving by the Planner's own
        definition of identity, and it needs no new node, no new op and no
        FROZEN change. `plan.node_identity` carries the argument, including
        which direction it is allowed to be wrong in.
        """
        job = plan.node(op, out, *args, **kw)
        ident = plan.node_identity(job)
        prior = self._emitted.get(ident)
        if prior is not None:
            return prior
        self._jobs.append(job)
        self._emitted[ident] = out
        self._bufs = None
        return out

    def _branch(self):
        """Detach the job list: a chain stays reusable after an op."""
        self._jobs = list(self._jobs)
        return self

    def _spawn(self, cols, nrows=None, pending=None, new_space=False):
        """Child chain. `new_space=True` for every op that changes row order
        or row count -- it bumps the epoch, so the child's binds miss the
        parent's memo instead of reusing a node bound in another row space.
        `derive` does NOT pass it: it adds a column and keeps the rows.
        """
        return Chain(self._kernel, cols, self._n if nrows is None else nrows,
                     self._jobs, pending, self._seq, self._bufs, self._memo,
                     self._space + 1 if new_space else self._space,
                     self._emitted, self._sidecars,
                     dict(self._materialize), self._cache,
                     self._cache_report)

    def _col(self, name, op="query"):
        col = self._cols.get(name)
        if col is None:
            raise plan.fail(
                op, f"no column {name!r} (have {self._order}).",
                "use q.c() with one of the existing column names")
        return col

    # -- declared dtype, WITHOUT emitting a node ---------------------------
    def _dtype_of(self, expr, op="query"):
        """Declared logical dtype of `expr`, or None when it is not knowable.

        Read-only on purpose: the guards below have to decide BEFORE any node
        goes into jobs[], so they cannot ask `_bind` for it. `_dtype_of`
        answers only what the chain's own column records already say and
        returns None for `bin` / nested-derived expressions -- those carry no
        declared dtype, and `None` is what makes the callers refuse rather
        than guess. Guessing here would be the whole defect class this facade
        exists to remove.
        """
        if isinstance(expr, str):
            return self._col(expr, op).dtype
        if isinstance(expr, Expr):
            if expr.kind == "col":
                return self._col(expr.name, op).dtype
            if expr.kind == "scan":
                scan_op, *rest = expr.arg
                source = expr.arg[2] if len(expr.arg) == 3 else expr.name
                return self._dtype_of(source, op)
            if expr.kind == "text":
                if expr.arg[0] == "str_len":
                    return "int32"
                if expr.arg[0] in ("str_upper", "str_lower", "str_trim"):
                    return "text"
                return "bool"
            if expr.kind == "cleantext":
                return "text"
            if expr.kind == "tonum":
                return expr.arg[0]
            if expr.kind == "fill":
                # Block 5: the lane of "NULL becomes value" is the column's,
                # promoted with the literal for numbers.
                ld = self._dtype_of(expr.name, op)
                if ld in (None, "text", "timestamp", "bool"):
                    return ld
                return _target_lane(ld, _literal_lane(expr.arg, ld))
            if expr.kind == "coalesce":
                ld = self._dtype_of(expr.name, op)
                rd = (self._dtype_of(expr.arg, op) if isinstance(expr.arg, Expr)
                      else _literal_lane(expr.arg, ld))
                if ld == "text" or rd == "text":
                    return "text"
                if ld == "timestamp" or rd == "timestamp":
                    return "timestamp" if ld == rd else None
                return _target_lane(ld, rd)
            if expr.kind == "replace":
                ld = self._dtype_of(expr.name, op)
                lane = ld
                for _k, v in expr.arg:
                    if v is None:
                        continue
                    lane = _promote(lane, _literal_lane(v, lane))
                return lane
            if expr.kind == "cmp" or expr.kind == "logic":
                return "bool"
            if expr.kind == "where":
                # Read-only: no node is emitted here. Promotion follows
                # np.result_type; None when a side is not knowable.
                _T = {"int32": np.int32, "int64": np.int64,
                      "float32": np.float32, "float64": np.float64,
                      "bool": np.bool_}
                td = self._dtype_of(expr.arg[0], op)
                else_e = expr.arg[2]
                fd = (self._dtype_of(else_e, op) if isinstance(else_e, Expr)
                      else _where_literal(else_e)[1])
                if td in _T and fd in _T:
                    # np.dtype(...).name IS the logical name for the five
                    # supported dtypes; logical_of takes a buffer, not a dtype.
                    return np.dtype(np.result_type(_T[td], _T[fd])).name
                if td == "text" or fd == "text":
                    return "text"
                return None
            if expr.kind == "isin":
                return "bool"
            if expr.kind == "null":
                return "bool"
            if expr.kind == "bin":
                # S14: the promoted lane of the one matrix. truediv is always
                # float64. Text is refused at bind, so it declares nothing.
                fn, left, right = expr.arg
                left = self._const_operand(left)
                right = self._const_operand(right)
                if fn == "truediv":
                    return "float64"
                ld = self._dtype_of(left, op)
                rd = (self._dtype_of(right, op) if isinstance(right, Expr)
                      else _literal_lane(right, ld))
                if ld == "text" or rd == "text":
                    return None
                return _target_lane(ld, rd)
            if expr.kind == "cast":
                return expr.arg[1]
            if expr.kind == "dt":
                return "int64"
            if expr.kind == "dt_offset":
                return "timestamp"
            if expr.kind == "rolling":
                source = expr.arg[3] if len(expr.arg) == 4 else expr.name
                return _rolling_dtype(self._dtype_of(source, op), expr.arg[0])
        return None

    def _buffers(self):
        if self._bufs is None:
            br = self._adaptive_block_rows
            if br and self._n > 0:
                # A blocked plan installed by using_adaptive() is executed, not
                # just reported. Only if the CURRENT graph (it may have grown
                # since the plan) is still blockable; otherwise the existing
                # path runs and block_report()/the ledger stay authoritative.
                try:
                    plan.tool("stage_block_plan")(self._jobs, self._n, int(br))
                except Exception:  # noqa: BLE001 - a refusal is a fact
                    br = None
            if br:
                self._bufs = self._buffers_through_blocks(int(br))
            elif self._cache is not None:
                self._bufs = self._buffers_through_cache()
            else:
                self._bufs = plan.buffers_of(self._jobs)
        return self._bufs

    def _buffers_through_blocks(self, block_rows):
        """Execute jobs[] in row blocks (the AdaptivePlanner's decided plan)."""
        roots, targets, dtypes = self._stage_inputs()
        results, rep = plan.tool("stage_blocks")(
            self._jobs, self._n, int(block_rows), roots=roots,
            targets=targets, dtypes=dtypes, cache=self._cache, on_block=None)
        self._block_report = rep
        if self._cache is not None:
            self._cache_report = rep.get("cache_report")
        bufs = {}
        for name, (vals, valid) in results.items():
            bufs[name] = vals
            if valid is not None:
                bufs[name + "#validity"] = valid
        return bufs

    def _stage_inputs(self):
        """(roots, targets, dtypes) of this chain for a stage-cache plan."""
        dtypes = {}
        for name in self._order:
            col = self._cols[name]
            if col.node is not None and col.dtype:
                dtypes[col.node] = col.dtype
        for node, dtype in self._materialize.items():
            dtypes.setdefault(node, dtype)
        for node, dtype in (self._adaptive_target_dtypes or {}).items():
            dtypes.setdefault(node, dtype)
        roots = [self._cols[n].node for n in self._order
                 if self._cols[n].node is not None]
        targets = sorted(set(self._materialize)
                         | set(self._adaptive_target_dtypes or {}))
        return roots, targets, dtypes

    def _buffers_through_cache(self):
        """Execute jobs[] under the persistent stage-cache plan.

        The plan (StageCache Extension) maps content identities to entries,
        drops every job that a reused stage makes dead and names the hit
        buffers to inject. Execution itself is unchanged: the remaining jobs
        go through the same one Planner call as always. Cache failures never
        fail the query -- the plan records them and the result stands.
        """
        spec = self._cache
        roots, targets, dtypes = self._stage_inputs()
        res = plan.tool("stage_plan")(
            self._jobs, roots=roots, targets=targets,
            dtypes=dtypes, nrows=self._n,
            cache_dir=spec["dir"], policy=spec["policy"],
            verify_data=spec["verify"] == "payload",
            max_bytes=spec["max_bytes"],
            read=spec["read"], write=spec["write"],
            min_rows=spec["min_rows"], min_bytes=spec["min_bytes"])
        t0 = time.perf_counter()
        # A reused stage still has to exist as a source node: kept jobs that
        # consume it name it as an input, and a graph with a dangling input
        # is not executable. It replaces its own job at the same position
        # (topological order is preserved); its buffer comes from the entry,
        # not from the driver.
        inj_at = {inj["index"]: inj for inj in res["injections"]}
        keep_set = set(res["keep"])
        kept = []
        for i, job in enumerate(self._jobs):
            inj = inj_at.get(i)
            if inj is not None:
                kept.append(plan.node("series", inj["out"], inj["values"],
                                      inj["dtype"], inj["validity"]))
            elif i in keep_set:
                kept.append(job)
        bufs = plan.buffers_of(kept) if kept else {}
        exec_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        for inj in res["injections"]:
            bufs[inj["out"]] = inj["values"]
            if inj["validity"] is not None:
                bufs[inj["out"] + "#validity"] = inj["validity"]
        commit = plan.tool("stage_commit")(res, bufs,
                                           cache_dir=spec["dir"],
                                           max_bytes=spec["max_bytes"])
        rep = plan.tool("stage_report")(res, commit)
        rep["elapsed_ms"]["execute"] = exec_ms
        self._cache_report = rep
        return bufs

    def stage_dependencies(self, cache_dir=None, policy="auto"):
        """Read-only: which stages of this chain are reusable right now.

        Plans against the cache without executing, reading payloads or
        touching usage counters; returns the same report shape as
        cache_report() with manifest-level hits (``hit-manifest``).
        """
        roots, targets, dtypes = self._stage_inputs()
        res = plan.tool("stage_plan")(
            self._jobs, roots=roots, targets=targets, dtypes=dtypes,
            nrows=self._n, cache_dir=cache_dir, policy=policy,
            read=True, write=False, dry=True)
        return plan.tool("stage_report")(res, None)

    def cache_report(self):
        """Diagnostic report of the last cached execution, or None.
        Stages carry ``state`` (hit / miss / written / reused-concurrent /
        not-cached), the reason for every non-hit, keys, dtypes, rows and
        read/written bytes; ``elapsed_ms`` splits identity, lookup, read,
        execute and write time.
        """
        if self._cache_report is None:
            return None
        return json.loads(json.dumps(self._cache_report))

    def cache_explain(self):
        """Human-readable rendering of cache_report()."""
        if self._cache_report is None:
            return "stage cache: this chain has not executed through the cache"
        return plan.tool("stage_explain")(self._cache_report)

    # -- adaptive planning ------------------------------------------------
    def adaptive_report(self):
        """Decision ledger of the last adaptive compile, or None.

        Carries the cost profile version and staleness, the horizon forecast
        with its evidence, per stage the available options with predicted
        cost / break-even / cache state / estimated bytes / chosen option /
        rejection reasons / confidence, the whole-pipeline alternatives, the
        chunking and source decisions, the budget estimate, every unknown
        estimate, the knobs that were applied and -- after execution -- the
        actual wall time, phase times, hits/misses and bytes, with the
        prediction error.
        """
        if self._adaptive_report is None:
            return None
        return json.loads(json.dumps(self._adaptive_report))

    def adaptive_explain(self):
        """Human-readable rendering of adaptive_report()."""
        if self._adaptive_report is None:
            return "adaptive planner: this chain has not executed adaptively"
        return plan.tool("adaptive_explain")(self._adaptive_report)

    def using_adaptive(self, adaptive=True, cache_dir=None, verify="manifest",
                       max_bytes=None, min_rows=None, min_bytes=None,
                       block_rows=None):
        """Install an AdaptivePlanner-decided cache spec for later work.

        Same role as using_cache(): it matters BEFORE an op that executes
        eagerly inside the chain builder (group() runs its grouping graph
        when it is called), and the plan is computed from the DAG built so
        far. The decided knobs are applied: the cache spec, the chosen
        targets and the block size (kept for compile()), and the source when
        the caller offered an opener and the chain has no ops yet. Returns
        self; adaptive_report() carries the ledger.
        """
        spec = _adaptive_spec(adaptive)
        if spec is None:
            return self
        self._branch()
        self._adaptive_target_dtypes = None
        res = self._adaptive_plan(spec, cache_dir=cache_dir,
                                  max_bytes=max_bytes, block_rows=block_rows,
                                  min_rows=min_rows, min_bytes=min_bytes)
        self._adaptive_report = res
        self._adaptive_block_rows = self._apply_adaptive(
            res, cache_dir=cache_dir, verify=verify, max_bytes=max_bytes,
            min_rows=min_rows, min_bytes=min_bytes, block_rows=block_rows,
            apply_source=True)
        self._adaptive_t0 = time.perf_counter()
        return self

    def _apply_adaptive_source(self, res, spec):
        """Consume the source knob: reopen a pure source chain when offered.

        The source decision is only actionable when the caller offered an
        opener for the chosen kind and no op was emitted yet (replacing the
        source under existing ops would not preserve them). Otherwise the
        choice is recorded as advisory with its reason -- never silently
        dropped, never applied to the wrong thing.
        """
        dec = res.get("source") or {}
        chosen = dec.get("chosen")
        if not chosen:
            return {"applied": False, "why": "no measured source option"}
        opt = next((o for o in (spec.get("source") or ())
                    if str(o.get("kind")) == str(chosen)), None)
        if opt is None:
            return {"applied": False,
                    "why": f"chosen source {chosen!r} has no opener"}
        if self._jobs:
            return {"applied": False,
                    "why": "the chain already has ops; reopening the source "
                           "would not preserve them"}
        table = opt.get("table")
        if table is None and callable(opt.get("open")):
            table = opt["open"]()
        if table is None:
            return {"applied": False,
                    "why": f"chosen source {chosen!r} has no table/opener"}
        self._cols = {name: _source_col(self._kernel, name, table.column(name))
                      for name in table.names}
        self._order = list(self._cols)
        self._n = len(table)
        self._pending = None
        self._bufs = None
        self._memo = {}
        return {"applied": True, "kind": chosen}

    def _apply_adaptive(self, res, cache_dir=None, verify="manifest",
                        max_bytes=None, min_rows=None, min_bytes=None,
                        block_rows=None, apply_source=False):
        """Turn a decision ledger into the executor's own knobs.

        Returns the block size the execution must use (None = full).
        """
        if res.get("budget", {}).get("admissible") is False:
            raise plan.fail(
                "compile",
                "no admissible plan under the RAM budget: "
                + str(res["budget"].get("error")),
                "raise ram_budget_mb, lower block_rows_options, or split "
                "the chain")
        knobs = res.get("knobs") or {}
        applied = {}
        cs = knobs.get("cache") or {}
        if cs.get("enabled"):
            self._cache = {
                "dir": cache_dir, "policy": cs.get("policy", "auto"),
                "verify": verify,
                "max_bytes": (max_bytes if max_bytes is not None
                              else cs.get("max_bytes")),
                "read": bool(cs.get("read", True)),
                "write": bool(cs.get("write", True)),
                "min_rows": (int(cs["min_rows"])
                             if cs.get("min_rows") is not None
                             else (_STAGE_MIN_ROWS if min_rows is None
                                   else int(min_rows))),
                "min_bytes": (int(cs["min_bytes"])
                              if cs.get("min_bytes") is not None
                              else (_STAGE_MIN_BYTES if min_bytes is None
                                    else int(min_bytes))),
                "targets": list(cs.get("targets") or ()),
            }
            applied["cache"] = {"policy": cs.get("policy"),
                                "targets": list(cs.get("targets") or ()),
                                "read": bool(cs.get("read", True)),
                                "write": bool(cs.get("write", True))}
        else:
            self._cache = None
            applied["cache"] = {"enabled": False}
        chosen = set(cs.get("targets") or ())
        self._adaptive_target_dtypes = {
            st["out"]: st["dtype"] for st in res.get("stages") or ()
            if st["out"] in chosen and st.get("dtype")}
        if block_rows is None and knobs.get("block_rows"):
            block_rows = int(knobs["block_rows"])
        applied["block_rows"] = block_rows
        applied["incremental"] = (None if not knobs.get("incremental")
                                  else knobs["incremental"].get("chosen"))
        if apply_source:
            applied["source"] = self._apply_adaptive_source(
                res, self._adaptive_spec or {})
        elif knobs.get("source"):
            applied["source"] = {"applied": False,
                                 "chosen": knobs["source"],
                                 "why": "advisory: the chain already has ops"}
        else:
            applied["source"] = {"applied": False,
                                 "why": "no measured source option"}
        res["applied"] = applied
        return block_rows

    def _adaptive_plan(self, spec, cache_dir=None, max_bytes=None,
                       block_rows=None, min_rows=None, min_bytes=None):
        roots, targets, dtypes = self._stage_inputs()
        root = cache_dir if cache_dir is not None else (self._cache or {}).get(
            "dir")
        res = plan.tool("adaptive_plan")(
            self._jobs, roots=roots, targets=targets, dtypes=dtypes,
            nrows=self._n, cache_dir=root, policy=spec["policy"],
            repeats=spec["expected_runs"],
            ram_budget_mb=spec["ram_budget_mb"],
            block_rows=block_rows,
            block_rows_options=spec["block_rows_options"],
            learn=spec["learn"], learn_path=spec.get("learn_path"),
            profile=spec["profile"],
            source=spec["source"],
            appended_rows=spec.get("appended_rows") or 0,
            changed_block=spec.get("changed_block"),
            min_rows=min_rows, min_bytes=min_bytes,
            max_bytes=(max_bytes if max_bytes is not None
                       else spec["max_bytes"]))
        self._adaptive_spec = spec
        return res

    def _adaptive_finish(self):
        """Attach predicted vs actual to the ledger and calibrate locally."""
        ad = self._adaptive_report
        if ad is None or self._adaptive_t0 is None:
            return
        wall = round((time.perf_counter() - self._adaptive_t0) * 1000.0, 3)
        self._adaptive_t0 = None
        rep = self._cache_report or {}
        el = dict(rep.get("elapsed_ms") or {})
        counts = rep.get("counts") or {}
        brep = self._block_report or {}
        if brep:
            el.update({f"block_{k}": v
                       for k, v in (brep.get("elapsed_ms") or {}).items()})
        pred = (ad.get("pipeline") or {}).get("chosen_ms")
        pl = ad.get("pipeline") or {}
        wrote = int(rep.get("bytes_written") or 0) > 0
        if wrote and pl.get("first_run_ms") is not None:
            pred_run = pl["first_run_ms"]
        elif pl.get("later_run_ms") is not None:
            pred_run = pl["later_run_ms"]
        else:
            pred_run = pred
        # Learning compares against the RAW prediction: the reported one has
        # the stored factor applied, and feeding it back would erase it.
        pred_learn = ((pl.get("raw_first_run_ms") if wrote
                       else pl.get("raw_later_run_ms"))
                      or pl.get("raw_chosen_ms") or pred_run)
        actual = {"wall_ms": wall, "predicted_ms": pred_run,
                  "predicted_horizon_ms": pred,
                  "error_pct": (None if pred_run in (None, 0)
                                else round(100.0 * (wall - pred_run)
                                           / pred_run, 2)),
                  "phases_ms": el,
                  "cache_hits": counts.get("hits"),
                  "cache_misses": counts.get("misses"),
                  "bytes_read": rep.get("bytes_read"),
                  "bytes_written": rep.get("bytes_written"),
                  "blocks": brep.get("blocks"),
                  "block_hits": brep.get("hits"),
                  "block_misses": brep.get("misses"),
                  "peak_rss_note": "the process peak RSS is reported by the "
                                   "benchmark harness, not by the planner"}
        ad["actual"] = actual
        spec = self._adaptive_spec or {}
        if spec.get("learn"):
            pred_read = pred_write = 0.0
            for st in ad.get("stages") or []:
                c = st.get("costs") or {}
                if st.get("chosen") == "reuse" and c.get("read_ms") is not None:
                    pred_read += float(c["read_ms"])
                if st.get("chosen") == "materialize" \
                        and c.get("write_ms") is not None:
                    pred_write += float(c["write_ms"])
            obs = [{"key": "pipeline", "predicted_ms": pred_learn,
                    "actual_ms": wall,
                    "chosen": (ad.get("chunking") or {}).get("mode"),
                    "hits": counts.get("hits"), "misses": counts.get("misses"),
                    "bytes": (rep.get("bytes_read") or 0)
                             + (rep.get("bytes_written") or 0)}]
            if pred_read > 0 and el.get("read") is not None:
                obs.append({"key": "cache.read", "predicted_ms": pred_read,
                            "actual_ms": el.get("read")})
            if pred_write > 0 and el.get("write") is not None:
                obs.append({"key": "cache.write", "predicted_ms": pred_write,
                            "actual_ms": el.get("write")})
            # op.*: the execute phase is measured, per-op time is not. The
            # measured execute total is APPORTIONED by each stage's predicted
            # share, so the recorded factor is one global compute correction
            # -- never an independently measured per-op number (the ledger
            # says 'apportioned_from').
            executed = [st for st in ad.get("stages") or ()
                        if st.get("chosen") != "reuse"
                        and (st.get("costs") or {}).get("raw", {}).get("op_ms")
                        is not None]
            pred_exec = sum(float(st["costs"]["raw"]["op_ms"])
                            for st in executed)
            act_exec = el.get("execute")
            if executed and pred_exec > 0 and act_exec is not None \
                    and act_exec > 0:
                for st in executed:
                    p = float(st["costs"]["raw"]["op_ms"])
                    obs.append({"key": f"op.{st['op']}",
                                "predicted_ms": p,
                                "actual_ms": p * float(act_exec) / pred_exec,
                                "apportioned_from": "execute"})
            try:
                ad["learning"] = plan.tool("adaptive_learn")(
                    obs, path=spec.get("learn_path"),
                    model_version=(ad.get("profile") or {}).get(
                        "model_version"))
            except Exception as e:  # noqa: BLE001 - never fail a finished query
                ad["learning"] = {"recorded": [], "error": str(e)}

    def block_report(self):
        """Diagnostic report of the last blocked execution, or None.

        Carries the halo and state-carry facts, per-block rows and prefix
        rows, and (when the stage cache was enabled per block) hits, misses,
        bytes read/written -- the incremental evidence.
        """
        if self._block_report is None:
            return None
        return json.loads(json.dumps(self._block_report))

    def using_cache(self, cache=True, cache_dir=None, policy="auto",
                    verify="manifest", max_bytes=None, min_rows=None,
                    min_bytes=None):
        """Install a stage-cache spec for executions built from this chain.

        Same arguments as compile(cache=...). It matters before an op that
        executes EAGERLY inside the chain builder -- group() runs its
        grouping graph when it is called, so only a spec installed earlier
        can reuse its upstream stages. compile(cache=...) covers the final
        execution; using_cache(...) covers both.
        """
        self._branch()
        self._cache = _stage_cache_spec(cache, cache_dir, policy, verify,
                                        max_bytes, min_rows, min_bytes)
        return self

    def materialize(self, *columns):
        """Mark columns as reusable stages for a later cached execution.

        A marked stage is written to the persistent cache after it is
        computed and is served from it -- with its whole upstream subgraph
        pruned -- on a later identical run. Marking is a declaration only:
        nothing executes until compile(cache=...).
        """
        if not columns:
            raise plan.fail("materialize", "materialize needs >=1 column.",
                            "q.materialize('roll20')")
        self._branch()
        self._materialize = dict(self._materialize)
        for raw in columns:
            name = column_name(raw, "materialize")
            col = self._col(name, "materialize")
            if col.dtype is None:
                raise plan.fail(
                    "materialize",
                    f"column {name!r} has no declared logical dtype, so a "
                    "stored stage could not be typed on reuse.",
                    "materialize a column produced by a typed op")
            node = self._need(col)
            self._materialize[node] = col.dtype
        return self

    def _buffer(self, node):
        bufs = self._buffers()
        try:
            return bufs[node], bufs.get(node + "#validity")
        except KeyError:
            raise plan.fail(
                "compile",
                f"the Planner rewrote node {node!r}: CSE merged it into an "
                "identical earlier node, so its buffer no longer exists.",
                "file this against Semantic/TableExpr -- the facade memoizes "
                "expression binds and this node had no unique form") from None

    # -- column realization ---------------------------------------------
    def _codes_node(self, col):
        """int32 dictionary codes of a TEXT column, as a DAG source node.

        This is the §2.2 pre-pass: `dictionary_encode` OUTSIDE the graph,
        then `ir_series(codes, 'int32', validity=)`. Passing `validity=` is
        mandatory -- without it `ir_groupby` folds the NULL row's measure
        into group 0 and overstates `count` (GATE_semantics.md §1.3, L3).
        """
        if col.node is not None:
            return col.node
        if col.codes is not None:
            # Resident codes: emit them directly with this column's own
            # dictionary sidecar; no decode->encode round-trip. Validity
            # rides exactly as the encode path emits it.
            out = self._next(f"c_{col.name}")
            codes = np.ascontiguousarray(
                np.asarray(col.codes, dtype=np.int32))
            if col.validity is None:
                out = self._emit("series", out, codes, "int32")
            else:
                out = self._emit("series", out, codes, "int32", col.validity)
            col.node = out
            col.values = None
            col.codes = None
            col.validity = None
            return out
        enc = plan.prepass("dictionary_encode")(list(col.values), col.validity)
        out = self._next(f"c_{col.name}")
        codes = np.ascontiguousarray(np.asarray(enc["codes"], dtype=np.int32))
        enc_valid = plan.as_validity(enc["validity"])
        if enc_valid is None:
            out = self._emit("series", out, codes, "int32")
        else:
            out = self._emit("series", out, codes, "int32", enc_valid)
        col.node = out
        col.sidecar = _carrier_from_enc(enc)
        col.values = None
        col.validity = None
        return out

    def _text_key_lex(self, kcol, what="sort"):
        """TEXT key with codes remapped to the rank in the SORTED dictionary.

        Group/sort order for text keys is the lexicographic order of the text
        VALUES (owner decision 2026-12-13), not of whatever code numbers a
        caller-supplied dictionary happens to use. The engine's own
        dictionaries are already sorted, so this returns the same column
        untouched there; only a hand-built Series with an unsorted sidecar
        changes, and its grouped output carries the sorted dictionary.

        Code discipline (both runtimes, S13):
        - a NULL row does NOT participate in rank resolution. Its code is a
          placeholder (-1 or any invalid value) and is never used to index
          the dictionary; it is replaced by a safe rank before the remap and
          its validity is carried unchanged;
        - a VALID row must carry a code in [0, d). Anything else is a NAMED
          error here, never a silent -1 wrap (`rank[-1]`) or an IndexError.
        """
        if kcol.dtype != "text" or not kcol.sidecar:
            return kcol
        values = list(kcol.sidecar)
        d = len(values)
        node = self._need(kcol)
        codes, validity = self._buffer(node)
        codes = np.asarray(codes).reshape(-1)
        valid = (None if validity is None
                 else np.asarray(validity, dtype=bool).reshape(-1))
        bad = (codes < 0) | (codes >= d)
        if valid is not None:
            bad &= valid
        if bad.any():
            row = int(np.flatnonzero(bad)[0])
            raise plan.fail(
                what,
                f"TEXT row {row} has dictionary code {int(codes[row])} outside "
                f"[0, {d}) for {d} dictionary entries; a valid row must carry "
                "a real dictionary code.",
                "rebuild the column with dictionary_encode so the codes "
                "index the column's own dictionary")
        order = sorted(range(d), key=lambda i: values[i])
        if all(i == order[i] for i in range(d)):
            return kcol
        rank = np.empty(d, dtype=np.int32)
        rank[order] = np.arange(d, dtype=np.int32)
        safe = codes
        if valid is not None and not valid.all():
            safe = codes.copy()
            safe[~valid] = 0          # NULL placeholder: never a dictionary index
        new_codes = np.ascontiguousarray(rank[safe.astype(np.int64)])
        out = self._next(f"tk_{kcol.name}")
        if validity is None:
            out = self._emit("series", out, new_codes, "int32")
        else:
            out = self._emit("series", out, new_codes, "int32", validity)
        return Col(kcol.name, "text", out,
                   sidecar=[values[i] for i in order])

    def _partition_node(self, part, op):
        """Partition key codes for a window op: any groupable column, NULL-free.

        TEXT travels as its sorted-dictionary ranks (the `group` rule), so a
        partition never compares codes across dictionaries. Returns the DAG
        node of the key codes.
        """
        pcol = self._text_key_lex(self._col(part, op), what=op)
        if pcol.dtype not in ("int32", "int64", "bool", "text", "timestamp"):
            raise plan.fail(
                op,
                f"partition_by column {part!r} has dtype {pcol.dtype!r}; v1 "
                "partitions need integer, timestamp, bool or text.",
                "encode the key to int32 codes first")
        self._refuse_null_key(pcol)
        return self._need(pcol)

    def _need(self, col):
        """DAG node of a column (sources are materialized on demand)."""
        if col.dtype == "text":
            return self._codes_node(col)
        if col.node is not None:
            return col.node
        out = self._next(f"s_{col.name}")
        values = np.ascontiguousarray(np.asarray(col.values))
        if col.validity is None:
            out = self._emit("series", out, values, col.dtype)
        else:
            out = self._emit("series", out, values, col.dtype, col.validity)
        col.node = out
        return out

    def _validity_of(self, col):
        """Validity of a column without materializing its values.

        Internal validity-only readers (the NULL-key guard) must not pay a
        text decode for a resident-codes source column.
        """
        if col.node is None:
            return col.validity
        _, validity = self._buffer(col.node)
        return plan.as_validity(validity)

    def material(self, col):
        """(values, validity) of a column in the CURRENT row space."""
        if col.node is None:
            if col.codes is not None:
                # Explicit materialization is where decoding belongs: the
                # caller asked for values, so decode with THIS column's
                # own sidecar (never another column's dictionary).
                return (plan.decode_text(col.codes, col.sidecar or [""],
                                         col.validity),
                        col.validity)
            return col.values, col.validity
        buf, validity = self._buffer(col.node)
        return plan.as_array(buf), plan.as_validity(validity)

    def _text_values(self, col):
        """Decoded [str|None] of a TEXT column in the current row space.

        A source column already holds decoded values; once the column has a
        DAG node it holds int32 codes, and the sidecar recorded by
        `_codes_node` decodes them.
        """
        if col.node is None:
            if col.codes is not None:
                return plan.decode_text(col.codes, col.sidecar or [""],
                                        col.validity)
            return list(col.values)
        codes, validity = self.material(col)
        return plan.decode_text(codes, col.sidecar or [""], validity)

    # -- the one loud guard ----------------------------------------------
    def _refuse_null_key(self, col):
        validity = self._validity_of(col)
        n_null = plan.null_count(validity)
        if n_null:
            raise plan.fail(
                "group",
                f"key column {col.name!r} has {n_null} NULL rows; v0 does "
                "not group NULL keys -- NULL keys are silently dropped "
                "(Drivers/CPU/_lib/cpu.py:3325), so a NULL group is an "
                "ABSENT value, not a wrong one, and cannot be told apart "
                "from the answer.",
                "filter those rows out before group()")

    # -- the text-comparison and integer-division guards -------------------
    def _cmp_guard(self, cmp_op, left, right, op):
        """Every way a `cmp` can reach a text column or a bare string.

        Measured on the pre-fix tree: `ir_compare` takes its right operand as
        a BUFFER NAME (`Drivers/CPU/_lib/cpu.py:3139`), so a string literal
        arrives as a lookup key and the driver answers `KeyError: 'pro'` --
        an exception that names nothing. The capability exists (`str_eq`), the
        public comparison spelling was a trap.

        The decisions, per operator:

        * `==` / `!=`, TEXT column against a **string scalar**: lower through
          `dict_equal_lut` (`col = needle`,
          `src/Relational/DomainLUT/_lib/text_lut.py:307`) -- the same
          primitive, and the same `codes_lut_mask(validities=[...])` LIST
          discipline, that `isin` uses and that the semantic gate verified.
          `!=` is `==` composed with `not_()`, which is correct under 3VL.
          A NULL value never matches: the codes sidecar carries the validity.
        * `<`, `<=`, `>`, `>=` on text: NO lowering. Ordering on text needs a
          collation, and the engine defines none -- its dictionary codes are
          RANKs, not values, so comparing them would answer a different
          question than the one asked.
        * everything else that involves text or a string literal: refuse.
          None of it may reach the driver as a buffer lookup.
        """
        ltype = self._dtype_of(left, op)
        left_is_text = ltype == "text"
        right_is_expr = isinstance(right, Expr)
        right_is_str = isinstance(right, str)
        if not left_is_text:
            # A TEXT column on the RIGHT is the same trap the `bin` family
            # closed in `_refuse_text_bin`, on the comparison side and for
            # the same reason: `ir_compare` takes its right operand as a
            # BUFFER NAME (`Drivers/CPU/_lib/cpu.py:3139`), and a text column
            # IS a buffer -- of `dictionary_encode` codes, which are RANKS.
            # MEASURED on `n = [1,2,3]` (int32), `p = ['b','a','c']` (codes
            # `[1,0,2]`), BEFORE this check:
            #     n <  p -> 0 rows    n == p -> 1 row ['b']
            #     n >= p -> 3 rows    n != p -> 2 rows ['a','c']
            # Right shape, plausible rows, no exception; pandas raises
            # TypeError for all four because there is no defined answer.
            rtype = self._dtype_of(right, op) if right_is_expr else None
            if rtype == "text":
                colname = right.name if isinstance(right, Expr) else right
                raise plan.fail(
                    op,
                    f"{_CMP_TO_NODE[cmp_op]} on TEXT column {colname!r} (the "
                    "right operand) is refused: a text column is a "
                    "dictionary_encode CODE vector in the DAG, and those "
                    "codes are RANKS, not values, so comparing a numeric "
                    "column against them answers a different question. "
                    "Measured on n=[1,2,3] against p=['b','a','c']: "
                    "'<' kept 0 rows, '==' kept 1, '>=' kept 3, '!=' kept 2 "
                    "-- all plausible, none correct. v0 has no "
                    "text-to-numeric comparison node.",
                    f"compare membership instead: "
                    f"q.c({colname!r}).str_eq('...') or "
                    f"q.c({colname!r}).isin([...])")
            if right_is_str:
                raise plan.fail(
                    op,
                    f"{_CMP_TO_NODE[cmp_op]} against the string literal "
                    f"{right!r}: column {left.name!r} is {ltype!r}, not text, "
                    "and the driver would receive the literal as a buffer "
                    "name to look up (Drivers/CPU/_lib/cpu.py:3139).",
                    "compare a numeric column with a number: "
                    f"q.c('price') > 0")
            return
        colname = left.name if isinstance(left, Expr) else left
        if cmp_op in ("lt", "le", "gt", "ge"):
            raise plan.fail(
                op,
                f"{_CMP_TO_NODE[cmp_op]} on TEXT column {colname!r}: ordering on "
                "text has no lowering, because it needs a collation the engine "
                "does not define (the dictionary codes are ranks, not values).",
                "compare membership instead: "
                f"q.c({colname!r}).isin([...]) or "
                f"q.c({colname!r}).str_eq({right!r})")
        if right_is_expr or not right_is_str:
            raise plan.fail(
                op,
                f"{_CMP_TO_NODE[cmp_op]} on TEXT column {colname!r} against "
                f"{right!r}: v0 compares text only against a string scalar. "
                "There is no text-to-text comparison node, and a non-string "
                "right operand would reach the driver as a buffer lookup "
                "(Drivers/CPU/_lib/cpu.py:3139).",
                f"q.c({colname!r}).str_eq('...') -- and for 'not equal', "
                f"q.c({colname!r}).str_eq('...').not_()")
        # == / != against a string scalar: the one supported spelling.
        # Returns the NODE (not the (node, dtype) pair), so the caller wraps
        # it; `return None` below means "proceed with ir_compare".
        needle = Expr("isin", colname, [right])
        if cmp_op == "ne":
            needle = Expr("logic", arg=("not", needle, None))
        # rebind through the memo so the eq/ne pair shares one node with any
        # isin() of the same needle and the row-space epoch still applies.
        return self._bind(needle, op)[0]

    # -- the const / scalar-operand normalisation --------------------------
    @staticmethod
    def _const_operand(value):
        """`expr.const(v)` -> v. Anything else is returned unchanged.

        `expr.const` is the facade's own representation of a scalar constant
        and it is NOT a DAG node -- it was never one. `_bind_new` used to send
        every Expr down the node path, so `c('v') - const(1.0)` reached
        `ir_map(out, node, 'sub', Expr(const 1.0))`: through the facade's own
        Expr class the node bind refused first with a message about PREDICATES
        (naming the wrong cause), and through any other Expr class the object
        went straight into the C driver, which answered
        `TypeError: int() argument must be a string, a bytes-like object or a
        real number, not 'Expr'`. Either way the constant did not lower.
        """
        if isinstance(value, Expr) and value.kind == "const":
            return value.arg
        return value

    @staticmethod
    def _is_literal(value):
        """True when the operand is a scalar LITERAL, not an expression."""
        return not isinstance(value, Expr)

    def _refuse_non_numeric(self, value, node_op, side, op, colname):
        """A scalar operand that is not a number.

        `ir_map` decides between "a scalar value" and "a second input buffer"
        with `isinstance(value, str)` (src/Semantic/IR/_lib/nodes.py:79), so a
        str operand is read as a buffer NAME to look up and the driver answers
        `KeyError: 'a'` -- an exception that names the literal and nothing
        else. `None` and a list reach it as an array/None and come back a numpy
        TypeError or a broadcast ValueError. pandas says the whole thing in one
        line: `str` + `int` is not defined. Same shape as `_cmp_guard`, which
        already owns the same trap on `ir_compare`.
        """
        which = f" on column {colname!r}" if colname else ""
        raise plan.fail(
            op,
            f"{node_op} with the {side} operand {value!r}{which} is refused: "
            "ir_map / ir_compare carry a NUMBER in their scalar operand, and a "
            "non-numeric one does not stop at the facade. A str is read by "
            "ir_map as the name of a second input buffer "
            "(src/Semantic/IR/_lib/nodes.py:79) and reaches the driver as a "
            "buffer lookup keyed by the literal itself; None and a list reach "
            "it as an array and come back a numpy TypeError or a broadcast "
            "ValueError. pandas refuses here too: there is no defined result.",
            "arithmetic and comparison take a number: "
            "q.c('price') > 0, q.c('price') * 2")

    def _refuse_text_bin(self, left, right, node_op, op):
        """The WHOLE `bin` family on a TEXT column -- six operators, one cause.

        `_codes_node` turns a TEXT column into `dictionary_encode` codes, and
        those codes are RANKS, not values. Measured on `['b','a','c']`: the
        sidecar is `['a','b','c']` and the codes are `[1, 0, 2]`, so
        `c('p') + 1` answered `[2, 1, 3]`, `* 2` answered `[2, 0, 4]`, and
        `/ 2`, `% 2`, `** 2` each answered a third set of plausible wrong
        numbers -- six operators, zero guards, no exception. `ir_map` has no
        text mode: it is one numeric buffer plus a scalar.

        `cumsum`, `shift`, `group` and `reduce` already refuse a text column
        for exactly this reason (the scan guard above, and the group/reduce
        type guards). `bin` was the one that did not.

        Refused BEFORE any node is emitted, so jobs[] is untouched.
        """
        for side, operand in (("left", left), ("right", right)):
            if self._dtype_of(operand, op) != "text":
                continue
            colname = operand.name if isinstance(operand, Expr) else operand
            raise plan.fail(
                op,
                f"{node_op} on TEXT column {colname!r} (the {side} operand) is "
                "refused: a text column is a dictionary_encode CODE vector in "
                "the DAG, and those codes are RANKS, not values. Measured on "
                "['b','a','c']: the sidecar is ['a','b','c'] and the codes are "
                "[1, 0, 2], so arithmetic on them returns plausible wrong "
                "numbers with no error, where pandas raises TypeError. "
                "ir_map has no text mode -- it is one numeric buffer plus a "
                "scalar.",
                "measure the text first: q.c('p').str_len() is an int32 "
                "code-point count, and arithmetic on THAT is defined -- "
                "q.c('p').str_len() + 1 means what it says")

    def _bin_operands(self, fn, left, right, op):
        """`bin` operands -> (buffer Expr on the left, node-or-scalar right).

        `ir_map(out, inp, fn, value)` has ONE slot for the buffer and ONE for
        the scalar, in that order, so where the scalar sits is part of the
        question:

        * scalar on the RIGHT: already representable, nothing to do;
        * scalar on the LEFT: representable only where the two commute. `add`
          and `mul` do, so they are swapped -- `1 + c('v')` is `c('v') + 1`,
          the same numbers. `sub`, `truediv`, `mod` and `pow` do NOT (`10 - 2`
          is 8, `2 - 10` is -8), so those refuse and say why, rather than
          silently answering the other question.
        """
        if self._is_literal(left):
            if isinstance(left, str) or not isinstance(left, _NUMERIC_SCALARS):
                self._refuse_non_numeric(left, plan.MAP_FN[fn], "left", op, None)
            if fn not in _COMMUTATIVE_BIN:
                raise plan.fail(
                    op,
                    f"{fn} with the scalar {left!r} on the LEFT has no "
                    f"lowering: ir_map(out, inp, {plan.MAP_FN[fn]!r}, value) "
                    "takes one buffer and one scalar in that order, and only "
                    "add and mul commute -- for the rest, swapping the "
                    "operands answers a DIFFERENT question (10 - 2 is 8 and "
                    "2 - 10 is -8; 10 % 2 is 0 and 2 % 10 is 2).",
                    f"put the column on the left, where the primitive is "
                    f"defined: q.c('v') - 2")
            if self._is_literal(right):
                raise plan.fail(
                    op,
                    f"{fn} between two literals ({left!r} and {right!r}) has "
                    "no column to compute over, and evaluating it in Python "
                    "would make a derived column's dtype depend on which "
                    "expression happened to consume it.",
                    "derive from a column: q.c('v') + 2")
            left, right = right, left
        if self._is_literal(right) and (
                isinstance(right, str)
                or (not isinstance(right, _NUMERIC_SCALARS)
                    and _timestamp_scalar_us(right) is None)):
            colname = left.name if isinstance(left, Expr) else repr(left)
            self._refuse_non_numeric(right, plan.MAP_FN[fn], "right", op, colname)
        return left, right

    def _cmp_operands(self, cmp_op, left, right, op):
        """`cmp` operands -> (buffer Expr on the left, node-or-scalar right).

        A scalar on the LEFT is mirrored rather than refused: every comparison
        has an exact mirror (`2 < c('v')` IS `c('v') > 2`), so the operand
        order is normalised and the existing right-hand path owns the rest. A
        str on the right is NOT touched here -- `_cmp_guard` owns it, because
        text `==` a string scalar is the one lowering that does exist.
        """
        if self._is_literal(left):
            if isinstance(left, str) or not isinstance(left, _NUMERIC_SCALARS):
                self._refuse_non_numeric(left, _CMP_TO_NODE[cmp_op], "left", op,
                                         None)
            if self._is_literal(right):
                raise plan.fail(
                    op,
                    f"{_CMP_TO_NODE[cmp_op]} between two literals ({left!r} "
                    f"and {right!r}) has no column to compare, and evaluating "
                    "it in Python would make a predicate depend on which "
                    "expression happened to consume it.",
                    "compare a column: q.c('price') > 0")
            cmp_op, left, right = _CMP_MIRROR[cmp_op], right, left
        if self._is_literal(right) and not isinstance(right, str) and (
                not isinstance(right, _NUMERIC_SCALARS)
                and _timestamp_scalar_us(right) is None):
            colname = left.name if isinstance(left, Expr) else repr(left)
            self._refuse_non_numeric(right, _CMP_TO_NODE[cmp_op], "right", op,
                                     colname)
        return cmp_op, left, right

    # -- expression binding ---------------------------------------------
    # -- S14 Block 3: timestamp rules ---------------------------------------
    def _bind_timestamp_bin(self, fn, left, right, ld, rd, op):
        """The only arithmetic a timestamp has: subtraction.

        timestamp - timestamp -> int64 duration in us; timestamp - datetime
        scalar -> int64 duration. Everything else is refused by name: an
        instant is not a multiplicand and a bare number carries no unit.
        """
        if fn != "sub" or ld != "timestamp":
            raise plan.fail(
                op,
                f"{fn} between {ld!r} and {rd!r} involves a timestamp: an "
                "instant is not a multiplicand and a bare number carries no "
                "unit.",
                "shift a timestamp with dt_offset(amount, unit), or subtract "
                "two timestamps for a duration")
        lnode = self._bind(left, op)[0]
        if isinstance(right, Expr):
            if rd != "timestamp":
                raise plan.fail(
                    op,
                    f"timestamp - {rd!r} has no meaning: the right operand "
                    "must be a timestamp.",
                    "subtract two timestamp columns, or a datetime scalar")
            rnode = self._bind(right, op)[0]
            out = self._emit("map", self._next("m"), lnode, "sub", rnode)
        else:
            us = _timestamp_scalar_us(right)
            if us is None:
                raise plan.fail(
                    op,
                    f"timestamp - {right!r} has no meaning: the right operand "
                    "is not a datetime.",
                    "pass a np.datetime64 / datetime / pandas.Timestamp")
            out = self._emit("map", self._next("m"), lnode, "sub", us)
        return out, "int64"

    def _bind_timestamp_cmp(self, cmp_op, left, right, ld, rd, op):
        """Compare a timestamp with a timestamp or a datetime scalar (int64)."""
        if ld != "timestamp":
            raise plan.fail(
                op,
                f"{_CMP_TO_NODE[cmp_op]} between {ld!r} and a timestamp is "
                "refused: an instant is not a number.",
                "compare a timestamp with another timestamp or a datetime "
                "scalar")
        lnode = self._bind(left, op)[0]
        if isinstance(right, Expr):
            if rd != "timestamp":
                raise plan.fail(
                    op,
                    f"timestamp {_CMP_TO_NODE[cmp_op]} {rd!r} has no meaning.",
                    "compare two timestamp columns, or a datetime scalar")
            rnode = self._bind(right, op)[0]
            out = self._emit("compare", self._next("cmp"), lnode, rnode,
                             _CMP_TO_NODE[cmp_op])
        else:
            us = _timestamp_scalar_us(right)
            if us is None:
                raise plan.fail(
                    op,
                    f"timestamp {_CMP_TO_NODE[cmp_op]} {right!r} has no "
                    "meaning: the right operand is not a datetime.",
                    "pass a np.datetime64 / datetime / pandas.Timestamp")
            out = self._emit("compare", self._next("cmp"), lnode, us,
                             _CMP_TO_NODE[cmp_op])
        return out

    def _bind_lane(self, operand, have, lane, op):
        """Bind `operand` and promote it to `lane` with one explicit cast.

        The map primitive computes on its LEFT operand and casts the result
        back to it, so an operand narrower than the lane the answer needs
        must be cast BEFORE the op -- never after (contract section 10).
        `have is None` (unprovable dtype) is cast too: `_target_lane` only
        asks for float64 in that case, which cannot truncate an unknown.
        """
        node, bound = self._bind(operand, op)
        have = bound if bound is not None else have
        if (lane is None or have == lane or lane == "text"
                or have == "text"):
            return node
        return self._emit("cast", self._next("k"), node, lane)

    def _bind(self, expr, op="filter"):
        """Expr -> (node name, declared logical dtype or None).

        Memoized by (row-space epoch, the expression's structural key). The key
        is also what keeps the Planner's CSE from rewriting a facade node name
        (see `expr.expr_key`); the epoch is what keeps the cache from surviving
        a change of row order or row count, where the same expression denotes a
        different column.
        """
        key = (self._space, expr_key(expr))
        hit = self._memo.get(key)
        if hit is not None:
            return hit
        bound = self._bind_new(expr, op)
        self._memo[key] = bound
        return bound

    def _bind_new(self, expr, op="filter"):
        if isinstance(expr, Expr):
            if expr.kind == "col":
                col = self._col(expr.name, op)
                return self._need(col), col.dtype
            if expr.kind == "const":
                raise plan.fail(
                    op, f"a bare literal {expr.arg!r} is not a predicate.",
                    "compare a column: q.c('price') > 0")
            if expr.kind == "bin":
                fn, left, right = expr.arg
                left, right = (self._const_operand(left),
                               self._const_operand(right))
                left, right = self._bin_operands(fn, left, right, op)
                # BEFORE any bind: the guards must not even emit the left
                # operand's own node, so a refusal leaves jobs[] untouched.
                self._refuse_text_bin(left, right, plan.MAP_FN[fn], op)
                ld = self._dtype_of(left, op)
                rd = (self._dtype_of(right, op) if isinstance(right, Expr)
                      else _literal_lane(right, ld))
                if ld == "timestamp" or rd == "timestamp":
                    return self._bind_timestamp_bin(fn, left, right, ld, rd, op)
                lane = "float64" if fn == "truediv" else _target_lane(ld, rd)
                lnode = self._bind_lane(left, ld, lane, op)
                target = (self._bind_lane(right, rd, lane, op)
                          if isinstance(right, Expr) else right)
                out = self._emit("map", self._next("m"), lnode,
                                 plan.MAP_FN[fn], target)
                return out, lane
            if expr.kind == "cast":
                source, dtype = expr.arg
                sdt = self._dtype_of(source, op)
                if sdt == "text":
                    raise plan.fail(
                        op,
                        "cast on TEXT is refused: a text column executes as "
                        "int32 dictionary CODES, and those codes are ranks, "
                        "not values -- a cast would silently reinterpret them.",
                        "cast a numeric/bool column, or decode text at the "
                        "boundary (to_pandas / to_arrow)")
                if sdt == "timestamp":
                    raise plan.fail(
                        op,
                        "cast on a timestamp is refused: an instant does not "
                        "become a number by accident.",
                        "subtract an epoch (timestamp - timestamp) or map it "
                        "back at the boundary (to_numpy / to_pandas)")
                node, _ = self._bind(source, op)
                if sdt == dtype:
                    return node, dtype
                out = self._emit("cast", self._next("k"), node, dtype)
                return out, dtype
            if expr.kind == "cmp":
                cmp_op, left, right = expr.arg
                left, right = (self._const_operand(left),
                               self._const_operand(right))
                cmp_op, left, right = self._cmp_operands(cmp_op, left, right, op)
                lowered = self._cmp_guard(cmp_op, left, right, op)
                if lowered is not None:
                    # text == / != a string scalar: lowered through the LUT,
                    # so there is no ir_compare node to emit at all.
                    return lowered, "bool"
                # S14: compare in the matrix lane, exactly like arithmetic.
                # The driver promotes internally too, but with NumPy's weak
                # scalar rule (f32 vs an inexact float literal rounds the
                # literal); casting first makes the documented lane explicit.
                ld = self._dtype_of(left, op)
                rd = (self._dtype_of(right, op) if isinstance(right, Expr)
                      else _literal_lane(right, ld))
                if ld == "timestamp" or rd == "timestamp":
                    return (self._bind_timestamp_cmp(cmp_op, left, right, ld,
                                                     rd, op), "bool")
                lane = _target_lane(ld, rd)
                if lane is not None and lane != "text":
                    lnode = self._bind_lane(left, ld, lane, op)
                    target = (self._bind_lane(right, rd, lane, op)
                              if isinstance(right, Expr) else right)
                else:
                    lnode = self._bind(left, op)[0]
                    target = (self._bind(right, op)[0]
                              if isinstance(right, Expr) else right)
                out = self._emit("compare", self._next("cmp"), lnode, target,
                                 _CMP_TO_NODE[cmp_op])
                return out, "bool"
            if expr.kind == "logic":
                logic_op, a, b = expr.arg
                anode, _ = self._bind(a, op)
                if logic_op == "not":
                    out = self._emit("mask", self._next("mk"), anode, None,
                                     "not")
                else:
                    out = self._emit("mask", self._next("mk"), anode,
                                     self._bind(b, op)[0], logic_op)
                return out, "bool"
            if expr.kind == "where":
                then_e, cond_e, else_e = expr.arg
                cnode, cdtype = self._bind(cond_e, op)
                if cdtype != "bool":
                    raise plan.fail(
                        op,
                        f"where condition must be a boolean predicate, got "
                        f"{cdtype!r}.",
                        "use a comparison: c('a') > 0, or is_null()")
                tnode, tdtype = self._bind(then_e, op)
                if isinstance(else_e, Expr):
                    fnode, fdtype = self._bind(else_e, op)
                else:
                    # ir_where takes SERIES NAMES; a literal is emitted as a
                    # constant column of the CURRENT row space. `self._n` is
                    # the SOURCE length and goes stale after filter/limit, so
                    # the count comes from nrows() -- the same public method a
                    # user would call (it materializes only when a row-count
                    # changing node exists; a plain table answers from _n).
                    _lit, fdtype = _where_literal(else_e)
                    if _lit is None:
                        raise plan.fail(
                            op, f"where else-branch literal {else_e!r} has no "
                            "lowering.", "pass a column or a numeric literal")
                    # ONE element, not nrows(): `where` broadcasts a length-1
                    # branch, so the node does not depend on a row count the
                    # chain would have to execute to learn.
                    fnode = self._emit(
                        "series", self._next("lit"),
                        np.asarray([_lit], dtype=np.asarray(_lit).dtype),
                        fdtype)
                for side, dt in (("then", tdtype), ("else", fdtype)):
                    if dt == "text":
                        raise plan.fail(
                            op,
                            f"where {side}-branch is TEXT; v1 CASE is "
                            "numeric/bool only.",
                            "decode the text first, or use filter()")
                    if dt == "timestamp":
                        raise plan.fail(
                            op,
                            f"where {side}-branch is a timestamp; v1 CASE is "
                            "numeric/bool only (a timestamp has no select lane).",
                            "select on a numeric column, or filter the rows")
                _T = {"int32": np.int32, "int64": np.int64,
                      "float32": np.float32, "float64": np.float64,
                      "bool": np.bool_}
                if tdtype in _T and fdtype in _T:
                    rdtype = np.result_type(_T[tdtype], _T[fdtype])
                else:
                    # One side is not knowable: declare None instead of
                    # guessing from the other side alone (the driver's
                    # np.where promotion is the authority at execution).
                    rdtype = None
                out = self._emit("where", self._next("w"), cnode, tnode, fnode)
                if rdtype is None:
                    return out, None
                # np.dtype(...).name IS the logical name for the five
                # supported dtypes; logical_of takes a buffer, not a dtype.
                return out, np.dtype(rdtype).name
            if expr.kind == "isin":
                return self._bind_isin(expr.name, expr.arg), "bool"
            if expr.kind == "null":
                return self._bind_is_null(expr.name), "bool"
            if expr.kind == "fill":
                return self._prep_out(
                    self._bind_fill_null(expr.name, expr.arg, op))
            if expr.kind == "coalesce":
                return self._prep_out(
                    self._bind_coalesce(expr.name, expr.arg, op))
            if expr.kind == "replace":
                return self._prep_out(
                    self._bind_replace(expr.name, dict(expr.arg), op))
            if expr.kind == "tonum":
                return self._bind_str_to_number(expr.name, expr.arg, op)
            if expr.kind == "cleantext":
                res = self._bind_text_clean(self._col(expr.name, op),
                                            expr.arg[0], op)
                return res.node, "text"
            if expr.kind == "text":
                text_op, arg = expr.arg
                col = self._col(expr.name, op)
                if col.dtype != "text":
                    raise plan.fail(
                        op,
                        f"{text_op} needs a TEXT column, {col.name!r} is "
                        f"{col.dtype!r}.",
                        "use q.c('name') arithmetic instead")
                if text_op == "str_contains" and isinstance(arg, str):
                    # Dictionary-LUT lowering (Wave-1 slice 6): substring
                    # match over the D distinct sidecar values, applied to
                    # codes -- no per-row decode, no UCS4 conversion. Any
                    # failure falls through to the legacy decoded path.
                    try:
                        return self._bind_contains(col, arg), "bool"
                    except Exception:  # noqa: BLE001 -- legacy fallback below
                        pass
                out = self._next("t")
                dec = self._next("td")
                dec = self._emit("text_decode", dec, self._need(col),
                                 dictionary=_dictionary_list(col.sidecar))
                out = self._emit(plan.TEXT_OP_NODE[text_op], out, None,
                                 *(() if arg is None else (arg,)), inp=dec)
                return out, ("int32" if text_op == "str_len" else "bool")
            if expr.kind == "scan":
                scan_op, arg = expr.arg[0], expr.arg[1]
                # The SOURCE is a nested expression when there is one, and the
                # column name otherwise (`expr._scan`). Binding it through
                # `_bind` -- not through `_col`/`_need` -- is what keeps the
                # row-space epoch: `sort`/`filter`/`limit` bump `_space`, so a
                # re-bound nested scan misses the memo and reads POST-op data
                # instead of handing back the pre-op node.
                source = expr.arg[2] if len(expr.arg) == 3 else expr.name
                snode, sdtype = self._bind(source, op)
                if sdtype == "text":
                    colname = source if isinstance(source, str) else source.name
                    raise plan.fail(
                        op,
                        f"{scan_op} on TEXT column {colname!r} is meaningless "
                        "(dictionary codes are ranks, not values).",
                        f"derive a numeric column, then {scan_op}")
                if sdtype == "timestamp" and scan_op == "cumsum":
                    raise plan.fail(
                        op,
                        "cumsum over a timestamp has no meaning: an instant "
                        "is not a summand.",
                        "shift() a timestamp is supported; extract a "
                        "component (dt_extract) before accumulating")
                if sdtype == "bool":
                    # Measured: ir_cumsum / ir_shift accept int32/float32/float64
                    # only and refuse a packed bool vector
                    # (Drivers/CPU/_lib/cpu.py:1262, :3308). So a scan over a
                    # comparison has NO lowering -- and the engine says so only
                    # at execute time, after the node is already in jobs[].
                    # Refused here instead, at bind time, with a v0 fix.
                    raise plan.fail(
                        op,
                        f"{scan_op} has no lowering over the boolean mask "
                        f"{source!r}: ir_cumsum/ir_shift cover int32/float32/"
                        "float64 only and reject a packed bool vector "
                        "(Drivers/CPU/_lib/cpu.py:1262). v0 has no cast and no "
                        "where, so a mask cannot become numbers inside the DAG.",
                        "use the comparison as a filter mask: "
                        f".filter(q.c('y') > 3)")
                out = self._next("sc")
                if scan_op == "cumsum":
                    return self._emit("cumsum", out, snode), sdtype
                return self._emit("shift", out, snode, arg), sdtype
            if expr.kind in ("rolling", "expanding"):
                agg = expr.arg[0]
                if expr.kind == "rolling":
                    w, mp = expr.arg[1], expr.arg[2]
                    rest = expr.arg[3:]
                else:
                    w, mp = None, expr.arg[1]
                    rest = expr.arg[2:]
                source = rest[0] if rest else expr.name
                part = rest[1] if len(rest) > 1 else None
                snode, sdtype = self._bind(source, op)
                odtype = _rolling_dtype(sdtype, agg)
                if odtype is None:
                    if sdtype is None:
                        raise plan.fail(
                            op,
                            f"{expr.kind} cannot infer the dtype of {source!r} "
                            "at bind time: arithmetic results carry no "
                            "declared dtype in v0.",
                            "roll a column whose dtype is declared (an "
                            "ingested column, where(), or another rolling "
                            "result): v0 has no cast")
                    raise plan.fail(
                        op,
                        f"{expr.kind} needs an int32/int64/float32/float64 "
                        f"column, {source!r} is {sdtype!r}.",
                        "use a numeric column: bool and text have no window "
                        "aggregate")
                pnode = self._partition_node(part, op) if part is not None \
                    else None
                if expr.kind == "rolling":
                    out = self._next("rw")
                    out = self._emit("rolling_agg", out, snode, agg, w, mp,
                                     partition=pnode)
                else:
                    out = self._next("ex")
                    out = self._emit("expanding_agg", out, snode, agg, mp,
                                     partition=pnode)
                return out, odtype
            if expr.kind == "ewm":
                alpha, adjust, mp, source = expr.arg
                snode, sdtype = self._bind(source, op)
                if sdtype not in ("int32", "int64", "float32", "float64"):
                    raise plan.fail(
                        op,
                        f"ewm needs an int32/int64/float32/float64 column, "
                        f"{source!r} is {sdtype!r}.",
                        "use a numeric column: bool and text have no window "
                        "aggregate")
                out = self._next("ew")
                out = self._emit("ewm_agg", out, snode, alpha, adjust, mp)
                return out, "float64"
            if expr.kind == "dt":
                component, source = expr.arg
                snode, sdtype = self._bind(source, op)
                if sdtype != "timestamp":
                    raise plan.fail(
                        op,
                        f"dt_extract needs a timestamp column, got "
                        f"{sdtype!r}.",
                        "ingest the column from a datetime source "
                        "(from_pandas/from_arrow/from_numpy) first")
                out = self._emit("datetime_extract", self._next("dt"), snode,
                                 component)
                return out, "int64"
            if expr.kind == "dt_offset":
                us, source = expr.arg
                snode, sdtype = self._bind(source, op)
                if sdtype != "timestamp":
                    raise plan.fail(
                        op,
                        f"dt_offset needs a timestamp column, got {sdtype!r}.",
                        "ingest the column from a datetime source first")
                out = self._emit("map", self._next("m"), snode, "add", us)
                return out, "timestamp"
            raise plan.fail(op, f"unsupported expression {expr!r}.",
                            "use filter(q.c('x') > 0)")
        if isinstance(expr, str):
            col = self._col(expr, op)
            return self._need(col), col.dtype
        raise plan.fail(
            op,
            f"{op} needs an expression from q.c(...), got "
            f"{type(expr).__name__}.",
            f"{op}(q.c('price') > 0)")

    def _bind_contains(self, col, needle):
        """`str_contains(needle)` via dictionary LUT (mirrors _bind_isin).

        `dict_contains_lut(sidecar, needle)` is the D-scale form of
        `col LIKE '%needle%'` (case-sensitive, code-point substring --
        DomainLUT text_lut.py:276), exactly the semantics of the legacy
        decoded per-row path and of Python `needle in value`.
        `codes_lut_mask` gates NULL rows to data-False; the codes'
        validity is carried onto the mask node so `not_()` keeps NULL
        rows UNKNOWN (3VL), identical to the isin lowering.
        """
        self._codes_node(col)
        if not col.sidecar:
            raise plan.fail(
                "filter",
                f"str_contains on TEXT column {col.name!r} has no dictionary",
                "use a dictionary-encoded text column")
        codes, validity = self.material(col)
        lut = np.asarray(
            plan.prepass("dict_contains_lut")(col.sidecar, needle),
            dtype=bool)
        if lut.shape != (len(col.sidecar),):
            raise plan.fail(
                "filter",
                f"dict_contains_lut returned shape {lut.shape} for a "
                f"dictionary of {len(col.sidecar)} values",
                "file against DomainLUT")
        mask = np.ascontiguousarray(
            np.asarray(plan.prepass("codes_lut_mask")(
                [codes], [lut],
                [None if validity is None else np.asarray(validity, dtype=bool)]),
                dtype=bool))
        out = self._next("t")
        if validity is None:
            return self._emit("series", out, mask, "bool")
        return self._emit("series", out, mask, "bool",
                          np.ascontiguousarray(np.asarray(validity, dtype=bool)))

    def _bind_isin(self, colname, needles):
        """`c.isin([...])` on TEXT: ONE `isin` IR node over dictionary codes.

        The needle strings are resolved HERE against the column's OWN
        dictionary (never another column's) into dictionary RANKS; the node
        carries only `{d, ranks}` - O(K) ints, never the dictionary and never
        the N values. The driver builds the D-entry LUT and gathers it over the
        codes with nf_gather_u8, then gates NULL rows with nf_mask_and, so
        memory is proportional to the dictionary, not to the row count.

        Codes and dictionary stay in the same row space through
        filter/sort/limit (the sidecar travels with the column), so the ranks
        are valid in every row space - unlike the old out-of-graph
        `material()` read, which decoded codes at bind time.

        `d = len(dictionary)`; `ranks` is the canonical sorted-unique set of
        present needle ranks (needles absent from the dictionary are dropped,
        `[]` is legal).
        """
        col = self._col(colname, "filter")
        if col.dtype != "text":
            raise plan.fail(
                "filter",
                f"isin v0 lowers through the dictionary path only; "
                f"{colname!r} is {col.dtype!r}.",
                "compare with < / == , or filter on a text column")
        codes_node = self._codes_node(col)
        sidecar = col.sidecar
        if sidecar is None:
            raise plan.fail(
                "filter",
                f"isin: text column {colname!r} carries no dictionary.",
                "ingest the column through from_pandas/from_arrow so it has "
                "a dictionary")
        d = len(sidecar)
        ranks = _resolve_needle_ranks(colname, sidecar, needles)
        out = self._next("isin")
        return self._emit("isin", out, codes_node, d, ranks)

    def _bind_is_null(self, colname):
        """`c.is_null()` -> one `is_null` IR node, True exactly on NULL rows.

        The node reads the column's validity sidecar in the CURRENT row space
        and answers a fully valid boolean per row: "this row is NULL" is a
        fact, so a NULL row answers True, never UNKNOWN. That is what keeps
        `is_null().not_()` usable in `filter`, and it is why this is not `not_`
        (the 3VL negation of a predicate).

        Row-space generality is by construction: after `sort`/`filter`/`limit`
        the Col's `node` is the post-op gather/filter/slice node, and the
        validity sidecar was gathered/filtered/sliced with it, so the driver
        reads post-op rows. A sort AFTER this verb gathers the mask column like
        any other column. A column with no sidecar answers all-False.

        The mask node carries NO validity sidecar, deliberately: a sidecar
        would make non-NULL rows UNKNOWN under 3VL and `is_null().not_()`
        would drop them in `filter`.
        """
        col = self._col(colname, "filter")
        out = self._next("nul")
        return self._emit("is_null", out, self._need(col))

    # -- S14 Block 5: data preparation -------------------------------------
    # Contract: _specs/numfast/S14_B5_DATA_PREP_CONTRACT.md. No new IR node
    # and no new ABI export: numeric fill/coalesce compose is_null + series +
    # where, and every TEXT verb runs at dictionary scale at bind time (the
    # _text_key_lex pattern) and emits ONE series node.

    def _prep_text_state(self, col, op):
        """(codes int32[N], validity bool[N]|None, dictionary list[str]).

        Materializes the column at bind time -- the same reference use as
        `_text_key_lex`: the TEXT verbs remap codes against a canonical
        dictionary, which is a D-scale decision over an N-scale buffer.
        A node-backed TEXT column with no sidecar (a derived text
        expression) is re-encoded once so it joins the same dictionary path.
        """
        node = self._codes_node(col)
        if col.sidecar is not None:
            codes, validity = self._buffer(node)
            codes = np.asarray(codes, dtype=np.int32).reshape(-1)
            validity = (None if validity is None
                        else np.asarray(validity, dtype=bool).reshape(-1))
            side = list(col.sidecar)
        else:
            values, validity = self._buffer(node)
            enc = plan.prepass("dictionary_encode")(
                list(values), plan.as_validity(validity))
            codes = np.ascontiguousarray(
                np.asarray(enc["codes"], dtype=np.int32))
            validity = plan.as_validity(enc["validity"])
            side = list(enc["values"])
        # Code discipline (same rule as _text_key_lex): a NULL row's code is a
        # placeholder and is never dereferenced; a VALID row must carry a real
        # dictionary code. Anything else is a named error, never an IndexError.
        d = len(side)
        bad = (codes < 0) | (codes >= d)
        if validity is not None:
            bad &= validity
        if bad.any():
            row = int(np.flatnonzero(bad)[0])
            raise plan.fail(
                op,
                f"TEXT row {row} has dictionary code {int(codes[row])} "
                f"outside [0, {d}); a valid row must carry a real dictionary "
                "code.",
                "rebuild the column with dictionary_encode so the codes index "
                "the column's own dictionary")
        return codes, validity, side

    def _text_emit(self, codes, validity, sidecar, colname):
        """One `series` node carrying remapped TEXT codes + its dictionary."""
        out = self._next("tp")
        codes = np.ascontiguousarray(np.asarray(codes, dtype=np.int32))
        if validity is None:
            out = self._emit("series", out, codes, "int32")
        else:
            out = self._emit("series", out, codes, "int32",
                             np.ascontiguousarray(
                                 np.asarray(validity, dtype=bool)))
        self._sidecars[out] = sidecar
        return Col(colname, "text", out, sidecar=sidecar)

    @staticmethod
    def _text_remap(sidecar, new_values):
        """Old dictionary -> canonical new dictionary and the old->new ranks."""
        new_dict = sorted(set(new_values))
        rank = {v: i for i, v in enumerate(new_dict)}
        remap = np.fromiter((rank[v] for v in new_values), dtype=np.int32,
                            count=len(new_values))
        return new_dict, remap

    def _text_passthrough(self, col):
        """A TEXT Col returned unchanged: still record its dictionary.

        `derive` rebuilds the column from `_bind`'s (node, dtype), so a node
        whose sidecar is not recorded would lose its dictionary. The no-op
        paths (nothing to fill/replace/clean) return the same node and must
        stash the sidecar exactly like `_text_emit` does.
        """
        if col.node is not None and col.sidecar is not None:
            self._sidecars.setdefault(col.node, col.sidecar)
        return col

    @staticmethod
    def _prep_out(res):
        """Normalize a Block 5 bind result: (node, dtype) or a TEXT Col."""
        if isinstance(res, Col):
            return res.node, "text"
        return res

    @staticmethod
    def _safe_codes(codes, validity):
        """Codes with NULL-row placeholders replaced by 0 (never dereferenced)."""
        if validity is None or bool(validity.all()):
            return codes
        safe = codes.copy()
        safe[~validity] = 0
        return safe

    def _is_null_of(self, src):
        return self._emit("is_null", self._next("nul"), src)

    def _bind_fill_null(self, colname, value, op, verb="fill_null"):
        col = self._col(colname, op)
        ld = col.dtype
        if ld == "text":
            return self._text_fill(col, value, op, verb)
        if ld == "timestamp":
            us = _timestamp_scalar_us(value)
            if us is None:
                raise plan.fail(
                    op,
                    f"{verb} on timestamp column {colname!r} needs a naive "
                    f"datetime scalar, got {value!r}.",
                    "pass datetime/date/np.datetime64 (tz-aware is refused)")
            src = self._need(col)
            mask = self._is_null_of(src)
            lit = self._emit("series", self._next("lit"),
                             np.asarray([us], dtype=np.int64), "int64")
            return (self._emit("where", self._next("w"), mask, lit, src),
                    "timestamp")
        value = value.item() if isinstance(value, np.generic) else value
        if ld == "bool":
            if not isinstance(value, (bool, np.bool_)):
                raise plan.fail(
                    op, f"{verb} on a bool column needs a bool, got {value!r}.",
                    "pass True or False")
            lane = "bool"
        else:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise plan.fail(
                    op,
                    f"{verb} on {ld} column {colname!r} needs a number, got "
                    f"{value!r} ({type(value).__name__}).",
                    "pass an int or float (bool is not a number here)")
            lane = _target_lane(ld, _literal_lane(value, ld))
        src = self._need(col)
        mask = self._is_null_of(src)
        node = self._bind_lane(colname, ld, lane, op)
        # ONE element: `where` broadcasts a length-1 branch (see ir_where).
        lit = self._emit("series", self._next("lit"),
                         np.asarray([value], dtype=_LANE_NP[lane]), lane)
        return self._emit("where", self._next("w"), mask, lit, node), lane

    def _bind_coalesce(self, colname, other, op):
        col = self._col(colname, op)
        if not isinstance(other, Expr):
            return self._bind_fill_null(colname, other, op, verb="coalesce")
        ld = col.dtype
        rd = self._dtype_of(other, op)
        if ld == "text":
            return self._text_coalesce(col, other, op)
        if rd == "text":
            raise plan.fail(
                op,
                f"coalesce mixes a TEXT column {other.name!r} with {ld!r}: "
                "the values live in different domains.",
                "coalesce two text columns, or two value columns")
        if ld == "timestamp" or rd == "timestamp":
            if ld != "timestamp" or rd != "timestamp":
                raise plan.fail(
                    op, f"coalesce mixes a timestamp ({ld}) with {rd!r}.",
                    "coalesce two timestamps, or two value columns")
            a = self._need(col)
            b = self._need(self._col(other.name, op))
            mask = self._is_null_of(a)
            return (self._emit("where", self._next("w"), mask, b, a),
                    "timestamp")
        lane = _target_lane(ld, rd)
        a = self._bind_lane(colname, ld, lane, op)
        b = self._bind_lane(other, rd, lane, op)
        mask = self._is_null_of(a)
        return self._emit("where", self._next("w"), mask, b, a), lane

    def _text_fill(self, col, value, op, verb):
        if not isinstance(value, str):
            raise plan.fail(
                op,
                f"{verb} on TEXT column {col.name!r} needs a str value, got "
                f"{value!r} ({type(value).__name__}).",
                "pass a string")
        codes, validity, side = self._prep_text_state(col, op)
        if validity is None or bool(validity.all()):
            return self._text_passthrough(col)
        if not side:
            return self._text_emit(np.full(codes.size, 0, dtype=np.int32),
                                   None, [value], col.name)
        new_dict = sorted(set(side) | {value})
        rank = {v: i for i, v in enumerate(new_dict)}
        remap = np.fromiter((rank[v] for v in side), dtype=np.int32,
                            count=len(side))
        safe = self._safe_codes(codes, validity)
        new_codes = np.where(validity, remap[safe], rank[value])
        return self._text_emit(new_codes, None, new_dict, col.name)

    def _text_coalesce(self, col, other, op):
        codes_a, valid_a, side_a = self._prep_text_state(col, op)
        if isinstance(other, Expr):
            if other.kind != "col":
                raise plan.fail(
                    op, "coalesce needs the other TEXT side to be a column "
                        "reference.",
                    "derive('b2', ...) first, then c('a').coalesce(c('b2'))")
            ocol = self._col(other.name, op)
            if ocol.dtype != "text":
                raise plan.fail(
                    op, f"coalesce on TEXT column {col.name!r} needs TEXT on "
                        f"the other side, {other.name!r} is {ocol.dtype!r}.",
                    "coalesce two text columns, or fill with a str")
            codes_b, valid_b, side_b = self._prep_text_state(ocol, op)
        elif isinstance(other, str):
            codes_b = np.zeros(codes_a.size, dtype=np.int32)
            valid_b = np.ones(codes_a.size, dtype=bool)
            side_b = [other]
        else:
            raise plan.fail(
                op,
                f"coalesce on TEXT column {col.name!r} needs a str or a TEXT "
                f"column, got {other!r}.",
                "pass a string or another text column")
        union = sorted(set(side_a) | set(side_b))
        rank = {v: i for i, v in enumerate(union)}
        ra = np.fromiter((rank[v] for v in side_a), dtype=np.int32,
                         count=len(side_a))
        rb = np.fromiter((rank[v] for v in side_b), dtype=np.int32,
                         count=len(side_b))
        va = (valid_a if valid_a is not None
              else np.ones(codes_a.size, dtype=bool))
        vb = valid_b
        safe_a = self._safe_codes(codes_a, va)
        safe_b = self._safe_codes(codes_b, vb)
        ta = ra[safe_a] if ra.size else np.zeros(codes_a.size, np.int32)
        tb = rb[safe_b] if rb.size else np.zeros(codes_a.size, np.int32)
        new_codes = np.where(va, ta, tb)
        new_valid = va | vb
        return self._text_emit(new_codes,
                              None if bool(new_valid.all()) else new_valid,
                              union, col.name)

    def _bind_replace(self, colname, mapping, op):
        col = self._col(colname, op)
        if col.dtype == "text":
            return self._text_replace(col, mapping, op)
        if col.dtype == "timestamp":
            raise plan.fail(
                op,
                f"replace on timestamp column {colname!r} is refused in v1: "
                "a map over instants needs an equality and a key grammar that "
                "is not pinned yet.",
                "replace on the extracted component (dt_extract) instead")
        ld = col.dtype
        bool_lane = ld == "bool"
        int_lane = ld in ("int32", "int64")
        lane = ld
        for k, v in mapping.items():
            kk = k.item() if isinstance(k, np.generic) else k
            vv = v.item() if isinstance(v, np.generic) else v
            if vv is None:
                raise plan.fail(
                    op, f"replace on {ld} column {colname!r} cannot map to "
                        f"None (only TEXT can).",
                    "use where(...) to make numeric rows NULL")
            if bool_lane:
                if not isinstance(kk, (bool, np.bool_)) or not isinstance(
                        vv, (bool, np.bool_)):
                    raise plan.fail(
                        op, f"replace on a bool column needs bool keys and "
                            f"values, got {kk!r} -> {vv!r}.",
                        "pass True/False")
                continue
            if isinstance(kk, bool) or isinstance(vv, bool) or not isinstance(
                    kk, (int, float)) or not isinstance(vv, (int, float)):
                raise plan.fail(
                    op, f"replace on {ld} column {colname!r} needs numeric "
                        f"keys and values, got {kk!r} -> {vv!r}.",
                    "pass numbers (use a TEXT column for string maps)")
            lane = _promote(lane, _literal_lane(vv, lane))
        values, validity = self.material(col)
        arr = np.asarray(values).reshape(-1)
        if arr.size == 0:
            out = self._next("rp")
            out = self._emit("series", out,
                             np.zeros(0, dtype=_LANE_NP[lane]), lane)
            return out, lane
        distinct, inverse = np.unique(arr, return_inverse=True)
        mapped = distinct.astype(_LANE_NP[lane])
        for j, dv in enumerate(distinct):
            key = dv.item() if isinstance(dv, np.generic) else dv
            if isinstance(key, float) and key != key:
                continue                      # NaN never matches (contract §4)
            if key in mapping:
                mapped[j] = mapping[key]
        result = mapped[inverse]
        out = self._next("rp")
        if validity is None:
            out = self._emit("series", out, np.ascontiguousarray(result), lane)
        else:
            out = self._emit("series", out, np.ascontiguousarray(result), lane,
                             np.ascontiguousarray(
                                 np.asarray(validity, dtype=bool)))
        return out, lane

    def _text_replace(self, col, mapping, op):
        for k, v in mapping.items():
            if not isinstance(k, str):
                raise plan.fail(
                    op, f"replace on TEXT column {col.name!r} needs str keys, "
                        f"got {k!r}.",
                    "pass string keys ({'old': 'new'})")
            if v is not None and not isinstance(v, str):
                raise plan.fail(
                    op, f"replace on TEXT column {col.name!r} needs str or "
                        f"None values, got {v!r}.",
                    "pass a string, or None to make the rows NULL")
        codes, validity, side = self._prep_text_state(col, op)
        if not side:
            return self._text_passthrough(col)
        mapped = [mapping.get(v, v) for v in side]
        keep = np.fromiter((m is not None for m in mapped), dtype=bool,
                           count=len(mapped))
        new_dict = sorted({m for m in mapped if m is not None})
        rank = {v: i for i, v in enumerate(new_dict)}
        remap = np.fromiter(
            (rank[m] if m is not None else 0 for m in mapped),
            dtype=np.int32, count=len(mapped))
        safe = self._safe_codes(codes, validity)
        new_codes = remap[safe] if remap.size else np.zeros(codes.size, np.int32)
        if bool(keep.all()):
            new_valid = validity
        else:
            base = (np.ones(codes.size, dtype=bool) if validity is None
                    else validity)
            new_valid = base & keep[safe]
        return self._text_emit(new_codes, new_valid, new_dict, col.name)

    def _bind_text_clean(self, col, text_op, op):
        if col.dtype != "text":
            raise plan.fail(
                op, f"{text_op} needs a TEXT column, {col.name!r} is "
                    f"{col.dtype!r}.",
                "use numeric arithmetic on a value column")
        fn = {"str_upper": str.upper, "str_lower": str.lower,
              "str_trim": lambda v: v.strip(_ASCII_WS)}[text_op]
        codes, validity, side = self._prep_text_state(col, op)
        new_values = [fn(v) for v in side]
        if new_values == side:
            return self._text_passthrough(col)
        new_dict, remap = self._text_remap(side, new_values)
        safe = self._safe_codes(codes, validity)
        new_codes = remap[safe] if remap.size else np.zeros(codes.size, np.int32)
        return self._text_emit(new_codes, validity, new_dict, col.name)

    def _bind_str_to_number(self, colname, arg, op):
        dtype, errors = arg
        col = self._col(colname, op)
        if col.dtype != "text":
            raise plan.fail(
                op, f"str_to_number needs a TEXT column, {colname!r} is "
                    f"{col.dtype!r}.",
                "parse text only; a numeric column is already a number")
        codes, validity, side = self._prep_text_state(col, op)
        d = len(side)
        parsed = np.zeros(d, dtype=_LANE_NP[dtype])
        ok = np.ones(d, dtype=bool)
        first_bad = None
        for i, v in enumerate(side):
            try:
                parsed[i] = _parse_number(v, dtype)
            except ValueError as exc:
                ok[i] = False
                if first_bad is None:
                    first_bad = (i, v, str(exc))
        if first_bad is not None and errors == "raise":
            i, v, why = first_bad
            valid = (np.ones(codes.size, dtype=bool) if validity is None
                     else validity)
            rows = np.flatnonzero(valid & (codes == i))
            row = int(rows[0]) if rows.size else -1
            raise plan.fail(
                op,
                f"str_to_number: {v!r} is not a {dtype} ({why}); dictionary "
                f"rank {i}, row {row}.",
                "fix the value, trim it first (str_trim), or pass "
                "errors='null'")
        safe = self._safe_codes(codes, validity)
        new_values = (parsed[safe] if d
                      else np.zeros(codes.size, dtype=_LANE_NP[dtype]))
        new_valid = ok[safe]
        if validity is not None:
            new_valid = new_valid & validity
        out = self._next("tn")
        if bool(new_valid.all()):
            out = self._emit("series", out,
                             np.ascontiguousarray(new_values), dtype)
        else:
            out = self._emit("series", out,
                             np.ascontiguousarray(new_values), dtype,
                             np.ascontiguousarray(new_valid))
        return out, dtype

    # -- the chain vocabulary (07:60) ------------------------------------
    def filter(self, expr):
        self._branch()
        node, dtype = self._bind(expr, "filter")
        if dtype != "bool":
            raise plan.fail(
                "filter", f"filter needs a boolean mask, {expr!r} is "
                          f"{dtype!r}.", "filter(q.c('price') > 0)")
        cols = {}
        for name, col in self._cols.items():
            # the SAME `_emit` every other node goes through, so two columns
            # that share a DAG node (the expression memo's whole job) cannot
            # emit two identical `ir_filter` nodes for the Planner's CSE to
            # merge -- see `_emit`.
            out = self._emit("filter", self._next(f"f_{name}"),
                             self._need(col), node)
            cols[name] = Col(name, col.dtype, out, sidecar=col.sidecar)
        return self._spawn(cols, new_space=True)

    def derive(self, name, expr):
        if not isinstance(name, str) or not name:
            raise plan.fail("derive",
                            f"column name must be a non-empty str, got {name!r}.",
                            "derive('n', expr)")
        if name in self._cols:
            raise plan.fail(
                "derive", f"column {name!r} already exists "
                          f"(have {self._order}).", "derive under a new name")
        self._branch()
        node, dtype = self._bind(expr, "derive")
        cols = dict(self._cols)
        cols[name] = Col(name, dtype, node, sidecar=self._sidecars.get(node))
        return self._spawn(cols)

    def sort(self, *keys, desc=False):
        if not keys:
            raise plan.fail("sort", "sort needs >=1 key column.",
                            "sort('ts', desc=True)")
        if len(keys) == 1 and isinstance(keys[0], (list, tuple)):
            raise plan.fail(
                "sort",
                "sort takes key columns as separate arguments, "
                f"got one {type(keys[0]).__name__} {keys[0]!r}.",
                "sort('k1', 'k2', desc=False) or sort(*['k1', 'k2'])")
        if isinstance(desc, (list, tuple)):
            raise plan.fail(
                "sort",
                f"v0 sort takes one desc flag for all keys, got {desc!r}.",
                "sort('k1', 'k2', desc=False)")
        self._branch()
        perm = self._next("perm")
        # descending MUST be a keyword: ir_sort(out, *keys, descending=) -- a
        # third positional is another KEY, not a flag (L5 -> GAP-7).
        # TEXT keys order by the text VALUE: codes are remapped to the rank
        # in the SORTED dictionary first (the same adaptation group() does),
        # because dictionary codes are only ranks of the caller's dictionary.
        self._emit("sort", perm,
                   *[self._need(self._text_key_lex(self._col(k, "sort")))
                     for k in keys],
                   descending=bool(desc))
        cols = {}
        for name, col in self._cols.items():
            out = self._emit("gather", self._next(f"srt_{name}"),
                             self._need(col), perm)
            cols[name] = Col(name, col.dtype, out, sidecar=col.sidecar)
        return self._spawn(cols, new_space=True)

    def limit(self, n, offset=0):
        self._branch()
        cols = {}
        for name, col in self._cols.items():
            out = self._emit("slice", self._next(f"lim_{name}"),
                             self._need(col), n, offset)
            cols[name] = Col(name, col.dtype, out, sidecar=col.sidecar)
        return self._spawn(cols, new_space=True)

    def group(self, keys, aggs, ddof=0):
        self._branch()
        if isinstance(keys, (list, tuple)) and len(keys) >= 2:
            if not all(isinstance(k, str) for k in keys):
                raise plan.fail(
                    "group",
                    f"composite keys must be column names, got {list(keys)!r}.",
                    "group(['id1', 'id2'], {'v1': ('sum', 'count')})")
            return self._group_composite(list(keys), aggs, ddof)
        key = _single_key(keys)
        kcol = self._text_key_lex(self._col(key, "group"), what="group")
        if not isinstance(aggs, dict) or not aggs:
            raise plan.fail(
                "group",
                f"aggs must be a non-empty {{col: (ops,)}} dict, got {aggs!r}.",
                "group('utm', {'price': ('sum', 'count')})")
        _ddof = _check_ddof_arg(ddof)
        specs = {}
        for raw_name, ops in aggs.items():
            col_name = column_name(raw_name, "group")
            ops_t = (ops,) if isinstance(ops, str) else tuple(ops)
            if not ops_t:
                raise plan.fail("group", f"aggs[{col_name!r}] is empty.",
                                "name at least one of "
                                "sum/count/mean/min/max/var/std/nunique")
            for agg in ops_t:
                if agg != "nunique" and agg not in plan.GROUPBY_OPS:
                    raise plan.fail(
                        "group", f"unknown aggregate {agg!r} for "
                                 f"{col_name!r}.",
                        "use one of sum/count/mean/min/max/var/std/nunique")
            if _ddof and not any(a in ("var", "std") for a in ops_t):
                raise plan.fail(
                    "group", f"ddof={_ddof} is only meaningful for var/std, "
                             f"but {col_name!r} asks {list(ops_t)}.",
                    "drop ddof, or ask for var/std")
            specs[col_name] = ops_t
        for col_name in specs:
            mcol = self._col(col_name, "group")
            if mcol.dtype == "text":
                raise plan.fail(
                    "group",
                    f"aggregate over TEXT column {col_name!r} is meaningless "
                    "(dictionary codes are ranks, not values).",
                    "encode the text first (filter / str_len), group that")
            if mcol.dtype == "timestamp" and any(
                    agg != "count" for agg in specs[col_name]):
                raise plan.fail(
                    "group",
                    f"aggregate over timestamp column {col_name!r} supports "
                    "count only: sum/mean/min/max of instants have no meaning.",
                    "group BY the timestamp, or derive a numeric column "
                    "(e.g. dt_extract('year')) and aggregate that")

        # §2.2b -- the loud refusal, BEFORE groupby_multi is ever called.
        self._refuse_null_key(kcol)

        knode = self._need(kcol)
        gb_ops = {}
        nuniq = []
        for col_name, ops_t in specs.items():
            for agg in ops_t:
                if agg == "nunique":
                    if col_name not in nuniq:
                        nuniq.append(col_name)
                else:
                    gb_ops.setdefault(col_name, []).append(agg)

        carry = None
        carry_cols = {}
        ginfo = None
        if gb_ops:
            cols_order = list(gb_ops)
            if len(cols_order) == 1:
                values = self._need(self._col(cols_order[0], "group"))
                carry_cols[cols_order[0]] = values
                ops_arg = tuple(gb_ops[cols_order[0]])
            else:
                # The IR contract keys `ops` by the SAME node names that make up
                # `values` (nodes.py: `set(ops) == set(list(values))`), NOT by
                # the public column name. Two facade columns can land on one node
                # (derive re-binds an expression through the memo), so their ops
                # MERGE onto that node: one state per node, and each column still
                # reads its own op back out of the ColumnCarry by node name.
                values = []
                ops_arg = {}
                for v in cols_order:
                    node = self._need(self._col(v, "group"))
                    carry_cols[v] = node
                    if node not in ops_arg:
                        values.append(node)
                        ops_arg[node] = []
                    for agg in gb_ops[v]:
                        if agg not in ops_arg[node]:
                            ops_arg[node].append(agg)
                ops_arg = {k: tuple(x) for k, x in ops_arg.items()}
            gnode = self._emit("groupby_multi", self._next("G"), values, knode,
                              ops_arg, result="carry", ddof=_ddof)
            carry = self._buffers()[gnode + "#carry"]
            # The driver already publishes the Planner decision under
            # "<out>#groupindex" ({strategy, reason, ...}); the grouped
            # chain below would otherwise drop it (D3). Read-only surface,
            # no strategy/numerics change.
            ginfo = self._buffers().get(gnode + "#groupindex")
        elif nuniq:
            # A nunique-only call still needs the KEY group set: an existing
            # group whose values are all NULL must answer 0, not vanish
            # (owner contract 2026-12-15). One internal count aggregation
            # materialises the carry the group set is read from; its values
            # are never exposed.
            node = self._need(self._col(nuniq[0], "group"))
            gnode = self._emit("groupby_multi", self._next("G"), [node], knode,
                              {node: ("count",)}, result="carry")
            carry = self._buffers()[gnode + "#carry"]
            ginfo = self._buffers().get(gnode + "#groupindex")

        distinct = {}
        for col_name in nuniq:
            dnode = self._emit(
                "count_distinct", self._next("nd"),
                self._need(self._col(col_name, "group")), knode)
            distinct[col_name] = self._buffers()[dnode]

        out = self._grouped(kcol, specs, carry, carry_cols, distinct, ginfo)
        # The grouping graph executed eagerly inside group(): keep its cache
        # diagnostics reachable from the chain it produced.
        out._cache_report = self._cache_report
        return out

    def _grouped(self, kcol, specs, carry, carry_cols, distinct, ginfo=None):
        """GroupedResult -> the next chain (two-graph recipe, DESIGN §2.2)."""
        if carry is not None:
            ukeys = np.ascontiguousarray(
                np.asarray(carry.ukeys, dtype=np.int64).reshape(-1))
        else:
            first = distinct[next(iter(distinct))]
            ukeys = np.ascontiguousarray(
                np.asarray(sorted(int(k) for k in first), dtype=np.int64))
        if kcol.dtype == "text" and kcol.sidecar and kcol.node is not None and (
                not ukeys.size
                or (int(ukeys.min()) >= 0
                    and int(ukeys.max()) < len(kcol.sidecar))):
            # Provenance anchor: kcol.node is this column's own codes node
            # (emitted by _codes_node with kcol.sidecar), and ukeys come
            # from executing THIS chain's graph over that node -- codes
            # from another column's dictionary cannot enter here. The
            # range check is a belt-and-braces guard, not the identity proof.
            # ukeys are already codes into THIS column's own dictionary
            # (NULL keys were refused before grouping), so build the output
            # text Series from codes+sidecar directly instead of decoding
            # to strings and re-encoding them (Q3: 100k keys took ~300 ms
            # of pure decode->encode round-trip in grouped output).
            key_col = Col(kcol.name, "text", None,
                          values=np.ascontiguousarray(
                              ukeys.astype(np.int32, copy=False)),
                          sidecar=(kcol.sidecar if _is_body_carrier(kcol.sidecar)
                                   else list(kcol.sidecar)))
        elif kcol.dtype == "text":
            key_col = Col(kcol.name, "text", None,
                          values=np.asarray(
                              plan.decode_text(ukeys, kcol.sidecar or [""]),
                              dtype=object))
        else:
            key_col = Col(kcol.name, kcol.dtype, None, values=ukeys)

        cols = {kcol.name: key_col}
        for col_name, ops_t in specs.items():
            # ColumnCarry is keyed by the DAG node name, which is the column
            # node AFTER every earlier op ('vf', not 'v') -- DESIGN §5.2.
            node_name = carry_cols.get(col_name, col_name)
            for agg in ops_t:
                field = f"{col_name}.{agg}"
                if agg == "nunique":
                    # A group that exists but has no valid value for this
                    # measure is absent from the count_distinct dict; its
                    # nunique is 0, exactly like TS (owner contract
                    # 2026-12-15), never a KeyError.
                    lut = distinct[col_name]
                    cols[field] = Col(field, "int64", None, values=(
                        np.ascontiguousarray(np.asarray(
                            [lut.get(int(k), 0) for k in ukeys.tolist()],
                            dtype=np.int64))))
                    continue
                if agg == "count":
                    # counts_of, not counts: `counts` is the group-set size
                    # and is one array for the whole carry, while a count is
                    # a measure of ONE column over that column's own valid
                    # rows. They differ exactly when two measure columns
                    # carry different NULL patterns.
                    vals = carry.counts_of(node_name)
                elif agg == "mean":
                    vals = carry.means(node_name)
                elif agg == "var":
                    vals = carry.variance(node_name)
                elif agg == "std":
                    vals = carry.stddev(node_name)
                elif agg == "min":
                    vals = carry.mins[node_name]
                elif agg == "max":
                    vals = carry.maxs[node_name]
                else:
                    vals = carry.sums[node_name]
                cols[field] = Col(field, None, None,
                                  values=np.ascontiguousarray(
                                      np.asarray(vals)))
        table = _kernel_table(self._kernel, {
            name: _kernel_series(self._kernel, cols[name], cols[name].values,
                                 cols[name].validity)
            for name in cols})
        fresh = {name: _source_col(self._kernel, name, table.column(name))
                 for name in cols}
        out = Chain(self._kernel, fresh, len(ukeys), [], pending=table)
        out._group_diagnostic = dict(ginfo) if isinstance(ginfo, dict) else None
        return out

    def _group_composite(self, key_names, aggs, ddof=0):
        """Composite-key groupby (Q2 v1): integer/text keys, sum/count/mean.

        Lowering reuses the driver tuple path via
        pack_keys(mode='hash') -> groupby_multi (exact lex-sorted
        tuple grouping, validity AND over key columns). min/max
        and nunique on composite keys are loud refusals in v1:
        the tuple lane supports sum/count/mean only, and
        count_distinct has no tuple path yet.
        """
        if len(set(key_names)) != len(key_names):
            raise plan.fail(
                "group",
                f"duplicate key columns in {key_names!r}.",
                "name each key column once")
        kcols = [self._text_key_lex(self._col(column_name(k, "group"), "group"),
                                    what="group")
                 for k in key_names]
        for kcol in kcols:
            if kcol.dtype not in ("int32", "int64", "text", "timestamp"):
                raise plan.fail(
                    "group",
                    f"composite key column {kcol.name!r} has dtype "
                    f"{kcol.dtype!r}; v1 composite keys must be "
                    "integer, timestamp or text.",
                    "encode the key to int32 codes or group by one column")
        if not isinstance(aggs, dict) or not aggs:
            raise plan.fail(
                "group",
                f"aggs must be a non-empty {{col: (ops,)}} dict, got {aggs!r}.",
                "group(['id1', 'id2'], {'v1': ('sum', 'count')})")
        specs = {}
        for raw_name, ops in aggs.items():
            col_name = column_name(raw_name, "group")
            ops_t = (ops,) if isinstance(ops, str) else tuple(ops)
            if not ops_t:
                raise plan.fail("group", f"aggs[{col_name!r}] is empty.",
                                "name at least one of sum/count/mean")
            for agg in ops_t:
                if agg == "nunique":
                    raise plan.fail(
                        "group",
                        "nunique on composite keys is not supported in v1 "
                        "(count_distinct has no tuple path yet).",
                        "group by one column for nunique, or drop it")
                if agg not in plan.GROUPBY_OPS:
                    raise plan.fail(
                        "group", f"unknown aggregate {agg!r} for "
                                 f"{col_name!r}.",
                        "use one of sum/count/mean")
                if agg in ("min", "max"):
                    raise plan.fail(
                        "group",
                        f"aggregate {agg!r} on composite keys is not "
                        "supported in v1 (tuple lane is sum/count/mean).",
                        "group by one column for min/max, or drop it")
            specs[col_name] = ops_t
        for col_name in specs:
            mcol = self._col(col_name, "group")
            if mcol.dtype == "text":
                raise plan.fail(
                    "group",
                    f"aggregate over TEXT column {col_name!r} is meaningless "
                    "(dictionary codes are ranks, not values).",
                    "encode the text first (filter / str_len), group that")
            if mcol.dtype == "timestamp" and any(
                    agg != "count" for agg in specs[col_name]):
                raise plan.fail(
                    "group",
                    f"aggregate over timestamp column {col_name!r} supports "
                    "count only: sum/mean/min/max of instants have no meaning.",
                    "group BY the timestamp, or derive a numeric column "
                    "(e.g. dt_extract('year')) and aggregate that")
        for kcol in kcols:
            self._refuse_null_key(kcol)
        knodes = [self._need(kcol) for kcol in kcols]
        pknode = self._emit("pack_keys", self._next("pk"), *knodes,
                            mode="hash")
        gb_ops = {}
        for col_name, ops_t in specs.items():
            for agg in ops_t:
                gb_ops.setdefault(col_name, []).append(agg)
        cols_order = list(gb_ops)
        if len(cols_order) == 1:
            values = self._need(self._col(cols_order[0], "group"))
            carry_cols = {cols_order[0]: values}
            ops_arg = tuple(gb_ops[cols_order[0]])
        else:
            values = []
            ops_arg = {}
            carry_cols = {}
            for v in cols_order:
                node = self._need(self._col(v, "group"))
                carry_cols[v] = node
                if node not in ops_arg:
                    values.append(node)
                    ops_arg[node] = []
                for agg in gb_ops[v]:
                    if agg not in ops_arg[node]:
                        ops_arg[node].append(agg)
            ops_arg = {k: tuple(x) for k, x in ops_arg.items()}
        gnode = self._emit("groupby_multi", self._next("G"), values, pknode,
                           ops_arg, result="carry",
                           ddof=_check_ddof_arg(ddof))
        carry = self._buffers()[gnode + "#carry"]
        ginfo = self._buffers().get(gnode + "#groupindex")
        return self._grouped_composite(kcols, specs, carry, carry_cols, ginfo)

    def _grouped_composite(self, kcols, specs, carry, carry_cols, ginfo=None):
        """Composite GroupedResult -> the next chain.

        carry.ukeys on the tuple path is a 2-D int64 array
        (ngroups, ncols) lex-sorted; empty results arrive as
        shape (0,) and are reshaped before slicing.
        """
        ukeys = np.asarray(carry.ukeys)
        if ukeys.ndim == 1:
            if ukeys.size:
                raise plan.fail(
                    "group",
                    "composite groupby returned a flat ukeys array; "
                    "expected the tuple lane's (ngroups, ncols) shape.",
                    "this is an internal consistency guard, not a user fix")
            ukeys = ukeys.reshape(0, len(kcols))
        cols = {}
        for i, kcol in enumerate(kcols):
            slice_i = np.ascontiguousarray(
                ukeys[:, i].astype(np.int64, copy=False))
            if kcol.dtype == "text" and kcol.sidecar and kcol.node is not None and (
                    not slice_i.size
                    or (int(slice_i.min()) >= 0
                        and int(slice_i.max()) < len(kcol.sidecar))):
                key_col = Col(kcol.name, "text", None,
                              values=np.ascontiguousarray(
                                  slice_i.astype(np.int32, copy=False)),
                              sidecar=(kcol.sidecar if _is_body_carrier(kcol.sidecar)
                                       else list(kcol.sidecar)))
            elif kcol.dtype == "text":
                key_col = Col(kcol.name, "text", None,
                              values=np.asarray(
                                  plan.decode_text(slice_i, kcol.sidecar or [""]),
                                  dtype=object))
            else:
                key_col = Col(kcol.name, kcol.dtype, None, values=slice_i)
            cols[kcol.name] = key_col
        for col_name, ops_t in specs.items():
            node_name = carry_cols.get(col_name, col_name)
            for agg in ops_t:
                field = f"{col_name}.{agg}"
                if agg == "count":
                    vals = carry.counts_of(node_name)
                elif agg == "mean":
                    vals = carry.means(node_name)
                elif agg == "var":
                    vals = carry.variance(node_name)
                elif agg == "std":
                    vals = carry.stddev(node_name)
                else:
                    vals = carry.sums[node_name]
                cols[field] = Col(field, None, None,
                                  values=np.ascontiguousarray(
                                      np.asarray(vals)))
        table = _kernel_table(self._kernel, {
            name: _kernel_series(self._kernel, cols[name], cols[name].values,
                                 cols[name].validity)
            for name in cols})
        fresh = {name: _source_col(self._kernel, name, table.column(name))
                 for name in cols}
        out = Chain(self._kernel, fresh, int(ukeys.shape[0]), [], pending=table)
        out._group_diagnostic = dict(ginfo) if isinstance(ginfo, dict) else None
        return out

    def reduce(self, op, col=None, ddof=0):
        if op not in plan.REDUCE_OPS:
            raise plan.fail(
                "reduce",
                f"unknown reduce op {op!r}: use one of {list(plan.REDUCE_OPS)}.",
                "reduce('sum')")
        if ddof and op not in ("var", "std"):
            raise plan.fail(
                "reduce",
                f"ddof={ddof!r} is only meaningful for var/std, got op {op!r}.",
                "drop ddof, or reduce('var', ddof=1)")
        if col is None:
            if len(self._cols) != 1:
                raise plan.fail(
                    "reduce",
                    f"reduce needs a column: the chain has {self._order}.",
                    "reduce('sum', 'price')")
            col = self._order[0]
        target = self._col(column_name(col, "reduce"), "reduce")
        if target.dtype == "text":
            raise plan.fail(
                "reduce", f"reduce over TEXT column {target.name!r} has no "
                          "meaning.", "str_len(...) first, then reduce('sum')")
        if target.dtype == "timestamp":
            raise plan.fail(
                "reduce", f"reduce over timestamp column {target.name!r} has "
                          "no meaning: an instant is not a summand.",
                "extract a component (dt_extract) or map to the boundary "
                "(to_pandas) first")
        self._branch()
        # skipna=True is the ONE NULL semantics of the v0 aggregates, shared
        # with `group`: NULL values are skipped, as in pandas' default.
        # Measured on the pre-fix tree, without it `reduce('count')` returned
        # the ROW count (3 where pandas `.count()` says 2) and
        # `reduce('sum')` returned NaN with only a UserWarning -- so the two
        # v0 verbs disagreed on the same aggregate over the same fixture.
        # `count` therefore means the number of NON-NULL values, here and in
        # `group`; pandas' `.size` (rows including NULL) is a different
        # quantity and is not what `count` means in v0. The engine already
        # carries the flag (`nodes.py:210 ir_reduce(..., skipna=False)`,
        # read at `Drivers/CPU/_lib/cpu.py:3849`); the facade was not passing
        # it.
        out = self._emit("reduce", self._next("red"), self._need(target), op,
                         skipna=True, ddof=ddof)
        value = np.asarray(self._buffers()[out]).reshape(-1)
        return value[0].item() if value.size else None

    # -- terminal + introspection (07:60) -------------------------------
    @property
    def group_diagnostic(self):
        """Grouping diagnostic of the last group(), or None.

        A copy of the driver's "<out>#groupindex" buffer ({strategy,
        reason, timings}) for the grouping graph this chain was built
        from; None when this chain did not come from group() (or the
        group used only nunique). Read-only: the returned dict is a
        copy, so callers cannot mutate executed buffers. Copy cost is
        one small dict on a path that already executed a graph.
        """
        ginfo = getattr(self, "_group_diagnostic", None)
        return dict(ginfo) if isinstance(ginfo, dict) else None

    def jobs(self):
        """jobs[] -- {op, inputs, params, out} per node, in build order."""
        return [dict(j) for j in self._jobs]

    def explain(self):
        """Planner EXPLAIN of jobs[] (verbatim text report)."""
        return plan.report_of(self._jobs)

    def nrows(self):
        if not self._cols:
            return self._n
        first = self._cols[self._order[0]]
        if first.node is None:
            return self._n
        buf, _ = self._buffer(first.node)
        return int(np.asarray(buf).shape[0])

    def compile(self, cache=None, cache_dir=None, policy="auto",
                verify="manifest", max_bytes=None, min_rows=None,
                min_bytes=None, block_rows=None, on_block=None,
                adaptive=None):
        """Execute the chain: one planner call, CPU, -> numfast Table.

        ``cache`` enables persistent reuse of expensive stages (see
        StageCache): None/False -- plain execution; True -- the default cache
        root with the automatic policy; a path -- that root; a dict -- the
        full spec (``dir``, ``policy``, ``verify``, ``max_bytes``, ``read``,
        ``write``, ``min_rows``, ``min_bytes``). Stage results come from the
        same content-addressed cache the prepared-dataset API uses.

        ``adaptive`` lets the measured-cost AdaptivePlanner decide instead:
        True for the defaults, or a dict with ``expected_runs`` (an explicit
        rerun horizon -- never invented), ``ram_budget_mb`` (a hard limit on
        the ESTIMATED working set), ``block_rows_options`` (candidate block
        sizes for the chunking decision), ``learn`` (update/read the local
        calibration store) and ``policy``. It chooses the stage policy,
        which stages to reuse or materialize, whether to run blocked, and
        records the decision in ``adaptive_report()`` / ``adaptive_explain()``.
        A RAM budget that no plan can satisfy raises instead of being
        silently exceeded. Any ``cache`` argument is used as the cache root
        and bound; the adaptive plan decides what to do with it.

        ``block_rows`` executes the chain in row blocks with halo and state
        carry (StageCache block executor): bounded intermediate memory, exact
        window boundaries, exact ewm(adjust=False) state. Combined with
        ``cache`` every block is itself a cached stage, which is what makes
        an append reuse the untouched prefix. An explicit ``block_rows`` is
        an instruction: the adaptive planner prices it but does not override
        it.

        ``on_block(index, buffers)`` receives each trimmed block as it
        completes, before the next block executes (early results: a consumer
        that drops the block bounds memory by ``block_rows``, not by the
        series length). In that mode nothing is accumulated and the call
        returns None; ``block_report()`` still describes the run.
        """
        if cache is not None:
            self._cache = _stage_cache_spec(cache, cache_dir, policy, verify,
                                            max_bytes, min_rows, min_bytes)
        adaptive_spec = _adaptive_spec(adaptive)
        if adaptive_spec is not None:
            self._adaptive_target_dtypes = None
            res = self._adaptive_plan(adaptive_spec, cache_dir=cache_dir,
                                      max_bytes=max_bytes,
                                      block_rows=block_rows,
                                      min_rows=min_rows,
                                      min_bytes=min_bytes)
            self._adaptive_report = res
            block_rows = self._apply_adaptive(res, cache_dir=cache_dir,
                                             verify=verify,
                                             max_bytes=max_bytes,
                                             min_rows=min_rows,
                                             min_bytes=min_bytes,
                                             block_rows=block_rows)
            self._adaptive_t0 = time.perf_counter()
        elif block_rows is None and self._adaptive_block_rows is not None:
            # The plan installed by using_adaptive() decided a block size:
            # execute it, do not just report it.
            block_rows = int(self._adaptive_block_rows)
        # compile() with no cache argument keeps a spec installed by
        # using_cache() or an earlier compile; compile(cache=False) clears it.
        spec = self._cache
        if spec is not None:
            # The memo may hold buffers from an earlier plain execution;
            # a cached execution must plan over the whole graph, not reuse
            # an unplanned dict.
            self._bufs = None
            self._cache_report = None
        self._block_report = None
        if self._pending is not None and all(c.node is None
                                            for c in self._cols.values()):
            return self._pending
        # Try fusion (never under a stage-cache plan: the fused path has its
        # own execution and no stage boundaries to persist).
        if spec is None and block_rows is None:
            try:
                import os, sys
                _fusion_dir = os.path.dirname(os.path.abspath(__file__))
                if _fusion_dir not in sys.path:
                    sys.path.insert(0, _fusion_dir)
                import fusion as _fusion
                fused = _fusion.try_fusion(self)
                if fused is not None:
                    self._adaptive_finish()
                    return fused
            except Exception:
                pass
        if block_rows is not None and self._n > 0:
            roots, targets, dtypes = self._stage_inputs()
            callback = None
            if on_block is not None:
                # The block executor speaks node names; the callback speaks
                # the chain's column names (the surface a user wrote).
                column_of = {self._cols[c].node: c for c in self._order
                             if self._cols[c].node is not None}

                def callback(index, block, _cb=on_block, _names=column_of):
                    _cb(index, {_names.get(k, k): v for k, v in block.items()})

            results, rep = plan.tool("stage_blocks")(
                self._jobs, self._n, int(block_rows), roots=roots,
                targets=targets, dtypes=dtypes, cache=spec,
                on_block=callback)
            self._block_report = rep
            # A blocked run under a cache plan has a stage-level report too
            # (aggregated over the blocks), so cache_report()/cache_explain()
            # answer for blocked+cached runs instead of returning None.
            if spec is not None:
                self._cache_report = rep.get("cache_report")
            if on_block is not None:
                self._adaptive_finish()
                return None
            bufs = {}
            for name, (vals, valid) in results.items():
                bufs[name] = vals
                if valid is not None:
                    bufs[name + "#validity"] = valid
            self._bufs = bufs
        cols = {}
        for name in self._order:
            col = self._cols[name]
            if col.node is None:
                if col.codes is not None:
                    # Untouched resident text column: hand its codes +
                    # own sidecar to _kernel_series (no decode/encode).
                    values, validity = col.codes, col.validity
                else:
                    values, validity = col.values, col.validity
            else:
                values, validity = self._buffer(col.node)
            cols[name] = _kernel_series(self._kernel, col, values, validity)
        self._adaptive_finish()
        return _kernel_table(self._kernel, cols)

    def to_nfs(self, path, block_rows=65536, profile="fast", **kwargs):
        """Execute the chain and write the result as an NFS v1 block sequence.

        One file, independent blocks: ``nf.open_stream(path)`` iterates them
        as Tables without loading the whole result; ``nf.open(path)`` merges
        them. This is the write side of Chain streaming; ``App.open_stream``
        is the read side over the same NFS v1 container.
        """
        from numfast.adapters.snapshot import save as _save
        return _save(self._kernel, self.compile(), path, profile=profile,
                     block_rows=int(block_rows), as_stream=True, **kwargs)

    def __repr__(self):
        return (f"Chain({len(self._cols)} cols {self._order}, "
                f"jobs={len(self._jobs)})")


def _gpu_capability():
    """gpu_capability() dict, or None when this kernel has no GPU driver.

    NEVER raises. `capabilities()` answers the CPU question today on a kernel
    that was built without Drivers/GPU, and adding a probe must not turn that
    into an exception -- a capability call that starts raising where it did
    not is a behaviour change dressed up as disclosure.

    But it reports absence VISIBLY (`None`, surfaced as `gpu_ops: None` with
    `gpu_note` naming the missing extension) rather than degrading to an empty
    GPU op list, because "the GPU driver is not registered" and "the GPU
    supports no operations" are different facts and only the first is true
    on such a kernel.
    """
    try:
        return plan.tool("gpu_capability")()
    except Exception:
        return None


# What actually happens when a CPU-only operation is asked for on the GPU.
# Not a policy statement: `evaluate(graph, 'gpu', n)` raises RuntimeError
# naming `op:<name>`, because `select_backend` reports the op as a
# `gpu_blockers` entry and Runtime refuses the ineligible backend. There is
# no silent CPU fallback anywhere on this path.
_ON_CPU_ONLY_UNDER_GPU = (
    "asking for backend='gpu' on a graph that uses one of these raises "
    "RuntimeError naming 'op:<name>' -- there is no silent CPU fallback")

# What `backend='auto'` actually does. Stated precisely because the shorter
# "auto defaults to the CPU" is true on this checkout but is NOT a contract:
# planner.select_backend_dual_impl ends with
# `backend = "gpu" if gpu < cpu else "cpu"` over MEASURED costs, so auto WILL
# pick the GPU whenever a measured calibration says the GPU host cost is
# strictly lower. What auto never does is invent a GPU choice from an
# unmeasured or uncovered graph -- those resolve to the CPU with the reason
# recorded (`calibrated routing has no measured cost for op:<name>`).
_BACKEND_AUTO = (
    "backend='auto' resolves to the CPU unless a measured calibration "
    "reports a strictly lower GPU host cost; an unmeasured or uncovered "
    "graph resolves to the CPU, never to a fabricated GPU choice")


def _disclose(cpu, gpu):
    """cpu_capability() plus the GPU split, in one dict.

    The engine was ALREADY honest and still undiscoverable. `gpu_capability`
    lists the ops that execute on the device; `select_backend` names every
    other op as a `op:<name>` blocker; `evaluate(graph, 'gpu', n)` raises on a
    blocker instead of falling back silently. Nothing in the GPU driver masks
    a missing operation.

    What was missing was the PUBLIC statement. A user of `nf.*` could not
    learn which ops are on the GPU, which are CPU-only, or what asking for
    the GPU on a CPU-only op would do -- and `repr(Series)` carried no backend
    at all, so a result in hand did not say where it came from. Those four
    facts are what this dict adds; every value is read from an existing
    capability call, none of it is asserted here.
    """
    out = dict(cpu)
    all_ops = sorted(cpu.get("ops") or ())
    out["op_count"] = len(all_ops)
    if gpu is None:
        out["gpu_op_count"] = None
        out["cpu_only_op_count"] = None
        out["gpu_ops"] = None
        out["cpu_only_ops"] = None
        out["gpu_note"] = ("this kernel exposes no gpu_capability: the GPU "
                           "driver extension is not registered. The counts "
                           "above are CPU-only by construction.")
        out["on_cpu_only_under_gpu_backend"] = None
    else:
        gpu_ops = sorted(gpu.get("ops") or ())
        gpu_set = set(gpu_ops)
        cpu_only = [op for op in all_ops if op not in gpu_set]
        out["gpu_op_count"] = len(gpu_ops)
        out["cpu_only_op_count"] = len(cpu_only)
        out["gpu_ops"] = gpu_ops
        out["cpu_only_ops"] = cpu_only
        out["gpu_note"] = gpu.get("note")
        out["on_cpu_only_under_gpu_backend"] = _ON_CPU_ONLY_UNDER_GPU
    out["backend_auto"] = _BACKEND_AUTO
    return out


# --- App (one entry point) -------------------------------------------------

class App:
    """The single consumer entry point: facade + chain factory."""

    def __init__(self, kernel):
        self._kernel = kernel

    def c(self, name):
        """Column reference factory -- q.c('price')."""
        return ref(name)

    def capabilities(self):
        """cpu_capability() PLUS the GPU split -- the honest backend picture.

        Carries the unchanged cpu_capability keys (`ops`, `max_dispatch`,
        `chunkable_hints`, `note`) and adds the disclosure the public surface
        used to withhold:

          op_count / gpu_op_count / cpu_only_op_count  -- the 15-of-41 split
          gpu_ops        -- the operations that execute on the GPU
          cpu_only_ops   -- the operations that execute on the CPU
          gpu_note       -- the GPU driver's own per-op note, verbatim
          on_cpu_only_under_gpu_backend -- what asking for the GPU on a
                            CPU-only op does (raises, naming the op; no
                            silent fallback)
          backend_auto   -- what backend='auto' actually resolves to

        `gpu_capabilities()` is the same GPU driver's facts on their own.
        """
        return _disclose(plan.tool("cpu_capability")(), _gpu_capability())

    def gpu_capabilities(self):
        """gpu_capability(): ops / max_dispatch / chunkable_hints / note.

        The GPU driver's own capability record, unedited. `ops` is the set of
        operations that execute on the device; it is the same list that
        `capabilities()['gpu_ops']` reports, reachable on its own so the
        question "does this op run on the GPU?" has a public answer.
        """
        gpu = _gpu_capability()
        if gpu is None:
            raise plan.fail(
                "capabilities",
                "this kernel exposes no gpu_capability: the GPU driver "
                "extension is not registered.",
                "capabilities()['gpu_ops'] is None on such a kernel; build "
                "with Drivers/GPU to ask the question",
            )
        return gpu

    def open_stream(self, path, budget_frac=0.25, force_lazy=False):
        """Lazy budgeted block reader over an NFS v1 block sequence."""
        from numfast.adapters.snapshot import open_stream as _open_stream
        return _open_stream(self._kernel, str(path), budget_frac=budget_frac,
                            force_lazy=force_lazy)

    def query(self, table):
        """Start a lazy chain from a Table (07:60 query())."""
        return Chain.from_table(self._kernel, table)

    def schema(self, table):
        """Per-column schema from Series.schema -- the honest observer.

        NOTE (DESIGN §4.3, GAP-2, unresolved): Series.schema reports
        logical='text' for a dictionary column, while column_schema() cannot
        build a text logical. This returns what the observer reports; v0 does
        not pick a winner between the two sources.
        """
        if not hasattr(table, "names"):
            raise plan.fail("schema",
                            f"schema needs a Table, got {type(table).__name__}.",
                            "schema(t) for a numfast Table")
        return {name: table.column(name).schema for name in table.names}

    def __repr__(self):
        return ("App(c=..., capabilities=..., gpu_capabilities=..., "
                "open_stream=..., query=...)")


def app():
    """The consumer facade entry point."""
    return App(plan.kernel())


def chain(table):
    """Start a lazy chain from a Table -- the 07:60 query() entry point."""
    return Chain.from_table(plan.kernel(), table)


def _table_query(self):
    """`Table.query()` -- dispatched through the CURRENT kernel alias.

    Stateless on purpose: a rebuilt kernel installs a fresh set of `_lib`
    modules, so a closure bound at load time would hand out a chain whose
    expressions belong to a different `Expr` class than `app()` returns.
    """
    import numfast as nf
    return nf.get_kernel().alias["tableexpr_chain"](self)


def _table_schema(self):
    """`Table.schema` -- same dispatch rule as `_table_query`."""
    import numfast as nf
    return nf.get_kernel().alias["tableexpr_app"]().schema(self)


def _install_table_surface():
    """Give `Table` the two consumer verbs it cannot have without a file edit.

    DESIGN GAP-2 asks for `Table.query()` / `Table.schema` explicitly "without
    changing Table": no packaged file is edited, and the two verbs are thin
    kernel-alias dispatchers, so they stay correct across kernel rebuilds.
    """
    import numfast as nf

    nf.Table.query = _table_query
    nf.Table.schema = property(_table_schema)


_install_table_surface()