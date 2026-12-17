# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""expr.py -- column references and the expression vocabulary (V0 Expr names).

An `Expr` is a tiny immutable tagged record. It carries NO engine knowledge:
`chain.py` walks it and `plan.py` lowers it. Keeping the two apart is what
stops the facade from becoming a second IR (DESIGN §8.3).

    col     -> a column reference (must resolve to a chain column)
    const   -> a literal scalar
    bin     -> ir_map      (add sub mul div floor_div mod pow)
    cmp     -> ir_compare  (== != < <= > >=)
    logic   -> ir_mask     (and or not)
    isin    -> ir_isin (int32 dictionary codes + d + needle ranks)
    null    -> validity read OUTSIDE the graph + ir_series(bool)
    text    -> ir_text_*   (length contains startswith endswith equals)
    cleantext -> dictionary-scale TEXT transform (upper/lower/trim)
    fill/coalesce/replace/tonum -> S14 Block 5 data preparation
    scan    -> ir_cumsum / ir_shift

`null` is NOT `logic`: `not_()` is a 3VL negation of a PREDICATE and is
correct (Kleene); `is_null()` is a NULL TEST and its answer is hard True/False
on every row, because "this row is NULL" is a fact about the row, never
UNKNOWN. See `Chain._bind_is_null`.
"""

BIN_OPS = ("add", "sub", "mul", "truediv", "mod", "pow")
CMP_OPS = ("eq", "ne", "lt", "le", "gt", "ge")
TEXT_OPS = ("str_len", "str_contains", "str_startswith", "str_endswith",
            "str_eq", "str_upper", "str_lower", "str_trim")
SCAN_OPS = ("cumsum", "shift")

#: Target lanes str_to_number parses into (S14 Block 5 contract section 6).
TO_NUMBER_DTYPES = ("int32", "int64", "float32", "float64")
#: What str_to_number answers for a value the grammar refuses.
TO_NUMBER_ERRORS = ("raise", "null")

#: Calendar fields dt_extract answers (Semantic/IR DATETIME_COMPONENTS).
DT_COMPONENTS = ("year", "month", "day", "hour", "minute", "second")

#: Duration unit -> microseconds. Exact multiples of the one timestamp unit;
#: calendar units (month/year) are deliberately absent - a month is not a
#: fixed duration.
DT_UNITS = {"s": 1_000_000, "ms": 1_000, "us": 1, "min": 60_000_000,
            "h": 3_600_000_000, "d": 86_400_000_000}

_CMP_TO_NODE = {"eq": "==", "ne": "!=", "lt": "<", "le": "<=", "gt": ">",
                "ge": ">="}


class Expr:
    """Immutable expression node. Truth: never evaluated in Python."""

    __slots__ = ("kind", "name", "arg")

    def __init__(self, kind, name=None, arg=None):
        self.kind = kind
        self.name = name
        self.arg = arg

    # -- identity --------------------------------------------------------
    def __repr__(self):
        if self.kind == "col":
            return f"Expr(col {self.name!r})"
        if self.kind == "const":
            return f"Expr(const {self.arg!r})"
        if self.kind == "text":
            return f"Expr(text {self.name} {self.arg[0]} {self.arg[1]!r})"
        if self.kind == "isin":
            return f"Expr(isin {self.name} {list(self.arg)!r})"
        if self.kind == "null":
            return f"Expr(null {self.name!r})"
        if self.kind == "cast":
            return f"Expr(cast {self.arg[1]} {self.arg[0]!r})"
        return f"Expr({self.kind} {self.arg!r})"

    # -- arithmetic (V0: add sub mul truediv mod pow) --------------------
    def add(self, other):
        return Expr("bin", arg=("add", self, other))

    def sub(self, other):
        return Expr("bin", arg=("sub", self, other))

    def mul(self, other):
        return Expr("bin", arg=("mul", self, other))

    def truediv(self, other):
        return Expr("bin", arg=("truediv", self, other))

    def mod(self, other):
        return Expr("bin", arg=("mod", self, other))

    def pow(self, other):
        return Expr("bin", arg=("pow", self, other))

    # -- comparison (V0: eq ne lt le gt ge) ------------------------------
    def eq(self, other):
        return Expr("cmp", arg=("eq", self, other))

    def ne(self, other):
        return Expr("cmp", arg=("ne", self, other))

    def lt(self, other):
        return Expr("cmp", arg=("lt", self, other))

    def le(self, other):
        return Expr("cmp", arg=("le", self, other))

    def gt(self, other):
        return Expr("cmp", arg=("gt", self, other))

    def ge(self, other):
        return Expr("cmp", arg=("ge", self, other))

    # -- logic (V0: and_ or_ not_) ----------------------------------------
    def and_(self, other):
        return Expr("logic", arg=("and", self, other))

    def or_(self, other):
        """Kleene 3VL OR (`|`). Validity follows the Kleene rule, not AND.

        A mask row is a TRUE predicate iff data AND validity. `T OR U` is a
        known TRUE and `F OR U` is UNKNOWN; `ir_filter` keeps only TRUE, so
        the validity rule is what makes `filter(a | b)` keep every row
        Kleene keeps (the old plain-AND sidecar rule dropped `T | U`).
        """
        return Expr("logic", arg=("or", self, other))

    def not_(self):
        return Expr("logic", arg=("not", self, None))

    # -- row-wise select (CASE, v1: numeric/bool) ------------------------
    def where(self, cond, other):
        """Row-wise select: self where cond else other (CASE).

        `cond` must lower to a boolean mask (comparison / and_ / not_ /
        is_null). A NULL cond row selects `other` (SQL 3VL: only TRUE
        keeps the then-branch), and the result's validity is the chosen
        branch's validity per row. Numeric and bool branches only in v1;
        text is refused here at the facade (the engine primitive itself
        has no dtype guard).
        """
        return Expr("where", arg=(self, cond, other))

    # -- set / null ------------------------------------------------------
    def cast(self, dtype):
        """Explicit lane cast of this expression (S14 promotion contract).

        `dtype` is one of int32 / int64 / float32 / float64 / bool. The
        conversion follows the Rust `nf_cast_*` kernels (NumPy astype
        semantics: int->int wraps, int->float rounds to nearest even,
        float->int truncates toward zero, NaN/Inf answer INT_MIN,
        anything->bool is `v != 0`). TEXT is refused by name: a text column
        executes as int32 dictionary codes, and codes are ranks, not values.

        Why it exists: the engine's map primitive computes on its LEFT
        operand's lane, so `int_column * 2.5` used to answer truncated
        integers. The facade now promotes automatically; `cast` is the
        explicit form for the cases a user wants to state themselves
        (and the one the promotion itself lowers to).
        """
        if dtype not in ("int32", "int64", "float32", "float64", "bool"):
            raise ValueError(
                f"cast dtype must be one of int32/int64/float32/float64/bool, "
                f"got {dtype!r}. Fix: pass a value lane name.")
        return Expr("cast", None, (self, dtype))

    def isin(self, values):
        """Point membership of this TEXT column in a collection of str.

        The needles are a SET: duplicates collapse and order is irrelevant, so
        the expression stores the canonical sorted-unique form and
        `isin(['b','a','a'])` is the SAME expression (same memo/CSE key) as
        `isin(['a','b'])`.

        Refused by name (never silently reinterpreted): a bare `str` (it is a
        sequence of characters, so `isin("app")` would mean `['a','p','p']`),
        a NULL needle (SQL `IN (NULL)` would make non-matches UNKNOWN - a
        second 3VL rule on the needle side), a non-str needle, a `Series` of
        needles (that is column-vs-column membership: `lookup`/`join`), and a
        non-iterable scalar. Only a column reference is a valid operand: a
        derived expression such as `str_eq(...).isin(...)` has no column name
        and used to be silently ignored.
        """
        if self.kind != "col":
            raise ValueError(
                f"isin needs a column reference, got {self!r}: the operand "
                "would be silently ignored. Fix: derive('s', ...) first, then "
                "c('s').isin([...]).")
        if isinstance(values, str):
            raise ValueError(
                f"isin on column {self.name!r} got the bare string "
                f"{values!r}: a str is a sequence of characters, so it would "
                f"split into {list(values)[:8]!r}... Fix: pass a list, e.g. "
                f"isin([{values!r}]).")
        if not hasattr(values, "__iter__"):
            # A Series is iterable-shaped only by accident (it has __len__ and
            # no __iter__): name it instead of letting list() raise TypeError.
            if (hasattr(values, "schema") and hasattr(values, "validity")
                    and hasattr(values, "backend")):
                raise ValueError(
                    f"isin on column {self.name!r} got a Series of needles: "
                    "v0 does not convert a Series to an iterable of values "
                    "(that would hide an expensive materialization and the "
                    "row-space question). Fix: use lookup/join for column "
                    "membership, or pass literal str needles.")
            raise ValueError(
                f"isin on column {self.name!r} needs an iterable of str, got "
                f"{type(values).__name__}. Fix: pass a list of strings.")
        seq = list(values)
        if not seq:
            raise ValueError(
                f"isin on column {self.name!r} got an empty needle list. "
                "Fix: pass at least one value, or drop the predicate.")
        for v in seq:
            if v is None:
                raise ValueError(
                    f"isin on column {self.name!r} got a NULL needle (None). "
                    "A NULL needle is refused: SQL IN (NULL) is UNKNOWN for "
                    "non-matches and this predicate never propagates needle "
                    "NULL-ness. Fix: drop the None, or test it with is_null().")
            if not isinstance(v, str):
                raise ValueError(
                    f"isin on text column {self.name!r} needs str values, got "
                    f"{type(v).__name__}. v0 lowers isin through the "
                    "dictionary path only. Fix: pass str values.")
        return Expr("isin", self.name, sorted(set(seq)))

    # -- NULL test -- NOT the negation of a predicate --------------------
    def is_null(self):
        """True exactly where this column's value is NULL.

        DISTINCT FROM `not_()`, and it shares no path with it. `not_()` is a
        3VL negation of a PREDICATE: `NOT(NULL)` is UNKNOWN, so `not_()` is
        correct under Kleene and drops the UNKNOWN row on `filter`. `is_null()`
        asks a different question -- "is this row NULL?" -- and its answer is
        HARD True/False on every row: NULL-ness is a fact about a row, not a
        three-valued unknown. So `c('k').is_null()` on `[1, NULL, 3]` is
        `[F, T, F]` (no validity sidecar at all), and
        `c('k').is_null().not_()` keeps rows 0 and 2 -- where
        `~(c('k') > 1)` keeps only row 0, because `NULL > 1` is UNKNOWN. Both
        are correct; they answer different questions and are pinned apart by
        `test_is_null_is_not_the_negation_of_a_predicate`.

        Lowering is an out-of-graph validity read plus one `ir_series(bool)`
        (`Chain._bind_is_null`) -- the same `material()` the two NULL-key
        guards use, so this verb introduces no mechanism the facade does not
        already run in production.

        Only a COLUMN REFERENCE carries a validity sidecar. A derived
        expression does not, so this refuses rather than guess which of the
        two questions was meant.
        """
        if self.kind != "col":
            raise ValueError(
                f"is_null() needs a column reference, got {self!r}: validity "
                "is a property of a COLUMN, not of an expression. "
                "Fix: derive('s', ...) first, then c('s').is_null()."
            )
        return Expr("null", self.name)

    def cumsum(self):
        return _scan("cumsum", None, self)

    def shift(self, periods):
        return _scan("shift", int(periods), self)

    # -- datetime (S14 Block 3, contract S14_B3_DATETIME_CONTRACT.md) -----
    def dt_extract(self, component):
        """Calendar field of a timestamp column: int64 year/month/day/hour/
        minute/second (day = day of month; proleptic Gregorian; floor
        arithmetic, so pre-1970 instants are exact). NULL stays NULL.
        """
        if component not in DT_COMPONENTS:
            raise ValueError(
                f"dt_extract component must be one of {DT_COMPONENTS}, got "
                f"{component!r}. Fix: pass a calendar field name.")
        return Expr("dt", None, (component, self))

    def dt_offset(self, amount, unit):
        """Shift a timestamp by a duration: timestamp + amount * unit.

        `amount` is an integer (negative subtracts) and `unit` one of
        s/ms/us/min/h/d -- all exact multiples of the stored microsecond.
        Calendar units are not offered (a month is not a fixed duration).
        """
        if isinstance(amount, bool) or not isinstance(amount, int):
            raise ValueError(
                f"dt_offset amount must be an int, got {amount!r}. "
                "Fix: pass whole units, e.g. dt_offset(1, 'd').")
        if unit not in DT_UNITS:
            raise ValueError(
                f"dt_offset unit must be one of {tuple(DT_UNITS)}, got "
                f"{unit!r}. Fix: pass 's'/'ms'/'us'/'min'/'h'/'d'.")
        us = amount * DT_UNITS[unit]
        if not -(2 ** 63) <= us <= 2 ** 63 - 1:
            raise ValueError(
                f"dt_offset {amount} {unit} = {us} us does not fit int64. "
                "Fix: pass a smaller amount.")
        return Expr("dt_offset", None, (us, self))

    # -- window (v0: trailing aggregates over the current row order) ------
    def rolling(self, agg, window, min_periods=None, partition_by=None):
        """Trailing-window aggregate: row i covers rows [i-window+1, i].

        `agg` is "sum", "mean", "min", "max" or "stddev". NULL rows are
        skipped, `min_periods` counts VALID observations (default: window,
        allowed 1..window), mean/stddev divide by that count and stddev is
        ddof=0. A valid NaN is an observation and propagates, window-locally.
        Result dtypes: sum keeps the float lane but widens int to int64,
        mean/stddev are float64, min/max keep the source lane; bool and text
        sources are refused at bind time.

        `partition_by` (a column name) restarts the window at every partition
        and keeps the input row order; without it the window is the current
        row order (S14_B7_WINDOW_CONTRACT.md).
        """
        if not isinstance(agg, str) or agg not in _ROLLING_AGGS:
            raise ValueError(
                f"rolling agg must be one of {tuple(_ROLLING_AGGS)}, got "
                f"{agg!r}. Fix: pass 'sum', 'mean', 'min', 'max' or 'stddev'.")
        if (isinstance(window, bool) or not isinstance(window, int)
                or window < 1):
            raise ValueError(
                f"rolling window must be an int >= 1, got {window!r}. "
                "Fix: pass window >= 1.")
        mp = window if min_periods is None else min_periods
        if (isinstance(mp, bool) or not isinstance(mp, int)
                or not 1 <= mp <= window):
            raise ValueError(
                f"rolling min_periods must be an int in [1, window], got "
                f"{min_periods!r}. Fix: pass 1 <= min_periods <= window.")
        return _roll(_ROLLING_AGGS[agg], window, mp, self,
                     _partition_name(partition_by, "rolling"))

    def expanding(self, agg, min_periods=1, partition_by=None):
        """Expanding aggregate: row i covers rows [0, i] of the current order.

        The same aggregates and observation rules as `rolling`, executed with
        window = the row count at execute time. `min_periods` default 1
        (pandas expanding). `partition_by` restarts at every partition and
        keeps the input row order (S14_B7_WINDOW_CONTRACT.md).
        """
        if not isinstance(agg, str) or agg not in _ROLLING_AGGS:
            raise ValueError(
                f"expanding agg must be one of {tuple(_ROLLING_AGGS)}, got "
                f"{agg!r}. Fix: pass 'sum', 'mean', 'min', 'max' or 'stddev'.")
        if (isinstance(min_periods, bool) or not isinstance(min_periods, int)
                or min_periods < 1):
            raise ValueError(
                f"expanding min_periods must be an int >= 1, got "
                f"{min_periods!r}. Fix: pass min_periods >= 1.")
        return _expanding(_ROLLING_AGGS[agg], min_periods, self,
                          _partition_name(partition_by, "expanding"))

    def ewm(self, alpha=None, span=None, adjust=True, min_periods=0):
        """Exponentially weighted mean over the current row order.

        Exactly one of `alpha` (in (0, 1]) or `span` (>= 1, alpha = 2/(span+1)).
        `adjust=True` (default) is the weighted mean of b^(t-obs) weights;
        `adjust=False` the normalized recurrence. A NULL row and a NaN value
        are missing observations; a missing row's output is the carried value.
        `min_periods` (default 0) is the observations needed for an output.
        Result is always float64 (S14_B7_WINDOW_CONTRACT.md section 3).
        """
        if (alpha is None) == (span is None):
            raise ValueError(
                "ewm needs exactly one of alpha or span, got "
                f"alpha={alpha!r} span={span!r}. Fix: pass one of them.")
        if span is not None:
            if isinstance(span, bool) or not isinstance(span, int) or span < 1:
                raise ValueError(
                    f"ewm span must be an int >= 1, got {span!r}. "
                    "Fix: pass span >= 1.")
            a = 2.0 / (span + 1.0)
        else:
            try:
                a = float(alpha)
            except (TypeError, ValueError):
                raise ValueError(
                    f"ewm alpha must be a number, got {alpha!r}. "
                    "Fix: pass alpha in (0, 1].") from None
            if not 0.0 < a <= 1.0 or a != a:
                raise ValueError(
                    f"ewm alpha must be in (0, 1], got {alpha!r}. "
                    "Fix: pass alpha in (0, 1].")
        if isinstance(min_periods, bool) or not isinstance(min_periods, int) \
                or min_periods < 0:
            raise ValueError(
                f"ewm min_periods must be an int >= 0, got {min_periods!r}. "
                "Fix: pass min_periods=0.")
        return _ewm(a, adjust, min_periods, self)

    # -- text ------------------------------------------------------------
    # Every text verb needs a COLUMN reference: it reads the column's
    # dictionary, and a chained text expression carries only the ORIGINAL
    # column name -- silently re-reading that column would answer a different
    # question than the one asked. derive(...) first, then c('v').str_*(...).
    def str_len(self):
        _require_col(self, "str_len")
        return Expr("text", self.name, ("str_len", None))

    def str_contains(self, substr):
        _require_col(self, "str_contains")
        return Expr("text", self.name, ("str_contains", substr))

    def str_startswith(self, prefix):
        _require_col(self, "str_startswith")
        return Expr("text", self.name, ("str_startswith", prefix))

    def str_endswith(self, suffix):
        _require_col(self, "str_endswith")
        return Expr("text", self.name, ("str_endswith", suffix))

    def str_eq(self, value):
        _require_col(self, "str_eq")
        return Expr("text", self.name, ("str_eq", value))

    # -- data preparation (S14 Block 5, contract
    #    S14_B5_DATA_PREP_CONTRACT.md). Every verb needs a COLUMN reference:
    #    it reads the column's validity sidecar and, for TEXT, its dictionary.
    def fill_null(self, value):
        """NULL becomes `value`; the lane promotes like any binary op.

        numeric: int/float value (bool is not a number); bool: a bool;
        timestamp: a naive datetime scalar; TEXT: a str added to the
        dictionary. A column with no NULL rows is returned unchanged.
        """
        _require_col(self, "fill_null")
        if value is None:
            raise ValueError(
                "fill_null(None) is refused: filling NULL with NULL is a "
                "no-op spelled as an operation. Fix: pass a real value, or "
                "drop the verb.")
        return Expr("fill", self.name, value)

    def coalesce(self, other):
        """First non-NULL of this column and `other` (column ref or scalar)."""
        _require_col(self, "coalesce")
        if other is None:
            raise ValueError(
                "coalesce(None) is refused: a NULL fallback can never be the "
                "first non-NULL. Fix: pass a column or a value.")
        return Expr("coalesce", self.name, other)

    def replace(self, mapping):
        """One value map old -> new (never a chain per value).

        Keys are values to find; replacements keep their own lane, so the
        result promotes. TEXT may map to None (the row becomes NULL).
        NaN never matches (equality, and IEEE NaN is not equal to itself).
        """
        _require_col(self, "replace")
        if not isinstance(mapping, dict):
            raise ValueError(
                f"replace needs a dict mapping, got {type(mapping).__name__}. "
                "Fix: c('x').replace({1: 10, 2: 20}).")
        if not mapping:
            raise ValueError(
                "replace({}) is refused: an empty map is a mistake, not an "
                "identity operation. Fix: pass at least one entry.")
        patched = _mapping_items(mapping)
        return Expr("replace", self.name, patched)

    def str_upper(self):
        """TEXT upper-case (Unicode case mapping; ASCII exact across runtimes)."""
        _require_col(self, "str_upper")
        return Expr("cleantext", self.name, ("str_upper", None))

    def str_lower(self):
        """TEXT lower-case (Unicode case mapping; ASCII exact across runtimes)."""
        _require_col(self, "str_lower")
        return Expr("cleantext", self.name, ("str_lower", None))

    def str_trim(self):
        """Strip ASCII whitespace `" \\t\\n\\r\\v\\f"` from both ends."""
        _require_col(self, "str_trim")
        return Expr("cleantext", self.name, ("str_trim", None))

    def str_to_number(self, dtype="float64", errors="raise"):
        """Parse TEXT as numbers with a stated grammar and failure rule.

        The whole value must match (no surrounding whitespace): int lanes
        `[+-]?[0-9]+`; float lanes `[+-]?([0-9]+(\\.[0-9]*)?|\\.[0-9]+)
        ([eE][+-]?[0-9]+)?`. `errors="raise"` names the first bad value and a
        row; `errors="null"` answers NULL there. Overflow is an error in
        `raise` mode and NULL in `null` mode.
        """
        _require_col(self, "str_to_number")
        if dtype not in TO_NUMBER_DTYPES:
            raise ValueError(
                f"str_to_number dtype must be one of {TO_NUMBER_DTYPES}, got "
                f"{dtype!r}. Fix: pass a numeric lane name.")
        if errors not in TO_NUMBER_ERRORS:
            raise ValueError(
                f"str_to_number errors must be one of {TO_NUMBER_ERRORS}, got "
                f"{errors!r}. Fix: pass 'raise' or 'null'.")
        return Expr("tonum", self.name, (dtype, errors))


    # -- operators (same lowering, sugar over the named methods) ---------
    def __add__(self, other):
        return self.add(other)

    def __radd__(self, other):
        return Expr("bin", arg=("add", other, self))

    def __sub__(self, other):
        return self.sub(other)

    def __rsub__(self, other):
        return Expr("bin", arg=("sub", other, self))

    def __mul__(self, other):
        return self.mul(other)

    def __rmul__(self, other):
        return Expr("bin", arg=("mul", other, self))

    def __truediv__(self, other):
        return self.truediv(other)

    def __rtruediv__(self, other):
        return Expr("bin", arg=("truediv", other, self))

    def __mod__(self, other):
        return self.mod(other)

    def __rmod__(self, other):
        return Expr("bin", arg=("mod", other, self))

    def __pow__(self, other):
        return self.pow(other)

    def __rpow__(self, other):
        """REFUSES LOUDLY -- `2 ** c('v')` has no lowering.

        `Expr.__radd__` / `__rsub__` / `__rmul__` / `__rtruediv__` / `__rmod__`
        exist because a scalar on the LEFT of those builds an `Expr`, and
        `Chain._bin_operands` then either commutes it (add, mul) or refuses it
        by name (sub, truediv, mod). `pow` has no such form: `ir_map` is
        documented scalar-exponent-only (src/Semantic/IR/_lib/nodes.py:72,
        spec 01) and an ARRAY exponent is rejected at execute, so there is
        nothing for the facade to build.

        Without this, `2 ** c('v')` raised Python's own
        `TypeError: unsupported operand type(s) for ** or pow(): 'int' and
        'Expr'`, which names the user's column as if the column were the
        problem. This names the limit.
        """
        raise ValueError(
            f"{other!r} ** q.c(...) has no lowering in v0: ir_map('pow') is "
            "SCALAR-exponent-only (src/Semantic/IR/_lib/nodes.py:72, spec 01) "
            "and an array exponent is rejected at execute, so a column cannot "
            "be the exponent. Fix: put the column on the base -- "
            "q.c('v') ** 2. See DESIGN_consumer_api_v0.md.")

    def __eq__(self, other):
        return self.eq(other)

    def __ne__(self, other):
        return self.ne(other)

    def __lt__(self, other):
        return self.lt(other)

    def __le__(self, other):
        return self.le(other)

    def __gt__(self, other):
        return self.gt(other)

    def __ge__(self, other):
        return self.ge(other)

    def __and__(self, other):
        return self.and_(other)

    __rand__ = __and__

    def __or__(self, other):
        return self.or_(other)

    __ror__ = __or__

    def __invert__(self):
        return self.not_()

    __hash__ = None


#: rolling agg name -> ABI v2 typed discriminator. Mirrors
#: Semantic/IR ROLLING_AGG_CODE: the code is a frozen ABI constant, so each
#: layer speaks it locally instead of importing across Extensions.
_ROLLING_AGGS = {"sum": 0, "mean": 1, "min": 2, "max": 3, "stddev": 4}


def _roll(agg, window, mp, src, part=None):
    """One `rolling` aggregate over `src` (same flat/nested split as `_scan`).

    `part` is the optional partition key column name: with it the arg keeps
    the source slot explicit (a str name is fine) and appends the key.
    """
    if part is None:
        if isinstance(src, Expr) and src.kind == "col":
            return Expr("rolling", src.name, (agg, window, mp))
        return Expr("rolling", None, (agg, window, mp, src))
    src_slot = src.name if isinstance(src, Expr) and src.kind == "col" else src
    if isinstance(src, Expr) and src.kind == "col":
        return Expr("rolling", src.name, (agg, window, mp, src_slot, part))
    return Expr("rolling", None, (agg, window, mp, src_slot, part))


def _expanding(agg, mp, src, part=None):
    """One `expanding` aggregate over `src` (same flat/nested split)."""
    if part is None:
        if isinstance(src, Expr) and src.kind == "col":
            return Expr("expanding", src.name, (agg, mp))
        return Expr("expanding", None, (agg, mp, src))
    src_slot = src.name if isinstance(src, Expr) and src.kind == "col" else src
    if isinstance(src, Expr) and src.kind == "col":
        return Expr("expanding", src.name, (agg, mp, src_slot, part))
    return Expr("expanding", None, (agg, mp, src_slot, part))


def _ewm(alpha, adjust, mp, src):
    """One `ewm` over `src`."""
    return Expr("ewm", None, (alpha, adjust, mp, src))


def _partition_name(part, what):
    """Validate `partition_by`: a column name string (or None)."""
    if part is None:
        return None
    if not isinstance(part, str) or not part:
        raise ValueError(
            f"{what} partition_by must be a column name, got {part!r}. "
            "Fix: pass partition_by='key'.")
    return part


def _scan(op, arg, src):
    """One `cumsum`/`shift` over `src`.

    `src` is either the column reference itself -- the flat case, which keeps
    the historical two-slot `arg` `(op, arg)` on `Expr.name` so a source scan
    is keyed and bound exactly as before -- or a NESTED expression, stored as
    the third element of `arg`.

    Nesting is the whole point: `c('y').cumsum().shift(2)` must read
    `cumsum(y)`, not `y`. The IR already takes a node as `inp`
    (`nodes.py:234 ir_shift(out, inp, periods)`, `:253 ir_cumsum(out, inp)`),
    so the facade only has to hand it the inner node. A nested source that
    carries no column name is exactly what used to make the outer scan
    silently re-resolve `expr.name` and drop the inner expression.
    """
    if isinstance(src, Expr) and src.kind == "col":
        return Expr("scan", src.name, (op, arg))
    return Expr("scan", None, (op, arg, src))


def ref(name):
    """Column reference -- what `q.c('price')` returns."""
    if not isinstance(name, str) or not name:
        raise ValueError(
            f"column reference needs a non-empty str, got {name!r}. "
            "Fix: q.c('price').")
    return Expr("col", name)


def const(value):
    return Expr("const", arg=value)


def is_expr(obj):
    return isinstance(obj, Expr)


def _require_col(expr, verb):
    """Refuse a Block 5 verb on anything but a column reference.

    The verbs read the column's validity sidecar (and TEXT dictionary), which
    an anonymous expression does not carry; the refusal names the fix so a
    derived value is `derive(...)`d first instead of being silently ignored.
    """
    if expr.kind != "col":
        raise ValueError(
            f"{verb} needs a column reference, got {expr!r}: it reads the "
            "column's validity sidecar (and TEXT dictionary), which a derived "
            "expression does not carry. Fix: derive('v', ...) first, then "
            f"c('v').{verb}(...).")


def _mapping_items(mapping):
    """Deterministic hashable form of a replace() map: sorted (key, value)."""
    return tuple(sorted(mapping.items(),
                        key=lambda kv: (type(kv[0]).__name__, repr(kv[0]))))


def _scalar_key(value):
    """Hashable, structural key for a literal operand."""
    if isinstance(value, bool):
        return ("b", value)
    if isinstance(value, int):
        return ("i", value)
    if isinstance(value, float):
        return ("f", value)
    if isinstance(value, str):
        return ("s", value)
    return ("o", repr(value))


def expr_key(expr):
    """Structural key of an expression -- the facade's own CSE key.

    The Planner's CSE merges nodes with equal (kernel_id, inputs, params) and
    REWRITES the duplicate's `out` name, so a facade node name is only stable
    while the chain never contains two such nodes. Memoizing binds by this key
    guarantees exactly that: identical expression -> one node, never two.
    """
    if isinstance(expr, Expr):
        kind = expr.kind
        if kind == "col":
            return ("col", expr.name)
        if kind == "const":
            return ("const", _scalar_key(expr.arg))
        if kind == "scan":
            # (op, periods) plus the SOURCE: a flat scan's source is its own
            # column name, a nested scan's is the inner expression. Keying on
            # the source -- not on the (absent) name -- is what keeps
            # `cumsum().shift(2)` and `shift(2)` from sharing one memo slot.
            scan_op, *rest = expr.arg
            source = expr.arg[2] if len(expr.arg) == 3 else expr.name
            return ("scan", scan_op, expr_key(source),
                    _scalar_key(expr.arg[1]))
        if kind == "rolling":
            # (agg, window, min_periods) plus the SOURCE, exactly like scan:
            # the source lives in `name` (flat) or arg[3] (nested), and
            # neither appears in repr - a repr-keyed memo would hand
            # c('a').rolling(...) back for c('b').rolling(...).
            agg, window, mp = expr.arg[:3]
            source = expr.arg[3] if len(expr.arg) == 4 else expr.name
            return ("rolling", agg, window, mp, expr_key(source))
        if kind == "text":
            return ("text", expr.name, expr.arg[0], _scalar_key(expr.arg[1]))
        if kind == "cleantext":
            return ("cleantext", expr.name, expr.arg[0])
        if kind == "isin":
            return ("isin", expr.name, tuple(expr.arg))
        if kind == "null":
            # keyed on the COLUMN: one `is_null` node per column per row space,
            # so two spellings of it share one node instead of two identical
            # ones the Planner's CSE would merge (and rewrite the `out` of).
            return ("null", expr.name)
        if kind == "bin":
            fn, left, right = expr.arg
            return ("bin", fn, expr_key(left), _operand_key(right))
        if kind == "cmp":
            op, left, right = expr.arg
            return ("cmp", op, expr_key(left), _operand_key(right))
        if kind == "logic":
            op, a, b = expr.arg
            return ("logic", op, expr_key(a), expr_key(b))
        if kind == "where":
            then_e, cond_e, else_e = expr.arg
            return ("where", expr_key(then_e), expr_key(cond_e),
                    expr_key(else_e) if isinstance(else_e, Expr)
                    else _scalar_key(else_e))
        if kind == "cast":
            source, dtype = expr.arg
            return ("cast", dtype, expr_key(source))
        if kind == "fill":
            return ("fill", expr.name, _scalar_key(expr.arg))
        if kind == "coalesce":
            return ("coalesce", expr.name, _operand_key(expr.arg))
        if kind == "replace":
            return ("replace", expr.name,
                    tuple((type(k).__name__, _scalar_key(k),
                           type(v).__name__, _scalar_key(v))
                          for k, v in expr.arg))
        if kind == "tonum":
            return ("tonum", expr.name, expr.arg)
        if kind == "dt":
            component, source = expr.arg
            return ("dt", component, expr_key(source))
        if kind == "dt_offset":
            us, source = expr.arg
            return ("dt_offset", us, expr_key(source))
        return (kind, repr(expr))
    if isinstance(expr, str):
        return ("col", expr)
    return ("raw", type(expr).__name__, repr(expr))


def _operand_key(value):
    return expr_key(value) if isinstance(value, Expr) else _scalar_key(value)


def column_name(obj, op="derive"):
    """Accept an Expr column reference or a bare column name (str)."""
    if isinstance(obj, Expr):
        if obj.kind != "col":
            raise ValueError(
                f"{op} needs a column reference, got {obj!r}. "
                "Fix: pass q.c('name') or a column name.")
        return obj.name
    if isinstance(obj, str) and obj:
        return obj
    raise ValueError(
        f"{op} needs a column reference or a column name, got {obj!r}. "
        "Fix: pass q.c('name') or a column name.")


__all__ = ["Expr", "ref", "const", "is_expr", "column_name", "expr_key",
           "BIN_OPS", "CMP_OPS", "TEXT_OPS", "SCAN_OPS", "_CMP_TO_NODE",
           "DT_COMPONENTS", "DT_UNITS", "TO_NUMBER_DTYPES", "TO_NUMBER_ERRORS"]