# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""V0 -- the canonical public surface of the consumer facade.

PRIVATE file (07:36: PRIVATE = all of _lib). It is the *specification of
publicness*: a name is public iff it is listed here. Nothing else in the
Extension decides what is public.

57 names, derived from the normative `Semantic/TableExpr` vocabulary of
specs/core/07:60 (query/filter/derive/group/reduce, jobs/compile) plus the
boundary adapters and the expression vocabulary.

`rolling` IS in v0 as an `Expr` verb (owner decision 2026-12-11, variant A):
`c('x').rolling('sum', 3)` lowers to the additive ABI v2 node
`ir_rolling_agg` (exact integer accumulation; NULL skip; min_periods counts
valid observations; ddof=0 stddev). There is no `window` verb on App or
Chain -- `Expr.rolling` is the v0 form. The v1 `ir_rolling_sum` node behind
`Series.rolling_mean` now shares those observation semantics (owner decision
2026-12-14) but keeps its v1 representation: no validity sidecar, float64
with NaN for absent rows (WINDOW_CONTRACT.md).

`or_` IS in v0: `ir_mask` computes Kleene 3VL validity for AND/OR (NOT
preserves it), so `filter(a | b)` keeps every row Kleene keeps. The old
plain-AND sidecar rule was fixed in IR + CPU_Driver + GPU_Driver
(OR_CONTRACT.md).

`is_null` is a NULL TEST, not a negation: it reuses the
`material()` the two NULL-key guards already call and answers hard True/False
on every row, so it shares no path with `not_` (which is a correct 3VL
predicate negation and is unchanged).

`fill_null`/`coalesce`/`replace` and the text cleaning verbs
(`str_upper`, `str_lower`, `str_trim`, `str_to_number`) are S14 Block 5
(contract S14_B5_DATA_PREP_CONTRACT.md). They add no IR node: numeric
fill/coalesce compose `is_null` + `series` + `where`, and every TEXT verb
runs at dictionary scale at bind time and emits one `series` node.
"""

# boundary adapters (6)
BOUNDARY = frozenset({
    "app",
    "from_arrow", "from_numpy",
    "to_arrow", "to_pandas", "to_numpy",
})

# App + Table + column reference factory (5)
APP_TABLE = frozenset({
    "capabilities", "open_stream",
    "query", "schema",
    "c",
})

# the 07:60 chain: query -> filter -> derive -> group -> reduce, plus
# sort/limit (row operators kept on the chain) and the terminal
# compile/jobs/explain/nrows (10)
CHAIN = frozenset({
    "filter", "derive", "group", "reduce", "sort", "limit",
    "compile", "jobs", "explain", "nrows",
})

# expression vocabulary (36)
EXPR = frozenset({
    "add", "sub", "mul", "truediv", "mod", "pow",
    "eq", "ne", "lt", "le", "gt", "ge", "and_", "or_", "not_",
    "isin", "is_null", "where", "rolling", "cumsum", "shift", "cast",
    "str_len", "str_contains", "str_startswith", "str_endswith", "str_eq",
    "dt_extract", "dt_offset",
    "fill_null", "coalesce", "replace",
    "str_upper", "str_lower", "str_trim", "str_to_number",
})

V0 = frozenset(BOUNDARY | APP_TABLE | CHAIN | EXPR)

# recounted, not estimated: 6 + 5 + 10 + 36 = 57
assert len(BOUNDARY) == 6, sorted(BOUNDARY)
assert len(APP_TABLE) == 5, sorted(APP_TABLE)
assert len(CHAIN) == 10, sorted(CHAIN)
assert len(EXPR) == 36, sorted(EXPR)
assert len(V0) == 57, sorted(V0)
assert "window" not in V0
# `is_null` is a null test; `not_` is the 3VL negation of a predicate. Two
# names, two questions -- this step must not let one answer for the other.
assert {"is_null", "not_"} <= V0

SURFACE_VERSION = "0.1.0"


def v0_names():
    """Sorted tuple of the canonical v0 public names (57)."""
    return tuple(sorted(V0))


def v0_surface():
    """frozenset copy of V0 -- the registry `check_no_internal_leak` reads."""
    return V0


def v0_surface_version():
    return SURFACE_VERSION