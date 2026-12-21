# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
# KNOWN LIMITATIONS — what does not work, and how sure we are

This file exists so that nothing in NumFast has to be discovered by failing.
Every entry carries an evidence tag from `DESIGN_consumer_api_v0.md` §10,
adapted to the five tags below. **A tag without a reproduction next to it is
not a claim, it is a guess** — that is the rule §10 exists to enforce, and it
exists because a number taken by eye in that document was once a lie.

| Tag | Meaning |
|---|---|
| **PROVEN** | a command or a test is given, and it passes today |
| **MEASURED** | a named fixture was run; the numbers below are what it printed |
| **INFERENCE** | derived from another entry here, with the reasoning shown |
| **HYPOTHESIS** | believed, not checked. Do not rely on it. |
| **UNKNOWN** | nobody has established this. Treated as broken. |

Audit date: **2026-10-18** (guard fixes in §7 and §11; earlier entries audited
2026-10-04 at commit `f2af608`), Windows, Python 3.14.6,
numpy 2.5.1, pandas 3.0.3, CPU backend.
Reproduction for every **PROVEN**/**MEASURED** row:

```bash
export PYTHONPATH="C:/App/numfast/numfast/src;C:/App/numfast/app-builder"
python -m pytest tests/fast -q -p no:cacheprovider
```

---

## 1. `window` verb is absent; window aggregates are `Expr.rolling` — **FIXED (2026-12-12)**

`app.window` / `Chain.window` do not exist and that stays deliberate: the v0
form is `Expr.rolling(agg, window, min_periods=None, partition_by=None)`
(owner decision 2026-12-11, WINDOW_CONTRACT.md), with `Expr.expanding(...)`
and `Expr.ewm(...)` beside it (S14 Block 7,
`_specs/numfast/S14_B7_WINDOW_CONTRACT.md`). Test:
`tests/fast/test_consumer_surface.py::test_v0_is_57_names_and_has_rolling_not_window`
and `tests/fast/test_rolling_public.py`.

**Why it used to be absent.** `ir_rolling_sum` accumulates in float64, so on
an int64 column above 2^53 it loses exactness **silently** — no exception,
wrong number. That reason no longer applies to the new API: `rolling` lowers
to the additive ABI v2 node `ir_rolling_agg`, whose integer accumulation is
exact and whose production path is the native Rust kernels (Guardian
accepted, commit 13c0c10). Since the owner-unified contract (2026-12-14) the
v1 `ir_rolling_sum` node behind `Series.rolling_mean` also computes on the
same native kernels with the same NULL-skip/NaN-propagate/min_periods
semantics, but it keeps its v1 representation (no validity sidecar; an int32
source is float64 with NaN for absent rows and is never narrowed back to
int32 - owner decision F4 - while an all-present int64 source keeps its exact
int64 lane), which is why the `window` verb itself stays absent.

**Known float limitation.** Float sum/mean are exact within the dynamic range
of the double-double prefix. When one window's exact sum is more than ~2^60
below the largest accumulated value, the small terms can be lost entirely
(measured: a prefix of ~4.6e300 swallows a window sum of 3e-100). Pinned by
`tests/fast/test_rolling_native.py::test_float_sum_dynamic_range_limitation_is_pinned`.
Float stddev is not affected: it has a proven accuracy gate and an exact
fallback.

## 2. `or_` — **FIXED** (2026-12-11); kept as the record of the old defect

`(app.c('a') > 1) | (app.c('b') > 10)` now works. `ir_mask` computes Kleene
3VL validity for AND and OR, and NOT preserves it, on CPU and GPU. Proof:
`tests/fast/test_mask_kleene.py` (nine T/F/U combinations, nested
compositions, `filter`/`where`/`is_null`, CPU/GPU parity including validity).

**What was wrong.** `ir_mask(..., 'or')` AND-ed the operands' validity
sidecars, so the mask was UNKNOWN on any row where either side was NULL and
`ir_filter` dropped that row. AND had the same rule, which also marked
`FALSE AND UNKNOWN` as UNKNOWN (visible through `~`).

**Consequence for you.** `filter(a | b)` keeps every row SQL three-valued
logic keeps: a row is UNKNOWN only when neither side decides it.

## 3. `join` lives at the package boundary, not on a chain — **PROVEN**

Neither `app` nor a chain exposes any `join*` method: there is no
`Chain.join`, and none is planned for 0.2.x. **Since 0.2.2** the stable
spelling is `nf.join(left_keys, left_values, right_keys, right_values,
how="inner"|"left")` (package boundary, stable within 0.2.x; contract in
`docs/API.md`, gates in `tests/fast/test_public_join_contract.py` and
`tests/fast/test_join_completeness.py`). **S14 Block 4** widened it: keys
are a Series or a list of Series (composite), lanes
`int32`/`int64`/`bool`/`text`/`timestamp`, `how` is
`inner`/`left`/`right`/`outer`/`semi`/`anti`, and a non-unique build side
is a documented many-to-many fan-out. Payloads stay `int32`-only (one
column per side). The historical one-key `int32`/`int64` `inner`/`left`
call keeps its exact behaviour: probe order preserved, raw probe keys
without a validity sidecar, invalid rows never match, empty inputs
defined, `backend` reported per call. Remaining limits: one payload per
side, equi-join only, no float keys, TEXT keys need their dictionary.

**MEASURED** 2026-10-04: the join primitives exist in the engine
(`src/Relational/Join`) and are reachable through the kernel; that
kernel-level spelling below stays unstable Layer 3.

**The kernel-level spelling that works, verified 2026-10-09.** It is Layer 3 —
unstable, not in the v0 registry, and not covered by the version promise:

```python
K = nf.get_kernel().alias
# Raw arrays, not Series: np.asarray(Series) is not the buffer (see below).
rk, rp = nf.to_numpy(right_keys), nf.to_numpy(right_payload)
b, ms = K["join_build"](rk, rp)                 # int32, keys must be unique
xk, xv = nf.to_numpy(x_keys), nf.to_numpy(x_v1)
(ok, out_x_v1, out_payload), ms = K["join_inner"](xk, xv, b)
(ok, out_x_v1, out_payload, valid), ms = K["join_left"](xk, xv, b)
```

INNER drops unmatched x rows and returns the survivors compacted in probe
order; the join keys are not returned, so recover them with the same
compaction. `join_left` keeps every x row and adds the `valid` mask.

Three things bite: `join_build` returns a **2-tuple** `(build, ms)`, so
passing that tuple where a build is expected raises
`AttributeError: 'tuple' object has no attribute 'u'`; passing a `Series`
instead of an array raises `TypeError: int() argument must be ... not
'Series'` (these primitives take raw buffers); and duplicate keys in the
build side raise `ValueError: CpuJoin build keys not unique: dupes
collapse`.

**Consequence for you.** Do joins through `nf.join` (stable), or outside
NumFast. Treat anything you build on the three kernel-level names as
version-local.

## 4. `replace` is absent from `app`/the chain; it exists as `Expr.replace` (S14 Block 5)

No `replace*` method on `app` or a chain. **MEASURED** 2026-10-04.

Since S14 Block 5 (contract `_specs/numfast/S14_B5_DATA_PREP_CONTRACT.md`)
the EXPRESSION form exists: `q.c('x').replace({1: 10})` is one value map
(O(rows + distinct) via a LUT over the column's distinct values, never a
chain per value). The limits: timestamp columns are refused in v1, NaN never
matches (IEEE equality), a numeric map cannot produce NULL (only a TEXT map
to `None` can), and in the TS runtime the column must still be in its source
row space.

**Consequence for you.** Use `Expr.replace` inside `derive`; the app/chain
spellings still do not exist.

## 5. NULL keys in `group` are refused, loudly — **PROVEN**

`group('k', ...)` raises when column `k` has any NULL rows:
`group: key column 'k' has 1 NULL rows; v0 does not group NULL keys -- NULL
keys are silently dropped (Drivers/CPU/_lib/cpu.py:3325) ...`
Test: `test_consumer_surface.py::test_group_refuses_null_key_loudly`.

**Why this one is justified and `sort`'s was not.** `ir_groupby*` *compacts
NULL keys away*: the group is not wrong, it is **absent**, and an absent group
is indistinguishable from an answer. The refusal is the correct call.

**What to do.** `filter(q.c('k').is_null().not_())` first — `is_null()` exists
precisely so this advice is executable.

**Contrast — the guard that was removed.** `sort()` used to refuse a NULL sort
key on the stated ground that NULL rows would come **first**. They come
**last**. That refusal was a false premise and was deleted on 2026-10-04;
parity is now pinned by `tests/fast/test_consumer_sort_null_parity.py`.

## 6. `to_numpy()` and `to_pandas()` disagree on NULL for integer columns — **FIXED 2026-12-10 (owner contract)**

**MEASURED** 2026-10-04, column `[1, None, 3]` as pandas `Int64`:

```
to_numpy()   -> [1, None, 3]     <- object array (fixed 2026-12-10)
to_pandas()  -> [1, <NA>, 3]      <- correct
```

`Series.to_numpy()` restores float invalid rows as `NaN`; nullable int/bool
columns return an object array with `None`. `to_pandas()` reads the validity
sidecar and remains the oracle.

**Fixed behaviour (owner contract 2026-12-10).** Nullable int/bool
columns now return an OBJECT array with Python ints/bools and `None`
(never a silent 0, never a lossy float64 cast - int64 above 2^53 would
lose precision). Fully valid columns keep their dtype; float columns keep
the NaN restoration. `to_pandas()` remains the oracle and is unchanged.

## 7. Arithmetic on a text column computed on dictionary codes — **FIXED 2026-10-04; found STILL LIVE on the Series boundary 2026-10-18 and fixed there too**

**MEASURED 2026-10-04, before the fix.** Column `k` = `["b","a","c"]` (text),
column `v` = `[1.0, 2.0, 3.0]`. **No guard fired on any of these**, and the
answer was a correct-shaped wrong number:

| Op | Spelled | Result | What it actually did |
|---|---|---|---|
| `+` | `q.c('k') + q.c('v')` | `[2, 2, 5]` | dictionary codes + values |
| `-` | `q.c('k') - q.c('v')` | `[0, -2, -1]` | dictionary codes − values |
| `*` | `q.c('k') * q.c('v')` | `[1, 0, 6]` | dictionary codes × values |
| `/` | `q.c('k') / q.c('v')` | `[1, 0, 1]` | dictionary codes ÷ values |
| `%` | `q.c('k') % q.c('v')` | `[0.0, 0.0, 2.0]` | dictionary codes mod values |
| `**` | `q.c('k') ** q.c('v')` | raises | blocked by an unrelated driver guard ("array exponent"), **not** by a text guard |

Five of the six arithmetic operators were unguarded on text; `pow` was blocked
for a different reason and needed its own check. Note that `==`/`!=` were already
guarded against text misuse, and so are `<`/`<=`/`>`/`>=` (refused: ordering on
text needs a collation the engine does not define).

**FIXED 2026-10-04.** `Chain._refuse_text_bin`
(`src/Semantic/TableExpr/_lib/chain.py`) refuses the whole `bin` family when
either operand is a TEXT column, **before any node is emitted**, naming the
column, the side it was on, and the cause: a text column is a
`dictionary_encode` code vector in the DAG and those codes are **ranks, not
values**.

**MEASURED 2026-10-18 — that fix was HALF of the claim, and the half that was
missing is the half the table above is written in.** The table spells `q.c(...)`,
which is the `Chain`. The same question is also askable on a `Series`, and
`Series._elementwise` / `Series.compare`
(`src/numfast/_lib/series.py`) each checked `self._logical == "text"` **and
nothing else**. So a NUMERIC Series on the left and a TEXT Series on the right
went straight to the driver — `ir_map` / `ir_compare` take the right operand as
a BUFFER, and a text Series *is* a buffer, of dictionary codes. On
`n = [1, 2, 3]` (int32) against `p = ['b','a','c']` (codes `[1, 0, 2]`):

| Op | NumFast answered | pandas says |
|---|---|---|
| `n + p` | `[2, 2, 5]` | `TypeError` |
| `n - p` | `[0, 2, 1]` | `TypeError` |
| `n * p` | `[1, 0, 6]` | `['b', 'aa', 'ccc']` (string repetition) |
| `n / p` | `[1, -2147483648, 2]` | `TypeError` |
| `n == p` | `[True, False, False]` | `[False, False, False]` |
| `n != p` | `[False, True, True]` | `[True, True, True]` |
| `n < p` | `[False, False, False]` | `TypeError` |
| `n <= p` | `[True, False, False]` | `TypeError` |
| `n > p` | `[False, True, True]` | `TypeError` |
| `n >= p` | `[True, True, True]` | `TypeError` |

Ten operators, ten plausible numbers, no exception — and for `==`/`!=` a correct
answer existed and was not produced. The same one-sided guard was in
`Chain._cmp_guard`: it tested the LEFT operand for text and then only the RIGHT
for `str`, so `filter(n < p)` kept **0 rows**, `n == p` kept **1**,
`n >= p` kept **3**, `n != p` kept **2** out of three — plausible row counts,
none of them the answer to the question asked.

**FIXED 2026-10-18.** `Series._refuse_operand` (`src/numfast/_lib/series.py`)
refuses a TEXT Series on the right of `_elementwise` and `compare`, before any
node is built; `Chain._cmp_guard` refuses a TEXT column on the right of a
comparison the same way `_refuse_text_bin` does. All name the column, the side
and the cause. Pinned by
`tests/fast/test_consumer_silent_wrong_answers.py`, which **recomputes each
wrong answer live** from the engine's own codes before asserting that the guard
fires — a test that only asserts the refusal would pass just as well if the
underlying arithmetic had been correct all along.

**Consequence for you.** Arithmetic on a text column is no longer possible by
accident, on either boundary. The honest route is to measure the text first:
`q.c('k').str_len()` returns an int32 code-point **count**, and arithmetic on a
count is defined — `q.c('k').str_len() + 1` means what it says and matches
`df['k'].str.len() + 1` exactly. `ir_map` has no text mode: it is one numeric
buffer plus a scalar, so there is no lowering that would have been correct.
On a `Series`, decode with `to_numpy()` first; `* 2` then means what pandas
says it means.

## 8. `group` dropped a key whose measure is entirely NULL — **FIXED**

**MEASURED** 2026-10-04. `k = [1, 1, 2]` (no NULLs in the key, so the §5 guard
does not fire), `v = [NULL, NULL, 5.0]`:

```
group('k', {'v': ('sum', 'count')})  ->  k=[2],  v.sum=[5.0],  v.count=[1]
```

Key `1` was **gone**. Its measure was NULL on every one of its rows, and the
group vanished with no exception and no warning. `count` reported 1, not 0.

**FIXED 2026-12-15 (owner contract).** The GROUP SET is decided by the grouping
KEYS alone, in Python, Node and the Browser, on CPU and GPU, for ONE measure
exactly as for several. A measure's NULLs decide what that measure sees, never
whether a group exists. The same input now answers:

```
group('k', {'v': ('sum', 'count')})  ->  k=[1, 2],  v.sum=[0.0, 5.0],  v.count=[0, 1]
```

A key whose rows are all NULL for a measure reports `sum=0`, `count=0`,
`mean=NaN`, `min/max=NaN` for that measure - an existing group with an empty
aggregate, never a missing row. The multi-measure rule §8b records is now the
one rule; the old single-measure AND of key and measure validity is gone.

**Unchanged.** What an aggregate computes over a measure's own valid rows
(`sum`/`count`/`mean`/`min`/`max`/`nunique`) is exactly as before, including
`nunique` counting distinct valid values. A NULL KEY is still refused (§5).

**Consequence for you.** The number of output rows equals the number of
distinct non-NULL key values, whatever the measures contain. `count` can be 0
in a row that exists.

## 8b. Multi-measure `group` with NULLs — **FIXED (was silent corruption)**

`group(key, {colA: ('sum','count'), colB: ('sum','count')})` on columns with
NULLs returned **wrong sums and wrong counts, silently** — no exception, no
warning, plausible numbers. Reproduced on released 0.2.1 through a hand-built
IR node, so it was pre-existing and not a regression of the multi-measure
lowering.

**MEASURED** 2026-10-09, 20 000 rows, 7 groups, `a` 29.9% NULL, `b` 5.0%
NULL. `a` and `b` came back with the *same* count array, and neither matched
its own column:

```
a.sum    got=[95713, 95662, 94364]  exp=[100323, 100203, 100226]
a.count  got=[ 1924,  1904,  1893]  exp=[ 2027,  2002,  2001]
b.sum    got=[93185, 94873, 95913]  exp=[133456, 137710, 138554]
b.count  got=[ 1924,  1904,  1893]  exp=[ 2749,  2734,  2743]
```

**Cause.** The CPU driver built ONE row set for the whole aggregate by ANDing
the validity sidecar of every input — the measures and the key together
(`_valid_mask`, `src/Drivers/CPU/_lib/cpu.py`) — and gave every measure column
that one set. So each column measured only the rows valid in *all* columns: two
different row sets collapsed into their intersection. `count` then read
`ColumnCarry.counts`, a single per-group array that was never keyed by column,
so every measure reported the same number; `sums` read `carry.sums[node]`, which
*is* keyed, and lost the rows that were NULL only in a sibling column. One
column per call hid it: with a single measure the AND is the same row set
unless a whole group is NULL, so it only showed as the vanished group of §8.

**FIXED 2026-10-09.** The GROUP SET is the key's validity alone (3VL: a NULL key
is in no group); a measure column's NULLs decide what *that measure sees*, not
who is in a group. Each measure is resolved over its own valid rows — by
identity fill (0 / +inf / -inf), not by subsetting, so one grouping index, one
group order and one traversal still serve every column — and `count` is keyed by
column. `ColumnCarry` gained `counts_of(col)`: `counts` stays the group-set size
and remains the answer when there are no NULLs (same array object, no extra
work), and the flat dict shapes now refuse a multi-measure carry instead of
returning whichever array happens to be shared.

Pinned by `tests/fast/test_ops_groupby_multicol_nulls.py`. The executable
equivalent, where the suite cannot run (`framework-builder/` absent), is
`develop/h2o-bench/repro/multi_col_nulls.py`.

**Not changed.** Multi-measure `group` no longer raises — the `ValueError` this
section used to record is gone, because the lowering works and the numbers were
the problem, not the shape. A multi-measure `group` with no NULLs is
byte-identical to before. The single-measure rule that used to differ is now the
same rule (§8, owner contract 2026-12-15).

**Release state: this fix is UNCOMMITTED and UNRELEASED.** Released 0.2.1
raises on every multi-measure `group` and has no `counts_of` at all, so
everything above describes this tree only.

**Consequence for you.** If you read a `ColumnCarry` directly, read a count with
`carry.counts_of(col)`. `carry.counts` is the group-set size and is one array
for the whole carry.

**GPU. Fixed for the dict lane (owner contract 2026-12-15).** The GPU group
nodes used to AND every input's validity through `_gb_keep`; they now keep rows
by the KEY's validity and give each measure its own valid mask and count
(`src/Drivers/GPU/_lib/gpu.py`). `groupby_multi` with `result='carry'` stays
CPU-only and the GPU driver refuses it loudly, so the facade still routes
grouping to the CPU; a hand-built `result='dict'` GPU node now returns the same
groups and values as the CPU. Pinned by `tests/fast/test_ops_gpu_groupby.py`.

## 9. `sort` is stable, but a tie is not broken by anything — **PROVEN (FROZEN)**

Rows with equal keys come back in input order, in both directions, on both
drivers. Pinned by `test_consumer_sort_null_parity.py::test_raw_ir_sort_perm_puts_nulls_last_on_cpu_and_gpu`
(ties-only fixture).

Two caveats, both real:

* If your data changes, or you push the sort through a different planner path,
  the order among tied rows is **not** a contract. Do not depend on it.
* The CPU gather has a contiguous fast path that slices instead of indexing
  (`Drivers/CPU/_lib/cpu.py:1134`). It is guarded to produce the same result,
  but it is the place to look first if tied-row order ever changes.

## 10. `fill_null` is an expression, not an `app`/chain method (S14 Block 5) — **PROVEN**

No `fill_null` method on `app` or a chain. **MEASURED** 2026-10-04: absent
from `Chain`. Since S14 Block 5 (contract
`_specs/numfast/S14_B5_DATA_PREP_CONTRACT.md`) the EXPRESSION form is part of
the v0 registry: `q.c('k').fill_null(0)` lowers to `is_null` + `where`, so it
is used inside `derive`.

**What to do instead.** `derive` the filled column with
`q.c('k').fill_null(0)`, or `filter(q.c('k').is_null().not_())` to drop NULL
rows.

## 11. The BIGINT guard leaked, and one half of it narrowed silently — **FIXED 2026-10-18; both halves were PROVEN before the fix**

`docs/API.md` guards table promised, and the README repeats, that "a BIGINT key
or literal above 2³¹ raises, naming the column, rather than narrowing
silently". **MEASURED 2026-10-18 on commit `d9c8751`, it did not.** Two ways,
one loud and one quiet.

### 11a. The literal — the documented `ValueError` was CPython's `OverflowError`

An int **literal** outside `[-2**31, 2**31-1]` on an int32 column did not raise
the engine's shaped error. It raised CPython's own, from inside the FROZEN CPU
driver (`Drivers/CPU/_lib/cpu.py:3151`, `r = a + b`):

```
>>> q.query(t).derive('z', q.c('a') + 2**40)      # accepted, no error
>>> q.query(t).derive('z', q.c('a') + 2**40).compile()
OverflowError: Python int too large to convert to C long
```

Measured for `2**31`, `-(2**31)-1` and `2**40`, on **both** the `Chain`
(`compile()`) and the `Series` boundary. It is not a `ValueError`, it names no
column, it carries no `Fix:`, and it arrives two calls away from where the
literal was written.

### 11b. The key — no exception at all, and a wrong number

Worse, and this is the one that matters. An int64 **column** on the right of an
int32 column did not raise anything: `ir_map` computes on the **LEFT** operand's
dtype, so the right operand is cast to int32 first. `4294967295 mod 2**32` is
`-1`, and the arithmetic then proceeds on the rank:

```
a = [-1, 0, 1]   (int32)          g = [4294967295]*3   (int64)

a + g -> [-2, -1, 0]     correct: [4294967294, 4294967295, 4294967296]
a - g -> [ 0,  1, 2]     a * g -> [1, 0, -1]     a / g -> [0, 0, 0]
```

Correct answers are `[4294967294, 4294967295, 4294967296]`. Measured identically
through `Series` and through `Chain`, on add / sub / mul / div.

`== != < <= > >=` are **not** affected: `ir_compare` was measured against the
pandas oracle on the same fixture and agrees row for row, so it does not
narrow. They carry no guard, and a test asserts they still work — a guard wider
than the defect is its own lie.

**FIXED 2026-10-18.** Two guards, both at the boundary where the operand is
still in hand, both before any node is emitted:

* `Series._refuse_operand` (`src/numfast/_lib/series.py`) — a TEXT Series, an
  out-of-window int literal, or an out-of-window int64 Series on the right;
* `Chain._refuse_int32_bin` (`src/Semantic/TableExpr/_lib/chain.py`) — the same
  two integer cases on the `bin` family, reusing the out-of-graph `material()`
  read that `_refuse_null_key` already performs (`_bind_isin` performed the
  same read before S12 replaced its lowering with one `isin` node over
  dictionary codes).

Both name the offending value (including the value it narrows to, computed and
shown), the operator, the int32 window, and the fix. The window itself lives in
one place per boundary (`_INT32_MIN`/`_INT32_MAX`, and `plan.INT32_MIN`/
`plan.INT32_MAX`).

Pinned by `tests/fast/test_consumer_silent_wrong_answers.py`, which replays the
narrowing in numpy to show `[-2, -1, 0]` is what the driver computes, asserts
it differs from the oracle, and only then asserts the refusal.

**FIXED 2026-10-18 with guards; CLOSED PROPERLY 2026-12-17 by promotion.**
The guards refused the combination instead of computing it. S14 replaces them
with the one promotion matrix (`_specs/numfast/S14_B1_ARITHMETIC_PROMOTION_CONTRACT.md`):
`int32 x int64` computes in `int64`; an integer literal outside the int32
window promotes the column to `int64` (and a literal outside int64 is refused
by name); `int x float` and `truediv` compute in the float lane the answer
needs. An operand narrower than the answer lane is cast UP by an explicit
`cast` IR node over the existing `nf_cast_*` Rust kernels - never truncated to
the left operand.

**Consequence for you.** Both halves now compute the exact answer; you no
longer need to reload an int32 column as int64. Integer arithmetic wraps
two's complement at the RESULT lane (int32+int32 stays int32 and wraps;
int32+int64 is int64 and does not wrap at 2^31) - the documented overflow
rule. `Expr.cast(dtype)` is the explicit conversion when you want one.

---

## 12. `window` on the v0 surface is still absent — the v1 float64 representation is still OWED; an EXACT Layer-3 path exists in `develop/` only — **PROVEN (develop) / still owed (v0)**

**This entry does not change §1.** `app.window` is still absent from the
consumer facade and still not in the v0 registry. The pinning test
`test_consumer_surface.py::test_v0_is_57_names_and_has_rolling_not_window`
(v0 = 57 names) and the "Absent, on purpose" note in `docs/API.md` are
untouched by the Layer-3 work below. (Since 2026-12-12 the v0 exact path also
exists natively as `Expr.rolling`; see §1.)

**What is PROVEN (2026-10-18, `develop/rolling_window/`).** An exact rolling
path now exists at Layer 3 — `develop/`, not shipped, not in the wheel, not in
v0 — reachable via `kernel.alias` once the Builder mounts the Extension. It
provides `rolling_sum`, `rolling_mean`, `rolling_min`, `rolling_max`,
`rolling_stddev` over ROW POSITION and accumulates in exact Python `int`, never
float64:

* **Exactness above 2^53 — PROVEN.** A window sum of `2^53 + 1` is returned
  EXACTLY. The test asserts the exact integer AND asserts
  `float64(2^53+1) == 2^53`, i.e. that no float64 round-trip occurred.
* **Absence is a mask, not a value — PROVEN.** The first `w-1` rows have no
  window yet: values `0`, `validity False`, so a consumer can tell "no window
  yet" from "a window of zeros". `w > len(series)` ⇒ ALL rows absent; empty
  input ⇒ empty output, all absent, no exception.
* **No silent narrowing — PROVEN.** A sum outside int64 raises a shaped
  `ValueError` naming the exact value, the cause and a `Fix:`, rather than
  returning a wrong number.

**What is still OWED, and is NOT done here.** Since the owner-unified contract
(2026-12-14, §1) the CANONICAL `ir_rolling_sum` computes on the same native
Rust kernels as `ir_rolling_agg`: NULL is skipped, NaN is valid and poisons its
window, `min_periods` counts valid observations, and a 1-ULP difference is
accepted. What remains owed is only the v1 REPRESENTATION: no validity
sidecar, float64 with NaN for absent rows (an int32 source is never narrowed
back to int32 - owner decision F4; an all-present int64 source keeps its
exact int64 lane), plus the documented residual limits (the float
dynamic-range limitation in §1). This Layer-3 work (`develop/rolling_window/`)
deliberately sits ABOVE the driver, on buffers: it does not patch `Runtime` /
`Planner` / `GPU_Driver` / `CPU_Driver` / `NumericSeries` and changes no frozen
ABI. The frozen-driver sentence refers to that earlier Layer-3 work only. The
separate owner-authorized semantic unification (2026-12-14) DID edit the CPU
driver's `rolling_sum` branch in `cpu.py` (the v1 surface projection): the
semantics are now the unified ones, while the ABI v1 signature and the v1
representation are unchanged (§1).
Consequence: `window` remains absent from the v0 surface by design. Bringing
`window` into v0 still requires the v2-style validity representation, which is
owed as separate work and is not delivered by anything above.

**Stddev formula differs from the frozen primitive (deliberate).**
`ROLLINGSTDDEV_SLICE_SPEC` S98 pins the frozen `_lib/rolling_stddev` to the
naive float formula `E[X²]−E[X]²` (AS-IS, "Welford out of scope"). This Layer-3
`rolling_stddev` instead uses the exact two-moment identity
`var = (w·Σx² − (Σx)²)/w²` with Python-int accumulators, so there is no
catastrophic cancellation. It does not touch the frozen primitive; the two are
separate paths and are not bit-identical.

**Reproduction (Windows, one process):**

```bash
export PYTHONPATH="C:/App/numfast/numfast/src;C:/App/numfast/app-builder"
python -m pytest develop/rolling_window/_lib/test_rolling_window.py -q
```

---

## 13. A GPU linear-recurrence scan exists in `develop/` — exact inside a MEASURED domain, and it is NOT the EMA row — **PROVEN (develop)**

**What it is.** `develop/gpu_linscan/` is a Builder Extension (`.toml` + entry +
`_lib/`) that computes a first-order linear recurrence on the GPU with an
**exact i64 accumulator** and **per-tile scaling**:

    A[i] = weight * A[i-1] + values[i]          A[-1] = seed

The state is the canonical oracle's exact pair `num/divisor` with a **fixed**
denominator (`trading/extensions/_lib/exact.py::rat_recurse`, which never
divides), the numerator evolves as `num[i] = weight*num[i-1] + divisor*B[i]`,
and the row is written with **one** correctly-rounded division — the same count
as the oracle's `exact_ratio`. Its own wgpu device requests `shader-int64` and
`shader-f64` explicitly, because `Fused`'s device has an EMPTY feature set
(`Fused/_lib/fused.py::_DeviceContext.__init__` calls `request_device_sync()`
with no `required_features`). **`Fused` was not modified.**

**The two passes, and where the serial dependency is.** Pass 1 reduces every
tile to one affine monoid `(P, C)` from zero, fully parallel over tiles. Pass
1b scans the tile monoids into the per-tile carries — **this is the serial
pass**: one step per tile, grouped into constant-scale segments that the host
chains in exact Python integers. Pass 2 re-runs every tile from its true start
state and is parallel over tiles. **MEASURED: 512 rows over 8 tiles collapse
the serial chain to 16 elements (32x); inside a tile the cross-thread part is
resolved by the 6-step workgroup scan and each thread still walks its own
`chunk` rows.** The chain is the tile, not the series.

**The measured domain (MEASURED 2026-10-20, `weight=1`, `divisor=1`, values in
[90, 110], 10 trials each).** Bit-identical to the canonical oracle on **every
row** for 400 rows (10/10 trials) and 500 rows (5/5 trials). **REFUSED** at
row **592** for 600 rows (5/5 trials); with `divisor=2` the state is twice as
wide and the refusal moves to row **296** (300-row series, 5/5). The refusal
is an `OverflowError` naming the row — the scan never wraps.

**Every measured failure mode.**

* **The state leaves i64 — MEASURED.** The exact state of a prefix sum grows
  by ~2**53 per row, so the domain is bounded by the **state size**, not by the
  tile size: 500 rows fit, 592 is the wall for values around 100. The scan
  refuses with the row number instead of narrowing.
* **The per-tile scale buys range and costs a hand-off — MEASURED.** On a
  series whose level steps up (the global scale needs **82 bits**, 10/10
  trials), the per-tile policy scans **10/10** trials and the bit-exact policy
  **refuses 10/10**. The per-tile hand-off re-expresses the carried state in
  the next tile's scale; when that scale rises the re-expression drops bits,
  and the row lands within **one ulp** of the exact value (measured: no row
  deviated by more than 1 ulp). The number of such hand-offs is counted and
  returned in the result's `info`.
* **A wide range inside EVERY tile is not rescued — MEASURED.** The same
  fixture with random exponents: the per-tile policy refuses 10/10, because
  the tile's own span is still too wide for i64.
* **The Wilder/EMA row is NOT in the domain — MEASURED, and this is the
  finding.** The EMA row `A_i = ((p-1)A_{i-1} + 2V_i)/(p+1)` divides by
  `period+1` at **every** step, so its exact state carries the denominator
  `(period+1)**i`, which does not cancel. The exact state therefore leaves i64
  after **5 rows** (period 2), **3** (period 5), **2** (period 14) and **2**
  (period 20) — measured, and matching `(62-53)//log2(period+1)`. A parallel
  scan removes the SERIAL dependency; it cannot remove a STATE-SIZE dependency.
  **So the scan does not make the exact EMA/RSI/ATR/ADX/MACD long-series
  exact.** It makes the exact bounded-state family (cumsum, weighted sums)
  exact and parallel.
* **The scan's own row has no decay, so it has no warm-up shortcut — PROVEN
  by construction.** `A[i] = weight*A[i-1] + values[i]` does not contract, so
  the seed's influence never vanishes and starting from a window average would
  change the answer. The scan starts at row 0 with `A[-1] = seed` (default
  `0.0`), and the tiles near the start carry that seed exactly. The DECAYING
  row does have a bound: the seed's contribution drops below one ulp of the
  signal after `k = ceil(53*ln2/ln(divisor/weight))` rows. **MEASURED:**
  decay 1/2 → 53 rows (bound 53), 13/14 → 480 (bound 496), 19/21 → 361 (368),
  9/10 → 336 (349) — the measurement is at or under the derived bound in every
  case.

**Reproduction (Windows, one process):**

```bash
export PYTHONPATH="C:/App/numfast/numfast/src;C:/App/numfast/app-builder"
python -m pytest develop/gpu_linscan/_lib/test_linscan.py -q
```

The discriminating test is
`test_cross_thread_scan_is_bit_exact_and_a_per_row_implementation_is_not`:
it runs the same bytes through the scan at four tile shapes and through a
per-row reference that cannot see a previous row, asserts the per-row
reference visibly disagrees with the oracle (else the test is void), asserts
the scan agrees with the oracle bit-for-bit at every tile shape, and asserts
the scan's answer does not depend on the tile shape — which a per-row-thread
kernel cannot do.

## 14. A GPU float64 affine-recurrence scan exists in `develop/` — INEXACT by construction, inside a MEASURED domain — **PROVEN (develop)**

**What it is.** `develop/gpu_floatscan/` is a Builder Extension (`.toml` + entry +
`_lib/`) that computes a first-order affine recurrence on the GPU in **float64**:

    A[i] = step(A[i-1], x[i])                      A[-1] = seed

with the two named trading rows — `ema_row(p)` = `((p-1)A + 2x)/(p+1)` and
`wilder_row(p, k)` = `((p-1)A + kx)/p` — and two evaluation modes: `affine`
(`A = decay*A + coeff*x`, float64 coefficients) and `scaled`
(`A = (W*A + K*x)/Q`, exact integers, one division). Its own wgpu device
requests `shader-f64` explicitly, because `Fused`'s device has an EMPTY
feature set (`Fused/_lib/fused.py::_DeviceContext.__init__` calls
`request_device_sync()` with no `required_features`). **`Fused` was not
modified.** Device: NVIDIA GeForce RTX 2060, Vulkan, driver 617.14, wgpu-py
0.31.1; the device granted exactly `['shader-f64']`.

**Why it exists, given §13.** §13's scan is EXACT, and that is exactly why it
cannot compute the Wilder/EMA row: that row divides by `period+1` at **every**
step, so its exact state carries the denominator `(period+1)**i`, which does not
cancel, and it leaves i64 after a measured 2-5 rows. A parallel scan removes
the SERIAL dependency; it cannot remove a STATE-SIZE dependency. **This
primitive is the other answer: carry the state in float64, where the
denominator never appears, and pay a MEASURED inexactness instead of an
exactness that runs out of bits.** It is inexact by construction, and the
inaccuracy is characterised below rather than assumed.

**The two passes, and where the serial dependency is.** Pass 1 reduces every
tile to one affine monoid `(P, C)` from zero, fully parallel over tiles. Pass
1b scans the tile monoids into the per-tile carries — **this is the serial
pass**: one step per tile. Unlike §13 it is **ONE dispatch**, because a float
carry needs no rescaling and there is therefore nothing for the host to chain.
Pass 2 re-runs every tile from its true start state and is parallel over
tiles.

**The measured serial collapse.** At `n = 65536`, `chunk = 8`: 128 tiles, and
the serial chain is **22 elements** (6 workgroup-scan steps + 2 tiles per
propagate thread + 8 rows per apply thread + 6 workgroup-scan steps) against
65536 — a **2979x** structural collapse. **MEASURED in wall clock on the same
device, against the same arithmetic run serially (one thread, one row at a
time, the `serial_rows` entry point): 3.76 ms vs 39.92 ms — 10.6x.** At
`n = 1048576`: 2048 tiles, chain **52** elements (**20165x** structural),
**measured 26.2 ms vs 500.8 ms — 19.1x.** The measured speed-up is smaller
than the structural collapse because at these sizes the scan is bound by its
three dispatches and the read-back, not by the arithmetic; the measured number
is the one reported.

**The measured error matrix** (EMA row `((p-1)A + 2x)/(p+1)`, canonical
trading initialisation `A[0] = x[0]`, `chunk = 8`, seed 42, cent-denominated
prices; `scaled` mode; the `affine` mode is within a factor 1.1 of it
throughout). `scan_rel` is the max relative deviation from the **canonical
exact oracle** (`trading/extensions/_lib/exact.py::rat_recurse` +
`mean_exact`, one correctly-rounded division per row, loaded read-only by
path); `scan_ulp` is the same deviation in float64 spacings; `ser_rel` is the
**plain serial float64 recurrence** against the same oracle — the error
FLOATING POINT adds, which the scan neither causes nor can remove; and
`scan_vs_ser` is the error the **PARALLELISM** adds, which is the number that
says whether the collapse is free.

| n | p | scan_rel | scan_ulp | ser_rel | scan_vs_ser |
|---|---|---|---|---|---|
| 1024 | 2 | 2.894e-16 | 2.0 | 1.559e-16 | 3.031e-16 |
| 1024 | 5 | 4.186e-16 | 3.0 | 2.975e-16 | 5.581e-16 |
| 1024 | 14 | 5.708e-16 | 4.0 | 4.368e-16 | 5.820e-16 |
| 1024 | 20 | 5.670e-16 | 4.0 | 7.031e-16 | 7.131e-16 |
| 1024 | 50 | 8.363e-16 | 6.0 | 7.143e-16 | 1.283e-15 |
| 1024 | 200 | 6.839e-15 | 48.0 | 1.715e-15 | 7.266e-15 |
| 1024 | 1000 | 2.111e-14 | 147.0 | 1.630e-15 | 2.182e-14 |
| 1024 | 10000 | 3.610e-14 | 237.0 | 2.285e-15 | 3.411e-14 |
| 4096 | 2 | 2.894e-16 | 2.0 | 1.566e-16 | 3.031e-16 |
| 4096 | 14 | 5.708e-16 | 4.0 | 5.735e-16 | 7.082e-16 |
| 4096 | 200 | 6.875e-15 | 48.0 | 2.145e-15 | 7.828e-15 |
| 4096 | 1000 | 2.490e-14 | 175.0 | 3.127e-15 | 2.771e-14 |
| 4096 | 10000 | 1.087e-13 | 737.0 | 3.040e-15 | 1.109e-13 |
| 16384 | 2 | 2.894e-16 | 2.0 | 1.568e-16 | 3.085e-16 |
| 16384 | 14 | 5.782e-16 | 4.0 | 5.785e-16 | 7.292e-16 |
| 16384 | 200 | 7.004e-15 | 49.0 | 2.145e-15 | 8.548e-15 |
| 16384 | 1000 | 2.510e-14 | 176.0 | 3.277e-15 | 2.778e-14 |
| 16384 | 10000 | 1.889e-13 | 1325.0 | 7.163e-15 | 1.915e-13 |
| 65536 | 2 | 2.969e-16 | 2.0 | 1.570e-16 | 3.111e-16 |
| 65536 | 14 | 5.815e-16 | 4.0 | 5.877e-16 | 8.658e-16 |
| 65536 | 200 | 7.012e-15 | 49.0 | 2.417e-15 | 8.625e-15 |
| 65536 | 1000 | 2.514e-14 | 177.0 | 3.838e-15 | 2.844e-14 |
| 65536 | 10000 | 1.981e-13 | 1394.0 | 1.251e-14 | 2.102e-13 |

**The tolerance, and where it holds.** The stated tolerance is **1e-13
relative** and **200 float64 spacings**, and it is the measured envelope, not a
wish:

* **It HOLDS (MEASURED)** for finite inputs, a **contracting** row
  (`0 <= decay < 1`), **period 2..1000** and **series length 1024..65536**. The
  largest deviation measured inside that domain is **2.54e-14 relative /
  178 ulps** (period 1000, `affine` mode) — a factor of 4 inside the
  tolerance.
* **The deviation does NOT grow with the series length — MEASURED.** For every
  period up to 1000 the numbers above are the same at 1024, 4096, 16384 and
  65536 rows. The reason is structural: the row contracts, the state
  converges, and the rounding noise is bounded by the row's **memory length**
  `1/(1-d**2)`, not by the size of the state. **This is the decisive
  difference from §13**, whose domain was bounded by the state size and
  refused to go past ~600 rows.
* **The `affine` mode's rounded coefficients cost a BOUNDED amount —
  MEASURED.** The float64 rendering of the decay factor is off by up to half
  an ulp, and one might expect that error to be multiplied by the number of
  rows the state travels. It is not: the measured drift between the two modes
  is **at most 1.33e-15** over every `(n, p)` measured, because a contractive
  row's fixed point depends on the coefficients, not on the journey. The
  `scaled` mode avoids the question entirely (its coefficients are exact
  integers) and is the one to use when the coefficient rounding must not be
  there at all.

**Every measured failure mode.**

* **A long memory leaves the tolerance — MEASURED.** The deviation grows with
  the row's memory length `1/(1-d**2)`. At **period 10000** it is
  **1.98e-13 relative / 1394 ulps** at 65536 rows — **outside both stated
  tolerances** (and it grows with `n` there, because the memory length
  5000 rows becomes comparable to the series length: 3.61e-14 at 1024 rows →
  1.98e-13 at 65536).
* **The state crossing zero leaves the tolerance — MEASURED.** On a level step
  from `+1e4` to `-1e4` with the Wilder row at period 200 (decay 0.995), the
  state crosses zero and the relative deviation at the rows it crosses is
  **8.93e-13** (the exact value at the worst row is 14.17 out of a 1e4
  scale) — outside the tolerance. The **absolute** deviation there is
  2.18e-11, i.e. the ordinary float rounding of the inputs, and that is the
  number to look at on such a series. A relative tolerance is not a tolerance
  on a series whose state passes through zero.
* **A row with no decay leaves float64 — MEASURED.** `decay >= 1` has no
  warm-up bound and no bounded state: with `decay = 2` the first non-finite
  output is at **row 1017** and **3079 of 4096** outputs are non-finite. The
  scan does not refuse such a row — the row is well defined — it **reports**
  the non-finite count in the result's `info`.
* **An exact cancellation in the row's step is computed EXACTLY — MEASURED
  NEGATIVE.** With `x[1] = -w*x[0]/k` the row's step subtracts two nearly
  equal large numbers. The deviation there is not small, it is **0.0** — the
  products by the row's small integer coefficients are exactly representable
  whenever the cancellation is exact, so there is no rounding left for a
  deviation to come from. The failure mode that was expected ("the relative
  deviation is unbounded where the state is near zero") **does not occur for a
  contractive row**; a measured negative is a result too.
* **The state in the subnormal range — MEASURED, and it does not break the
  relative tolerance.** With the state decaying into the subnormals the
  absolute deviation is one subnormal ulp (4.94e-324) and the relative
  deviation is 4.94e-24.

**The warm-up — MEASURED, against §13's rows and bound.** The seed's
contribution falls below one ulp after `k = ceil(sigma*ln2/ln(q/w))` rows.
**The bound is the SAME NUMBER in both primitives** — the decay factor is a
property of the row, not of the representation — and the measurement on the
**same four rows** §13 measured gives:

| w/q | decay | float scan (bit identity) | float scan (one ulp) | bound | §13 measured | §13 bound |
|---|---|---|---|---|---|---|
| 1/2 | 0.500000 | 53 | 53 | 53 | 53 | 53 |
| 13/14 | 0.928571 | 482 | 482 | 496 | 480 | 496 |
| 19/21 | 0.904762 | 366 | 366 | 368 | 361 | 368 |
| 9/10 | 0.900000 | 339 | 339 | 349 | 336 | 349 |

The float scan's measured warm-up is **at or under the derived bound in every
case** and within **5 rows** of §13's measurement. (The `(19,21)` row is
`ema_row(20)`, not `wilder_row(21)` — `w = q-2`, not `q-1`; using the wrong
row moves the bound from 368 to 753 and the comparison is meaningless.)

**The discriminating test** is
`test_the_scan_resolves_the_dependency_and_a_per_row_implementation_does_not`:
it runs the same bytes through the scan at four tile shapes and through a
per-row reference that cannot see a previous row, asserts the per-row
reference visibly disagrees with the oracle (else the test is void), asserts
the scan agrees with the oracle **within the stated tolerance** at every tile
shape, and asserts the scan's answers agree with each other across tile
shapes — which a per-row-thread kernel cannot do. The breaking cases are
pinned too: `test_the_broken_cases_are_measured_not_hidden`,
`test_an_exact_cancellation_is_computed_exactly`.

**Reproduction (Windows, one process):**

```bash
export PYTHONPATH="C:/App/numfast/numfast/src;C:/App/numfast/app-builder"
python -m pytest develop/gpu_floatscan/_lib/test_floatscan.py -q
```

The full error matrix is regenerated (not transcribed) by the Extension's own
public entry point:

```bash
export PYTHONPATH="C:/App/numfast/develop/gpu_floatscan;C:/App/numfast/numfast/src;C:/App/numfast/app-builder"
python -c "import json; from gpu_floatscan import float_error_matrix; print(json.dumps(float_error_matrix(), indent=1))"
```

**One note on how to run it.** A `pytest develop/` sweep over the whole tree was
already broken before this primitive existed — five sibling extensions
(`columnar_io`, `gpu_int_acc_probe`, `gpu_linscan`, `rolling_window`,
`sql_null`) carry the same `_lib/` package name, and pytest's package
detection gives them all the same top-level module name, so they cannot be
collected in one sweep. `develop/gpu_floatscan` is the sixth instance of that
pattern, not a new kind of breakage. **The per-extension invocation above is
the supported one** — it is what the other five extensions document too.

## 15. Native-artifact fallback policy: three classes, never mixed (S11) — **PROVEN**

The native DLL/WASM is one artifact generation per release. It carries an
ABI generation number (`nf_abi_version`, checked ONCE at load in Python
`native_cpu._probe` and in the WASM `loadBridge`). A loadable artifact
without that export, or with another generation, is refused with a NAMED
`RuntimeError` stating found/required and the fix ("rebuild the DLL /
reinstall the wheel"). It is never treated as "absent", because "absent"
is the state that enables the NumPy mirrors.

When a native capability is missing, exactly one of three classes applies:

1. **Native-only lanes -> named error, never NumPy.** Window `rolling_agg`
   and the S8 relational wrappers (compare/where/gather/mask/select/cumsum/
   shift/reduce), plus lookup's build/probe. The error names the lane and
   the backend reason.
2. **Measured-gate lanes -> NumPy by measurement, never by a missing
   symbol.** `nf.unique` / `unique_inverse` below `_UNIQUE_NATIVE_MIN`
   (100 000) or with a validity sidecar, and the fixed-width "U" text
   dictionary encode. These are recorded size/shape gates (S10) on a
   healthy artifact; a REFUSED artifact still raises by name, because a
   stale generation is never a reason to pick the mirror.
3. **Compatibility mirrors -> only under explicit opt-out.**
   `NUMFAST_NATIVE_DISABLE=1` enables `rng.py` Philox/MT, `map_round`,
   `GroupedHashMT`, `join.py` CpuJoin, the probe+gather NumPy join arm and
   the `unique_inverse` validity path. They are never chosen silently.

Evidence: `tests/fast/test_native_abi_handshake.py` (absent/older artifact
refused, no NumPy switch), `tests/fast/test_ops_lookup_hash_probe.py`
(a required symbol made absent is a named error), and
`numfast-native/ts/test/handshake.test.mjs` for the WASM side.

## 16. Blocked execution and the compute-stage cache cover a named subset

**PROVEN (S23).** `Chain.compile(block_rows=...)` executes a row-aligned
time-series chain in blocks with a halo propagated over the DAG. It supports
row-local ops, trailing windows (`rolling*`), `shift`, `ewm(adjust=False)`
(exact prefix state carry) and mergeable `reduce`; a supported result is
bit-identical to the full-array result. That exactness is qualified for
`reduce`: `count` and `min`/`max` merge exactly (a NaN partial from an
all-missing block is skipped, min/max follow the IEEE zero rule) but `sum`
merges only on a provably integer lane -- a float `sum` is refused by name
because block partials add in another association than the whole-array scan
and the last bit can differ.

It **refuses by name**, before executing anything: `filter`/`sort`/`gather`/
`slice`/`group` (row-space changes), `expanding` (prefix-dependent),
`ewm(adjust=True)` (history-dependent normalisation), `partition_by` windows
(the preceding W-1 members of a partition may be arbitrarily far back in row
distance, so a fixed row halo is not exact), `reduce` with
mean/var/std/median, float `reduce(sum)`, and a source column the slicer cannot
slice (only a 1-D numpy values array of the chain's length is sliced).
`cumsum` is not blocked in v1 either.

The persistent compute cache (`Chain.materialize` / `compile(cache=...)`)
stores only whitelisted deterministic single-buffer stages of numeric, bool
or timestamp dtype: TEXT results (dictionary sidecar), multi-buffer results
(`groupby`), generator ops (`rng_*`) and source leaves are excluded with a
reason (`kernel.alias["stage_registry"]()`). There is no Node/WASM or
browser implementation of the stage cache; the NFS payload is readable by
the independent JS reader, the cache lifecycle is not.

## Also true, not enumerated above


* **NULL sort keys are supported and match pandas** (NULL last, input order).
  This is the opposite of what §5 used to say about `sort`, and it is pinned by
  a test rather than a promise.
* **GPU sort refuses** a valid-row count that is not a power of two, and refuses
  int64 and float64 keys. That is the driver's own documented limit, not a
  parity failure: where the GPU sort does run, it returns the same permutation
  as the CPU and as pandas.
* **int64 survives storage exactly.** `persist_table` keeps an int64 column
  int64 and `load_table` reads it back exact; an `ir_reduce(sum)` over it is
  exact. What is checked is int32: an out-of-int32 value in an int32 column
  raises rather than wrapping. Pinned by
  `tests/fast/test_ops_storage.py::test_persist_int64_stays_int64_and_roundtrips_exact`.
* **BIGINT keys and literals raise** rather than narrowing. Logical values are
  `int32`, so a key or literal past 2³¹ is refused with the column named. Use
  `to_pandas()`/`from_pandas()` and let pandas hold the `int64`.
  **Measured 2026-10-18: this was FALSE until then** — the literal raised a raw
  CPython `OverflowError` and an int64 key narrowed silently. Both are fixed;
  see §11.
* **`from_parquet` / `from_csv` read a whole file into an in-memory Table.**
  Parquet is decoded one row group at a time (peak = output + one row group);
  CSV materialises its records (exact row counts and per-row provenance need
  them). They do not go through `open_stream`, which reads NFS v1 block
  sequences only.
  `to_pandas()` maps an Arrow NaN in a float column to pandas' missing marker
  because pandas' nullable dtypes conflate the two; the Series keeps NaN as a
  valid value. Contract: `_specs/numfast/S14_B2_COLUMNAR_IO_CONTRACT.md`.
* **From-pandas dtype round-trip is not identity.** NumFast returns a *nullable*
  dtype where pandas' own `.loc[...] = None` upcast produced a plain float64
  with NaN. Values and order match; the dtype label may not. Use
  `pd.testing.assert_frame_equal(..., check_dtype=False)` when comparing.
* **CI runs a subset, not the whole suite.** See `.github/workflows/ci.yml`: most
  tests need `builder` from a separate repository whose published `main` is
  behind what this tree needs. The gating job covers 223 of the 745 collected
  tests (both counts re-measured on a clean clone at `e415fd1`, 2026-10-05; the
  223 was last re-measured as 194 at commit `39e27c3`).