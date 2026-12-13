# @numfast/core

NumFast relational runtime for Node.js and the Browser: `Table`/`Series`/
`Expr`/`Chain` over the shared Rust/WASM kernels of `@numfast/kernels`.

S3 is the CPU/WASM relational driver and S4 adds grouping. Every executing kernel is
Rust; TypeScript does orchestration, metadata, binding and planning only.

## Contract

- `await nf.app()` loads the WASM kernels and returns the expression factory.
- `Chain.toTable()`, `Chain.nrows()` and `Chain.reduce()` are async; pure
  metadata (`jobs()`, `explain()`, `Table` members) stays synchronous.
- NULL is a validity sidecar, never a NaN sentinel; a valid NaN is a value.
- int64 is `BigInt64Array` / `bigint` end to end, with no implicit narrowing
  (`toNumberSafe()` is the only, checked, conversion).

## S3 dtype matrix (executable in `WasmExecutor`)

| op | lanes | notes |
|---|---|---|
| series | bool, int32, int64, float32, float64, text | text outputs carry their dictionary |
| map | bool, int32, int64, float32, float64 | mixed lanes promote in Rust and cast back like the CPU driver; no text |
| compare | bool, int32, int64, float32, float64, text | text supports `==`/`!=` only (no collation); mask validity = AND of operands |
| mask | bool | Kleene 3VL validity in Rust |
| where | bool, int32, int64, float32, float64 | branches promote; text refused (v1 CASE is numeric/bool) |
| filter | any value lane | only TRUE mask rows; UNKNOWN excluded |
| gather | any value lane | int32 indices; out of range is a loud error |
| slice | any | metadata glue |
| sort | bool, int32, int64, float32, float64, text keys | stable radix sort, NaN last ascending, NULL keys last; TEXT orders by dictionary rank (no collation) |
| cumsum | int32, float32, float64 | invalid rows contribute 0; validity carried |
| shift | int32, int64, float32, float64 | head rows invalid; validity carried |
| reduce | bool, int32, int64, float32, float64 | sum/count/mean/min/max/var/std; text refused; min/max answer NaN for all-NULL/all-NaN, like the CPU driver |

`Chain.reduce` returns exact `bigint` for integer `sum` and `count` (owner
decision: int64 results are bigint, never narrowed), `number` for float
aggregates, and the lane's own scalar for min/max (`boolean` for bool).

`is_null()` is answered from the source buffer and is refused after
filter/sort/limit: the shared IR has no validity-as-value node, and the old
validity would be wrong in the new row space.

Anything outside the table fails with a named `RuntimeError` - a missing
capability is never a silent fallback.

## S4: group & aggregation

`await q.group(keys, aggs)` groups by one column (`"k"`) or a composite key
(`["a", "b"]`) and aggregates measured columns:

```js
const grouped = await nf.app().then((a) =>
  a.query(table).group("k", { v: ["sum", "count", "mean", "min", "max", "nunique"] }));
const t = await grouped.toTable();
```

It is **async** (unlike Python's synchronous `group`) because grouping must
execute to know the group count and dtypes, and this runtime's contract is
that anything which may execute is async. It returns a Chain over the grouped
Table, so `filter`/`sort`/`limit`/`reduce` keep working on it.

The v0 rules are the CPU driver's:

- NULL keys are refused (a NULL group would be absent, not wrong);
- TEXT measures are refused;
- ONE measure: the row set is the AND of key and measure validity, so a group
  whose only rows are NULL vanishes;
- SEVERAL measures: the group set is the key validity and each measure is
  aggregated over its own valid rows - a measure can have count 0 in an
  existing group (mean NaN, min/max NaN);
- keys are sorted ascending with SIGNED lexicographic order for integer
  components; TEXT keys order by their lexicographic text value (codes are
  remapped through the sorted dictionary), not by an arbitrary dictionary
  order;
- `sum` is int64 for integer measures (wrapping) and float64 otherwise,
  `count`/`nunique` are int64, `mean` is float64, `min`/`max` keep the
  measure lane (float32 too) except that ANY empty group turns an int or
  float32 min/max column into float64 NaN (the CPU's `_empty_as_nan`);
- `nunique` is integer-measure only (the CPU count_distinct lane), and
  counts distinct values over the measure's OWN valid rows;
- integer `sum` is EXACT int64 in both runtimes now (the CPU's float64
  accumulator was fixed on owner decision);
- composite keys support `sum`/`count`/`mean`, `nunique` is single-key.

Owner decisions on the cross-runtime semantics (2026-12-13):

- composite keys use signed lexicographic order (the Python CPU packing that
  ordered the non-first int32 component unsigned was fixed);
- int64 sums are exact two's-complement int64 (the Python CPU f64 accumulator
  was fixed); TS accumulates with `bigint` and returns a signed int64 result;
- two known CPU defects are NOT reproduced: grouped bool `min`/`max` over
  int64 keys works, and `nunique` of an existing group with no valid values
  is 0;
- the single-measure rule stays: a group whose only rows are NULL vanishes.



## Packaging

`dist/` is build output (`npm run build`; `prepack` rebuilds it) and is not
committed, exactly like `@numfast/kernels`. `npm pack` produces the
installable archive; the dependency is the released `@numfast/kernels`
version.
