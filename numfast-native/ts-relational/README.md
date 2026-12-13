# @numfast/core

NumFast relational runtime for Node.js and the Browser: `Table`/`Series`/
`Expr`/`Chain` over the shared Rust/WASM kernels of `@numfast/kernels`.

This stage (S3) is the CPU/WASM relational driver. Every executing kernel is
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

## Packaging

`dist/` is build output (`npm run build`; `prepack` rebuilds it) and is not
committed, exactly like `@numfast/kernels`. `npm pack` produces the
installable archive; the dependency is the released `@numfast/kernels`
version.
