# @numfast/core

NumFast relational runtime for Node.js and the Browser: `Table`/`Series`/
`Expr`/`Chain` over the shared Rust/WASM kernels of `@numfast/kernels`.

S3 is the CPU/WASM relational driver, S4 adds grouping, S5 adds join/lookup,
S6 adds rolling and S7 brings the Browser runtime (Worker-backed). Every executing kernel is
Rust; TypeScript does orchestration, metadata, binding and planning only.

## Contract

- `await nf.app()` loads the WASM kernels and returns the expression factory.
- `Chain.toTable()`, `Chain.nrows()` and `Chain.reduce()` are async; pure
  metadata (`jobs()`, `explain()`, `Table` members) stays synchronous.
- NULL is a validity sidecar, never a NaN sentinel; a valid NaN is a value.
- int64 is `BigInt64Array` / `bigint` end to end, with no implicit narrowing
  (`toNumberSafe()` is the only, checked, conversion).
- The WASM artifact carries an ABI generation (`nf_abi_version`), checked
  ONCE at load: a stale artifact is refused by name with found/required,
  never silently replaced by another kernel set.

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
| sort | bool, int32, int64, float32, float64, text keys | one key or a key tuple: lexicographic, key[0] major, one direction per key at the IR (the facade takes one desc flag), stable radix passes; NaN last ascending; a row NULL in ANY key goes last ONCE in input order, independent of direction; TEXT orders by its string VALUE (codes remapped through the sorted dictionary; no collation) |
| cumsum | int32, float32, float64 | invalid rows contribute 0; validity carried |
| shift | int32, int64, float32, float64 | head rows invalid; validity carried |
| reduce | bool, int32, int64, float32, float64 | sum/count/mean/min/max/var/std; text refused; min/max answer NaN for all-NULL/all-NaN, like the CPU driver |
| text_* | text | the five `nf_text_*` kernels: code-point length and exact substring/affix/equality; no collation; NULL rows are UNKNOWN (predicate false, length invalid) |
| isin | text | dictionary membership: needle strings resolve to ranks against the column's OWN dictionary; the D-entry LUT gather reuses `nf_gather_u8` + `nf_mask_and`; NULL rows are UNKNOWN (data 0, validity 0). Codes-based, so it works after filter/sort/limit |

`Chain.reduce` returns exact `bigint` for integer `sum` and `count` (owner
decision: int64 results are bigint, never narrowed), `number` for float
aggregates, and the lane's own scalar for min/max (`boolean` for bool).
`Expr.reduce` does not exist: the only aggregate is the terminal
`Chain.reduce` (a per-row aggregate context with broadcast is a separate,
unimplemented feature).

`is_null()` lowers to the `is_null` validity-as-value node, so it works after
filter/sort/limit like any other column: the answer is an ordinary fully valid
boolean (a NULL row answers `true`, never UNKNOWN), which is why
`is_null().not_()` is safe in `filter`.

The five text expressions (`strLen`, `strContains`, `strStartsWith`,
`strEndsWith`, `strEq`) also work after any row-space change (S14 Block 8):
they lower to a shared `text_decode` node plus a text node that takes it as an
input, and the codes are decoded at EXECUTE time through the dictionary that
travels with them - never across dictionaries and never by the dictionary's
build order. They are exact code-point operations - there is no collation,
locale or case folding anywhere.

`isin` is the exception among text predicates: its node carries dictionary
CODES plus the needle RANKS against the column's own dictionary, so it keeps
working after filter/sort/limit. Needles are an iterable of `str`; duplicates
collapse; a bare string, a NULL needle, a non-str needle, a Series of needles
and an empty list are refused by name. A NULL row is UNKNOWN and never a
match. Needle strings match exactly (no folding, no normalization): a Map
resolves them for small dictionaries, while a large already-sorted dictionary
gets one ascending scan and a binary search per needle (no index is cached in
the TS runtime - the scan is stateless).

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
- the GROUP SET is decided by the grouping KEYS alone, with ONE measure
  exactly as with several (owner contract 2026-12-15): a group whose measure
  rows are all NULL still exists and answers sum 0, count 0, mean NaN,
  min/max NaN - it never disappears;
- each measure is aggregated over its own valid rows - a measure can have
  count 0 in an existing group (mean NaN, min/max NaN);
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
- grouped bool `min`/`max` over int64 keys and `nunique` of an existing
  group with no valid values (0) are the contract in every runtime; the
  former Python CPU defects are gone (owner contract 2026-12-15);
- the group set is the key set for one measure and for several - a group
  whose only rows are NULL is kept.

## S5: join & lookup

`join` and `lookup` are module-level async functions - the Python shape
(`nf.join`, `nf.lookup`), not Chain verbs:

```js
const r = await nf.join(leftKeys, leftValues, rightKeys, rightValues,
                       { how: "left" }); // { keys, left, right, valid?, backend, ms }
const l = await nf.lookup(buildKeys, probeKeys); // { positions, hit, k }
```

Why not the lazy-`Chain` builders sketched in the design doc: the results
carry metadata a Chain cannot hold (`k` for lookup, `backend`/`ms` for join)
and Python returns plain result objects; the async shape follows the
"anything that executes is async" rule.

The contract (the CPU driver's):

- keys: a Series or a list of Series (composite), lanes
  int32/int64/bool/text/timestamp; both sides of one key column share one
  lane (TEXT joins TEXT); payloads int32-only; keys and payloads equal
  length;
- `how`: `inner`, `left`, `right`, `outer`, `semi`, `anti`;
- many-to-many: a non-unique build side fans out one row per matching build
  row (build order inside a key); probe keys may repeat;
- `inner`/`left` keep PROBE order; `right` keeps BUILD order; `outer` is the
  left rows then the build-only rows; `semi`/`anti` keep probe rows once;
- `left`/`right`/`outer` carry a `valid` bool mask (true = both sides);
  `semi`/`anti` return keys + left only;
- NULL keys never match on either side, even on an equal raw key (SQL, not
  pandas' NaN matching);
- the one-key int32/int64 `inner`/`left` call keeps the historical outputs
  (raw probe keys without a validity sidecar); the general lane preserves
  key validity;
- `lookup` positions index the SORTED-UNIQUE build order (-1 miss), `hit` is
  the match mask and `k` the distinct valid build count;
- empty sides are defined on every path.

The historical one-key path is a serial binary-search probe over
radix-sorted build keys (`nf_bsearch_i32/i64`); the general lane runs the
same shared-key-id pipeline as Python (`nf_sort_perm_*`,
`nf_group_id_sorted_i64`, `nf_join_expand_i32`, `nf_gather_*`) - every
per-row step is a kernel, never a JS loop.

`await nf.unique(series)` is the third module-level function of this family
(Python `nf.unique`): it returns `{ uniq, inv, ng }` with `uniq` ascending in
the input dtype, `inv` int64 codes (-1 for NULL rows) and `ng` the distinct
valid count. int32/int64 keys only; the Rust inverse codes are int32 and are
widened by an explicit cast kernel. `uniq[inv] == keys` on every valid row.

## S6: rolling aggregates (Node)

`Expr.rolling(agg, window, minPeriods?)` lowers to the `rolling_agg` IR node
and executes through the SAME Rust rolling kernels the Python CPU uses (no
second algorithm):

- trailing window: row `i` covers `[i-window+1, i]`;
- `agg` is `sum`, `mean`, `min`, `max` or `stddev` (stddev is ddof=0);
- NULL rows are skipped and `minPeriods` counts VALID observations (default
  `window`, allowed `1..window`); below it the row is invalid;
- a valid NaN is an observation and poisons the window locally;
- dtypes: `sum` widens int to int64 and keeps the float lane, `mean`/`stddev`
  are float64, `min`/`max` keep the source lane; bool and text are refused at
  bind time;
- a kernel error (sum overflow, stddev exact path) is a named
  `RuntimeError`, never a silent value.

S14 Block 7 adds `Expr.expanding(agg, minPeriods?, partitionBy?)` (the window
is the whole prefix, executed by the same kernels with `window = n`),
`Expr.ewm(alpha?, span?, adjust?, minPeriods?)` (one Rust recurrence,
`nf_ewm_f64`) and `partitionBy` on `rolling`/`expanding` (the window restarts
per key, the output keeps the input order, TEXT keys by sorted-dictionary
rank). Contract: `_specs/numfast/S14_B7_WINDOW_CONTRACT.md`.

Measured on 200k/400k rows, windows 3/50/1000: 2-43 ms per aggregate, scaling
1.7-2.2x per doubling (linear, deque-based).





## Packaging

`dist/` is build output (`npm run build`; `prepack` rebuilds it) and is not
committed, exactly like `@numfast/kernels`. `npm pack` produces the
installable archive; the dependency is the released `@numfast/kernels`
version.


## S7: Browser runtime (Worker-backed CPU)

The Browser entry (`index.browser.ts`, selected by the `browser` export
condition) runs the SAME runtime with every CPU execution of the wired
`app()`/`join()`/`lookup()` paths inside a Web Worker - no main-thread compute
and no silent fallback. `WasmExecutor` stays exported for custom wiring, but the
Browser `App` is always constructed with the Worker-backed executor:

```js
import { app } from "@numfast/core"; // browser condition
const nf = await app({ wasmUrl: "/numfast_native.wasm" });
const out = await nf.query(table).derive("r", nf.c("v").rolling("mean", 3, 1)).toTable();
```

- `app(opts)` starts one Worker per App, hands it the WASM bytes, waits for
  the capability handshake and returns the expression factory.
- `opts`: `wasm` bytes or `wasmUrl` (default: `@numfast/kernels` `wasmPath()`),
  `worker` or `workerUrl` (default: `./worker.js` next to the entry).
- Requests are FIFO; inputs are posted WITHOUT transfer (structured clone
  copies them, so the caller's Table keeps its snapshot semantics) and fresh
  outputs are transferred back.
- Errors cross as the same named error with its message (and `code`/`fix`
  when the contract has them).
- `join`/`lookup` are exported too and use one lazily started shared Worker
  (`closeShared()` ends it).

The real-browser acceptance runs the full NFIX set plus two Workers, repeated
rolling calls, error crossing and join/lookup in Chrome (playwright), not in
Node: `test/browser-real.test.mjs` (skipped loudly only when the machine has
no Chrome/esbuild/playwright).
