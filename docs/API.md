# NumFast API — the surface as it is today

Everything here was run against this tree. Where a claim is a count, the count is
asserted in the test suite rather than maintained by hand.

Version 0.3.0 (unreleased; 0.2.1 is the published release) · Python 3.11+ · AGPL-3.0-only.

---

## The three layers

| Layer | What it is | Stability |
|---|---|---|
| **Consumer facade** | the 57-name v0 registry: `app()`, `from_numpy`, `query()`, `filter` / `derive` / `group` / `sort` / `limit` / `reduce`, `compile()`, the expression vocabulary | **New in 0.2.1.** Small and deliberate. This is the layer to build on. |
| **Package boundary** | `Series`, `Table`, `from_pandas`, `from_parquet`, `from_csv`, `to_arrow`, `native_info()`, `gpu_capabilities()`, `get_kernel()` | Stable within 0.2.x |
| **Kernel-level names** | `nf.cumsum`, `nf.shift`, `nf.unique`, `nf.lookup`, `nf.map_round`, `nf.rolling_mean`, `nf.returns`, `nf.fused`, `nf.rng_*` | **Unstable.** Lower-level, not in the v0 registry, may change shape. |

---

## Threads

Concurrent **independent** computations are supported: several threads may
run their own queries at the same time in one process, and every result is
the same as running them one after another. Guaranteed:

- no data races: native scratch buffers are leased per call, never shared;
- one-time native initialization is serialized (no thread can see a
  half-configured backend);
- mutable caches are either per-caller or guarded;
- a failed call in one thread leaves the engine usable in every thread.

Not promised: sharing **one** `Series`/`Table`/`Chain` object between threads
and using it concurrently (objects are ordinary Python values with no
internal locking), and GPU device creation from several threads at once:
wgpu devices are process-wide persistent contexts (see the `fused` section
below), not per-thread resources. Pinned by
`tests/fast/test_thread_safety.py`.

The guarantees above are for GIL-enabled CPython, the only supported
build: free-threaded CPython (the `t` variants) is **not** in the
confirmed support matrix.

## Memory

Native scratch pools are **grow-only**: after a large operation the
peak-sized buffers stay cached for the life of the process (measured: a
10M-row sort leaves 160 MB in the sort pool, a 1M-key hash build 16 MB). A
burst of threads cannot pin one peak per thread - at most two idle entries
per dtype are retained, and a leased buffer is never shared between calls.
The rank-index cache is bounded at two dictionaries and evicts on death.

The GPU device is also lazy and process-wide: a capability report reads the
adapter only, and the first operation that actually dispatches creates the
device (measured on the reference host: ~60 MB for the adapter, ~160 MB more
for the device). A process that only runs CPU operations never creates it.

---

## Layer 1 — the consumer facade (57 names)

The count is asserted: `tests/fast/test_consumer_surface.py::test_v0_is_57_names_and_has_rolling_not_window`.

### Boundary adapters (6)

```python
nf.app()                 -> App         # the expression factory + capability query
nf.from_numpy(a, name=)  -> Series
nf.from_arrow(t)         -> Series
nf.to_numpy(x)           -> np.ndarray  # see the NULL warning below
nf.to_pandas(x)          -> pd.DataFrame
nf.to_arrow(x)           -> pa.Table
```

`nf.from_pandas(frame)` also exists and is what the quickstart uses. It is a
pandas entry point, not one of the 57 registry entries.

`nf.from_parquet(path)` / `nf.from_csv(path, schema=)` are the columnar file
readers (`pyarrow` required), also outside the 57-name registry. Nulls become
validity masks, never sentinel values; the returned `Table` carries
`provenance` (path, whole-file SHA-256, row count, per-column dtype and the
exact row-group / record slice). The contract is
`_specs/numfast/S14_B2_COLUMNAR_IO_CONTRACT.md`; temporal columns are refused
until the datetime block.

`nf.save(obj, path, profile="fast")` / `nf.open(path)` are the native storage
pair of NFS (NumFast Storage) v1, format `nfs-v1`, Extension `NfsSnapshot`:
a Series, Table or dense array is written as a versioned page container and
restored without an N-row re-encode. `nf.open_stream(path)` iterates a block
sequence, `Series.save/open`, `Table.save/open` and
`Chain.to_nfs(path, block_rows=)` are the same format from their own
surfaces. Two profiles, one format: `"fast"` (raw pages, memory-mappable,
zero-copy reads) and `"compact"` (per-page encoding and measured
compression). Specification:
`_specs/numfast/S21_NFS_SNAPSHOT_FORMAT.md`; decision:
`_specs/numfast/S21_STORAGE_ADR.md`.

`nf.prepare(source, ...)` / `nf.cache_open(source, ...)` / `nf.cache_check` /
`nf.cache_info` / `nf.cache_clear` are the managed persistent dataset
cache built on NFS: a source (CSV/Parquet/Arrow IPC/NFS file, an in-memory
Series/Table/array, or a loader with a confirmed identity) is imported and
converted once, saved as an NFS entry keyed by a SHA-256 over the source
content, the import parameters, the conversion settings, the NFS format
version and the NumFast logic identity, and reopened without re-import or
conversion in later runs. The cache is separate from user NFS files: it
lives under its own root (`.numfast-cache` marker) and clearing it never
deletes data saved with `nf.save`. Its default root is
`<root>/cache/datasets`, where `<root>` is `NUMFAST_CACHE_DIR` or the
per-user NumFast root (the other caches in that root live in sibling
directories, `import-guard/` and `adaptive/`; see `docs/INSTALL.md`).
A changed source, parameter or logic
version is never reused. `max_bytes` bounds the cache after the call
(hit or publication): `None` is unlimited, `0` keeps only the entry just
used (zero budget), a positive value evicts LRU entries until the total
fits. `nf.cache_check` is read-only in both `verify` modes. Design and
lifecycle: `benchmarks/s22_persistent_cache/README.md` and `ADR.md`.

`nf.profile(source, ...)` / `nf.ingest_plan(source, ...)` /
`nf.storage_profiles()` are the data-intelligence preflight (S25): the
profile describes WHAT the data is (types, nulls, ranges, distributions,
cardinality, keys, functional dependencies, time ordering, text sizes,
compressibility potential and memory mode) with provenance on every
statistic -- `exact` over all rows, `sampled` inference (never labelled as
the former), or `unknown` when the value cannot be computed (null, confidence
0). `mode="fast"` profiles a bias-aware stratified
sample; `mode="full"` every row. A dataset delivered as row blocks is
profiled with the streaming entry (`profile_blocks`, every row, bounded
one-pass state), and `is_stream=True` tells the memory-mode classifier that
rows arrive over time instead of being re-readable. The Ingest Plan records
per field the logical and
physical type, encoding, compression, NULL strategy, dictionary/offset
parameters, chunk parameters, advisory transforms, estimate provenance and
expected disk/memory; it is validated before execution, can be executed into
NFS v1 with an exact round-trip check, and with an unknown workload it offers
every storage profile with its trade-offs instead of declaring one optimal.
Profiles are reused through the same managed cache. Specification:
`_specs/numfast/S25_DATA_INTELLIGENCE.md`; evidence:
`benchmarks/s25_data_intelligence/`.

### App (5)

| Name | What it does |
|---|---|
| `c(name)` | build an expression over a column: `app.c("price")`, `app.c("price") > 10` |
| `query()` | open a lazy chain from a `Table` |
| `capabilities()` | the op set, per-op chunkability, dispatch and buffer limits, and the GPU/CPU split |
| `schema()` | the table's schema |
| `open_stream(path)` | open an NFS v1 file as a streaming source |

### Chain (10)

`filter` · `derive` · `group` · `reduce` · `sort` · `limit` · `compile` ·
`jobs` · `explain` · `nrows`

```python
t = nf.from_pandas(frame)
ch = (t.query()
        .filter(app.c("units") > 2)
        .derive("gross", app.c("units") * app.c("price"))
        .sort("gross", desc=True)
        .limit(10))
ch.jobs()      # the IR: [{op, inputs, params, out}, ...]
ch.explain()   # EXPLAIN / GRAPH / PROFILE / ESTIMATED
out = ch.compile()   # -> Table
```

`jobs()` is the semantic IR made visible: one node per column, no second IR
anywhere. `Chain.material(col)` also exists on the class and takes a column; it
is an internal helper and is not one of the 57 names.

### Chain: persistent compute cache and blocked execution (S23)

Additive methods on `Chain` (outside the 57-name v0 registry). They reuse the
existing IR, the NFS v1 payload and the NfsCache lifecycle; there is no second
cache and no new expression language.

| Method | What it does |
|---|---|
| `materialize(*columns)` | declare reusable stages (nothing executes yet) |
| `using_cache(cache=..., ...)` | install a cache spec for executions built from this chain, including the eager `group()` |
| `compile(cache=..., policy=..., verify=..., max_bytes=..., block_rows=..., on_block=...)` | execute; `cache` is `True`, a path or a spec dict (`read`/`write` are independent), `policy` one of `off`/`read`/`explicit`/`auto`/`all`, `block_rows` enables blocked execution, `on_block` streams each block |
| `cache_report()` | JSON report of the last cached execution: stages with `state` (`hit`/`miss`/`written`/`reused-concurrent`/`skipped-cheap`/`not-cached`), reasons, keys, dtypes, rows, bytes read/written, ms per phase. A blocked+cached run reports per stage and block (grouped by stage and key) |
| `cache_explain()` | the same report as text |
| `stage_dependencies(cache_dir=)` | read-only: which stages are reusable right now (no execution, no payload read, no usage counter touched) |
| `block_report()` | JSON report of the last blocked execution: halo, state carry, per-block rows/prefix and cache hits |

A stage entry is keyed by the Merkle identity of its IR node (operation,
recursive input identities, every param content-addressed) plus the semantic
contract version, logical dtype, NULL/precision rules, determinism settings,
NFS format identity and the NumFast/logic versions. A changed byte anywhere
upstream, a changed parameter or a changed contract is a different key, so a
stale entry is unreachable rather than served. Only whitelisted deterministic
single-buffer numeric/bool/timestamp ops are cached; TEXT, multi-buffer,
generator and source-leaf stages are excluded by name
(`kernel.alias["stage_registry"]()`).

```python
q = (nf.from_pandas(frame).query()
       .sort("ts")
       .derive("r50", app.c("price").rolling("mean", 50))
       .materialize("r50")                       # declare the reusable stage
       .derive("e", app.c("price").ewm(alpha=0.2, adjust=False)))
t1 = q.compile(cache=True)                     # computes + persists r50
t2 = q.compile(cache=True)                     # r50 read from cache, its
print(q.cache_report()["counts"])               # upstream jobs pruned
print(q.cache_explain())

# blocked execution: bounded intermediates, exact halo and ewm state
t3 = q.compile(block_rows=65536)
print(q.block_report()["halo_before"], q.block_report()["ewm_state_carry"])
```

`block_rows` supports row-local ops, trailing windows (halo = window-1
propagated over the DAG), `shift`, `ewm(adjust=False)` (exact prefix state
carry) and mergeable `reduce`. A blocked result is bit-identical to the
full-array result for every supported op, which the tests assert exactly. The
reduce rules are part of "supported": `count` and `min`/`max` merge exactly on
any lane (a NaN partial from an all-missing block is skipped, min/max follow
the IEEE zero rule) and `sum` merges only on a provably integer lane -- a float
sum is refused by name, because block partials add in another association
than the whole-array scan and the last bit can differ. `mean`/`var`/`std`/
`median` are refused for the same reason (partial statistics are not
recoverable from a block's final value).

It refuses by name, before executing: `filter`/`sort`/`gather`/`slice`/`group`
(row-space changes), `expanding` (prefix-dependent), `ewm(adjust=True)`
(history-dependent normalisation), `partition_by` windows (partition-aware
halo is unbounded in row distance), non-mergeable reduces and a source column
the slicer cannot slice (only a 1-D numpy values array of the chain's length
is sliced; anything else would be passed whole to every block).

`on_block(index, block)` hands each trimmed block to the consumer as it
completes, before the next block executes. `block` is a dict keyed by column
name whose value is a `(values, validity)` tuple - `validity` is a bool
array or None: a consumer
that drops the block bounds memory by `block_rows`, not by the series
length. In that mode `compile` returns `None` (nothing is accumulated) and
`block_report()` still describes the run.

The entry lifecycle is NfsCache's: immutable payload, manifest written last,
per-entry OS locks, LRU eviction, marker-guarded cleanup. `nf.cache_info` /
`nf.cache_clear` manage both dataset and compute entries; each row carries the
entry's `key_fields`, whose `kind` is `compute-stage` for a stage entry
(NfsCache itself is unchanged).

### Chain: adaptive execution planning (S24)

Additive methods on `Chain` (outside the 57-name v0 registry). The planner
picks among the S23 mechanisms from a measured cost profile; it never adds a
second engine, cache or format.

| Method | What it does |
|---|---|
| `using_adaptive(adaptive=True, cache_dir=..., block_rows=...)` | plan from the DAG built so far and install the result for later work, including the eager `group()`; the decided block size is kept for the next `compile()` |
| `compile(adaptive=...)` | execute under the adaptive plan; `adaptive` is `True` or a dict with `expected_runs`, `ram_budget_mb`, `block_rows_options`, `policy` (`off`/`read`/`explicit`/`auto`/`all`), `learn`, `learn_path`, `profile`, `source`, `appended_rows`, `changed_block`, `max_bytes` |
| `adaptive_report()` | JSON decision ledger: profile and staleness, horizon forecast, per-stage options/costs/break-even/state/bytes/RAM/disk/chosen/rejections/confidence, whole-DAG alternatives, chunking, incremental rule, source, budget, applied knobs, unknowns, and after execution the actual wall time, phase split, hits/misses, bytes and prediction error |
| `adaptive_explain()` | the same ledger as text; an unknown estimate prints as `unknown`, never as a number |

An unknown cost never enables an optimisation; a RAM budget that no plan can
satisfy raises a named error. The local calibration store
(`learn=True`, `learn_path=...`) is bounded, smoothed, versioned and discarded
on read when it was recorded on other hardware, another NumFast/cost-model
version or is older than 30 days.

### Expression (36)

| Group | Names |
|---|---|
| Arithmetic | `add` `sub` `mul` `truediv` `mod` `pow` — also spelled `+ - * / % **` |
| Comparison | `eq` `ne` `lt` `le` `gt` `ge` — also spelled `== != < <= > >=` |
| Logic / test | `and_` (`&`), `or_` (`|`), `not_` (`~`), `isin(list)`, `is_null()` |
| Row-wise select | `where(cond, other)` — CASE; NULL cond takes `other`, result validity follows the chosen branch. The true branch is the expression itself; a literal true branch needs a column (no public `const` in v1) |
| Positional | `cumsum()`, `shift(n)` |
| Window | `rolling(agg, window, min_periods=None, partition_by=None)`, `expanding(agg, min_periods=1, partition_by=None)`, `ewm(alpha=None, span=None, adjust=True, min_periods=0)` — trailing aggregates over the current row order (expanding = the whole prefix, ewm = exponential weights); `agg` is `"sum"`, `"mean"`, `"min"`, `"max"` or `"stddev"`; `partition_by` restarts the window per key and keeps the row order. Contract `_specs/numfast/S14_B7_WINDOW_CONTRACT.md` |
| Text | `str_len()`, `str_contains(s)`, `str_startswith(s)`, `str_endswith(s)`, `str_eq(s)`, `str_upper()`, `str_lower()`, `str_trim()`, `str_to_number(dtype="float64", errors="raise")` |
| Data prep | `fill_null(v)`, `coalesce(other)`, `replace(mapping)` — contract `_specs/numfast/S14_B5_DATA_PREP_CONTRACT.md`: NULLs are replaced by fill/coalesce and preserved elsewhere; a TEXT map to `None` creates one; `replace` is one value map (O(rows + distinct)), never a chain per value |
| Conversion | `cast(dtype)` — explicit lane cast to `int32`, `int64`, `float32`, `float64` or `bool` |
| Datetime | `dt_extract(component)`, `dt_offset(amount, unit)` |

### Datetime

A datetime column is the `timestamp` logical type: int64 microseconds since
1970-01-01 (naive, proleptic Gregorian; the unit is recorded in the column
schema). Ingest converts EXACTLY from numpy/pandas `datetime64[s|ms|us|ns]`
and Arrow `timestamp(unit, tz=None)`; a tz-aware value, a calendar unit
(D/W/M/Y) or a nanosecond not divisible by 1000 is refused by name, never
dropped or truncated. `NaT` is NULL. `to_numpy()/to_pandas()` restore
`datetime64[us]` with `NaT`, `to_arrow()` a `timestamp[us]`.

On a timestamp column: `filter`/`sort`/`limit`/`shift`/`group` (as a key) work
like any column; comparing with another timestamp or a `np.datetime64` /
`datetime` scalar is exact; `timestamp - timestamp` is an int64 duration in
microseconds; `dt_extract("year"|"month"|"day"|"hour"|"minute"|"second")`
returns the calendar field as int64; `dt_offset(amount, unit)` shifts by
`amount` units (`s`/`ms`/`us`/`min`/`h`/`d`, negative subtracts). Arithmetic
other than those two forms, `cast`, `cumsum`, `rolling` and `reduce` are
refused by name: an instant is not a number. Full contract:
`_specs/numfast/S14_B3_DATETIME_CONTRACT.md` in the dev-env.

Notes that matter:

* **Arithmetic promotes; it never truncates.** The result of a binary
  arithmetic op runs in the matrix lane of the two operands
  (`int32 x int64 -> int64`, `int32 x float32 -> float64`, `bool x int32 ->
  int32`, `bool x bool -> bool`, ...), an integer literal is `int32` when it
  fits and `int64` otherwise, and `truediv` is always `float64`. An operand
  narrower than the lane is cast up by an explicit `cast` IR node over the
  existing Rust cast kernels. Integer lanes wrap two's complement at the
  RESULT lane; the full contract is the S14 arithmetic-promotion contract
  (`_specs/numfast/S14_B1_ARITHMETIC_PROMOTION_CONTRACT.md` in the dev-env).
  `cast(dtype)` is the explicit form; TEXT is refused (dictionary codes are
  ranks, not values).
* **`or_` is Kleene three-valued.** `(a > 1) | (b > 10)` keeps a row when
  either side is definitely TRUE, even if the other side is NULL; a row is
  UNKNOWN only when neither side decides it. AND follows the same rule
  (`FALSE AND UNKNOWN` is FALSE), and NOT preserves UNKNOWN. This is the SQL
  three-valued logic, and `filter` keeps only TRUE rows.
* **`is_null()` is a NULL test, not a negation.** It answers hard True/False on
  every row. `not_` is the correct three-valued negation of a predicate. They
  share no code path and both are in the registry; `is_null()` is what makes
  `filter(app.c("k").is_null().not_())` the documented way to drop NULL keys
  before a `group`. It lowers to the shared `is_null` node, which reads the
  column's validity in the CURRENT row space and answers a fully valid
  boolean, so it works after `filter`/`sort`/`limit`/`group` too.
* **`pow` is scalar-exponent only.** `app.c("v") ** 2` works;
  `app.c("base") ** app.c("exp")` raises and tells you to put the column on the
  base.
* **`isin` is point membership over a TEXT column**, never a substring hit,
  and never matches NULL: a NULL row is UNKNOWN (data 0, validity 0), so
  `filter` drops it and `not_()` keeps it UNKNOWN. Needles are an iterable of
  `str` (list, tuple, set, generator); duplicates collapse and needle order
  does not matter. A bare string, a NULL needle, a non-str needle, a `Series`
  of needles and an empty list are refused by name (column-vs-column
  membership is `lookup`/`join`). It works after `filter`/`sort`/`limit`: the
  node carries dictionary codes plus needle ranks, not decoded values. Needle
  strings resolve against the column's own dictionary with exact Unicode
  equality (no case folding, no normalization): small dictionaries use a
  direct value->rank map, large ones a sorted index with binary search whose
  index is cached per dictionary object (the cache dies with the dictionary).

### Absent, on purpose

`replace`, `fill_null`, and the `window` verb itself (the v0 form is
`Expr.rolling`, documented above). Each is documented with its reason in
[KNOWN_LIMITATIONS.md](../KNOWN_LIMITATIONS.md) and summarised in the README.

---

## Layer 2 — the package boundary

### `Series`

`nf.from_numpy(...)` returns a `Series`: one named buffer plus an optional
validity sidecar. Methods: `backend`, `compare`, `cumsum`, `dtype`, `filter`,
`name`, `reduce`, `returns`, `rolling_mean`, `schema`, `shift`, `sort`,
`to_arrow`, `to_masked`, `to_numpy`, `to_numpy_view`, `to_pandas`, `unique`,
`validity`. `to_numpy_view()` is zero-copy but only for a column that owns
its buffer at offset 0; an NFS-backed column is a window into a page buffer
and refuses by name - use `to_numpy()` (a copy) there.

### `Table`

`nf.Table(kernel, {name: series})`, or the result of `compile()`. Methods:
`column(name)`, `names`, `ncols`, `to_arrow`, `to_numpy`, `to_pandas`, `query()`.

**`to_numpy()` on NULL: object array for nullable int/bool (fixed 2026-12-10).**

```
column [1, None, 3] as pandas Int64:

  to_numpy()   -> [1, None, 3]     <- object array for nullable int/bool
  to_pandas()  -> [1, <NA>, 3]      <- correct
```

`Series.to_numpy()` restores float invalid rows as `NaN`; nullable int/bool
columns return an object array with `None` (owner contract 2026-12-10).
`to_pandas()` remains the oracle for NULL placement.

### Disclosure functions

Three functions exist so that nothing about the runtime has to be guessed:

```python
>>> nf.native_info()
{'disabled': False, 'dll': '...\\numfast\\_native\\numfast_native.dll', 'dll_exists': True}

>>> caps = nf.app().capabilities()
>>> caps["op_count"], caps["gpu_op_count"], caps["cpu_only_op_count"]
(41, 15, 26)

>>> nf.gpu_capabilities()["ops"]          # the 15
['series', 'pack_keys', 'compare', 'mask', 'filter', 'gather', 'reduce',
 'groupby', 'groupby_multi', 'sort', 'slice', 'shift', 'map', 'cumsum',
 'rng_fill_i32']
```

`native_info()` is the honest answer to "is the native path live here?". On Linux
and macOS it reports `{'disabled': False, 'dll': None, 'dll_exists': False}` —
the native directory is absent, not broken.

`capabilities()["gpu_ops"]` and `["cpu_only_ops"]` name the split. Asking for
`backend='gpu'` on a graph that uses a CPU-only operation raises and names the
operation; there is no silent fallback. `backend='auto'` resolves to the CPU
unless a measured calibration reports a strictly lower GPU host cost.

### pack_keys modes (kernel-level)

`pack_keys` is a kernel-level IR operation (not in the consumer facade). It packs
integer code columns into a single key for `groupby` / `groupby_multi`. Two modes:

- **`mode='pack'`** — bit-pack: `k1 << 32 | k2` (int64). **CPU only.** There is
  no GPU implementation. Requesting `backend='gpu'` with `mode='pack'` raises
  `RuntimeError: backend='gpu' ineligible: ... op:pack_keys(mode=pack)` (eligibility
  gate) and never silently substitutes another algorithm. `backend='auto'` routes
  `mode='pack'` to the CPU regardless of calibration. Use `backend='cpu'` to keep
  pack semantics.
- **`mode='radix'`** — mixed-radix encoding: `k1 * m2 + k2` (int32). Supported on
  **both CPU and GPU** with verified equivalence on the tested fixtures (Vulkan and
  D3D12, RTX 2060). GPU uses the `pack_i32` kernel.

`mode='pack'` and `mode='radix'` are **not** interchangeable: they produce
different values for the same input. Choose `mode='radix'` only when radix coding is
actually intended; choose `mode='pack'` only when bit-packing is required (CPU).

Result types: `mode='pack'` -> int64; `mode='radix'` -> int32.

Limitations: equivalence verified on deterministic fixtures (seed 42, small N).
Large-scale and stress coverage is not claimed.

---

### The AI-facing workflow (S26): `agent_workflow`, `agent_ops`, the CLI

One JSON protocol over the whole AI-to-execution path. `nf.agent_ops()` is the
machine-readable registry (13 operations, each with a formal input/output
JSON schema, its side effects and its handler); `nf.agent_workflow(op,
payload)` dispatches one operation and always returns a JSON-safe dict.
These two names are the documented S26 interface; they are additive to
`numfast.__all__` and are not entries of the 57-name v0 consumer registry.

```python
>>> reg = nf.agent_ops()
>>> reg["count"], reg["protocol_version"]
(13, 's26-agent-protocol-v1')
>>> sorted(reg["operations"])[:4]
['build_plan', 'compare_variants', 'design_schema', 'discover']
>>> nf.agent_workflow("not_an_op", {})["code"]
'UNKNOWN_OPERATION'
```

The JSON CLI is the same dispatch, with no second logic:

```
python -m numfast.agent_workflow_cli ops
python -m numfast.agent_workflow_cli schema execute
python -m numfast.agent_workflow_cli call discover --input payload.json
python -m numfast.agent_workflow_cli call execute --input spec.json --allowed-root C:/data
```

`--allowed-root` (repeatable) is the caller's path policy; roots inside the
specification are a request, and both are enforced. The input size is bounded
before it is parsed, and duplicate JSON keys or NaN/Infinity are refused.

Every operation's output JSON Schema is a `oneOf` of two disjoint forms: the
success object with the operation's fields, or a refusal with
`status == "refused"`, a named `code` and diagnostics (`message`/`details`
where applicable, plus operation-specific fields such as `errors`, `known`,
`stages`, `found`, `validation` or `ok`). A refusal does not carry the
operation's success payload — in particular a refused `prepare` has no
`execution`. Check `out.get("status") == "refused"` before reading any
success field; `nf.agent_ops()` and `aw_protocol_output_schema(op)` carry
this contract.

**The Task Specification** (`numfast-task-spec-v1`) is the one document an
agent fills in: source identity (`path` + `sha256`), Data Profile id, logical
schema id + fields, Ingest Plan id, dataset path + content id (`dataset_id` =
SHA-256 of the NFS file) + rows, the operations with their contracts, the
compute/semantics policies, the validation requirements and the security
bounds. `nf.agent_workflow("validate", {"artifact": spec, "kind": "task"})`
checks it; a spec whose digest does not match its body is refused by name.

**Identity is checked, not assumed.** At execution the specification's
references are compared with the provenance recorded in the NFS file when it
was prepared (source hash, profile id, schema id, plan id, contract registry)
and with the bytes actually loaded (file SHA-256, row count, decoded columns
and dtypes). A changed source, stale profile, foreign plan or swapped dataset
is a named refusal BEFORE computation and BEFORE any output write.

**The Execution Evidence Report** (`execution-evidence-v1`) records task and
spec identity, every artifact id, the operation contracts, the execution
graph, the chosen AND observed backend (read from the executor/result, never
preset), cost with basis labels, cache decisions, stages, timings, memory,
output schema and checksum, and the validation levels that really ran
(structural / contract / differential / property). A formal proof is never
claimed. `nf.agent_workflow("report", {"path": <json>})` reads one back and
states what it confirms.

Security is bounded, not a sandbox: size/depth/width/node/string limits,
operation and graph-edge caps, parameter and expected-result caps, a memory
budget, an operation allowlist and a path policy. The remaining trusted
boundaries are the Python process and its modules, the OS identity, the
caller's root policy, the readers, and the source bytes themselves --
`nf.agent_ops()["trust_boundaries"]` states them.

MCP status: what exists is an **MCP-compatible tool manifest generator**
(`benchmarks/s26_ai_execution/schemas/mcp_tools.json`, generated from the same
registry by `nf.get_kernel().alias["aw_mcp_tools"]()`). There is no MCP
protocol server or adapter endpoint in this package, and none is claimed.

---

### `join`

```python
r = nf.join(left_keys, left_values, right_keys, right_values, how="inner")
r = nf.join([lk0, lk1], left_values, [rk0, rk1], right_values, how="outer")
```

Equi-join on one key column or a composite key. `how` is one of `inner`,
`left`, `right`, `outer`, `semi`, `anti`.

Keys are a NumFast `Series`, or a list of them for a composite key (one
list per side). Key lanes: `int32`, `int64`, `bool`, `text`, `timestamp`;
both sides of ONE key column share one lane (TEXT joins TEXT only), while a
composite key mixes lanes freely. Anything else refuses with a fix
(`float` has no join-key semantics). Payloads (`left_values`/`right_values`)
stay one `int32` Series per side (`int64` payloads raise `ValueError` by
design).

Matching: a row matches when every key component is equal AND valid on
both rows. A row with any NULL key component never matches anything (SQL
semantics - pandas' NaN-matches-NaN is deliberately NOT followed). Build
keys need not be unique any more: a many-to-many join emits one output row
per matching build row, with the build's original order inside a key.

Row order: `inner`/`left` keep probe order; `right` keeps build order;
`outer` is the `left` rows in probe order followed by the build-only rows
in build order; `semi`/`anti` keep probe order. `semi`/`anti` return the
probe rows that have (semi) or lack (anti) a match, once each.

The result is `{"keys", "left", "right", "valid", "backend", "ms"}`:
`keys` is a `Series` for one key column and a list of `Series` for a
composite key (the coalesced key: the probe key where the probe row is
present, the build key on build-only rows of `right`/`outer`);
`left`/`right` are the int32 payloads, zeroed where that side is absent;
`valid` (left/right/outer) is True where both sides are present. `semi`
and `anti` return `{"keys", "left", "backend", "ms"}` only. `backend` is
the engine that ran and `ms` the per-stage milliseconds.

The historical one-key `int32`/`int64` `inner`/`left` call keeps its exact
0.2.x behaviour (including the refusal-free fast path, the raw probe key
output without a validity sidecar, and `backend` from the Join Extension).
Every other shape runs the general lane (shared key ids, range expansion):
the same pipeline in Python, Node and the Browser.

Stable within 0.2.x; the `join_*` kernel aliases stay unstable Layer 3.

---

## Layer 3 — kernel-level names (unstable)

These are in `numfast.__all__`, are not part of the 57-name registry, and may
change shape between releases. They work on a single `Series`.

```python
s = nf.from_numpy(np.array([3, 1, 4, 1, 5], dtype=np.int32), name="v")

nf.to_numpy(s).tolist()                  # [3, 1, 4, 1, 5]
nf.to_numpy(nf.cumsum(s)).tolist()        # [3, 4, 8, 9, 14]
nf.to_numpy(nf.shift(s, 1)).tolist()      # [None, 3, 1, 4, 1] - NULL, not 0

u = nf.unique(s)                         # -> dict
u["ng"]                                   # 4
list(nf.to_numpy(u["uniq"]))              # [1, 3, 4, 5]
u["inv"].dtype                            # 'int64', -1 for NULL rows
```

`unique` returns `{"uniq", "inv", "ng"}`: `uniq` ascending in the input dtype,
`inv` int64 codes with `-1` for NULL rows (`uniq[inv] == keys` on every valid
row), and `ng` the distinct valid count.

`lookup(build, probe)` accepts `int32` or `int64` keys, both sides sharing ONE
width: positions index the sorted-unique build order (`-1` on a miss), `hit`
is the match mask and `k` the distinct valid build count. The key width is
preserved end to end; an int64 key above 2^31 never narrows.

`nf.lookup(build, probe)`, `nf.map_round(series, ndigits)`, `nf.rolling_mean(s,
window)`, `nf.returns(s)` and the `nf.rng_*` family (`rng_seed`, `rng_fill_f64`,
`rng_fill_i32`, `rng_permutation`, `rng_sample`, `rng_compat`) are in the same
layer. Every RNG entry point takes an explicit `seed`, and the same seed with
the same stream and offset reproduces the same values. `map_round` refuses a
TEXT column by name (dictionary codes are ranks, not numbers).

### `fused`

```python
s = nf.from_numpy(prices_f32, name="v")
out = nf.fused(s, [
    {"name": "sma20", "op": "sma",   "params": {"w": 20}},
    {"name": "rsi14", "op": "rsi",   "params": {"w": 14}},
    {"name": "up",    "op": "above_sma", "params": {"w": 20}},
    {"name": "sig",   "op": "cond_and",  "params": {"a": "up", "b": "up"}},
])
out["sma20"]        # -> Series, float32
out["up"]           # -> Series, int32 (a mask)
out["dispatches"]   # -> 1
```

**The one-dispatch path.** Every op in the list is compiled into a **single**
WGSL shader and evaluated by **one** dispatch, instead of K separate ones.
Returns `{name: Series, ..., "dispatches": int}` — one `Series` per declared
output, in declaration order, plus the dispatch count of the run (`1`, or `0`
for an empty input). Every output carries `backend="gpu"`: `fused` uses the
shared process-wide wgpu device owned by the GPU driver (it does not create
its own) and always executes on it, so there is no CPU path to fall back to.

**Contract.**

* **Bit-exact against separate dispatches.** `fused[K]` equals `separate[K × 1]`
  **bit for bit** for every op — not within tolerance. Each output's body is
  emitted from the same template either way, so a tolerance comparison would
  hide the property being claimed. Pinned from the public path in
  `tests/fast/test_fused_public_api.py`.
* **float32 only, rank-1 only, one input series.** No silent casts.
* **The op set is 20; a single dispatch is separately budgeted** at ≤ 7 int
  params (windows / lags / ddofs) and ≤ 8 float params. The 20-op set asks for
  15 int params, so it does **not** fit in one dispatch and is refused by the
  budget. Use two `nf.fused` calls; each is one dispatch and each is bit-exact
  against the other.
* **N ≤ 16 776 960** rows (one dispatch dimension `x`). Over that is refused.
* **NaN is a value, not a missingness.** It propagates through every op exactly
  as the oracle propagates it.
* **`cond_and` is the only cross-output dependency** and it must name earlier
  `above_sma` / `rsi_lt` / `rsi_gt` / `cond_and` masks.
* **A `Series` carrying a validity sidecar is refused.** `fused` has no
  validity channel and its outputs carry none, so an invalid row would come
  back as a number the caller reads as real. The fix is to pass the
  materialised **array** — `nf.fused(nf.to_numpy(s), outputs)` — which restores
  each invalid row as `NaN`. Re-ingesting it does not work.

### What `fused` does NOT do

Each of these raises a `ValueError` naming the value, the cause and a `Fix:`.
None of them falls back silently. Pinned from the public path in
`tests/fast/test_fused_public_api.py`.

| Not fused | Why |
|---|---|
| **EMA and any recursive filter** | `y[i]` needs `y[i-1]` — a cross-thread sequential dependency no one thread per row can carry. |
| **groupby / groupby_multi** | Per-key atomic domains sized by `M`, not `N`: different key spaces need a different dispatch shape. |
| **sort** | Global order; multi-pass bitonic, not one pass over `N`. |
| **join / lookup** | Hash tables and probe order; a different dispatch shape. |
| **scalar reductions to `M = 1`** | Tree plus host merge needs a second dispatch shape. |
| **cross-output chaining of f32 ops** | A consumer would read *another row* of the producer's storage, and one thread per row with no barrier reads rows a neighbouring thread has not written yet. **Refused by name, before any WGSL is emitted** — so no dispatch happens and there is nothing to be stale. Compose with two `nf.fused` calls instead: one dispatch each, bit-exact against each other. |
| **multi-input graphs** | One input in v1. A key naming a second series is refused as an unconsumed param key, not dropped. |
| **non-float32 input** | float64 would round every value; int/bool have no float window semantics; text holds dictionary *codes*, which are ranks, not values. |
| **unconsumed param keys** | A key no op consumes is refused by name. Dropping it silently is what used to re-root a body to the input and return plausible wrong values. |

---

## The guards

"This refuses rather than lies" is a property of this engine, and these are the
refusals you can rely on. Each is pinned by a named test.

| Situation | Behaviour |
|---|---|
| `group` on a key column containing NULL | `ValueError`, names the column and the NULL count, and says to filter first. A NULL group is *absent*, not wrong. |
| `group` with more than one measure column | **In released 0.2.1** this raises `ValueError`, naming the offending keys. One measure column per call. **In this tree it works**, and the multi-measure lowering is unreleased — see the note below. |
| arithmetic on a TEXT column, all six operators | `ValueError` **before any node is emitted**. The DAG holds a `dictionary_encode` code vector and codes are ranks, not values. |
| ordering a TEXT column (`< <= > >=`) | `ValueError` at `filter`: it needs a collation the engine does not define. |
| array exponent (`col ** col`) | `ValueError`: `pow` is scalar-exponent only. |
| an out-of-`int32` value in an `int32` column | `ValueError` rather than wrap-around. |
| a BIGINT key or literal above 2³¹ | promotes to `int64` and computes exactly (S14); never silently narrowed. |
| `backend='gpu'` on a CPU-only operation | `RuntimeError` naming `op:<name>`. |
| a fused GPU indicator plan with a parameter key no operation consumes | `ValueError` naming the output, the key, the op, and that op's accepted keys. |
| `nf.fused` on a `Series` that carries a validity sidecar | `ValueError` naming the invalid row count. `fused` has no validity channel; an invalid row would come back as a number the caller reads as real. Fix: pass the materialised array, `nf.to_numpy(s)`. |

**`group` keeps every key group, whatever the measures contain.** The group
set is decided by the grouping keys alone, with one measure exactly as with
several (owner contract 2026-12-15): a key whose rows are all NULL for a
measure still appears, and that measure reports `sum=0`, `count=0`,
`mean=NaN`, `min/max=NaN` there. `count` can be 0 in a row that exists. See
[KNOWN_LIMITATIONS.md §8](../KNOWN_LIMITATIONS.md).

### The group contract, stated so you do not have to guess it

Everything below was executed against this tree.

**The aggregates are exactly `sum`, `count`, `mean`, `min`, `max`, plus
`nunique`.** `mean` is in the registry — check `plan.GROUPBY_OPS` before
concluding an aggregate is missing. All of these spellings work:

```python
group("k", {"v": "mean"})             # -> ['k', 'v.mean']
group("k", {"v": ("mean", "sum")})    # -> ['k', 'v.mean', 'v.sum']
group("k", {"v": ["mean"]})           # -> ['k', 'v.mean']
group("k", {"v": ("nunique", "sum")}) # -> ['k', 'v.nunique', 'v.sum']
```

`"avg"` and `"average"` are not spellings of anything and refuse loudly:

```
ValueError: group: unknown aggregate 'avg' for 'v'.
Fix: use one of sum/count/mean/min/max/nunique.
```

`nunique` needs an integer column; over a float column it raises rather than
guessing. A group that exists but has no valid value for the column answers 0
(never a missing row), the same in every runtime.

**`group` takes ONE key column, or a list of key columns (composite).**
`group("k", ...)` and `group(["k"], ...)` are the single-key spellings.
`group(["id1", "id2"], ...)` groups by the tuple of keys (v1: integer or
text keys, `sum`/`count`/`mean` aggregates only — `min`/`max`/`nunique` on
composite keys raise; float keys raise; rows with a NULL in any key are
refused). Output rows are lex-sorted by the key tuple. Alternatively
**pack the key yourself** into one derived column:

```python
t.query()
 .derive("ck", app.c("id1") * 1000003 + app.c("id2"))
 .group("ck", {"v": ("sum", "count")})
```

Pick a multiplier larger than the maximum value of the right-hand key. The rule
is *one key column*, not *one integer key*: a text key works too, and comes back
as decoded strings rather than codes.

**`from_pandas` is a module-level function.** `nf.from_pandas(frame)`. There is
no `Table.from_pandas` — `nf.Table` has `column`, `names`, `ncols`, `query`,
`schema`, `to_arrow`, `to_numpy`, `to_pandas`, and nothing else.

**`jobs()` and `explain()` cannot be used to count traversals.** `group()`
returns a *new* chain built from the materialised result, so the chain you get
back reports `jobs() == []` and `explain()` prints `GRAPH nodes=0`. That is true
before and after `compile()`, and it is true even though the group-by itself
ran. To count how many times a group-by traversed, wrap
`kernel.alias["ir_groupby_multi"]` and count calls — and see the agent
reference for why `sys.modules` is the wrong place to look.