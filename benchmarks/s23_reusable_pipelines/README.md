# S23 - Reusable compute pipelines & large time series

The persistent dataset cache (S22) removed the import and preparation cost of a
source. S23 reuses the expensive *compute* above it: a window, an EWM, a sort or
a grouped aggregate is computed once and later runs read its result instead of
recomputing it -- across processes, across restarts and across appends -- and a
long time-series chain can run in blocks with bounded memory and exact window
boundaries.

Nothing here is a second engine: the cache is the NfsCache lifecycle with an
NFS v1 payload, the pipeline is the existing `Chain` and IR, and blocked
execution re-runs the same IR per block.

## What was built

| piece | where |
|---|---|
| stage identity (Merkle over the IR DAG), key rules, determinism registry, reuse planner, compute-cache entries | `src/Semantic/StageCache/` (Extension) |
| Chain integration: `materialize`, `using_cache`, `compile(cache=...)`, `compile(block_rows=...)`, `cache_report`, `cache_explain`, `stage_dependencies`, `block_report` | `src/Semantic/TableExpr/_lib/chain.py` |
| blocked execution with halo propagation, EWM state carry, reduce merging, per-block caching | `src/Semantic/StageCache/_lib/blocks.py` |
| tests | `tests/fast/test_stage_cache.py`, `tests/fast/test_time_series_s23.py` |
| this suite | `benchmarks/s23_reusable_pipelines/` |

## The stack: which layer removes what

    layer                         removes                         measured in
    --------------------------------------------------------------------------
    import (CSV/Parquet/Arrow)     parse + convert                  W1 csv_plain
    prepared NFS (S21)            import; lazy pages              W1 nfs_prepared
    persistent dataset cache (S22) import + identity check         (not used in W1)
    persistent compute cache (S23) window/EWM/sort compute         W1/W2/W3/W4
    blocked execution (S23)       peak RAM, per-block laziness     W2 blocked

The OS file cache is warm in every measurement below (the files were just
written) and no row claims a cold disk read. What differs between cases is the
work above it. Every timed case runs in a fresh process; each artifact records
its peak RSS, NFS page counters and cache hit/miss counts.

## The persistent compute cache

### A stage is an IR node

A `Chain` is a lazy list of IR nodes (`jobs[]`), one per column computation.
Any node with a deterministic, single-buffer result is a candidate stage. The
result saved is the engine's own buffer: values plus the validity sidecar.

### Identity: a Merkle key over the DAG

    node_key = SHA-256("stage-identity-v2", op,
                       node_key(input_1) ... node_key(input_n),
                       canonical[(param_name, param_identity(value)) ...])

* scalars are exact values (floats by bit pattern);
* arrays are dtype + shape + raw bytes (object arrays element-wise);
* long sequences/maps are digested element-wise; a map key is identified by
  type and value (int 1 and str "1" differ), never by `str(key)`;
* an opaque carrier (e.g. a native dictionary body) has **no** identity, so the
  node and everything downstream of it is refused with a named reason.

The output name is not part of the identity. A changed byte upstream, a changed
parameter or a changed input changes the key of every dependent node -- that is
the whole invalidation model: a stale entry is *unreachable*, not deleted.

### The key: what authorises reuse

Identity alone is not enough. The entry key adds the semantic contract and its
version, the logical dtype, the NULL/precision statement, determinism settings
(CPU, IEEE nearest-even, thread-order policy, no process state), the NFS format
identity, and the NumFast/StageCache logic versions. Path, mtime, machine and
process are provenance only. An entry written under any other contract, dtype or
format version cannot be served.

### Registry: what may be cached

A whitelist with a reason for every exclusion
(`kernel.alias["stage_registry"]()`):

* cacheable: `rolling_sum`, `rolling_agg`, `expanding_agg`, `ewm_agg`, `shift`,
  `cumsum`, `sort`, `gather`, `filter`, `slice`, `pack_keys`, `encode_pattern`,
  `reduce`, `unique*`, `count_distinct`, `isin`, `is_null`, `lookup`, `map`,
  `compare`, `mask`, `where`, `cast`, `map_round`, `datetime_extract`;
* excluded by name: `series` (a leaf would duplicate its input), `groupby`
  (multi-buffer), every `text_*` (TEXT result has a dictionary sidecar), every
  `rng_*` (a cached draw hides the seed), and anything not listed.

### Lifecycle: the existing one

Lookup is read-only on a miss. A hit opens the NFS payload, reads only the
`values` column and re-verifies the stored logical dtype; a wrong type or an
unreadable payload is a miss with a reason. A miss executes, then publishes:
NFS payload first, manifest last, under the entry's OS lock -- an interrupted
write is never valid, and concurrent identical pipelines converge on one entry
(tested with four processes). Eviction, markers and cleanup are NfsCache's;
`nf.cache_info` lists both dataset and compute entries with their
`key_fields` (`kind` = `compute-stage` for a stage entry).

### Policies and pruning

`off`, `read` (reuse only), `explicit` (only `materialize()`), `auto` (explicit
plus heavy ops above a row threshold and a minimum result size), `all`
(experiments). The default is conservative: nothing is cached just because it
could be.

The planner walks the DAG backwards from every root. On a hit the walk stops, so
the stage's producers are no longer needed, and only jobs that a hit makes *dead*
are dropped. A hit node is re-emitted as a source node in its own position, so
kept consumers still find their input. Jobs that are not reachable from the
roots but are read through a side channel (a reduce scalar, a group carry) are
kept -- reachability alone would silently delete them.

### Diagnostics

`cache_report()` / `cache_explain()` name, per stage, the state (`hit`, `miss`,
`written`, `reused-concurrent`, `skipped-cheap`, `not-cached`), the reason for
every non-hit, the key prefix, dtype, rows, bytes read/written and the time split
into identity / lookup / read / execute / write.

## Blocked execution (large time series)

`compile(block_rows=...)` executes a row-aligned chain in blocks:

* **Halo, not independent blocks.** The halo is propagated backwards over the
  DAG as a fixed point: rolling(W) needs W-1 rows, shift(n) needs n, and
  compositions add along the path (rolling(10) then rolling(5) needs 13). Only
  the block interior is kept.
* **EWM state carry.** The previous block's last EWM value is prepended as one
  observation row plus as many invalid rows as there were trailing missing
  observations; the kernel's own recurrence then continues exactly and the
  prefix is trimmed. Exact for `adjust=False` (bit-identical to the full run,
  tested with dense NaNs). `adjust=True` cannot be carried this way (its
  normalisation is history-dependent) and is refused by name.
* **Mergeable reduces.** `count` and `min`/`max` merge exactly on any lane
  (NaN partials from all-missing blocks are skipped, min/max follow the IEEE
  zero rule); `sum` merges only on a provably integer lane -- a float sum is
  refused by name because block partials re-associate and the last bit can
  differ; mean/var/std/median are refused.
* **Refused by name:** `filter`/`sort`/`gather`/`slice`/`group` (row-space
  changes), `expanding` (prefix-dependent), partitioned windows (partition-aware
  halo is unbounded in row distance), `cumsum`, non-mergeable reduces, a
  float-lane `sum` and a source the slicer cannot slice (only a 1-D numpy
  values array of the chain's length).
* Every supported case is asserted **bit-identical** to the full-array result;
  for `reduce` that claim is exactly the merge rules above, not a blanket one.
* `compile(block_rows=..., on_block=cb)` streams each trimmed block to `cb`
  as it completes (early results; compile returns None and nothing is
  accumulated).

## Incremental (append) updates

Each block is a normal execution with its own content identity, so the per-block
stage cache *is* the incremental mechanism. What stays valid is per-op, not a
blanket promise:

| change | stateless ops (row-local, window, shift) | ewm(adjust=False) | reduce |
|---|---|---|---|
| append rows | every complete earlier block | every earlier block (state unchanged) | every earlier partial |
| value changed in block k | block k, plus block k+1 while the row is in its halo; later slices are identical and hit | block k and every later block (state changed; EWM memory is unbounded) | block k partial; the merged scalar changes |
| parameter changed | only the stages that read it | same | same |
| source dtype/schema changed | the source and every dependent stage; independent columns still hit | same | same |
| tz changed | tz-aware is refused at ingest (naive-UTC engine); another zone's wall clock is a different timestamp value -> miss | same | same |
| contract / version changed | every entry (it is in the key) | every entry | every entry |
| block size changed | every block (slices differ) | every block | every block |

Published snapshots are never mutated; an append is a new Table.

The measured limit is the **write cost**: one entry per cached stage per block,
each with its own fsync. Incremental block caching pays only when per-block
compute exceeds it; W3 measures where that line is, and at its sizes
(1M-1.4M rows, block 262144) it is not crossed.

## Workloads

Environment: Windows 11, AMD64 40 logical cores, 137 GB RAM, Python 3.14.6.
Seed 42 everywhere; each workload pins its generated input by SHA-256 (recorded
in the artifact) and its repeat counts. Medians over the repeats named per
table; `warm` excludes the first run of a case.

### W1 -- Large time series, repeated analytics (1M rows, N=20)

Chain: filter by time -> sort -> rolling mean(50) -> rolling stddev(100) ->
rolling max(100) -> ewm(adjust=True) -> rolling sum(50) -> shift(10) ->
`dt_extract(day)` -> group by day. The window stages are materialized.

| case | work ms | warm ms | RSS MB | source ms | compile ms | group ms | N* vs CSV | N* vs NFS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| csv_plain | 3226.6 | 3229.3 | 542.4 | 2129.8 | 533.2 | 578.2 | -- | -- |
| nfs_prepared | 1517.0 | 1508.1 | 533.7 | 386.7 | 548.1 | 571.9 | 1 | -- |
| nfs_compute_cache | 1327.6 | 1327.5 | 531.8 | 396.1 | 498.9 | 433.5 | 1 | 8 |
| nfs_compute_verify | 1322.4 | 1318.6 | 531.7 | 400.0 | 484.9 | 406.1 | 1 | 8 |

Reading it: prepared NFS removes the 2.1 s import (2.1x end to end). The compute
cache removes 190 ms more (12.5%) -- the window stages plus the ones the grouped
aggregate re-reads -- and pays for it with one build run: the artifact records
`break_even_vs_nfs = 8` against plain NFS under the helper's conservative
`ceil(first/save)` convention (spelled out in the W2 note). `verify="payload"`
(re-hash every reused payload) costs nothing measurable here at 1M rows.

### W2 -- Rolling/EWM pipeline (1M rows, N=20)

Five dependent window stages on one source: rolling mean(20), rolling sum(100),
rolling stddev(50), ewm(adjust=False), shift(10). All five answer the same
digest in every case; `param_changed` changes the r100 window to 101 and is the
one case whose answer must differ (and does).

| case | work ms (N=20) | warm ms | RSS MB | verdict | what the run did |
|---|---:|---:|---:|---|---|
| full | 237.8 | 238.7 | 377.9 | baseline | no cache, whole array |
| cached | 136.2 | 136.0 | 377.8 | WIN 1.75x | run 1 = 587 ms (build); 4 stages reused, 4 jobs pruned; N* = 5 total runs |
| param_changed | 133.1 | 132.8 | 378.1 | WIN 1.79x (different answer) | run 1 after the change: 3 hits, exactly 1 miss (r100, window 101) |
| blocked | 237.2 | 236.7 | 387.2 | neutral (RSS 387 vs 378) | 31 blocks, halo 99, no cache |
| blocked_cached | 659.2 | 658.6 | 386.7 | **LOSS 2.8x slower** | run 1 = 5272 ms; 124 block-stage hits per warm run |

Reading it: whole-stage reuse is the strongest result of the suite -- 1.75x on
warm runs and the answer is unchanged. `N*` is the total run count, build run
included, at which the cached path first costs no more than the full one:

    N* = 1 + ceil((build - full) / (full - cached))
       = 1 + ceil((586.9 - 237.8) / (237.8 - 136.25))
       = 1 + ceil(349.1 / 101.55) = 5        (4 reuses after the build)

The three inputs are the w2 artifact's own values:
`build = cases.cached.runs[0].work_ms = 586.9` (that run also returns the
answer and writes 32 386 654 bytes of entries),
`full = cases.full.work_ms_median["20"] = 237.8` and
`cached = cases.cached.work_ms_median["20"] = 136.25` (the table rounds it to
136.2, hence 101.6 and the same 5). Charging the whole build run as if it were
extra -- `1 + ceil(build / (full - cached)) = 7` -- is a conservative upper
bound, not the break-even: it compares build plus k cached runs against k full
runs, one more cached run than the exact N-runs-vs-N-runs comparison. The
"8-10 repeats" figure is not W2's; it is W1's, where the artifact records
`break_even_vs_nfs = 8 = ceil(1821.7 / (1517.0 - 1283.3))` (its helper charges
the whole first run against the saving at the minimum medians) and the N=20
medians (190 ms/run saved) give 10 under the same convention. W1's
artifact-backed value is 8, W2's is 5.

A parameter change touches exactly one stage (the other four stay hits: the
Merkle identity of their inputs did not change). Blocked execution is
time-neutral and, when all outputs are kept, not a memory win either (387 vs
378 MB): bounded memory needs a consumer that drops each block
(`compile(on_block=...)` or W4 of S22 for streaming). The per-block stage
cache is a substantial LOSS, not a win: 659.2 ms warm against 237.8 ms for
plain recomputation (2.8x slower), because every block pays a plan and the
entries are fsync-bound. It is the incremental case (W3), not repeats, where
per-block entries make sense -- and W3 shows they do not pay off there either
at the measured sizes.

Provenance: the `blocked`/`blocked_cached` rows were measured while the block
executor's final two validation edits landed (a scalar representability check
in the EWM carry and the all-True sidecar decision). Neither touches the
executed math; the whole-array rows do not use the block executor at all.

### W3 -- Incremental append (1M base + 2 x 200k, block 262144)

One expensive stage is materialized (`sd500`) and the chain is executed block by
block with the per-block cache. `full` is a fresh whole-array rebuild of the same
prefix.

| rows | full ms | incremental ms | blocks | blocks recomputed | rows recomputed | blocks reused |
|---:|---:|---:|---:|---:|---:|---:|
| 1000000 | 259.2 | 463.3 | 4 | 4 | 1000000 | 0 |
| 1200000 | 314.2 | 337.1 | 5 | 2 | 413568 | 3 |
| 1400000 | 359.9 | 358.5 | 6 | 2 | 351424 | 4 |

Classification: **boundary correctness proven; NOT a speedup.** Every
incremental answer is bit-identical to the full rebuild
(`incremental_equals_full: true`), and after the first step only 2 of 5 (1.2M)
and 2 of 6 (1.4M) blocks are recomputed (351 424 of 1 400 000 rows, 25.1%, at
the last step). The time does not improve: 463.3 vs 259.2 ms at 1M, 337.1 vs
314.2 at 1.2M, 358.5 vs 359.9 at 1.4M -- slower or equal at every measured
size. Cumulative: full 933.3 ms, incremental 1158.9 ms (-24.2%), dominated by
the first build; excluding the first step 674.1 vs 695.6 ms (3.2% slower). At
this chain and block size the fsync-bound writes cost at least as much as the
recomputed blocks save.

### W4 -- Shared dataset, multiple queries (1M rows, 6 queries, median of 3)

Five window queries on different columns plus two grouped aggregates, over one
table.

| case | work ms | ingest ms | RSS MB | speedup |
|---|---:|---:|---:|---:|
| separate (re-ingest per query) | 520.2 | 93.7 | 313.8 | 1.00 |
| shared (one Table) | 434.2 | 16.2 | 315.6 | 1.20 |
| shared_cached | 506.7 | 16.7 | 315.8 | 1.03 |

Sharing the Table is the win (the ingest -- dictionary, validity, column copies
-- is paid once: 94 -> 16 ms). The stage cache is a wash here (+/- one query):
the six queries share almost no stages, and each query pays a plan; Q4 gains
(119 -> 57 ms) while Q1/Q5 pay for planning their grouped aggregate. When
queries *do* share a stage the reuse is real (W2's grouped aggregate reading an
already-materialized window is the unit-tested case), but a multi-query mix
like this one is not where it pays. The first shared_cached run costs 1174 ms
against 434 ms shared: that is the entries' build, and it is not paid back here.

## What pays off, what is neutral, what loses

**Proven practical benefit**

* prepared NFS over re-import (W1: 2.1x end to end, 5.5x on the source stage);
* whole-stage reuse for repeated analytics: W2 warm runs (see the W2 table) and
  W1 (190 ms/run; the artifact's break-even against NFS is 8, formula in the
  W2 note);
* sharing one Table across queries (W4: 1.20x; the ingest is paid once);
* blocked execution for bounded intermediates: identical answers with the
  working set bounded by `block_rows`, not by the series length (peak RSS is
  only lower for a consumer that drops blocks -- keeping every output measured
  387 vs 378 MB in W2).

**Neutral**

* `verify="payload"` at 1M rows (re-hashing a reused payload is cheap next to
  the compute it replaces).

**Where the cache loses to recomputation**

* the first run of any cached pipeline (it always writes): W2's build run is
  587 ms against 237 ms of compute, W3's 1M build step is 204 ms more than the
  rebuild;
* sub-second window chains below the auto thresholds -- a `min_rows`/`min_bytes`
  gate keeps them out;
* per-block stage caching for repeats of the same query: W2 blocked_cached is
  659 ms warm against 237 ms without the cache;
* append-incremental block caching: the boundary is exact and every answer
  equals the rebuild, but it is slower or equal at every measured size (W3:
  463.3 vs 259.2, 337.1 vs 314.2, 358.5 vs 359.9 ms) -- a correctness result,
  not a speedup;
* `ewm(adjust=True)`, `expanding`, partitioned windows and row-space-changing
  chains cannot be blocked at all (refused by name).

## Correctness evidence

`tests/fast/test_stage_cache.py` (28 tests) and
`tests/fast/test_time_series_s23.py` (26 tests):

* cache: content identity (out names irrelevant, one changed byte changes it,
  validity is covered), key fields (contract/dtype/versions), the exclusion
  registry, opaque params refused downstream, reuse actually skips the stage and
  returns the plain result, a reused stage feeding a downstream stage, NULL
  validity carried, changed parameter is a new stage (and the old entry still
  answers), changed source column invalidates only dependents, process restart,
  independent columns do not share entries, four processes converge on one
  entry, an unfinished entry is never valid, a corrupt payload is a miss that
  rebuilds, cache failures never fail the query, `max_bytes`, `max_bytes` after a
  read-only hit run, clear never deletes user NFS, a dry dependency check
  executes nothing, explain states and costs, a seeded property sweep (random
  windows/aggs/alphas/null rates: cached == plain == blocked), source mutation
  never reused, `policy="read"` never writes, `read=False/write=True` executes and
  publishes, `verify="payload"` hits, group reuses its upstream window, map
  key identity is typed (int 1 != str "1");
* time series: a 60k-row irregular/gappy/duplicated/shuffled series with NaNs
  and NULLs against a pandas oracle, window boundary and `min_periods`, the
  NULL/NaN rules (rolling vs ewm), the `ewm(adjust=False)` contract
  recurrence, repeated timestamps (row order, stable sort), time filter + sort
  + group + aggregate, microsecond precision and the ns refusal, tz-aware
  refusal and the DST wall-clock hazard, missing intervals, run-to-run and
  process-restart stability through NFS, blocked == full at several block
  sizes, dense-NaN boundaries, halo composition, named refusals, reduce
  merging (min/max over an all-NaN first block, all-NULL block, IEEE zeros,
  integer sum/count, float-sum refusal at plan time), a source the slicer
  cannot slice is refused, a blocked+cached run reports per stage, on_block
  streams every block in order, append recomputes only the tail, late data
  invalidates from there, a dtype change invalidates dependents, a tz change
  never reuses.

Full `tests/fast`: 2738 passed, 6 skipped, 0 failed (Windows, Python 3.14.6).
The same 54 S23 tests pass on Linux (WSL2 Ubuntu 24.04, Python 3.12), which
executes the POSIX `flock` branch of the cache that Windows never runs.

## Reproduce

```bash
export PYTHONPATH="C:/App/numfast/numfast/src;C:/App/numfast/app-builder"
PY=python
$PY benchmarks/s23_reusable_pipelines/run_all.py            # W1-W4
$PY benchmarks/s23_reusable_pipelines/check.py --deep        # validate artifacts
$PY benchmarks/s23_reusable_pipelines/w2_rolling_ewm_pipeline.py --repeats 1,2,5,10,20
```

Inputs are generated deterministically (`s23-ticks-v1`, seed 42) under
`$S23_TMP` (default `<system temp>/s23_reusable_pipelines`), pinned by
`ticks.csv.pin.json`; each artifact records the CSV SHA-256 it was measured on.
`manifest.json` holds the environment and the commands.

`check.py` validates the four artifacts and prints `40 checks passed` (18 for
W1, 7 for W2, 7 for W3, 8 for W4). `--deep` adds exactly one more check, the
41st: it re-runs the W2 `full` case in a fresh process and compares its answer
digest with the recorded one. Nothing is skipped in the default run; the 41st
check exists only when `--deep` is given.

## Open items

* LIMIT, not a result: no cold-disk-read measurement exists. The OS file cache
  cannot be dropped without admin tooling, so every table is warm-OS-cache and
  no number is a physically cold read.
* LIMIT, not a result: Node/WASM and browser have no stage-cache
  implementation. The NFS payload is readable by the independent JS reader;
  the cache lifecycle is a filesystem facility with no browser mapping.
* `ewm(adjust=True)`, `expanding`, partitioned windows and row-space-changing
  chains are not blocked; `cumsum` is not blocked.
* Grouped aggregation is not itself a cached stage (multi-buffer result); its
  upstream window stages are reused when `using_cache` precedes `group()`.
* Incremental block caching is fsync-bound: one entry per stage per block. A
  per-block bundle entry would cut writes but coarsen invalidation; not built.
* The compute cache is a Python-side facility; entries are shared by content,
  so another platform can read them exactly (the payload is NFS v1), but no
  cross-platform run of the cache was made in this stage beyond WSL2 tests.
