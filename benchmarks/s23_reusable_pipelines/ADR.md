# ADR - S23 reusable compute pipelines

Status: accepted (implemented in `src/Semantic/StageCache/`)
Context: S21 gave a portable prepared representation (NFS v1), S22 a managed
persistent dataset cache on top of it. The next cost is compute: window
aggregates, EWM, sorts and grouped aggregates are recomputed on every run
even when nothing changed.

## D1. A stage is one IR node, and a pipeline is a Chain

Decision: no new expression language and no new pipeline object. A stage is
an entry of `Chain.jobs()`; materialization points are declared on the Chain
(`materialize`), execution is `compile(cache=...)`.

Why: the IR already expresses the dependencies; a second representation
would need its own planner and could disagree with the first.

Rejected: a workflow DSL or a DAG builder of its own.

## D2. Identity is content-addressed (Merkle over the DAG)

Decision: a node's identity hashes the op, the recursive input identities
and every param reduced to content (arrays by dtype+shape+bytes, scalars by
exact value/bit pattern). Output names never enter it.

Why: object identity (the Planner's in-process CSE key) is meaningless
across runs; names are not semantics. Content identity makes a changed byte
upstream change every dependent key -- invalidation is unreachability, not
deletion.

Rejected: hashing the chain's Python repr; keying on file paths or mtimes
(provenance, not identity -- a same-size same-mtime change must be caught).

## D3. The key adds everything that can change the answer

Decision: contract + registry versions, logical dtype, NULL rules, precision
statement, determinism settings (backend, rounding, thread policy), NFS
format identity, package and cache-logic versions.

Why: the same computation can produce a different answer under a different
contract. An entry must be unreachable then, not "close enough".

Rejected: "approximately equal results are fine" -- never for a cache.

## D4. Reuse the NfsCache lifecycle; one payload format

Decision: entries, manifests, OS locks, atomic publication, LRU eviction and
cleanup are the NfsCache Extension's, in the same marked root. The payload is
an ordinary NFS v1 series with one nullable column `values`.

Why: S22 already solved interrupted writes, concurrency, foreign directories
and safe cleanup. A second cache would have to re-solve them and could
disagree.

Rejected: a separate compute-cache root with its own marker.

## D5. Whitelist determinism; exclude by name with a reason

Decision: only deterministic single-buffer numeric/bool/timestamp stages are
cacheable. TEXT (dictionary sidecar), multi-buffer (groupby), generators
(rng) and source leaves are excluded in the registry with a reason.

Why: a cache that stores something it cannot reproduce is a correctness
hole. The registry is data, so a new op is a reviewed line, not a default.

## D6. Conservative policies and economic thresholds

Decision: `auto` caches explicit marks plus heavy ops above a row threshold
and a minimum result size; `read` never writes; `off` disables. The first
write cost is always part of the measured time.

Why: writing a small stage costs an fsync, a manifest and a payload -- more
than recomputing it. The benchmarks own the numbers.

## D7. Prune only what a hit makes dead

Decision: the planner drops jobs upstream of a hit that no kept output still
needs, and keeps jobs unreachable from the roots (reduce scalars, group
carries read through side buffers).

Why: reachability pruning silently deleted buffers the chain reads outside
the DAG during development; the conservative rule is one dict lookup.

## D8. Blocks with a propagated halo; EWM state carry only where exact

Decision: block execution propagates per-op halo requirements backwards as a
fixed point, trims the halo, and carries EWM state by prefixing one
observation row plus the trailing missing rows. `adjust=True`, `expanding`,
partitioned windows, row-space changes and reduces whose merge is not exact
(float sum, mean/var/std/median) are refused by name; min/max merge with NaN
partials skipped and the IEEE zero rule.

Why: independent blocks silently change boundary answers. An exact carry is
provable bit-for-bit; a bounded-halo approximation would be a semantics
change and is not offered.

Rejected: an approximate EWM carry, or a partition halo "large enough in
practice".

## D9. Incremental = per-block stage cache

Decision: a block is an ordinary execution with its own identity, so the
existing stage cache is the incremental mechanism. No separate append engine.

Why: one mechanism, one key model, and the recomputation boundary falls out
of the identity instead of being hand-coded per op.

Consequence: writes are fsync-bound; incremental pays only when per-block
compute exceeds them (measured in W3). W3 measured boundary correctness
exactly -- 2 of 5-6 blocks recomputed after the first step, every answer equal
to the rebuild -- but no speedup at 1M/1.2M/1.4M (463.3 vs 259.2, 337.1 vs
314.2, 358.5 vs 359.9 ms). A per-block bundle entry was considered and not
built (it coarsens invalidation).
