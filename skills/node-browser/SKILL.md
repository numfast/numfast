---
name: numfast-node-browser
description: Running NumFast in Node (WASM) and in the browser (Worker-backed runtime) - entry points, transfer rules, lifecycle.
license: AGPL-3.0-only
---

# Node and Browser runtimes

Read `skills/numfast/SKILL.md` first. The same Rust kernels run in-process in
Node and behind a Worker in the browser; the Python API is the reference for
semantics and `contracts/` is the shared contract.

## Node (WASM)

```js
import * as nf from "@numfast/core";
const a = await nf.app();          // loads the WASM kernels once
const t = new nf.Table({ g: new nf.Series("g", "int32", new Int32Array([...])) });
const out = await (await a.query(t).group("g", { v: ["sum"] })).toTable();
```

- `app()` is async by contract; `toTable()` and `reduce()` are the async
  terminals.
- int64 columns are `BigInt64Array` and aggregate results come back as
  `bigint`: narrow with `toNumberSafe` (it throws rather than losing bits).
- TEXT columns carry `dictionary` (sorted strings) plus int32 codes; a
  measure over TEXT is refused.
- There is no `navigator.gpu` in Node 26: GPU work is not available there.

## Browser (Worker-backed)

```js
import * as nf from "@numfast/core";           // browser entry
const a = await nf.app();                        // starts the CPU Worker
```

- Compute happens in the Worker. The main thread must never become a
  compute fallback.
- Inputs are structured-cloned (copied, never detached); results are
  transferred back. A Table sent to `group` is registered in the Worker once
  and reused by handle, so repeating a query does not re-copy its columns.
  The Worker holds a snapshot from the first use: do not mutate a Table's
  buffers in place afterwards. `executor.release(table)` drops the snapshot
  early; closing the executor drops all of them.
- A Worker can die without an error event: the executor has a per-request
  deadline and treats expiry as death (terminate + reject all pending).
- A chain with no appended op materialises its source table without a
  round trip (`toTable()` identity fast path) - the data would come back
  unchanged.

## Measured (S20, H2O 1e6 groupby, Chrome 149)

| | before | after |
|---|---:|---:|
| worker-boundary wins vs best JS baseline | 2/5 | 3/5 |
| warm query pass, 5 queries | 869 ms | 513 ms |

The remaining losses (low-cardinality keys) are Worker compute, not the
boundary: the JS dense loop is extremely fast there.
