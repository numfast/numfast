# NumFast architecture — orientation

Enough to understand the design and where each decision lives. Where the
design is *normative* — the three-valued logic, NULL handling, tie order — this
document states it and says so explicitly, in "Where the semantic contract
lives" below. Where it only orients, it says that too.

---

## The shape of a query

```
orders (pandas / numpy / arrow)
   │  nf.from_pandas(...)
   ▼
Table ── .query() ──► Chain          a list of jobs: {op, inputs, params, out}
   │                    │
   │                    ├─ filter(expr)      emit nodes
   │                    ├─ derive(name, e)  emit nodes
   │                    ├─ group(key, {m: (ops,)})  emit nodes
   │                    ├─ sort / limit          emit nodes
   │                    └─ .jobs() / .explain()   inspect without executing
   ▼
 .compile()  ──►  one planner call  ──►  ExecutionGraph
                                              │
                    ┌─────────────────────────┼─────────────────────────┐
                    ▼                         ▼                         ▼
             cpu_execute                gpu_execute              (r_* resident
            Drivers/CPU                 Drivers/GPU               primitives,
            NumPy reference             wgpu-py / WGSL             not the default)
                    │                         │
                    └──────────┬──────────────┘
                               ▼
                      numfast_native.dll  (ctypes, Rust kernels)
```

One chain is one planner call is one graph. There is no second IR, no per-query
scheduler, and no path that bypasses the planner.

### Tracing a public call to the real kernel

```
nf.from_pandas(df).query().group("k", {"v": ("mean","sum")}).compile()
   │
   ▼  src/Semantic/TableExpr/_lib/chain.py        public surface, emits IR nodes
   │     group() -> _single_key() -> plan.node("groupby_multi", ...)
   ▼  src/Semantic/TableExpr/_lib/plan.py         the ONLY file that knows kernel.alias
   │     NODE_ALIAS["groupby_multi"] = "ir_groupby_multi"          plan.py:35
   │     GROUPBY_OPS = ("sum","count","mean","min","max")           plan.py:79
   ▼  src/Semantic/IR/_lib/nodes.py::ir_groupby_multi
   │     requires set(ops) == set(values)   -- NODE names, not column names
   ▼  kernel.alias["ir_groupby_multi"] -> ExecutionGraph -> cpu_execute
   ▼  src/Drivers/CPU/_lib/{cpu,groupindex,native_cpu}.py -> numfast_native.dll
```

Two facts about that chain are worth knowing before you instrument it.

**`ops` is keyed by DAG node name, not by public column name**, and two facade
columns can land on one node because `derive` re-binds an expression through the
memo. So ops are *merged* onto the shared node rather than dropped — one state
per node, and each column reads its own op back out by node name.

**The live engine modules are not in `sys.modules`.** The Builder loader purges
every `_lib*` key before and after `exec()`
(`src/numfast/_builder/_loader.py:110` and `:133`) and removes the extension
directory from `sys.path` (`:127`), so `import _lib.chain` fails and a spy
attached through `sys.modules` watches a dead copy. Reach them through an alias
you can see:

```python
G = nf.get_kernel().alias["cpu_capability"].__globals__
gi = G["_generic_group_index"]     # __module__ == "_lib.groupindex"
```

The same loader behaviour is why an `import` inside a function body cannot work
here: it raises `ModuleNotFoundError` at call time, and a call-site
`except Exception: pass` swallows it — which is how a shipped native kernel can
be present in the DLL, 213 exported symbols and all, and never be called. Bind
at module scope, where the extension directory *is* on `sys.path`.

---

## The IR

`src/Semantic/IR/` defines the intermediate representation: a list of jobs, each
one `{op, inputs, params, out}`, one node per column. Nodes are the vocabulary
the drivers implement — `series`, `compare`, `mask`, `filter`, `gather`, `reduce`,
`groupby`, `groupby_multi`, `sort`, `slice`, `shift`, `map`, `cumsum`,
`pack_keys`, `unique`, `lookup`, `where`, the `text_*` family, the `rng_*` family
and a few specialised ones.

`app().capabilities()["ops"]` enumerates the live set at run time:
**41 operations**, each with a dtype contract and a `chunkable` hint.

Two properties worth knowing:

* **A chain holds jobs, not a second IR.** Lowering an expression to a node list
  is the only path into the engine.
* **Indicators are compositions, not monolithic loops.** `sma`, `rsi`,
  `boll_up` / `boll_lo`, `stoch_k`, `rsum`, `rmin`, `rmax`, `mom` and `returns`
  are expressed as *fused elementwise plans* over the primitive kernels rather
  than as hand-written loops, and the test suite holds each fused plan
  **bit-exact against the separate one-output-per-dispatch plan** built from the
  same emitters, at the same dispatch count. `groupby`, `sort` and `ema` are
  refused rather than fused silently.

## The Builder Extension model

The engine is assembled from **30 Extensions**, each a folder with three things:

```
src/Relational/Sort/
    Sort.toml        name, version, depends, alias[], mods[], [metadata]
    Sort.py          entry point: imports from _lib/ and calls setup(kernel)
    _lib/            the implementation, one responsibility per file
```

`setup(kernel)` may only fill `kernel.metadata`. The manifest declares the
Extension's aliases and its dependencies; the Builder resolves them and mounts
Extensions by name. `full.toml` at the repository root lists all 30.

Two consequences a user can observe:

* **Packaging is explicit.** `setup.py` vendors every Extension into the wheel as
  `numfast/_ext/<Name>/` — 133 files, byte-identical to the tree — and a
  `[[extensions]]` entry whose directory is missing is a **hard build error**.
  (That check exists because an earlier build shipped a partial Extension set
  without anyone noticing.)
* **The installed package carries its own builder.** `src/numfast/_builder/` is a
  self-contained Builder with no filesystem roots baked in, so `numfast` resolves
  its own Extension set from `numfast/full.toml` beside `numfast/_ext/`.

## The planner

`src/Runtime/Planner/` answers three questions with data rather than constants:

1. **Can this run?** Capability and limits are read from the driver's own
   `capabilities()`. There is no Planner-side duplicate table.
2. **What will it cost?** A measured, fitted cost model, `cost = a·n + b`, with
   separate CPU and GPU coefficients per operation.
3. **Which backend?** `backend='auto'` picks the GPU only when a measured
   calibration reports a strictly lower GPU host cost. An unmeasured or
   uncovered graph resolves to the CPU — never to a fabricated GPU choice.

The shipped `calibration.toml` is a measured profile: `source = "measured:seed42"`,
fitted on one machine (Intel Family 6 Model 79, Windows 11, Python 3.14.6, GPU
NVIDIA GeForce RTX 2060 over Vulkan). It travels with both wheels — and it is
**honoured only on a machine whose `[hardware]` block matches**. A cost profile
is a set of timings; routing on timings taken somewhere else is the engine
making a decision from data that does not describe the user, so the order is:

1. `NUMFAST_CALIBRATION_DIR` — a profile measured on this machine. Authoritative
   whatever its `[hardware]` says: pointing the variable at a file is the
   assertion.
2. The shipped profile — used only when `[hardware]` matches this machine.
3. Neither — stub costs, honestly.

The compared fields are `cpu`, `platform`, `python`, `gpu_device`, `gpu_backend`.
`vram_mb` is not one of them: it is recorded only on the `nvidia-smi` fallback
path, so a profile measured where the driver note already named the device
legitimately reads `"unknown"`. Fields are compared by plain equality, so two
`"unknown"`s agree and unknown-versus-known does not — a probe that cannot name
the device is not proof it is the device the numbers came from.

The refusal is discoverable, never a silent stub:

- `kernel.alias['calibrate_info']()['routing']` — whether the profile at the path
  may drive routing here, and which fields disagreed (`origin`, `matched`,
  `differ`, `reason`). `['profile']` still describes the *file*, so a complete
  profile measured elsewhere is visible as complete and as not yours.
- `select_backend(...)['profile']['warning']`, which is also what `EXPLAIN`
  prints on its `PROFILE` line.

When no profile is found at all the planner says `version: "stub"`,
`source: "none"`, and says to calibrate. The two refusals read differently,
because they are different situations and only one of them is the user's to fix.

**`calibrate()` obeys the same rule, and writes only where you own the
directory.** Its reuse check asks the same question — a profile is reused only
when it may drive routing *here* — so the two can never disagree about whose
profile is in play:

| `calibrate()` on | result |
|---|---|
| the machine that measured the profile | `{"status": "reused"}`, nothing written |
| any other machine | `{"status": "foreign", "routing": {...}}` naming the fields that differ — **not** reused, **nothing** measured, **nothing** written |
| `NUMFAST_CALIBRATION_DIR` set | `{"status": "reused"}` whatever `[hardware]` says: naming the file *is* the assertion |

A foreign profile is not silently overwritten either. And the measurement is
written only to a directory the user named or owns: `profile_path()` resolves
to the **installed package directory** in a wheel (`numfast/full.toml` beside
`numfast/_ext/`), so a measurement written there would be discarded by the next
`pip install` and would never ship with anything. That target is refused —
together with a destination that does not exist or cannot be written — **before
the measurement matrix runs**, because the matrix is minutes of work whose
result the write would then discard. Writability is probed by creating and
removing one file rather than by `os.access()`, which answers for the caller's
privileges (root writes a `0o555` directory happily).

One thing to be precise about: **the calibration profile is loaded and honoured by
the kernel-level path, but the consumer facade does not surface a backend
decision.** `Chain.explain()` prints `backend=n/a`, and `Chain.compile()` runs the
CPU path. If you need the GPU, call the kernel API directly.

The group-by gate in the Planner is `plan_groupby_impl`, and it is worth reading
once because of how it fails: `budget_bytes is None` means "observables
incomplete", and the function then returns `unique` **on its first line**
(`planner.py:227`). A caller that forgets to pass a budget does not get a
fallback — it gets the last-resort strategy, with a reason string that reads
like a deliberate decision. `dense_by_code` and `hash` were both written,
correct, and unreachable while the budget was `None` everywhere.

The gate rejects dense when `R > min(64_000_000, 4*N)` (`planner.py:190`,
`:232`). Within the dense lane the state arrays are sized `m = kmax + 1`
(`planner.py:239`), so a key with a large maximum and few distinct values
selects the by-code lane and then pays for its maximum. That is a strategy
choice at the gate, not a hot loop, and it is the whole of the residual
`max(key)` sensitivity.

A third group-by lane, `hash_dynamic_index`, **does not exist as a distinct
strategy**: it delegates to `unique_fallback_index` and therefore never returns
`strategy == "hash"`. A real implementation was written and reverted — bit-exact,
but 4–6x slower than `np.unique` at high cardinality (632 000 distinct: 803 ms
vs 130 ms). Do not recommend it.

## The CPU driver

`src/Drivers/CPU/` is the reference executor, NumPy-backed, and it is **FROZEN**
— as are the Runtime, the Planner, the GPU/CPU Driver ABIs and the
Executor/Kernel ABIs. FROZEN is an architectural agreement, not technical
enforcement: it records that these components do not change without an explicit,
separately justified decision — it does not make change impossible. Agreed
changes are permitted within their declared boundaries (the decision names the
exact files, lines and behaviour, as ADRs do); widening that scope requires a
separate justification, and the ADRs record each decision and its limits. The
FROZEN label alone is not grounds to stop agreed work. Several documented
limitations are consequences of that agreement rather than of missing work;
[KNOWN_LIMITATIONS.md](../KNOWN_LIMITATIONS.md) says which.

## The native Rust kernel layer

`numfast-native/` is a Rust crate with **no third-party dependencies**
(`Cargo.lock` holds exactly one package). It is loaded through `ctypes` from
`numfast/_native/numfast_native.dll`.

**It is kernels, not an executor.** It provides column-at-a-time compute
primitives — sort and lexsort, hash join, group-by variants, pack/unpack, carry,
segmented reduce, row-wise k-way reductions, single-source shortest paths, cost
travel, bounded select, pair insert, text encode, RNG. It does not schedule, does
not parallelise across queries, does not stream, and does not own memory. The
executor is the Python planner and the CPU driver.

Because the wheel conveys this binary as object code, AGPL-3.0 §6 is discharged by
shipping the Corresponding Source inside the wheel: 47 `.rs` files, the crate
manifest and lockfile, the cargo config, the link shims, and a `SHA256SUMS` over
exactly those bytes. See
[CORRESPONDING-SOURCE.md](../CORRESPONDING-SOURCE.md).

**Portable baseline, runtime ISA infrastructure.** The shipped binary is never
built with `target-cpu=native`. Every kernel keeps a portable scalar path, and
the ISA layer (`numfast-native/src/isa.rs`) can report an optimized level
compiled for a fixed ISA with `#[target_feature(enable = "avx2")]`. The
detection runs once (CPUID) and is cached in a `OnceLock`, so a later query is
an atomic load (measured 0.75 ns per call; the cold call is ~100 ns). Only
x86_64 can report a vector level; the wasm32 module and every other target
compile and run the scalar path. No production kernel dispatches on that
answer today: the production binary-search exports (`nf_bsearch_*`) are scalar
unconditionally, and the only AVX2 variant (the batched bsearch) is an
experimental implementation kept for experiments and tests (owner decision
2026-12-14).

## The GPU split

The split is by operation, declared at run time, not by wish:

```python
>>> caps = nf.app().capabilities()
>>> caps["op_count"], caps["gpu_op_count"], caps["cpu_only_op_count"]
(41, 15, 26)
```

* **15 operations have a GPU implementation.** `series`, `pack_keys`, `compare`,
  `mask`, `filter`, `gather`, `reduce`, `groupby`, `groupby_multi`, `sort`,
  `slice`, `shift`, `map`, `cumsum`, `rng_fill_i32`.
* **26 are CPU-only**, and asking for the GPU on a graph that uses one raises and
  names it.
* Several GPU operations are **hybrids**: `reduce` computes GPU partials and
  finishes in int64/float64 on the host; `groupby` accumulates WGSL partial
  histograms and merges them on the host; `filter` compacts on the GPU with a
  small host prefix. `sort` is a bitonic stable permutation restricted to a
  single int32 or finite-float key over a power-of-two row count.
* All GPU cost measurements in this repository come from **one** RTX 2060 over
  Vulkan through `wgpu-py`. The recorded GPU timings at the sizes measured were
  slower than the CPU path, so **no throughput claim is made**. The GPU backend
  produces the same computed results and supports batch execution, but the
  current API does **not** provide a GPU-resident Table/Series; operation
  results are returned to host memory.

## The WASM kernel path

`cargo build --target wasm32-unknown-unknown` produces a `.wasm` of the same
kernels, and `numfast-native/ts/` packages it as `@numfast/kernels`.

| Property | Value | Where it comes from |
|---|---|---|
| function exports | **213** | derived from the `#[no_mangle]` bodies in `src/{lib.rs,router.rs,series/*.rs}` and recorded in `numfast-native/abi/census.json`, each with the `FuncType` the compiler emitted |
| memory | **1** | the module's memory section |
| imports | **0** | the module imports nothing |
| typed wrappers | **17** | `WRAPPED` in `ts/kernels.ts`, each validating lengths before the call and resolving the per-symbol return code |
| reachable by name | **196 more** | `callRaw(bridge, symbol, ...)`, deliberately unwrapped |

**This is a portable kernel library, not a compute core.** There is no executor,
no graph runtime, no IR dispatch and no buffer allocator inside the `.wasm` —
orchestration, buffer ownership and the type layer stay in the host. 25 of the
213 exports touch `i64`, and the wrappers refuse a JavaScript `Number` for those
rather than truncating it.

Eleven of the exports trap on every non-empty call on wasm32: the join and
multi-threaded hash kernels call `std::thread::scope`, which `wasm32-unknown-unknown`
does not support, and the crate is built `panic = "abort"`. They are reachable
through `callRaw` and will trap. The source comments above some of them claim
"native-only", which is wrong; `numfast-native/abi/census.json` hazard H4 records
the measurement.

The `.wasm` is **not committed** — it is a build product, and
`.github/workflows/ci.yml` builds it from source on every push (`node-kernels`)
and re-checks the Python parity fixtures on the same commit.

## Where the semantic contract lives

In two places, in this order of authority:

1. **The code and its tests.** Three-valued logic, NULL handling and tie order are
   pinned by named tests. Where a test and a document disagree, the test is right
   and the document is corrected — that happened to the `sort` NULL guard, whose
   stated premise (that NULL rows would come *first*) was false; they come
   *last*, matching pandas `na_position="last"`. The guard was removed and the
   behaviour is now pinned by a parity test.
2. **`docs/`** — this document, plus [API.md](API.md) for the surface and
   [EXAMPLES.md](EXAMPLES.md) for runnable programs.

**This document is normative for the semantic contract.** Where a rule is stated
here as a rule, it is the rule; the tests enforce it and a change to either
without the other is the defect. The numeric tolerances that back it are
machine-readable in
[`specs-rebuilt/conformance-profile.toml`](../specs-rebuilt/conformance-profile.toml),
which `tests/fast/harness.py` reads rather than hardcoding, so there is one
number per tolerance rather than two.

`KNOWN_LIMITATIONS.md` is the register of everything the contract does *not*
cover, with a certainty tag on each entry.