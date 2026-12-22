# S26 - AI-to-Execution Integration: benchmarks

S26 connects the existing capabilities into ONE agent-oriented workflow.
Nothing here is a new engine: every stage is a real call into an existing
component, and every stage returns the artifact the next one consumes.

```
NL request
  -> source discovery (format, content identity, bounded CSV schema sniff)
  -> Data Intelligence (profile, interpretation, schema/encoding/numeric advice)
  -> Logical Schema Artifact (tables, relations, every field, priced variants)
  -> validated Ingest Plan
  -> NFS v1 write + persistent dataset cache registration
  -> Structured Task Specification
  -> contract validation (operation, signature, dtype/shape, NULL, backend)
  -> the existing compute IR (TableExpr Chain jobs[])
  -> Adaptive Execution Planner + full-cost ledger
  -> backend selection
  -> execution
  -> independent validation (structural / contract / differential / property)
  -> Execution Evidence Report
```

The analysis, statistics, encoding choice and schema validation are
algorithmic and deterministic. No language model is required, called or
simulated anywhere in this directory; an AI only interprets a request and
chooses among the variants the library prices.

## Layout

| path | what |
|---|---|
| `common.py` | deterministic fixtures (seed 42) and helpers |
| `w1_tabular.py` | W1: unknown CSV -> schema -> NFS -> TaskSpec -> planner -> group query -> oracle -> Evidence |
| `w2_time_series.py` | W2: timestamp analysis, rolling/EWM, persistent compute cache, append, incremental decision |
| `w3_numeric.py` | W3: numeric precision advice, admissible representation, CPU/GPU price, error check |
| `w4_node_browser.py` + `w4_node.mjs` | W4: verified dataset exported to a logical fixture, computed in Node/WASM, checked in Python |
| `w5_browser_worker.py` + `w5_browser_run.mjs` + `browser/` | W5: the REAL Browser Worker path (Chromium/Edge): main thread -> Web Worker -> WASM, checked in Python, with an Evidence Report |
| `w6_schema_variants.py` | W6: wide vs split logical design measured on the same queries (ingest, storage, reads, JOIN, RSS) |
| `evaluate_ai.py` | 54-task AI evaluation: offline conformance + the three LLM arms |
| `generate.py` | writes `schemas/` and the MCP-compatible tool manifest from the ONE registry |
| `consistency.py` | registry <-> contracts <-> Skills/docs <-> schemas <-> results |
| `check.py` | acceptance + cross-process replay (same checksums, cache hits) |
| `run_all.py` | runs everything in order and writes `manifest.json` |
| `fixtures/`, `schemas/`, `results/` | generated artifacts, hashed in the manifest |

## Reproduce

```
python run_all.py      # generate, W1-W6, evaluation, consistency, replay
```

Environment: Windows 11, AMD64 (Intel64 Family 6 Model 79), Python 3.14.6,
NumPy 2.5.1, pandas 3.0.3, Node v26.4.0, Microsoft Edge (Chromium) for the W5
Browser Worker run, NumGOST GPU via wgpu-py (RTX 2060, Vulkan), seed 42. The
OS file cache is warm; no number is a cold-disk read. The TS runtime `dist/`
is a gitignored build artifact: the Node/Browser scenarios rebuild it from
the tracked sources with the tree's own tsc when it is stale. Every workload
script also runs on its own (`python w1_tabular.py`).

## The one interface

`nf.agent_workflow(op, payload)` is the canonical entry; `nf.agent_ops()`
returns its machine-readable registry. The CLI adapter
(`python -m numfast.agent_workflow_cli`) and the generated MCP-compatible tool
manifest (`schemas/mcp_tools.json`) are stateless JSON views of the same
dispatch -- there is no second implementation and MCP is not a runtime
dependency. The manifest is tool DESCRIPTORS only: this package ships no MCP
protocol server or adapter endpoint, and none is claimed.

| operation | in | out | side effects |
|---|---|---|---|
| `discover` | source, format, roots | source identity + proposed schema + sample evidence | reads the source prefix |
| `profile` | source/schema, mode policy | profile, profile id, mode decision, interpretation | reads the source once |
| `recommend` | profile, workload | schema/encoding/numeric advice, interpretation, schema artifact (with a plan) | none |
| `plan_ingest` | profile + advice | Ingest Plan, validation, Explain | none |
| `prepare` | **validated** plan + schema artifact + source/records | NFS identity, dataset id, cache entry, round-trip verdict | writes NFS + cache entry |
| `inspect_contract` | operation id | contract record | none |
| `build_plan` | Task Specification | validation, IR preview, backend, full-cost ledger | none |
| `explain` | one artifact | deterministic text + facts | none |
| `execute` | Task Specification | status, result summary, Evidence Report | reads dataset; optional result/cache writes |
| `validate` | TaskSpec / Evidence / Schema artifact | verdict | none |
| `report` | Evidence path or object | what it confirms | reads one JSON file |
| `design_schema` | profile + advice + plan | complete schema artifact + variants | none |
| `compare_variants` | schema artifact | wide/split/physical comparison | none |

## Data Intelligence before storage

The first stage is always a Data Profile. `discover` only proposes lanes for
the strict CSV reader from a bounded sample (4096 rows, labelled
`accuracy: sampled`); it never decides storage. `profile` separates facts
(`exact`), sample estimates (`sampled`) and unknowns, records provenance and
confidence per statistic, and interprets the result. Fast profiling is the
default: the mode decision returns `full` only for an explicit request, a
cached full profile, or a measured expected gain above a measured cost.
S25's evidence (full profiling did not pay on 18 of 20 datasets) is the
reason, and the decision record prints it.

The 12-step ingest workflow maps onto the existing pipeline plus the S26
registration step, and every step is recorded in the Ingest Plan or the
`prepare` result:

1. source/format detection -- `discover` (extension + SHA-256),
2. fast profiling -- DataProfiler (fused with the one read),
3. logical types -- SchemaAdvisor,
4. cardinality/NULL/ranges/distributions -- DataProfiler statistics with
   provenance,
5. suitable physical encodings -- EncodingAdvisor,
6. storage strategy -- five profiled designs of one NFS v1,
7. Ingest Plan -- IngestPlanner,
8. validation -- IngestPlanner contract validation,
9. ingestion -- `execute_ingest_plan` (the plan's knobs only),
10. save to NFS v1 -- the same executor,
11. register in the Persistent Dataset Cache -- `prepare` at the package
    boundary,
12. round-trip and semantics check -- element-wise values/validity/dictionary
    comparison inside the executor, plus the S26 dataset identity.

The AI proposes, the IngestPlanner decides admissibility: a plan field is
refused when it is not a v1 type/encoding, when a codec is unavailable, when a
transform would be applied without an inverse, or when a lossy transform has
no tolerance.

## Logical Schema Artifact

`design_schema` returns `logical-schema-v1`: not a recommendation list but a
document with tables, relations, and for every field its logical type,
observed type, role, status, nullability, dictionary, per-statistic
provenance, physical encoding from the Ingest Plan, a description and a
position. It carries priced variants (wide, split-by-FD when the advisor
proposes one, and the five physical designs) and a deterministic validation
verdict. `schema_id` is a SHA-256 over the body.

Every logical alternative is a COMPLETE design -- its own tables with fields,
relations that name existing tables and fields, candidate keys with a basis
(`measured` only when the profile confirmed them, otherwise `hypothesis`) --
and all of them pass the SAME structural validator. Logical variants are
compared only with logical variants, physical encodings only with physical
ones. W6 measures the wide and split designs on the same queries: ingest,
storage, reads, JOIN and sampled RSS. In the recorded run the split saved
1.245x storage but cost ~20 ms per query against ~3.1 ms wide (join ~7.3 ms),
so the wide model stays the winner.

Ingestion consumes exactly this plan: `prepare` checks the artifact/plan pair
(field names, logical types, physical encodings) before writing, and a test
proves no advisor alias is called during `prepare` (they are monkeypatched to
raise).

## Adaptive Planner and full cost

`build_plan` validates the Task Specification and prices the full path:
profiling + ingestion + conversion + storage + initialization + transfer +
compute + validation + materialization. Estimates come from the S24 measured
cost model through `adaptive_cost`; each carries a BASIS label:
`measured`, `interpolated`, `extrapolated` (the explicit label S24 deferred,
low confidence) or `unknown`. Unknown is never zero and never enables an
optimisation. Policies are `off/read/explicit/auto/all`; the baseline is the
simplest working path (prepared NFS when a dataset exists, memory otherwise)
and an alternative wins only with a complete, cheaper cost.

Measured in this run: with no stage measurements, every option is
`incomplete`, and the planner keeps the baseline (`prepared-nfs`). For W2 it
turned the cache OFF (`no profitable reuse or write`: the stage costs are
unknown), while an explicit caller policy did reuse 5 stages on the third run
-- the rule "unknown never enables an optimisation" is visible, not hidden.

## Backends

The matrix comes from the kernel's own op lists (41 CPU ops, 15 GPU ops) and
the S26 contracts:

| backend | reachable from | S26 status |
|---|---|---|
| `cpu` (Rust native) | Python, Node, browser | the measured TableExpr executor |
| `wasm` | Node/browser TS runtime | `NOT_VERIFIED` for S26 ops unless a run supplies evidence; W4 exercises group/filter/derive on Node/WASM and reads the backend from the executor at runtime (real WebAssembly memory, ABI handshake, 49 kernel calls over 16 kernels) |
| `worker` | browser Worker | exercised end-to-end by W5 in Chromium/Edge: `BrowserExecutor` with a real `Worker`, `is_worker=true`, worker handshake `runtime=browser-worker`; Node/WASM is NOT this path |
| `webgpu` | Python (wgpu-py), browser | `SUPPORTED` only for the 15 measured GPU ops; a device bring-up is priced |

The Chain executor is CPU in this kernel; the GPU is reachable through
primitive ops. W3 measured the engine's own backend choice for a 2M-element
cumsum: `cpu`, with a correct result (max error 2.2e-16 vs NumPy).

## Scenarios (this run)

| scenario | checks | key measurements |
|---|---|---|
| W1 tabular | 26/26 | 5010 rows; plan `repeated-analytics`; exact round trip; cache entry; group result 4 rows; query ~160 ms |
| W2 time series | 12/12 | profile 239 ms; execute 2383 -> 858 -> 653 ms; stage cache 5 misses then 5 hits; incremental decision `recompute` (cost unknown) |
| W3 numeric | 16/16 | fast profile 651 ms vs full 802 ms (explicit); lossy transforms blocked without tolerance; the planner prices the WebGPU bring-up; reduce error 2.2e-16 |
| W4 Node/WASM | 7/7 | Node query ~11.8 ms over the exported 5010-row dataset; backend observed from the executor (`WasmExecutor`, runtime `node`, `is_worker=false`, 49 kernel calls / 16 kernels); a swapped expectation is detected; result matches the pandas oracle |
| W5 Browser Worker | 14/14 | Edge/Chromium; `BrowserExecutor` with a real `Worker` (`is_worker=true`); worker handshake `backend=wasm`, `runtime=browser-worker`; same query, pandas oracle agrees; Evidence Report validates |
| W6 schema variants | 6/6 | wide vs split: same queries; split storage 1.245x smaller, but its query costs ~20 ms vs ~3.1 ms wide (join ~7.3 ms); winner: **wide** |

W1-W6 are reproducible after a process restart: `check.py` reloads the saved
Task Specifications in a new process and re-executes them, requiring the same
output checksum; the W2 replay must hit the on-disk compute cache.

## AI evaluation

54 naturally phrased tasks in `results/eval_tasks.json`: Data Intelligence
(logical types, categorical columns, probable keys, cardinality, physical
encoding, full profiling, NFS/Parquet/Arrow/CSV path, a dangerous numeric
transform, an unsupported-operation refusal), ingest planning, contracts,
planner, security, end-to-end execution and schema design. Each declares the
expected profile properties, allowed hypotheses, expected Ingest Plan,
allowed operations, contracts, oracle and allowed backends.

| arm | status |
|---|---|
| AI without NumFast Skills | **unconfirmed** -- no real LLM in this environment; calls are not simulated |
| AI with ordinary documentation | **unconfirmed** -- same |
| AI with the structured knowledge layer | **unconfirmed** -- same |
| offline conformance (not an AI) | **54/54 tasks** pass against the real library |

A real LLM run is deliberately NOT declared passed. The harness accepts a
fixed model/version/prompt/parameters record; none is recorded because none
ran. Failures are separated by domain (AI interpretation, retrieval,
contract, Planner, missing library capability).

## Data Intelligence interpretation check

The interpretation record classifies every statistic as fact, estimate or
unknown, reports provenance/confidence/cost, lists hypotheses separately,
and flags transforms with reversibility and tolerance. The checks enforce:
a sample is never presented as a full investigation; a sample confirms no
key; full profiling is never enabled without its cost; and an encoding is
never called optimal from file size alone (`ENCODING_IS_ADVISORY_ONLY`,
`PRECISION_CANDIDATE` notes account for the workload and precision).

## Limits

- The TableExpr chain executor is CPU; WebGPU is exercised through primitive
  ops only. WASM/Worker reach only the TS runtime.
- RSS is a sampled value or absent; it is never a fabricated peak.
- The pandas oracle is an independent implementation, not a proof.
  Validation levels are reported separately and `formal_proof` is always
  `claimed: false`.
- CSV ingest has no timestamp lane: a timestamp column from CSV is text
  until explicitly converted (W2 does that conversion in memory).
- An all-NULL column is planned as an untyped null column, which `nf.open`
  refuses; S26 `prepare` refuses it BY NAME (`UNTYPED_NULL_COLUMN`) instead of
  writing an unreadable dataset.
- Node/WASM computes on the exported logical fixture, not on NFS v1; the
  Browser Worker (W5) also computes on the exported fixture, because the NFS
  reader is a Python-runtime component.
- The Browser Worker is verified only in Chromium/Edge via the `playwright-core`
  automation already present in the TS runtime's `node_modules`; other
  browsers are unconfirmed. If Edge/Chromium or `playwright-core` is absent,
  W5 fails by name instead of pretending to have run.
- The AI arms need a real model; without one they remain unconfirmed.
