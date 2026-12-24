---
name: numfast
description: Write, check and run NumFast programs (Python or Node/Browser). Use when a task is table, series or numeric-array compute and you want exact integer semantics, explicit NULLs and a checked backend choice.
license: AGPL-3.0-only
---

# Working with NumFast

NumFast is a columnar compute engine: `Series`/`Table` in, one lazy `Chain`
of IR nodes, one compiled execution. This skill is the workflow; the exact
surface is `docs/API.md`, limits are `KNOWN_LIMITATIONS.md`, and operation
contracts are in `contracts/`.

## The loop

1. **Classify the task.** Table/relational (filter, derive, group, join,
   sort), series/time series (rolling, expanding, ewm, shift, cumsum),
   numeric array (map, reduce, cast), or a boundary task (CSV/Parquet/Arrow
   in or out, Node/WASM, Browser Worker, WebGPU).
2. **Find the operation before writing one.** Read `docs/API.md` (the 57
   consumer names) and `contracts/registry.json`. If the operation is not
   there, say so; do not invent a method and do not substitute NumPy or
   pandas for the computation.
3. **Read the contract and its limits.** `contracts/<family>/<op>.json`
   gives types, NULL rules, dtype/overflow rules, order/stability, backend
   limits and a negative example. `KNOWN_LIMITATIONS.md` is the long form.
4. **Check backend capabilities.** `numfast._lib.capabilities.describe(op)`
   prints the per-backend status. PARTIAL means a documented subset;
   UNSUPPORTED means it refuses - never a hidden fallback.
5. **Build a logical plan through the public API.** One chain, then
   `.compile()`; keep the compute in NumFast and use pandas/NumPy only for
   I/O and as the independent oracle.
6. **Sanity-check the execution cost, not just the kernel.**
   `numfast._lib.exec_plan.plan(op, rows=..., location=..., calls=...)`
   reports init + transfer + compute and why, and says "unknown" where a cost
   was never measured. It is a decision helper - the runtime planner makes
   the actual choice - and a GPU device costs ~2.1 s to bring up (S20), so
   one small query does not amortize it. Data already in a backend stays
   there unless a move is measurably cheaper.
7. **Verify with an independent oracle.** pandas groupby for groups,
   `sort_values(kind="mergesort")` for sorts, `math.fsum` for float sums,
   pandas rolling for windows. A printed table is not a check.
8. **Run tests and measure.** `tests/fast` is the suite; benchmarks live in
   `benchmarks/` with fixed seeds and recorded environments. Report the
   stage breakdown, never kernel-only speed as application speed.

## The integrated workflow (S26)

When the task starts from an unfamiliar source and must end in a checked
result, use the one agent interface instead of stitching stages by hand:
`nf.agent_ops()` lists the operations with their JSON input/output formats,
and `nf.agent_workflow(op, payload)` runs one of them. Every call returns
either the success payload or a refusal `{"status": "refused", "code": ...}`
with diagnostics and without the operation's success payload (for example
`prepare` has no `execution` on refusal; a refusal may carry shared
diagnostic fields such as `errors`/`stages`/`ok`/`found`); check
`status == "refused"` before reading any success field. The order is Data
Intelligence first (`discover`, `profile`, `recommend`), then a validated
`plan_ingest`, `prepare` into NFS v1 plus the persistent cache,
`design_schema` for the complete logical schema artifact, a `build_plan` of
the Task Specification, `execute`, `validate` and `report`. The analysis is
deterministic; an AI only interprets and chooses among priced variants. The
same dispatch is available as a JSON CLI
(`python -m numfast.agent_workflow_cli`) and as an MCP-compatible tool
manifest generated from the same registry (`schemas/mcp_tools.json` in
`benchmarks/s26_ai_execution`); there is no MCP protocol server in this
package and none is claimed.

## Refusals are the contract

An error names the column, the row and a Fix. A refused operation means the
engine will not guess - reduce scope, declare a dtype (`schema=`), or ask for
a supported spelling. The one thing never to do is to compute the answer
elsewhere and present it as NumFast's.

## Where to look

| Need | Read |
|---|---|
| exact names and signatures | `docs/API.md` |
| a runnable recipe | `docs/AGENT_GUIDE.md`, `docs/EXAMPLES.md` |
| what is not supported | `KNOWN_LIMITATIONS.md` |
| operation semantics and backend limits | `contracts/`, `docs/CONTRACTS.md` |
| performance limits | `docs/REAL_WORKLOADS.md`, `benchmarks/` |
| domain detail | `skills/table/`, `skills/series/`, `skills/tensor-gpu/`, `skills/node-browser/` |
