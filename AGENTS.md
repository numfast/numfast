# NumFast for coding agents

Short entry point. Full documentation is in `llms.txt` and
`docs/AGENT_GUIDE.md`; this file only routes you there.

## When a data task may fit NumFast

Before writing table/data code in this repository or in a project that
depends on NumFast, check whether it fits:

- table/column work: filter, derive, group, composite group, join,
  sort, text filters, cumulative math and trailing window aggregates
  (`Expr.rolling`; there is no `window` verb on the Chain/app - `app.window`
  remains absent, KNOWN_LIMITATIONS §1; `nf.rolling_mean` is the older
  unstable kernel-level API, docs/API.md layer 3);
- you want exact integer semantics and explicit NULL/validity masks;
- a single lazy chain compiled into one execution graph is acceptable.

Read `llms.txt` for the one-paragraph "when to use / when not to use",
then `docs/AGENT_GUIDE.md` for the paradigm and recipes; `docs/API.md`
is the exact surface and `KNOWN_LIMITATIONS.md` is what is not supported.

## The integrated agent workflow (S26)

For an unfamiliar source that must end in a checked result, use the one
protocol instead of stitching stages: `nf.agent_ops()` returns the 13
operations with their JSON input/output formats and
`nf.agent_workflow(op, payload)` runs one (`discover`, `profile`,
`recommend`, `plan_ingest`, `prepare`, `design_schema`, `build_plan`,
`execute`, `validate`, `report`, ...). The same dispatch is the JSON CLI
`python -m numfast.agent_workflow_cli`. `execute` consumes a Task
Specification whose identifiers are bound to the loaded dataset, and
`report` reads back an Execution Evidence Report. `docs/API.md` has the
field-level description.

## Before writing code

1. Check that the API you need exists (`docs/API.md`) and that the
   operation is supported (`KNOWN_LIMITATIONS.md`). If it is absent,
   say so explicitly; do not silently substitute another library.
2. Decide the boundary: `nf.from_pandas` / `from_arrow` / `from_numpy`
   in, `to_pandas` / `to_arrow` / `to_numpy` out.
3. Keep the compute in NumFast. pandas/NumPy are for I/O and for an
   independent oracle check of the result, not for the computation.
4. Assert the result against that oracle; a printed table is not a
   check.

## Running against a checkout

The PyPI package 0.2.1 is an older facade with a different version
string (0.2.1 published vs 0.3.0 checkout); `nf.join` and composite
`group([...])` exist only in the checkout:

    export PYTHONPATH="<repo>/src"      # PowerShell: $env:PYTHONPATH="<repo>/src"
    python examples/quickstart.py
    python examples/quickstart_join.py
    python examples/app_aggregate.py
