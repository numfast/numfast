# S18 memory benchmark harness

The harness behind `_specs/numfast/S18_MEMORY_ENGINEERING.md`: peak-memory
and time measurements for the S18 memory changes, run in fresh processes so
one scenario cannot warm or retain for the next.

```
s18_run.py     parent: one fresh child per scenario, JSON table out
s18_child.py   child: one scenario, RSS checkpoints + peak working set
ones_policy.py the all-ones lane policy (reuse cost vs retained bytes)
run_all.py     runs the peak scenarios and the ones-policy probe
```

## What is measured

`rss` checkpoints from `psutil`: after import, after building the inputs,
after the operation returned (result alive, temporaries dropped), and after
the result is deleted; `peak_rss` is the process peak working set. Also
result bytes, result rows, wall time per operation and - with `--trace` -
tracemalloc peaks per stage.

Scenarios: 10M-row sorts (int64, int32, float64, int64 with 10% NULL),
single-key and composite joins (many-to-many and near-1:1 left), a TEXT join,
and text conversion to/from pandas and to Arrow.

## Running

From the repository root, with numpy/pandas/pyarrow/psutil available:

```bash
python benchmarks/s18_memory/s18_run.py --all
python benchmarks/s18_memory/s18_run.py --json out.json sort_10m_i64
python benchmarks/s18_memory/s18_run.py --trace join_text
```

`S18_NUMFAST_ROOT` selects the checkout to measure (default: this
repository), `S18_SCALE` scales the scenario sizes (default 1),
`S18_REPEAT` repeats each scenario and keeps the min-peak run, `S18_TMP`
sets the child working directory.

`ones_policy.py` builds the kernel through the app-builder package, so it
needs it on the path:

```bash
PYTHONPATH=<repo>/src;<app-builder> python benchmarks/s18_memory/ones_policy.py
```

The A/B numbers in the spec come from running the same scenarios against a
`git worktree` of the base commit and against the S18 tree, back to back on
the same idle machine; a single run on a loaded machine is not comparable
(the spec records one such loaded measurement, 1.255 s vs the fresh
1.216 s for the same sort).

## Reading a line

```
sort_10m_i64_null        import   182.4  +inputs   103.6  after_op   276.0 ...
```

`import` is the interpreter + NumFast footprint, `+inputs` the input
columns, `after_op` RSS once the operation returned, `PEAK` the process peak
and `result` the answer size. `peak - after_op` is the transient,
`after_op - inputs - result` the retention.
