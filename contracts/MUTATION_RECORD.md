# Mutation record

Every deliberate break applied to the engine in S20, with the measured verdict.
A mutation is evidence about the TESTS' sensitivity, not about correctness: a
detected mutant says one break is caught, never that the code is right. A missed
mutant is recorded as missed.

Reproduce:

```bash
export PYTHONPATH="<repo>/src;<dev-env>/app-builder"
python -m pytest tests/fast/test_test_strength.py -q
node --test "numfast-native/ts-relational/test/conformance-mutation.test.mjs"
```

Run on 2026-12-20 against the S20 working tree (base `caa641b`).

## Implementation mutants (IR alias seam, CPU conformance vectors)

The alias dict of the loaded kernel is wrapped for one run, then restored.
The vectors are the shared ones in `contracts/conformance/vectors/families.json`.

| ID | Mutant | Alias | Contract | Verdict | Cases that failed |
|---|---|---|---|---|---|
| M1 | descending flipped | `ir_sort` | `tabular.sort` | **DETECTED** | sort-stable-ties, sort-float-null-desc, sort-text-stable, sort-multi-key-same-direction |
| M2 | shift periods + 1 | `ir_shift` | `series.shift` | **DETECTED** | shift-0, shift-1, shift-2 |
| M3 | rolling window + 1 | `ir_rolling_agg` | `series.rolling` | **DETECTED** | rolling-mean-w3, rolling-sum-w3-mp1, rolling-min-w4, rolling-max-w2, rolling-stddev-w4, rolling-partition-restart |
| M4 | reduce sum -> count | `ir_reduce` | `numeric.reduce_sum` | **DETECTED** | reduce-int32-no-wrap, reduce-int64-exact, reduce-float64-well-conditioned, chain-reduce-null-skipped, series-reduce-null-propagates |
| M5 | validity propagation: `min_periods` forced to 1 | `ir_rolling_agg` | `series.rolling` | **DETECTED** | rolling-mean-w3, rolling-min-w4, rolling-max-w2, rolling-stddev-w4, rolling-partition-restart |
| M6 | overflow: int64 sum accumulated through an int32 lane | `ir_reduce` | `numeric.reduce_sum` | **DETECTED** | reduce-int32-no-wrap, reduce-int64-exact, reduce-float64-well-conditioned, reduce-float64-cancellation-bound, chain-reduce-null-skipped, series-reduce-null-propagates |
| M7 | reduce mean -> sum | `ir_reduce` | `numeric.reduce_sum` | **DETECTED** after adding `reduce-mean-int32`; **MISSED** by the earlier vector set | reduce-mean-int32 |
| M8 | group sum -> max in the IR ops | `ir_groupby_multi` | `tabular.group` | **NOT DETECTED - ineffective mutant** | none: the CPU driver computes from the Chain's measure spec, not from the IR ops argument, so this seam is not the executed aggregation. Recorded as a miss, not as coverage. |

M5 is the validity mutant: a row that the contract says is NULL becomes valid.
M6 is the overflow mutant: a value above the int32 range is wrapped before it is
summed, so an exact int64 answer becomes wrong.

## Backend mutants (WASM/TS execution path)

`numfast-native/ts-relational/test/conformance-mutation.test.mjs` wraps
`WasmExecutor.prototype.group`, so the break sits on the WASM/TS execution path
itself (not on the IR seam), then runs the same shared vectors through
`contracts/conformance/run_wasm.mjs` and requires a FAIL.

| ID | Mutant | Backend | Verdict |
|---|---|---|---|
| B1 | first aggregate cell of every group result changed by +1 | WASM (Node) | **DETECTED** (`tabular.group` case fails) |
| B2 | first aggregate cell's validity cleared (a valid value reported NULL) | WASM (Node) | **DETECTED** (`tabular.group` case fails) |

## Negative controls (break the expected answer, not the engine)

| ID | Control | Verdict |
|---|---|---|
| N1 | NULL placed first in `sort-float-null-desc`'s expected column | **DETECTED** |
| N2 | tied rows reversed in `sort-stable-ties`' expected column | **DETECTED** |
| N3 | one expected group row dropped from `group-int64-all-aggs-with-null` | **DETECTED** |
| C1 | one negative example's expected refusal text weakened; `contracts/audit.py --self-check` must REJECT | **DETECTED** |

## Missed / not attempted

- **M7 was missed** by the first vector set: no shared vector exercised
  `reduce` with `mean`. The vector `reduce-mean-int32` was added in response,
  and the mutant is now detected. It is the one miss that a vector closed.
- **M8 was not detected and is not a valid mutant**: changing the IR ops does
  not change the computed aggregates because the CPU driver reads the
  Chain's measure spec. The group path therefore has no implementation
  mutation evidence; its evidence is the negative control N3 (a dropped
  expected row is caught) and the differential vectors.
- **Not mutated, so not covered:** the WebGPU dense-hybrid path (no GPU
  conformance vectors), the Worker path (no Worker conformance runner), the
  Python CSV ingest planner branch, and the `exec_plan` cost model (planner
  tests assert its decisions, not a mutation of them). These classes have no
  mutation evidence and are not claimed to have any.
- The WASM mutant wraps the executor method in JS; the Rust kernel itself is
  not mutated. A kernel-level WASM mutant would need a rebuilt binary and is
  not claimed here.
