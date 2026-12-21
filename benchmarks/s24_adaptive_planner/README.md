# S24 - Adaptive execution planner: benchmarks

The adaptive planner chooses per chain/stage between full recompute, a cache
hit, creating a new intermediate, incremental execution, chunked execution,
a prepared NFS source and a prepared representation. These benchmarks ask the
only question that matters: does it beat the fixed strategies on real
workloads, and where does it not?

Outcome, stated plainly: S24 demonstrates cost-based strategy choice,
refusal of unprofitable options and an explanation for both -- not a speedup
on every workload. The honest record is the four tables below: the adaptive
planner never wins a W1 column, plain recompute is best on W2, the rebuild is
chosen on W3, and the resident table wins W4.

## How to reproduce

```
python measure_ops.py --case ops    --rows 1000000,4000000 --reps 3 --out results/op_costs.json
python measure_ops.py --case cache  --rows 1000000,4000000 --reps 3 --out results/cache_costs.json
python measure_ops.py --case blocks --rows 1000000 --reps 3 --out results/block_costs.json
python measure_ops.py --case source --rows 1000000,4000000 --reps 3 --out results/source_costs.json
python extract_costs.py            # -> src/Semantic/AdaptivePlanner/_lib/profiles/s24_measured_v1.json
python w1_time_series.py --rows 1000000
python w2_shared_upstream.py
python w3_incremental_append.py
python w4_source_choice.py
python check.py --deep
```

`run_all.py` runs the same sequence (including W4). Environment: Windows 11,
AMD64 40 logical cores, 137 GB RAM, Python 3.14.6, numpy 2.5.1, pandas 3.0.3,
pyarrow 25.0.1, NumFast 0.3.0 checkout, seed 42. The OS file cache is warm in
every measurement; no number here is a cold-disk read. Each artifact carries
its own `env` block and answer digests.

## Calibration vs held-out evaluation

The cost profile is built ONLY from the micro-measurements
(`measure_ops.py` -> `extract_costs.py`). The four pipeline scenarios are
held out: they never feed an estimate. They exercise the profile at its
measured sizes (1M and 4M rows).

## The cost model (what was measured)

Every point is `[x, total ms at x, spread]`: the unit names say "ms at x",
they are curves, not rates (a point `[1000000, 115.0]` is 115 ms for 1M rows,
not 115 ms per row).

| estimate | unit | measured span | source | confidence |
|---|---|---|---|---|
| `op.rolling_agg` (mean/stddev variants) | ms at rows | 1M-4M rows | op_costs.json | medium |
| `op.rolling_sum`, `op.ewm_agg`, `op.filter`, `op.groupby`, `op.sort` | ms at rows | 1M-4M rows | op_costs.json | medium |
| `op.map` (mul/sub variants), `op.shift` | ms at rows | 1M rows only (the 4M points are invalid) | op_costs.json | medium |
| `cache.read` | ms at MB per entry | 2.1-32 MB | cache_costs.json (identity + lookup + payload read) | medium |
| `cache.write` | ms at MB per entry | 2.1-32 MB | cache_costs.json (NFS write + fsync + publication) | medium |
| `block.overhead_ms` | ms at blocks | 2-62 blocks | block_costs.json | low (spread ~ effect) |
| `source.csv`, `source.nfs`, `source.prepared`, `source.memory` | ms at MB | 50.743-202.824 MB | source_costs.json | medium |

MB is decimal (10^6 bytes) everywhere: the profile x-axis, the block/cache
sizes and the RAM budget. A 262144-row float64 block is 2.097152 MB and is
looked up as such, never as 2.0 "MiB".

Two 4M-row op points (`map` and `shift`) came out negative: the op time minus
the empty-query baseline was below the baseline's own noise, which is
physically impossible for a cost. They stay in `results/op_costs.json`, are
marked under `invalid_points` in the profile and are excluded from the curve
(never clamped to zero), so those two ops are only measured at 1M rows.

Outside the measured span: below it the estimate is `unknown` (never
extrapolated downward); above it the cost is extrapolated at most 4x
(`MAX_EXTRAPOLATION`) past the largest measured x, flagged `extrapolated`
and downgraded to low confidence, and beyond that it is `unknown`. An
unknown cost never enables an optimisation, and an extrapolated one is
labelled as such in Explain (low confidence, never presented as measured). Every entry keeps its raw points, spread, repeats,
conditions, date and cross-references to the S19-S23 artifacts that measured
related (not identical) quantities; those earlier stages did not measure
these exact curves, so the S24 micro-measurement is the primary source and
the cross-reference is not presented as one.

Key measured facts: a cache **write** costs ~3-4x a compute of the same
8 MB stage (105-350 ms per entry), a cache **read** ~30 ms per entry, and the
CSV import of 50.7 MB costs 1.8 s against 44 ms for the prepared NFS open.
The source x-axis is the real CSV size recorded by the measurement
(50,742,929 B at 1M rows, the same size W4 hands to the planner), not an
assumed bytes-per-row.

## W1 - time-series pipeline (1M rows, prepared NFS source, 20-step script)

Steps 1-5 identical, 6-10 one window parameter changed, 11-15 back, 16-20
identical. Every strategy produced the same answer at every step (checked),
and the parameter change really changes it.

Prefix totals in ms:

| strategy | 1 run | 2 | 5 | 10 | 20 |
|---|---:|---:|---:|---:|---:|
| recompute | **205** | **407** | 1024 | 2030 | 4149 |
| materialize (all marks) | 647 | 747 | 1056 | 1675 | 2678 |
| fixed (S23 auto) | 579 | 677 | **968** | **1562** | **2525** |
| chunked (no cache) | 226 | 464 | 1145 | 2214 | 4383 |
| chunked + cached | 5459 | 6139 | 8152 | 16208 | 23040 |
| adaptive | 699 | 805 | 1126 | 1781 | 2843 |

Regret versus the best variant at the same N, computed from the FULL
competitor set (0 = best):

| strategy | 1 | 2 | 5 | 10 | 20 |
|---|---:|---:|---:|---:|---:|
| recompute | 0 | 0 | 0.0571 | 0.2997 | 0.6435 |
| materialize | 2.1536 | 0.8353 | 0.0906 | 0.0724 | 0.0610 |
| fixed | 1.8261 | 0.6641 | 0 | 0 | 0 |
| chunked | 0.1000 | 0.1393 | 0.1824 | 0.4178 | 0.7362 |
| chunked + cached | 25.6244 | 14.0839 | 7.4193 | 9.3778 | 8.1262 |
| adaptive | 2.4113 | 0.9786 | 0.1631 | 0.1406 | 0.1260 |

What this shows:

* **Recompute wins at 1-2 runs, the S23 fixed planner from 5 runs on.** The
  adaptive planner never wins a column; at 1 run it is the second-worst
  cached strategy (regret 2.41, it writes three stages up front) -- only
  chunked+cached is worse (25.62).
* The adaptive planner was told the horizon of the whole script (20). It
  therefore wrote three stages on run 1 (`rw_2`, `rw_3`, `rw_4`) and reused
  them afterwards. Measured, those writes did not pay for themselves: its
  regret falls from 2.41 to 0.126 but stays above the fixed planner's 0.
  The model over-predicted the benefit of materialization - recorded, not
  hidden.
* Per-run predicted vs actual (the horizon total is NOT compared with one
  run): step 1 predicted 624 ms, actual 699 ms (+12.0%); steady-state runs
  predicted 111.7 ms against 105-110 ms actual (-1% to -10%). Mean absolute
  error 4.9%. The steady-state prediction is good; the write is what it
  under-estimates.
* **Chunked + cached is catastrophic** (8-25x regret): per-block entries are
  write-dominated. The planner never chooses it without a memory limit, and
  W1 has none.
* Plain chunking is not a speedup either (regret 10-74%): big is not a reason
  to stream.

## W2 - tabular workload, one shared upstream stage (1M rows, 20 reruns)

`u = rolling_mean(price, 50)` is consumed by four downstream stages and a
grouped aggregate. The adaptive cache is installed after the derives and
before `group()` (which executes eagerly): planning an empty chain was a
no-op, so the decision now sees the 7-stage DAG.

| strategy | 1 | 2 | 5 | 10 | 20 |
|---|---:|---:|---:|---:|---:|
| recompute | **174** | **342** | **846** | **1687** | **3377** |
| fixed (S23 auto) | 442 | 661 | 1310 | 2395 | 4586 |
| materialize `u` only | 353 | 580 | 1270 | 2537 | 4873 |
| materialize all | 706 | 961 | 1723 | 3002 | 5536 |
| adaptive | 499 | 716 | 1376 | 2506 | 4737 |

Regret: adaptive 1.865 / 1.094 / 0.625 / 0.485 / 0.403; fixed 1.538 / 0.935
/ 0.548 / 0.420 / 0.358; materialize-u 1.026 / 0.697 / 0.500 / 0.504 / 0.443;
materialize-all up to 3.05. Here **plain recompute wins at every horizon**:
this workload's stages are cheap relative to the per-entry write cost, so no
reuse pays.

The adaptive planner really decided: on run 1 every alternative was priced
(recompute-all 3472.5 ms, reuse-only 3472.5, materialize-all/adaptive
1821.2) and it wrote `rw_2` + `rw_5`; later runs reused both (1500.1 ms
predicted). It **materialized stages that did not pay** (regret 0.403 at 20
vs recompute), which is the honest outcome of a measured-cost model that
over-estimates the read benefit. Its per-run prediction for the reused runs
(75 ms) is far below the actual ~225 ms (+190% error): the model
prices the cached stages and the remaining ops, but not the grouped-output
work. The fixed planner (0.358) and materialize-u (0.443) bracket it.

The planner's RAM estimate (81,000,000 B = 81 MB working set) is recorded
next to the process peak RSS (311 MB); they measure different things and the
artifact keeps both.

## W3 - append: incremental block reuse vs rebuild

1M-row chain built under the per-block cache, then 4 appends of 200k rows;
block 262144. The rule predicts BEFORE either variant runs.

| rows | rebuild ms | incremental ms | predicted | actual winner | block hits/misses |
|---:|---:|---:|---|---|---:|
| 1,000,000 | 127.5 | 835.8 | incremental | full | 0/12 |
| 1,200,000 | 125.4 | 501.3 | recompute | full | 9/6 |
| 1,400,000 | 158.1 | 520.9 | recompute | full | 12/6 |
| 1,600,000 | 174.0 | 550.3 | recompute | full | 15/6 |
| 1,800,000 | 193.8 | 421.0 | incremental | full | 18/3 |

Totals 778.9 ms rebuild vs 2829.2 ms incremental. All five predictions are
now KNOWN (the full sum was exercised: 5/5), and 3 of 5 matched the measured
winner. The two misses are the steps where the sum said incremental
(148.4 < 236.6 ms at 1M; 337.7 < 413.3 ms at 1.8M) but the rebuild was
faster - the unchanged-block reads and republish were under-estimated. The
block cache really does hit the unchanged prefix (9, 12, 15, 18 block hits)
and the answers are equal at every step - and it is still 2.2-6.6x slower,
exactly the S23 result. This is "incremental is correct but unprofitable",
and no speedup is inferred from fewer recomputed rows.

## W4 - source choice (same table, four ways)

| rows | csv | nfs | prepared | memory | chosen | actual | best | regret |
|---:|---:|---:|---:|---:|---|---:|---:|---:|
| 1M | 1775 | 44 | 239 | **15** | memory | 16.5 | 15.2 | 0.087 |
| 4M | 7290 | 180 | 932 | **69** | memory | 69.3 | 69.1 | 0.003 |

The planner chose the resident table both times (the caller already had the
DataFrame). The prepared NFS open is **~40x** cheaper than CSV (44 vs 1775 ms
at 1M; 180 vs 7290 at 4M) and the prepared representation **7.4-7.8x**
cheaper. The prepared managed-cache open is SLOWER than the NFS open because
it content-hashes the source on every open (S22's documented trade-off) -
the planner sees that and does not choose it.

Digests: csv/nfs/memory agree exactly; `prepared` re-parses the CSV with
ColumnarIO's exact decimal reader while pandas keeps fewer digits for some
values, so the frames differ by at most 2.8e-14 absolute (<= 0.86 ulp of the
column magnitude, recorded per option). No "agree" flag hides it.

## Where the planner refuses to optimize

* Below the measured span (e.g. 200k-row stages) the estimate is `unknown`;
  the planner executes the plain path and the Explain says so.
* No reuse is chosen when the measured read costs more than the recompute.
* Chunking is refused when the block planner refuses the op (e.g.
  `ewm(adjust=True)`) and when no block fits a RAM budget (a named error).

## Limitations

* CPU only. No GPU stage cache (S23) and no Node/browser cache lifecycle:
  GPU/Node/Browser stay outside the automatically planned set.
* The op span is 1M-4M rows; smaller workloads are not optimised.
* The cost model has no cardinality, NULL, result-size, backend or
  cold/warm split: one curve per op, the worst measured variant. A detail
  variant is used when it was measured, otherwise the op-level curve is a
  documented fallback (`detail_fallback`).
* The OS file cache is warm; cold-disk behaviour is not measured.
* One cache cost curve per payload MB (per-entry overhead included as an
  empirical curve, not a separate term); calibration can correct it.
* The block-overhead measurement is noisy (spread ~ effect); it is recorded
  as low confidence rather than fitted into a false precision.
