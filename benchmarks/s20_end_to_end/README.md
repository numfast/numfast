# S20 end-to-end performance

S19 showed that NumFast computes fast but does not always move data in and
out fast. S20 profiles the whole path of four directions, keeps the S19
baseline, and fixes what the measurements support. The rule for every
number here: data prep, conversion, compute and output are separated, wall
clock is real, and a kernel time is never called application speed.

Base commit `caa641b` (S19). Before-numbers are the committed S19 results
(`benchmarks/s19_real_workloads/results/`); after-numbers are the JSON in
`results/` of this folder on the S20 tree. Same machine, same data.

> Run-to-run drift in this session was 5-10% on the Python workload (the
> full test suite ran concurrently for part of it). Only effects clearly
> above that are claimed, and every "win" below quotes the stage it wins.

## Files

```
b1_ingest.py        cold start + CSV ingest decomposition (fresh process per stage)
b4_gpu_cold.py      WebGPU cold start decomposition (import/adapter/device/pipeline/dispatch)
b5_backend_force.py adapter probe under WGPU_BACKEND_TYPE (records the adapter actually chosen)
run_s20.py          runs every scenario into results/
manifest.json       environment versions and input hashes
results/            the recorded S20 run
```

The S19 scenario scripts stay where they are and are reused by `run_s20.py`;
nothing in them was modified.

## Run

```bash
export PYTHONPATH="<repo>/src;<dev-env>/app-builder"
export H2O_CSV=<path>/G1_1e6_1e2_0_0.csv
python benchmarks/s20_end_to_end/run_s20.py
```

## A. Python cold start and CSV ingest

### Cold start (`nf.get_kernel()`, fresh process)

| stage | before | after |
|---|---:|---:|
| full kernel assembly | 1875 ms | **431 ms** |

The before-number had no saved artifact. It was reproduced on 2026-12-20 from a
detached worktree at `caa641b`: 1810-1926 ms for runs 2-3 (median 1926; run 1
was a 3030 ms cold-file-cache outlier), so 1875 is inside the reproduced range.
The raw runs are in `results/cold_start_head_caa641b.json`.

Two general mechanisms, both measured:

1. **Import-guard cache.** The Builder's AST guard re-parsed every
   Extension source in every process (~1.3 s of AST walking). The verdict
   is a pure function of the source text plus the extension names, so it is
   now cached on disk by content hash (`%LOCALAPPDATA%/numfast/import-guard`
   on Windows, `~/.cache/numfast` elsewhere, `NUMFAST_CACHE_DIR` overrides).
   A changed file misses; an unreadable cache just re-runs the check.
2. **Lazy optional imports.** `pyarrow.csv`, `pyarrow.parquet` and the
   pandas bridge behind `pa.array`/`to_numpy` were imported at package
   boot. They now load on first use: a process that never reads a CSV or a
   Parquet file never pays for pandas (~0.6 s).

A workload that does not touch CSV/Parquet starts in ~430 ms; a CSV workload
pays the parser import in its load stage, where S19 already accounted for it.

### CSV ingest (H2O 1e6 x 9, 50.9 MB)

| stage | before | after |
|---|---:|---:|
| `nf.from_csv` (kernel read + Table) | 1650 ms | **774 ms** |
| raw column read (ColumnarIO alone) | ~1450 ms | ~644 ms |
| `pandas.read_csv` (pyarrow engine) | 116 ms | 108 ms |
| `polars.read_csv` | 158 ms | ~40 ms |
| `duckdb read_csv_auto` | 232 ms | ~256 ms |

Final-tree run in `results/b1_ingest.json`; the numbers drift by 5-10%
between runs.

Where the time went and what changed: the reader streamed Arrow CSV
record batches and converted each column batch by batch through
`ascii_trim`/`is_in`/`cast`/`to_numpy` (1755 Python-level Arrow calls). The
new path lets Arrow's own typed CSV parser do the conversion - the same
integer cast, the same NA token set as nulls - and folds the result into the
output buffers a flush at a time. It is gated by a planned decision
(`ingest_plan.plan_csv`, family `csv_ingest` in the capability registry):
only files with no whitespace, no `+`, no hex prefix, no quoted newline and
no bool/timestamp lane take it; anything else keeps the strict sink path,
which owns the exact refusals. The parse is windowed with `read_csv`
(8 MiB windows): the streaming reader is ~7x slower than the parallel
whole-buffer reader on identical options, and a window keeps peak memory at
one parsed window instead of the whole table.

Honest reading: from_csv is now ~8x pandas' read_csv instead of ~14x, but it
is still much slower than pandas/polars/duckdb. The remaining cost is
provenance hashing (~140 ms SHA-256 over the file), the physical-line scan
(~70 ms), the window parse (~120 ms), the per-column flush (~100 ms) and the
dictionary encode of TEXT columns (~150 ms). The first three are I/O
contract work, the last is the engine's text ingest. Further gains need a
streaming hash or a different provenance design - a contract change, not a
tuning change.

### End-to-end W1 (same queries, same oracle)

| engine | init | load | queries | e2e wall | peak MB |
|---|---:|---:|---:|---:|---:|
| numfast before | 1158 | 241 | 172 | 1580 | 644 |
| numfast after | 316 | 261 | 191 | **790** | 626 |
| numfast_csv before | 1185 | 1650 | 196 | 3053 | 502 |
| numfast_csv after | 323 | 825 | 192 | **1374** | 546 |
| pandas | 0 | 121 | 358 | 482 | 375 |
| polars | 0 | 169 | 78 | 464 | 1011 |
| duckdb | 0 | 233 | 94 | 453 | 279 |

The one-shot e2e halved (1580 -> 790) and the from_csv run more than halved
(3053 -> 1374). NumFast still loses the one-shot to Polars/DuckDB and now to
pandas too: the query kernels are 2-4x faster but init + ingest is not.

## B. Browser Worker boundary (W3, Chrome 149, H2O 1e6)

The Worker was re-sent every Table column on every query (twice per call:
once materialising the source chain, once for `group`), copied by
structured clone. Two general fixes in `@numfast/core`:

1. **Table residency.** A Table sent to `group` is registered in the Worker
   once and referenced by handle afterwards; handles are released on
   `release(table)`, on garbage collection (`FinalizationRegistry` +
   `WeakRef`) or when the executor closes. The Worker keeps its own
   snapshot - the caller's buffers are never detached.
2. **Identity fast path.** `toTable()` on a chain with no appended op (the
   common `a.query(table).group(...)` prologue) returns the source Table
   instead of copying every column to the Worker and back unchanged.

| | before | after |
|---|---:|---:|
| engine Q1 / Q2 / Q3 / Q4 / Q5 (ms) | 170 / 168 / 182 / 171 / 179 | **97 / 92 / 100 / 91 / 97** |
| warm query pass, 5 queries | 869 ms | **538 ms** |
| e2e cold wall | 1980 ms | **1388 ms** |
| wins vs best JS baseline | 2 / 5 | **3 / 5** |
| load | 955 ms | 804 ms |

All answers match the oracle in every path. The remaining losses are Q1 and
Q2 - low-cardinality keys where the JS dense loop is ~30 ms and the Worker
compute is ~90-100 ms. That is Worker compute, not the boundary: the
boundary no longer dominates. Q4 flipped from loss to win (171 -> 91 vs 159).
Run-to-run drift on the Worker is 5-15% (an earlier run measured
89/105/103/96/115).

The capability registry (`src/numfast/_lib/capabilities.py`) takes Q1's
recorded median, 97.1 ms, as the Worker `group` cost and names this result
file as its artifact; `tests/fast/test_exec_plan.py` rejects the constant if
it drifts from the recorded JSON.

## C. Node/WASM (W2)

The JS baseline was re-read line by line: it is a competent dense hash
groupby over typed arrays (dense counters when the key space is small, a
Map otherwise), checked against the pandas oracle, and it is the same
baseline in Node and in the browser. No Node relational alternative is
installed in this environment (no DuckDB/Arrow-DataFusion JS package in the
dependency set), so the comparison stays "engine vs best hand-written JS",
and that is stated instead of implying a broader comparison.

Final-tree run (results/w2_h2o_node_after.json):

| query | numfast | JS baseline | speedup |
|---|---:|---:|---:|
| Q1 | 25.5 | 29.5 | 1.15x |
| Q2 | 27.4 | 96.4 | 3.52x |
| Q3 | 34.1 | 231.5 | 6.79x |
| Q4 | 20.1 | 155.5 | 7.72x |
| Q5 | 35.3 | 223.6 | 6.34x |

The measured range is 1.2-7.7x, not a flat number: the low end is one
query (Q1) where the baseline is already near-optimal dense counting. The
identity fast path also applies to the Node chain, but W2's totals
(142.4 ms sum of medians vs 179 in S19) are not claimed as a win: the session's
drift is the same order.

## D. WebGPU cold start

`b4_gpu_cold.py` on the same machine, final-tree run in
`results/b4_gpu_cold.json` (ms):

| stage | ms |
|---|---:|
| import wgpu | 54 |
| request adapter | **1568** |
| request device | 349 |
| request adapter again (wgpu-py does not cache) | 546 |
| compile one small pipeline | 239 |
| first dispatch + readback | 158 |
| warm dispatch + readback | 2.2 |

The adapter/device bring-up is ~1.9 s of the ~2.4 s cold total (79%) and is
driver work (Vulkan/D3D12 instance + physical device enumeration). Forcing a
backend type with `WGPU_BACKEND_TYPE` did not change the selected adapter on
this host: the default, `vulkan` and `d3d12` probes all reported a Vulkan
adapter at 1.53-1.59 s (`results/gpu_backend_force.json`), so the cost cannot
be attributed to backend enumeration from Python.

What S20 actually changed here: TensorGPU's `backend_name`/`_device` now share
the adapter cache instead of probing again (~0.5 s per probe saved). The
pipeline cache per (source, binding types) already existed in the driver at
HEAD, so no pipeline-cache change is claimed. The small one-shot decision is
not automated: `exec_plan.plan` estimates that a 2.1 s init does not amortize,
but it has no caller in the GPU dispatch path - a caller who asks for a GPU
kernel still pays the bring-up (eval t15 is exactly that: a 1024-element
kernel with the full init).

W4 Wigner 129 (main environment, wgpu 0.31.1), final-tree run
`results/w4_wigner_129_after.json`:

| stage | S19 (w4 venv, wgpu 0.33) | S20 |
|---|---:|---:|
| init (kernel) | 1133 | 425 |
| GPU device start | 1939 | 1982 |
| kernel cold (compile + first dispatch) | 408 | 430 |
| warm compute (dispatch+download) | 0.79 | 2.37 |
| e2e wall (start -> first result) | 3550 | **2908** |

The e2e improved by the kernel-init part only. Run-to-run drift is real: an
earlier S20 run recorded 3151 ms, and 2922 ms was quoted without a saved
artifact; both were superseded when the final-tree run overwrote the result
file with 2908 ms. The warm compute is *not* comparable: S19's W4 venv had
wgpu 0.33.0, this run uses the main environment's 0.31.1, and the readback
differs by 4x between them. No warm-kernel regression is claimed or denied
from this pair.

## What did not pay off

- **Full table retention in the CSV reader.** Reading all Arrow chunks and
  converting at the end was rejected: it removes the bounded-memory
  property for a few tens of ms. The flush-per-window variant keeps the
  memory bound and most of the speed.
- **Bigger Arrow CSV blocks on the streaming reader.** Tested
  256K/1M/4M/16M: flat within noise, so the memory-friendlier 256K block was
  left in the strict path (the native path uses windowed `read_csv`).
- **Backend-forcing for the adapter probe.** `WGPU_BACKEND_TYPE=vulkan` and
  `=d3d12` (the variable wgpu-py reads; the earlier text said `WGPU_BACKEND`)
  select no different adapter on this host: all probes report Vulkan and
  1.53-1.59 s. Recorded in `results/gpu_backend_force.json`.

## Limits and residual debts

- from_csv is still ~7-8x slower than pandas' CSV read; the breakdown above
  says where.
- The one-shot still loses to Polars/DuckDB/pandas because of init+ingest.
- Worker compute, not transfer, is now the browser bottleneck for
  low-cardinality groupby.
- W2's low-end speedup is 1.15x on Q1 in the recorded run (the range is
  1.2-7.7x).
- WebGPU device creation is irreducible from Python; only reuse is fixed.
- W4 warm numbers are environment-dependent (wgpu 0.31 vs 0.33).
- The first `nf.from_csv` in a process pays the Arrow CSV parser import
  (~100 ms) that package boot no longer pays.
