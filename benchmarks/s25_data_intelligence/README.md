# S25 - Data Intelligence & Adaptive Physical Storage Design: benchmarks

S25 is the preflight stage of AI-native NumFast: understand the data before
planning ingestion or the compute graph. This directory evaluates the four
new Extensions:

| Extension | question it answers |
|---|---|
| `DataProfiler` | WHAT the data is |
| `SchemaAdvisor` | HOW to organise it (logically) |
| `EncodingAdvisor` | HOW to store it (physical encoding, codec, transform, storage profile) |
| `IngestPlanner` | the machine-readable Ingest Plan, validated and executed |

## How to reproduce

```
python evaluate.py            # 20 dataset profiles -> results/evaluation.json
python vertical_slice.py      # CSV -> plan -> NFS v1 -> adaptive query -> oracle
python check.py               # 14 acceptance checks, exit 1 on failure
python run_all.py             # all three, in order
```

Environment: Windows 11, AMD64 40 logical cores, 137 GB RAM, Python 3.14.6,
numpy 2.5.1, pandas 3.0.3, pyarrow 25.0.1, NumFast 0.3.0 checkout, seed 42.
The OS file cache is warm in every measurement; no number here is a cold-disk
read.

## The 20 dataset profiles

Each dataset is reproducible from seed 42: `common.DATASETS` builds plain
column records, so the profile is a function of the code and the seed only.
The list deliberately covers narrow/wide numeric ranges, low/high cardinality
TEXT in both carriers, repetitive data, timestamp regularity and irregularity,
nullability, mixed types, skew, monotonicity, wide tables, dimension/fact
shapes, sorted/unsorted time series, decimal-rounded and noisy floats, boolean
lanes and duplicate rows.

## Results (evaluation.json)

Sampling uses 4096 stratified rows; the trials use three variants
(`fast`, `compact-zstd`, `compact-zlib`) of real NFS v1 files.

| metric | value | meaning |
|---|---:|---|
| min/max span coverage (median) | 0.998 | a sample sees essentially the whole value span |
| distinct, low cardinality | 1.000 | sample count equals the full count |
| distinct, high cardinality (median coverage) | 1.000 | Chao1 richness estimate / full count (approximate; can overshoot) |
| NULL count agreement | 0.974 | sampled null count equals the full one |
| monotonic flag agreement | 1.000 | |
| time order agreement | 0.800 | ordered flag + duplicate timestamps |
| dictionary size agreement | 1.000 | |
| confirmed keys from SAMPLED profiles | 0 | a sample never confirms a key |
| confirmed keys from full profiles | 75 | |
| size estimate rel. error (median) | 0.002 | Ingest Plan per-column estimate vs a real one-column NFS file |
| size estimate within 2x | 1.000 | every column |
| Spearman estimate vs measured (median) | 0.820 | ranking of column sizes |
| compact/fast file ratio (median) | 0.518 | compression actually saves |
| exact round trips | 20/20 | values + validity read back exactly |

### Per dataset

| dataset | rows | cols | kind (full) | min/max span cov | distinct high-card cov | size err med | spearman | compact ratio | break-even reads | net saving |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---|
| boolean_flags | 20000 | 8 | mixed | - | - | 0.066 | - | 1.000 | - | does not pay back at read time |
| dimension_table | 500 | 3 | lookup | 1.000 | 1.000 | 0.202 | 1.000 | 0.370 | - | does not pay back at read time |
| duplicate_rows | 20000 | 2 | fact | 0.911 | 1.000 | 0.002 | - | 0.525 | - | does not pay back at read time |
| fact_table | 20000 | 4 | fact | 1.000 | 1.000 | 0.002 | 0.775 | 0.349 | - | does not pay back at read time |
| float_noisy | 20000 | 1 | dimension | 0.789 | 1.000 | 0.002 | - | 0.941 | - | does not pay back at read time |
| float_rounded_decimals | 20000 | 1 | mixed | 0.789 | 0.915 | 0.002 | - | 0.697 | - | does not pay back at read time |
| high_card_text | 20000 | 2 | lookup | 1.000 | 1.000 | 0.002 | - | 0.262 | - | does not pay back at read time |
| irregular_timestamps | 20000 | 2 | time_series | 0.949 | 1.005 | 0.002 | - | 0.776 | - | does not pay back at read time |
| low_card_text | 20000 | 2 | mixed | - | - | 0.007 | - | 0.301 | 74.6 | pays back only after many reads |
| mixed_types | 20000 | 5 | time_series | 1.000 | 1.000 | 0.003 | 0.667 | 0.489 | - | does not pay back at read time |
| monotonic_increasing | 20000 | 2 | fact | 1.000 | 1.254 | 0.002 | - | 0.104 | - | does not pay back at read time |
| narrow_int_range | 20000 | 2 | mixed | 1.000 | - | 0.035 | - | 0.301 | - | does not pay back at read time |
| nullable_columns | 20000 | 3 | fact | 0.843 | 1.222 | 0.006 | 1.000 | 0.564 | - | does not pay back at read time |
| regular_timestamps | 20000 | 2 | time_series | 0.894 | 1.000 | 0.002 | - | 0.538 | - | does not pay back at read time |
| repetitive_text | 20000 | 2 | mixed | 1.000 | 3.042 | 0.002 | - | 0.180 | 5901.9 | pays back only after many reads |
| skewed_distribution | 20000 | 2 | fact | 0.694 | 0.956 | 0.002 | - | 0.511 | - | does not pay back at read time |
| sorted_time_series | 20000 | 3 | time_series | 1.000 | 1.000 | 0.002 | 0.866 | 0.460 | - | does not pay back at read time |
| unsorted_time_series | 20000 | 2 | time_series | 0.996 | 1.000 | 0.002 | - | 0.710 | - | does not pay back at read time |
| wide_int_range | 20000 | 2 | fact | 0.999 | 1.000 | 0.002 | - | 0.633 | - | does not pay back at read time |
| wide_table | 20000 | 64 | wide | 0.931 | 1.000 | 0.002 | 0.762 | 0.808 | - | does not pay back at read time |

## The net-saving question, answered honestly

Profiling and compression cost ingest time; compression saves storage and
(maybe) read time. `evaluate.py` computes, per dataset:

```
extra_ingest_ms  = (compact write - fast write) + profile time
per_read_saving  = fast warm read - compact warm read
break_even_reads = extra_ingest_ms / per_read_saving     (None if <= 0)
```

Result (final artifact, `results/evaluation.json`): on this machine and these
sizes, **18 of 20 datasets do not pay back at read time** -- the OS file cache
is warm, decompression costs more than it saves -- and only 2 of 20 reach a
finite break-even (74.623 and 5901.95 reads, median 2988.286). The numbers
move between runs (a
warm-cache read is noise-dominated at these sizes), which is exactly why the
verdict is not claimed as a speedup: compact storage is a STORAGE
optimisation here, not a read latency optimisation. The plan records the
same trade-off instead of claiming a speedup.

## Storage profiles (five designs of ONE NFS v1)

| profile | knobs | wins when | costs |
|---|---|---|---|
| fast-ingest | fast, no codec, default pages | write once / read rarely, GPU-bound ingest | largest files, slowest cold scans |
| compact-storage | compact, zstd | storage or transfer bound | slowest ingest, decompress on read |
| repeated-analytics | compact, zstd, small blocks, sort by filter columns | many queries, selective filters | one sort at ingest |
| time-series | compact, zstd, time sort, 64k-row blocks | time ranges, rolling/EWM | blocks align to time, not entity |
| mixed | compact, zstd, medium blocks | unknown future access | no workload-specific clustering |

With no workload, the Ingest Plan records `default-with-alternatives`: it
never declares one profile optimal. With a workload it records the trait
scores that chose one.

## Memory modes

`DataProfiler` classifies each dataset as `fits-memory`, `chunked` or
`streaming` from the resident-byte estimate and an explicit RAM budget, and
derives the NFS block/page sizes from the same budget so the storage design
and the execution plan agree on one block size. `profile_blocks` consumes
NFS blocks with bounded per-column state (streaming).

## What is NOT claimed

- No cold-disk numbers: the OS file cache is warm everywhere.
- Min/max from a sample are extreme-order estimates, never the population
  extreme; they are labelled `sampled`.
- Chao1 is an approximate richness estimate and can overshoot for
  near-unique columns; it is labelled as an estimate, not a theorem.
- The confidence bands are a documented heuristic, not a statistical
  guarantee.
- A "checked" table relation means value containment + parent uniqueness
  were verified; it is still not a semantic foreign-key guarantee.
- The storage-profile choice is a starting point for the trial, not a
  measured optimum.
