# S22 - Persistent dataset cache & reusable compute pipelines

NFS v1 (S21) made a prepared NumFast representation storable. S22 turns it
into the basis for *reusing* large computational datasets: read a source
once, convert it, prepare dictionaries/types/indexes, save, exit -- and in
the next run open the prepared representation quickly and compute without
re-import, inference or needless conversion.

The metric is the FULL time from the source dataset to a finished compute
result, not the file read alone. The OS file cache is named explicitly, the
NFS page/copy accounting is recorded per run, and a warm OS cache is never
presented as a cold disk read.

## What was built

| piece | where |
|---|---|
| cache mechanics: keys, manifests, atomic publication, validation, OS file locks, LRU eviction, safe cleanup, usage stats | `src/Storage/NfsCache/` (`NfsCache` Extension, `_lib/cache.py`) |
| source identity (pre-read streaming content SHA-256, cross-checked with the importer's provenance digest; in-memory digest; confirmed external identity), import, NFS write/read, incremental append | `src/numfast/adapters/cache.py` |
| public API | `nf.prepare`, `nf.cache_open`, `nf.cache_check`, `nf.cache_info`, `nf.cache_clear` |
| dictionary body carrier (NFS reopen keeps offsets+data, not D Python strings) | `dictionary_body` alias, used by `src/numfast/adapters/snapshot.py` |
| NFS format identity for keys | `nfs_snapshot_format_info` alias |
| tests | `tests/fast/test_nfs_cache.py` (80 tests, also run on Linux) |
| this benchmark suite + ADR | `benchmarks/s22_persistent_cache/` |

One format only: an entry's payload is an ordinary NFS v1 file, readable by
`nf.open` and by the independent JS reader. No second file format, no NFS
wire change.

## NFS file vs managed persistent cache

These are different things and the difference is the point:

| | an NFS file (`nf.save`) | the managed dataset cache (`nf.prepare`) |
|---|---|---|
| what it is | one prepared dataset at a path you chose | a directory of immutable entries keyed by content + parameters + versions |
| who owns it | the user | the cache; cleared only under its own marker |
| identity | the path | SHA-256 of the source content, import params, conversion settings, NFS format version, NumFast logic identity |
| lifetime | until you delete it | until LRU eviction, `older_than`, or `nf.cache_clear` |
| a changed source | you re-run `nf.save` | a new key; the old entry is never served for new bytes |
| what clearing does | deletes your data | deletes only cache-owned entries |
| concurrency | one file | per-entry OS locks; many processes converge on one entry |
| reopening | `nf.open(path)` | `nf.cache_open(source)` = check identity, then `nf.open` the prepared entry |

## Cache architecture (summary; the ADR has the decision record)

Key = SHA-256 of canonical JSON over `source content`, `import format +
params`, `conversion settings`, `NFS format identity`, `NumFast/logic
versions`, `declared schema`, `cache layout version`. Full table in
`ADR.md` section 2.1.

Lifecycle:

1. **create** -- resolve identity, key, lookup; on a miss take the entry lock;
2. **write** -- import (or reuse a verified append prefix) into
   `tmp/<pid>-<uuid>/`, hash the payload, move it to
   `data-<sha16>.nfs` (never overwriting);
3. **publish** -- write `manifest.json` atomically; that write is the commit;
4. **validate** -- on read: manifest parses, key matches the entry name,
   payload is a plain name inside the entry, size matches; optional payload
   hash and NFS footer probe;
5. **recover** -- an interrupted write has no manifest and is never valid;
   unreferenced payloads are collected after a grace period; a corrupt
   payload is detected and rebuilt (`repair=True`);
6. **bound** -- `max_bytes=` evicts LRU entries after publication (`None`
   unlimited, `0` zero budget keeping only the entry just used, positive
   until it fits; that entry is never evicted), and the adapter applies the
   same bound after a hit;
7. **clear** -- only inside a marked root; locked/open entries are skipped;
8. **concurrency** -- real OS file locks (released by the OS on process
   death), readers lock-free on complete manifests.

## Running

```bash
export PYTHONPATH="C:/App/numfast/numfast/src;C:/App/numfast/app-builder"
PY=python

$PY benchmarks/s22_persistent_cache/run_all.py          # all workloads
$PY benchmarks/s22_persistent_cache/run_all.py --quick  # smoke
$PY benchmarks/s22_persistent_cache/check.py            # validate artifacts
$PY benchmarks/s22_persistent_cache/check.py --deep     # + regenerate W5 source pins

# one workload, one size (repeat sweep: 1, 2, 5, 10 and 20 repeats)
$PY benchmarks/s22_persistent_cache/w1_h2o_reuse.py --rows 10000000 --queries 1 --repeat-sweep 1,2,5,10,20
```

Inputs are fixed and hashed: the H2O table is rebuilt from the committed S19
fixture (source CSV SHA-256 `178f04d2...ce17`), larger row counts tile it
deterministically, seed 42 everywhere, temp files under
`$S22_TMP` (default: `<system temp>/s22_persistent_cache`).

## Results

Environment: Windows 11, AMD64 40 logical cores, 137 GB RAM, Python 3.14.6,
numpy 2.5.x, pandas 3.x, pyarrow 25/26, NumFast 0.3.0 checkout. Medians over
the repeats named per table. Every fresh-process run has a cold NumFast
kernel; the **OS file cache is warm** for all formats (the files were just
written) and no row claims a cold disk read.

`first query pass` is the first pass in the process (it includes the engine's
one-time initialisation, ~0.4 s, wherever it happens to land); `warm query
pass` is the second pass and is uniform across formats (100-115 ms at 1M). `N*` is the break-even reuse count against re-importing CSV every run,
initial write cost included:

    N* = ceil(build_ms / (csv_total_ms - prepared_total_ms))

Repeat handling: W1 runs a sweep of repeat counts (1, 2, 5, 10, 20) in one
session -- max(sweep) fresh-process runs per format, every point the median
over the first N, every raw run kept in the JSON; the tables below show the
N=20 point. W2/W3/W4 take a plain `--repeats` count (3 here). W5 is
single-shot by design: each step is a distinct state, so a repeat would be a
pure hit or a different state (see its docstring).

### W1 -- H2O groupby, 1M rows, 3 queries, median of 20 fresh-process runs

All seven formats return the same Q1 answer (SHA-256 of the exact answer
frame: `2e64cb9602...`), and every one of the 140 runs carries that same
digest: a fast reuse of a wrong table is not a result.

| format | MB | build ms | source ms | first query pass ms | warm query pass ms | total ms | N* | peak RSS MB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CSV every run | -- | -- | 843.9 | 584.4 | 110.9 | 1427.7 | 1 | 363.0 |
| Parquet | 15.6 | 1956 | 734.9 | 105.4 | 101.0 | 838.3 | 4 | 357.8 |
| Arrow IPC | 82.0 | 1477 | 246.6 | 567.3 | 99.9 | 815.2 | 3 | 213.2 |
| NFS Fast | 60.2 | 974 | **104.6** | 580.8 | 111.7 | **682.6** | **2** | **226.5** |
| NFS Compact | 14.7 | 1237 | 280.6 | 589.5 | 113.6 | 870.5 | 3 | 226.7 |
| managed cache (content check) | 60.2 | 1685 | 283.3 | 583.7 | 114.0 | 867.4 | 4 | 226.5 |
| managed cache (stat mode, opt-in) | 60.2 | shared | 88.7 | 589.5 | 114.6 | 677.4 | 3 | 226.5 |

### W1 -- H2O groupby, 10M rows, 1 query, median of 20 fresh-process runs

All seven formats return the same Q1 answer (`94979d7f...`, the 10M table is
different data from the 1M one), identical across all 140 runs.

| format | MB | build ms | source ms | first query pass ms | warm query pass ms | total ms | N* | peak RSS MB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CSV every run | -- | -- | 8378.7 | 790.6 | 313.6 | 9169.5 | 1 | 1852.7 |
| Parquet | 156.0 | 15234 | 3066.1 | 279.9 | 274.9 | 3349.1 | 3 | 1584.2 |
| Arrow IPC | 820.0 | 10742 | 2391.4 | 735.1 | 270.7 | 3135.4 | 2 | 1384.9 |
| NFS Fast | 600.3 | 9491 | **990.0** | 796.2 | 321.4 | **1783.2** | **2** | **1338.3** |
| NFS Compact | 146.0 | 12368 | 2695.1 | 774.2 | 314.3 | 3455.7 | 3 | 1210.1 |
| managed cache (content check) | 600.3 | 16182 | 2658.0 | 776.1 | 313.3 | 3431.5 | 3 | 1258.3 |
| managed cache (stat mode, opt-in) | 600.3 | shared | 751.5 | 784.2 | 316.5 | 1535.6 | 3 | 1258.4 |

At 10M the source stage is where the win lives: CSV import 8.38 s vs NFS
open 0.99 s (8.5x) and the full run 9.17 s vs 1.78 s (5.1x), with 514 MB less
peak RSS. The managed cache adds one content hash per open: 2.66 s at 10M
(549 MB CSV), which is exactly why the stat fast path exists and why it is
not the default.

### W1 -- repeat sweep: does the median move with the repeat count?

Total ms at each required repeat count (all seven formats are in the JSON;
these are the three that matter for reuse). The point is stability: a
20-repeat median is not bought by a trend that a 2-repeat median hides.

| rows | format | 1 | 2 | 5 | 10 | 20 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1M | CSV | 1412.8 | 1422.0 | 1412.8 | 1420.3 | 1427.7 |
| 1M | NFS Fast | 689.4 | 686.3 | 683.2 | 686.3 | 682.6 |
| 1M | cache (content) | 869.2 | 882.2 | 874.7 | 872.5 | 867.4 |
| 10M | CSV | 9342.1 | 9364.8 | 9387.5 | 9289.4 | 9169.5 |
| 10M | NFS Fast | 1865.8 | 1856.3 | 1791.7 | 1789.1 | 1783.2 |
| 10M | cache (content) | 3521.8 | 3487.6 | 3453.5 | 3451.1 | 3431.5 |

### W1 -- first-read-fresh-process (the best cold-ish case available)

Windows cannot drop the OS file cache without admin tools, so this is the
most a measurement may honestly claim: a **fresh process** opens a
**hardlink path never opened in this session** and reads it. It is labelled
`first-read-fresh-process`, `cold_disk_read: false`, `os_cache:
not-dropped` in the JSON -- it excludes per-process and per-path state, not
the OS cache, and it is **not a cold disk read**.

| rows | file | open ms | Q1 pass ms | NFS bytes read | zero-copy pages |
|---|---:|---:|---:|---:|---:|
| 1M | NFS Fast | 103.0 | 589.5 | 60,647,248 | 84 |
| 1M | cache payload | 77.8 | 587.8 | 60,161,812 | 66 |
| 10M | NFS Fast | 971.0 | 803.4 | 606,310,668 | 813 |
| 10M | cache payload | 727.7 | 804.0 | 600,161,812 | 585 |

### W1 -- NFS page/copy counters of the actual compute pass

Read from the handle that served each run (not from a second idle handle).
`bytes_read` is stored page bytes actually read: it can exceed the file size
when a page is read more than once (e.g. a dictionary page per column).

| rows | format | bytes_read | bytes_decompressed | bytes_materialized | zero-copy pages | materialized pages |
|---|---:|---:|---:|---:|---:|---:|
| 1M | NFS Fast | 60,647,248 | 0 | 0 | 84 | 0 |
| 1M | NFS Compact | 14,655,361 | 60,160,908 | 120,160,908 | 0 | 124 |
| 1M | cache (content) | 60,161,812 | 0 | 0 | 66 | 0 |
| 10M | NFS Fast | 606,310,668 | 0 | 0 | 813 | 0 |
| 10M | NFS Compact | 145,956,908 | 600,160,908 | 1,200,160,908 | 0 | 1162 |
| 10M | cache (content) | 600,161,812 | 0 | 0 | 585 | 0 |

The Fast profile is zero-copy on mmap; Compact decompresses every page (that
is why it is smaller but slower to reopen and costs 2x materialized bytes).

### W2 -- time series, 2M rows, four algorithms (rolling/expanding/EWM/filter/aggregate), median of 3 runs

| format | MB | build ms | source ms | first result ms | shared total ms | separate opens ms | warm pass ms | N* | peak RSS MB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CSV every run | -- | -- | 998.1 | 2152.3 | 2861.0 | 5914.1 | 1379.0 | 1 | 595.8 |
| NFS Fast | 40.0 | 1057.6 | **65.4** | **1183.0** | **1920.8** | **2124.7** | 1391.5 | 2 | **553.3** |
| managed cache | 40.0 | 1665.0 | 342.0 | 1465.0 | 2208.8 | 3252.0 | 1440.1 | 3 | 553.3 |

`shared` opens the prepared file once for all four algorithms; `separate`
opens it four times. The gap is the price of the open, and it is large for
the managed cache because each open re-checks the source content. The warm
compute pass (1.4 s) dominates: window work is compute-bound, storage reuse
only removes the import. NFS counters of the shared pass: NFS Fast reads
40,000,416 bytes as 56 zero-copy pages; the cache reads 40,000,052 as 42.
The separate strategy reads exactly four times that (160,001,664 / 224 and
160,000,208 / 168 pages) -- the counters are per actual pass, not per file.

### W3 -- TEXT/dictionary, 2M rows, group/filter/join, median of 3 runs

| format | MB | build ms | source ms | first result ms | total ms | warm pass ms | N* | peak RSS MB | dictionary D | codes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CSV every run | -- | -- | 1173.1 | 1232.6 | 1613.9 | 446.3 | 1 | 323.0 | 50,000 | 2,000,000 |
| NFS Fast | 40.5 | 1287.1 | **79.5** | **142.3** | **534.1** | 462.5 | 2 | **228.2** | 50,000 | 2,000,000 |
| managed cache | 40.5 | 1852.7 | 319.4 | 379.1 | 758.9 | 436.3 | 3 | 228.3 | 50,000 | 2,000,000 |

The dictionary survives the round trip: the reopened column is TEXT with
int32 codes for 2M rows and a sidecar of D=50,000 values, carried as the
native `DictionaryBody` (offsets + UTF-8 data), not 2M strings. The prepared
file records one dictionary section per TEXT column. NFS counters: NFS Fast
reads 44,006,464 bytes as 72 zero-copy pages, the cache 40,500,808 as 44.

### W4 -- streaming 5M rows in 20 blocks, grouped aggregate, median of 3 runs

| case | open ms | first block result ms | full pass ms | peak RSS MB |
|---|---:|---:|---:|---:|
| monolithic `nf.open` | 127.9 | 744.4 | **744.4** | 251.1 |
| `nf.open_stream` block by block | **5.6** | **484.0** | 872.7 | **188.4** |
| cached file, monolithic | 756.5 | 755.0 | 755.0 | 251.2 |
| cached file, monolithic, 1 MiB page cache | 735.2 | 765.6 | 765.6 | 251.2 |
| cached file, streamed | 590.3 | 488.9 | 868.3 | 188.6 |

Streaming is not faster in total (+17%) but it opens in 6 ms instead of
128, gets the first block result 260 ms earlier, and peaks 63 MB lower. The
cached rows pay the source content check (~590 ms) before streaming. The
1 MiB `cache_bytes` row is RAM-limit coverage through the S22 API: the knob
is honoured (`cache_bytes: 1048576` in the counters) and the answer is
unchanged, but this Fast-profile file is all zero-copy mmap pages, so
nothing needs the decoded-page cache -- `cache_used` is 0 in every W4 case
and the bound is only actually populated for compressed pages (see the
compact-payload test).

### W5 -- incremental append, 1M base + 5 x 200k rows (single-shot per state)

| rows | full rebuild ms | incremental ms | append used | appended rows |
|---:|---:|---:|---|---:|
| 1,000,000 | 770.2 | 823.1 | no (no base yet) | -- |
| 1,200,000 | 975.2 | 670.9 | yes | 200,000 |
| 1,400,000 | 1127.2 | 771.6 | yes | 200,000 |
| 1,600,000 | 1279.0 | 897.3 | yes | 200,000 |
| 1,800,000 | 1515.8 | 978.4 | yes | 200,000 |
| 2,000,000 | 1531.3 | 1030.5 | yes | 200,000 |

Cumulative over the six snapshots: 7198.8 ms full vs 5171.7 ms incremental
(28.2% saved). The saving is bounded by the final rewrite of the merged
snapshot into NFS and its payload hash; it grows with the base/append ratio,
not with the append size. Each published snapshot is read back once
(untimed) to attach real NFS counters: at 2M rows the readback reads
40,000,106 bytes as 42 zero-copy pages, the same through both cache roots.
The source CSV is generated, never committed: `manifest.json` (`w5_source`)
pins each snapshot's exact SHA-256 and size, its provenance, the scenario
parameters and the reproduce command.

## Where NFS really saves time and memory

- **The import and conversion stage disappears.** 8.38 s -> 0.99 s at 10M
  rows, 844 -> 105 ms at 1M, with identical compute afterwards (all seven
  W1 formats produce the same answer digest).
- **Memory.** A prepared NFS reopen needs no CSV/Arrow intermediate: peak
  RSS 1853 -> 1338 MB at 10M, 363 -> 227 MB at 1M, 596 -> 553 MB in W2,
  323 -> 228 MB in W3.
- **Reopen latency.** `nf.open` reads only the footer (1.4 ms in S21); the
  first column is available after ~12 ms, versus a full parse.
- **Streaming.** Block sequences keep memory bounded (188 vs 251 MB) and
  give an earlier first result.
- **Dictionary work.** TEXT stays codes + D values across save/open;
  group/filter/join never expand it to N strings.

## What did not pay off

- **Compact profile for reuse.** 4x smaller (14.7 vs 60.2 MB at 1M) but
  slower to reopen (281 vs 105 ms source) and slower overall (870 vs 683 ms).
  It pays for disk/transfer-bound storage, not for compute reuse.
- **Streaming for total runtime.** 873 vs 744 ms: the per-block chain setup
  costs more than it saves; it is justified by memory and first result only.
- **The managed cache's default content check at large sizes.** 2.66 s per
  open at 10M is real work; `verify="stat"` removes it but can miss a
  same-size same-mtime change (proved by a test).
- **Incremental append for small appends.** 28% cumulative, not 5x: the
  merged snapshot is written and hashed in full. It is not a mutable
  database and is not claimed as one.

## Reliability evidence

`tests/fast/test_nfs_cache.py` (80 tests) covers: same content at another
path hits; changed content, same size and restored mtime misses; changed
import parameters, conversion settings, NFS format version, NumFast version,
importer logic and cache logic each produce a different key; the stat fast
path is opt-in and provably weaker; external identity is used verbatim and
the loader is not called on a hit; prepare/open/check/info/clear round trips;
reopen in a new process; an interrupted write is never a valid entry;
missing, truncated, corrupt and non-JSON payloads/manifests are detected and
repaired; payload path escape is refused; 8 threads and 4 processes converge
on exactly one entry; clearing never touches user NFS files and refuses a
foreign directory; a non-empty unmarked directory is never adopted;
`max_bytes` evicts LRU; usage stats; incremental append equals a full
rebuild and is not used for a rewrite. The Guardian round added: wrong-typed
manifest JSON (cache_version, data_bytes, rows, columns, data_file,
last_access, created_at, access_count, key, key_fields, source) is a miss
that rebuilds and never crashes info/evict/clear; `open_entry` retries once
around a concurrent rename (and only once); the in-process lock registry is
pruned; `cache_clear` skips a locked entry and garbage-collects stale
staging from a killed process; `cache_bytes` bounds the page cache on a
compact payload (0 caches nothing, the limit holds, the answer is unchanged).
The second Guardian round added: a truly independent incremental-vs-rebuild
comparison with a divergence negative control; `cache_check` proven
read-only in both verify modes by a whole-tree fingerprint; manifest
read-modify-write serialised by the entry lock (threads, four processes on
one entry with a concurrent reader, four processes on different entries, a
killed lock holder recovered); and the explicit zero-budget `max_bytes`
semantics. The same 80 tests pass on Linux (WSL2 Ubuntu 24.04), which
executes the `fcntl.flock` branch and the POSIX `_fsync_dir` that Windows
never runs.

## Open items

- No cold-disk-read measurement: dropping the OS file cache on Windows
  needs admin tools. The best honest case is recorded instead
  (`first-read-fresh-process`, a hardlink path never opened in the session,
  explicitly `cold_disk_read: false`); the OS cache is never claimed to have
  been dropped.
- The cache is a Python-side facility. The NFS payload is readable by the
  independent JS reader, but the cache lifecycle itself has no Node/Browser
  implementation -- a filesystem-shaped cache does not map onto the browser
  storage sandbox without a separate design.
- No TTL by default: freshness is content-based, staleness is bounded by the
  size/LRU policy only.
- Lock files are intentionally never deleted (safe deletion needs a second
  lock); they are 1 byte per key ever used.
- The reader's decoded-page cache is per handle; a process-wide shared cache
  was not built (no measured need yet, and it must be bounded).
