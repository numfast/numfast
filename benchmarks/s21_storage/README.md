# S21 storage benchmarks

Reproducible measurements behind `_specs/numfast/S21_STORAGE_ADR.md` and
`S21_NFS_SNAPSHOT_FORMAT.md`. Every script writes JSON to `results/`; every
number in the ADR comes from those files.

## Files

```
common.py                 shared input, timing, peak-RSS and child-process plumbing
b1_h2o_pipeline.py        H2O 1e6 CSV -> NumFast -> save -> restore, all formats
b2_text_dictionary.py     2M-row TEXT/dictionary table, all formats
b3_series_time.py         10M int32 Series and 5M timestamp Series
b4_streaming.py           5M rows: monolithic vs 20-block stream read/write
b5_chunk_size.py          page-size, codec and byte-shuffle experiments
cross_platform.py         pure-Extension write/read for Windows <-> Linux checks
js/nfs_reader.mjs        independent JavaScript reader (Node and browser)
js/test_reader.mjs        checks golden files against that reader
js/test_reader_guards.mjs  CRC-valid mutations refused by name (checksums,
                          metadata_version, min_reader, required_features)
js/make_golden.py         generates the golden NFS v1 files + expected JSON
js/golden/                recorded golden files (small, checked in)
run_all.py                runs b1..b5 in independent processes
manifest.json             environment and input hashes of the recorded run
results/                  recorded JSON output
```

## Run

```bash
export PYTHONPATH="<numfast>/src:<dev-env>/app-builder"
python benchmarks/s21_storage/run_all.py --repeats 3
python benchmarks/s21_storage/js/make_golden.py
node benchmarks/s21_storage/js/test_reader.mjs
```

The H2O CSV is not in the repository. The scripts rebuild it once from the
committed S19 fixture (`benchmarks/s19_real_workloads/data/h2o_1e6`) into
`$S21_TMP` (default: the system temp dir) and record its SHA-256. The fixture
is the same logical table as the original H2O CSV; both hashes are in every
result file.

## Method

- Fixed seed 42 for every generated input.
- Medians of 3 repeats for in-process timings; the cold read and peak RSS are
  measured in a **fresh process** per format. The NumFast kernel is
  initialised *before* the cold timer starts (engine init is a separate cost,
  reported elsewhere).
- `peak_rss_mb` is the process high-water mark (`PeakWorkingSetSize` on
  Windows, `VmHWM` on Linux), never a sampled estimate.
- Copy accounting for NFS v1 is exact, from the reader: zero-copy pages (numpy
  views over the mmap) vs materialized pages (decompressed / decoded bytes).
- The oracle is the original in-memory Table/Series, never the format under
  test.

## Recorded results (2026-12-20, Windows 11, Python 3.14.6, numpy 2.5.1)

### b1 - H2O 1e6 x 9 (54.9 MB CSV), ms

| format | MB | write | cold read | warm read | open | first query | peak RSS |
|---|---:|---:|---:|---:|---:|---:|---:|
| CSV | 54.92 | 5414.5 | 843.5 | 823.9 | 0.0 | 637.6 | 273.3 |
| Parquet zstd | 15.60 | 1151.7 | 749.3 | 258.1 | 0.5 | 61.7 | 304.2 |
| Arrow IPC | 70.00 | 604.1 | 228.8 | 207.7 | 0.9 | 207.4 | 185.3 |
| NFS v1 Fast | 48.18 | 91.2 | 70.2 | 70.9 | 1.39 | 11.6 | 154.2 |
| NFS v1 Compact | 14.66 | 356.4 | 171.4 | 176.8 | 1.47 | 29.5 | 177.6 |
| legacy stream payload* (format removed) | 36.01 | 153.6 | 44.0 | 34.8 | 0.16 | n/a | 75.6 |

\* 8 raw arrays only: no validity, no dictionary reconstruction, no Table,
lossy int32 `v1/v2`. Not an equal competitor; see the ADR.

### b2 - 2M rows, TEXT dictionary D=50,000, ms

| format | MB | write | cold | warm | first query | peak RSS |
|---|---:|---:|---:|---:|---:|---:|
| CSV | 105.83 | 6142.9 | 1331.5 | 1379.4 | 1346.7 | 289.8 |
| Parquet | 33.63 | 695.5 | 982.3 | 469.3 | 477.6 | 372.1 |
| Arrow IPC | 79.79 | 150.1 | 346.3 | 329.9 | 336.9 | 233.0 |
| NFS v1 Fast | 33.40 | 66.4 | 73.9 | 76.8 | 42.4 | 128.7 |
| NFS v1 Compact | 24.02 | 290.6 | 166.7 | 164.3 | 60.0 | 163.7 |

### b3 - single-column Series, ms

| kind | format | MB | write | cold | warm |
|---|---|---:|---:|---:|---:|
| numeric 10M int32 | npy | 40.00 | 50.0 | 26.3 | 31.1 |
| numeric 10M int32 | CSV | 63.66 | 5319.4 | 931.9 | 919.5 |
| numeric 10M int32 | Parquet | 13.08 | 897.5 | 598.6 | 118.5 |
| numeric 10M int32 | Arrow IPC | 40.00 | 542.9 | 58.6 | 53.7 |
| numeric 10M int32 | NFS v1 Fast | 40.01 | 77.9 | 54.4 | 52.1 |
| numeric 10M int32 | NFS v1 Compact | 10.10 | 373.1 | 131.2 | 131.6 |
| time 5M timestamps | npy | 40.00 | 52.5 | 27.3 | 27.9 |
| time 5M timestamps | Parquet | 11.50 | 826.9 | 207.3 | 181.2 |
| time 5M timestamps | Arrow IPC | 40.00 | 544.4 | 88.8 | 78.3 |
| time 5M timestamps | NFS v1 Fast | 40.01 | 79.1 | 51.3 | 51.0 |
| time 5M timestamps | NFS v1 Compact | 7.99 | 552.6 | 236.3 | 220.2 |

### b4 - streaming, 5M rows, 250,000-row blocks, ms

| layout | MB | write | first block | full pass | peak RSS |
|---|---:|---:|---:|---:|---:|
| monolithic Fast | 80.02 | 143.8 | 104.4 | 102.9 | 217.3 |
| monolithic Compact | 39.47 | 649.9 | 301.2 | 294.7 | 264.4 |
| stream Fast (20 blocks) | 80.03 | 145.8 | **4.0** | 76.6 | **141.0** |
| stream Compact (20 blocks) | 39.61 | 671.8 | **16.5** | 280.1 | 175.5 |

### b5 - page size / codec, 2M rows, ms

| profile | page KiB | MB | write | open | read | lazy column |
|---|---:|---:|---:|---:|---:|---:|
| Fast | 64 | 32.117 | 79.1 | 3.80 | 51.3 | 16.9 |
| Fast | 256 | 32.043 | 66.9 | 1.81 | 43.8 | 12.4 |
| **Fast** | **1024** | **32.024** | **60.3** | **1.07** | **42.6** | **12.1** |
| Fast | 4096 | 32.019 | 59.3 | 1.00 | 43.3 | 12.9 |
| Compact | 64 | 17.820 | 225.2 | 3.80 | 175.2 | 53.6 |
| Compact | 256 | 17.332 | 236.8 | 1.87 | 142.5 | 42.5 |
| **Compact** | **1024** | **16.743** | **280.0** | **1.27** | **123.1** | **32.3** |
| Compact | 4096 | 16.748 | 251.0 | 1.09 | 115.2 | 32.2 |

Codec sweep at 1 MiB, identical input: Zstandard 16.743 MB / 270.6 ms write /
121.4 ms read; LZ4 18.227 MB / 269.6 / 132.0; zlib 16.677 MB / 1125.8 / 137.8.
The writer chose zstd on all 34 pages by default; with LZ4 requested it chose
LZ4 on 33 pages and left 1 uncompressed (compression did not pay there).

## Cross-language and cross-platform

- `js/test_reader.mjs` reads the Python-written golden files with an
  independent JavaScript implementation: PASS on Node 26 (Windows) and Node 18
  (WSL Ubuntu 24.04), for both the Fast file and a zlib Compact file with
  6 columns (TEXT dictionary, int64, timestamp, bool, nulls) and 4 blocks.
- `js/test_reader_guards.mjs` pins the reader's policy checks: header,
  trailer and footer CRC-32, header/footer `metadata_version`, a future
  `min_reader`, an unknown required feature and the footer stored/raw size
  limits are each refused by name from a CRC-valid mutation (Node).
- `js/test_reader_browser.mjs` runs the same reader in Chromium 149 via
  Playwright over HTTP, with the browser's `DecompressionStream` for zlib:
  PASS for both golden files.
- `cross_platform.py`: a file written on Windows read on Linux and vice versa
  gives the same canonical SHA-256
  `81026417ceb287afe88f34bb8db4bff5d7d12a0630896028c28db290d1014661`.
  Fast-profile files are byte-identical across the two OSes for the same
  writer version (`created_by.version` is part of the footer)
  (`1ded10ab858b62b30b5a7d9e7a7489bff6ba1c5d6ca80ee4fd70b4b1adcabb14`).
  Compact files are logically identical but not byte-identical: zlib builds
  differ between the two systems. That is compression, not the format.
