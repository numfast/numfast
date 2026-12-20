# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""S21 b3: numeric Series and a time series, single column.

    numeric : 10,000,000 int32 values (random walk)
    time    :  5,000,000 timestamps (int64 microseconds, irregular but
               increasing) -- the case where exact unit/type metadata and a
               delta-friendly layout matter

Formats: .npy (raw baseline, no metadata), CSV (numeric only: CSV has no
timestamp type), Parquet, Arrow IPC, NFS v1 Fast and Compact. Measures size,
write, cold read (fresh process, peak RSS), warm read and metadata open.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

KINDS = ("numeric", "time")
FORMATS = {"numeric": ("npy", "csv", "parquet", "arrow-ipc",
                       "nfs-fast", "nfs-compact"),
           "time": ("npy", "parquet", "arrow-ipc", "nfs-fast",
                    "nfs-compact")}
N = {"numeric": 10_000_000, "time": 5_000_000}
NAME = {"numeric": "value", "time": "ts"}
_SUFFIX = {"npy": "npy", "csv": "csv", "parquet": "parquet",
           "arrow-ipc": "arrow", "nfs-fast": "fast.nfs",
           "nfs-compact": "compact.nfs"}


def _series(kind, n=None):
    import numfast as nf
    n = int(n or N[kind])
    rng = np.random.default_rng(common.SEED)
    if kind == "numeric":
        steps = rng.integers(-3, 4, n, dtype=np.int64)
        vals = np.cumsum(steps).astype(np.int32)
        return nf.from_numpy(vals, name="value")
    steps = rng.integers(1, 1000, n, dtype=np.int64)
    ts = np.cumsum(steps) + 1_600_000_000_000_000
    return nf.from_numpy(ts.view("datetime64[us]"), name="ts")


def _paths(kind):
    d = common.TMP / "b3"
    d.mkdir(parents=True, exist_ok=True)
    return {f: d / f"{kind}.{_SUFFIX[f]}" for f in FORMATS[kind]}


def _write(kind, fmt, s, path):
    import numfast as nf
    if fmt == "npy":
        np.save(path, np.asarray(s._values))
    elif fmt == "csv":
        import pandas as pd
        pd.DataFrame({s.name: np.asarray(s._values)}).to_csv(path, index=False)
    elif fmt == "parquet":
        import pyarrow as pa
        import pyarrow.parquet as pq
        pq.write_table(pa.table({s.name: nf.to_arrow(s)}), path,
                       compression="zstd")
    elif fmt == "arrow-ipc":
        import pyarrow as pa
        import pyarrow.ipc as ipc
        arrow = nf.to_arrow(s)
        with pa.OSFile(str(path), "wb") as fh:
            with ipc.new_file(fh, pa.schema([pa.field(s.name, arrow.type)])) as w:
                w.write_batch(pa.record_batch([arrow], names=[s.name]))
    elif fmt.startswith("nfs-"):
        nf.save(s, str(path), profile=fmt.split("-", 1)[1])
    else:
        raise ValueError(fmt)


def _read(kind, fmt, path):
    import numfast as nf
    if fmt == "npy":
        return np.load(path)
    if fmt == "csv":
        return np.asarray(nf.from_csv(str(path)).column("value")._values)
    if fmt == "parquet":
        return np.asarray(nf.from_parquet(str(path)).column(
            NAME[kind])._values)
    if fmt == "arrow-ipc":
        import pyarrow as pa
        import pyarrow.ipc as ipc
        with pa.memory_map(str(path), "rb") as src:
            t = nf.from_arrow(ipc.open_file(src).read_all())
        return np.asarray(t.column(t.names[0])._values)
    if fmt.startswith("nfs-"):
        return np.asarray(nf.open(str(path))._values)
    raise ValueError(fmt)


def _open(kind, fmt, path):
    import numfast as nf
    if fmt.startswith("nfs-"):
        h = nf.get_kernel().alias["nfs_snapshot_open"](str(path))
        nf.get_kernel().alias["nfs_snapshot_close"](h)
        return None
    return common.open_any(fmt, path)


def child(case):
    import numfast as nf
    kind, phase, fmt = case.split(":", 2)
    paths = _paths(kind)
    if phase == "write":
        s = _series(kind)
        ms, _, _ = common.timed(lambda: _write(kind, fmt, s, paths[fmt]),
                                repeats=1)
        common.child_emit({"case": case, "write_ms": ms,
                           "file_bytes": common.file_bytes(paths[fmt]),
                           "peak_rss_mb": round(common.peak_rss_mb(), 1)})
        return
    if phase == "cold":
        nf.get_kernel()
        import time
        t0 = time.perf_counter()
        stats = None
        if fmt.startswith("nfs-"):
            obj = nf.open(paths[fmt])
            stats = getattr(obj, "_nfs_stats", None)
            got = np.asarray(obj._values)
        else:
            got = _read(kind, fmt, paths[fmt])
        ms = (time.perf_counter() - t0) * 1000
        want = np.asarray(_series(kind)._values)
        assert len(got) == len(want)
        assert np.array_equal(got, want), (str(got[:8]), str(want[:8]))
        common.child_emit({"case": case, "cold_read_ms": ms,
                           "peak_rss_mb": round(common.peak_rss_mb(), 1),
                           "nfs_copy": stats})
        return
    raise SystemExit(f"unknown case {case!r}")


def parent(repeats):
    rows = []
    for kind in KINDS:
        paths = _paths(kind)
        for fmt in FORMATS[kind]:
            w = common.run_child(Path(__file__), f"{kind}:write:{fmt}")
            c = common.run_child(Path(__file__), f"{kind}:cold:{fmt}")
            warm, _, _ = common.timed(lambda: _read(kind, fmt, paths[fmt]),
                                      repeats)
            open_ms, _, _ = common.timed(lambda: _open(kind, fmt, paths[fmt]),
                                         repeats)
            rows.append({
                "kind": kind, "format": fmt, "file_bytes": w["file_bytes"],
                "write_ms": w["write_ms"], "cold_read_ms": c["cold_read_ms"],
                "warm_read_ms": warm, "open_ms": open_ms,
                "full_time_to_result_ms": warm,
                "peak_rss_write_mb": w["peak_rss_mb"],
                "peak_rss_read_mb": c["peak_rss_mb"],
                "nfs_copy": c["nfs_copy"]})
            print(rows[-1])
    out = {"stage": "S21", "benchmark": "b3_series_time",
           "input": {"rows": N, "seed": common.SEED,
                     "time_unit": "us", "note": "child write/read processes "
                     "use the full N rows (the cold-read child asserts against "
                     "the full Series); parent timings reuse those files"},
           "env": common.env_meta(), "results": rows}
    common.write_json(common.RESULTS / "b3_series_time.json", out)
    print(common.table_markdown(
        [{"kind": r["kind"], "format": r["format"], "MB": r["file_bytes"] / 1e6,
          "write": r["write_ms"], "cold": r["cold_read_ms"],
          "warm": r["warm_read_ms"], "open": r["open_ms"],
          "rss": r["peak_rss_read_mb"]} for r in rows],
        ["kind", "format", "MB", "write", "cold", "warm", "open", "rss"]))


def main(argv=None):
    ap = common.case_parser(__doc__)
    args = ap.parse_args(argv)
    if args.case:
        child(args.case)
    else:
        parent(args.repeats)


if __name__ == "__main__":
    main()
