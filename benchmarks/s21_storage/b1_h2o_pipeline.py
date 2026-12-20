# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""S21 b1: H2O 1e6 CSV -> NumFast -> save -> restore, every format.

    python benchmarks/s21_storage/b1_h2o_pipeline.py --repeats 3

Measured per format: file size, write time, cold read (fresh process, with
peak RSS), warm read, open-only latency, time to first query (open + one
lazy column), full time to result, and the NFS v1 copy statistics. CSV is
the baseline; Parquet and Arrow IPC are the exchange/analytics comparison.

The H2O CSV is rebuilt from the committed S19 fixture because the original
file lives outside the repository; both SHAs are recorded in the result.
"""

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common  # noqa: E402

FORMATS = ("csv", "parquet", "arrow-ipc", "nfs-fast", "nfs-compact")
LAZY_COL = "v3"
_CSV_SCHEMA = {"id1": "text", "id2": "text", "id3": "text",
               "id4": "int32", "id5": "int32", "id6": "int32",
               "v1": "float64", "v2": "float64", "v3": "float64"}
_H2O_FIXTURE = common.FIXTURE


def _paths():
    d = common.TMP / "b1"
    d.mkdir(parents=True, exist_ok=True)
    return {
        "csv": d / "h2o.csv",
        "parquet": d / "h2o.parquet",
        "arrow-ipc": d / "h2o.arrow",
        "nfs-fast": d / "h2o-fast.nfs",
        "nfs-compact": d / "h2o-compact.nfs",
    }


def _make_table(csv, limit=0):
    import numfast as nf
    t = nf.from_csv(str(csv), schema=_CSV_SCHEMA)
    if limit:
        t = nf.app().query(t).limit(int(limit)).compile()
    return t


def _fixture_v3_sum():
    return float(np.fromfile(_H2O_FIXTURE / "v3.f64.bin",
                             dtype=np.float64).sum())


def _write(fmt, table, path, csv, limit=0):
    import numfast as nf
    if fmt == "csv":
        nf.to_pandas(table).to_csv(path, index=False)
    elif fmt == "parquet":
        import pyarrow.parquet as pq
        pq.write_table(nf.to_arrow(table), path, compression="zstd")
    elif fmt == "arrow-ipc":
        import pyarrow as pa
        import pyarrow.ipc as ipc
        arrow = nf.to_arrow(table)
        with pa.OSFile(str(path), "wb") as fh:
            with ipc.new_file(fh, arrow.schema) as w:
                w.write_table(arrow)
    elif fmt.startswith("nfs-"):
        nf.save(table, str(path), profile=fmt.split("-", 1)[1])
    else:
        raise ValueError(fmt)


def _open(fmt, path):
    """Open only (metadata), -> None. The handle is closed inside the call."""
    import numfast as nf
    if fmt == "csv":
        return None
    if fmt == "parquet":
        import pyarrow.parquet as pq
        pf = pq.ParquetFile(str(path))
        pf.close()
        return None
    if fmt == "arrow-ipc":
        import pyarrow as pa
        import pyarrow.ipc as ipc
        src = pa.memory_map(str(path), "rb")
        try:
            ipc.open_file(src)
        finally:
            src.close()
        return None
    if fmt.startswith("nfs-"):
        h = nf.get_kernel().alias["nfs_snapshot_open"](str(path))
        nf.get_kernel().alias["nfs_snapshot_close"](h)
        return None
    raise ValueError(fmt)


def _read(fmt, path, columns=None):
    """Read all (or one column) -> result; closes handles it owns."""
    import numfast as nf
    if fmt == "csv":
        sch = (_CSV_SCHEMA if columns is None
               else {c: _CSV_SCHEMA[c] for c in columns})
        return nf.from_csv(str(path), columns=columns, schema=sch)
    if fmt == "parquet":
        return nf.from_parquet(str(path), columns=columns)
    if fmt == "arrow-ipc":
        import pyarrow as pa
        import pyarrow.ipc as ipc
        with pa.memory_map(str(path), "rb") as src:
            t = nf.from_arrow(ipc.open_file(src).read_all())
        if columns:
            return nf.Table(nf.get_kernel(), {c: t.column(c) for c in columns})
        return t
    if fmt.startswith("nfs-"):
        return nf.open(str(path), columns=columns)
    raise ValueError(fmt)


def _check_read(fmt, got, oracle):
    if isinstance(got, dict):
        got = got["v3"]
    else:
        got = got.column("v3") if hasattr(got, "column") else got
    assert np.array_equal(np.asarray(got._values), oracle.column("v3")._values,
                          equal_nan=True)
    assert (got._validity is None) == (oracle.column("v3")._validity is None)


def _nfs_stats(fmt, path):
    if not fmt.startswith("nfs-"):
        return None
    import numfast as nf
    a = nf.get_kernel().alias
    h = a["nfs_snapshot_open"](str(path))
    info = a["nfs_snapshot_info"](h)
    a["nfs_snapshot_close"](h)
    st = info["stats"]
    return {k: st[k] for k in ("page_reads", "bytes_read",
                              "bytes_decompressed", "zero_copy_pages",
                              "materialized_pages", "bytes_materialized")}


def child(case, repeats, limit):
    csv = common.h2o_csv()
    paths = _paths()
    if case.startswith("write-"):
        fmt = case[len("write-"):]
        oracle = _make_table(csv, limit)
        t, times, _ = common.timed(lambda: _write(fmt, oracle, paths[fmt], csv,
                                                 limit), repeats=1)
        common.child_emit({
            "case": case, "write_ms": t, "file_bytes": common.file_bytes(paths[fmt]),
            "sha256": common.sha256_file(paths[fmt]),
            "peak_rss_mb": round(common.peak_rss_mb(), 1), "repeats": 1})
        return
    if case.startswith("cold-"):
        fmt = case[len("cold-"):]
        import numfast as nf
        nf.get_kernel()  # one-time runtime init, outside the measured span
        t = time.perf_counter()
        got = _read(fmt, paths[fmt])
        ms = (time.perf_counter() - t) * 1000
        # A cheap oracle, without ingesting the CSV in the measured process:
        # the fixture's buffers are the same data.
        want_rows = int(limit) if limit else 1_000_000
        col = got.column("v3") if hasattr(got, "column") else got
        got_sum = float(np.asarray(col._values, dtype=np.float64).sum())
        assert len(col) == want_rows
        want = _fixture_v3_sum()
        if not limit:
            assert abs(got_sum - want) <= abs(want) * 1e-12, (got_sum, want)
        common.child_emit({
            "case": case, "cold_read_ms": ms,
            "peak_rss_mb": round(common.peak_rss_mb(), 1),
            "nfs_copy": (getattr(got, "_nfs_stats", None)
                          if fmt.startswith("nfs-") else None),
            "repeats": 1})
        return
    if case == "ingest":
        t, times, _ = common.timed(lambda: _make_table(csv), repeats)
        common.child_emit({"case": case, "ingest_ms": t, "runs": times,
                           "peak_rss_mb": round(common.peak_rss_mb(), 1)})
        return
    raise SystemExit(f"unknown case {case!r}")


def parent(repeats, limit):
    csv = common.h2o_csv()
    src = common.h2o_source_meta(csv)
    print(f"input: {csv} rows={src['rows']} sha256={src['csv_sha256']}")
    ingest_ms, ingest_runs, table = common.timed(
        lambda: _make_table(csv, limit), repeats=repeats)
    print(f"CSV -> NumFast: {ingest_ms:.1f} ms (median of {repeats})")
    rows = []
    for fmt in FORMATS:
        p = _paths()[fmt]
        w = common.run_child(Path(__file__), f"write-{fmt}", ("--limit", limit))
        c = common.run_child(Path(__file__), f"cold-{fmt}", ("--limit", limit))
        _check_read(fmt, _read(fmt, p), table)
        warm_ms, warm_runs, _ = common.timed(
            lambda: _read(fmt, p), repeats=repeats)
        open_ms, _, _ = common.timed(lambda: _open(fmt, p), repeats=repeats)
        lazy_ms, _, _ = common.timed(
            lambda: _read(fmt, p, columns=[LAZY_COL]), repeats=repeats)
        rows.append({
            "format": fmt,
            "file_bytes": w["file_bytes"],
            "write_ms": w["write_ms"],
            "cold_read_ms": c["cold_read_ms"],
            "warm_read_ms": warm_ms,
            "open_ms": open_ms,
            "first_query_ms": lazy_ms,
            "full_time_to_result_ms": warm_ms,
            "peak_rss_write_mb": w["peak_rss_mb"],
            "peak_rss_read_mb": c["peak_rss_mb"],
            "nfs_copy": c["nfs_copy"],
            "write_sha256": w["sha256"],
        })
        print(common.table_markdown([rows[-1]], list(rows[-1])[:10]))
    out = {"stage": "S21", "benchmark": "b1_h2o_pipeline",
           "input": src, "ingest_ms": ingest_ms, "ingest_runs": ingest_runs,
           "env": common.env_meta(), "formats": rows,
           "notes": "cold/open/first/full are fresh-process or fresh-handle "
                    "measurements; warm is repeated in one process; RSS is the "
                    "process high-water mark of the child."}
    common.write_json(common.RESULTS / "b1_h2o_pipeline.json", out)
    print(common.table_markdown(
        [{"format": r["format"], "MB": r["file_bytes"] / 1e6,
          "write": r["write_ms"], "cold": r["cold_read_ms"],
          "warm": r["warm_read_ms"], "open": r["open_ms"],
          "first": r["first_query_ms"], "rss_read": r["peak_rss_read_mb"]}
         for r in rows],
        ["format", "MB", "write", "cold", "warm", "open", "first", "rss_read"]))


def main(argv=None):
    ap = common.case_parser(__doc__)
    args = ap.parse_args(argv)
    if args.case:
        child(args.case, args.repeats, args.limit)
    else:
        parent(args.repeats, args.limit)


if __name__ == "__main__":
    main()
