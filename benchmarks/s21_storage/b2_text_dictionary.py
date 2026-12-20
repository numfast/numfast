# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""S21 b2: a large TEXT/dictionary table through every format.

    2,000,000 rows, one high-cardinality dictionary column (D=50,000),
    one int32 measure, one float64 measure -- the shape where a text
    restore either keeps its codes+sidecar or re-encodes a million rows.

Measures size, write, cold read (fresh process, peak RSS), warm read,
metadata open, and lazy single-column read. The oracle is the original
Table, column by column.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

FORMATS = ("csv", "parquet", "arrow-ipc", "nfs-fast", "nfs-compact")
N, D = 2_000_000, 50_000
_SCHEMA = {"customer": "text", "amount": "int32", "score": "float64"}


def _table(n=N, d=D):
    import numfast as nf
    import pyarrow as pa
    rng = np.random.default_rng(common.SEED)
    codes = rng.integers(0, d, n).astype(np.int32)
    vals = [f"customer-{i:06d}-region{i % 97}" for i in range(d)]
    text = nf.from_arrow(
        pa.DictionaryArray.from_arrays(pa.array(codes), pa.array(vals)),
        names="customer")
    amount = nf.from_numpy(rng.integers(-10 ** 6, 10 ** 6, n).astype(np.int32),
                          name="amount")
    score = nf.from_numpy(rng.standard_normal(n), name="score")
    return nf.Table(nf.get_kernel(), {"customer": text, "amount": amount,
                                     "score": score})


def _paths():
    d = common.TMP / "b2"
    d.mkdir(parents=True, exist_ok=True)
    return {f: d / ("text." + {"csv": "csv", "parquet": "parquet",
                              "arrow-ipc": "arrow", "nfs-fast": "fast.nfs",
                              "nfs-compact": "compact.nfs"}[f])
            for f in FORMATS}


def child(case):
    import numfast as nf
    paths = _paths()
    if case.startswith("write-"):
        fmt = case[len("write-"):]
        t = _table()
        ms, _, _ = common.timed(
            lambda: common.write_any(fmt, t, paths[fmt]), repeats=1)
        common.child_emit({"case": case, "write_ms": ms,
                           "file_bytes": common.file_bytes(paths[fmt]),
                           "sha256": common.sha256_file(paths[fmt]),
                           "peak_rss_mb": round(common.peak_rss_mb(), 1)})
        return
    if case.startswith("cold-"):
        fmt = case[len("cold-"):]
        nf.get_kernel()
        import time
        t0 = time.perf_counter()
        got = common.read_any(fmt, paths[fmt], schema=_SCHEMA)
        ms = (time.perf_counter() - t0) * 1000
        assert len(got) == N
        assert got.column("customer")._sidecar["values"] is not None
        common.child_emit({
            "case": case, "cold_read_ms": ms,
            "peak_rss_mb": round(common.peak_rss_mb(), 1),
            "nfs_copy": (getattr(got, "_nfs_stats", None)
                          if fmt.startswith("nfs-") else None)})
        return
    raise SystemExit(f"unknown case {case!r}")


def parent(repeats):
    table = _table()
    paths = _paths()
    rows = []
    for fmt in FORMATS:
        w = common.run_child(Path(__file__), f"write-{fmt}")
        c = common.run_child(Path(__file__), f"cold-{fmt}")
        common.check_table(common.read_any(fmt, paths[fmt], schema=_SCHEMA),
                           table)
        warm, _, _ = common.timed(
            lambda: common.read_any(fmt, paths[fmt], schema=_SCHEMA), repeats)
        open_ms, _, _ = common.timed(lambda: common.open_any(fmt, paths[fmt]),
                                     repeats)
        lazy, _, _ = common.timed(
            lambda: common.read_any(fmt, paths[fmt], columns=["customer"],
                                    schema={"customer": "text"}), repeats)
        rows.append({
            "format": fmt, "file_bytes": w["file_bytes"],
            "write_ms": w["write_ms"], "cold_read_ms": c["cold_read_ms"],
            "warm_read_ms": warm, "open_ms": open_ms,
            "first_query_ms": lazy, "full_time_to_result_ms": warm,
            "peak_rss_write_mb": w["peak_rss_mb"],
            "peak_rss_read_mb": c["peak_rss_mb"],
            "nfs_copy": c["nfs_copy"], "write_sha256": w["sha256"]})
    out = {"stage": "S21", "benchmark": "b2_text_dictionary",
           "input": {"rows": N, "dictionary": D, "seed": common.SEED},
           "env": common.env_meta(), "formats": rows}
    common.write_json(common.RESULTS / "b2_text_dictionary.json", out)
    print(common.table_markdown(
        [{"format": r["format"], "MB": r["file_bytes"] / 1e6,
          "write": r["write_ms"], "cold": r["cold_read_ms"],
          "warm": r["warm_read_ms"], "lazy": r["first_query_ms"],
          "rss": r["peak_rss_read_mb"]} for r in rows],
        ["format", "MB", "write", "cold", "warm", "lazy", "rss"]))


def main(argv=None):
    ap = common.case_parser(__doc__)
    args = ap.parse_args(argv)
    if args.case:
        child(args.case)
    else:
        parent(args.repeats)


if __name__ == "__main__":
    main()
