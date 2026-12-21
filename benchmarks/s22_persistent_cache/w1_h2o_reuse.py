# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""S22 W1: one H2O table, many repeated runs -- where preparation pays.

The full pipeline is measured from the SOURCE to a finished compute result,
in a fresh process for every run (so peak RSS is that run's own):

    csv         CSV -> nf.from_csv -> 3 groupby queries -> materialize
    parquet     Parquet -> nf.from_parquet -> queries
    arrow-ipc   Arrow IPC -> nf.from_arrow -> queries
    nfs-fast    CSV -> NFS (built once) -> nf.open -> queries
    nfs-compact same, compact profile
    cache-fast  nf.cache_open(CSV) (content check + prepared open) -> queries
    cache-stat  same with verify="stat" (no re-hash; opt-in trust)

The parent also measures the one-time build of every prepared format and
computes the break-even reuse count against the CSV-every-run baseline:

    N* = ceil(build_ms / (csv_run_ms - prepared_run_ms))

with the initial write cost NOT hidden.

Repeats: ``--repeat-sweep 1,2,5,10,20`` measures max(sweep) fresh-process
runs per format and reports every requested point as the median over the
first N of those runs (nested points from one session; all raw runs stay in
the artifact). NFS page-copy counters are read from the handle that actually
served this run's compute, never from a second idle handle.

Cold-ish case: Windows cannot drop the OS file cache without admin tools, so
``cold_start`` records the best honest thing -- a fresh process reading a
path never opened in this session (a hardlink) -- labelled exactly as
first-read-fresh-process, never as a cold disk read.

    python w1_h2o_reuse.py --rows 1000000 --repeat-sweep 1,2,5,10,20
    python w1_h2o_reuse.py --rows 10000000 --queries 1 --repeat-sweep 1,2,5,10,20
"""

import math
import os
import sys
import time
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

FORMATS = ("csv", "parquet", "arrow-ipc", "nfs-fast", "nfs-compact",
           "cache-fast", "cache-stat")
PREPARED = ("parquet", "arrow-ipc", "nfs-fast", "nfs-compact",
            "cache-fast", "cache-stat")
#: Formats whose reopen goes through the NFS reader (counters apply).
NFS_FORMATS = ("nfs-fast", "nfs-compact", "cache-fast", "cache-stat")
#: Metrics whose repeat-count sweep is reported.
SWEEP_METRICS = ("source_ms", "first_query_pass_ms", "first_result_ms",
                 "warm_query_pass_ms", "total_ms", "peak_rss_mb")


def _paths(rows):
    d = common.TMP / f"w1_{rows}"
    d.mkdir(parents=True, exist_ok=True)
    return {
        "csv": common.h2o_csv(rows),
        "parquet": d / "h2o.parquet",
        "arrow-ipc": d / "h2o.arrow",
        "nfs-fast": d / "h2o-fast.nfs",
        "nfs-compact": d / "h2o-compact.nfs",
        "cache": d / "cache",
    }


def _queries(n):
    return tuple(list(common.QUERIES)[:max(1, int(n))])


def _fmt_profile(fmt):
    return fmt.split("-", 1)[1] if fmt.startswith("nfs-") else "fast"


def _read_source(fmt, paths):
    """(table, source_ms) for one run: the preparation each format needs."""
    import numfast as nf
    t0 = time.perf_counter()
    if fmt == "csv":
        t = nf.from_csv(str(paths["csv"]), schema=common.CSV_SCHEMA)
    elif fmt == "parquet":
        t = nf.from_parquet(str(paths["parquet"]))
    elif fmt == "arrow-ipc":
        import pyarrow as pa
        import pyarrow.ipc as ipc
        with pa.memory_map(str(paths["arrow-ipc"]), "rb") as src:
            t = nf.from_arrow(ipc.open_file(src).read_all())
    elif fmt.startswith("nfs-"):
        t = nf.open(str(paths[fmt]))
    elif fmt == "cache-fast":
        t = nf.cache_open(str(paths["csv"]), cache_dir=str(paths["cache"]),
                          import_params={"schema": common.CSV_SCHEMA})
    elif fmt == "cache-stat":
        t = nf.cache_open(str(paths["csv"]), cache_dir=str(paths["cache"]),
                          import_params={"schema": common.CSV_SCHEMA},
                          verify="stat")
    else:
        raise ValueError(fmt)
    return t, (time.perf_counter() - t0) * 1000.0


def _build(fmt, paths, rows):
    """One-time creation of the prepared artifact; (ms, bytes, detail)."""
    import numfast as nf
    t0 = time.perf_counter()
    if fmt == "parquet":
        import pyarrow.parquet as pq
        t = nf.from_csv(str(paths["csv"]), schema=common.CSV_SCHEMA)
        pq.write_table(nf.to_arrow(t), str(paths["parquet"]),
                       compression="zstd")
    elif fmt == "arrow-ipc":
        import pyarrow as pa
        import pyarrow.ipc as ipc
        t = nf.from_csv(str(paths["csv"]), schema=common.CSV_SCHEMA)
        arrow = nf.to_arrow(t)
        with pa.OSFile(str(paths["arrow-ipc"]), "wb") as fh:
            with ipc.new_file(fh, arrow.schema) as w:
                w.write_table(arrow)
    elif fmt.startswith("nfs-"):
        t = nf.from_csv(str(paths["csv"]), schema=common.CSV_SCHEMA)
        nf.save(t, str(paths[fmt]), profile=_fmt_profile(fmt),
                block_rows=262144)
    elif fmt.startswith("cache-"):
        e = nf.prepare(str(paths["csv"]), cache_dir=str(paths["cache"]),
                       import_params={"schema": common.CSV_SCHEMA},
                       force=True)
        return ((time.perf_counter() - t0) * 1000.0, e["bytes"],
                {"key": e["key"], "hit": e["hit"]})
    else:
        raise ValueError(fmt)
    path = paths[fmt]
    return ((time.perf_counter() - t0) * 1000.0,
            common.file_bytes(path) if Path(path).is_file() else 0, {})


def _cache_payload(paths):
    """Payload path of the prepared cache entry, without opening the data."""
    import numfast as nf
    info = nf.cache_info(str(paths["cache"]), entries=True, limit=1)
    rows = info.get("entries") or []
    if not rows:
        raise RuntimeError("no cache entry to cold-read; build cache-fast first")
    return Path(rows[0]["payload"])


def child(case, rows, queries):
    import numfast as nf
    nf.get_kernel()
    fmt, phase = case.split(":", 1)
    paths = _paths(rows)
    qs = _queries(queries)
    if phase == "build":
        ms, size, detail = _build(fmt, paths, rows)
        common.child_emit({"case": case, "build_ms": ms, "bytes": size,
                           "detail": detail,
                           "peak_rss_mb": round(common.peak_rss_mb(), 1)})
        return
    if phase == "run":
        table, source_ms = _read_source(fmt, paths)
        first_ms, per, nrows = common.run_queries(table, qs)
        # A second pass in the same process: the warm number, reported
        # separately from the fresh-process one.
        warm_ms, _, _ = common.run_queries(table, qs)
        out = {"case": case, "rows": len(table), "source_ms": source_ms,
               "first_query_pass_ms": first_ms,
               "first_result_ms": source_ms + per[qs[0]],
               "per_query_ms": per, "answer_rows": nrows,
               "answer_sha": common.answer_sha(
                   common.query_answer(table, qs[0])),
               "warm_query_pass_ms": warm_ms,
               "total_ms": source_ms + first_ms,
               "peak_rss_mb": round(common.peak_rss_mb(), 1),
               "nfs": common.nfs_stats_of(table),
               "page_cache": common.page_cache_of(table),
               "os_cache": common.OS_CACHE_LABEL}
        common.child_emit(out)
        return
    if phase == "cold":
        # The best cold-ish case available on Windows: a fresh process opens a
        # path that was never opened in this session. A hardlink is a new name
        # for the same bytes and reads no data to create. The OS cache is not
        # dropped -- this is NOT a cold disk read and is labelled as such.
        if fmt == "nfs-fast":
            src = paths["nfs-fast"]
        elif fmt == "cache-payload":
            src = _cache_payload(paths)
        else:
            raise ValueError(fmt)
        link = src.with_name(f"first-read-{uuid.uuid4().hex[:12]}{src.suffix}")
        os.link(src, link)
        try:
            t0 = time.perf_counter()
            table = nf.open(str(link))
            open_ms = (time.perf_counter() - t0) * 1000.0
            first_ms, per, nrows = common.run_queries(table, qs)
            out = {"case": case, "label": common.FIRST_READ_LABEL,
                   "cold_disk_read": False, "os_cache": "not-dropped",
                   "path_kind": "hardlink (new name, same bytes)",
                   "source_ms": open_ms,
                   "first_query_pass_ms": first_ms,
                   "total_ms": open_ms + first_ms,
                   "rows": len(table), "answer_rows": nrows,
                   "answer_sha": common.answer_sha(
                       common.query_answer(table, qs[0])),
                   "nfs": common.nfs_stats_of(table),
                   "peak_rss_mb": round(common.peak_rss_mb(), 1)}
        finally:
            link.unlink()
        common.child_emit(out)
        return
    raise SystemExit(f"unknown case {case!r}")


def _breakeven(build_ms, baseline_ms, prepared_ms):
    saved = baseline_ms - prepared_ms
    if saved <= 0:
        return None
    return max(1, int(math.ceil(build_ms / saved)))


def parent(rows, points, queries):
    script = Path(__file__)
    qs = _queries(queries)
    common.h2o_csv(rows)  # ensure the CSV exists before any build
    nmax = max(points)
    rows_out = []
    cache_build = None
    for fmt in FORMATS:
        build = {"build_ms": 0.0, "bytes": None, "peak_rss_mb": None}
        if fmt in PREPARED and fmt != "cache-stat":
            b = common.run_child(script, f"{fmt}:build",
                                 ["--rows", rows, "--queries", queries])
            build = {"build_ms": b["build_ms"], "bytes": b["bytes"],
                     "peak_rss_mb": b["peak_rss_mb"], "detail": b["detail"]}
            if fmt == "cache-fast":
                cache_build = build
        elif fmt == "cache-stat":
            # Same prepared entry as cache-fast: no second initial write.
            build = dict(cache_build, shared_with="cache-fast")
        runs = [common.run_child(script, f"{fmt}:run",
                                 ["--rows", rows, "--queries", queries])
                for _ in range(nmax)]
        pick = lambda k: common.median([r[k] for r in runs])  # noqa: E731
        row = {"format": fmt, "rows": rows, "queries": list(qs),
               "build_ms": build["build_ms"], "bytes": build["bytes"],
               "source_ms": pick("source_ms"),
               "first_query_pass_ms": pick("first_query_pass_ms"),
               "first_result_ms": pick("first_result_ms"),
               "warm_query_pass_ms": pick("warm_query_pass_ms"),
               "total_ms": pick("total_ms"),
               "peak_rss_mb": pick("peak_rss_mb"),
               "nfs": runs[0].get("nfs"),
               "answer_sha": runs[0]["answer_sha"],
               "repeat_sweep": common.repeat_points(runs, points,
                                                   SWEEP_METRICS),
               "runs": runs, "os_cache": runs[0]["os_cache"]}
        rows_out.append(row)
        print({k: row[k] for k in ("format", "source_ms", "total_ms",
                                  "warm_query_pass_ms", "peak_rss_mb")})
    # Every run of every format must produce the SAME answer, byte for byte:
    # a fast reuse of a wrong table is not a result.
    shas = {f"{r['format']}#{i}": run["answer_sha"]
            for r in rows_out for i, run in enumerate(r["runs"])}
    assert len(set(shas.values())) == 1, shas
    csv_row = next(r for r in rows_out if r["format"] == "csv")
    for r in rows_out:
        r["breakeven_runs_vs_csv"] = (
            _breakeven(r["build_ms"], csv_row["total_ms"], r["total_ms"])
            if r["format"] != "csv" else 1)
    cold = {}
    for fmt in ("nfs-fast", "cache-payload"):
        cold[fmt] = common.run_child(script, f"{fmt}:cold",
                                    ["--rows", rows, "--queries", queries])
    out = {"stage": "S22", "benchmark": "w1_h2o_reuse",
           "input": {"rows": rows, "queries": list(qs),
                     "source": common.h2o_source_meta(common.h2o_csv(rows),
                                                      rows)},
           "env": common.env_meta(), "formats": rows_out,
           "repeat_sweep": {"points": points,
                            "runs_per_format": nmax,
                            "method": "nested: each point is the median over "
                                      "the first N of the measured runs; "
                                      "the raw runs are kept per format"},
           "cold_start": cold,
           "note": "first_query_pass_ms is the cold-in-process pass; "
                   "warm_query_pass_ms is a second pass. OS cache is warm "
                   "for every format (files just written); no row claims a "
                   "cold disk read. nfs counters come from the handle that "
                   "served the run, never from a second idle handle."}
    common.write_json(common.RESULTS / f"w1_h2o_{rows}.json", out)
    print(common.table_markdown(
        [{"fmt": r["format"], "MB": (r["bytes"] or 0) / 1e6,
          "build": r["build_ms"], "src": r["source_ms"],
          "q1st": r["first_query_pass_ms"], "warm": r["warm_query_pass_ms"],
          "total": r["total_ms"], "N*": r["breakeven_runs_vs_csv"],
          "rss": r["peak_rss_mb"]} for r in rows_out],
        ["fmt", "MB", "build", "src", "q1st", "warm", "total", "N*", "rss"]))


def main(argv=None):
    ap = common.case_parser(__doc__)
    ap.add_argument("--repeat-sweep", default=None,
                    help="comma list of repeat counts, e.g. 1,2,5,10,20")
    args = ap.parse_args(argv)
    if args.case:
        child(args.case, args.rows, args.queries)
    else:
        points = (common.parse_repeats(args.repeat_sweep)
                  if args.repeat_sweep else [max(1, int(args.repeats))])
        parent(args.rows, points, args.queries)


if __name__ == "__main__":
    main()
