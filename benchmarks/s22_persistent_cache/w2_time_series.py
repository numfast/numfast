# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""S22 W2: one prepared time series, repeated window/filter/aggregate work.

A 2,000,000-row time series (int64 timestamp, float64 value, TEXT tag D=8)
is written once as CSV, then every run does the same four algorithms:

    A  rolling mean(100) + rolling sum(20) + rolling stddev(50)
    B  EWM mean(span=20) + filter(value > 0) + group by tag (sum/mean/count)
    C  expanding mean + cumulative sum
    D  rolling max(10) partitioned by tag

Paths: ``csv`` (import every run), ``nfs-fast`` (CSV -> NFS once, then open),
``cache-fast`` (managed cache; content check + prepared open). Two opening
strategies are compared for the same prepared file: ``shared`` (one open,
all four algorithms) and ``separate`` (a fresh open per algorithm), because
that is the real question for reusable pipelines -- is keeping the prepared
representation open worth it?

    python w2_time_series.py
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

N = 2_000_000
SCHEMA = {"ts": "int64", "value": "float64", "tag": "text"}
ALGOS = ("A", "B", "C", "D")


def _paths():
    d = common.TMP / f"w2_{N}"
    d.mkdir(parents=True, exist_ok=True)
    return {"csv": d / "series.csv", "nfs-fast": d / "series-fast.nfs",
            "cache": d / "cache"}


def _frame():
    import pandas as pd
    rng = __import__("numpy").random.default_rng(common.SEED)
    n = N
    return pd.DataFrame({
        "ts": 1_700_000_000_000_000 + __import__("numpy").arange(n, dtype="int64"),
        "value": rng.standard_normal(n),
        "tag": [f"t{i % 8}" for i in range(n)],
    })


def _csv():
    paths = _paths()
    if not paths["csv"].exists():
        tmp = paths["csv"].with_suffix(".part")
        _frame().to_csv(tmp, index=False)
        tmp.replace(paths["csv"])
    return paths["csv"]


def _open_source(fmt, paths):
    import numfast as nf
    if fmt == "csv":
        return nf.from_csv(str(paths["csv"]), schema=SCHEMA)
    if fmt == "nfs-fast":
        return nf.open(str(paths["nfs-fast"]))
    if fmt == "cache-fast":
        return nf.cache_open(str(paths["csv"]), cache_dir=str(paths["cache"]),
                             import_params={"schema": SCHEMA})
    raise ValueError(fmt)


def _algo(name, t):
    """Run one algorithm on a Table through the chain; returns its output."""
    import numfast as nf
    app = nf.app()
    c = app.c("value")
    if name == "A":
        ch = (app.query(t)
              .derive("rm", c.rolling("mean", 100))
              .derive("rs", c.rolling("sum", 20))
              .derive("rstd", c.rolling("stddev", 50)))
        return ch.compile().to_pandas()
    if name == "B":
        ch = (app.query(t)
              .derive("ewm", c.ewm(span=20))
              .filter(c > 0)
              .group("tag", {"value": ("sum", "mean", "count")}))
        return ch.compile().to_pandas()
    if name == "C":
        ch = (app.query(t)
              .derive("em", c.expanding("mean"))
              .derive("cs", c.cumsum()))
        return ch.compile().to_pandas()
    if name == "D":
        ch = (app.query(t)
              .derive("rmax", c.rolling("max", 10, partition_by="tag")))
        return ch.compile().to_pandas()
    raise ValueError(name)


def child(case):
    import numfast as nf
    nf.get_kernel()
    paths = _paths()
    fmt, phase = case.split(":", 1)
    if phase == "build":
        t0 = time.perf_counter()
        if fmt == "nfs-fast":
            t = nf.from_csv(str(paths["csv"]), schema=SCHEMA)
            nf.save(t, str(paths["nfs-fast"]), block_rows=262144)
            size = common.file_bytes(paths["nfs-fast"])
        elif fmt == "cache-fast":
            e = nf.prepare(str(paths["csv"]), cache_dir=str(paths["cache"]),
                           import_params={"schema": SCHEMA}, force=True)
            size = e["bytes"]
        else:
            raise ValueError(fmt)
        common.child_emit({"case": case,
                           "build_ms": (time.perf_counter() - t0) * 1000.0,
                           "bytes": size})
        return
    if phase == "run":
        t0 = time.perf_counter()
        t = _open_source(fmt, paths)
        source_ms = (time.perf_counter() - t0) * 1000.0
        per = {}
        first_result = None
        for name in ALGOS:
            ta = time.perf_counter()
            out = _algo(name, t)
            per[name] = (time.perf_counter() - ta) * 1000.0
            if first_result is None:
                first_result = source_ms + per[name]
            assert len(out) > 0
        total = (time.perf_counter() - t0) * 1000.0
        # Second pass: the warm number, reported separately.
        warm0 = time.perf_counter()
        for name in ALGOS:
            _algo(name, t)
        warm = (time.perf_counter() - warm0) * 1000.0
        common.child_emit({"case": case, "source_ms": source_ms,
                           "first_result_ms": first_result,
                           "per_algo_ms": per, "warm_pass_ms": warm,
                           "total_ms": total, "rows": len(t),
                           "nfs": common.nfs_stats_of(t),
                           "peak_rss_mb": round(common.peak_rss_mb(), 1)})
        return
    if phase == "separate":
        # A fresh open per algorithm: the "do not keep it open" strategy.
        t0 = time.perf_counter()
        per = {}
        stats = []
        for name in ALGOS:
            ta = time.perf_counter()
            t = _open_source(fmt, paths)
            _algo(name, t)
            per[name] = (time.perf_counter() - ta) * 1000.0
            stats.append(common.nfs_stats_of(t))
        common.child_emit({"case": case, "total_ms":
                           (time.perf_counter() - t0) * 1000.0,
                           "per_algo_ms": per,
                           "nfs": common.sum_counters(stats),
                           "peak_rss_mb": round(common.peak_rss_mb(), 1)})
        return
    raise SystemExit(f"unknown case {case!r}")


def parent(repeats):
    script = Path(__file__)
    n = max(1, int(repeats))
    _csv()
    rows = []
    for fmt in ("csv", "nfs-fast", "cache-fast"):
        build = {"build_ms": 0.0}
        if fmt != "csv":
            build = common.run_child(script, f"{fmt}:build")
        shared_runs = [common.run_child(script, f"{fmt}:run")
                       for _ in range(n)]
        separate_runs = [common.run_child(script, f"{fmt}:separate")
                         for _ in range(n)]
        shared, separate = shared_runs[0], separate_runs[0]
        pick = lambda k: common.median([r[k] for r in shared_runs])  # noqa: E731
        pick_sep = lambda k: common.median([r[k] for r in separate_runs])  # noqa: E731
        rows.append({"format": fmt, "build_ms": build["build_ms"],
                     "bytes": build.get("bytes"),
                     "repeats": n,
                     "source_ms": pick("source_ms"),
                     "first_result_ms": pick("first_result_ms"),
                     "per_algo_ms": shared["per_algo_ms"],
                     "warm_pass_ms": pick("warm_pass_ms"),
                     "shared_total_ms": pick("total_ms"),
                     "separate_total_ms": pick_sep("total_ms"),
                     "nfs": shared.get("nfs"),
                     "separate_nfs": separate.get("nfs"),
                     "peak_rss_mb": pick("peak_rss_mb")})
        print({k: rows[-1][k] for k in ("format", "source_ms",
                                       "shared_total_ms",
                                       "separate_total_ms", "warm_pass_ms")})
    base = next(r for r in rows if r["format"] == "csv")
    for r in rows:
        saved = base["shared_total_ms"] - r["shared_total_ms"]
        r["breakeven_runs_vs_csv"] = (
            1 if r["format"] == "csv"
            else (None if saved <= 0
                  else max(1, int(-(-r["build_ms"] // saved)))))
    out = {"stage": "S22", "benchmark": "w2_time_series",
           "input": {"rows": N, "seed": common.SEED, "schema": SCHEMA,
                     "csv_sha256": common.sha256_file(_paths()["csv"])},
           "env": common.env_meta(), "formats": rows,
           "note": "shared = one open for all four algorithms; separate = a "
                   "fresh open per algorithm. Both do the same work. Every "
                   "row is a median over --repeats fresh-process runs; nfs "
                   "counters come from the handles that served each pass."}
    common.write_json(common.RESULTS / "w2_time_series.json", out)
    print(common.table_markdown(
        [{"fmt": r["format"], "MB": (r["bytes"] or 0) / 1e6,
          "build": r["build_ms"], "src": r["source_ms"],
          "shared": r["shared_total_ms"], "sep": r["separate_total_ms"],
          "warm": r["warm_pass_ms"], "N*": r["breakeven_runs_vs_csv"],
          "rss": r["peak_rss_mb"]} for r in rows],
        ["fmt", "MB", "build", "src", "shared", "sep", "warm", "N*", "rss"]))


def main(argv=None):
    ap = common.case_parser(__doc__)
    args = ap.parse_args(argv)
    if args.case:
        child(args.case)
    else:
        parent(args.repeats)


if __name__ == "__main__":
    main()
