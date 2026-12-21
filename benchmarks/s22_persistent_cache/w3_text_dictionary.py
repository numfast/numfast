# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""S22 W3: TEXT/dictionary workload -- the dictionary must survive reuse.

A 2,000,000-row text table (key D=50,000, cat D=100, int32 payload,
float64 value) is written once as CSV and then, per run:

    G  group by key -> sum/count/mean of value        (50k groups)
    F  filter cat == "c7" -> group by key
    J  join key <-> a 50,000-row dimension table (text keys)

Paths: ``csv`` (import every run), ``nfs-fast`` (CSV -> NFS once, then
open), ``cache-fast`` (managed cache). The dictionary proof is explicit:
the reopened TEXT column's sidecar holds D values (not N strings), its
codes are int32, and the prepared file records one dictionary section per
TEXT column. Peak RSS separates "codes resident" from "N strings
materialized".

    python w3_text_dictionary.py
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

N = 2_000_000
D_KEY = 50_000
D_CAT = 100
SCHEMA = {"key": "text", "cat": "text", "payload": "int32",
          "value": "float64"}


def _paths():
    d = common.TMP / f"w3_{N}"
    d.mkdir(parents=True, exist_ok=True)
    return {"csv": d / "text.csv", "nfs-fast": d / "text-fast.nfs",
            "cache": d / "cache"}


def _frame():
    import numpy as np
    import pandas as pd
    rng = np.random.default_rng(common.SEED)
    keys = rng.integers(0, D_KEY, N)
    cats = rng.integers(0, D_CAT, N)
    return pd.DataFrame({
        "key": [f"k{i:05d}" for i in keys],
        "cat": [f"c{i:03d}" for i in cats],
        "payload": rng.integers(0, 1000, N).astype("int32"),
        "value": rng.standard_normal(N),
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


def _algo(name, t, dim):
    import numfast as nf
    app = nf.app()
    if name == "G":
        return app.query(t).group("key", {"value": ("sum", "count", "mean")}
                                 ).compile().to_pandas()
    if name == "F":
        return (app.query(t).filter(app.c("cat") == "c007")
                .group("key", {"value": ("sum",)}).compile().to_pandas())
    if name == "J":
        return nf.join(t.column("key"), t.column("payload"),
                       dim.column("key"), dim.column("payload"),
                       how="inner")
    raise ValueError(name)


def _dim():
    import numpy as np
    import numfast as nf
    import pandas as pd
    rng = np.random.default_rng(common.SEED + 1)
    df = pd.DataFrame({"key": [f"k{i:05d}" for i in range(D_KEY)],
                       "payload": rng.integers(0, 1000, D_KEY).astype("int32")})
    return nf.from_pandas(df)


def _dictionary_facts(t):
    s = t.column("key")
    vals = s._sidecar["values"]
    return {"text_dtype": s.dtype, "codes_dtype": str(s._values.dtype),
            "codes_rows": int(len(s._values)),
            "dictionary_values": int(len(vals)),
            "sidecar_kind": type(vals).__name__}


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
        dim = _dim()
        t0 = time.perf_counter()
        t = _open_source(fmt, paths)
        source_ms = (time.perf_counter() - t0) * 1000.0
        facts = _dictionary_facts(t)
        per = {}
        first_result = None
        for name in ("G", "F", "J"):
            ta = time.perf_counter()
            out = _algo(name, t, dim)
            per[name] = (time.perf_counter() - ta) * 1000.0
            if first_result is None:
                first_result = source_ms + per[name]
            assert out is not None
        total = (time.perf_counter() - t0) * 1000.0
        warm0 = time.perf_counter()
        for name in ("G", "F", "J"):
            _algo(name, t, dim)
        warm = (time.perf_counter() - warm0) * 1000.0
        common.child_emit({"case": case, "source_ms": source_ms,
                           "first_result_ms": first_result,
                           "per_algo_ms": per, "warm_pass_ms": warm,
                           "total_ms": total, "rows": len(t),
                           "dictionary": facts,
                           "nfs": common.nfs_stats_of(t),
                           "peak_rss_mb": round(common.peak_rss_mb(), 1)})
        return
    raise SystemExit(f"unknown case {case!r}")


def parent(repeats):
    script = Path(__file__)
    _csv()
    rows = []
    for fmt in ("csv", "nfs-fast", "cache-fast"):
        build = {"build_ms": 0.0, "bytes": None}
        if fmt != "csv":
            build = common.run_child(script, f"{fmt}:build")
        runs = [common.run_child(script, f"{fmt}:run")
                for _ in range(max(1, repeats))]
        pick = lambda k: common.median([r[k] for r in runs])  # noqa: E731
        rows.append({"format": fmt, "build_ms": build["build_ms"],
                     "bytes": build.get("bytes"),
                     "source_ms": pick("source_ms"),
                     "first_result_ms": pick("first_result_ms"),
                     "per_algo_ms": runs[0]["per_algo_ms"],
                     "warm_pass_ms": pick("warm_pass_ms"),
                     "total_ms": pick("total_ms"),
                     "dictionary": runs[0]["dictionary"],
                     "nfs": runs[0].get("nfs"),
                     "peak_rss_mb": pick("peak_rss_mb")})
        print({k: rows[-1][k] for k in ("format", "source_ms", "total_ms",
                                       "warm_pass_ms", "dictionary")})
    base = next(r for r in rows if r["format"] == "csv")
    for r in rows:
        saved = base["total_ms"] - r["total_ms"]
        r["breakeven_runs_vs_csv"] = (
            1 if r["format"] == "csv"
            else (None if saved <= 0 else max(1, int(-(-r["build_ms"] // saved)))))
    out = {"stage": "S22", "benchmark": "w3_text_dictionary",
           "input": {"rows": N, "d_key": D_KEY, "d_cat": D_CAT,
                     "seed": common.SEED,
                     "csv_sha256": common.sha256_file(_paths()["csv"])},
           "env": common.env_meta(), "formats": rows}
    common.write_json(common.RESULTS / "w3_text_dictionary.json", out)
    print(common.table_markdown(
        [{"fmt": r["format"], "MB": (r["bytes"] or 0) / 1e6,
          "build": r["build_ms"], "src": r["source_ms"],
          "total": r["total_ms"], "warm": r["warm_pass_ms"],
          "N*": r["breakeven_runs_vs_csv"], "rss": r["peak_rss_mb"],
          "D": r["dictionary"]["dictionary_values"],
          "codes": r["dictionary"]["codes_rows"]} for r in rows],
        ["fmt", "MB", "build", "src", "total", "warm", "N*", "rss", "D",
         "codes"]))


def main(argv=None):
    ap = common.case_parser(__doc__)
    args = ap.parse_args(argv)
    if args.case:
        child(args.case)
    else:
        parent(args.repeats)


if __name__ == "__main__":
    main()
