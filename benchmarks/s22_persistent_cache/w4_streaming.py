# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""S22 W4: streaming a large NFS set -- bounded memory, first result early.

5,000,000 rows (int32 id, float64 value, TEXT tag D=100) are written once as
a block sequence (250,000 rows per block) and once through the managed cache.
Per run one grouped aggregate (filter value > 0, group by tag, sum+count) is
computed over the whole set:

    mono     nf.open (whole Table resident) -> one aggregate
    stream   nf.open_stream -> the same aggregate block by block
    cache    nf.cache_open the CSV once, then stream its blocks
    cache-mono  the cached file opened monolithically (the memory contrast)
    cache-ram   cache-mono with a 1 MiB bounded page cache (the S22 RAM knob)

Measured: open, time to the first block result, full pass, peak RSS of a
fresh process, and the file size. Streaming is only worth it if the peak is
lower and the first result is earlier -- both are recorded, not assumed.

    python w4_streaming.py
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

N = 5_000_000
BLOCK = 250_000
RAM_BYTES = 1 << 20
SCHEMA = {"id": "int32", "value": "float64", "tag": "text"}


def _paths():
    d = common.TMP / f"w4_{N}"
    d.mkdir(parents=True, exist_ok=True)
    return {"csv": d / "rows.csv", "stream": d / "rows-stream.nfs",
            "cache": d / "cache"}


def _frame():
    import numpy as np
    import pandas as pd
    rng = np.random.default_rng(common.SEED)
    return pd.DataFrame({
        "id": np.arange(N, dtype=np.int32),
        "value": rng.standard_normal(N),
        "tag": [f"g{i % 100:03d}" for i in range(N)],
    })


def _csv():
    paths = _paths()
    if not paths["csv"].exists():
        tmp = paths["csv"].with_suffix(".part")
        _frame().to_csv(tmp, index=False)
        tmp.replace(paths["csv"])
    return paths["csv"]


def _table():
    import numfast as nf
    import pyarrow as pa
    import numpy as np
    rng = np.random.default_rng(common.SEED)
    n = N
    codes = rng.integers(0, 100, n).astype(np.int32)
    tags = nf.from_arrow(pa.DictionaryArray.from_arrays(
        pa.array(codes), pa.array([f"g{i:03d}" for i in range(100)])),
        names="tag")
    return nf.Table(nf.get_kernel(), {
        "id": nf.from_numpy(np.arange(n, dtype=np.int32), name="id"),
        "value": nf.from_numpy(rng.standard_normal(n), name="value"),
        "tag": tags,
    })


def _aggregate_block(t):
    import numfast as nf
    app = nf.app()
    ch = (app.query(t).filter(app.c("value") > 0)
          .group("tag", {"value": ("sum", "count")}))
    return ch.compile().to_pandas()


def child(case):
    import numfast as nf
    nf.get_kernel()
    paths = _paths()
    kind, phase = case.split(":", 1)
    if phase == "build":
        t0 = time.perf_counter()
        if kind == "stream":
            # One file, both views: nf.open gives the whole Table,
            # nf.open_stream iterates its blocks lazily.
            nf.save(_table(), str(paths["stream"]), block_rows=BLOCK)
            size = common.file_bytes(paths["stream"])
        elif kind == "cache":
            e = nf.prepare(str(paths["csv"]), cache_dir=str(paths["cache"]),
                           import_params={"schema": SCHEMA}, block_rows=BLOCK)
            size = e["bytes"]
        else:
            raise ValueError(kind)
        common.child_emit({"case": case,
                           "build_ms": (time.perf_counter() - t0) * 1000.0,
                           "bytes": size})
        return
    if phase == "run":
        t0 = time.perf_counter()
        if kind in ("mono", "cache-mono", "cache-ram"):
            if kind == "mono":
                t = nf.open(str(paths["stream"]))
            else:
                # cache-ram is the same open as cache-mono with a 1 MiB
                # bounded page cache: RAM-limit coverage through the S22 API.
                kw = {"cache_bytes": RAM_BYTES} if kind == "cache-ram" else {}
                t = nf.cache_open(str(paths["csv"]),
                                  cache_dir=str(paths["cache"]),
                                  import_params={"schema": SCHEMA},
                                  block_rows=BLOCK, **kw)
            open_ms = (time.perf_counter() - t0) * 1000.0
            ta = time.perf_counter()
            out = _aggregate_block(t)
            first = (time.perf_counter() - ta) * 1000.0
            common.child_emit({"case": case, "open_ms": open_ms,
                               "first_block_ms": first, "full_pass_ms": first,
                               "blocks": 1, "rows": len(t),
                               "groups": len(out),
                               "nfs": common.nfs_stats_of(t),
                               "page_cache": common.page_cache_of(t),
                               "peak_rss_mb": round(common.peak_rss_mb(), 1)})
            return
        if kind == "stream":
            f = paths["stream"]
        elif kind == "cache":
            e = nf.prepare(str(paths["csv"]), cache_dir=str(paths["cache"]),
                           import_params={"schema": SCHEMA}, block_rows=BLOCK)
            f = e["payload"]
        else:
            raise ValueError(kind)
        st = nf.open_stream(str(f))
        open_ms = (time.perf_counter() - t0) * 1000.0
        t1 = time.perf_counter()
        acc_sum, acc_cnt, nrows, first = {}, {}, 0, None
        for i in range(st.nblocks):
            blk = st.read_block(i)
            part = _aggregate_block(blk)
            for tag, s, c in zip(part["tag"], part["value.sum"],
                                part["value.count"]):
                acc_sum[tag] = acc_sum.get(tag, 0.0) + float(s)
                acc_cnt[tag] = acc_cnt.get(tag, 0) + int(c)
            nrows += len(blk)
            if first is None:
                first = (time.perf_counter() - t1) * 1000.0
        full = (time.perf_counter() - t1) * 1000.0
        st.close()
        assert nrows == N, (nrows, N)
        common.child_emit({"case": case, "open_ms": open_ms,
                           "first_block_ms": first, "full_pass_ms": full,
                           "blocks": st.nblocks, "rows": nrows,
                           "groups": len(acc_sum),
                           "nfs": common.nfs_counters(st.stats),
                           "page_cache": common.page_cache_facts(st.stats),
                           "peak_rss_mb": round(common.peak_rss_mb(), 1)})
        return
    raise SystemExit(f"unknown case {case!r}")


def parent(repeats):
    script = Path(__file__)
    _csv()
    builds = {}
    for kind in ("stream", "cache"):
        builds[kind] = common.run_child(script, f"{kind}:build")
    rows = []
    for case in ("mono:run", "stream:run", "cache-mono:run", "cache-ram:run",
                 "cache:run"):
        runs = [common.run_child(script, case) for _ in range(max(1, repeats))]
        pick = lambda k: common.median([r[k] for r in runs])  # noqa: E731
        row = {"case": case.split(":", 1)[0],
               "open_ms": pick("open_ms"), "first_block_ms": pick("first_block_ms"),
               "full_pass_ms": pick("full_pass_ms"),
               "blocks": runs[0]["blocks"], "rows": runs[0]["rows"],
               "groups": runs[0]["groups"],
               "nfs": runs[0].get("nfs"),
               "page_cache": runs[0].get("page_cache"),
               "peak_rss_mb": pick("peak_rss_mb")}
        rows.append(row)
        print(row)
    out = {"stage": "S22", "benchmark": "w4_streaming",
           "input": {"rows": N, "block_rows": BLOCK, "seed": common.SEED,
                     "csv_sha256": common.sha256_file(_paths()["csv"])},
           "env": common.env_meta(), "builds": builds, "cases": rows,
           "bytes": {"stream": common.file_bytes(_paths()["stream"])}}
    common.write_json(common.RESULTS / "w4_streaming.json", out)
    print(common.table_markdown(rows, ["case", "open_ms", "first_block_ms",
                                       "full_pass_ms", "blocks", "peak_rss_mb"]))


def main(argv=None):
    ap = common.case_parser(__doc__)
    args = ap.parse_args(argv)
    if args.case:
        child(args.case)
    else:
        parent(args.repeats)


if __name__ == "__main__":
    main()
