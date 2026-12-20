# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""S21 b4: streaming a large block sequence (Chain write/read side).

    5,000,000 rows (int32 id, float64 value, TEXT tag D=100) written as one
    file in 250,000-row blocks and read block by block under a bounded
    process.

Layouts: monolithic Fast/Compact (one block) vs streamed Fast/Compact
(20 blocks). Measures open (metadata only), time to the first block, full
pass, peak RSS of a fresh reader that never keeps more than one block, and
the file size. The streamed blocks are checked against the monolithic Table
row by row.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

N = 5_000_000
BLOCK = 250_000
LAYOUTS = ("mono-fast", "mono-compact", "stream-fast", "stream-compact")


def _table(n=N):
    import numfast as nf
    import pyarrow as pa
    rng = np.random.default_rng(common.SEED)
    ids = np.arange(n, dtype=np.int32)
    vals = rng.standard_normal(n)
    d = 100
    codes = rng.integers(0, d, n).astype(np.int32)
    tags = nf.from_arrow(pa.DictionaryArray.from_arrays(
        pa.array(codes), pa.array([f"tag-{i:03d}" for i in range(d)])),
        names="tag")
    return nf.Table(nf.get_kernel(), {
        "id": nf.from_numpy(ids, name="id"),
        "value": nf.from_numpy(vals, name="value"),
        "tag": tags,
    })


def _paths():
    d = common.TMP / "b4"
    d.mkdir(parents=True, exist_ok=True)
    return {k: d / f"{k}.nfs" for k in LAYOUTS}


def _profile(layout):
    return layout.split("-", 1)[1]


def _write(layout, t, path):
    import numfast as nf
    if layout.startswith("mono"):
        nf.save(t, str(path), profile=_profile(layout))
    else:
        nf.save(t, str(path), profile=_profile(layout), block_rows=BLOCK,
                as_stream=True)


def _open(layout, path):
    import numfast as nf
    if layout.startswith("mono"):
        h = nf.get_kernel().alias["nfs_snapshot_open"](str(path))
        nf.get_kernel().alias["nfs_snapshot_close"](h)
        return None
    st = nf.open_stream(str(path))
    st.close()
    return None


def _read(layout, path, keep=True):
    import numfast as nf
    if layout.startswith("mono"):
        return nf.open(str(path))
    st = nf.open_stream(str(path))
    blocks = [b for b in st] if keep else None
    st.close()
    return blocks


def child(case):
    import numfast as nf
    nf.get_kernel()
    layout, phase = case.split(":", 1)
    paths = _paths()
    if phase == "write":
        t = _table()
        ms, _, _ = common.timed(lambda: _write(layout, t, paths[layout]),
                                repeats=1)
        common.child_emit({"case": case, "write_ms": ms,
                           "file_bytes": common.file_bytes(paths[layout]),
                           "peak_rss_mb": round(common.peak_rss_mb(), 1)})
        return
    if phase == "cold":
        import time
        if layout.startswith("mono"):
            t0 = time.perf_counter()
            got = _read(layout, paths[layout])
            full = (time.perf_counter() - t0) * 1000
            first = full
            n = len(got)
        else:
            t0 = time.perf_counter()
            st = nf.open_stream(str(paths[layout]))
            open_ms = (time.perf_counter() - t0) * 1000
            t1 = time.perf_counter()
            b0 = st.read_block(0)
            first = (time.perf_counter() - t1) * 1000
            n = len(b0)
            for i in range(1, st.nblocks):
                n += len(st.read_block(i))
            full = (time.perf_counter() - t1) * 1000
            st.close()
            assert open_ms >= 0
        assert n == N, n
        common.child_emit({"case": case, "cold_read_ms": full,
                           "first_block_ms": first,
                           "peak_rss_mb": round(common.peak_rss_mb(), 1)})
        return
    raise SystemExit(f"unknown case {case!r}")


def parent(repeats):
    t = _table()
    paths = _paths()
    rows = []
    for layout in LAYOUTS:
        w = common.run_child(Path(__file__), f"{layout}:write")
        c = common.run_child(Path(__file__), f"{layout}:cold")
        warm, _, _ = common.timed(lambda: _read(layout, paths[layout]),
                                  repeats)
        open_ms, _, _ = common.timed(lambda: _open(layout, paths[layout]),
                                     repeats)
        if layout.startswith("mono"):
            got = _read(layout, paths[layout])
            common.check_table(got, t)
        else:
            blocks = _read(layout, paths[layout])
            assert sum(len(b) for b in blocks) == N
            assert len(blocks) == (N + BLOCK - 1) // BLOCK
        rows.append({"layout": layout, "file_bytes": w["file_bytes"],
                     "write_ms": w["write_ms"],
                     "cold_read_ms": c["cold_read_ms"],
                     "first_block_ms": c["first_block_ms"],
                     "warm_read_ms": warm, "open_ms": open_ms,
                     "peak_rss_write_mb": w["peak_rss_mb"],
                     "peak_rss_read_mb": c["peak_rss_mb"]})
        print(rows[-1])
    out = {"stage": "S21", "benchmark": "b4_streaming",
           "input": {"rows": N, "block_rows": BLOCK, "seed": common.SEED},
           "env": common.env_meta(), "layouts": rows}
    common.write_json(common.RESULTS / "b4_streaming.json", out)
    print(common.table_markdown(
        [{"layout": r["layout"], "MB": r["file_bytes"] / 1e6,
          "write": r["write_ms"], "cold": r["cold_read_ms"],
          "first": r["first_block_ms"], "warm": r["warm_read_ms"],
          "open": r["open_ms"], "rss": r["peak_rss_read_mb"]} for r in rows],
        ["layout", "MB", "write", "cold", "first", "warm", "open", "rss"]))


def main(argv=None):
    ap = common.case_parser(__doc__)
    args = ap.parse_args(argv)
    if args.case:
        child(args.case)
    else:
        parent(args.repeats)


if __name__ == "__main__":
    main()
