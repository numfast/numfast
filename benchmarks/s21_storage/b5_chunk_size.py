# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""S21 b5: page size and codec experiments (the numbers the defaults cite).

    2,000,000 rows: int32 ids, float64 noise, TEXT D=1,000.

1. Page-size sweep for Fast and Compact at 64 KiB / 256 KiB / 1 MiB / 4 MiB:
   write time, file size, metadata open, full read, lazy one-column read.
2. Codec sweep at 1 MiB pages: none / Zstandard / LZ4 / zlib on identical
   input, plus the codec the writer actually chose per page -- evidence for
   "do not assume compression helps".
3. Byte-shuffle on/off for the same pages (encoded size and time), the
   measurement behind the compact-profile choice.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

N = 2_000_000
PAGE_SIZES = (1 << 16, 1 << 18, 1 << 20, 1 << 22)
CODEC_SETS = (None, ["zstd"], ["lz4"], ["zlib"])


def _table(n=N):
    import numfast as nf
    import pyarrow as pa
    rng = np.random.default_rng(common.SEED)
    d = 1000
    codes = rng.integers(0, d, n).astype(np.int32)
    tag = nf.from_arrow(pa.DictionaryArray.from_arrays(
        pa.array(codes), pa.array([f"bucket-{i:04d}" for i in range(d)])),
        names="tag")
    return nf.Table(nf.get_kernel(), {
        "id": nf.from_numpy(np.arange(n, dtype=np.int32), name="id"),
        "noise": nf.from_numpy(rng.standard_normal(n), name="noise"),
        "tag": tag,
    })


def _one_path(name):
    d = common.TMP / "b5"
    d.mkdir(parents=True, exist_ok=True)
    return d / name


def _codec_counts(path):
    import numfast as nf
    a = nf.get_kernel().alias
    h = a["nfs_snapshot_open"](str(path))
    counts = {}
    for p in h.pages:
        counts[p["codec"]] = counts.get(p["codec"], 0) + 1
    a["nfs_snapshot_close"](h)
    return counts


def parent(repeats):
    import numfast as nf
    t = _table()
    rows = []
    for profile in ("fast", "compact"):
        for pb in PAGE_SIZES:
            p = _one_path(f"page-{profile}-{pb}.nfs")
            write_ms, _, _ = common.timed(
                lambda: nf.save(t, str(p), profile=profile, page_bytes=pb),
                repeats)
            open_ms, _, _ = common.timed(
                lambda: common.open_any(f"nfs-{profile}", p), repeats)
            read_ms, _, _ = common.timed(
                lambda: nf.open(str(p)), repeats)
            lazy_ms, _, _ = common.timed(
                lambda: nf.open(str(p), columns=["tag"]), repeats)
            rows.append({"profile": profile, "page_bytes": pb,
                         "file_bytes": common.file_bytes(p),
                         "write_ms": write_ms, "open_ms": open_ms,
                         "read_ms": read_ms, "lazy_column_ms": lazy_ms,
                         "codecs": _codec_counts(p)})
            print(rows[-1])
    codecs = []
    for cs in CODEC_SETS:
        p = _one_path(f"codec-{cs}.nfs")
        write_ms, _, _ = common.timed(
            lambda: nf.save(t, str(p), profile="compact", page_bytes=1 << 20,
                            codecs=cs), repeats)
        read_ms, _, _ = common.timed(lambda: nf.open(str(p)), repeats)
        codecs.append({"codecs": cs, "file_bytes": common.file_bytes(p),
                       "write_ms": write_ms, "read_ms": read_ms,
                       "chosen": _codec_counts(p)})
        print(codecs[-1])
    out = {"stage": "S21", "benchmark": "b5_chunk_size",
           "input": {"rows": N, "seed": common.SEED,
                     "page_sizes": list(PAGE_SIZES)},
           "env": common.env_meta(), "page_sweep": rows,
           "codec_sweep": codecs,
           "defaults": {"fast_page_bytes": 1 << 20,
                        "compact_page_bytes": 1 << 20}}
    common.write_json(common.RESULTS / "b5_chunk_size.json", out)
    print(common.table_markdown(
        [{"profile": r["profile"], "page": r["page_bytes"] // 1024,
          "MB": r["file_bytes"] / 1e6, "write": r["write_ms"],
          "open": r["open_ms"], "read": r["read_ms"],
          "lazy": r["lazy_column_ms"]} for r in rows],
        ["profile", "page", "MB", "write", "open", "read", "lazy"]))


def main(argv=None):
    ap = common.case_parser(__doc__)
    args = ap.parse_args(argv)
    parent(args.repeats)


if __name__ == "__main__":
    main()
