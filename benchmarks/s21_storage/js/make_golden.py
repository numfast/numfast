# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""Generate the cross-language golden files for the JS reference reader.

    python benchmarks/s21_storage/js/make_golden.py

Writes golden/sample-fast.nfs (raw pages), golden/sample-compact-zlib.nfs
(zlib pages, compact encodings) and their expected JSON. The expected values
come from the ORIGINAL in-memory Series (the oracle), canonicalised the way
the format defines a null: invalid slots are zero. No NumFast reader is used
to produce the expectation.
"""

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import common  # noqa: E402

GOLD = HERE / "golden"


def _json_value(v, dtype):
    if dtype == "bool":
        return bool(v)
    if dtype in ("int64", "uint64"):
        return str(int(v))
    if dtype in ("float32", "float64"):
        f = float(v)
        if np.isnan(f):
            return "NaN"
        if np.isinf(f):
            return "Infinity" if f > 0 else "-Infinity"
        return f
    return int(v)


def main():
    import numfast as nf
    GOLD.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(common.SEED)
    n = 1000
    valid = lambda k: np.array([i != k for i in range(n)])
    i32 = rng.integers(-(2 ** 31), 2 ** 31 - 1, n, dtype=np.int64).astype(np.int32)
    i32[3] = 0
    f64 = rng.standard_normal(n)
    f64[5] = 0.0
    f64[15] = np.nan  # a VALUE under a valid row, not a null
    txt = np.array([f"key-{i % 31}-ü" for i in rng.integers(0, 31, n)],
                   dtype=object)
    txt[7] = None
    flag = rng.integers(0, 2, n).astype(bool)
    flag[9] = False
    i64 = rng.integers(-(2 ** 63), 2 ** 63 - 1, n, dtype=np.int64)
    i64[11] = 0
    ts = np.sort(rng.integers(0, 2 ** 40, n)).astype("datetime64[us]")
    ts[13] = np.datetime64("NaT")
    cols = {
        "i32": nf.from_numpy(i32, name="i32", validity=valid(3)),
        "f64": nf.from_numpy(f64, name="f64", validity=valid(5)),
        "txt": nf.from_numpy(txt, name="txt"),
        "flag": nf.from_numpy(flag, name="flag", validity=valid(9)),
        "i64": nf.from_numpy(i64, name="i64", validity=valid(11)),
        "ts": nf.from_numpy(ts, name="ts"),
    }
    table = nf.Table(nf.get_kernel(), cols)

    variants = [
        ("sample-fast.nfs", "fast", None),
        ("sample-compact-zlib.nfs", "compact", ["zlib"]),
    ]
    for fname, profile, codecs in variants:
        path = GOLD / fname
        nf.save(table, str(path), profile=profile, codecs=codecs,
                block_rows=256)
        expected = {"file": fname, "object": "table", "rows": n}
        cols = []
        for name in table.names:
            s = table.column(name)
            values = np.asarray(s._values)
            validity = s._validity
            if validity is not None:
                canonical = values.copy()
                canonical[~validity] = 0
            else:
                canonical = values
            rec = {"name": name, "logical": s.dtype,
                   "values": [_json_value(v, s.dtype) for v in canonical],
                   "validity": (None if validity is None
                                else [int(bool(v)) for v in validity]),
                   "dictionary": None}
            if s.dtype == "text":
                rec["dictionary"] = [str(v) for v in s._sidecar["values"]]
            cols.append(rec)
        expected["columns"] = cols
        with open(GOLD / (fname + ".expected.json"), "w",
                  encoding="utf-8", newline="\n") as fh:
            json.dump(expected, fh, indent=1)
            fh.write("\n")
        print(f"{fname}: {common.file_bytes(path)} bytes "
              f"sha256={common.sha256_file(path)}")


if __name__ == "__main__":
    main()
