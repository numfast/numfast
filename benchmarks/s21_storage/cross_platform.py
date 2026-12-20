# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""Cross-platform check of NFS v1 using only the Extension (no numfast kernel).

    python cross_platform.py write <file.nfs>
    python cross_platform.py read  <file.nfs>

The same file is written on one OS and read on the other (here Windows and
WSL Ubuntu), and both sides print one canonical JSON digest of every value,
validity mask and dictionary. Equal digests on both sides are the evidence;
nothing platform-specific (pointer size, native layout, pickle) is stored.

Run from the repository root or anywhere: the Extension path is derived
from this file's location.
"""

import hashlib
import json
import struct
import sys
from pathlib import Path

import numpy as np

_EXT = (Path(__file__).resolve().parent.parent.parent
        / "src" / "Storage" / "NfsSnapshot")
sys.path.insert(0, str(_EXT))

from _lib import api  # noqa: E402


def records(n=1000):
    rng = np.random.default_rng(42)
    valid = np.ones(n, dtype=bool)
    valid[::7] = False
    i32 = rng.integers(-(2 ** 31), 2 ** 31 - 1, n).astype(np.int32)
    i32[~valid] = 0
    f64 = rng.standard_normal(n)
    f64[5] = np.nan
    f64[6] = -0.0
    codes = rng.integers(0, 17, n).astype(np.int32)
    vals = np.array([f"label-{i}-ü" for i in range(17)], dtype=object)
    return [
        {"name": "i32", "logical": "int32", "values": i32, "validity": valid},
        {"name": "f64", "logical": "float64", "values": f64},
        {"name": "txt", "logical": "text", "values": codes,
         "dictionary": {"values": vals}},
        {"name": "flag", "logical": "bool",
         "values": rng.integers(0, 2, n).astype(bool)},
        {"name": "i64", "logical": "int64",
         "values": rng.integers(-(2 ** 63), 2 ** 63 - 1, n, dtype=np.int64)},
    ]


def _canon_value(v, dtype):
    """Exact, platform-neutral text for one value (float bits, not repr)."""
    if dtype == "float64":
        return struct.pack("<d", float(v)).hex()
    if dtype == "float32":
        return struct.pack("<f", float(v)).hex()
    if dtype == "bool":
        return bool(v)
    return str(int(v))  # int64/uint64 as decimal text (no JS precision loss)


def canonical(res):
    out = []
    for name, rec in res["columns"].items():
        vals = rec["values"]
        dtype = rec["logical"]
        entry = {"name": name, "logical": dtype,
                 "validity": (None if rec["validity"] is None
                              else [int(v) for v in rec["validity"]])}
        if dtype in ("text", "binary") and rec.get("dictionary") is None:
            entry["values"] = [str(v) for v in vals]
        elif vals is None:
            entry["values"] = None
        else:
            entry["values"] = [_canon_value(v, dtype) for v in np.asarray(vals)]
        if rec.get("dictionary") is not None:
            d = rec["dictionary"]
            if d.get("value_type") == "int64":
                entry["dictionary"] = [str(int(v)) for v in d["values"]]
            else:
                offs = np.asarray(d["offsets"], dtype=np.int64)
                data = bytes(d["data"])
                entry["dictionary"] = [
                    data[int(offs[i]):int(offs[i + 1])].decode("utf-8")
                    for i in range(int(d["d"]))]
        out.append(entry)
    return out


def main(argv):
    if len(argv) not in (3, 4) or argv[1] not in ("write", "read"):
        raise SystemExit(__doc__)
    mode, path = argv[1], argv[2]
    if mode == "write":
        profile = argv[3] if len(argv) == 4 else "compact"
        st = api.write(path, "table", records(), profile=profile,
                       codecs=(["zlib"] if profile == "compact" else None),
                       page_bytes=256, block_rows=256)
        print(json.dumps({"mode": "write", "path": path,
                          "rows": st["rows"], "blocks": st["blocks"],
                          "pages": st["pages"],
                          "file_sha256": hashlib.sha256(
                              Path(path).read_bytes()).hexdigest()},
                         sort_keys=True))
        return
    h = api.open_reader(path)
    try:
        res = api.read(h)
        info = api.info(h)
    finally:
        api.close(h)
    canon = canonical(res)
    text = json.dumps(canon, sort_keys=True)
    print(json.dumps({"mode": "read", "path": path,
                      "object": info["object"], "profile": info["profile"],
                      "rows": info["row_count"],
                      "columns": [c["name"] for c in info["columns"]],
                      "canon_sha256": hashlib.sha256(
                          text.encode("utf-8")).hexdigest(),
                      "canon": canon}, sort_keys=True))


if __name__ == "__main__":
    main(sys.argv)
