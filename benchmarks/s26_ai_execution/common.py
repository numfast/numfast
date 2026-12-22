# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""S26 shared fixtures and helpers.

Every dataset is deterministic from seed 42, so a result is a function of
this code and the seed only. The fixtures are ordinary CSVs (an unfamiliar
source an agent would receive), never a pre-labelled NumFast file.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SRC = ROOT / "src"
RESULTS = HERE / "results"
FIXTURES = HERE / "fixtures"
SCHEMAS = HERE / "schemas"
TMP = Path(os.environ.get(
    "S26_TMP", os.path.join(os.environ.get("TEMP") or "/tmp", "s26")))

if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

SEED = 42


def now():
    return time.perf_counter()


def ms(t0):
    return (time.perf_counter() - t0) * 1000.0


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            b = fh.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, default=str)


def digest(obj):
    return "sha256:" + sha256_bytes(canonical(obj).encode("utf-8"))


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(obj, fh, indent=1, ensure_ascii=False, default=str)
        fh.write("\n")
    return path


def read_json(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def env_meta():
    out = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "pandas": pd.__version__,
    }
    try:
        import numfast
        out["numfast"] = numfast.__version__
    except Exception:  # noqa: BLE001
        out["numfast"] = None
    try:
        out["node"] = subprocess.run(
            ["node", "--version"], capture_output=True, text=True,
            timeout=30).stdout.strip()
    except Exception:  # noqa: BLE001
        out["node"] = None
    return out


def run(cmd, *, cwd=None, timeout=1800, env=None):
    e = dict(os.environ)
    if env:
        e.update(env)
    t0 = now()
    p = subprocess.run(cmd, cwd=cwd or str(HERE), capture_output=True,
                       text=True, timeout=timeout, env=e)
    return {"cmd": [str(c) for c in cmd], "code": p.returncode,
            "stdout": p.stdout, "stderr": p.stderr, "ms": ms(t0),
            "ok": p.returncode == 0}


# ------------------------------------------------------------------ datasets
def orders(n=5000, seed=SEED):
    rng = np.random.default_rng(seed)
    regions = np.array(["north", "south", "west", "east"], dtype=object)
    df = pd.DataFrame({
        "order_id": np.arange(n, dtype=np.int32),
        "customer": [f"c{i}" for i in rng.integers(0, 300, n)],
        "region": regions[rng.integers(0, 4, n)],
        "amount": np.round(rng.uniform(1, 1000, n), 2),
        "ts": [(pd.Timestamp("2026-01-01") +
                pd.Timedelta(minutes=int(i) * 3)).isoformat(sep=" ")
               for i in range(n)],
        "note": [None if i % 17 == 0 else f"n{i % 13}" for i in range(n)],
    })
    duplicates = df.iloc[::501].copy()
    df = pd.concat([df, duplicates], ignore_index=True)
    schema = {"order_id": "int32", "customer": "text", "region": "text",
              "amount": "float64", "ts": "text", "note": "text"}
    return df, schema


def series(n=6000, seed=SEED):
    rng = np.random.default_rng(seed)
    entities = np.array(["AA", "BB", "CC"], dtype=object)
    t0 = pd.Timestamp("2026-01-01")
    steps = rng.integers(1, 7, n).cumsum()
    df = pd.DataFrame({
        "ts": [(t0 + pd.Timedelta(minutes=int(s))).isoformat(sep=" ")
               for s in steps],
        "entity": entities[np.arange(n) % 3],
        "value": np.round(rng.normal(100, 15, n), 6),
        "qty": rng.integers(0, 50, n).astype(np.int32),
    })
    df.loc[::101, "value"] = np.nan
    schema = {"ts": "text", "entity": "text", "value": "float64",
              "qty": "int32"}
    return df, schema


def numeric(n=8000, seed=SEED):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "big": (np.arange(n, dtype=np.int64) * 1_000_003 + 10 ** 12),
        "decimals": np.round(rng.uniform(-50, 50, n), 3),
        "noisy": rng.normal(0, 1, n),
        "mono": np.arange(n, dtype=np.int64) * 3 + 7,
        "small": rng.integers(0, 100, n).astype(np.int32),
        "ratio": rng.uniform(0, 1, n),
    })
    df.loc[df.index % 250 == 0, "noisy"] = np.nan
    schema = {"big": "int64", "decimals": "float64", "noisy": "float64",
              "mono": "int64", "small": "int32", "ratio": "float64"}
    return df, schema


def messy(n=3000, seed=SEED):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "mixed": [str(rng.integers(0, 1000)) if i % 5 else f"s{i % 7}"
                  for i in range(n)],
        "null_heavy": [None if i % 3 else float(i) for i in range(n)],
        "constant": np.full(n, 7, dtype=np.int32),
        "all_null": [None] * n,
        "stamp": [(pd.Timestamp("2026-01-01") +
                   pd.Timedelta(seconds=int(i) * 30)).isoformat(sep=" ")
                  for i in range(n)],
        "dup_key": np.arange(n, dtype=np.int64) % 50,
    })
    schema = {"mixed": "text", "null_heavy": "float64",
              "constant": "int32", "all_null": "text", "stamp": "text",
              "dup_key": "int64"}
    return df, schema


DATASETS = {"orders": orders, "series": series, "numeric": numeric,
            "messy": messy}


def dataset(name):
    return DATASETS[name]()


def fixture(name, *, force=False):
    """Write (once) the CSV fixture and return (path, schema, df)."""
    FIXTURES.mkdir(parents=True, exist_ok=True)
    path = FIXTURES / f"{name}.csv"
    df, schema = dataset(name)
    if force or not path.exists():
        df.to_csv(path, index=False)
    elif sha256_file(path) != sha256_bytes(df.to_csv(index=False).encode()):
        df.to_csv(path, index=False)
    return str(path), schema, df


def reset_tmp(sub="run"):
    d = TMP / sub
    if d.exists():
        import shutil
        shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True, exist_ok=True)
    return d


def med(xs):
    s = sorted(xs)
    return s[len(s) // 2] if s else None


def ensure_ts_runtime():
    """The TS runtime dist is a gitignored build artifact: rebuild if stale.

    Nothing in the S26 Python package needs it; the Node and Browser
    scenarios do. A missing/stale build is rebuilt from the tracked TS
    sources with the tsc already in the tree, or the failure is reported.
    """
    tsrel = ROOT / "numfast-native" / "ts-relational"
    entry = tsrel / "dist" / "index.browser.js"
    worker = tsrel / "dist" / "worker.js"
    srcs = sorted((tsrel / "src").glob("*.ts"))
    stale = not entry.exists() or not worker.exists()
    if not stale and srcs:
        newest = max(p.stat().st_mtime for p in srcs)
        stale = entry.stat().st_mtime < newest
    if not stale:
        return {"rebuilt": False, "dist": str(tsrel / "dist")}
    tsc = tsrel.parent / "ts" / "node_modules" / "typescript" / "bin" / "tsc"
    if not tsc.exists():
        return {"rebuilt": False, "error": f"tsc not found at {tsc}"}
    r = run(["node", str(tsc), "-p", str(tsrel / "tsconfig.json")],
            cwd=str(tsrel), timeout=600)
    return {"rebuilt": bool(r["ok"]), "ms": r["ms"],
            "error": None if r["ok"] else (r["stderr"] or "")[-800:]}


def check(name, ok, detail=None):
    return {"check": name, "ok": bool(ok), "detail": detail}


def table_checksum(table):
    """Content checksum of a NumFast Table (Arrow IPC when available)."""
    h = hashlib.sha256()
    for name in table.names:
        col = table.column(name)
        h.update(name.encode())
        h.update(b"\x00")
        h.update(str(col.dtype).encode())
        h.update(b"\x00")
        try:
            arr = col.to_arrow()
            import pyarrow as pa
            buf = pa.BufferOutputStream()
            t = pa.table({"v": arr})
            with pa.ipc.new_stream(buf, t.schema) as w:
                w.write_table(t)
            h.update(buf.getvalue().to_pybytes())
        except Exception:  # noqa: BLE001
            h.update(np.ascontiguousarray(col.to_numpy_view()).tobytes())
    return "sha256:" + h.hexdigest()
