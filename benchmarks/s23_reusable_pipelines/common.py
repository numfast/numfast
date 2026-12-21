# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""S23 shared measurement helpers: fresh processes, RSS, digests, artifacts.

Every timed case runs in a FRESH process (run_child) and reports its own wall
time, peak RSS and counters as one JSON line. What that does and does not
mean is stated everywhere it is used: a fresh process is not a cold disk --
the OS file cache stays warm unless something drops it, and nothing here
claims to. The layers are named separately in each artifact:

* OS file cache: warm (never dropped; no admin tooling is used to lie);
* NFS page cache: per handle, recorded from the reader's own counters;
* persistent dataset cache: the NfsCache entries (hit/miss per run);
* persistent compute cache: the StageCache entries (hit/miss per run);
* temporary RAM buffers: the block executor's per-block working set,
  visible as the peak RSS delta.
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[1]
TMP_ENV = "S23_TMP"
SEED = 42
MARK = "@@S23@@"


# -- process facts ----------------------------------------------------------

def peak_rss_mb():
    """Peak resident set of THIS process (high-water mark), in MB.

    Windows: GetProcessMemoryInfo(PeakWorkingSetSize); Linux: VmHWM.
    -1 when the platform gives no answer (never a guessed number).
    (Same implementation as the S22 harness.)
    """
    if os.name == "nt":
        try:
            import ctypes
            import ctypes.wintypes as wt

            class PMC(ctypes.Structure):
                _fields_ = [
                    ("cb", wt.DWORD), ("PageFaultCount", wt.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t)]

            psapi = ctypes.WinDLL("psapi")
            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel32.GetCurrentProcess.restype = wt.HANDLE
            psapi.GetProcessMemoryInfo.argtypes = [
                wt.HANDLE, ctypes.POINTER(PMC), wt.DWORD]
            psapi.GetProcessMemoryInfo.restype = wt.BOOL
            pmc = PMC()
            pmc.cb = ctypes.sizeof(PMC)
            ok = psapi.GetProcessMemoryInfo(
                kernel32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb)
            return pmc.PeakWorkingSetSize / 1e6 if ok else -1.0
        except Exception:  # noqa: BLE001
            return -1.0
    try:
        with open("/proc/self/status", encoding="ascii") as fh:
            for line in fh:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1]) / 1024.0
    except OSError:
        pass
    return -1.0


# -- files / artifacts ------------------------------------------------------

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            b = fh.read(1 << 22)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def write_json(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(obj, fh, indent=1, sort_keys=True)
        fh.write("\n")


def load_json(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def median(xs):
    return float(np.median(np.asarray(xs, dtype=np.float64)))


def tmp_root():
    base = os.environ.get(TMP_ENV)
    if base:
        p = Path(base)
    else:
        import tempfile
        p = Path(tempfile.gettempdir()) / "s23_reusable_pipelines"
    p.mkdir(parents=True, exist_ok=True)
    return p


def env_meta():
    import platform
    out = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "cpu_count": os.cpu_count(),
        "numpy": np.__version__,
        "seed": SEED,
        "os_file_cache": "warm (never dropped; no cold-disk claim)",
    }
    for mod in ("pandas", "pyarrow", "psutil", "numfast"):
        try:
            m = __import__(mod)
            out[mod] = getattr(m, "__version__", "?")
        except Exception:  # noqa: BLE001
            out[mod] = None
    return out


# -- deterministic datasets ------------------------------------------------

def ticks_frame(rows=1_000_000, seed=SEED):
    """Irregular, gappy, duplicated, unsorted tick series (floats + ints)."""
    rng = np.random.default_rng(seed)
    gaps_ms = np.maximum(
        0, rng.exponential(scale=150.0, size=rows).round()).astype(np.int64)
    gaps_ms[rng.random(rows) < 0.05] = 0
    gaps_ms[rows // 3] += 30 * 60 * 1000
    ts_us = np.cumsum(gaps_ms) * 1000
    price = 100.0 + np.cumsum(rng.normal(0, 0.05, rows))
    price[rng.random(rows) < 0.05] = np.nan
    volume = rng.integers(1, 500, rows).astype(np.float64)
    volume[rng.random(rows) < 0.04] = np.nan
    symbol = rng.integers(0, 16, rows).astype(np.int32)
    frame = __import__("pandas").DataFrame({
        "ts": __import__("pandas").to_datetime(ts_us, unit="us"),
        "price": price,
        "volume": volume,
        "symbol": symbol,
    })
    # shuffled input order: sorting by time is part of the workload
    return frame.sample(frac=1.0, random_state=seed).reset_index(drop=True)


#: Generator identity of the synthetic series; part of the input pin so a
#: csv from an older generator version is never silently reused.
TICKS_GENERATOR = "s23-ticks-v1"


def read_pin(path):
    try:
        return load_json(path)
    except (OSError, ValueError):
        return None


def write_pin(path, obj):
    Path(path).write_text(json.dumps(obj, sort_keys=True) + "\n",
                          encoding="utf-8")


def ensure_csv(path, rows, seed=SEED):
    path = Path(path)
    pin = path.with_suffix(".pin.json")
    want = {"rows": int(rows), "seed": int(seed),
            "generator": TICKS_GENERATOR}
    if path.exists() and read_pin(pin) == want:
        return str(path)
    df = ticks_frame(rows, seed=seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    write_pin(pin, want)
    return str(path)


def artifacts(name, rows):
    """CSV + prepared NFS + cache root for one workload, pinned by content.

    The NFS file is regenerated whenever the CSV content changes, so a stale
    prepared file can never be measured as if it were the current input.
    """
    d = tmp_root() / name
    d.mkdir(parents=True, exist_ok=True)
    csv = d / "ticks.csv"
    nfs = d / "ticks.nfs"
    ensure_csv(csv, rows)
    csv_sha = sha256_file(csv)
    pin = nfs.with_suffix(".pin.json")
    if not nfs.exists() or read_pin(pin) != {"csv_sha256": csv_sha}:
        import numfast as nf
        import pandas as pd
        nf.save(nf.from_pandas(pd.read_csv(csv, parse_dates=["ts"])),
                str(nfs))
        write_pin(pin, {"csv_sha256": csv_sha})
    return {"dir": d, "csv": csv, "nfs": nfs, "cache": d / "cache",
            "csv_sha256": csv_sha}


# -- answers -----------------------------------------------------------------

def answer_sha(frame):
    """Digest of an exact answer frame (a fast wrong answer is not a result)."""
    h = hashlib.sha256()
    for name in frame.columns:
        col = frame[name]
        h.update(str(name).encode())
        h.update(b":")
        if str(col.dtype) in ("object", "string"):
            h.update(repr(col.tolist()).encode())
        else:
            h.update(np.ascontiguousarray(col.to_numpy()).tobytes())
        h.update(b"\n")
    return h.hexdigest()


def nfs_stats(obj):
    st = getattr(obj, "_nfs_stats", None)
    if not st:
        return {}
    keep = ("bytes_read", "bytes_decompressed", "bytes_materialized",
            "pages_zero_copy", "pages_materialized", "cache_hits",
            "cache_misses")
    return {k: st.get(k) for k in keep if k in st}


# -- child process protocol -------------------------------------------------

def child_emit(obj):
    print(MARK + json.dumps(obj, sort_keys=True, default=_default),
          flush=True)


def _default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def run_child(script, case, extra=(), timeout=None):
    """Run ``script --case <case>`` in a fresh process; return its JSON."""
    cmd = [sys.executable, str(script), "--case", str(case)] + \
        [str(x) for x in extra]
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(REPO / "src"),
                                        str(REPO.parent / "app-builder")])
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env,
                          cwd=str(REPO), timeout=timeout)
    for line in proc.stdout.splitlines():
        if line.startswith(MARK):
            return json.loads(line[len(MARK):])
    raise RuntimeError(
        f"child {Path(script).name} case {case} produced no {MARK} line\n"
        f"stdout:\n{proc.stdout[-3000:]}\nstderr:\n{proc.stderr[-3000:]}")


def case_parser(description):
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--case", default=None,
                    help="run one case in this process and print JSON")
    ap.add_argument("--repeats", default="1,2,5,10,20",
                    help="comma-separated repeat counts to report")
    ap.add_argument("--rows", type=int, default=1_000_000)
    ap.add_argument("--data", default=None, help="prepared input path")
    ap.add_argument("--queries", type=int, default=6)
    return ap


def parse_repeats(text):
    return [int(x) for x in str(text).split(",") if str(x).strip()]


def median_at(runs, points):
    """Median over the first N runs, for each N in points (N<=len(runs))."""
    out = {}
    for n in points:
        if n <= len(runs):
            out[str(n)] = round(median(runs[:n]), 3)
    return out


def table_markdown(rows, columns):
    out = ["| " + " | ".join(columns) + " |",
           "|" + "|".join("---" for _ in columns) + "|"]
    for r in rows:
        out.append("| " + " | ".join(
            (f"{r[c]:.1f}" if isinstance(r.get(c), float)
             else str(r.get(c, ""))) for c in columns) + " |")
    return "\n".join(out)


def time_call(fn):
    t = time.perf_counter()
    result = fn()
    return (time.perf_counter() - t) * 1000.0, result
