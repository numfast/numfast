# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""S21 shared benchmark plumbing: data, timing, RSS, child processes.

Every S21 benchmark has the same shape: a parent that measures medians in
process and a ``--case`` child mode that measures ONE phase in a fresh
process (for an honest peak RSS and a cold read). The child prints its
result as one ``S21JSON:`` line; the parent collects it.

Inputs are fixed and hashed, never regenerated silently: the H2O 1e6 table
comes from the committed S19 fixture, and the CSV is rebuilt from it once
(same logical data, recorded SHA) because the original CSV lives outside
the repository.
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FIXTURE = ROOT / "benchmarks" / "s19_real_workloads" / "data" / "h2o_1e6"
RESULTS = HERE / "results"
TMP = Path(os.environ.get("S21_TMP", str(Path(tempfile.gettempdir()) / "s21_storage")))
SEED = 42
MARK = "S21JSON:"


# -- process facts ----------------------------------------------------------

def peak_rss_mb():
    """Peak resident set of THIS process (high-water mark), in MB.

    Windows: GetProcessMemoryInfo(PeakWorkingSetSize); Linux: VmHWM.
    -1 when the platform gives no answer (never a guessed number).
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
        except Exception:
            return -1.0
    try:
        with open("/proc/self/status", encoding="ascii") as fh:
            for line in fh:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1]) / 1024.0
    except OSError:
        pass
    return -1.0


def env_meta():
    import platform
    import numfast
    out = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "python_impl": platform.python_implementation(),
        "cpu_count": os.cpu_count(),
        "numpy": np.__version__,
        "numfast": getattr(numfast, "__version__", "?"),
        "seed": SEED,
        "peak_rss_mb_this_process": round(peak_rss_mb(), 1),
    }
    for mod in ("pyarrow", "pandas", "zstandard", "pyzstd"):
        try:
            m = __import__(mod)
            out[mod] = getattr(m, "__version__", "?")
        except Exception:
            out[mod] = None
    return out


# -- files -----------------------------------------------------------------

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            b = fh.read(1 << 22)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def file_bytes(path):
    return int(Path(path).stat().st_size)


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


def timed(fn, repeats=3):
    """Call fn repeats times; return (median ms, all ms, last result)."""
    times = []
    result = None
    for _ in range(int(repeats)):
        t = time.perf_counter()
        result = fn()
        times.append((time.perf_counter() - t) * 1000.0)
    return median(times), times, result


# -- H2O 1e6 input ----------------------------------------------------------

def h2o_csv():
    """Path to the H2O 1e6x9 CSV rebuilt from the committed fixture.

    The original CSV is not in the repository (S20 manifest records its
    SHA-256). The fixture is the exact same data as int32 codes + dictionaries
    + f64 buffers, so the rebuilt CSV is the same logical table; its own SHA
    is recorded next to the fixture's source SHA.
    """
    TMP.mkdir(parents=True, exist_ok=True)
    csv = TMP / "G1_1e6_1e2_0_0.csv"
    if csv.exists():
        return csv
    import pandas as pd
    cols = json.load(open(FIXTURE / "columns.json", encoding="utf-8"))
    data = {}
    for c in cols:
        name = c["name"]
        if c.get("text"):
            codes = np.fromfile(FIXTURE / c["file"], dtype=np.int32)
            vals = np.asarray(c["dictionary"], dtype=object)
            data[name] = vals[codes]
        else:
            dt = np.int32 if c["lane"] == "int32" else np.float64
            data[name] = np.fromfile(FIXTURE / c["file"], dtype=dt)
    df = pd.DataFrame(data)
    tmp = csv.with_suffix(".part")
    df.to_csv(tmp, index=False)
    os.replace(tmp, csv)
    return csv


def h2o_source_meta(csv):
    manifest = load_json(FIXTURE / "manifest.json")
    return {"csv": str(csv), "csv_sha256": sha256_file(csv),
            "csv_bytes": file_bytes(csv),
            "fixture_source_csv_sha256": manifest["source_csv_sha256"],
            "rows": manifest["rows"],
            "columns": manifest["columns"]}


# -- generic format paths (b2-b5; b1 keeps its H2O-specific oracle) ----------

def write_any(fmt, table, path, compression="zstd"):
    """Write a Table in one of the compared formats (csv/parquet/arrow/nfs)."""
    import numfast as nf
    if fmt == "csv":
        nf.to_pandas(table).to_csv(path, index=False)
    elif fmt == "parquet":
        import pyarrow.parquet as pq
        pq.write_table(nf.to_arrow(table), path, compression=compression)
    elif fmt == "arrow-ipc":
        import pyarrow as pa
        import pyarrow.ipc as ipc
        arrow = nf.to_arrow(table)
        with pa.OSFile(str(path), "wb") as fh:
            with ipc.new_file(fh, arrow.schema) as w:
                w.write_table(arrow)
    elif fmt.startswith("nfs-"):
        nf.save(table, str(path), profile=fmt.split("-", 1)[1])
    else:
        raise ValueError(fmt)


def read_any(fmt, path, columns=None, schema=None):
    """Read a Table (or a column subset) back from a compared format."""
    import numfast as nf
    if fmt == "csv":
        return nf.from_csv(str(path), columns=columns, schema=schema)
    if fmt == "parquet":
        return nf.from_parquet(str(path), columns=columns)
    if fmt == "arrow-ipc":
        import pyarrow as pa
        import pyarrow.ipc as ipc
        with pa.memory_map(str(path), "rb") as src:
            t = nf.from_arrow(ipc.open_file(src).read_all())
        if columns:
            return nf.Table(nf.get_kernel(),
                            {c: t.column(c) for c in columns})
        return t
    if fmt.startswith("nfs-"):
        return nf.open(str(path), columns=columns)
    raise ValueError(fmt)


def open_any(fmt, path):
    """Metadata-only open, closed before returning; -> None. For open_ms."""
    import numfast as nf
    if fmt in ("csv", "npy"):
        if fmt == "npy":
            with open(path, "rb") as fh:
                fh.read(8)  # magic + version; no data pages touched
        return None
    if fmt == "parquet":
        import pyarrow.parquet as pq
        pf = pq.ParquetFile(str(path))
        pf.close()
        return None
    if fmt == "arrow-ipc":
        import pyarrow as pa
        import pyarrow.ipc as ipc
        src = pa.memory_map(str(path), "rb")
        try:
            ipc.open_file(src)
        finally:
            src.close()
        return None
    if fmt.startswith("nfs-"):
        h = nf.get_kernel().alias["nfs_snapshot_open"](str(path))
        nf.get_kernel().alias["nfs_snapshot_close"](h)
        return None
    raise ValueError(fmt)


def nfs_copy_stats(path):
    """Exact page copy accounting for an NFS v1 file (open only, no data)."""
    import numfast as nf
    a = nf.get_kernel().alias
    h = a["nfs_snapshot_open"](str(path))
    info = a["nfs_snapshot_info"](h)
    a["nfs_snapshot_close"](h)
    st = info["stats"]
    return {k: st[k] for k in ("zero_copy_pages", "materialized_pages",
                              "bytes_materialized", "bytes_read",
                              "bytes_decompressed")}


def check_table(got, want, columns=None):
    """Column-wise equality against an independent in-memory Table."""
    names = columns or want.names
    for name in names:
        x, y = want.column(name), got.column(name)
        assert x.dtype == y.dtype, (name, x.dtype, y.dtype)
        xv, yv = x._validity, y._validity
        assert (xv is None) == (yv is None), name
        good = yv if yv is not None else slice(None)
        assert np.array_equal(np.asarray(x._values)[good],
                              np.asarray(y._values)[good]), name
        if x.dtype == "text":
            assert list(x._sidecar["values"]) == list(y._sidecar["values"]), name




def run_child(script, case, extra=()):
    """Run ``script --case <case>`` in a fresh process; return its JSON."""
    cmd = [sys.executable, str(script), "--case", str(case)] + [str(x) for x in extra]
    env = dict(os.environ)
    src = str(ROOT / "src")
    builder = str(ROOT.parent / "app-builder")
    env["PYTHONPATH"] = os.pathsep.join([src, builder])
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env,
                          cwd=str(ROOT))
    for line in proc.stdout.splitlines():
        if line.startswith(MARK):
            return json.loads(line[len(MARK):])
    raise RuntimeError(
        f"child {script.name} case {case} produced no {MARK} line\n"
        f"stdout:\n{proc.stdout[-3000:]}\nstderr:\n{proc.stderr[-3000:]}")


def child_emit(obj):
    print(MARK + json.dumps(obj, sort_keys=True), flush=True)


def case_parser(description):
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--case", default=None,
                    help="run one phase in this process and print JSON")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--limit", type=int, default=0,
                    help="0 = the full input")
    return ap


def table_markdown(rows, columns):
    """Small markdown table for the console."""
    out = ["| " + " | ".join(columns) + " |",
           "|" + "|".join("---" for _ in columns) + "|"]
    for r in rows:
        out.append("| " + " | ".join(
            (f"{r[c]:.3f}" if isinstance(r.get(c), float) else str(r.get(c, "")))
            for c in columns) + " |")
    return "\n".join(out)
