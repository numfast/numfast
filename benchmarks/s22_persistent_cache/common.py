# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""S22 shared benchmark plumbing: data, timing, RSS, child processes.

Same measurement definitions as S19/S21 (one place, so a number means the
same thing in every table): a parent measures medians in process, a
``--case`` child measures ONE phase in a fresh process (honest peak RSS),
and the child prints its result as one ``S22JSON:`` line.

Inputs are fixed and hashed: the H2O table comes from the committed S19
fixture (1e6 rows); larger row counts tile it deterministically, and every
file's SHA-256 is recorded in the results. Seeds are fixed (42).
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

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FIXTURE = ROOT / "benchmarks" / "s19_real_workloads" / "data" / "h2o_1e6"
RESULTS = HERE / "results"
TMP = Path(os.environ.get(
    "S22_TMP", os.path.join(os.environ.get("TEMP") or "/tmp", "s22_persistent_cache")))
SEED = 42
MARK = "S22JSON:"

#: The five H2O db-benchmark-style groupby questions (as in S19 W1).
QUERIES = {
    "Q1": ("id1", {"v1": ("sum", "count")}),
    "Q2": ("id2", {"v2": ("mean", "min", "max")}),
    "Q3": ("id3", {"v1": ("sum",), "v3": ("mean",)}),
    "Q4": ("id4", {"v1": ("mean",), "v3": ("mean",)}),
    "Q5": ("id6", {"v1": ("sum",), "v3": ("mean",)}),
}

#: The H2O file writes the value columns as doubles.
CSV_SCHEMA = {"id1": "text", "id2": "text", "id3": "text",
              "id4": "int64", "id5": "int64", "id6": "int64",
              "v1": "float64", "v2": "float64", "v3": "float64"}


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
        "cpu_count": os.cpu_count(),
        "numpy": np.__version__,
        "numfast": getattr(numfast, "__version__", "?"),
        "seed": SEED,
    }
    for mod in ("pyarrow", "pandas", "zstandard", "psutil"):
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


def parse_repeats(text):
    """'1,2,5' -> [1, 2, 5]: a sweep of repeat counts, sorted and unique."""
    try:
        out = sorted({int(x) for x in str(text).replace(" ", "").split(",")
                      if x})
    except ValueError:
        raise ValueError(
            f"repeats must be integers, got {text!r}") from None
    if not out or out[0] < 1:
        raise ValueError(f"repeats must be positive, got {text!r}")
    return out


# -- NFS page/copy accounting ------------------------------------------------

#: Exact NFS reader counters recorded for every measured pass.
NFS_COUNTERS = ("zero_copy_pages", "materialized_pages", "bytes_materialized",
                "bytes_read", "bytes_decompressed")

#: The most a Windows measurement can honestly claim without admin cache-drop
#: tools: a fresh process is not a cold disk read.
OS_CACHE_LABEL = (
    "warm-os-cache (not measured cold): the OS file cache was NOT dropped; "
    "a fresh process is not a cold disk read")

#: Label of the best available cold-ish case.
FIRST_READ_LABEL = (
    "first-read-fresh-process: a fresh process opens a path never opened in "
    "this session (hardlink). The OS file cache was NOT dropped (no admin "
    "tools), so this is NOT a cold disk read; it only excludes per-process "
    "and per-path state.")


def nfs_counters(stats):
    """The five NFS page-copy counters from a stats record, or None."""
    if not stats:
        return None
    return {k: int(stats.get(k, 0)) for k in NFS_COUNTERS}


def nfs_stats_of(obj):
    """Counters of the NFS read behind an opened Table/Series/array."""
    return nfs_counters(getattr(obj, "_nfs_stats", None))


def page_cache_facts(stats):
    """Bounded page-cache facts (the ``cache_bytes`` RAM limit and its use)."""
    if not stats:
        return None
    return {k: stats.get(k) for k in ("cache_bytes", "cache_used",
                                     "cache_entries", "cache_hits",
                                     "cache_misses")}


def page_cache_of(obj):
    return page_cache_facts(getattr(obj, "_nfs_stats", None))


def sum_counters(items):
    """Element-wise sum of counter dicts (None entries ignored), or None."""
    items = [i for i in items if i]
    if not items:
        return None
    return {k: sum(int(i.get(k, 0)) for i in items) for k in NFS_COUNTERS}


def repeat_points(runs, points, metrics):
    """Median metrics for each repeat count, from the first N of ``runs``.

    One measurement session, nested points: the N=20 point uses all runs,
    N=1 uses the first. Every raw run stays in the artifact, so any point can
    be recomputed; this is stated in the results, not implied.
    """
    out = {}
    for n in points:
        chunk = runs[:n]
        if len(chunk) < n:
            raise ValueError(f"repeat point {n} needs {n} runs, have "
                             f"{len(chunk)}")
        out[str(n)] = {m: median([r[m] for r in chunk]) for m in metrics}
    return out


# -- H2O input --------------------------------------------------------------

def h2o_frame(rows=1_000_000):
    """The committed S19 H2O fixture as a pandas DataFrame, tiled to rows."""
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
    base = len(df)
    if rows <= base:
        return df.iloc[:rows].reset_index(drop=True)
    reps = (int(rows) + base - 1) // base
    return pd.concat([df] * reps, ignore_index=True).iloc[:rows].reset_index(drop=True)


def h2o_csv(rows=1_000_000):
    """Path to the H2O CSV for ``rows`` rows (rebuilt from the fixture)."""
    TMP.mkdir(parents=True, exist_ok=True)
    csv = TMP / f"G1_{rows}_1e2_0_0.csv"
    if csv.exists():
        return csv
    df = h2o_frame(rows)
    tmp = csv.with_suffix(".part")
    df.to_csv(tmp, index=False)
    os.replace(tmp, csv)
    return csv


def h2o_source_meta(csv, rows):
    manifest = load_json(FIXTURE / "manifest.json")
    return {"csv": str(csv), "csv_sha256": sha256_file(csv),
            "csv_bytes": file_bytes(csv), "rows": int(rows),
            "fixture_source_csv_sha256": manifest["source_csv_sha256"],
            "fixture_rows": manifest["rows"]}


# -- queries ----------------------------------------------------------------

def run_queries(table, names=("Q1", "Q2", "Q3")):
    """Execute and materialize the selected groupby queries once.

    Returns (total ms, per-query ms, rows of the first answer). The lazy
    chain compile and the host materialization are timed together: the
    metric is "a finished compute result", not a deferred plan.
    """
    import numfast as nf
    app = nf.app()
    per = {}
    total0 = time.perf_counter()
    first_rows = None
    for q in names:
        key, aggs = QUERIES[q]
        t0 = time.perf_counter()
        chain = app.query(table).group(key, aggs)
        out = chain.compile()
        frame = out.to_pandas()
        per[q] = (time.perf_counter() - t0) * 1000.0
        if first_rows is None:
            first_rows = len(frame)
    return (time.perf_counter() - total0) * 1000.0, per, first_rows


def query_answer(table, q="Q1"):
    """pandas answer of one query, for cross-format equality checks."""
    import numfast as nf
    app = nf.app()
    key, aggs = QUERIES[q]
    out = app.query(table).group(key, aggs).compile()
    return out.to_pandas().set_index(key).sort_index()


def answer_sha(frame):
    """Stable digest of an answer frame (index + columns + exact floats)."""
    text = frame.to_csv(float_format="%.17g")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# -- natural-format paths ---------------------------------------------------

def write_any(fmt, table, path, profile="fast", block_rows=None):
    import numfast as nf
    if fmt == "csv":
        nf.to_pandas(table).to_csv(path, index=False)
    elif fmt == "parquet":
        import pyarrow.parquet as pq
        pq.write_table(nf.to_arrow(table), path, compression="zstd")
    elif fmt == "arrow-ipc":
        import pyarrow as pa
        import pyarrow.ipc as ipc
        arrow = nf.to_arrow(table)
        with pa.OSFile(str(path), "wb") as fh:
            with ipc.new_file(fh, arrow.schema) as w:
                w.write_table(arrow)
    elif fmt == "nfs":
        nf.save(table, str(path), profile=profile, block_rows=block_rows)
    else:
        raise ValueError(fmt)


def read_any(fmt, path, columns=None):
    import numfast as nf
    if fmt == "csv":
        return nf.from_csv(str(path), schema=CSV_SCHEMA)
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
    if fmt == "nfs":
        return nf.open(str(path), columns=columns)
    raise ValueError(fmt)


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


# -- child processes --------------------------------------------------------

def run_child(script, case, extra=()):
    """Run ``script --case <case>`` in a fresh process; return its JSON."""
    cmd = [sys.executable, str(script), "--case", str(case)] + \
        [str(x) for x in extra]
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
    ap.add_argument("--rows", type=int, default=1_000_000)
    ap.add_argument("--queries", type=int, default=3)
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
