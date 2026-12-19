# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""Shared helpers for the S19 real-workload harness.

One place for: timing, robust statistics, process memory, hashing and JSON
output. Workload scripts import this instead of re-implementing it, so a
number means the same thing in every S19 table.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
DATA = HERE / "data"


def now() -> float:
    """Monotonic clock in seconds."""
    return time.perf_counter()


def ms(since: float) -> float:
    return (now() - since) * 1000.0


def median_iqr(values):
    """(median, iqr, min, max) of a repeat list; iqr = q3 - q1."""
    xs = sorted(float(v) for v in values)
    if not xs:
        return None
    n = len(xs)
    med = statistics.median(xs)
    if n < 4:
        return med, xs[-1] - xs[0], xs[0], xs[-1]
    q1 = xs[n // 4]
    q3 = xs[(3 * n) // 4]
    return med, q3 - q1, xs[0], xs[-1]


try:
    import psutil

    def rss_mb() -> float:
        return psutil.Process().memory_info().rss / 2**20

    def peak_rss_mb() -> float:
        """Process peak working set (Windows) or max RSS (POSIX)."""
        mi = psutil.Process().memory_info()
        peak = getattr(mi, "peak_wset", None)
        if peak is None:  # POSIX: ru_maxrss (KiB on Linux, bytes on macOS)
            import resource
            ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            peak = ru * 1024 if sys.platform.startswith("linux") else ru
        return peak / 2**20

except ImportError:  # psutil is a benchmark dependency, not a runtime one
    def rss_mb() -> float:
        return float("nan")

    def peak_rss_mb() -> float:
        return float("nan")


def sha256_file(path, chunk=1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def env_meta() -> dict:
    """The environment every S19 number was produced in.

    No absolute local paths: the interpreter is identified by implementation
    and version, the data by its file name and sha256 in the workload
    manifests, so the results are portable and reproducible elsewhere.
    """
    meta = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": sys.version.split()[0],
        "python_impl": platform.python_implementation(),
        "cpu_count": os.cpu_count(),
        "numfast_threads_env": os.environ.get("NUMFAST_THREADS", "<unset>"),
        "when": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    try:
        import psutil
        meta["cpu_logical"] = psutil.cpu_count()
        meta["cpu_physical"] = psutil.cpu_count(logical=False)
        meta["ram_gb"] = round(psutil.virtual_memory().total / 1e9, 1)
    except ImportError:
        pass
    for mod in ("numpy", "pandas", "polars", "duckdb", "pyarrow", "scipy"):
        try:
            m = __import__(mod)
            meta[mod] = getattr(m, "__version__", "?")
        except ImportError:
            pass
    return meta


def write_json(path, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, sort_keys=False) + "\n",
                    encoding="utf-8")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def run_child(args, env_extra=None, timeout=1800) -> dict:
    """Run a workload child process and return its JSON stdout.

    The child prints exactly one JSON document on the last line; anything
    before it (log lines) is kept in ``log`` for the artifact.
    """
    env = dict(os.environ)
    if env_extra:
        env.update(env_extra)
    proc = subprocess.run([sys.executable, *args], capture_output=True,
                          text=True, timeout=timeout, env=env)
    lines = (proc.stdout or "").strip().splitlines()
    if proc.returncode != 0 or not lines:
        raise SystemExit(
            f"child failed ({proc.returncode}): {' '.join(args)}\n"
            f"--- stdout ---\n{proc.stdout}\n--- stderr ---\n{proc.stderr}")
    try:
        out = json.loads(lines[-1])
    except json.JSONDecodeError:
        raise SystemExit(f"child did not end with JSON: {lines[-1][:200]}")
    out["log"] = lines[:-1]
    out["stderr"] = (proc.stderr or "").strip().splitlines()[-10:]
    return out


def fmt_table(rows, cols, widths=None) -> str:
    """Small fixed-width table for reports (no pandas dependency)."""
    widths = widths or {}
    w = [max(len(str(c)), *(len(str(r.get(c, ""))) for r in rows)) if rows
         else len(str(c)) for c in cols]
    w = [widths.get(c, wi) for c, wi in zip(cols, w)]
    head = "  ".join(str(c).ljust(wi) for c, wi in zip(cols, w))
    sep = "  ".join("-" * wi for wi in w)
    body = "\n".join(
        "  ".join(str(r.get(c, "")).ljust(wi) for c, wi in zip(cols, w))
        for r in rows)
    return f"{head}\n{sep}\n{body}"
