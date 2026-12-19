# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""Fast correctness checks for the S19 workloads - safe for normal CI.

    python check.py                 # every check that can run here
    python check.py --only wigner   # one check
    python check.py --json out.json

Checks:

  tabular   a 100k-row table with the H2O shape goes CSV -> NumFast -> the
            five groupby questions, every answer compared with pandas.
            Synthetic data, fixed seed 42, generated in a temp dir.
  wigner    the direct Fock-basis oracle against analytic states, then -
            only when a tensor backend exists - the real WGSL kernel at
            grid 17 against that oracle.
  node      (optional) the Node W2 workload at one repeat, only when the
            prepared fixture exists and node is on PATH.

The large performance workloads are NOT run here: they live in
w1_h2o_python.py / w2_h2o_node.mjs / w3_h2o_browser_worker.mjs / w4_wigner.py
and are orchestrated by run_all.py.
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from common import write_json  # noqa: E402

SEED = 42


def make_h2o_like(n=100_000, seed=SEED):
    """Deterministic table with the H2O column structure (not the H2O data)."""
    rng = np.random.default_rng(seed)
    k1, k3 = 100, 10_000
    return pd.DataFrame({
        "id1": [f"id{i:03d}" for i in rng.integers(0, k1, n)],
        "id2": [f"id{i:03d}" for i in rng.integers(0, k1, n)],
        "id3": [f"id{i:05d}" for i in rng.integers(0, k3, n)],
        "id4": rng.integers(0, k1, n).astype(np.int32),
        "id5": rng.integers(0, k3, n).astype(np.int32),
        "id6": rng.integers(0, k3, n).astype(np.int32),
        "v1": rng.random(n) * 100,
        "v2": rng.random(n) * 100,
        "v3": rng.random(n) * 100,
    })


QUERIES = {
    "Q1": ("id1", {"v1": ("sum", "count")}),
    "Q2": ("id2", {"v2": ("mean", "min", "max")}),
    "Q3": ("id3", {"v1": ("sum",), "v3": ("mean",)}),
    "Q4": ("id4", {"v1": ("mean",), "v3": ("mean",)}),
    "Q5": ("id6", {"v1": ("sum",), "v3": ("mean",)}),
}


def check_tabular():
    import numfast as nf
    df = make_h2o_like()
    problems = []
    with tempfile.TemporaryDirectory() as td:
        csv = Path(td) / "h2o_like.csv"
        df.to_csv(csv, index=False)
        for label, tbl in (
            ("from_pandas", nf.from_pandas(df)),
            ("from_csv", nf.from_csv(csv, schema={
                "id1": "text", "id2": "text", "id3": "text",
                "id4": "int32", "id5": "int32", "id6": "int32",
                "v1": "float64", "v2": "float64", "v3": "float64"})),
        ):
            for q, (key, aggs) in QUERIES.items():
                got = tbl.query().group(key, aggs).compile().to_pandas()
                got = got.set_index(key).sort_index()
                want = df.groupby(key, sort=True)[list(aggs)].agg(
                    {c: list(v) for c, v in aggs.items()}).sort_index()
                want.columns = [".".join(c) if isinstance(c, tuple) else c
                                for c in want.columns]
                if len(got) != len(want):
                    problems.append(f"{label}/{q}: rows {len(got)} != {len(want)}")
                    continue
                for col in want.columns:
                    g = got[col].to_numpy().astype("float64")
                    w = want[col].to_numpy().astype("float64")
                    if not np.allclose(g, w, rtol=1e-9, atol=0):
                        problems.append(f"{label}/{q}/{col}: maxdiff {np.abs(g - w).max()}")
    return {"ok": not problems, "problems": problems, "rows": len(df)}


def is_environment_limit(exc: BaseException) -> bool:
    """True only for a missing wgpu install or a missing GPU adapter.

    A narrow allowlist on purpose: a tensor backend that is not webgpu, a
    shader compile error or a bad binding must surface as a failure, not be
    skipped as an environment limit.
    """
    msg = f"{type(exc).__name__}: {exc}"
    low = msg.lower()
    return ((isinstance(exc, ImportError) and "wgpu" in low)
            or any(s in low for s in (
                "no adapter", "adapter not found", "no suitable gpu adapter",
                "no gpu adapter", "webgpu not available")))


def check_wigner(grid=17):
    import numfast as nf
    sys.path.insert(0, str(HERE))
    import w4_wigner as w4

    problems = []
    # 1. the oracle against analytic states (no GPU): vacuum and |1><1|
    xvec = np.linspace(-3, 3, 21)
    X, Y = np.meshgrid(xvec, xvec)
    r2 = X * X + Y * Y
    rho0 = np.zeros((w4.N, w4.N), complex)
    rho0[0, 0] = 1
    w0 = w4.oracle_direct(rho0, xvec)
    e0 = np.abs(w0 - np.exp(-r2) / math.pi).max()
    if e0 > 1e-14:
        problems.append(f"vacuum oracle maxdiff {e0}")
    rho1 = np.zeros((w4.N, w4.N), complex)
    rho1[1, 1] = 1
    w1 = w4.oracle_direct(rho1, xvec)
    e1 = np.abs(w1 - (2 * r2 - 1) * np.exp(-r2) / math.pi).max()
    if e1 > 1e-14:
        problems.append(f"|1> oracle maxdiff {e1}")

    # 2. the real kernel, only where a tensor backend exists
    kernel = {"ran": False}
    try:
        res = w4.run(grid=grid, repeats=1, use_qutip=False)
        kernel = {"ran": True, "grid": grid,
                  "max_abs": res["oracle_direct"]["max_abs"],
                  "outside_tol": res["oracle_direct"]["outside_tol"]}
        if res["oracle_direct"]["outside_tol"]:
            problems.append(
                f"kernel vs oracle outside tol: {res['oracle_direct']}")
    except Exception as exc:
        msg = f"{type(exc).__name__}: {exc}"
        if is_environment_limit(exc):
            kernel = {"ran": False, "skip": msg[:300]}
        else:
            problems.append(f"kernel raised: {msg[:500]}")
    return {"ok": not problems, "problems": problems, "kernel": kernel}


def check_node():
    node = shutil.which("node")
    fixture = HERE / "data" / "h2o_1e6"
    if node is None:
        return {"ok": True, "skip": "node not on PATH"}
    if not (fixture / "manifest.json").exists():
        return {"ok": True, "skip": "fixture not prepared (prepare_h2o.py)"}
    out = subprocess.run(
        [node, str(HERE / "w2_h2o_node.mjs"), "--repeats", "1",
         "--out", str(Path(tempfile.gettempdir()) / "s19_w2_check.json")],
        capture_output=True, text=True, timeout=900)
    if out.returncode != 0:
        return {"ok": False, "problems": [out.stderr[-800:]]}
    res = json.loads(out.stdout)
    return {"ok": bool(res["correct"] and res["baseline_correct"]),
            "engine_total_ms": res["queries_total_ms"]}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--only", choices=["tabular", "wigner", "node"])
    ap.add_argument("--json", default=None)
    args = ap.parse_args()

    import numfast  # noqa: F401  (a missing install fails loudly, not silently)
    checks = {}
    if args.only in (None, "tabular"):
        checks["tabular"] = check_tabular()
    if args.only in (None, "wigner"):
        checks["wigner"] = check_wigner()
    if args.only in (None, "node"):
        checks["node"] = check_node()

    ok = all(c["ok"] for c in checks.values())
    for name, c in checks.items():
        extra = c.get("skip") or c.get("problems") or ""
        print(f"{name}: {'PASS' if c['ok'] else 'FAIL'} {extra}")
    if args.json:
        write_json(args.json, checks)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
