# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""Run the AI integration evaluation set (eval/tasks.py).

    python eval/run_eval.py [--out eval/results.json] [--id t01]

What is measured per task - the WHOLE outcome, not retrieval:

  api_choice   the expected verbs appear in the solution, checked by AST
               (no invented method can pass: the call would not exist)
  executes     the program runs (or refuses when a refusal is the answer)
  semantics    the result equals an independent oracle (pandas/numpy/math)
  backend      where the engine actually ran, from the engine's own
               diagnostic, against the task's allowed set. Only paths that
               expose one (group, GPU tensor, the Node executor class) can be
               checked; every other task records "backend not reported" in
               its notes instead of a silent pass.

A recorded run evaluates the REFERENCE solutions in tasks.py, not a live
model: the harness is model-agnostic (any candidate solution can be
substituted) and this is stated so the result is never read as a model
score.
"""
from __future__ import annotations

import argparse
import ast
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import numfast as nf  # noqa: E402

from tasks import TASKS  # noqa: E402


def called_names(code):
    """Attribute names called anywhere in the solution (AST, not claimed)."""
    tree = ast.parse(code)
    out = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            out.add(node.func.attr)
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            out.add(node.func.id)
    return out


def called_names_js(code):
    """Identifier( occurrences in a JS solution - the AST analogue."""
    import re
    return set(re.findall(r"\b([A-Za-z_$][\w$]*)\s*\(", code))


#: Engine backend names -> the capability registry's names.
BACKEND_NAMES = {"native": "cpu", "numpy": "cpu", "cpu": "cpu",
                 "wasm": "wasm", "worker": "worker",
                 "webgpu": "webgpu", "gpu": "webgpu"}


def registry_backend(name):
    return BACKEND_NAMES.get(str(name).lower(), name)


def plain(x):
    """nf/pandas/numpy value -> a comparable plain value."""
    if isinstance(x, nf.Table):
        return {n: plain(x.column(n)) for n in x.names}
    if isinstance(x, nf.Series):
        s = nf.to_pandas(x)
        return [None if pd.isna(v) else v for v in s.tolist()]
    if isinstance(x, pd.DataFrame):
        return {c: plain(x[c]) for c in x.columns}
    if isinstance(x, pd.Series):
        return [None if pd.isna(v) else v for v in x.tolist()]
    if isinstance(x, dict):
        return {k: plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [plain(v) for v in x]
    if isinstance(x, np.ndarray):
        return [plain(v) for v in x.tolist()]
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    if isinstance(x, float) and math.isnan(x):
        return None
    return x


def same(got, want, tol):
    """Structural equality with an optional float tolerance."""
    if isinstance(want, dict):
        if not isinstance(got, dict) or set(got) != set(want):
            return False
        return all(same(got[k], want[k], tol) for k in want)
    if isinstance(want, (list, tuple)):
        if not isinstance(got, (list, tuple)) or len(got) != len(want):
            return False
        return all(same(g, w, tol) for g, w in zip(got, want))
    if want is None:
        return got is None
    if tol is not None and isinstance(want, (int, float)) and not isinstance(want, bool):
        return isinstance(got, (int, float)) and abs(got - want) <= tol * max(1.0, abs(want))
    return got == want


def run_python(task):
    ns = {"nf": nf, "np": np, "pd": pd, "math": math}
    exec(compile(task["setup"], f"<{task['id']}.setup>", "exec"), ns)  # noqa: S102
    result = {"ops": None, "executes": False, "semantics": False,
              "backend": None, "notes": []}
    try:
        exec(compile(task["solution"], f"<{task['id']}>", "exec"), ns)  # noqa: S102
        result["executes"] = True
    except Exception as e:  # noqa: BLE001
        want = task.get("expect_error")
        msg = f"{type(e).__name__}: {e}"
        if want and want.lower() in msg.lower():
            result["executes"] = True
            result["semantics"] = True
            result["notes"].append(f"refused as expected: {msg[:150]}")
            result["backend"] = "n/a"
            return result
        result["notes"].append(f"raised: {msg[:300]}")
        return result
    if task.get("expect_error"):
        result["notes"].append("expected a refusal, got a result")
        return result
    diag = ns.get("diagnostics") or {}
    result["backend"] = (registry_backend(diag.get("backend"))
                        if diag.get("backend") is not None else None)
    got = plain(ns.get("result"))
    want_ns = dict(ns)
    want = eval(task["oracle"], want_ns)  # noqa: S307 - the eval set is ours
    result["semantics"] = same(got, plain(want), task.get("tolerance"))
    if not result["semantics"]:
        result["notes"].append(f"got {got!r:.200} want {plain(want)!r:.200}")
    return result


def run_node(task):
    result = {"ops": None, "executes": False, "semantics": False,
              "backend": None, "notes": []}
    rel = ROOT / "numfast-native" / "ts-relational"
    fd, path = tempfile.mkstemp(suffix=".mjs", dir=rel)
    import os
    os.close(fd)
    # The backend is read from the executor object the task actually used,
    # not hardcoded: the probe maps the runtime's own class to a registry name.
    probe = ("\nconsole.log('__NF_BACKEND__' + JSON.stringify("
             "typeof a !== 'undefined' && a.executor"
             " ? a.executor.constructor.name : null));\n")
    try:
        Path(path).write_text(task["js_solution"] + probe, encoding="utf-8")
        proc = subprocess.run(["node", Path(path).name], cwd=rel,
                              capture_output=True, text=True, timeout=120)
        if proc.returncode != 0:
            result["notes"].append((proc.stderr or proc.stdout)[-300:])
            return result
        result["executes"] = True
        lines = proc.stdout.strip().splitlines()
        backend_line = [ln for ln in lines if ln.startswith("__NF_BACKEND__")]
        values_lines = [ln for ln in lines if not ln.startswith("__NF_BACKEND__")]
        got = json.loads(values_lines[-1])
        want = json.loads(task["oracle"])
        result["semantics"] = same(got, want, task.get("tolerance"))
        if backend_line:
            runtime_name = json.loads(backend_line[-1][len("__NF_BACKEND__"):])
            result["backend"] = registry_backend(
                {"WasmExecutor": "wasm", "BrowserExecutor": "worker"}.get(
                    runtime_name, runtime_name))
        else:
            result["notes"].append("no backend probe output")
    finally:
        Path(path).unlink(missing_ok=True)
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(HERE / "results.json"))
    ap.add_argument("--id", action="append")
    args = ap.parse_args()
    out = []
    for task in TASKS:
        if args.id and task["id"] not in args.id:
            continue
        entry = {"id": task["id"], "class": task["class"],
                 "request": task["request"], "runtime": task["runtime"]}
        if task["runtime"] == "browser":
            entry["status"] = "NOT_VERIFIED"
            entry["reason"] = task.get("reason", "no browser harness here")
            out.append(entry)
            continue
        if task["runtime"] == "node":
            r = run_node(task)
            code = task["js_solution"]
        else:
            r = run_python(task)
            code = task["solution"]
        r["ops"] = sorted(called_names(code) if task["runtime"] == "python"
                          else called_names_js(code))
        missing = [op for op in task["expect_ops"] if op not in r["ops"]]
        if missing:
            r["notes"].append(f"missing expected ops {missing}")
        allowed = task["allowed_backends"]
        if r["backend"] is None:
            r["notes"].append(
                "backend not reported by this path (no engine diagnostic)")
        # A backend is only checked when the engine reported one: a task with
        # no engine diagnostic (or a refusal) has nothing to compare.
        backend_ok = (r["backend"] in (None, "n/a") or "any" in allowed
                      or r["backend"] in allowed)
        if not backend_ok:
            r["notes"].append(f"backend {r['backend']} not in {allowed}")
        ok = (not missing and r["executes"] and r["semantics"] and backend_ok)
        entry.update(status="PASS" if ok else "FAIL", backend=r["backend"],
                     ops=r["ops"], notes=r["notes"])
        out.append(entry)
    Path(args.out).write_text(json.dumps(out, indent=1) + "\n",
                              encoding="utf-8")
    passed = sum(1 for e in out if e["status"] == "PASS")
    nv = sum(1 for e in out if e["status"] == "NOT_VERIFIED")
    print(f"eval: {passed} pass, {len(out) - passed - nv} fail, {nv} not verified "
          f"of {len(out)} tasks -> {args.out}")
    for e in out:
        if e["status"] != "PASS":
            print(f"  {e['id']}: {e['status']} {e.get('notes') or e.get('reason')}")


if __name__ == "__main__":
    main()
