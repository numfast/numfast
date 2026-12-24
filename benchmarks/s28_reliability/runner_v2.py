# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""S28 runner for re-executing SAVED submissions (no LLM, no S27 edits).

    python runner_v2.py --submission solution.py --ctx ctx.json --run-out out/

It imports the live checkout's NumFast (PYTHONPATH), records the public
``agent_workflow(op, ...)`` calls the submission makes, executes ``run(ctx)``
and writes result.pkl, answer.json, probe.jsonl and (on failure) error.json
into ``--run-out``. ``ctx["out"]`` is a separate directory owned by the
solution (where it may create output files).
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import pickle
import platform
import sys
import traceback


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--submission", required=True)
    ap.add_argument("--ctx", required=True)
    ap.add_argument("--run-out", required=True)
    args = ap.parse_args(argv)
    os.makedirs(args.run_out, exist_ok=True)
    probe = []

    import importlib.util
    import numfast as nf
    provenance = {
        "timestamp_utc": datetime.datetime.now(
            datetime.timezone.utc).isoformat(),
        "sys_executable": sys.executable,
        "python_version": platform.python_version(),
        "numfast_version": getattr(nf, "__version__", None),
        "numfast_file": getattr(nf, "__file__", None),
        "pythonpath": os.environ.get("PYTHONPATH"),
        "numfast_cache_dir": os.environ.get("NUMFAST_CACHE_DIR"),
        "cwd": os.getcwd(),
    }
    with open(os.path.join(args.run_out, "provenance.json"), "w",
              encoding="utf-8") as fh:
        json.dump(provenance, fh, indent=1)
    orig = getattr(nf, "agent_workflow", None)
    if callable(orig):
        def wrapped(op, payload=None):
            probe.append({"api": "agent_workflow:" + str(op),
                          "detail": {"internal": False}})
            return orig(op, payload)
        nf.agent_workflow = wrapped

    try:
        with open(args.ctx, encoding="utf-8") as fh:
            ctx = json.load(fh)
        spec = importlib.util.spec_from_file_location("s28_submission",
                                                      args.submission)
        mod = importlib.util.module_from_spec(spec)
        sys.modules["s28_submission"] = mod
        spec.loader.exec_module(mod)
        result = mod.run(ctx) or {}
        table = result.get("table")
        if table is not None and hasattr(table, "to_pandas"):
            table = table.to_pandas()
        answer = result.get("answer") or {}
        json.dumps(answer, default=str)
        with open(os.path.join(args.run_out, "result.pkl"), "wb") as fh:
            pickle.dump({"table": table, "answer": answer}, fh)
        with open(os.path.join(args.run_out, "answer.json"), "w",
                  encoding="utf-8") as fh:
            json.dump(answer, fh, indent=1, default=str)
        return 0
    except Exception as exc:  # noqa: BLE001 - the failure is the result
        with open(os.path.join(args.run_out, "error.json"), "w",
                  encoding="utf-8") as fh:
            json.dump({"type": type(exc).__name__, "message": str(exc),
                       "traceback": traceback.format_exc()[-3000:]},
                      fh, indent=1)
        return 3
    finally:
        with open(os.path.join(args.run_out, "probe.jsonl"), "w",
                  encoding="utf-8") as fh:
            for e in probe:
                fh.write(json.dumps(e, default=str) + "\n")


if __name__ == "__main__":
    raise SystemExit(main())
