# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""S24 shared helpers.

The measurement plumbing (peaks, hashing, JSON, the deterministic ticks
generator, fresh-process children) is the S23 harness, imported rather than
copied: a number must mean the same thing in both stages. This module only
adds what S24 needs -- the S24 temp root and the answer digest of a Table.
"""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
S23 = REPO / "benchmarks" / "s23_reusable_pipelines"

# Load the S23 harness under its own module name: `import common` would find
# THIS file first (the script directory is on sys.path), and a second
# `common` module with different code is exactly the kind of drift the
# reuse is meant to prevent.
import importlib.util as _ilu  # noqa: E402

_spec = _ilu.spec_from_file_location("s23_common", S23 / "common.py")
C = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(C)

# Re-export the S23 helpers: S24 scripts talk to one module, and every
# number is produced by the same code that produced S23's.
for _name in dir(C):
    if not _name.startswith("_") and _name not in globals():
        globals()[_name] = getattr(C, _name)

ROOT = HERE
RESULTS = HERE / "results"
TMP_ENV = "S24_TMP"


def tmp_root():
    base = os.environ.get(TMP_ENV)
    p = Path(base) if base else (C.tmp_root().parent / "s24_adaptive_planner")
    p.mkdir(parents=True, exist_ok=True)
    return p


def table_answer_sha(table):
    return C.answer_sha(table.to_pandas())


def env_meta():
    env = dict(C.env_meta())
    try:
        import numfast
        env["numfast_extension"] = "AdaptivePlanner"
        env["numfast_version_full"] = getattr(numfast, "__version__", "?")
    except Exception:  # noqa: BLE001
        pass
    return env
