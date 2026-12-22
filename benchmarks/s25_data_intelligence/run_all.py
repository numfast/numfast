# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""Run the whole S25 benchmark: evaluation, vertical slice, acceptance checks.

    python run_all.py            # 20k rows per dataset
    python run_all.py 5000       # smaller, faster
"""

import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PY = sys.executable


def run(args):
    print("$", " ".join(args), flush=True)
    res = subprocess.run(args, cwd=str(HERE))
    if res.returncode != 0:
        raise SystemExit(f"step failed ({res.returncode}): {args}")
    return res.returncode


def main():
    n = sys.argv[1] if len(sys.argv) > 1 else "20000"
    run([PY, "evaluate.py", n])
    run([PY, "vertical_slice.py"])
    run([PY, "check.py"])
    print("S25 benchmark complete")


if __name__ == "__main__":
    main()
