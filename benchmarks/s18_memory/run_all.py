# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""Run every S18 memory benchmark in this directory.

    python run_all.py            # peak-memory scenarios + ones-policy probe
    python run_all.py --peaks    # only s18_run.py --all
    python run_all.py --ones     # only the ones-policy measurement

A full peak run measures 10M-row sorts and million-row joins in fresh
processes; expect several minutes and several GB of RAM at S18_SCALE=1.
Use S18_SCALE to shrink the scenarios.
"""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    args = sys.argv[1:]
    peaks = not args or "--peaks" in args or "--all" in args
    ones = not args or "--ones" in args or "--all" in args
    if peaks:
        subprocess.run([sys.executable, str(HERE / "s18_run.py"), "--all"],
                       check=True)
    if ones:
        subprocess.run([sys.executable, str(HERE / "ones_policy.py")],
                       check=True)


if __name__ == "__main__":
    main()
