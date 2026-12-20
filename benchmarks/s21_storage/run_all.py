# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""Run every S21 storage benchmark into results/.

    python benchmarks/s21_storage/run_all.py [--repeats 3] [--only b1,b3]

Each script is an independent process (its own kernel, its own peak RSS);
the JSON files land in results/ and the README quotes them.
"""

import argparse
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SCRIPTS = {
    "b1": "b1_h2o_pipeline.py",
    "b2": "b2_text_dictionary.py",
    "b3": "b3_series_time.py",
    "b4": "b4_streaming.py",
    "b5": "b5_chunk_size.py",
}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--only", default=None, help="comma list: b1,b3 (default all)")
    args = ap.parse_args(argv)
    want = (list(SCRIPTS) if args.only is None
            else [x.strip() for x in args.only.split(",") if x.strip()])
    unknown = [x for x in want if x not in SCRIPTS]
    if unknown:
        raise SystemExit(f"unknown benchmark ids {unknown}; have {list(SCRIPTS)}")
    for key in want:
        script = HERE / SCRIPTS[key]
        print(f"=== {key}: {script.name} ===", flush=True)
        subprocess.run([sys.executable, str(script), "--repeats",
                        str(args.repeats)], cwd=str(ROOT), check=True)
    print("done:", ", ".join(sorted(p.name for p in (HERE / "results").glob("*.json"))))


if __name__ == "__main__":
    main()
