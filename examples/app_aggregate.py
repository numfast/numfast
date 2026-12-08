# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""app_aggregate.py -- a complete little app: CSV in, grouped CSV out.

    export PYTHONPATH="<repo>/src"
    python examples/app_aggregate.py                    # generated sample
    python examples/app_aggregate.py --in orders.csv --out by_region.csv

Shape of a real NumFast program: boundary adapter -> lazy Chain ->
group -> compile -> boundary adapter out, with an oracle assertion
before anything is written. Copy this file as the starting point for
an application; it is deliberately not a fragment.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import numfast as nf


def sample_frame(n=200_000, seed=42):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "region": rng.choice(["emea", "apac", "amer", "latam"], n),
        "units": rng.integers(1, 50, n).astype(np.int32),
        "price": (rng.random(n) * 100).astype(np.float32),
    })


def aggregate(df):
    # boundary -> chain -> group -> compile -> boundary
    result = (nf.from_pandas(df)
              .query()
              .group("region", {"units": ("sum", "count"),
                                "price": ("mean",)})
              .sort("units.sum", desc=True)
              .compile())
    return result.to_pandas()


def check(df, got):
    want = (df.groupby("region", as_index=False)
            .agg(units_sum=("units", "sum"),
                 units_count=("units", "count"),
                 price_mean=("price", "mean"))
            .rename(columns={"units_sum": "units.sum",
                             "units_count": "units.count",
                             "price_mean": "price.mean"})
            .sort_values("units.sum", ascending=False)
            .reset_index(drop=True))
    pd.testing.assert_frame_equal(
        got.reset_index(drop=True), want, check_dtype=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", default=None,
                    help="input CSV (default: generated 200k sample)")
    ap.add_argument("--out", dest="out", default=None,
                    help="output CSV (default: print only)")
    args = ap.parse_args()
    df = pd.read_csv(args.inp) if args.inp else sample_frame()
    got = aggregate(df)
    check(df, got)  # never write a result that has not been checked
    print(got.to_string(index=False))
    if args.out:
        got.to_csv(args.out, index=False)
        print(f"wrote {args.out} ({len(got)} groups, "
              f"checked against pandas)")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
