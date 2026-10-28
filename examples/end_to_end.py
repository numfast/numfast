# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""end_to_end.py -- one complete NumFast program, end to end.

    export PYTHONPATH="C:/App/numfast/numfast/src"
    python examples/end_to_end.py

Ingests a pandas DataFrame, filters, derives a column, groups, sorts, compiles,
and checks the result against pandas. Every stage is exercised in one chain.
"""

import sys

import pandas as pd

import numfast as nf


def main():
    orders = pd.DataFrame({
        "region": ["emea", "apac", "emea", "amer", "apac", "emea", "amer", "emea"],
        "units":  [10.0, 3.0, 7.0, 1.0, 5.0, 2.0, 4.0, 6.0],
        "price":  [2.5, 9.0, 4.0, 11.0, 3.0, 7.5, 5.0, 4.5],
    })

    app = nf.app()

    result = (nf.from_pandas(orders)
              .query()
              .filter(app.c("units") > 2)
              .derive("gross", app.c("units") * app.c("price"))
              .group("region", {"gross": ("sum", "count")})
              .sort("gross.sum", desc=True)
              .compile())

    got = result.to_pandas()

    want = (orders[orders["units"] > 2]
            .assign(gross=lambda d: d["units"] * d["price"])
            .groupby("region", as_index=False)["gross"]
            .agg(["sum", "count"])
            .sort_values("sum", ascending=False)
            .rename(columns={"sum": "gross.sum", "count": "gross.count"})
            .reset_index(drop=True))

    print("NumFast:")
    print(got.to_string(index=False))
    print()
    print("pandas:")
    print(want.to_string(index=False))
    print()

    pd.testing.assert_frame_equal(
        got[["region", "gross.sum", "gross.count"]].reset_index(drop=True),
        want[["region", "gross.sum", "gross.count"]].reset_index(drop=True),
        check_dtype=False)
    print("OK: NumFast and pandas agree on values and order.")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
