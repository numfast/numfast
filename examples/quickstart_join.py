# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""quickstart_join.py -- join, derive, group by a composite key, check it.

    export PYTHONPATH="<repo>/src"      # PowerShell: $env:PYTHONPATH="<repo>/src"
    python examples/quickstart_join.py

Two small tables: orders (region, product id, units) and prices
(product id, price). Join orders to prices on the product id with the
public nf.join, derive revenue, then group by the COMPOSITE key
(region, product) with sum/count -- and assert the result equals
pandas, group by group, in sorted key order. Self-contained: no data
files, no new dependencies.

Requires a checkout of the current tree: composite group is newer than
the published PyPI 0.2.1 package (see docs/QUICKSTART.md).
"""

import sys

import numpy as np
import pandas as pd

import numfast as nf


def main():
    orders = pd.DataFrame({
        "region":  ["emea", "apac", "emea", "amer", "apac", "emea", "apac"],
        "product": [1, 2, 1, 3, 2, 3, 1],
        "units":   [3, 5, 2, 7, 1, 4, 6],
    })
    prices = pd.DataFrame({
        "product": [1, 2, 3],
        "price":   [10.0, 4.0, 2.5],
    })

    # --- 1. join on product id through the public nf.join ------------
    joined = nf.join(
        nf.from_numpy(orders["product"].to_numpy(np.int32)),
        nf.from_numpy(np.arange(len(orders), dtype=np.int32)),
        nf.from_numpy(prices["product"].to_numpy(np.int32)),
        nf.from_numpy(np.arange(len(prices), dtype=np.int32)),
        how="left")
    right_idx = np.asarray(joined["right"].to_numpy())
    valid = np.asarray(joined["valid"].to_numpy(), dtype=bool)

    # --- 2. derive revenue (unmatched rows keep NaN) -----------------
    price = np.full(len(orders), np.nan)
    price[valid] = prices["price"].to_numpy()[right_idx[valid]]
    frame = orders.assign(price=price)
    frame["revenue"] = frame["units"] * frame["price"]

    # --- 3. composite group: two key columns in one group() ----------
    result = (nf.from_pandas(frame)
              .query()
              .group(["region", "product"], {"revenue": ("sum", "count")})
              .compile())
    got = result.to_pandas().reset_index(drop=True)

    want = (frame.groupby(["region", "product"], as_index=False)
            .agg(revenue_sum=("revenue", "sum"),
                 revenue_count=("revenue", "count"))
            .rename(columns={"revenue_sum": "revenue.sum",
                             "revenue_count": "revenue.count"})
            .sort_values(["region", "product"]).reset_index(drop=True))

    print("NumFast:")
    print(got.to_string(index=False))
    print()
    print("pandas:")
    print(want.to_string(index=False))
    print()

    # Key order, values, counts and group membership must all agree.
    assert list(got["region"]) == list(want["region"]), "region keys differ"
    assert list(got["product"].astype(np.int64)) == list(want["product"]), \
        "product keys differ"
    np.testing.assert_allclose(got["revenue.sum"].astype(np.float64),
                               want["revenue.sum"].to_numpy(), rtol=1e-12)
    assert list(got["revenue.count"].astype(np.int64)) == \
        list(want["revenue.count"]), "counts differ"
    print(f"OK: {len(got)} composite groups agree with pandas "
          f"(keys, sums, counts).")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
