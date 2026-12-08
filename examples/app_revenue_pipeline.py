# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""app_revenue_pipeline.py -- one complete applied task on NumFast.

    export PYTHONPATH="<repo>/src"
    python examples/app_revenue_pipeline.py

Scenario: 200k orders (region, product, units, price) joined to a
product catalogue (product, product_name, list_price), revenue
derived, aggregated per (region, product_name) with the composite
group, top-3 reported and the whole result written to CSV.

Every step is the public API, the result is asserted against an
independent pandas computation before it is written, and the dtypes
are converted explicitly at the boundary (see docs/AGENT_GUIDE.md
"Numeric dtype rules": NumFast keeps the LEFT operand's dtype).
"""
import sys

import numpy as np
import pandas as pd

import numfast as nf


def make_data(seed=42, n=200_000):
    rng = np.random.default_rng(seed)
    orders = pd.DataFrame({
        "order_id": np.arange(n, dtype=np.int64),
        "region": rng.choice(["emea", "apac", "amer", "latam"], n),
        "product": rng.integers(0, 50, n).astype(np.int32),
        "units": rng.integers(1, 50, n).astype(np.int64),
        "price": (rng.random(n) * 100),
    })
    catalogue = pd.DataFrame({
        "product": np.arange(50, dtype=np.int32),
        "product_name": [f"sku-{i:02d}" for i in range(50)],
        "list_price": (np.arange(50) * 1.5 + 10.0),
    })
    return orders, catalogue


def run_pipeline(orders, catalogue):
    # Explicit conversion BEFORE the compute: units is int64, price is
    # float64; int64 * float64 would truncate (left-operand dtype).
    orders = orders.assign(units=orders["units"].astype(np.float64))

    # 1. JOIN orders -> catalogue on product (int32 keys on both sides).
    joined = nf.join(
        nf.from_numpy(orders["product"].to_numpy(np.int32)),
        nf.from_numpy(np.arange(len(orders), dtype=np.int32)),
        nf.from_numpy(catalogue["product"].to_numpy(np.int32)),
        nf.from_numpy(np.arange(len(catalogue), dtype=np.int32)),
        how="left")
    right_idx = np.asarray(joined["right"].to_numpy())
    valid = np.asarray(joined["valid"].to_numpy(), dtype=bool)
    assert valid.all(), "every order product must exist in the catalogue"

    # 2. Attach the joined payload (JOIN output -> table columns).
    frame = orders.assign(
        product_name=catalogue["product_name"].to_numpy()[right_idx],
        list_price=catalogue["list_price"].to_numpy()[right_idx],
    )

    # 3. Derive revenue, then aggregate by the COMPOSITE key.
    app = nf.app()
    result = (nf.from_pandas(frame)
              .query()
              .derive("revenue", app.c("units") * app.c("price"))
              .group(["region", "product_name"],
                     {"revenue": ("sum", "count")})
              .sort("revenue.sum", desc=True)
              .compile())
    return result.to_pandas().reset_index(drop=True)


def check(orders, catalogue, got):
    cat = catalogue.set_index("product")["product_name"]
    frame = orders.assign(
        product_name=cat.loc[orders["product"]].to_numpy(),
        revenue=orders["units"].astype(np.float64) * orders["price"])
    want = (frame.groupby(["region", "product_name"], as_index=False)
            ["revenue"].agg(["sum", "count"]).reset_index()
            .rename(columns={"sum": "revenue.sum", "count": "revenue.count"})
            .sort_values("revenue.sum", ascending=False)
            .reset_index(drop=True))
    assert list(got["region"]) == list(want["region"]), "region order differs"
    assert list(got["product_name"]) == list(want["product_name"]), \
        "product order differs"
    np.testing.assert_allclose(got["revenue.sum"].astype(np.float64),
                               want["revenue.sum"].to_numpy(), rtol=1e-12)
    assert list(got["revenue.count"].astype(np.int64)) == \
        list(want["revenue.count"]), "counts differ"


def main():
    orders, catalogue = make_data()
    got = run_pipeline(orders, catalogue)
    check(orders, catalogue, got)
    print(got.head(3).to_string(index=False))
    print(f"... {len(got)} groups, all checked against pandas")
    got.to_csv("revenue_by_region_product.csv", index=False)
    print("wrote revenue_by_region_product.csv")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
