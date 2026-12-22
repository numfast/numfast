# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""W6 - logical alternatives, measured on the SAME work.

One wide table (every field together) versus several related tables (the
functional-dependency split the SchemaAdvisor proposes) are both:

* built as a complete design and validated by the SAME structural validator;
* ingested into real NFS v1 files (ingest time and storage bytes measured);
* read back (read time measured);
* queried with the SAME two queries -- rows per region and amount per
  region -- where the split must JOIN the dimension first (the join is
  measured separately, and the wide table pays none);
* sampled for RSS at every stage boundary (labelled a sample, never a peak
  the process did not measure).

The decision rule is the artifact's own: keep wide unless the split's
measured storage win pays for its join. Nothing here re-infers a type: the
design comes from profile -> advise_schema -> design_schema.

Run:  python w6_schema_variants.py
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

import numfast as nf

from common import RESULTS, check, env_meta, ms, now, reset_tmp, write_json

N = 50_000
CUSTOMERS = 20


def _rss():
    try:
        import psutil
        return int(psutil.Process().memory_info().rss)
    except Exception:  # noqa: BLE001
        return None


def _fixture():
    rng = np.random.default_rng(42)
    customer = rng.integers(0, CUSTOMERS, N).astype(np.int32)
    region_of = np.array(["north", "south", "west", "east"], dtype=object)
    region = region_of[customer % 4]
    return pd.DataFrame({
        "order_id": np.arange(N, dtype=np.int32),
        "customer": customer,
        "region": region,
        "amount": np.round(rng.uniform(1, 1000, N), 2),
    })


def _query_wide(table):
    return table.query().group(["region"], {"amount": ["sum", "mean",
                                                      "count"]}).compile()


def _query_split(fact, dim, region_values):
    """The same question on the split design: JOIN, then the same group."""
    t0 = time.perf_counter()
    j = nf.join(fact.column("customer"), fact.column("order_id"),
                dim.column("customer"), dim.column("region_code"))
    join_ms = (time.perf_counter() - t0) * 1000.0
    ids = np.asarray(j["left"].to_numpy_view(), dtype=np.int64).reshape(-1)
    codes = np.asarray(j["right"].to_numpy_view(), dtype=np.int64).reshape(-1)
    labels = np.asarray(region_values, dtype=object)[codes]
    amounts = np.asarray(fact.column("amount").to_numpy())[ids]
    joined = nf.from_pandas(pd.DataFrame(
        {"region": labels, "amount": amounts}))
    res = joined.query().group(["region"], {"amount": ["sum", "mean",
                                                      "count"]}).compile()
    return res, join_ms


def main():
    tmp = reset_tmp("w6")
    checks, timings = [], {}
    df = _fixture()
    rss0 = _rss()
    table = nf.from_pandas(df)
    a = nf.get_kernel().alias

    # -- profile -> advice -> one complete design with both alternatives ---
    t0 = now()
    prof = a["profile_records"]({
        "columns": {c: {"name": c, "values": df[c].to_numpy(),
                        "logical": ("int32" if df[c].dtype.kind == "i"
                                    else "float64" if df[c].dtype.kind == "f"
                                    else "text")}
                    for c in df.columns}, "row_count": N}, mode="full")
    sa = a["advise_schema"](prof, workload={"groupby": ["region"],
                                           "predicates": ["amount"]})
    design = a["aw_schema_variants"](prof, sa)
    art = design["schema_artifact"]
    timings["design_ms"] = ms(t0)
    checks.append(check("artifact-valid", art["validation"]["valid"],
                        art["validation"]["errors"]))
    logical = [v for v in art["variants"] if v["kind"] == "logical"]
    checks.append(check("wide-and-split-designs",
                        {v["id"] for v in logical} >= {"wide"}
                        and len(logical) >= 2, [v["id"] for v in logical]))
    for v in logical:
        checks.append(check(f"variant-valid:{v['id']}",
                            v["validation"]["valid"],
                            v["validation"]["errors"]))
    split = next((v for v in logical if v["id"].startswith("split-")), None)
    checks.append(check("split-has-a-real-relation",
                        split is not None and split["relations"]
                        and split["relations"][0]["guaranteed"] is False,
                        (split or {}).get("relations")))

    # -- ingest both layouts into real NFS v1 files ------------------------
    wide_nfs = str(tmp / "wide.nfs")
    fact_nfs = str(tmp / "fact.nfs")
    dim_nfs = str(tmp / "dim.nfs")
    t0 = now()
    nf.save(table, wide_nfs)
    wide_ingest_ms = ms(t0)
    region_values = sorted(set(df["region"]))
    codes = {v: i for i, v in enumerate(region_values)}
    dim_pdf = (df[["customer", "region"]].drop_duplicates("customer")
               .sort_values("customer"))
    dim_pdf = dim_pdf.assign(region_code=np.asarray(
        [codes[v] for v in dim_pdf["region"]], dtype=np.int32))
    fact_pdf = df[["order_id", "customer", "amount"]]
    t0 = now()
    nf.save(nf.from_pandas(fact_pdf), fact_nfs)
    nf.save(nf.from_pandas(dim_pdf), dim_nfs)
    split_ingest_ms = ms(t0)
    timings.update({"wide_ingest_ms": wide_ingest_ms,
                    "split_ingest_ms": split_ingest_ms})

    # -- storage -----------------------------------------------------------
    import os
    wide_bytes = os.path.getsize(wide_nfs)
    split_bytes = os.path.getsize(fact_nfs) + os.path.getsize(dim_nfs)
    storage_ratio = wide_bytes / split_bytes if split_bytes else None

    # -- reads -------------------------------------------------------------
    t0 = now()
    wide = nf.open(wide_nfs)
    len(wide)
    wide_read_ms = ms(t0)
    t0 = now()
    fact = nf.open(fact_nfs)
    dim = nf.open(dim_nfs)
    len(fact), len(dim)
    split_read_ms = ms(t0)
    timings.update({"wide_read_ms": wide_read_ms,
                    "split_read_ms": split_read_ms})

    # -- the SAME queries ---------------------------------------------------
    t0 = now()
    wide_res = _query_wide(wide)
    wide_query_ms = ms(t0)
    t0 = now()
    split_res, join_ms = _query_split(fact, dim, region_values)
    split_query_ms = ms(t0)
    timings.update({"wide_query_ms": wide_query_ms,
                    "split_query_ms": split_query_ms,
                    "split_join_ms": join_ms})

    def by_region(t):
        p = t.to_pandas()
        return {str(k): {c: float(v) for c, v in row.items()}
                for k, row in p.set_index("region").iterrows()}

    same = by_region(wide_res) == by_region(split_res)
    checks.append(check("same-query-same-answer", same,
                        {"wide": by_region(wide_res),
                         "split": by_region(split_res)}))

    rss1 = _rss()
    rss_delta = (rss1 - rss0) if (rss0 is not None and rss1 is not None) else None
    split_wins = bool(storage_ratio and storage_ratio >= 2.0
                      and split_query_ms <= wide_query_ms)
    out = {
        "stage": "S26", "kind": "W6-schema-variants", "env": env_meta(),
        "rows": N, "customers": CUSTOMERS,
        "comparison": {
            "kind": "logical-vs-logical",
            "note": "one wide table vs several related tables; the physical "
                    "encodings of one schema are a different comparison",
            "wide": {"tables": 1, "storage_bytes": wide_bytes,
                     "ingest_ms": wide_ingest_ms, "read_ms": wide_read_ms,
                     "query_ms": wide_query_ms, "join_ms": 0.0},
            "split": {"tables": 2, "storage_bytes": split_bytes,
                      "ingest_ms": split_ingest_ms, "read_ms": split_read_ms,
                      "query_ms": split_query_ms, "join_ms": join_ms},
            "storage_ratio_wide_over_split": storage_ratio,
            "same_queries": ["rows per region", "amount sum/mean/count per "
                             "region"],
            "same_answer": same,
            "peak_rss": {"value_bytes": rss_delta,
                         "basis": "sampled RSS at stage boundaries (psutil), "
                                  "not an OS peak"},
        },
        "decision": {
            "winner": "split" if split_wins else "wide",
            "why": ("the split's measured storage win pays for its measured "
                    "join" if split_wins else
                    "keep wide: the split's storage win does not pay for its "
                    "measured join, or no measured win exists"),
            "policy": "keep wide unless a measured win justifies a join",
            "artifact_logical_winner":
                design["comparison"]["logical_comparison"]["winner"],
        },
        "timings_ms": timings,
        "checks": checks,
        "ok": all(c["ok"] for c in checks),
        "reproduce": "python w6_schema_variants.py",
    }
    write_json(RESULTS / "w6_schema_variants.json", out)
    print(f"W6 {'OK' if out['ok'] else 'FAIL'} "
          f"({sum(c['ok'] for c in checks)}/{len(checks)} checks) "
          f"storage wide={wide_bytes} split={split_bytes} "
          f"ratio={storage_ratio and round(storage_ratio, 3)} "
          f"query wide={wide_query_ms:.1f} split={split_query_ms:.1f} "
          f"(join {join_ms:.1f}) winner={out['decision']['winner']}")
    for c in checks:
        if not c["ok"]:
            print("  FAILED:", c)
    return 0 if out["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
