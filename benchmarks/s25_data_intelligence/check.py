# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""S25 acceptance checks for the evaluation and the vertical slice.

A check is a claim with a threshold, not a rubber stamp: each line prints the
measured value and the rule. Exit code 1 if any check fails. The honesty
checks (a sampled inference is never exact, a sampled profile never confirms
a key) are hard requirements, not statistical tolerances.
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from common import DATASETS, RESULTS, read_json  # noqa: E402

CHECKS = []


def check(name, ok, detail, rule):
    CHECKS.append({"check": name, "ok": bool(ok), "detail": detail,
                   "rule": rule})


def main():
    ev = read_json(RESULTS / "evaluation.json")
    sl = read_json(RESULTS / "vertical_slice.json")
    ds = ev["datasets"]
    sm = ev["summary"]
    check("datasets", len(ds) == 20 and set(ds) == set(DATASETS),
          f"{len(ds)} datasets", "exactly the 20 declared dataset profiles")
    check("all-plans-valid", sm["all_plans_valid"],
          sm["all_plans_valid"], "every Ingest Plan passes validation")
    check("all-roundtrips-exact", sm["all_roundtrips_exact"],
          sm["all_roundtrips_exact"],
          "every executed plan reads back exactly (values + validity)")
    check("sampled-never-confirms-keys",
          sm["fast_confirmed_keys_from_sampled_profiles"] == 0,
          sm["fast_confirmed_keys_from_sampled_profiles"],
          "a sampled profile never confirms a candidate key")
    bad_labels = 0
    for d in ds.values():
        if d["sampling"]["fast_exactness"] != "sampled":
            continue
        bad_labels += d["sampling"]["fast_stats_labelled_exact"]
    check("sampled-stats-labelled", bad_labels == 0, bad_labels,
          "no statistic of a sampled profile is labelled exact")
    check("min-max-span-coverage",
          (sm["min_max_span_coverage_median"] or 0) >= 0.95,
          sm["min_max_span_coverage_median"],
          "the sample covers >= 95% of the full min..max span (median)")
    check("distinct-low-cardinality",
          (sm["distinct_low_card_rate"] or 0) >= 0.95,
          sm["distinct_low_card_rate"],
          "low-cardinality distinct counts agree with the full profile")
    check("distinct-high-cardinality",
          (sm["distinct_high_card_coverage_median"] or 0) >= 0.8,
          sm["distinct_high_card_coverage_median"],
          "Chao1 sample estimate covers >= 80% of the full distinct count "
          "(median; a lower bound by construction)")
    check("size-prediction-median",
          (sm["recommendation_size_rel_err_median"] or 9) <= 1.0,
          sm["recommendation_size_rel_err_median"],
          "median relative error of the per-column size estimate <= 100%")
    check("size-prediction-rank",
          (sm["recommendation_spearman_median"] or 0) >= 0.5,
          sm["recommendation_spearman_median"],
          "median Spearman correlation of estimated vs measured column "
          "sizes >= 0.5")
    check("compression-saves",
          (sm["storage_compact_ratio_median"] or 9) <= 0.9,
          sm["storage_compact_ratio_median"],
          "compact/zstd file is <= 90% of the fast file (median)")
    check("slice-stages", all(ok for _n, ok in sl["stages"]),
          sl["stages"], "every preflight stage succeeded")
    check("slice-oracle", sl["result"]["matched_oracle"],
          sl["result"], "the adaptive query equals the pandas oracle")
    check("slice-profile", sl["plan"]["decision"] in
          ("measured-workload", "default-with-alternatives"),
          sl["plan"], "the storage profile decision is recorded with its kind")
    fails = [c for c in CHECKS if not c["ok"]]
    for c in CHECKS:
        print(("PASS " if c["ok"] else "FAIL ") + c["check"] +
              f" = {c['detail']!r}  [{c['rule']}]")
    print(f"\n{len(CHECKS) - len(fails)}/{len(CHECKS)} checks passed")
    return 0 if not fails else 1


if __name__ == "__main__":
    sys.exit(main())
