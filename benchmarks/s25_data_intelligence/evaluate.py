# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""S25 evaluation: 20 dataset profiles, recommendations vs measurements.

For each of the 20 reproducible dataset profiles the script answers four
questions SEPARATELY (never mixed into one score):

1. SAMPLING quality -- how close is the fast (sampled) profile to the full
   profile: per-statistic agreement and the distinct-count relative error;
2. FULL-PROFILE quality -- is the profile exact, and what did the full pass
   prove that the sample only hypothesised (confirmed keys);
3. RECOMMENDATION vs MEASUREMENT -- the Ingest Plan's per-column size
   estimate against a real one-column NFS v1 file of the whole column, and
   the rank correlation between estimated and measured column sizes;
4. FINAL STORAGE quality -- the measured compact/fast file ratio, the exact
   round trip of the executed plan, and the honest NET-SAVING check: the
   extra ingest cost (compression + profiling) divided by the per-read
   saving gives the break-even number of reads (None when a read never pays).

Writes results/evaluation.json.
"""

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(HERE)), "src"))

import numfast as nf  # noqa: E402

from common import (DATASETS, N_DEFAULT, RESULTS, build, dataset_profiles,  # noqa: E402
                    env_meta, median, ms, now, tmp_root, write_json)

SAMPLE_ROWS = 4096
VARIANTS = [
    {"name": "fast", "profile": "fast", "codecs": []},
    {"name": "compact-zstd", "profile": "compact", "codecs": ["zstd"]},
    {"name": "compact-zlib", "profile": "compact", "codecs": ["zlib"]},
]
ONE_COL = [{"name": "fast", "profile": "fast", "codecs": []}]


def rel_err(pred, meas):
    if meas == 0:
        return None
    return abs(float(pred) - float(meas)) / float(meas)


def _ranks(xs):
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    ranks = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    return ranks


def spearman(xs, ys):
    if len(xs) < 3:
        return None
    rx, ry = _ranks(xs), _ranks(ys)
    mx, my = np.mean(rx), np.mean(ry)
    sx = np.sqrt(np.sum((np.array(rx) - mx) ** 2))
    sy = np.sqrt(np.sum((np.array(ry) - my) ** 2))
    if sx == 0 or sy == 0:
        return None
    return float(np.sum((np.array(rx) - mx) * (np.array(ry) - my)) / (sx * sy))


def compare_fast_full(fast, full):
    """Sampling quality: fast inference against the full profile.

    Min/max are extreme-order statistics: a sample almost never hits the
    population's extreme, so exact equality is the wrong metric. What is
    reported instead is the RANGE COVERAGE (how much of the full span the
    sample sees) and the share of columns whose min and max are within 5%
    of the full span. The distinct count is split by cardinality: exact
    match for low-cardinality columns, coverage (a lower bound by
    construction) for high-cardinality ones.
    """
    matches = {"null_count": [0, 0], "monotonic": [0, 0], "time": [0, 0],
               "text": [0, 0]}
    span_cov = []
    min_max_within_5pct = [0, 0]
    distinct_low = [0, 0]
    distinct_high_cov = []
    for cf, cu in zip(fast["columns"], full["columns"]):
        sf, su = cf["stats"], cu["stats"]
        if "null_count" in su:
            matches["null_count"][1] += 1
            matches["null_count"][0] += int(
                sf["null_count"]["value"] == su["null_count"]["value"])
        if "monotonic" in su:
            matches["monotonic"][1] += 1
            matches["monotonic"][0] += int(
                sf["monotonic"]["value"] == su["monotonic"]["value"])
        if "time" in su:
            matches["time"][1] += 1
            vf, vu = sf["time"]["value"], su["time"]["value"]
            matches["time"][0] += int(
                vf.get("ordered") == vu.get("ordered")
                and vf.get("duplicate_timestamps")
                == vu.get("duplicate_timestamps"))
        if "text" in su and "text" in sf:
            matches["text"][1] += 1
            matches["text"][0] += int(
                sf["text"]["value"].get("dictionary_size")
                == su["text"]["value"].get("dictionary_size"))
        if "min" in su and "max" in su:
            lo, hi = su["min"]["value"], su["max"]["value"]
            span = float(hi) - float(lo)
            if span > 0:
                min_max_within_5pct[1] += 1
                fl, fh = sf["min"]["value"], sf["max"]["value"]
                ok = (abs(float(fl) - float(lo)) <= 0.05 * span
                      and abs(float(fh) - float(hi)) <= 0.05 * span)
                min_max_within_5pct[0] += int(ok)
                span_cov.append((float(fh) - float(fl)) / span)
        if "distinct_count" in su:
            d_fast = sf["distinct_count"]["value"]
            d_full = su["distinct_count"]["value"]
            if d_full <= 100:
                distinct_low[1] += 1
                distinct_low[0] += int(d_fast == d_full)
            elif d_full > 0:
                distinct_high_cov.append(d_fast / d_full)
    exact_stats = sum(1 for c in fast["columns"] for s in c["stats"].values()
                      if s["accuracy"] == "exact")
    all_stats = sum(len(c["stats"]) for c in fast["columns"])
    return {
        "matches": {k: {"matched": v[0], "checked": v[1],
                        "rate": round(v[0] / v[1], 4) if v[1] else None}
                    for k, v in matches.items()},
        "min_max_span_coverage_median": (round(float(np.median(span_cov)), 4)
                                         if span_cov else None),
        "min_max_within_5pct_span": {
            "matched": min_max_within_5pct[0],
            "checked": min_max_within_5pct[1],
            "rate": (round(min_max_within_5pct[0] / min_max_within_5pct[1],
                           4) if min_max_within_5pct[1] else None)},
        "distinct_low_cardinality": {
            "matched": distinct_low[0], "checked": distinct_low[1],
            "rate": (round(distinct_low[0] / distinct_low[1], 4)
                     if distinct_low[1] else None)},
        "distinct_high_card_coverage_median": (
            round(float(np.median(distinct_high_cov)), 4)
            if distinct_high_cov else None),
        "fast_stats_labelled_exact": exact_stats,
        "fast_stats_total": all_stats,
        "fast_exactness": fast["exactness"],
        "full_exactness": full["exactness"],
    }


def column_size_agreement(a, plan, recs, tmp):
    """Plan estimate vs a real one-column NFS v1 file for every column."""
    fields = {f["source_column"]: f for f in plan["fields"]}
    errs, preds, meas = [], [], []
    per_column = {}
    for name, rec in recs["columns"].items():
        one = {"columns": {name: rec}, "row_count": recs["row_count"]}
        tr = a["run_encoding_trials"](one, sample_rows=recs["row_count"],
                                      tmp_dir=tmp, variants=ONE_COL)
        m = tr["trials"][0]["encoded_bytes"]
        p = fields[name]["expected_disk_bytes"]
        preds.append(p)
        meas.append(m)
        e = rel_err(p, m)
        if e is not None:
            errs.append(e)
        per_column[name] = {"predicted": p, "measured": int(m),
                            "rel_err": None if e is None else round(e, 4),
                            "roundtrip": tr["trials"][0]["roundtrip"]["exact"]}
    return {
        "per_column": per_column,
        "rel_err_median": round(float(np.median(errs)), 4) if errs else None,
        "within_2x": (sum(1 for e in errs if e <= 1.0) / len(errs)
                      if errs else None),
        "spearman_column_size": spearman(preds, meas),
    }


def evaluate_dataset(name, a, codecs, tmp):
    recs = build(name)
    n = recs["row_count"]
    t0 = now()
    fast = a["profile_records"](recs, mode="fast", sample_rows=SAMPLE_ROWS,
                                budget_bytes=1 << 24)
    profile_ms = ms(t0)
    full = a["profile_records"](recs, mode="full", budget_bytes=1 << 24)
    adv_fast = a["advise_schema"](fast)
    adv_full = a["advise_schema"](full)
    enc = a["advise_encoding"](fast, available_codecs=codecs)
    trials = a["run_encoding_trials"](recs, sample_rows=SAMPLE_ROWS, tmp_dir=tmp,
                                      variants=VARIANTS)
    plan = a["build_ingest_plan"](fast, schema_advice=adv_fast,
                                  encoding_advice=enc, trials=trials)
    validation = a["validate_ingest_plan"](plan, profile=fast,
                                           available_codecs=codecs)
    out_path = os.path.join(tmp, f"{name}.nfs")
    execution = None
    if validation["valid"]:
        execution = a["execute_ingest_plan"](recs, plan, out_path)
    size_agreement = column_size_agreement(a, plan, recs, tmp)
    by_variant = {t["variant"]: t for t in trials["trials"]}
    fast_t = by_variant.get("fast") or {}
    zstd_t = by_variant.get("compact-zstd") or {}
    extra_ms = ((zstd_t.get("write_ms", 0.0) - fast_t.get("write_ms", 0.0))
                + profile_ms)
    saving_ms = fast_t.get("warm_read_ms", 0.0) - zstd_t.get("warm_read_ms",
                                                            0.0)
    break_even = (round(extra_ms / saving_ms, 3)
                  if saving_ms and saving_ms > 0 else None)
    roles_fast = {c["name"]: c["role"] for c in adv_fast["columns"]}
    roles_full = {c["name"]: c["role"] for c in adv_full["columns"]}
    return {
        "dataset": name,
        "declared_profile": dataset_profiles().get(name),
        "rows": int(n), "columns": len(recs["columns"]),
        "sampling": compare_fast_full(fast, full),
        "full_profile": {
            "exactness": full["exactness"],
            "confirmed_keys": len(adv_full["confirmed"]["candidate_keys"]),
            "confirmed_fds": len(adv_full["confirmed"][
                "functional_dependencies"]),
            "table_kind": (full.get("table") or {}).get("likely_kind"),
        },
        "fast_profile": {
            "confirmed_keys": len(adv_fast["confirmed"]["candidate_keys"]),
            "table_kind": (fast.get("table") or {}).get("likely_kind"),
            "roles_agree_with_full": roles_fast == roles_full,
            "memory_mode": (fast.get("memory") or {}).get("mode"),
        },
        "recommendation_vs_measurement": size_agreement,
        "storage_quality": {
            "fast_bytes": fast_t.get("encoded_bytes"),
            "compact_zstd_bytes": zstd_t.get("encoded_bytes"),
            "compact_ratio": (round(zstd_t["encoded_bytes"]
                                    / fast_t["encoded_bytes"], 4)
                              if fast_t.get("encoded_bytes") else None),
            "roundtrip_exact": zstd_t.get("roundtrip", {}).get("exact"),
            "plan_valid": validation["valid"],
            "plan_execution_exact": bool(
                execution and execution["verification"]["exact"]),
            "plan_bytes": execution["bytes"] if execution else None,
        },
        "net_saving": {
            "profile_ms": round(profile_ms, 3),
            "extra_ingest_ms": round(extra_ms, 3),
            "per_read_saving_ms": round(saving_ms, 3),
            "break_even_reads": break_even,
            "verdict": ("pays back after the first reads"
                        if break_even is not None and break_even <= 3
                        else "barely pays back" if break_even is not None
                        and break_even <= 20 else
                        "does not pay back at read time" if break_even is None
                        or saving_ms <= 0 else
                        "pays back only after many reads"),
        },
    }


def summarise(datasets):
    def flat(path):
        out = []
        for d in datasets.values():
            v = d
            for p in path:
                v = (v or {}).get(p) if isinstance(v, dict) else None
            if v is not None:
                out.append(v)
        return out

    size_err = []
    spears = []
    for d in datasets.values():
        rvm = d["recommendation_vs_measurement"]
        for c in rvm["per_column"].values():
            if c["rel_err"] is not None:
                size_err.append(c["rel_err"])
        if rvm["spearman_column_size"] is not None:
            spears.append(rvm["spearman_column_size"])
    break_even = [d["net_saving"]["break_even_reads"] for d in
                  datasets.values()]
    ratios = [d["storage_quality"]["compact_ratio"] for d in datasets.values()
              if d["storage_quality"]["compact_ratio"] is not None]
    match_rates = {}
    for stat in ("null_count", "monotonic", "time", "text"):
        vals = [d["sampling"]["matches"][stat] for d in datasets.values()]
        tot_m = sum(v["matched"] for v in vals)
        tot_c = sum(v["checked"] for v in vals)
        match_rates[stat] = {"matched": tot_m, "checked": tot_c,
                             "rate": round(tot_m / tot_c, 4) if tot_c else
                             None}
    return {
        "datasets": len(datasets),
        "sampling_agreement": match_rates,
        "min_max_span_coverage_median": median(flat(
            ("sampling", "min_max_span_coverage_median"))),
        "distinct_low_card_rate": (lambda xs: round(sum(x["matched"] for x in
            xs) / max(1, sum(x["checked"] for x in xs)), 4))(
            [d["sampling"]["distinct_low_cardinality"]
             for d in datasets.values()]),
        "distinct_high_card_coverage_median": median(flat(
            ("sampling", "distinct_high_card_coverage_median"))),
        "fast_confirmed_keys_from_sampled_profiles": sum(
            d["fast_profile"]["confirmed_keys"] for d in datasets.values()
            if d["sampling"]["fast_exactness"] == "sampled"),
        "full_confirmed_keys_total": sum(
            d["full_profile"]["confirmed_keys"] for d in datasets.values()),
        "fast_roles_agree": sum(d["fast_profile"]["roles_agree_with_full"]
                               for d in datasets.values()),
        "recommendation_size_rel_err_median": (round(float(
            np.median(size_err)), 4) if size_err else None),
        "recommendation_within_2x": (sum(1 for e in size_err if e <= 1.0)
                                     / len(size_err) if size_err else None),
        "recommendation_spearman_median": (round(float(np.median(spears)), 4)
                                           if spears else None),
        "storage_compact_ratio_median": (round(float(np.median(ratios)), 4)
                                         if ratios else None),
        "all_roundtrips_exact": all(
            d["storage_quality"]["roundtrip_exact"] and
            d["storage_quality"]["plan_execution_exact"]
            for d in datasets.values()),
        "all_plans_valid": all(d["storage_quality"]["plan_valid"]
                               for d in datasets.values()),
        "net_saving_break_even_median": (round(float(np.median(
            [b for b in break_even if b is not None])), 3)
            if any(b is not None for b in break_even) else None),
        "net_saving_never_pays": sum(1 for b in break_even if b is None),
        "net_saving_verdicts": {v: sum(1 for d in datasets.values()
                                      if d["net_saving"]["verdict"] == v)
                                for v in sorted({d["net_saving"]["verdict"]
                                                 for d in datasets.values()})},
    }


def main(argv=None):
    n = N_DEFAULT
    if argv is None:
        argv = sys.argv[1:]
    if argv and argv[0].isdigit():
        n = int(argv[0])
    k = nf.get_kernel()
    a = k.alias
    codecs = sorted(c for c, ok in
                    a["nfs_snapshot_codec_info"]()["available"].items() if ok)
    tmp = tmp_root() / "eval"
    tmp.mkdir(parents=True, exist_ok=True)
    out = {"stage": "S25", "kind": "evaluation",
           "env": env_meta(), "sample_rows": SAMPLE_ROWS,
           "variants": [v["name"] for v in VARIANTS],
           "datasets": {}}
    for name in DATASETS:
        print(f"[{name}]", flush=True)
        out["datasets"][name] = evaluate_dataset(name, a, codecs, str(tmp))
    out["summary"] = summarise(out["datasets"])
    path = write_json(RESULTS / "evaluation.json", out)
    print(f"wrote {path}")
    print(json_dumps(out["summary"]))
    return out


def json_dumps(obj):
    import json
    return json.dumps(obj, indent=1, sort_keys=True)


if __name__ == "__main__":
    main()
