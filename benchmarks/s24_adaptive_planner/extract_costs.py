# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""Build the shipped cost profile from the S24 measurements.

Input: ``results/{op,cache,block,source}_costs.json`` (measure_ops.py).
Output: ``src/Semantic/AdaptivePlanner/_lib/profiles/s24_measured_v1.json``.

Rules encoded here, not in prose only:

* every entry keeps its raw points, repeats, spread, source and conditions;
* an op measured on several variants (rolling mean/stddev/sum) gets ONE
  conservative entry: at each size the worst measured variant is used, and
  every variant stays recorded under ``variants``. A conservative estimate can
  reject a profitable reuse; an optimistic one would enable an unprofitable
  one, and the planner's principle forbids the second.
* nothing is filled from a fit when a point is missing: a size with no
  measurement stays unmeasured and the lookup answers ``unknown`` beyond the
  measured span.
* a non-positive TOTAL point is physically impossible (it is an op time below
  the empty-query baseline's own noise): it stays on the record under
  ``invalid_points`` and is excluded from the curve, never clamped to zero;
* the source curve's x is the real CSV size recorded with the measurement,
  not an assumed bytes-per-row;
* ``--date`` freezes the timestamps, so extracting the same artifacts on
  another day gives the same profile;
* the profile records the NumFast version, the stage-cache contract version
  and the hardware: a stale profile is detected on load, never silently
  rescaled.

Calibration vs evaluation: ONLY these micro-measurements feed the profile.
The pipeline scenarios in w1/w2 are held-out evaluation and are never read
here.
"""
import argparse
import datetime
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
OUT_DEFAULT = (REPO / "src" / "Semantic" / "AdaptivePlanner" / "_lib"
               / "profiles" / "s24_measured_v1.json")
RESULTS = HERE / "results"

SCHEMA = "nf-adaptive-cost-v1"


def load(name):
    p = RESULTS / f"{name}_costs.json"
    if not p.exists():
        return None
    with open(p, encoding="utf-8") as fh:
        return json.load(fh)


def entry(unit, points, *, dtype=None, confidence="medium", source="",
          repeats=None, conditions="", workload=None, variants=None,
          note=None, cross_references=None, measured_at=None):
    rec = {"unit": unit, "points": points, "dtype": dtype,
           "confidence": confidence, "source": source,
           "repeats": repeats,
           # A frozen date makes a re-extraction reproducible on any day;
           # without it the entry records the day it was extracted.
           "measured_at": measured_at or datetime.date.today().isoformat(),
           "conditions": conditions, "workload": workload}
    if variants:
        rec["variants"] = variants
    if cross_references:
        rec["cross_references"] = cross_references
    if note:
        rec["note"] = note
    return rec


def op_entries(doc, date=None):
    """Op compute entries; several variants collapse to the worst one."""
    if not doc:
        return {}
    by_op = {}
    for case in doc["cases"]:
        by_op.setdefault(case["name"], []).append(case)
    out = {}
    for op, cases in by_op.items():
        xs = sorted({p[0] for c in cases for p in c["points"]})
        worst, variants, details, invalid = [], {}, {}, []
        for x in xs:
            vals = []
            for c in cases:
                for p in c["points"]:
                    if p[0] != x:
                        continue
                    if float(p[1]) <= 0.0:
                        # A TOTAL cost below zero is physically impossible:
                        # the point is the op time minus an empty-query
                        # baseline whose own noise is larger than the op.
                        # Keep it on the record, never in the curve.
                        invalid.append({
                            "label": c["label"], "x": p[0], "ms": p[1],
                            "spread": (p[2] if len(p) > 2 else None),
                            "reason": "non-positive TOTAL ms (below the "
                                      "empty-query baseline): measurement "
                                      "overhead, not a physical cost"})
                        continue
                    vals.append((p[1], p[2]))
            if vals:
                m = max(vals, key=lambda v: v[0])
                worst.append([x, round(m[0], 3), round(m[1], 3)])
            for c in cases:
                for p in c["points"]:
                    if p[0] == x and float(p[1]) > 0.0:
                        variants.setdefault(c["label"], []).append(
                            [x, p[1], p[2]])
                        agg = (c.get("variant") or {}).get("agg")
                        if agg:
                            details.setdefault(str(agg), []).append(
                                [x, p[1], p[2]])
        merged = {}
        for agg, pts in details.items():
            by_x = {}
            for x, med, spread in pts:
                by_x.setdefault(x, []).append(med)
            merged[agg] = [[x, round(float(sorted(v)[len(v) // 2]), 3), 0.0]
                           for x, v in sorted(by_x.items())]
        rec = entry(
            "ms_at_rows", worst, dtype=cases[0].get("dtype"),
            confidence="medium",
            source="benchmarks/s24_adaptive_planner/results/op_costs.json",
            repeats=doc.get("reps"),
            conditions=doc.get("conditions", ""),
            workload={"rows": xs, "op": op},
            variants=variants,
            cross_references=[
                "benchmarks/s23_reusable_pipelines/results/"
                "w2_rolling_ewm_pipeline.json (end-to-end rolling/ewm "
                "pipeline; different quantity, same ops)"],
            note="one entry per IR op; base points are the worst measured "
                 "variant at each size (an optimistic estimate is never the "
                 "default), per-detail points are under 'details'; a point "
                 "[x, ms] is the TOTAL ms at x rows, not a per-row rate",
            measured_at=date)
        if merged:
            rec["details"] = merged
        if invalid:
            rec["invalid_points"] = invalid
            rec["invalid_note"] = (
                "A non-positive TOTAL is physically impossible: it is the op "
                "time minus the empty-query baseline, below that baseline's "
                "own noise. The raw points stay in results/op_costs.json; "
                "here they are marked and excluded from points/details/"
                "variants (never clamped to zero).")
        out[f"op.{op}"] = rec
    return out


def cache_entries(doc, date=None):
    """Per-entry read/write cost from the engine's own phase split.

    For k materialized stages, the second run pays ``identity + lookup +
    read`` and the first run pays ``identity + lookup + write``. Dividing by
    k gives a per-entry cost at that entry's MB; the spread recorded is the
    variation across k at the same size (plan-shape uncertainty), not a
    repeat spread (the phase split is one engine report; the wall-clock
    repeats are in the artifact).
    """
    if not doc:
        return {}
    by_x = {}
    for c in doc["cases"]:
        k = max(1, int(c["entries"]))
        mb = round((c["bytes"] / k) / 1e6, 3)
        ph1 = c.get("phases_first") or {}
        ph2 = c.get("phases_second") or {}
        read_tot = sum(float(ph2.get(kk) or 0.0)
                       for kk in ("read", "lookup", "identity"))
        write_tot = sum(float(ph1.get(kk) or 0.0)
                        for kk in ("write", "lookup", "identity"))
        by_x.setdefault(mb, {"read": [], "write": []})
        by_x[mb]["read"].append(read_tot / k)
        by_x[mb]["write"].append(write_tot / k)
    rd = [[x, round(float(_med(v["read"])), 3),
           round(max(v["read"]) - min(v["read"]), 3)]
          for x, v in sorted(by_x.items())]
    wr = [[x, round(float(_med(v["write"])), 3),
           round(max(v["write"]) - min(v["write"]), 3)]
          for x, v in sorted(by_x.items())]
    src = "benchmarks/s24_adaptive_planner/results/cache_costs.json"
    cond = doc.get("conditions", "")
    cross = ["benchmarks/s22_persistent_cache/results/"
             "w1_h2o_1000000.json (managed cache entry lifecycle)",
             "benchmarks/s22_persistent_cache/results/"
             "w5_incremental.json (incremental reuse)"]
    return {
        "cache.read": entry("ms_at_mb", rd, confidence="medium",
                            source=src, repeats=doc.get("reps"),
                            conditions=cond, cross_references=cross,
                            measured_at=date,
                            workload="per entry: identity + manifest lookup "
                                     "+ NFS payload open/read"),
        "cache.write": entry("ms_at_mb", wr, confidence="medium",
                             source=src, repeats=doc.get("reps"),
                             conditions=cond, cross_references=cross,
                             measured_at=date,
                             workload="per entry: identity + lookup + NFS "
                                       "write + manifest fsync + publication"),
    }


def _med(xs):
    xs = sorted(xs)
    n = len(xs)
    if not n:
        return 0.0
    m = n // 2
    return xs[m] if n % 2 else 0.5 * (xs[m - 1] + xs[m])


def block_entries(doc, date=None):
    if not doc:
        return {}
    pts = []
    for c in doc["cases"]:
        pts.append([c["blocks"], c["extra_ms"], c.get("spread", 0.0)])
    return {"block.overhead_ms": entry(
        "ms_at_blocks", pts, confidence="low",
        source="benchmarks/s24_adaptive_planner/results/block_costs.json",
        repeats=(doc.get("reps") or (doc["cases"][0].get("reps")
                                     if doc.get("cases") else None)),
        conditions=doc.get("conditions", ""), measured_at=date,
        workload={"rows": doc.get("rows"),
                  "full_ms": doc.get("full_ms")},
        cross_references=[
            "benchmarks/s23_reusable_pipelines/results/"
            "w3_incremental_append.json (block executor over an append)"],
        note="noise is comparable to the effect (spread recorded); the "
             "points are the measurement, not a fit")}


def source_entries(doc, date=None):
    if not doc:
        return {}
    kinds = ("nfs", "csv", "prepared", "memory")
    acc = {k: [] for k in kinds}
    for c in doc["cases"]:
        nbytes = c.get("csv_bytes")
        if nbytes is None:
            raise SystemExit(
                "source_costs.json has no csv_bytes: re-run "
                "measure_ops.py --case source (x must be the real source "
                "size, not an assumed bytes-per-row)")
        # x is the real CSV size of the source file that was opened, the
        # same size W4 hands to the planner -- not a bytes-per-row guess.
        mb = round(int(nbytes) / 1e6, 3)
        for k in kinds:
            v = (c.get("source") or {}).get(k)
            if v:
                acc[k].append([mb, v[0], v[1]])
    out = {}
    labels = {"nfs": "prepared NFS v1 open",
              "csv": "CSV import (read_csv + from_pandas)",
              "prepared": "managed cache entry open",
              "memory": "resident DataFrame -> Table"}
    for k in kinds:
        if acc[k]:
            out[f"source.{k}"] = entry(
                "ms_at_mb", acc[k], confidence="medium",
                source=("benchmarks/s24_adaptive_planner/results/"
                        "source_costs.json"),
                repeats=doc.get("reps"),
                conditions=doc.get("conditions", ""),
                cross_references=[
                    "benchmarks/s21_storage/results/b1_h2o_pipeline.json",
                    "benchmarks/s21_storage/results/b3_series_time.json"],
                workload=labels[k] + "; x = real CSV source MB")
    return out


def _cost_model():
    """The AdaptivePlanner cost model, imported the way an extension does."""
    p = str(REPO / "src" / "Semantic" / "AdaptivePlanner")
    if p not in sys.path:
        sys.path.insert(0, p)
    from _lib import cost_model
    return cost_model


def hardware(docs):
    """This machine's identity, from the SAME function the planner compares.

    Recording one set of fields and comparing another is how a shipped
    profile becomes permanently "stale": the identity must be produced by
    one function, on write and on read.
    """
    cm = _cost_model()
    hw = cm.hardware_now()
    env = next((d.get("env") for d in docs if d and d.get("env")), {})
    hw["numpy"] = env.get("numpy")
    hw["pandas"] = env.get("pandas")
    return hw


def numfast_version():
    sys.path.insert(0, str(REPO / "src"))
    try:
        import numfast
        return str(numfast.__version__)
    except Exception:  # noqa: BLE001
        return "unknown"


def build(date=None, docs=None):
    """The profile dict.

    ``date`` (YYYY-MM-DD) freezes every timestamp, so extracting the same
    artifacts on another day gives the same profile -- ``check.py --deep``
    passes the shipped date and compares exactly. ``docs`` overrides the
    artifacts read from ``results/`` (controlled inputs in a test).
    """
    if docs is None:
        docs = {n: load(n) for n in ("op", "cache", "block", "source")}
    estimates = {}
    estimates.update(op_entries(docs["op"], date))
    estimates.update(cache_entries(docs["cache"], date))
    estimates.update(block_entries(docs["block"], date))
    estimates.update(source_entries(docs["source"], date))
    missing = [n for n, d in docs.items() if d is None]
    contract = {"stage_registry": "stage-registry-v1",
                "stage_key": "compute-stage-v1",
                "nfs_format": "nfs-v1",
                "note": "costs are estimates; they never enter a cache key"}
    return {
        "schema": SCHEMA,
        "model_version": "s24-measured-v1",
        "numfast_version": numfast_version(),
        "contract": contract,
        "generated": (f"{date}T00:00:00+00:00" if date else
                      datetime.datetime.now(datetime.timezone.utc)
                      .isoformat(timespec="seconds")),
        "hardware": hardware(list(docs.values())),
        "measurement_groups": sorted(
            n for n, d in docs.items() if d is not None),
        "missing_groups": missing,
        "units": {
            "ms_at_rows": "TOTAL ms for x rows (a curve, not a per-row rate)",
            "ms_at_mb": "TOTAL ms for x decimal MB (10^6 bytes; a curve, not "
                        "a per-MB rate)",
            "ms_at_blocks": "TOTAL overhead ms for x blocks",
            "ms": "fixed ms",
        },
        "estimates": estimates,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(OUT_DEFAULT))
    ap.add_argument("--date", default=None,
                    help="freeze measured_at/generated to YYYY-MM-DD "
                         "(reproducible re-extraction; check.py --deep "
                         "passes the shipped date)")
    a = ap.parse_args()
    prof = build(date=a.date)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(prof, fh, indent=1, sort_keys=True)
        fh.write("\n")
    print(f"wrote {a.out}: {len(prof['estimates'])} estimates from "
          f"{prof['measurement_groups']} (missing: {prof['missing_groups']})")
    for k in sorted(prof["estimates"]):
        p = prof["estimates"][k]["points"]
        print(f"  {k:28s} {prof['estimates'][k]['unit']:12s} "
              f"points={len(p)} span={[p[0][0], p[-1][0]] if p else None}")


if __name__ == "__main__":
    main()
