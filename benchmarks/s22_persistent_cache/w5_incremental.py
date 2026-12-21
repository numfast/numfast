# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""S22 W5: incremental append -- a growing source, snapshot by snapshot.

A 1,000,000-row time series CSV grows by 200,000 rows five times. Every
step is prepared from the same bytes in two independent cache roots:

    full  the baseline: import and convert the whole file again
    inc   incremental=True: the previous snapshot is reused (its source
          prefix is hash-verified), only the appended rows are imported

Both produce the same content key and the same immutable complete snapshot;
only the build cost differs, and the result is compared at every step.

Repeats: W5 is single-shot on purpose. Each step is a distinct state (the
source grew, and the incremental path depends on the previous snapshot), so
repeating one step would either be a pure cache hit or measure a different
state; the six per-step numbers and their totals are the comparison.
After each timed preparation the published snapshot is read back once
(untimed) so the NFS page/copy counters belong to a real read, not an idle
handle.

    python w5_incremental.py
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

BASE = 1_000_000
STEP = 200_000
STEPS = 5
SCHEMA = {"ts": "int64", "value": "float64", "tag": "text"}


def _dir():
    d = common.TMP / f"w5_{BASE}_{STEP}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _csv_path():
    return _dir() / "series.csv"


def _frame(rows):
    """A true prefix: the same first ``rows`` records for every row count."""
    import numpy as np
    import pandas as pd
    total = BASE + STEPS * STEP
    rng = np.random.default_rng(common.SEED)
    full = pd.DataFrame({
        "ts": np.arange(total, dtype=np.int64) + 1_700_000_000_000_000,
        "value": rng.standard_normal(total),
        "tag": [f"t{i % 16}" for i in range(total)],
    })
    return full.iloc[:rows]


def _write_csv(path, rows):
    df = _frame(rows)
    tmp = path.with_suffix(".part")
    df.to_csv(tmp, index=False)
    tmp.replace(path)


def _root(mode):
    return _dir() / f"cache-{mode}"


def child(case):
    import numfast as nf
    nf.get_kernel()
    rows, mode = case.split(":", 1)
    rows = int(rows)
    csv = _csv_path()
    _write_csv(csv, rows)
    # Pin the exact source bytes this step measured: the CSV is generated,
    # never committed, so its SHA-256 + size are the only provenance.
    csv_sha = common.sha256_file(csv)
    csv_bytes = common.file_bytes(csv)
    t0 = time.perf_counter()
    kw = {"incremental": True} if mode == "inc" else {}
    e = nf.prepare(str(csv), cache_dir=str(_root(mode)),
                   import_params={"schema": SCHEMA}, **kw)
    ms = (time.perf_counter() - t0) * 1000.0
    # Readback OUTSIDE the timed preparation: open the published snapshot
    # with the ordinary reader and run one aggregate, so the NFS page/copy
    # counters belong to a real read of this artifact (W5 has no other read
    # pass). Never mixed into prepare_ms.
    t1 = time.perf_counter()
    t = nf.open(str(e["payload"]))
    app = nf.app()
    agg = app.query(t).group("tag", {"value": ("sum",)}).compile().to_pandas()
    readback = {"ms": (time.perf_counter() - t1) * 1000.0,
                "groups": len(agg),
                "nfs": common.nfs_stats_of(t),
                "page_cache": common.page_cache_of(t)}
    common.child_emit({"case": case, "rows": rows, "mode": mode,
                       "csv_sha256": csv_sha, "csv_bytes": csv_bytes,
                       "prepare_ms": ms, "hit": e["hit"],
                       "key": e["key"], "incremental": e["incremental"],
                       "prepared_rows": e["rows"], "readback": readback})


def parent():
    import numfast as nf
    script = Path(__file__)
    for mode in ("full", "inc"):
        if _root(mode).exists():
            nf.cache_clear(str(_root(mode)))
    rows = []
    for i in range(STEPS + 1):
        n = BASE + i * STEP
        full = common.run_child(script, f"{n}:full")
        inc = common.run_child(script, f"{n}:inc")
        assert full["key"] == inc["key"], (full["key"], inc["key"])
        assert full["prepared_rows"] == inc["prepared_rows"] == n
        rows.append({"rows": n, "full_ms": full["prepare_ms"],
                     "incremental_ms": inc["prepare_ms"],
                     "csv_sha256": full["csv_sha256"],
                     "csv_bytes": full["csv_bytes"],
                     "incremental_used": bool(inc["incremental"]),
                     "appended_rows": (inc["incremental"] or {}).get(
                         "appended_rows"),
                     "key": full["key"],
                     "readback": {"full": full["readback"],
                                  "incremental": inc["readback"]}})
        print({k: rows[-1][k] for k in ("rows", "full_ms", "incremental_ms",
                                       "incremental_used", "appended_rows")})
    full_total = sum(r["full_ms"] for r in rows)
    inc_total = sum(r["incremental_ms"] for r in rows)
    out = {"stage": "S22", "benchmark": "w5_incremental",
           "input": {"base_rows": BASE, "step_rows": STEP, "steps": STEPS,
                     "seed": common.SEED, "final_rows": rows[-1]["rows"],
                     "schema": SCHEMA},
           "env": common.env_meta(), "steps": rows,
           "totals": {"full_ms": full_total, "incremental_ms": inc_total,
                      "saved_ms": full_total - inc_total,
                      "saved_frac": ((full_total - inc_total) / full_total
                                     if full_total else 0.0)}}
    common.write_json(common.RESULTS / "w5_incremental.json", out)
    print(common.table_markdown(rows, ["rows", "full_ms", "incremental_ms",
                                       "incremental_used", "appended_rows"]))


def main(argv=None):
    ap = common.case_parser(__doc__)
    args = ap.parse_args(argv)
    if args.case:
        child(args.case)
    else:
        parent()


if __name__ == "__main__":
    main()
