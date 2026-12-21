# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""Validate the S22 artifacts: manifest facts and every results file.

    python check.py

Checks, without re-running the workloads:

* manifest.json names existing scripts, a fixed seed and the fixture SHA;
* every results/*.json parses, carries stage/benchmark/env/input, finite
  numbers (no NaN/Inf sneaked in as JSON), and the rows it claims;
* for every workload that recorded it, the CSV source SHA-256 in the
  results equals its pin in the manifest -- an unpinned CSV is an error,
  never silently accepted;
* W5: the generated source CSV is pinned per snapshot (SHA-256 + size);
  ``--deep`` regenerates all six snapshots and compares them with the pins
  (needs the pinned pandas/numpy, otherwise it reports a skip);
* W1: every run of every format carries the same answer digest, the
  repeat sweep contains 1/2/5/10/20, and NFS-backed formats show non-zero
  page-copy counters from the run that served the compute.
"""

import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _finite(x):
    return not isinstance(x, float) or math.isfinite(x)


def walk(obj, path=""):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from walk(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from walk(v, f"{path}[{i}]")
    elif isinstance(obj, float):
        yield path, obj


def check_w5_deep(man, errors):
    """Regenerate every W5 snapshot and compare it with its manifest pin.

    Opt-in (``check.py --deep``) because it re-derives ~11M CSV rows. The
    generator is deterministic and version-sensitive, so a hash mismatch
    across a different pandas/numpy is reported as a skip, not a failure.
    """
    w5 = man.get("w5_source") or {}
    env = w5.get("generator_env") or {}
    try:
        import numpy
        import pandas
    except ImportError:
        print("W5 deep check skipped: numpy/pandas not installed")
        return
    if (pandas.__version__ != env.get("pandas")
            or numpy.__version__ != env.get("numpy")):
        print(f"W5 deep check skipped: pandas {pandas.__version__} / numpy "
              f"{numpy.__version__} != pinned {env.get('pandas')} / "
              f"{env.get('numpy')}")
        return
    sys.path.insert(0, str(HERE))
    import hashlib
    import tempfile
    import w5_incremental as w5_mod
    with tempfile.TemporaryDirectory(prefix="s22-w5-check-") as td:
        for snap in w5.get("snapshots") or []:
            path = Path(td) / f"series-{snap['rows']}.csv"
            w5_mod._frame(int(snap["rows"])).to_csv(path, index=False)
            data = path.read_bytes()
            got = hashlib.sha256(data).hexdigest()
            if len(data) != snap["csv_bytes"] or got != snap["csv_sha256"]:
                errors.append(
                    f"W5 snapshot {snap['rows']} regenerated as {len(data)} "
                    f"bytes / {got}, manifest pins {snap['csv_bytes']} / "
                    f"{snap['csv_sha256']}")


def main(argv=None):
    argv = list(argv or [])
    deep = "--deep" in argv
    errors = []
    man = json.loads((HERE / "manifest.json").read_text(encoding="utf-8"))
    for script in man["scripts"]:
        if not (HERE / script).is_file():
            errors.append(f"manifest names a missing script: {script}")
    if man.get("seed") != 42:
        errors.append(f"manifest seed is {man.get('seed')!r}, expected 42")
    if not man.get("fixture_source_csv_sha256"):
        errors.append("manifest misses the fixture source SHA")
    results = sorted((HERE / "results").glob("*.json"))
    if not results:
        errors.append("no results/*.json -- run run_all.py first")
    seen = {}
    for path in results:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except ValueError as e:
            errors.append(f"{path.name}: not JSON ({e})")
            continue
        for key in ("stage", "benchmark", "env", "input"):
            if key not in data:
                errors.append(f"{path.name}: misses {key!r}")
        if data.get("stage") != "S22":
            errors.append(f"{path.name}: stage is {data.get('stage')!r}")
        for p, v in walk(data):
            if not _finite(v):
                errors.append(f"{path.name}: non-finite number at {p}")
        inp = data.get("input") or {}
        if "csv_sha256" in inp:
            seen[path.name] = inp["csv_sha256"]
        elif "source" in inp and "csv_sha256" in inp["source"]:
            seen[path.name] = inp["source"]["csv_sha256"]
        rows = (data.get("formats") or data.get("cases")
                or data.get("layouts") or data.get("steps") or [])
        if not rows:
            errors.append(f"{path.name}: no measured rows")
        for r in rows:
            if "peak_rss_mb" in r and r["peak_rss_mb"] is not None \
                    and r["peak_rss_mb"] < 0:
                errors.append(f"{path.name}: RSS not measured in {r}")
    pins = man.get("generated_csv_sha256") or {}
    for name, sha in seen.items():
        if name not in pins:
            errors.append(f"{name}: CSV SHA {sha} is not pinned in the "
                          "manifest")
        elif sha != pins[name]:
            errors.append(f"{name}: CSV SHA {sha} differs from the manifest "
                          f"pin {pins[name]}")
    for name in pins:
        if name not in seen and (HERE / "results" / name).is_file():
            errors.append(f"{name}: pinned CSV SHA but the results file "
                          "records none")
    # W5 source: generated, never committed. The manifest pins every
    # snapshot's exact bytes; a results row that records them must agree.
    w5 = man.get("w5_source") or {}
    w5_snaps = w5.get("snapshots") or []
    w5_scenario = w5.get("scenario") or {}
    if not isinstance(w5_snaps, list) or not all(
            isinstance(s, dict) for s in w5_snaps):
        errors.append("manifest w5_source.snapshots is not a list of objects")
        w5_snaps = []
    if not w5_snaps:
        errors.append("manifest misses the W5 source pins (w5_source)")
    else:
        steps = int(w5_scenario.get("steps") or 0)
        base = int(w5_scenario.get("base_rows") or 0)
        step = int(w5_scenario.get("step_rows") or 0)
        want_rows = [base + i * step for i in range(steps + 1)]
        if [s.get("rows") for s in w5_snaps] != want_rows:
            errors.append(f"W5 snapshot rows {[s.get('rows') for s in w5_snaps]}"
                          f" != scenario {want_rows}")
        if w5_scenario.get("final_rows") != (want_rows[-1] if want_rows else None):
            errors.append("W5 scenario final_rows does not match its snapshots")
        for s in w5_snaps:
            sha = str(s.get("csv_sha256") or "")
            if len(sha) != 64 or any(c not in "0123456789abcdef" for c in sha):
                errors.append(f"W5 snapshot {s.get('rows')}: bad SHA {sha!r}")
            if int(s.get("csv_bytes") or 0) <= 0:
                errors.append(f"W5 snapshot {s.get('rows')}: no size pinned")
    if not w5.get("reproduce"):
        errors.append("manifest misses the W5 reproduce command")
    if w5_snaps:
        by_rows = {int(s["rows"]): s for s in w5_snaps}
        for path in results:
            if not path.name.startswith("w5_"):
                continue
            data = json.loads(path.read_text(encoding="utf-8"))
            for r in data.get("steps") or []:
                if "csv_sha256" not in r:
                    continue
                pin = by_rows.get(int(r.get("rows")))
                if pin is None:
                    errors.append(f"{path.name}: step {r.get('rows')} is not "
                                  "pinned in w5_source")
                elif (r["csv_sha256"] != pin["csv_sha256"]
                      or int(r.get("csv_bytes") or -1) != pin["csv_bytes"]):
                    errors.append(f"{path.name}: step {r.get('rows')} CSV "
                                  "differs from the w5_source pin")
    if deep and w5_snaps:
        check_w5_deep(man, errors)
    # W1: every run of every format must carry the same answer digest, the
    # repeat sweep must contain the owner's required points, and an NFS-backed
    # format must show real page-copy counters from the run itself.
    required_points = {"1", "2", "5", "10", "20"}
    for path in results:
        if not path.name.startswith("w1_"):
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        shas = {}
        for row in data.get("formats") or []:
            if not row.get("answer_sha"):
                errors.append(f"{path.name}: {row.get('format')} has no "
                              "answer_sha")
            for i, run in enumerate(row.get("runs") or []):
                shas[f"{row.get('format')}#{i}"] = run.get("answer_sha")
            if row.get("format") in ("nfs-fast", "nfs-compact", "cache-fast",
                                     "cache-stat"):
                nfs = row.get("nfs") or {}
                if int(nfs.get("bytes_read") or 0) <= 0:
                    errors.append(f"{path.name}: {row.get('format')} has no "
                                  "NFS counters from its run")
        if len(set(shas.values())) != 1:
            errors.append(f"{path.name}: answer digests differ: "
                          f"{sorted(set(shas.values()))}")
        cold = data.get("cold_start") or {}
        by_fmt = {row.get("format"): row.get("answer_sha")
                  for row in data.get("formats") or []}
        for cold_fmt, source_fmt in (("nfs-fast", "nfs-fast"),
                                    ("cache-payload", "cache-fast")):
            got = (cold.get(cold_fmt) or {}).get("answer_sha")
            if got != by_fmt.get(source_fmt):
                errors.append(f"{path.name}: cold case {cold_fmt} answer "
                              f"differs from {source_fmt}")
        for name, case in cold.items():
            if case.get("cold_disk_read") is not False:
                errors.append(f"{path.name}: cold case {name} must state "
                              "cold_disk_read: false")
            if "NOT a cold disk read" not in (case.get("label") or ""):
                errors.append(f"{path.name}: cold case {name} is not "
                              "labelled as a non-cold read")
        points = {str(p) for p in (data.get("repeat_sweep") or {}).get(
            "points") or []}
        missing = sorted(required_points - points, key=int)
        if missing:
            errors.append(f"{path.name}: repeat sweep misses {missing}")
    if errors:
        print("S22 artifacts: FAIL")
        for e in errors:
            print(" -", e)
        return 1
    print(f"S22 artifacts: OK ({len(results)} results files, "
          f"{len(man['scripts'])} scripts)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
