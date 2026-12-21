# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""The measured cost model: one profile, provenance, confidence, unknown.

Every number here comes from a benchmark artifact (S19-S24) or from a
measurement run recorded with its command. Nothing is a hand-picked
constant: an estimate that has no suitable measurement is ``unknown``, and
an unknown cost never enables an optimisation.

Profile schema (JSON, ``nf-adaptive-cost-v1``)::

    {
      "schema": "nf-adaptive-cost-v1",
      "model_version": "s24-measured-v1",
      "numfast_version": "0.3.0",
      "contract": {"stage_registry": "...", "key_version": "..."},
      "generated": "2026-12-21T...",
      "hardware": {"cpu": "...", "platform": "...", "python": "..."},
      "estimates": {
        "<category>.<name>": {
          "unit": "ms_at_rows" | "ms_at_mb" | "ms_at_blocks" | "ms" | "bytes_per_row",
          "points": [[x, median, spread], ...],   # x in the unit's input
          "fit": {"a": ..., "b": ...},            # optional linear fit
          "dtype": "float64" | null,              # lane the fit was measured on
          "confidence": "high" | "medium" | "low",
          "source": "benchmarks/s23_reusable_pipelines/results/w2....json#case",
          "repeats": 5,
          "measured_at": "2026-12-21",
          "conditions": "Windows 11, warm OS file cache, 1M rows",
          "workload": {"rows": 1000000, "block_rows": null}
        }
      }
    }

Lookup rules
------------
* exact ``category.name`` first;
* then the ``dtype=`` variant the caller asked for, if the entry names a
  lane;
* interpolation between measured points INSIDE the measured span;
* outside the span an estimate is extrapolated at most
  ``MAX_EXTRAPOLATION`` times the largest measured x, flagged
  ``extrapolated`` and downgraded to low confidence -- a large operation is
  never concluded from one small benchmark;
* beyond that, or with no entry at all, the answer is ``known=False``.

A factor of the cost of a stage is a property of the machine; it may change
an ESTIMATE but it never changes a cache key. The stage key lives in
StageCache/_lib/keys.py and this module never writes it.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

SCHEMA = "nf-adaptive-cost-v1"
COST_MODEL_VERSION = "adaptive-cost-v2"

#: The one size unit of the profile and of every caller: decimal MB
#: (10^6 bytes), matching the artifact x-axis written by measure_ops.py.
#: Binary MiB is never used for a cost lookup (a 2.097152 MB block is
#: 2.097152 MB, not 2.0 "MB").
MB = 1_000_000.0

#: Units whose points are a TOTAL cost at a measured x, looked up by
#: interpolation on x. The historical names are kept readable, but the
#: honest meaning is "ms at x", not a rate: a point [1e6, 115.0] is 115 ms
#: for 1M rows, not 115 ms per row.
X_UNITS = ("ms_at_rows", "ms_at_mb", "ms_at_blocks",
           "ms_per_row", "ms_per_mb", "ms_per_block")


def mb(nbytes):
    """Decimal MB of a byte count (the profile's x unit)."""
    return float(nbytes) / MB


def mb_bytes(value):
    """Bytes of a decimal-MB value."""
    return int(round(float(value) * MB))

#: Beyond this multiple of the largest measured input an estimate is not
#: extrapolated at all: "unknown" is the honest answer.
MAX_EXTRAPOLATION = 4.0

#: A profile is stale when the machine or the engine changed. Staleness
#: downgrades confidence and is reported; it never silently rescales.
STALE_AFTER_DAYS = 60

#: Physical lane sizes (the storage contract, not a cost estimate): the
#: logical dtype a stage declares and the bytes its payload occupies.
DTYPE_ITEMSIZE = {
    "bool": 1,
    "int32": 4,
    "int64": 8,
    "float32": 4,
    "float64": 8,
    "timestamp": 8,
}

CONFIDENCE_RANK = {"high": 3, "medium": 2, "low": 1, "unknown": 0}


def _default_profile_path():
    return str(Path(__file__).resolve().parent / "profiles"
               / "s24_measured_v1.json")


def profile_path():
    env = os.environ.get("NUMFAST_ADAPTIVE_PROFILE")
    return env or _default_profile_path()


_MEMO = {}


def load_profile(path=None):
    """Read a cost profile; None when the file is absent or invalid.

    Memoized by (path, mtime_ns, size) so a plan does not re-parse the file
    per decision; a rewritten profile is re-read on the next call.
    """
    p = str(path or profile_path())
    try:
        st = os.stat(p)
    except OSError:
        return None
    stamp = (st.st_mtime_ns, st.st_size)
    hit = _MEMO.get(p)
    if hit is not None and hit[0] == stamp:
        return hit[1]
    try:
        with open(p, encoding="utf-8") as fh:
            prof = json.load(fh)
    except (OSError, ValueError):
        return None
    if not isinstance(prof, dict) or prof.get("schema") != SCHEMA:
        return None
    if not isinstance(prof.get("estimates"), dict):
        return None
    _MEMO[p] = (stamp, prof)
    return prof


def hardware_now():
    """This machine's identity, as the profile records it."""
    import platform
    out = {"platform": platform.platform(),
           "machine": platform.machine(),
           "python": platform.python_version()}
    try:
        if os.name == "nt":
            out["cpu"] = os.environ.get("PROCESSOR_IDENTIFIER", "unknown")
        else:
            import subprocess
            out["cpu"] = subprocess.run(
                ["uname", "-p"], capture_output=True, text=True,
                timeout=5).stdout.strip() or "unknown"
    except Exception:  # noqa: BLE001 - identity must not fail a plan
        out["cpu"] = "unknown"
    return out


def _pkg_version():
    try:
        import numfast
        return str(numfast.__version__)
    except Exception:  # noqa: BLE001
        return "unknown"


def staleness(profile, now=None, numfast_version=None):
    """(stale, reasons, age_days) -- a stale profile lowers confidence."""
    if profile is None:
        return True, ["no profile"], -1.0
    reasons = []
    now = now or hardware_now()
    hw = profile.get("hardware") or {}
    # The identity fields are the ones hardware_now() records. Compare each
    # field the profile actually carries: a missing field is not a change,
    # and an unknown value never counts as a mismatch.
    for field in ("platform", "machine", "cpu", "python"):
        want = str(hw.get(field) or "unknown")
        got = str(now.get(field) or "unknown")
        if want != "unknown" and got != "unknown" and want != got:
            reasons.append(f"{field} changed: {want!r} -> {got!r}")
    want_ver = str(profile.get("numfast_version") or "unknown")
    got_ver = str(numfast_version or _pkg_version())
    if want_ver != "unknown" and got_ver != "unknown" and want_ver != got_ver:
        reasons.append(f"numfast version changed: {want_ver} -> {got_ver}")
    age = -1.0
    gen = str(profile.get("generated") or "")
    if gen:
        try:
            from datetime import datetime, timezone
            age = (datetime.now(timezone.utc)
                   - datetime.fromisoformat(gen)).total_seconds() / 86400.0
            if age > STALE_AFTER_DAYS:
                reasons.append(f"profile is {age:.0f} days old "
                               f"(limit {STALE_AFTER_DAYS})")
        except ValueError:
            age = -1.0
    return bool(reasons), reasons, round(age, 2)


def profile_info(profile=None):
    """JSON-safe descriptor: version, source, staleness, entry count."""
    prof = profile if profile is not None else load_profile()
    if prof is None:
        return {"known": False, "reason": "no cost profile at this path",
                "path": profile_path(), "model_version": None}
    stale, reasons, age = staleness(prof)
    est = prof.get("estimates") or {}
    cats = {}
    for k in est:
        cat = k.split(".", 1)[0]
        cats[cat] = cats.get(cat, 0) + 1
    return {"known": True, "path": profile_path(),
            "model_version": prof.get("model_version"),
            "numfast_version": prof.get("numfast_version"),
            "generated": prof.get("generated"),
            "age_days": age, "stale": stale, "stale_reasons": reasons,
            "entries": len(est), "categories": dict(sorted(cats.items())),
            "hardware": dict(prof.get("hardware") or {})}


def entry(profile, category, name, dtype=None, detail=None):
    """The raw estimate record, or None. ``dtype``/``detail`` pick a variant.

    A detail is an operation-specific shape (e.g. the aggregate of a rolling
    window: mean vs stddev differ by 3x). When no measurement exists for the
    requested detail the base record is used and the estimate says so
    (``detail_fallback``), so an approximation is never silent.
    """
    est = (profile or {}).get("estimates") or {}
    key = f"{category}.{name}"
    rec = est.get(key)
    if rec is None and dtype is not None:
        rec = est.get(f"{key}@{dtype}")
    if rec is None:
        return None
    if detail is not None:
        pts = (rec.get("details") or {}).get(str(detail))
        if pts is not None:
            return {**rec, "points": pts, "detail": str(detail)}
        return {**rec, "detail": str(detail), "detail_fallback": True}
    if dtype is not None and rec.get("dtype") not in (None, dtype):
        return None
    return rec


def _interp(points, x):
    """(value, spread, inside, extrapolated) from [[x, median, spread], ...].

    The spread is interpolated at the same x as the value (it is the
    uncertainty OF THAT ESTIMATE, not of the largest measured point).
    """
    pts = sorted(([float(p[0]), float(p[1]),
                   float(p[2]) if len(p) > 2 else 0.0] for p in points),
                 key=lambda p: p[0])
    if not pts:
        return None, 0.0, False, False
    if x < pts[0][0]:
        # Below the smallest measurement nothing was measured: the fixed
        # overhead is unknown, and guessing it low would enable an
        # optimisation that may not pay. Unknown is the honest answer.
        return None, 0.0, False, False
    if x == pts[-1][0]:
        return pts[-1][1], pts[-1][2], True, False
    if x > pts[-1][0]:
        if pts[-1][0] <= 0:
            return pts[-1][1], pts[-1][2], False, False
        if x <= pts[-1][0] * MAX_EXTRAPOLATION:
            # slope of the last measured segment, anchored at its end
            if len(pts) >= 2 and pts[-2][0] < pts[-1][0]:
                slope = ((pts[-1][1] - pts[-2][1])
                         / (pts[-1][0] - pts[-2][0]))
                return (max(0.0, pts[-1][1] + slope * (x - pts[-1][0])),
                        pts[-1][2], False, True)
            return pts[-1][1], pts[-1][2], False, True
        return None, 0.0, False, False
    for lo, hi in zip(pts, pts[1:]):
        if lo[0] <= x <= hi[0]:
            if hi[0] == lo[0]:
                return hi[1], hi[2], True, False
            t = (x - lo[0]) / (hi[0] - lo[0])
            return (lo[1] + t * (hi[1] - lo[1]),
                    lo[2] + t * (hi[2] - lo[2]), True, False)
    return None, 0.0, False, False


def estimate(profile, category, name, x=0.0, dtype=None, detail=None):
    """One cost estimate: {known, value, unit, confidence, ...} or unknown.

    ``x`` is the workload size in the entry's x unit (rows for
    ``ms_at_rows``, decimal MB for ``ms_at_mb``, blocks for
    ``ms_at_blocks``; ignored for ``ms``). ``detail`` selects an
    operation-specific shape when one was measured.
    """
    if profile is None:
        return {"known": False, "category": category, "name": name,
                "reason": "no cost profile loaded"}
    rec = entry(profile, category, name, dtype=dtype, detail=detail)
    if rec is None:
        return {"known": False, "category": category, "name": name,
                "dtype": dtype,
                "reason": "not measured (no estimate for this op/lane/size)"}
    unit = rec.get("unit")
    conf = str(rec.get("confidence") or "low")
    src = rec.get("source")
    out = {"known": False, "category": category, "name": name,
           "dtype": dtype, "detail": rec.get("detail"),
           "detail_fallback": bool(rec.get("detail_fallback")),
           "unit": unit, "source": src,
           "confidence": conf, "repeats": rec.get("repeats"),
           "measured_at": rec.get("measured_at"),
           "conditions": rec.get("conditions")}
    if unit == "ms":
        fit = rec.get("fit") or {}
        if "b" in fit:
            out.update(known=True, value=float(fit["b"]), spread=0.0)
            return out
        pts = rec.get("points") or []
        if pts:
            out.update(known=True, value=float(pts[0][1]),
                       spread=float(pts[0][2]) if len(pts[0]) > 2 else 0.0)
        return out
    pts = rec.get("points") or []
    if pts:
        val, spread, inside, extrap = _interp(pts, float(x))
        if val is None:
            out["reason"] = (f"x={x} is outside the measured span "
                             f"[{pts[0][0]}, {pts[-1][0]}]"
                             + (" and beyond the extrapolation cap"
                                if x > pts[-1][0] else "")
                             + ": not concluded from a distant benchmark")
            return out
        if extrap:
            conf = "low"
            out["extrapolated"] = True
        out.update(known=True, value=float(val),
                   spread=float(spread),
                   confidence=conf, inside_span=inside)
        return out
    fit = rec.get("fit") or {}
    if "a" in fit:
        out.update(known=True,
                   value=max(0.0, float(fit["a"]) * float(x)
                             + float(fit.get("b") or 0.0)),
                   spread=0.0, fit=True)
        return out
    out["reason"] = "estimate has neither points nor a fit"
    return out


def rate(profile, category, name, x=0.0, dtype=None):
    """Cost in ms of ``x`` units, or unknown (never a default of 0)."""
    return estimate(profile, category, name, x=x, dtype=dtype)


def itemsize(dtype):
    """Physical bytes per element of a logical dtype, or None if unknown."""
    return DTYPE_ITEMSIZE.get(str(dtype))


def bytes_for(rows, dtype, validity=True):
    """Payload bytes of one stage result (values + optional validity byte)."""
    size = itemsize(dtype)
    if size is None:
        return None
    return int(rows) * (size + (1 if validity else 0))


def summary(profile=None, limit=0):
    """Flat, JSON-safe list of every estimate for the Explain ledger."""
    prof = profile if profile is not None else load_profile()
    if prof is None:
        return []
    rows = []
    for key in sorted((prof.get("estimates") or {})):
        rec = prof["estimates"][key]
        pts = rec.get("points") or []
        rows.append({"key": key, "unit": rec.get("unit"),
                     "points": len(pts),
                     "span": ([pts[0][0], pts[-1][0]] if pts else None),
                     "confidence": rec.get("confidence"),
                     "source": rec.get("source")})
        if limit and len(rows) >= limit:
            break
    return rows


def version_info(profile=None):
    prof = profile if profile is not None else load_profile()
    stale, reasons, age = staleness(prof)
    return {"schema": SCHEMA, "model": COST_MODEL_VERSION,
            "max_extrapolation": MAX_EXTRAPOLATION,
            "stale_after_days": STALE_AFTER_DAYS,
            "profile_version": (prof or {}).get("model_version"),
            "profile_age_days": age, "stale": stale,
            "stale_reasons": reasons,
            "dtype_itemsize": dict(DTYPE_ITEMSIZE)}
