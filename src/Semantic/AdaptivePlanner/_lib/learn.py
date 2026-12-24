# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""Local-only cost calibration: predicted vs actual, safely aggregated.

After an adaptive execution the planner can compare what it predicted with
what happened (wall time, cache hits/misses, bytes) and keep a small
observation store so the next plan on the same machine is better. The store
is deliberately boring:

* local file only -- nothing leaves the machine, there is no telemetry and
  no network code in this module;
* bounded -- at most ``MAX_ENTRIES`` keys and ``MAX_BYTES`` of JSON; the
  oldest observations are dropped first;
* smoothed -- an EWMA of the actual/predicted ratio with ``ALPHA``; a single
  run never moves the factor;
* guarded -- a factor is applied only after ``MIN_OBSERVATIONS`` runs and
  only inside ``[MIN_RATIO, MAX_RATIO]`` (a ratio outside that band is a
  changed machine or a bug, not calibration noise, and is ignored);
* stale-aware -- entries older than ``STALE_AFTER_S`` or recorded under a
  different hardware / NumFast / cost-model version are discarded on read;
* versioned -- a schema or model change resets the store instead of
  misinterpreting old ratios.

Applying a factor can only change an ESTIMATE, never a cache key: the
planner stays deterministic for the same inputs and cost profile, and a
wrong factor can make a choice unprofitable but never incorrect.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

SCHEMA = "nf-adaptive-observations-v1"
LEARN_VERSION = "adaptive-learn-v1"

ALPHA = 0.3
MIN_OBSERVATIONS = 3
MIN_RATIO = 0.1
MAX_RATIO = 10.0
MAX_ENTRIES = 256
MAX_BYTES = 1 << 20
STALE_AFTER_S = 30 * 86400


def _now():
    return time.time()


def _cache_root():
    """The NumFast cache root for the local stores.

    ``NUMFAST_CACHE_DIR`` is the root when set (the same root used by the
    import-guard and the dataset cache); otherwise the per-user root
    (``%LOCALAPPDATA%/numfast`` on Windows, ``$XDG_CACHE_HOME/numfast`` or
    ``~/.cache/numfast`` elsewhere). Mirrors ``NfsCache.default_root``'s
    platform branches so all three caches resolve one root.
    """
    env = os.environ.get("NUMFAST_CACHE_DIR")
    if env:
        return Path(env).expanduser()
    if os.name == "nt":
        base = os.environ.get("LOCALAPPDATA") or str(
            Path.home() / "AppData" / "Local")
    else:
        base = os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
    return Path(base) / "numfast"


def _legacy_default_path():
    """Pre-split location for NUMFAST_CACHE_DIR=<root>:
    ``<root>/numfast/adaptive/observations.json`` (read-only compatibility)."""
    env = os.environ.get("NUMFAST_CACHE_DIR")
    if not env:
        return None
    return str(Path(env).expanduser() / "numfast" / "adaptive" /
               "observations.json")


def default_path(cache_root=None):
    if cache_root:
        return str(Path(cache_root) / ".adaptive" / "observations.json")
    return str(_cache_root() / "adaptive" / "observations.json")


def _hardware():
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


def empty(model_version=None):
    return {"schema": SCHEMA, "learn_version": LEARN_VERSION,
            "model_version": model_version,
            "numfast_version": _pkg_version(),
            "hardware": _hardware(),
            "entries": {}}


def load(path=None):
    """Read the store; a missing/corrupt/old-version file is empty."""
    if path:
        p = str(path)
    else:
        p = default_path()
        legacy = _legacy_default_path()
        if legacy and not os.path.exists(p) and os.path.exists(legacy):
            p = legacy
    try:
        with open(p, encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, ValueError):
        return empty(), p
    if not isinstance(data, dict) or data.get("schema") != SCHEMA \
            or data.get("learn_version") != LEARN_VERSION:
        return empty(), p
    if not isinstance(data.get("entries"), dict):
        data["entries"] = {}
    return data, p


def save(data, path=None):
    """Write the store atomically (temp + replace), bounded in size."""
    p = str(path or default_path())
    data = _prune(data)
    try:
        Path(p).parent.mkdir(parents=True, exist_ok=True)
        tmp = p + ".tmp"
        with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(data, fh, indent=0, sort_keys=True)
            fh.write("\n")
        os.replace(tmp, p)
        return {"saved": True, "path": p, "entries": len(data["entries"])}
    except OSError as e:  # a calibration store never fails a query
        return {"saved": False, "path": p, "error": str(e)}


def _prune(data):
    entries = data.get("entries") or {}
    now = _now()
    kept = {}
    for key, e in entries.items():
        if not isinstance(e, dict):
            continue
        if now - float(e.get("updated") or 0) > STALE_AFTER_S:
            continue
        kept[key] = e
    if len(kept) > MAX_ENTRIES:
        order = sorted(kept, key=lambda k: float(kept[k].get("updated") or 0),
                       reverse=True)
        kept = {k: kept[k] for k in order[:MAX_ENTRIES]}
    data["entries"] = kept
    while len(json.dumps(data)) > MAX_BYTES and len(kept) > 1:
        oldest = min(kept, key=lambda k: float(kept[k].get("updated") or 0))
        del kept[oldest]
    return data


def record(observations, path=None, model_version=None, hardware=None,
           numfast_version=None):
    """Merge observations into the store; returns a JSON-safe summary.

    One observation: ``{"key", "predicted_ms", "actual_ms", "chosen",
    "hits", "misses", "bytes"}`` -- ``predicted_ms``/``actual_ms`` optional,
    any non-finite or non-positive value is ignored rather than learned.
    """
    data, _loaded_from = load(path)
    if model_version is not None and data.get("model_version") != model_version:
        # A cost-model change invalidates the ratios, not the file.
        data = empty(model_version)
    if numfast_version is not None \
            and data.get("numfast_version") != numfast_version:
        data = empty(model_version or data.get("model_version"))
    hw = hardware or _hardware()
    if data.get("hardware") and data["hardware"] != hw:
        data = empty(model_version or data.get("model_version"))
    data["hardware"] = hw
    entries = data["entries"]
    applied, ignored = [], []
    now = _now()
    for ob in observations or ():
        key = str(ob.get("key") or "")
        pred = ob.get("predicted_ms")
        act = ob.get("actual_ms")
        if not key:
            ignored.append({"key": key, "why": "no key"})
            continue
        try:
            pred = float(pred)
            act = float(act)
        except (TypeError, ValueError):
            pred = act = float("nan")
        if not (pred > 0 and act > 0) or pred != pred or act != act:
            e = entries.get(key) or {"n": 0, "ratio": 1.0, "updated": now}
            e["updated"] = now
            entries[key] = e
            ignored.append({"key": key,
                            "why": "no finite positive predicted/actual ms"})
            continue
        ratio = act / pred
        if not (MIN_RATIO <= ratio <= MAX_RATIO):
            ignored.append({"key": key,
                            "why": f"ratio {ratio:.2f} outside "
                                   f"[{MIN_RATIO}, {MAX_RATIO}]: ignored"})
            continue
        e = entries.get(key)
        if not isinstance(e, dict) or "ratio" not in e:
            e = {"n": 0, "ratio": 1.0, "updated": now,
                 "model_version": model_version}
        e["n"] = int(e.get("n") or 0) + 1
        if e["n"] == 1:
            e["ratio"] = ratio
        else:
            e["ratio"] = (1 - ALPHA) * float(e["ratio"]) + ALPHA * ratio
        e.update(updated=now, last_predicted_ms=round(pred, 3),
                 last_actual_ms=round(act, 3),
                 last_chosen=ob.get("chosen"),
                 hits=int(ob.get("hits") or 0),
                 misses=int(ob.get("misses") or 0),
                 bytes=int(ob.get("bytes") or 0),
                 model_version=model_version)
        entries[key] = e
        applied.append({"key": key, "n": e["n"],
                        "ratio": round(float(e["ratio"]), 4)})
    # A legacy store may be read through load(); new observations always go
    # to the explicit path or the split default path.
    target = str(path) if path is not None else default_path()
    out = save(data, target)
    out.update(recorded=applied, ignored=ignored,
               factor=_factor_summary(data))
    return out


def _same_hardware(a, b):
    """Do two identity records describe the same machine?

    Only the fields BOTH carry are compared; an unknown value never counts
    as a change. The comparison is symmetric, so a store written by an older
    NumFast (fewer fields) is not discarded just for being older.
    """
    a, b = a or {}, b or {}
    for field in ("platform", "machine", "cpu", "python"):
        x = str(a.get(field) or "unknown")
        y = str(b.get(field) or "unknown")
        if x != "unknown" and y != "unknown" and x != y:
            return False
    return True


def readable(data, model_version=None, now=None):
    """(entries, why) -- the entries trusted on THIS machine right now.

    Enforced on READ, not only on write: an entry recorded under another
    hardware, NumFast version or cost-model version, or older than
    ``STALE_AFTER_S``, is discarded (the docstring's "discarded on read").
    """
    data = data or {}
    if model_version is not None \
            and data.get("model_version") not in (None, model_version):
        return {}, "cost-model version changed: store ignored"
    rec_ver = data.get("numfast_version")
    if rec_ver not in (None, "unknown") and rec_ver != _pkg_version():
        return {}, f"NumFast version changed: {rec_ver} -> {_pkg_version()}"
    if data.get("hardware") and not _same_hardware(data["hardware"],
                                                  _hardware()):
        return {}, "hardware changed: store ignored"
    now = _now() if now is None else float(now)
    entries = {}
    for key, e in (data.get("entries") or {}).items():
        if not isinstance(e, dict):
            continue
        if now - float(e.get("updated") or 0) > STALE_AFTER_S:
            continue
        entries[key] = e
    return entries, None


def factor(key, path=None, model_version=None):
    """Calibration multiplier for one estimate key: (factor, evidence)."""
    data, _ = load(path)
    entries, why = readable(data, model_version=model_version)
    if why:
        return 1.0, {"why": why}
    e = entries.get(str(key))
    if not isinstance(e, dict):
        return 1.0, {"why": "no observation"}
    n = int(e.get("n") or 0)
    if n < MIN_OBSERVATIONS:
        return 1.0, {"why": f"only {n} observation(s), need "
                            f"{MIN_OBSERVATIONS}", "n": n}
    ratio = float(e.get("ratio") or 1.0)
    if not (MIN_RATIO <= ratio <= MAX_RATIO):
        return 1.0, {"why": "ratio outside the guarded band", "n": n,
                     "ratio": ratio}
    return ratio, {"n": n, "ratio": round(ratio, 4),
                   "updated": e.get("updated")}


def _factor_summary(data, model_version=None):
    entries, _ = readable(data, model_version=model_version)
    out = {}
    for k, e in entries.items():
        if int(e.get("n") or 0) >= MIN_OBSERVATIONS:
            out[k] = round(float(e.get("ratio") or 1.0), 4)
    return out


def info(path=None, model_version=None):
    """Descriptor of the store: entries, trusted factors, staleness."""
    data, p = load(path)
    entries, why = readable(data, model_version=model_version)
    trusted = _factor_summary(data, model_version=model_version)
    return {"path": p, "schema": data.get("schema"),
            "learn_version": data.get("learn_version"),
            "model_version": data.get("model_version"),
            "entries": len(entries), "trusted_factors": trusted,
            "ignored_reason": why,
            "min_observations": MIN_OBSERVATIONS, "alpha": ALPHA,
            "local_only": True, "telemetry": False}


def reset(path=None):
    """Delete the store (the next plan uses the shipped profile again)."""
    p = str(path or default_path())
    try:
        os.remove(p)
        return {"reset": True, "path": p}
    except OSError as e:
        return {"reset": False, "path": p, "error": str(e)}


def version_info():
    return {"schema": SCHEMA, "learn_version": LEARN_VERSION,
            "alpha": ALPHA, "min_observations": MIN_OBSERVATIONS,
            "ratio_band": [MIN_RATIO, MAX_RATIO],
            "max_entries": MAX_ENTRIES, "max_bytes": MAX_BYTES,
            "stale_after_s": STALE_AFTER_S,
            "transport": "local file only; no telemetry"}
