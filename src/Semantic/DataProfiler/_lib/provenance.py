# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""Statistic provenance: every number says where it came from.

A profile is evidence, not a guess. Each inferential statistic is a record

    {"value": ..., "accuracy": "exact"|"sampled"|"unknown", "algorithm": ...,
     "rows": n, "bytes": b, "confidence": 0..1, "note": ...}

where ``accuracy`` says whether the value was computed over ALL rows of the
population (exact) or over a sample and therefore describes the population
only by inference (sampled). A sampled statistic is never labelled exact,
whatever its confidence: the label describes HOW it was obtained, the
confidence only how much the inference can be trusted. ``unknown`` is the
third state: the value could not be computed reliably (for example a
float64 overflow), so it is null and there is nothing to trust -- it is
neither exact nor an inference from a sample, and its confidence is 0.

Confidence bands are a documented heuristic, not a statistical guarantee:

    sample fraction >= 0.9 or sample >= 2,000,000 rows   0.95
    sample fraction >= 0.25 or sample >= 200,000 rows    0.70
    sample fraction >= 0.05 or sample >= 50,000 rows     0.50
    otherwise                                           0.30

The bands only ever distinguish "sampled" records; an exact record always
has confidence 1.0 and an unknown record 0.0.
"""

PROVENANCE_VERSION = "stat-provenance-v1"

EXACT = "exact"
SAMPLED = "sampled"
UNKNOWN = "unknown"


def _num(v):
    """JSON-safe scalar: numpy -> python, non-finite float -> None."""
    if v is None:
        return None
    if hasattr(v, "item") and not isinstance(v, (str, bytes, dict, list)):
        try:
            v = v.item()
        except (ValueError, TypeError):
            pass
    if isinstance(v, float) and (v != v or v in (float("inf"),
                                                float("-inf"))):
        return None
    if isinstance(v, (bool, int, float, str)):
        return v
    return str(v)


def sample_confidence(sample_rows, population_rows):
    """Documented confidence band for a sampled statistic (see module doc)."""
    s = max(0, int(sample_rows))
    n = max(1, int(population_rows))
    if n <= 0 or s >= n:
        return 1.0
    frac = s / n
    if frac >= 0.9 or s >= 2_000_000:
        return 0.95
    if frac >= 0.25 or s >= 200_000:
        return 0.70
    if frac >= 0.05 or s >= 50_000:
        return 0.50
    return 0.30


def stat(value, *, accuracy, algorithm, rows=0, bytes_processed=0,
         confidence=None, population_rows=None, note=None):
    """One statistic with its provenance record."""
    if accuracy not in (EXACT, SAMPLED, UNKNOWN):
        raise ValueError(
            f"provenance: accuracy must be {EXACT!r}, {SAMPLED!r} or "
            f"{UNKNOWN!r}, got {accuracy!r}")
    if accuracy == EXACT:
        conf = 1.0
    elif accuracy == UNKNOWN:
        # Nothing was computed: there is no inference to be confident in.
        conf = 0.0
    else:
        conf = (sample_confidence(rows, population_rows)
                if confidence is None and population_rows is not None
                else float(confidence if confidence is not None else 0.5))
    out = {
        "value": _num(value) if not isinstance(value, (dict, list)) else value,
        "accuracy": accuracy,
        "algorithm": str(algorithm),
        "rows": int(rows),
        "bytes": int(bytes_processed),
        "confidence": round(float(conf), 4),
    }
    if note:
        out["note"] = str(note)
    return out


def exact(value, *, rows=0, bytes_processed=0, algorithm="full-scan",
          note=None):
    return stat(value, accuracy=EXACT, algorithm=algorithm, rows=rows,
                bytes_processed=bytes_processed, note=note)


def sampled(value, *, rows, population_rows, bytes_processed=0,
            algorithm="stratified-sample", confidence=None, note=None):
    return stat(value, accuracy=SAMPLED, algorithm=algorithm, rows=rows,
                bytes_processed=bytes_processed, confidence=confidence,
                population_rows=population_rows, note=note)


def is_exact(rec):
    return bool(rec) and rec.get("accuracy") == EXACT


def value_of(rec):
    return rec.get("value") if isinstance(rec, dict) else rec


__all__ = ["PROVENANCE_VERSION", "EXACT", "SAMPLED", "UNKNOWN",
           "sample_confidence", "stat", "exact", "sampled", "is_exact",
           "value_of"]
