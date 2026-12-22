# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""Numeric transform advisor: reversible representation changes, priced.

For every numeric column the transforms are analysed and each record says:

* the ORIGINAL and the TRANSFORMED representation (dtype + range),
* the parameters (offset, delta base, scale),
* whether it is REVERSIBLE (exact inverse on the seen data),
* the absolute/relative error (0 only when the round trip is exact),
* the overflow risk (computed from the observed range, not assumed),
* the downstream consequences (which operations would have to invert it).

Two rules are enforced, not just documented:

1. no irreversible default: a lossy transform is only proposed when the
   caller gave a tolerance, and is always marked ``requires_tolerance``;
2. ML feature preparation (normalisation by mean/std) is NOT a storage
   transform and is listed separately as such -- it changes semantics for any
   consumer that reads the value.

The advisor never applies a transform itself. ``apply`` is false with the
reason: the numfast restore path does not invert storage transforms, so a
transform written to disk would silently change what ``nf.open`` returns.
"""

import numpy as np

NUMERIC = ("int8", "int16", "int32", "int64", "uint8", "uint16", "uint32",
           "uint64", "float16", "float32", "float64")

INT_TYPES = [("int8", -(2 ** 7), 2 ** 7 - 1), ("uint8", 0, 2 ** 8 - 1),
             ("int16", -(2 ** 15), 2 ** 15 - 1), ("uint16", 0, 2 ** 16 - 1),
             ("int32", -(2 ** 31), 2 ** 31 - 1), ("uint32", 0, 2 ** 32 - 1),
             ("int64", -(2 ** 63), 2 ** 63 - 1),
             ("uint64", 0, 2 ** 64 - 1)]


def smallest_int_type(lo, hi):
    lo, hi = int(lo), int(hi)
    for name, tlo, thi in INT_TYPES:
        if tlo <= lo and hi <= thi:
            return name
    return None


def _stat(cp, name):
    return (cp.get("stats") or {}).get(name)


def _val(cp, name):
    s = _stat(cp, name)
    return None if s is None else s.get("value")


def _acc(cp, name):
    s = _stat(cp, name)
    return None if s is None else s.get("accuracy")


def _conf(cp, name):
    s = _stat(cp, name)
    return None if s is None else (s.get("confidence") or 0.3)


def _sample_of(sample, name):
    if sample is None:
        return None
    cols = sample.get("columns") if isinstance(sample, dict) else sample
    if isinstance(cols, dict):
        return cols.get(name)
    for c in cols or []:
        if c.get("name") == name:
            return c
    return None


def _record(transform, *, original, transformed, params, reversible,
            error, overflow, downstream, status, accuracy, confidence,
            apply_reason=None, requires_tolerance=False, note=None):
    return {
        "transform": transform,
        "original": original,
        "transformed": transformed,
        "params": params,
        "reversible": bool(reversible),
        "error": error,
        "overflow_risk": overflow,
        "downstream": downstream,
        "status": status,
        "requires_tolerance": bool(requires_tolerance),
        "accuracy": accuracy,
        "confidence": round(float(confidence), 4),
        "applied": False,
        "apply": False,
        "why_not_applied": apply_reason or (
            "the numfast restore path does not invert storage transforms: "
            "writing one would change the value nf.open returns"),
        "note": note,
    }


def _sample_values(cp, sample):
    """Valid (and finite, for floats) values of one column from the sample."""
    col = _sample_of(sample, cp.get("name"))
    if col is None:
        return None
    vals = np.asarray(col["values"])
    valid = col.get("validity")
    vals = vals if valid is None else vals[np.asarray(valid, bool)]
    if vals.dtype.kind == "f":
        vals = vals[np.isfinite(vals)]
    return vals


def _rounding_error(vals, shift=0.0):
    """The REAL error of an integer target: |x - round(x)| after ``shift``."""
    if vals is None or vals.size == 0:
        return None
    shifted = vals.astype(np.float64) - float(shift)
    err = np.abs(shifted - np.rint(shifted))
    rel = err / np.maximum(1e-300, np.abs(shifted))
    return {"abs_max": float(err.max()), "rel_max": float(rel.max()),
            "measured_on": int(vals.size)}


def _delta_error(vals, sign):
    """Cumulative decode error of rounded differences (integer target)."""
    if vals is None or vals.size < 2:
        return None
    v = vals.astype(np.float64)
    d = np.diff(v) * float(sign)
    codes = np.rint(d)
    err = np.abs(np.cumsum(codes) - np.cumsum(d))
    denom = np.maximum(1e-300, np.abs(np.cumsum(d)))
    return {"abs_max": float(err.max()), "rel_max": float((err / denom).max()),
            "measured_on": int(vals.size)}


def _sample_confidence(sample_rows, population_rows):
    """Confidence band for a measurement taken on a SAMPLE.

    The same documented bands as the profiler's provenance, with one rule
    kept here: a sampled measurement is never exact, so the value is capped
    below 1.0 even when the sample covers every population row.
    """
    s = max(0, int(sample_rows))
    n = int(population_rows or 0)
    if n <= 0:
        return 0.30
    frac = min(1.0, s / float(n))
    if frac >= 0.9:
        return 0.95
    if frac >= 0.25:
        return 0.70
    if frac >= 0.05:
        return 0.50
    return 0.30


def _offset(cp, sample=None, tolerance=None, population_rows=None):
    lo, hi = _val(cp, "min"), _val(cp, "max")
    if lo is None or hi is None:
        return None
    span = float(hi) - float(lo)
    if span < 0:
        return None
    if not np.isfinite(span):
        # A non-finite span (min/max near +-1e308) has no integer target at
        # all: no offset transform is proposed, rather than raising.
        return None
    target = smallest_int_type(0, int(np.ceil(span)))
    if target is None:
        return None
    lg = cp.get("logical")
    is_float = lg in ("float16", "float32", "float64")
    vals = _sample_values(cp, sample)
    measured = _rounding_error(vals, lo) if is_float else None
    # The accuracy label describes the row set the error was measured on:
    # a sample-based measurement is ALWAYS labelled sampled, never exact.
    sampled_basis = measured is not None
    if not is_float:
        err = {"abs_max": 0.0, "rel_max": 0.0, "measured_on": 0}
        basis_acc = _acc(cp, "min") or "estimate"
        basis_conf = min((_conf(cp, "min") or 0.5), (_conf(cp, "max") or 0.5))
    elif measured is not None:
        err = measured
        basis_acc = "sampled"
        basis_conf = _sample_confidence(measured["measured_on"],
                                        population_rows)
    elif _val(cp, "integral_values"):
        # Integral values shifted by an integral min stay integral.
        err = {"abs_max": 0.0, "rel_max": 0.0, "measured_on": 0}
        basis_acc = _acc(cp, "integral_values") or "estimate"
        basis_conf = _conf(cp, "integral_values") or 0.5
    else:
        err = None
        basis_acc = "estimate"
        basis_conf = 0.30
    reversible = err is not None and err["abs_max"] == 0.0
    within = (err is not None and tolerance is not None
              and err["abs_max"] <= float(tolerance))
    if reversible:
        status = "recommended" if target not in ("int64", "uint64") \
            else "not-beneficial"
    elif within:
        status = "requires-tolerance"
    else:
        status = "rejected-without-tolerance"
    if reversible and sampled_basis:
        note = (f"reversible on the sample of {err['measured_on']} values, "
                "not proved on all rows: accuracy is sample-based")
    elif reversible:
        note = None
    else:
        note = ("not a reversible integer representation: the fractional "
                "part would be rounded (real error above)")
    if reversible:
        transformed = {"dtype": target, "min": 0, "max": span}
        overflow = "none: span %s fits %s" % (span, target)
    elif err is None:
        transformed = {"dtype": lg, "offset_only": True,
                       "rejected_integer_target": target}
        overflow = ("the integer target cannot hold a fractional value; "
                    "no sample was given to measure the loss")
    else:
        transformed = {"dtype": lg, "offset_only": True,
                       "rejected_integer_target": target,
                       "exact": False}
        overflow = (f"{target} cannot hold the fractional part: "
                    f"abs error {err['abs_max']:.6g}")
    return _record(
        "offset",
        original={"dtype": lg, "min": lo, "max": hi},
        transformed=transformed,
        params={"offset": lo},
        reversible=reversible,
        error=(err if err is not None else
               {"abs_max": None, "rel_max": None,
                "why": "no sample to measure the fractional part"}),
        overflow=overflow,
        downstream=["every comparison/filter must add the offset back",
                    "the schema.offset field is SEMANTIC and must not be "
                    "reused for this"],
        status=status,
        accuracy=basis_acc if reversible else "estimate",
        confidence=basis_conf if reversible else 0.3,
        requires_tolerance=not reversible,
        note=note)


def _delta(cp, sample=None, tolerance=None, population_rows=None):
    mono = _val(cp, "monotonic") or {}
    decreasing = bool(mono.get("non_increasing")
                      and not mono.get("non_decreasing"))
    if not (mono.get("non_decreasing") or mono.get("non_increasing")):
        return None
    lo, hi = _val(cp, "min"), _val(cp, "max")
    if lo is None or hi is None:
        return None
    # Conservative difference range: [0, span] for non-decreasing, the
    # mirrored range for non-increasing. The real diff range is measured in
    # the trial; this is the worst case.
    span = int(hi) - int(lo)
    base = int(lo) if not decreasing else int(hi)
    target = smallest_int_type(0, span)
    ok64 = -(2 ** 63) <= base <= 2 ** 63 - 1 and span <= 2 ** 63 - 1
    lg = cp.get("logical")
    is_float = lg in ("float16", "float32", "float64")
    err = None
    if is_float:
        err = _delta_error(_sample_values(cp, sample), -1.0 if decreasing
                           else 1.0)
    # The accuracy label describes the row set the error was measured on: a
    # sample-based measurement is ALWAYS labelled sampled, never exact.
    sampled_basis = is_float and err is not None
    reversible = ok64 and (not is_float or (err is not None
                                           and err["abs_max"] == 0.0))
    within = (not reversible and err is not None and tolerance is not None
              and err["abs_max"] <= float(tolerance))
    status = ("recommended" if reversible and target else "not-beneficial") \
        if reversible else ("requires-tolerance" if within
                            else "rejected-without-tolerance")
    if sampled_basis:
        basis_acc = "sampled"
        basis_conf = _sample_confidence(err["measured_on"], population_rows)
    else:
        basis_acc = _acc(cp, "monotonic") or "estimate"
        basis_conf = _conf(cp, "monotonic") or 0.5
    if reversible and sampled_basis:
        note = (f"reversible on the sample of {err['measured_on']} values, "
                "not proved on all rows: accuracy is sample-based")
    elif reversible:
        note = None
    else:
        note = ("the integer difference target rounds fractional steps; the "
                "cumulative decode error is the reported one")
    real = err if err is not None else (
        {"abs_max": 0.0, "rel_max": 0.0} if not is_float else
        {"abs_max": None, "rel_max": None,
         "why": "no sample to measure the difference rounding"})
    return _record(
        "delta",
        original={"dtype": lg, "min": lo, "max": hi},
        transformed=({"dtype": target or "int64", "min": 0, "max": span,
                      "exact": True} if reversible else
                     {"dtype": lg, "delta_only": True,
                      "rejected_integer_target": target or "int64"}),
        params={"base": base, "order": "non-increasing" if decreasing
                else "non-decreasing"},
        reversible=reversible,
        error=real,
        overflow=("none: differences bounded by span %s" % span) if ok64
        else "cumulative sum could overflow int64",
        downstream=["decode is a cumulative sum in int64",
                    "random row access needs the prefix sum"],
        status=status,
        accuracy=basis_acc if reversible else "estimate",
        confidence=basis_conf if reversible else 0.3,
        requires_tolerance=not reversible,
        note=note)


def _fixed_point(cp, sample):
    lg = cp.get("logical")
    if lg not in ("float32", "float64"):
        return None
    col = _sample_of(sample, cp.get("name"))
    integral = _val(cp, "integral_values")
    if col is None:
        if not integral:
            return None
        return _record(
            "fixed-point",
            original={"dtype": lg, "min": _val(cp, "min"),
                      "max": _val(cp, "max")},
            transformed={"dtype": "int64", "scale": 1},
            params={"scale": 1},
            reversible=False,
            error={"abs_max": None, "rel_max": None,
                  "why": "no sample available to check the round trip"},
            overflow="checked only at encode time",
            downstream=["a consumer that expects floats must be told"],
            status="hypothesis", accuracy="estimate",
            confidence=0.3,
            note="integral values observed but the exact round trip was not "
                 "verified: no sample")
    vals = np.asarray(col["values"])
    valid = col.get("validity")
    vals = vals if valid is None else vals[np.asarray(valid, bool)]
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return None
    best = None
    for digits in range(0, 7):
        scale = 10.0 ** digits
        scaled = vals * scale
        codes = np.rint(scaled)
        back = codes / scale
        bad = int(np.count_nonzero(back != vals))
        # The error that matters is the ROUND TRIP error (decode(encode(x))
        # against x), not the raw scaled residual: 0.29 * 100 is
        # 28.999999999999996 in IEEE-754 but 29 / 100 is exactly 0.29 again.
        err = float(np.max(np.abs(back - vals))) if vals.size else 0.0
        residual = (float(np.max(np.abs(scaled - codes))) / scale
                    if scale else 0.0)
        rel = float(np.max(np.abs(back - vals)
                           / np.maximum(1e-300, np.abs(vals)))) \
            if np.any(vals) else 0.0
        fits32 = bool(np.all(np.abs(codes) <= 2 ** 31 - 1))
        fits64 = bool(np.all(np.abs(codes) <= 2 ** 63 - 1))
        if bad == 0 and (fits32 or fits64):
            best = {"digits": digits, "scale": scale, "codes": codes,
                    "fits32": fits32, "fits64": fits64, "err": err,
                    "rel": rel, "bad": bad, "residual": residual}
            break
        if best is None:
            best = {"digits": digits, "scale": scale, "codes": codes,
                    "fits32": fits32, "fits64": fits64, "err": err,
                    "rel": rel, "bad": bad, "residual": residual}
            if bad > 0 and digits >= 6:
                break
    if best is None:
        return None
    exact = best["bad"] == 0
    return _record(
        "fixed-point",
        original={"dtype": lg, "min": _val(cp, "min"),
                  "max": _val(cp, "max")},
        transformed={"dtype": "int32" if best["fits32"] else "int64",
                     "scale": best["scale"]},
        params={"scale": best["scale"], "digits": best["digits"]},
        reversible=exact,
        error={"abs_max": best["err"], "rel_max": best["rel"],
               "scaled_residual_max": best["residual"],
               "roundtrip_mismatches": int(best["bad"]),
               "measured_on": int(vals.size)},
        overflow=("none: codes fit %s" % (
            "int32" if best["fits32"] else "int64" if best["fits64"]
            else "nothing")) if (best["fits32"] or best["fits64"])
        else "codes exceed int64",
        downstream=["decode multiplies by the scale",
                    "a different scale would change every value"],
        status="recommended" if exact and (best["fits32"] or best["fits64"])
        else "rejected",
        accuracy="exact" if exact else "estimate",
        confidence=0.9 if exact else 0.3,
        requires_tolerance=not exact,
        note=("exact round trip on the sample" if exact else
              "not exactly representable: would be LOSSY"))


def _reduced_precision(cp, sample, tolerance):
    lg = cp.get("logical")
    if lg != "float64":
        return None
    col = _sample_of(sample, cp.get("name"))
    if col is None:
        return _record(
            "reduced-precision",
            original={"dtype": "float64"},
            transformed={"dtype": "float32"},
            params={"target": "float32"},
            reversible=False,
            error={"abs_max": None, "rel_max": None,
                  "why": "no sample available to measure the error"},
            overflow="float32 range is narrower: |x| > 3.4e38 overflows",
            downstream=["comparisons and sums change in the last bits"],
            status="requires-tolerance", accuracy="estimate",
            confidence=0.2, requires_tolerance=True)
    vals = np.asarray(col["values"], dtype=np.float64)
    valid = col.get("validity")
    vals = vals if valid is None else vals[np.asarray(valid, bool)]
    if vals.size == 0:
        return None
    f32 = vals.astype(np.float32).astype(np.float64)
    abs_err = float(np.max(np.abs(f32 - vals)))
    with np.errstate(divide="ignore", invalid="ignore"):
        rel = float(np.nanmax(np.abs((f32 - vals) / vals)))
    lossy = abs_err > 0
    ok = tolerance is not None and abs_err <= float(tolerance)
    return _record(
        "reduced-precision",
        original={"dtype": "float64"},
        transformed={"dtype": "float32"},
        params={"target": "float32"},
        reversible=not lossy,
        error={"abs_max": abs_err, "rel_max": rel,
               "measured_on": int(vals.size)},
        overflow="checked at encode time (float32 range)",
        downstream=["every downstream computation sees a different value",
                    "only acceptable for a user-declared accuracy contract"],
        status="recommended" if ok else "rejected-without-tolerance",
        accuracy="exact" if not lossy else "estimate",
        confidence=0.9 if not lossy else 0.5,
        requires_tolerance=True,
        note=(f"within the user tolerance {tolerance}" if ok else
              "lossy: a tolerance is required and none was given"))


def _normalization(cp):
    lg = cp.get("logical")
    if lg not in ("float32", "float64", "int32", "int64"):
        return None
    return _record(
        "normalization",
        original={"dtype": lg},
        transformed={"dtype": "float64"},
        params={"kind": "z-score (mean/std)"},
        reversible=True,
        error={"abs_max": 0.0, "rel_max": 0.0},
        overflow="float64 range",
        downstream=["this is ML FEATURE PREPARATION, not storage: it changes "
                    "what every consumer reads"],
        status="not-a-storage-transform",
        accuracy="estimate", confidence=0.5,
        apply_reason="feature preparation is never applied by the storage "
                     "advisor",
        note="kept in the list only to be explicitly excluded from NFS "
             "storage decisions")


def advise_numeric(profile, *, sample=None, tolerance=None):
    """Transform analysis for every numeric column."""
    out = []
    population_rows = int(profile.get("row_count") or 0)
    for cp in profile.get("columns") or []:
        lg = cp.get("logical")
        if lg not in NUMERIC and lg != "timestamp":
            continue
        items = []
        if lg != "timestamp":
            for fn in (_offset(cp, sample, tolerance, population_rows),
                       _delta(cp, sample, tolerance, population_rows)):
                if fn is not None:
                    items.append(fn)
        if lg in ("float32", "float64"):
            fx = _fixed_point(cp, sample)
            if fx is not None:
                items.append(fx)
            rp = _reduced_precision(cp, sample, tolerance)
            if rp is not None:
                items.append(rp)
        norm = _normalization(cp)
        if norm is not None:
            items.append(norm)
        out.append({"column": cp.get("name"), "logical": lg,
                    "transforms": items})
    recommended = [(c["column"], t["transform"]) for c in out
                   for t in c["transforms"] if t["status"] == "recommended"]
    return {
        "numeric_advice_version": "numeric-advice-v1",
        "tolerance": tolerance,
        "columns": out,
        "recommended": recommended,
        "applied": [],
        "rules": {
            "default": "no irreversible transform",
            "lossy": "only with a user tolerance and an accuracy contract",
            "original": "the exact original is kept when a transform could "
                        "change semantics",
            "ml": "feature preparation is not physical storage",
        },
    }


__all__ = ["advise_numeric", "smallest_int_type", "INT_TYPES", "NUMERIC"]
