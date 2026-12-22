# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""Logical schema inference from a data profile: HOW to organise the data.

Each proposal is grounded in one or more profiled statistics and inherits
their accuracy: a proposal backed by an exact full-row fact is CONFIRMED,
one backed by a sample is a HYPOTHESIS with the sample's confidence. This
module never changes a value and never invents a type the profile did not
observe.
"""

NUMERIC = ("int8", "int16", "int32", "int64", "uint8", "uint16", "uint32",
           "uint64", "float16", "float32", "float64")

#: A TEXT column with at most this many distinct values (and a small share of
#: the rows) is treated as a categorical candidate.
CATEGORY_MAX_DISTINCT = 4096
CATEGORY_MAX_SHARE = 0.5
#: Smallest int type that exactly holds a value range.
INT_TYPES = [("int8", -(2 ** 7), 2 ** 7 - 1), ("uint8", 0, 2 ** 8 - 1),
             ("int16", -(2 ** 15), 2 ** 15 - 1), ("uint16", 0, 2 ** 16 - 1),
             ("int32", -(2 ** 31), 2 ** 31 - 1),
             ("uint32", 0, 2 ** 32 - 1),
             ("int64", -(2 ** 63), 2 ** 63 - 1),
             ("uint64", 0, 2 ** 64 - 1)]


def _stat(cp, name):
    return (cp.get("stats") or {}).get(name)


def _val(cp, name):
    s = _stat(cp, name)
    return None if not s else s.get("value")


def _acc(cp, name):
    s = _stat(cp, name)
    return None if not s else s.get("accuracy")


def _conf(cp, name):
    s = _stat(cp, name)
    return None if not s else s.get("confidence")


def smallest_int_type(lo, hi):
    """Smallest exact integer physical type holding [lo, hi], or None."""
    if lo is None or hi is None:
        return None
    lo, hi = int(lo), int(hi)
    best = None
    for name, tlo, thi in INT_TYPES:
        if tlo <= lo and hi <= thi:
            # "int8" -> "8", "uint16" -> "16": strip the whole prefix, never
            # a character set (lstrip("ui") eats the leading "i" of "int").
            size = int(name.removeprefix("uint").removeprefix("int")) // 8
            if best is None or size < best[1]:
                best = (name, size)
    return best[0] if best else None


def column_roles(profile):
    """Per-column logical proposals with their evidence and status."""
    rows = int(profile.get("rows_profiled") or profile.get("row_count") or 0)
    exact_table = profile.get("exactness") == "exact"
    out = []
    for cp in profile.get("columns") or []:
        lg = cp.get("logical")
        distinct = _val(cp, "distinct_count")
        ratio = (distinct / rows) if (distinct is not None and rows) else None
        nulls = int(cp.get("null_count") or 0)
        role = "attribute"
        logical_type = lg
        evidence = []
        hypotheses = []

        def evidence_of(stat_name):
            s = _stat(cp, stat_name)
            if s:
                evidence.append({"stat": stat_name, "accuracy": s.get(
                    "accuracy"), "confidence": s.get("confidence")})
            return s

        if lg in NUMERIC:
            mono = _val(cp, "monotonic") or {}
            evidence_of("monotonic")
            if distinct is not None and ratio is not None and ratio >= 0.999 \
                    and nulls == 0:
                role = "identifier"
            elif mono.get("non_decreasing") and ratio is not None \
                    and ratio > 0.9:
                role = "identifier"
                hypotheses.append({
                    "kind": "monotonic-identifier",
                    "why": "non-decreasing and almost all values distinct",
                    "confidence": _conf(cp, "monotonic")})
            else:
                role = "measure"
            integral = _val(cp, "integral_values")
            if lg.startswith("float") and integral:
                lo, hi = _val(cp, "min"), _val(cp, "max")
                t = smallest_int_type(lo, hi)
                if t is not None:
                    hypotheses.append({
                        "kind": "integer-like-float",
                        "proposal": t,
                        "why": f"all observed values are integral and fit "
                               f"{t} exactly",
                        "reversible": "exact only if every value is an "
                                      "integer (checked on the seen rows)",
                        "confidence": _conf(cp, "integral_values")})
        elif lg == "text":
            evidence_of("distinct_count")
            if distinct == 0 and rows:
                role = "empty"
            elif distinct == 1:
                role = "constant"
            elif distinct is not None and distinct <= CATEGORY_MAX_DISTINCT \
                    and ratio is not None and ratio <= CATEGORY_MAX_SHARE:
                role = "category"
            elif ratio is not None and ratio >= 0.9 and nulls == 0:
                role = "identifier"
            else:
                role = "text"
        elif lg == "timestamp":
            evidence_of("time")
            tinfo = _val(cp, "time") or {}
            role = "time_index" if tinfo.get("ordered") else "timestamp"
        elif lg == "bool":
            role = "category"
        elif lg in ("null",):
            role = "all-null"
        elif lg == "tensor":
            role = "tensor"
        if nulls and rows and nulls == rows:
            logical_type = "null"
            role = "all-null"

        status = "confirmed" if exact_table and evidence and all(
            e.get("accuracy") == "exact" for e in evidence) else (
            "hypothesis" if hypotheses or not exact_table else "observed")
        out.append({
            "name": cp.get("name"),
            "observed_logical": lg,
            "logical_type": logical_type,
            "role": role,
            "status": status,
            "evidence": evidence,
            "hypotheses": hypotheses,
            "null_count": nulls,
        })
    return out


def index_candidates(profile, roles):
    """Allowed sort keys / indexes with the reason each one exists."""
    out = []
    by_name = {r["name"]: r for r in roles}
    exact = profile.get("exactness") == "exact"
    for cp in profile.get("columns") or []:
        r = by_name.get(cp.get("name")) or {}
        role = r.get("role")
        if role == "time_index":
            out.append({"column": cp["name"], "kind": "sort",
                        "why": "time index: range filters and rolling "
                               "windows read contiguous time blocks",
                        "status": "confirmed" if exact else "hypothesis"})
        elif role == "identifier":
            out.append({"column": cp["name"], "kind": "sort",
                        "why": "unique identifier: equality/range lookup and "
                               "join probe on a sorted key",
                        "status": r.get("status", "hypothesis")})
        elif role == "category":
            out.append({"column": cp["name"], "kind": "sort-or-hash",
                        "why": "low-cardinality category: grouping and "
                               "equality filters benefit from clustering",
                        "status": r.get("status", "hypothesis")})
    for k in (profile.get("keys") or {}).get("candidate_keys") or []:
        if k.get("confirmed") and len(k.get("columns") or []) == 1:
            nm = k["columns"][0]
            if not any(o["column"] == nm for o in out):
                out.append({"column": nm, "kind": "sort",
                            "why": "confirmed primary key", "status":
                            "confirmed"})
    return out


def column_groups(roles):
    """Coarse column families for wide-table organisation."""
    fam = {"identifier": "identifiers", "time_index": "time",
           "timestamp": "time", "category": "categories",
           "measure": "measures", "text": "text", "attribute": "attributes",
           "constant": "constants", "empty": "constants",
           "all-null": "constants", "tensor": "tensors"}
    groups = {}
    for r in roles:
        g = fam.get(r["role"], "attributes")
        groups.setdefault(g, []).append(r["name"])
    return [{"group": g, "columns": cols,
             "why": f"columns with the {g} role"} for g, cols in
            sorted(groups.items())]


__all__ = ["NUMERIC", "column_roles", "index_candidates", "column_groups",
           "smallest_int_type", "INT_TYPES"]
