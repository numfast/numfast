# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""Relations and wide-table options: probable keys, FKs, dimension/fact.

A probable relation is NEVER reported as a guaranteed foreign key. The
strongest status this module can reach is ``checked``: value containment and
parent uniqueness were verified on the data (and even then the semantic
"this is a foreign key" is the schema owner's decision). With sampled
profiles the same checks yield ``hypothesis`` and inherit the sample's
confidence.
"""

import math

#: A table with at most this many rows and a key is a dimension candidate.
DIMENSION_MAX_ROWS = 100_000
#: A split must save at least this factor of the duplicated bytes.
SPLIT_MIN_SAVING = 2.0


def _cl(cp, name):
    s = (cp.get("stats") or {}).get(name)
    return None if not s else s


def _val(cp, name):
    s = _cl(cp, name)
    return None if s is None else s.get("value")


def _acc(cp, name):
    s = _cl(cp, name)
    return None if s is None else s.get("accuracy")


def _type_family(lg):
    if lg in ("int8", "int16", "int32", "int64", "uint8", "uint16", "uint32",
              "uint64"):
        return "int"
    if lg in ("float16", "float32", "float64"):
        return "float"
    if lg == "timestamp":
        return "time"
    if lg in ("text", "binary"):
        return "text"
    if lg == "bool":
        return "bool"
    return str(lg)


def _name_hint(child, parent):
    c, p = str(child).lower(), str(parent).lower()
    if c == p:
        return "same name"
    if c in (p + "_id", p + "id", "id_" + p):
        return "child name is the parent key plus an id suffix"
    if c.rstrip("_id") == p.rstrip("_id") and c.endswith("id"):
        return "both are id-shaped with the same stem"
    if c.endswith("_" + p) or c.startswith(p + "_"):
        return "one name contains the other"
    return None


def _key_columns(profile):
    """Columns/combos that are (candidate) unique in one profile."""
    out = {}
    for k in (profile.get("keys") or {}).get("candidate_keys") or []:
        cols = tuple(k.get("columns") or [])
        if len(cols) == 1:
            out[cols[0]] = k
    return out


def foreign_key_hints(profiles):
    """Pairwise child -> parent containment checks between profiled tables."""
    hints = []
    names = sorted(profiles)
    for child_name in names:
        cp = profiles[child_name]
        for parent_name in names:
            if child_name == parent_name:
                continue
            pp = profiles[parent_name]
            pkeys = _key_columns(pp)
            for cc in cp.get("columns") or []:
                for pc in pp.get("columns") or []:
                    if _type_family(cc.get("logical")) != _type_family(
                            pc.get("logical")):
                        continue
                    hint = _name_hint(cc.get("name"), pc.get("name"))
                    if hint is None:
                        continue
                    rec = _check_pair(child_name, cc, parent_name, pc, cp,
                                      pp, pkeys, hint)
                    if rec is not None:
                        hints.append(rec)
    return hints


def _check_pair(child_name, cc, parent_name, pc, cp, pp, pkeys, hint):
    child_vals = cc.get("distinct_values")
    parent_vals = pc.get("distinct_values")
    cd = _val(cc, "distinct_count")
    pd = _val(pc, "distinct_count")
    if cd is None or pd is None or cd > pd:
        return None
    parent_unique = pc.get("name") in pkeys
    child_unique = cc.get("name") in _key_columns(cp)
    if child_unique and not parent_unique:
        # A unique child pointing at a non-unique parent is the wrong
        # direction: the unique side is the parent.
        return None
    child_exact = cp.get("exactness") == "exact"
    parent_exact = pp.get("exactness") == "exact"
    containment = None
    missing = None
    if child_vals is not None and parent_vals is not None:
        pset = set(parent_vals)
        missing = [v for v in child_vals if v not in pset]
        containment = len(missing) == 0
    elif cd <= pd:
        containment = None  # cannot verify from truncated lists
    if containment is False:
        return None  # refuted: a child value absent from the parent
    status = "hypothesis"
    why = ["type family matches", f"name: {hint}",
           "child distinct count <= parent distinct count"]
    confidence = min(
        (cc.get("stats", {}).get("distinct_count", {}) or {}).get(
            "confidence", 0.3),
        (pc.get("stats", {}).get("distinct_count", {}) or {}).get(
            "confidence", 0.3))
    if parent_unique:
        why.append("parent column is a (candidate) unique key")
        confidence = min(1.0, confidence + 0.1)
    if containment is True:
        why.append("every child value was found in the parent's value list")
        if child_exact and parent_exact and parent_unique:
            status = "checked"
            confidence = 1.0
            why.append("containment and parent uniqueness verified over all "
                       "rows")
        else:
            confidence = max(confidence, 0.5)
    elif containment is None:
        why.append("value containment NOT verified (value lists truncated)")
        confidence = min(confidence, 0.4)
    return {
        "kind": "probable-foreign-key",
        "child": {"table": child_name, "column": cc.get("name")},
        "parent": {"table": parent_name, "column": pc.get("name")},
        "status": status,
        "guaranteed": False,
        "confidence": round(float(confidence), 4),
        "why": why,
        "missing_child_values": (len(missing) if missing is not None
                                 else None),
        "note": ("even 'checked' means value containment, not a semantic "
                 "foreign-key guarantee: that is the schema owner's "
                 "decision"),
    }


def wide_table_options(profile, roles=None, workload=None):
    """Compare keeping a wide table against splitting off dependent groups.

    Only groups proved (or hypothesised) by functional dependency are
    considered; repeated values alone are never a reason to split. Storage,
    join cost and typical query cost are reported together, and the default
    recommendation is to KEEP.
    """
    rows = int(profile.get("row_count") or 0)
    cols = {c["name"]: c for c in profile.get("columns") or []}
    raw = {nm: int((c.get("storage") or {}).get("raw_bytes") or 0)
           for nm, c in cols.items()}
    fds = (profile.get("keys") or {}).get("functional_dependencies") or []
    groups = {}
    for fd in fds:
        if fd.get("dependent") == fd.get("determinant"):
            continue
        groups.setdefault(fd["determinant"], []).append(fd)
    access = (workload or {}).get("column_access") or {}
    options = []
    for det, deps in sorted(groups.items()):
        dep_cols = sorted({d["dependent"] for d in deps})
        if not dep_cols:
            continue
        group_bytes = sum(raw.get(c, 0) for c in dep_cols)
        det_bytes = raw.get(det, 0)
        # storage.raw_bytes is already a TOTAL over the rows: never multiply
        # the column total by the row count again.
        keep_bytes = group_bytes + det_bytes
        det_distinct = _val(cols.get(det, {}), "distinct_count") or 1
        # Split: one dimension row per determinant holding the dependent
        # values, plus the determinant kept in every fact row.
        dim_bytes = (group_bytes * int(det_distinct) / rows) if rows else 0.0
        split_bytes = int(round(dim_bytes + det_bytes))
        saving = keep_bytes - split_bytes
        join_lookups = rows * max(1, int(math.ceil(math.log2(
            max(2, int(det_distinct))))))
        always_needed = bool(access) and all(
            access.get(c, 0) > 0 for c in dep_cols + [det])
        options.append({
            "determinant": det,
            "dependent_columns": dep_cols,
            "fd_status": deps[0].get("status"),
            "fd_accuracy": deps[0].get("accuracy"),
            "keep_wide": {"storage_bytes": int(keep_bytes),
                          "joins_per_query": 0},
            "split": {"storage_bytes": int(split_bytes),
                      "dimension_rows": int(det_distinct),
                      "joins_per_query": 1,
                      "join_row_lookups": int(join_lookups)},
            "saving_ratio": (round(keep_bytes / split_bytes, 4)
                             if split_bytes else None),
            "saving_bytes": int(saving),
            "workload_always_needs_group": always_needed,
        })
    best = None
    if options:
        cand = sorted(options, key=lambda o: -(
            o["saving_ratio"] or 0))[0]
        if (cand["saving_ratio"] or 0) >= SPLIT_MIN_SAVING \
                and not cand["workload_always_needs_group"] \
                and cand["fd_status"] != "hypothesis":
            best = cand
    return {
        "evaluated": options,
        "recommended": ("keep-wide" if best is None
                        else f"split:{best['determinant']}"),
        "why": ("no dependent group is large enough, proved enough and not "
                "always queried together"
                if best is None else
                f"group {best['dependent_columns']} depends on "
                f"{best['determinant']} with saving ratio "
                f"{best['saving_ratio']} and the workload does not always "
                "need it"),
        "automatic": False,
        "note": ("a split is a proposal only: repeated values alone never "
                 "justify one, and the final choice is the owner's"),
    }


def dimension_fact(profiles):
    """Classify each profiled table as a dimension/fact/lookup candidate."""
    out = []
    for name, p in sorted(profiles.items()):
        t = p.get("table") or {}
        kind = t.get("likely_kind")
        keys = [k for k in (p.get("keys") or {}).get("candidate_keys") or []]
        out.append({
            "table": name,
            "rows": int(p.get("row_count") or 0),
            "columns": int(p.get("column_count") or 0),
            "likely_kind": kind,
            "kind_hypothesis": True,
            "key_candidates": [k.get("columns") for k in keys[:4]],
            "dimension_candidate": bool(
                kind in ("dimension", "lookup")
                or int(p.get("row_count") or 0) <= DIMENSION_MAX_ROWS
                and keys),
            "fact_candidate": bool(kind in ("fact", "time_series", "wide")),
            "why": t.get("why"),
        })
    return out


__all__ = ["foreign_key_hints", "wide_table_options", "dimension_fact",
           "DIMENSION_MAX_ROWS", "SPLIT_MIN_SAVING"]
