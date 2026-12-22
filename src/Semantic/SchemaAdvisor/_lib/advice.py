# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""Schema advice: CONFIRMED properties separated from HYPOTHESES.

The output has exactly two evidence buckets:

``confirmed``
    only facts the profile proved over all rows (a confirmed candidate key, an
    exact monotonic/time order, an exact dictionary cardinality). A sampled
    profile has an empty or small confirmed bucket -- by construction.

``hypotheses``
    everything inferred: column roles, possible table relations, wide-table
    splits, dimension/fact shapes. Each carries its evidence, confidence and
    an explicit "not guaranteed" statement where it could be mistaken for a
    schema promise.
"""

from . import logical as L
from . import relations as R

SCHEMA_ADVICE_VERSION = "schema-advice-v1"


def advise_schema(profile, *, related=None, workload=None):
    """Full logical-schema advice for one profile (+ related profiles)."""
    roles = L.column_roles(profile)
    indexes = L.index_candidates(profile, roles)
    groups = L.column_groups(roles)
    keys = (profile.get("keys") or {})
    confirmed = {
        "candidate_keys": [k for k in keys.get("candidate_keys") or []
                           if k.get("confirmed")],
        "functional_dependencies": [
            f for f in keys.get("functional_dependencies") or []
            if f.get("confirmed")],
        "time_index": [r["name"] for r in roles if r["role"] == "time_index"
                       and r["status"] == "confirmed"],
        "exact_cardinality": [
            {"column": c.get("name"),
             "distinct": c["stats"]["distinct_count"]["value"]}
            for c in profile.get("columns") or []
            if (c.get("stats") or {}).get("distinct_count", {}).get(
                "accuracy") == "exact"],
    }
    hypotheses = []
    for r in roles:
        if r["role"] not in ("attribute",):
            hypotheses.append({
                "kind": "column-role", "column": r["name"],
                "proposal": r["role"], "logical_type": r["logical_type"],
                "status": r["status"], "evidence": r["evidence"]})
        for h in r["hypotheses"]:
            hypotheses.append({"kind": "column-type", "column": r["name"],
                               **h, "status": "hypothesis"})
    relations = []
    if related:
        profiles = dict(related)
        profiles.setdefault("_self", profile)
        relations = R.foreign_key_hints(profiles)
        hypotheses.extend({"kind": "table-relation", **rel}
                          for rel in relations
                          if rel["status"] != "checked")
    wide = R.wide_table_options(profile, roles, workload)
    dim_fact = R.dimension_fact({"self": profile, **{
        k: v for k, v in (related or {}).items()}})
    return {
        "advice_version": SCHEMA_ADVICE_VERSION,
        "profile_ref": {
            "profile_version": profile.get("profile_version"),
            "mode": profile.get("mode"),
            "exactness": profile.get("exactness"),
            "rows_profiled": profile.get("rows_profiled"),
            "row_count": profile.get("row_count"),
            "source": (profile.get("source") or {}).get("path"),
        },
        "confirmed": confirmed,
        "hypotheses": hypotheses,
        "columns": roles,
        "indexes": indexes,
        "column_groups": groups,
        "relations": relations,
        "wide_table": wide,
        "dimension_fact": dim_fact,
        "table": profile.get("table"),
        "rules": {
            "confirmed": "only facts proved over all rows",
            "hypothesis": "inferred, with evidence and confidence",
            "relations": "never a guaranteed foreign key; 'checked' means "
                         "containment + parent uniqueness verified",
            "splitting": "never automatic; compared against join cost",
        },
    }


def version_info():
    return {"schema_advice_version": SCHEMA_ADVICE_VERSION,
            "evidence_buckets": ["confirmed", "hypotheses"],
            "splitting": "proposal only"}


__all__ = ["SCHEMA_ADVICE_VERSION", "advise_schema", "version_info"]
