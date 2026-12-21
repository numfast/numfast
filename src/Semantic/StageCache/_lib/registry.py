# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""Which IR operations may be persisted and reused, and under what contract.

The registry is deliberately a whitelist: an operation that is not listed is
never cached, even when its identity is computable. Every entry names the
semantic contract it was classified against, so a contract change is a
version bump here and therefore a new cache key -- an old entry can never be
served to a new contract.

Classification rules (v1):

* Only DETERMINISTIC operations qualify. An operation whose result depends
  on process state, wall clock, environment, address layout or a random
  source that is not an explicit IR input is excluded, not "handled".
* Only single-buffer numeric/bool/timestamp results qualify. TEXT results
  carry a dictionary sidecar that the v1 payload does not store, and
  multi-buffer operations (``groupby`` with ``result='dict'``) have no one
  buffer to save -- both are excluded by name, not silently truncated.
* A source leaf (``series``) is never cached: it embeds its own values, so a
  cache entry would duplicate the input rather than reuse work.
* Generator operations (``rng_*``) are deterministic given their seed, but
  they are excluded: they are cheap, and a cached random draw hides the seed
  from a reader who changed it.
* ``heavy`` is a conservative hint for the automatic policy, not a measured
  cost. The benchmarks own the measured comparison.
"""

from __future__ import annotations

REGISTRY_VERSION = "stage-registry-v1"

#: The semantic contract family every entry below was classified against.
CONTRACT_FAMILY = "numfast-s23-v1"

#: Shared statements, referenced per entry so they cannot drift apart.
_WINDOW_NULLS = ("NULL rows are skipped; min_periods counts valid "
                 "observations; output carries a validity sidecar")
_WINDOW_PRECISION = ("exact kernel output bit pattern (int lanes exact, "
                     "float lanes the kernel's own IEEE-754 result)")
_EWM_NULLS = ("NULL and NaN rows are both missing observations; output is "
              "the carried value with a validity sidecar")
_EWM_PRECISION = ("float64 recurrence per the window contract (4 ulp "
                  "adjust=False, 1e-12 relative adjust=True vs pandas); a "
                  "reused entry is the same stored bits, never a re-rounded "
                  "approximation")
_EXACT = "exact integer/bool result"
_IEEE = "IEEE-754 arithmetic in a fixed order; no transcendental function"


def _entry(cacheable, heavy, contract, nulls, precision, reason=None):
    return {
        "cacheable": bool(cacheable),
        "heavy": bool(heavy),
        "contract": contract,
        "null_rules": nulls,
        "precision": precision,
        "reason": reason,
    }


#: op name -> classification. Names come from Semantic/IR/_lib/nodes.py.
_ENTRIES = {
    # -- trailing-window family: the main time-series workload ------------
    "rolling_sum": _entry(True, True, "window-v1", _WINDOW_NULLS,
                          _WINDOW_PRECISION),
    "rolling_agg": _entry(True, True, "window-v1", _WINDOW_NULLS,
                          _WINDOW_PRECISION),
    "expanding_agg": _entry(True, True, "window-v1", _WINDOW_NULLS,
                            _WINDOW_PRECISION),
    "ewm_agg": _entry(True, True, "ewm-v1", _EWM_NULLS, _EWM_PRECISION),
    # -- positional ------------------------------------------------------
    "shift": _entry(True, False, "position-v1", "validity travels with the "
                    "row; leading/lagging rows are NULL", _EXACT),
    "cumsum": _entry(True, False, "position-v1", "deterministic in row order",
                     _IEEE, reason="cheap; cached only when marked "
                     "explicitly and its input is already materialized"),
    # -- relational ------------------------------------------------------
    "sort": _entry(True, True, "sort-v1", "stable order; the permutation is "
                    "the result", _EXACT),
    "gather": _entry(True, False, "gather-v1", "validity gathered with the "
                      "values", _EXACT),
    "filter": _entry(True, False, "filter-v1", "keeps TRUE rows only",
                     _EXACT),
    "slice": _entry(True, False, "slice-v1", "positional window", _EXACT),
    "pack_keys": _entry(True, True, "group-v1", "NULL keys are refused by the "
                        "group contract", _EXACT),
    "encode_pattern": _entry(True, False, "group-v1", "pattern codes over the "
                              "input order", _EXACT),
    "reduce": _entry(True, False, "aggregate-v1", "skipna=True: NULL values "
                     "are skipped, count counts non-NULL", _IEEE),
    "unique_inverse": _entry(True, False, "group-v1", "first-seen order",
                             _EXACT),
    "unique": _entry(True, False, "group-v1", "first-seen order", _EXACT),
    "count_distinct": _entry(True, False, "group-v1", "NULL keys are refused",
                             _EXACT),
    "isin": _entry(True, False, "lookup-v1", "membership over dictionary "
                    "codes; ranks are part of the node params", _EXACT),
    "is_null": _entry(True, False, "validity-v1", "hard True/False from the "
                      "validity sidecar", _EXACT),
    "lookup": _entry(True, True, "lookup-v1", "deterministic rank lookup",
                     _EXACT),
    # -- arithmetic / casts ---------------------------------------------
    "map": _entry(True, False, "arithmetic-v1", "lane promotion per the "
                  "arithmetic contract", _IEEE),
    "compare": _entry(True, False, "arithmetic-v1", "comparison; NULL is "
                      "UNKNOWN", _EXACT),
    "mask": _entry(True, False, "arithmetic-v1", "Kleene three-valued logic",
                   _EXACT),
    "where": _entry(True, False, "arithmetic-v1", "NULL cond takes the other "
                    "branch", _EXACT),
    "cast": _entry(True, False, "arithmetic-v1", "explicit lane cast", _EXACT),
    "map_round": _entry(True, False, "arithmetic-v1", "round to ndigits",
                        _IEEE),
    "datetime_extract": _entry(True, False, "datetime-v1", "calendar field "
                                "from int64 microseconds", _EXACT),

    # -- excluded by name ----------------------------------------------
    "series": _entry(False, False, None, None, None,
                     reason="source leaf: embeds its own values; an entry "
                            "would duplicate the input, not reuse work"),
    "groupby": _entry(False, True, None, None, None,
                      reason="multi-buffer result (out.<field> per "
                             "aggregate); the v1 payload stores one column"),
    "groupby_multi": _entry(False, True, None, None, None,
                            reason="multi-buffer result; see groupby"),
    "text_decode": _entry(False, True, None, None, None,
                          reason="TEXT result carries a dictionary sidecar; "
                                 "not stored by the v1 payload"),
    "text_length": _entry(False, False, None, None, None,
                          reason="TEXT input dictionary is a param carrier "
                                 "the v1 identity refuses"),
    "text_contains": _entry(False, False, None, None, None,
                            reason="TEXT stage: v1 payload stores numbers only"),
    "text_startswith": _entry(False, False, None, None, None,
                              reason="TEXT stage: v1 payload stores numbers "
                                     "only"),
    "text_endswith": _entry(False, False, None, None, None,
                            reason="TEXT stage: v1 payload stores numbers only"),
    "text_equals": _entry(False, False, None, None, None,
                          reason="TEXT stage: v1 payload stores numbers only"),
    "text_regex_replace": _entry(False, False, None, None, None,
                                 reason="TEXT stage: v1 payload stores numbers "
                                        "only"),
    "rng_fill_i32": _entry(False, False, None, None, None,
                          reason="generator op: cheap, and a cached draw "
                                 "hides the seed from the reader"),
    "rng_fill_f64": _entry(False, False, None, None, None,
                          reason="generator op: see rng_fill_i32"),
    "rng_sample_no_replace": _entry(False, False, None, None, None,
                                    reason="generator op: see rng_fill_i32"),
    "rng_permutation": _entry(False, False, None, None, None,
                              reason="generator op: see rng_fill_i32"),
    "rng_compat": _entry(False, False, None, None, None,
                         reason="generator op: see rng_fill_i32"),
}

_DEFAULT = _entry(False, False, None, None, None,
                  reason="not in the v1 cacheable set (whitelist)")


def classify(op):
    """Classification record of one IR op (never None)."""
    return _ENTRIES.get(str(op), _DEFAULT)


def cacheable(op):
    return classify(op)["cacheable"]


def heavy(op):
    return classify(op)["heavy"]


def contract(op):
    return classify(op)["contract"]


def registry():
    """Sorted copy of the whole classification, for diagnostics."""
    return {op: dict(rec) for op, rec in sorted(_ENTRIES.items())}


def version_info():
    return {
        "registry_version": REGISTRY_VERSION,
        "contract_family": CONTRACT_FAMILY,
        "ops": len(_ENTRIES),
        "cacheable": sorted(op for op, r in _ENTRIES.items() if r["cacheable"]),
        "excluded": sorted(op for op, r in _ENTRIES.items()
                           if not r["cacheable"]),
    }
