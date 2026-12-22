# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""Workload-aware storage profiles: five designs of ONE NFS v1 file.

A storage profile is a set of knobs the existing NFS v1 writer already
accepts (fast/compact, codec list, page and block sizes, sort key, dictionary
code type, offset width) -- never a new file format. When the workload is
unknown no profile is declared optimal: all five are returned with their
trade-offs, because the honest answer is a decision the caller must make
with their workload.

The workload record is the one the task names: column access frequency,
typical filter predicates, groupings, join keys, time ranges, rolling/EWM
workloads, set sizes, backend and memory budget.
"""

PROFILE_VERSION = "storage-profile-v1"

#: The five designs. ``knobs`` are exactly what NFS v1 / the IngestPlan accept.
PROFILES = {
    "fast-ingest": {
        "knobs": {"nfs_profile": "fast", "codecs": [], "page_bytes": 1 << 20,
                  "page_rows": None, "block_rows": None, "sort_key": [],
                  "dictionary_code_type": "int32", "offset_width": 4},
        "why": "write once, read rarely: no encoding pass, no codec, pages are "
               "memory-mappable and zero-copy on little-endian hosts",
        "tradeoffs": ["largest files (no compression)",
                      "slowest cold scans (no codec)",
                      "fastest ingest, lowest ingest CPU"],
        "best_for": ["one-shot conversion", "archival of raw prepared data",
                     "GPU-bound pipelines where ingest is on the critical "
                     "path"],
    },
    "compact-storage": {
        "knobs": {"nfs_profile": "compact", "codecs": ["zstd"],
                  "page_bytes": 1 << 20, "page_rows": None,
                  "block_rows": None, "sort_key": [],
                  "dictionary_code_type": "int32", "offset_width": 4},
        "why": "storage and transfer bound: per-page encoding plus measured "
               "compression",
        "tradeoffs": ["slowest ingest (encode + compress)",
                      "smallest files",
                      "extra CPU on every read (decompress)"],
        "best_for": ["cold data", "shipping datasets", "disk-bound scans"],
    },
    "repeated-analytics": {
        "knobs": {"nfs_profile": "compact", "codecs": ["zstd"],
                  "page_bytes": 1 << 20, "page_rows": None,
                  "block_rows": 131072, "sort_key": ["<filter columns>"],
                  "dictionary_code_type": "int32", "offset_width": 4},
        "why": "many queries over the same data: cluster rows by the filter "
               "columns, keep blocks small enough for selective reads, keep "
               "pages compressed",
        "tradeoffs": ["one sort at ingest",
                      "slightly slower writes",
                      "best selective-read behaviour"],
        "best_for": ["dashboards", "repeated filter+groupby", "interactive "
                     "exploration"],
    },
    "time-series": {
        "knobs": {"nfs_profile": "compact", "codecs": ["zstd"],
                  "page_bytes": 1 << 20, "page_rows": None,
                  "block_rows": 65536, "sort_key": ["<time index>"],
                  "dictionary_code_type": "int32", "offset_width": 4},
        "why": "time-range filters and rolling/EWM windows: sort by time, "
               "one block per time chunk, delta-friendly monotonic columns",
        "tradeoffs": ["writes in time order required (or one sort)",
                      "blocks align to time chunks, not to entities"],
        "best_for": ["time range scans", "rolling windows", "append-only "
                     "series"],
    },
    "mixed": {
        "knobs": {"nfs_profile": "compact", "codecs": ["zstd"],
                  "page_bytes": 1 << 20, "page_rows": None,
                  "block_rows": 262144, "sort_key": [],
                  "dictionary_code_type": "int32", "offset_width": 4},
        "why": "both ingest and repeated reads matter: compression on, no "
               "sort, medium blocks",
        "tradeoffs": ["no workload-specific clustering",
                      "balanced write/read cost"],
        "best_for": ["unknown future access", "general purpose preparation"],
    },
}

#: Workload traits and the profiles they favour (weight per trait).
_TRAIT_WEIGHTS = {
    "ingest_once": {"fast-ingest": 2, "mixed": 1},
    "read_rarely": {"fast-ingest": 2, "compact-storage": 1},
    "storage_bound": {"compact-storage": 3},
    "many_queries": {"repeated-analytics": 3, "mixed": 1},
    "selective_filters": {"repeated-analytics": 3},
    "groupby": {"repeated-analytics": 2},
    "joins": {"repeated-analytics": 1, "mixed": 1},
    "time_range": {"time-series": 3},
    "rolling": {"time-series": 3},
    "append": {"time-series": 2},
    "gpu_backend": {"fast-ingest": 1},
    "tight_memory": {"compact-storage": 1},
}


def workload_traits(workload):
    """Named traits from a workload record (absent fields are simply absent)."""
    w = workload or {}
    traits = []
    if w.get("mode") in ("prepare", "ingest", "one-shot") or \
            w.get("ingest_only"):
        traits.append("ingest_once")
    if w.get("read_frequency") in ("rare", "once") or w.get("ingest_only"):
        traits.append("read_rarely")
    if w.get("storage_bound") or w.get("cold"):
        traits.append("storage_bound")
    q = w.get("query_count")
    if isinstance(q, int) and q >= 10 or w.get("repeated"):
        traits.append("many_queries")
    if w.get("predicates") or w.get("filters"):
        traits.append("selective_filters")
    if w.get("groupby"):
        traits.append("groupby")
    if w.get("join_keys") or w.get("joins"):
        traits.append("joins")
    if w.get("time_range") or w.get("time_filter"):
        traits.append("time_range")
    if w.get("rolling") or w.get("ewm"):
        traits.append("rolling")
    if w.get("append"):
        traits.append("append")
    if w.get("backend") == "gpu":
        traits.append("gpu_backend")
    if w.get("memory_budget_bytes") is not None:
        traits.append("tight_memory")
    return traits


def storage_profiles():
    """The full catalogue with trade-offs (no decision made)."""
    return {"profile_version": PROFILE_VERSION, "format": "nfs-v1",
            "profiles": {k: dict(v) for k, v in PROFILES.items()},
            "note": "five profiles of ONE NFS v1, not competing formats"}


def choose_storage_profile(workload=None):
    """Score the profiles for a workload; with no workload, offer all."""
    traits = workload_traits(workload)
    scores = {name: 0 for name in PROFILES}
    for t in traits:
        for name, w in _TRAIT_WEIGHTS.get(t, {}).items():
            scores[name] += w
    ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
    if not traits:
        return {
            "chosen": None,
            "why": "workload unknown: no universal optimum is declared; "
                   "choose from the trade-offs below",
            "traits": [],
            "scores": ranked,
            "profiles": storage_profiles(),
            "decision": "unknown",
        }
    top, second = ranked[0], ranked[1] if len(ranked) > 1 else (None, 0)
    tie = second[1] == top[1]
    chosen = None if tie else top[0]
    return {
        "chosen": chosen,
        "why": (f"trait {traits} scores {top[0]} at {top[1]}"
                if not tie else
                f"{top[0]} and {second[0]} tie at {top[1]}: no single winner"),
        "traits": traits,
        "scores": ranked,
        "profiles": storage_profiles(),
        "decision": "chosen" if chosen else "ambiguous",
        "note": "a profile is a starting point for the empirical trial, "
                "not a measured optimum",
    }


def profile_knobs(name):
    try:
        return dict(PROFILES[name]["knobs"])
    except KeyError:
        raise ValueError(
            f"storage profile {name!r} is unknown. Fix: use one of "
            f"{sorted(PROFILES)}") from None


__all__ = ["PROFILE_VERSION", "PROFILES", "storage_profiles",
           "choose_storage_profile", "workload_traits", "profile_knobs"]
