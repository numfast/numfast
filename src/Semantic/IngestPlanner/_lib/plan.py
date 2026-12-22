# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""The Ingest Plan: one machine-readable record per field, validated before use.

The plan is the contract between the analysis (profile + advisors) and the
write. It records, per field: the source column, the logical and physical
types, the encoding and compression, the NULL strategy, dictionary and
offset parameters, chunk/partition parameters, the transforms (advisory,
never silently applied), the provenance of every estimate with its
confidence, and the expected disk and memory use.

Two invariants make it a plan and not a wish:

* every field name exists in the profile it was built from (validate.py);
* the same input schema plus the same plan reproduce the same logical
  content -- enforced by executing and comparing the round trip
  (execute.py), and by a canonical digest over the deterministic plan body.

Encodings are per page in NFS v1; the plan's per-field encoding is the
declared default the writer is expected to reproduce, and the trial is what
measures the real file.
"""

import hashlib
import json

from . import context
from . import workload_bridge

PLAN_VERSION = "ingest-plan-v1"

#: NFS v1 logical -> allowed physical types (mirrored from the format
#: registry; the writer is the final authority and refuses by name).
LOGICAL_PHYSICAL = {
    "int8": ["int8"], "int16": ["int16"], "int32": ["int32"],
    "int64": ["int64"], "uint8": ["uint8"], "uint16": ["uint16"],
    "uint32": ["uint32"], "uint64": ["uint64"], "float16": ["float16"],
    "float32": ["float32"], "float64": ["float64"], "bool": ["bool"],
    "text": ["dictionary", "utf8"], "binary": ["binary"],
    "timestamp": ["int64"], "date32": ["int32"], "time64": ["int64"],
    "tensor": ["int8", "int16", "int32", "int64", "uint8", "uint16",
               "uint32", "uint64", "float16", "float32", "float64"],
    "null": ["null"],
}

#: NFS v1 page encodings.
ENCODINGS = ("plain", "bitmap", "offsets", "dictionary", "rle", "constant",
             "delta", "null", "shuffled")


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
    return None if s is None else s.get("confidence")


def digest(plan):
    """Canonical SHA-256 of the deterministic plan body."""
    body = {k: v for k, v in plan.items()
            if k not in ("digest", "timing", "validation")}
    raw = json.dumps(body, sort_keys=True, separators=(",", ":"),
                     allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


#: Encodings the executor can really produce through the NFS v1 writer.
APPLICABLE_ENCODINGS = ("plain", "bitmap", "offsets", "dictionary", "rle",
                        "constant", "delta", "null", "shuffled")


def _written_encoding(enc_col, planned):
    cands = (enc_col or {}).get("candidates") or []
    for c in cands:
        if c.get("encoding") == planned:
            return c
    for c in cands:
        if c.get("encoding") == "plain":
            return c
    return {"estimated_bytes": (enc_col or {}).get("chosen_bytes") or 0}


def _trial_codec_ratio(trials, codecs):
    """(encoded/raw ratio, basis) measured by a trial for the assigned codec.

    The trials measure whole-file variants, so this is a file-level ratio:
    it prices the compression the plan assigns without inventing a
    per-column measurement that was never taken.
    """
    if not codecs:
        return None, "no codec assigned"
    wanted = set(codecs)
    best = None
    for t in (trials or {}).get("trials") or []:
        tk = set((t.get("knobs") or {}).get("codecs") or [])
        raw = t.get("raw_sample_bytes")
        enc = t.get("encoded_bytes")
        if tk == wanted and raw and enc:
            r = float(enc) / float(raw)
            if best is None or r < best[0]:
                best = (r, t.get("variant"))
    if best is None:
        return None, (f"no trial measured the assigned codec(s) "
                      f"{sorted(wanted)}")
    return best[0], (f"codec ratio {best[0]:.4f} measured by trial "
                     f"'{best[1]}'")


def _field(cp, enc_col, schema_col, *, chunk, profile_exact, rows,
           codec=None, codec_ratio=None, codec_basis=None):
    name = cp.get("name")
    lg = cp.get("logical")
    seen = int(cp.get("rows") or 0)
    nulls = int(cp.get("null_count") or 0)
    # An all-NULL column is planned as null only when the evidence covers
    # all rows: a sample of only NULLs cannot prove the population is NULL.
    null_exact = profile_exact or _acc(cp, "null_count") == "exact"
    all_null = bool(rows) and seen > 0 and nulls >= seen and null_exact
    phys_hint = cp.get("physical_hint") or (LOGICAL_PHYSICAL.get(lg) or [lg])[0]
    chosen = (enc_col or {}).get("chosen") or "plain"
    if all_null:
        # Every value is NULL: the writer emits the null encoding, so the
        # plan says null/null/null instead of pretending a data encoding.
        logical, phys, encoding = "null", "null", "null"
    else:
        logical, phys = lg, phys_hint
        if lg == "text" and phys_hint == "dictionary":
            encoding = "dictionary"
        elif lg == "text":
            encoding = "offsets"
        elif lg == "bool":
            encoding = "bitmap"
        elif chosen in ("constant", "rle", "delta", "shuffled"):
            encoding = chosen
        else:
            encoding = "plain"
    text = (_val(cp, "text") or {})
    dict_bytes = int(text.get("dictionary_bytes") or 0)
    d = int(cp.get("dictionary") or text.get("dictionary_size") or 0)
    dictionary = None
    offset_width = 4
    if encoding == "dictionary":
        dictionary = {"d": d, "code_type": "int32" if d < (1 << 31)
                      else "int64",
                      "offset_width": 4 if dict_bytes <= 2 ** 31 - 1 else 8,
                      "dictionary_bytes": dict_bytes}
        offset_width = dictionary["offset_width"]
    elif lg in ("text", "binary"):
        offset_width = 4 if int(text.get("total_value_bytes") or 0) \
            <= 2 ** 31 - 1 else 8
    role = (schema_col or {}).get("role")
    # The expected size must belong to the encoding that will actually be
    # written: an advisory-only candidate (e.g. frame-of-reference, which
    # needs an offset transform the restore path does not invert) is never
    # used to price the plan.
    if encoding == "null":
        written = {"estimated_bytes": int((rows + 7) // 8)}
    else:
        written = _written_encoding(enc_col, encoding)
    compression = codec if (codec and encoding not in ("null", "constant")) \
        else None
    expected_disk = int(written.get("estimated_bytes") or 0)
    expected_codec = None
    if compression:
        if codec_ratio is not None:
            expected_codec = int(round(expected_disk * float(codec_ratio)))
            disk_basis = f"uncompressed estimate x {codec_basis}"
        else:
            disk_basis = f"uncompressed: {codec_basis}"
    else:
        disk_basis = "uncompressed (no codec assigned to this encoding)"
    cand = None
    for c in (enc_col or {}).get("candidates") or []:
        if c.get("encoding") == encoding:
            cand = c
            break
    if cand is not None:
        basis = cand.get("basis") or {}
        basis_text = str(cand.get("why") or "")
        basis_acc = basis.get("accuracy") if isinstance(basis, dict) else None
        basis_alg = basis.get("algorithm") if isinstance(basis, dict) else None
    else:
        basis_text = ("every value is NULL: the writer uses the null "
                      "encoding" if encoding == "null" else
                      "no encoding candidate matched the written encoding")
        basis_acc = basis_alg = None
    advised = (enc_col or {}).get("chosen")
    if advised and advised != encoding:
        basis_text = (f"{basis_text}; the encoding advice's smallest "
                      f"candidate was {advised!r}, the plan writes "
                      f"{encoding!r} because that is what the writer can "
                      "produce for this type")
    return {
        "source_column": name,
        "logical_type": logical,
        "physical_type": phys,
        "encoding": encoding,
        "compression": compression,
        "compression_basis": codec_basis if compression else None,
        "null_strategy": "validity-bitmap" if nulls else "none",
        "null_count": nulls,
        "dictionary": dictionary,
        "offsets_width": int(offset_width),
        "chunk": dict(chunk),
        "transforms": [],
        "role": role,
        "provenance": {
            "stat_source": "data-profile",
            "accuracy": "exact" if profile_exact else "sampled",
            "confidence": round(min(
                [x for x in (_conf(cp, "distinct_count"),
                             _conf(cp, "text"), _conf(cp, "repetition"))
                 if x is not None] or [0.3]), 4),
            "encoding_basis": basis_text,
            "encoding_basis_accuracy": basis_acc,
            "encoding_basis_algorithm": basis_alg,
            "encoding_advice_chosen": advised,
            "dictionary_bytes": dict_bytes,
        },
        "expected_disk_bytes": expected_disk,
        "expected_disk_codec_bytes": expected_codec,
        "expected_disk_basis": disk_basis,
        "expected_memory_bytes": int(
            ((cp.get("storage") or {}).get("raw_bytes") or 0)
            + ((cp.get("storage") or {}).get("dictionary_bytes_est") or 0)
            + ((cp.get("storage") or {}).get("validity_bytes") or 0)),
    }


def build_ingest_plan(profile, *, schema_advice=None, encoding_advice=None,
                      numeric_advice=None, workload=None,
                      storage_profile=None, trials=None, tolerance=None):
    """Assemble the Ingest Plan from a profile and the three advisors."""
    rows = int(profile.get("row_count") or 0)
    mem = profile.get("memory") or {}
    exact = profile.get("exactness") == "exact"
    # Storage profile decision first: the chunk record must be what
    # execution will actually hand the writer (profile knobs win over the
    # memory-mode defaults, never the other way round).
    if storage_profile is None:
        wl = workload_bridge.choose(workload)
        name = wl.get("chosen") or "mixed"
        decision_kind = "measured-workload" if wl.get("chosen") else (
            "default-with-alternatives")
        why = (wl.get("why") if wl.get("chosen") else
               "workload unknown: 'mixed' is a neutral default, not an "
               "optimum; every alternative is listed")
    else:
        name = storage_profile
        wl = {"chosen": name, "profiles": workload_bridge.catalogue()}
        decision_kind = "explicit"
        why = f"caller chose {name}"
    knobs = dict(workload_bridge.knobs(name))
    chunk = {
        "block_rows": int(knobs.get("block_rows")
                          or mem.get("block_rows") or 0) or None,
        "page_rows": int(knobs.get("page_rows")
                         or mem.get("page_rows") or 0) or None,
        "page_bytes": int(knobs.get("page_bytes")
                          or mem.get("page_bytes") or 1 << 20),
    }
    requested_codecs = list(knobs.get("codecs") or [])
    codecs = requested_codecs
    codec_fallback = None
    if requested_codecs and context.has_kernel():
        info = context.kernel().alias["nfs_snapshot_codec_info"]()
        avail = info.get("available") or {}
        codecs = [c for c in requested_codecs if avail.get(c)]
        if codecs != requested_codecs:
            codec_fallback = {
                "requested": requested_codecs,
                "available_in_process": sorted(k for k, v in avail.items()
                                               if v),
                "used": codecs,
                "why": "a codec the writer cannot use is never planned"}
    codec_ratio, codec_basis = _trial_codec_ratio(trials, codecs)
    enc_by_col = {c["column"]: c for c in
                  (encoding_advice or {}).get("columns") or []}
    schema_by_col = {c["name"]: c for c in
                     (schema_advice or {}).get("columns") or []}
    fields = [_field(cp, enc_by_col.get(cp.get("name")),
                     schema_by_col.get(cp.get("name")), chunk=chunk,
                     profile_exact=exact, rows=rows,
                     codec=(codecs[0] if codecs else None),
                     codec_ratio=codec_ratio, codec_basis=codec_basis)
              for cp in profile.get("columns") or []]
    # Sort key: only a column the schema advisor indexed as time/identifier
    # and only when the profile's workload knobs ask for it.
    sort_key = []
    if knobs.get("sort_key"):
        wanted = knobs["sort_key"]
        indexes = {i["column"]: i for i in
                   (schema_advice or {}).get("indexes") or []}
        for w in wanted:
            if w.startswith("<") and w.endswith(">"):
                fam = w[1:-1]
                if fam == "time index":
                    sort_key = [n for n, i in indexes.items()
                                if i["kind"] == "sort"
                                and "time" in (i.get("why") or "")]
                elif fam == "filter columns":
                    # Predicate columns first (that is what filters touch),
                    # then the other categories; identifiers cluster nothing.
                    preds = []
                    for pred in (workload or {}).get("predicates") or []:
                        if isinstance(pred, str):
                            nm = pred.split()[0]
                            if nm in indexes:
                                preds.append(nm)
                    rest = [n for n, i in indexes.items()
                            if i["kind"] == "sort-or-hash"
                            and n not in preds]
                    sort_key = (preds + rest)[:2]
            elif w in indexes:
                sort_key.append(w)
    transforms = []
    for c in (numeric_advice or {}).get("columns") or []:
        for t in c.get("transforms") or []:
            transforms.append({"column": c["column"],
                               "transform": t["transform"],
                               "status": t["status"],
                               "reversible": t["reversible"],
                               "applied": False,
                               "why": t["why_not_applied"]})
    by_col = {}
    for t in transforms:
        by_col.setdefault(t["column"], []).append(t)
    for f in fields:
        f["transforms"] = by_col.get(f["source_column"], [])
    expected_disk = int(sum(f["expected_disk_bytes"] for f in fields))
    expected_mem = int(sum(f["expected_memory_bytes"] for f in fields))
    compressed = [f for f in fields if f["compression"]]
    expected_disk_codec = None
    if compressed and all(f["expected_disk_codec_bytes"] is not None
                          for f in compressed):
        expected_disk_codec = int(sum(
            f["expected_disk_codec_bytes"] if f["compression"]
            else f["expected_disk_bytes"] for f in fields))
    # Which trial variant prices which storage profile (a trial writes NFS
    # variants, a profile is a design: the mapping is explicit, never a
    # name guess).
    trial_for_profile = {
        "fast-ingest": ("fast", "fast-blocks"),
        "compact-storage": ("compact-zstd", "compact-zlib", "compact-lz4"),
        "repeated-analytics": ("compact-zstd-small-pages", "compact-zstd"),
        "time-series": ("compact-zstd",),
        "mixed": ("compact-zstd",),
    }
    alternatives = []
    measured_by_variant = {t["variant"]: t for t in (trials or {}).get(
        "trials") or []}
    for pname, p in sorted(workload_bridge.catalogue().items()):
        measured = None
        measured_variant = None
        for vname in trial_for_profile.get(pname, ()):
            if vname in measured_by_variant:
                measured = measured_by_variant[vname]["encoded_bytes"]
                measured_variant = vname
                break
        alternatives.append({
            "profile": pname,
            "why": p["why"],
            "tradeoffs": p["tradeoffs"],
            "measured_bytes": measured,
            "measured_variant": measured_variant,
            "measured": measured is not None,
        })
    plan = {
        "plan_version": PLAN_VERSION,
        "profile_ref": {
            "profile_version": profile.get("profile_version"),
            "mode": profile.get("mode"),
            "exactness": profile.get("exactness"),
            "rows_profiled": profile.get("rows_profiled"),
            "row_count": rows,
            "source": profile.get("source"),
        },
        "workload": workload,
        "memory_mode": {
            "mode": mem.get("mode"),
            "why": mem.get("why"),
            "resident_bytes": mem.get("resident_bytes"),
            "resident_basis": mem.get("estimate_basis"),
            "budget_bytes": mem.get("budget_bytes"),
        },
        "storage_profile": {"name": name, "knobs": knobs,
                            "sort_key": list(sort_key),
                            "codec_fallback": codec_fallback,
                            "codec_rule": "the codec is offered to the "
                                          "writer; a page keeps it only "
                                          "when it saves >= 64 bytes and "
                                          "2%",
                            "decision": decision_kind, "why": why},
        "fields": fields,
        "totals": {
            "fields": len(fields),
            "expected_disk_bytes": expected_disk,
            "expected_disk_basis": "uncompressed encoding estimates (the "
                                   "codec is not priced per column)",
            "expected_disk_codec_bytes": expected_disk_codec,
            "expected_disk_codec_basis": (codec_basis
                                          if expected_disk_codec is not None
                                          else None),
            "expected_memory_bytes": expected_mem,
            "raw_bytes_est": int((encoding_advice or {}).get(
                "totals", {}).get("raw_bytes_est") or 0),
            "ratio": round(
                int((encoding_advice or {}).get("totals", {}).get(
                    "raw_bytes_est") or 0) / expected_disk, 4)
            if expected_disk else None,
            "ratio_with_codec": round(
                int((encoding_advice or {}).get("totals", {}).get(
                    "raw_bytes_est") or 0) / expected_disk_codec, 4)
            if expected_disk_codec else None,
        },
        "tolerance": tolerance,
        "alternatives": alternatives,
        "decision": {
            "chosen": name, "kind": decision_kind, "why": why,
            "measured_best": dict((trials or {}).get("best") or {}),
            "note": ("the chosen profile is not claimed to be the measured "
                     "optimum: the trials' best is recorded next to it and "
                     "the alternatives keep their measured sizes")
                    if trials else "no trials were run: no measured optimum",
        },
    }
    plan["digest"] = digest(plan)
    return plan


__all__ = ["PLAN_VERSION", "LOGICAL_PHYSICAL", "ENCODINGS", "digest",
           "build_ingest_plan"]
