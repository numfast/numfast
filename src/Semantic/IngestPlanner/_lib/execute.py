# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""Execute a validated Ingest Plan: write NFS v1 and prove the round trip.

The executor only uses knobs the existing NFS v1 writer and the numfast
restore path already honour (profile, codecs, page/block sizes, offset width,
dictionary code type). Advisory numeric transforms are NOT applied -- the
restore path does not invert them, so applying one would silently change the
value ``nf.open`` returns.

Same input schema + same plan = same logical content: after writing, the
file is read back and every column is compared element-wise (values,
validity, dictionary body). A mismatch is a hard error, not a warning.
"""

import numpy as np

from . import context
from .validate import validate_ingest_plan


def _same_values(a, b):
    a = np.asarray(a)
    b = np.asarray(b)
    if a.shape != b.shape:
        return False
    if a.dtype == object or b.dtype == object or a.dtype.kind in "OU" \
            or b.dtype.kind in "OU":
        return bool(np.array_equal(a.astype(str), b.astype(str)))
    if a.dtype.kind == "f" or b.dtype.kind == "f":
        return bool(np.array_equal(a.astype(np.float64),
                                   b.astype(np.float64), equal_nan=True))
    return bool(np.array_equal(a, b))


def _canon_validity(v):
    """All-True is the same thing as no validity sidecar (NFS drops it)."""
    if v is None:
        return None
    v = np.asarray(v, dtype=bool)
    return None if bool(v.all()) else v


def _dict_equal(src, got):
    """Dictionary body equality (same rule as the trials' round trip)."""
    if isinstance(src, dict):
        src = src.get("values", src)
    if src is None:
        return True
    if got is None:
        return False
    if hasattr(src, "utf8_data"):
        if "data" not in got or "offsets" not in got:
            return False
        return bytes(src.utf8_data) == bytes(got["data"]) and np.array_equal(
            np.asarray(src.offsets), np.asarray(got["offsets"]))
    if "values" in got:
        return [str(x) for x in src] == [str(x) for x in got["values"]]
    if "data" in got and "offsets" in got:
        offs = np.asarray(got["offsets"])
        data = bytes(got["data"])
        vals = [data[int(offs[i]):int(offs[i + 1])].decode("utf-8")
                for i in range(int(got.get("d", len(offs) - 1)))]
        return [str(x) for x in src] == vals
    return False


def _compare(src_cols, got):
    got_cols = got.get("columns") or {}
    bad = []
    for c in src_cols:
        g = got_cols.get(c["name"])
        if g is None:
            bad.append({"column": c["name"], "why": "missing on read-back"})
            continue
        sv = _canon_validity(c.get("validity"))
        gv = _canon_validity(g.get("validity"))
        if (sv is None) != (gv is None) or (
                sv is not None and not np.array_equal(sv, gv)):
            bad.append({"column": c["name"], "why": "validity mismatch"})
            continue
        if c.get("logical") == "null" or g.get("values") is None:
            # A null column has no value buffer: the validity mask (every row
            # invalid) is its whole content.
            continue
        # Invalid slots carry no value (the file stores canonical zero):
        # compare the valid slots only.
        a_vals = np.asarray(c["values"])
        b_vals = np.asarray(g.get("values"))
        if sv is not None:
            a_vals, b_vals = a_vals[sv], b_vals[sv]
        if not _same_values(a_vals, b_vals):
            bad.append({"column": c["name"], "why": "value mismatch"})
            continue
        # Design 10.2: the dictionary is part of the logical content.
        if c.get("logical") == "text" and c.get("dictionary") is not None \
                and not _dict_equal(c["dictionary"], g.get("dictionary")):
            bad.append({"column": c["name"], "why": "dictionary mismatch"})
    return bad


def _applied_encodings(handle, columns):
    """Per-column page encodings actually present in the written file.

    The writer chooses per-page encodings (plain / bitmap / offsets /
    dictionary / rle / constant / delta / shuffled / null); the plan's
    per-field encoding is a request. This reads the file's own page metadata
    so the result can say what was applied instead of what was asked.
    """
    pages = getattr(handle, "pages", None) or []
    by_col = {c["name"]: {"value_pages": [], "dictionary": False,
                         "validity_pages": 0, "encodings": []}
              for c in columns}
    names = [c["name"] for c in columns]
    for p in pages:
        ci = p.get("column")
        if ci is None or not (0 <= int(ci) < len(names)):
            continue
        name = names[int(ci)]
        role = p.get("role")
        enc = p.get("encoding")
        rec = by_col[name]
        if role == "dictionary_offsets" or role == "dictionary_data":
            rec["dictionary"] = True
        elif role == "validity":
            rec["validity_pages"] += 1
        elif role in ("data", "offsets"):
            # A TEXT utf8 column is an offsets layout: its offsets page has
            # encoding 'plain' but the column-level encoding is 'offsets'.
            enc = "offsets" if role == "offsets" else p.get("encoding")
            rec["value_pages"].append({"role": role, "encoding": enc,
                                       "page_encoding": p.get("encoding"),
                                       "physical": p.get("physical"),
                                       "count": p.get("count"),
                                       "stored_bytes": p.get("stored_bytes"),
                                       "codec": p.get("codec")})
            if enc not in rec["encodings"]:
                rec["encodings"].append(enc)
    for name, rec in by_col.items():
        if rec["dictionary"]:
            rec["encodings"] = ["dictionary"] + [e for e in rec["encodings"]
                                                if e != "dictionary"]
    return by_col


def execute_ingest_plan(records, plan, path, *, sort=True, metadata=None):
    """Write the plan's NFS v1 file at ``path`` and verify it.

    Returns {"path", "rows", "columns", "bytes", "profile", "sort_key",
    "verification": {"exact", "mismatches"}, "plan_digest",
    "encoding_application"}.
    """
    a = context.kernel().alias
    info = a["nfs_snapshot_codec_info"]()
    available = sorted(k for k, v in (info.get("available") or {}).items()
                       if v)
    val = validate_ingest_plan(plan, available_codecs=available)
    if not val["valid"]:
        raise ValueError(
            "ingest plan is invalid: " + "; ".join(
                f"{e['check']}: {e['why']}" for e in val["errors"]))
    cols, nrows, _meta = a["profile_normalize"](records)
    if isinstance(metadata, dict) and isinstance(
            metadata.get("s26_provenance"), dict):
        # the executor owns the row count: the provenance says how many rows
        # were really written, not how many the caller expected
        metadata = dict(metadata, s26_provenance=dict(
            metadata["s26_provenance"], rows=int(nrows)))
    fields = {f["source_column"]: f for f in plan["fields"]}
    missing = [c["name"] for c in cols if c["name"] not in fields]
    if missing:
        raise ValueError(
            f"ingest plan does not cover column(s) {missing}. Fix: build the "
            "plan from this source's profile.")
    sp = plan.get("storage_profile") or {}
    knobs = sp.get("knobs") or {}
    # The plan's chunk record is the contract: execution passes exactly it
    # (page_rows included), never a different set of knobs.
    chunk = {}
    for f in plan["fields"]:
        ch = f.get("chunk") or {}
        if chunk and ch != chunk:
            raise ValueError(
                "ingest plan fields disagree on the chunk record: "
                f"{chunk} vs {ch}. Fix: rebuild the plan from one profile.")
        chunk = ch
    sort_key = list(sp.get("sort_key") or []) if sort else []
    order = None
    if sort_key:
        by = {c["name"]: c for c in cols}
        for k in sort_key:
            if k not in by:
                raise ValueError(
                    f"ingest plan sort key {k!r} is not a source column. "
                    f"Fix: choose from {[c['name'] for c in cols]}.")
        keys = tuple(reversed([by[k]["values"] for k in sort_key]))
        order = np.lexsort(keys)
        cols = [dict(c, values=c["values"][order],
                     validity=(c["validity"][order] if c["validity"]
                               is not None else None)) for c in cols]
    recs = []
    for c in cols:
        f = fields[c["name"]]
        rec = {"name": c["name"], "logical": f["logical_type"],
               "physical": f["physical_type"], "values": c["values"],
               "validity": c["validity"]}
        lg, ph = f["logical_type"], f["physical_type"]
        if lg == "text" and ph == "dictionary":
            d = c.get("dictionary")
            if d is None:
                raise ValueError(
                    f"ingest plan says dictionary for '{c['name']}' but the "
                    "source has no dictionary values.")
            rec["dictionary"] = {"values": d}
            rec["code_type"] = (f.get("dictionary") or {}).get(
                "code_type", "int32")
            rec["value_type"] = "utf8"
        elif lg in ("text", "binary") and ph != "dictionary":
            rec["offset_width"] = int(f.get("offsets_width") or 4)
        elif lg == "timestamp":
            rec["unit"] = "us"
        recs.append(rec)
    # The codecs the plan actually assigned to fields -- never the profile's
    # raw wish list (a codec unavailable in this process was already dropped
    # and recorded as codec_fallback by the plan).
    codecs = sorted({f.get("compression") for f in plan["fields"]
                     if f.get("compression") not in (None, "none")})
    stats = a["nfs_snapshot_write"](
        str(path), "table", recs, profile=knobs.get("nfs_profile") or "fast",
        codecs=codecs or None,
        page_bytes=chunk.get("page_bytes") or knobs.get("page_bytes"),
        page_rows=chunk.get("page_rows"),
        block_rows=chunk.get("block_rows") or knobs.get("block_rows"),
        metadata=metadata)
    handle = a["nfs_snapshot_open"](str(path))
    try:
        got = a["nfs_snapshot_read"](handle)
        finfo = a["nfs_snapshot_info"](handle)
        applied = _applied_encodings(handle, cols)
    finally:
        a["nfs_snapshot_close"](handle)
    bad = _compare(cols, got)
    if bad:
        raise RuntimeError(
            "ingest plan round trip is not exact: " + "; ".join(
                f"{b['column']}: {b['why']}" for b in bad))
    encoding_application = []
    for f in plan["fields"]:
        name = f["source_column"]
        rec = applied.get(name) or {}
        got_enc = list(rec.get("encodings") or [])
        requested = f.get("encoding")
        supported = requested in got_enc
        encoding_application.append({
            "column": name,
            "recommended_encoding": (f.get("provenance") or {}).get(
                "encoding_advice_chosen"),
            "requested_encoding": requested,
            "plan_encoding": requested,
            "applied_encoding": got_enc,
            "writer_supported": supported,
            "fallback_reason": None if supported else (
                f"the NFS v1 writer applied {got_enc} for this column; "
                f"{requested!r} was a plan request, not a writer command"),
            "value_pages": len(rec.get("value_pages") or []),
            "dictionary_section": bool(rec.get("dictionary")),
            "verified_by": "page metadata read back from the written file",
        })
    return {
        "path": str(path),
        "rows": int(nrows),
        "columns": [c["name"] for c in cols],
        "bytes": int(finfo["file_bytes"]),
        "profile": finfo["profile"],
        "blocks": int(finfo["block_count"]),
        "pages": int(finfo["page_count"]),
        "sort_key": sort_key,
        "sorted": bool(sort_key),
        "chunk": dict(chunk),
        "verification": {"exact": True, "mismatches": [],
                         "compared": ["values", "validity", "dictionary"],
                         "row_order": "sorted by the plan's sort key"
                         if sort_key else "source order preserved"},
        "encoding_application": encoding_application,
        "encoding_application_all_applied": all(
            e["writer_supported"] for e in encoding_application),
        "metadata_written": bool(metadata),
        "plan_digest": plan.get("digest"),
        "writer_stats": stats if isinstance(stats, dict) else None,
    }


__all__ = ["execute_ingest_plan"]
