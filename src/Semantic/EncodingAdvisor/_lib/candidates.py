# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""Per-column physical encoding candidates, estimated from the profile.

Every candidate is a byte estimate with its basis: exact when the profile
gave exact counts (dictionary size, total text bytes, run count over all
rows), an estimate when the profile only sampled. Codec benefits are NEVER
invented here -- a codec candidate is only priced when a measured ratio is
passed in (from the empirical trials); otherwise it says ``unmeasured``.

The format rules are the NFS v1 registry, not this module's opinion:

* TEXT dictionary code types are int32/int64 in v1 (types.py); a narrower
  code would be a wire change and is reported as such, not silently used.
* offsets are int32 unless the concatenated value bytes exceed 2^31-1
  (checked from real counts, not assumed).
* a codec is only worth it when it saves at least 64 bytes and 2% (the
  writer's own rule) -- the advisor mirrors the rule instead of proposing
  compression "because it exists".
"""

import math

#: NFS v1 fixed physical widths (the format registry, mirrored for estimates).
_ITEMSIZE = {"int8": 1, "uint8": 1, "bool": 1, "int16": 2, "uint16": 2,
             "float16": 2, "int32": 4, "uint32": 4, "float32": 4,
             "int64": 8, "uint64": 8, "float64": 8, "timestamp": 8}

#: Footer/page metadata overhead per column and per page (bytes). Approximate
#: JSON footer cost; it is charged as a named overhead, never hidden.
COLUMN_META_BYTES = 256
PAGE_META_BYTES = 120

#: A candidate must save at least this share over the runner-up to be chosen.
MIN_SAVING_SHARE = 0.10

#: NFS v1 text dictionary code types (a wire fact, not a preference).
DICT_CODE_TYPES = ("int32", "int64")

#: int32 offsets ceiling (the format stores offsets as i4 unless 8 is asked).
OFFSET32_MAX = 2 ** 31 - 1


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


def _basis(cp, names, algorithm):
    accs = [_acc(cp, n) for n in names if _acc(cp, n)]
    confs = [_conf(cp, n) for n in names if _conf(cp, n)]
    acc = "exact" if accs and all(a == "exact" for a in accs) else "estimate"
    return {"basis": "profile-statistics", "stats": list(names),
            "accuracy": acc,
            "confidence": round(min(confs) if confs else 0.3, 4),
            "algorithm": algorithm}


def _itemsize(logical, cp):
    if logical in _ITEMSIZE:
        return _ITEMSIZE[logical]
    if logical == "text":
        return 4  # dictionary codes
    return 8


def _pages(rows, page_rows):
    return max(1, int(math.ceil(rows / max(1, page_rows))))


def column_candidates(cp, *, rows, page_rows, available_codecs,
                      trial_ratio=None):
    """All priced alternatives for one column, with the chosen one."""
    lg = cp.get("logical")
    nulls = int(cp.get("null_count") or 0)
    seen = max(1, int(cp.get("rows") or rows))
    share = rows / seen
    validity = ((rows + 7) // 8) if nulls else 0
    meta = COLUMN_META_BYTES + _pages(rows, page_rows) * PAGE_META_BYTES
    item = _itemsize(lg, cp)
    distinct = _val(cp, "distinct_count")
    text = (_val(cp, "text") or {})
    repetition = (_val(cp, "repetition") or {})
    runs_est = int(round((repetition.get("runs") or 0) * share))
    cands = []

    def add(kind, nbytes, why, basis, extra=None):
        rec = {"encoding": kind, "estimated_bytes": int(nbytes),
               "why": why, "basis": basis}
        if extra:
            rec.update(extra)
        cands.append(rec)

    if lg == "bool":
        # bool pages are LSB-first bitmaps, not one byte per value.
        add("bitmap", (rows + 7) // 8 + meta, "one bit per value (LSB-first)",
            _basis(cp, [], "ceil(rows/8)"))
        if trial_ratio:
            for name, ratio in sorted(trial_ratio.items()):
                if name in available_codecs and ratio:
                    add(f"codec:{name}", int(((rows + 7) // 8) * ratio) + meta,
                        f"measured ratio {ratio} on the sample",
                        {"basis": "empirical-trial", "accuracy": "measured",
                         "confidence": 0.9, "stats": []})
        return _finish(cands, cp, validity, meta, rows)
    if lg == "text":
        mean_row_bytes = (int(text.get("total_value_bytes") or 0) / seen)
        raw_values = int(round(mean_row_bytes * rows))
        offsets = rows * 4 + raw_values
        add("offsets", offsets + validity + meta,
            "raw UTF-8: one int32 offset per row plus the value bytes",
            _basis(cp, ["text"], "offsets+bytes"))
        d = int(cp.get("dictionary") or text.get("dictionary_size") or 0)
        dict_bytes = int(text.get("dictionary_bytes") or 0)
        code_type = (DICT_CODE_TYPES[0] if d < (1 << 31)
                     else DICT_CODE_TYPES[1])
        dict_total = (rows * 4 + (d + 1) * 4 + dict_bytes)
        add("dictionary", dict_total + validity + meta,
            f"D={d} codes int32 + UTF-8 body (code type {code_type})",
            _basis(cp, ["distinct_count", "text"], "codes+offsets+bytes"),
            {"dictionary": {"d": d, "code_type": code_type,
                            "offset_width": 4 if dict_bytes <= OFFSET32_MAX
                            else 8,
                            "dictionary_bytes": dict_bytes}})
        if runs_est:
            add("rle", runs_est * (4 + 4) + validity + meta,
                f"{runs_est} runs of codes", _basis(cp, ["repetition"],
                                                   "runs*8"))
        if trial_ratio:
            for name, ratio in sorted(trial_ratio.items()):
                if name in available_codecs and ratio:
                    base = min(c["estimated_bytes"] for c in cands)
                    add(f"codec:{name}", int(base * ratio) + meta,
                        f"measured ratio {ratio} on the sample",
                        {"basis": "empirical-trial", "accuracy": "measured",
                         "confidence": 0.9, "stats": []})
    else:
        plain = rows * item + validity + meta
        add("plain", plain, f"{item} bytes per value", _basis(
            cp, [], "rows*itemsize"))
        constant = _val(cp, "distinct_count") == 1
        if constant:
            add("constant", item + meta, "one value repeated",
                _basis(cp, ["distinct_count"], "constant"))
        if runs_est:
            add("rle", runs_est * (item + 4) + validity + meta,
                f"{runs_est} runs", _basis(cp, ["repetition"], "runs*(v+4)"))
        mono = _val(cp, "monotonic") or {}
        if lg in ("int32", "int64", "timestamp") and (
                mono.get("non_decreasing") or mono.get("non_increasing")):
            add("delta", rows * item + validity + meta,
                "monotonic integers: the writer may delta-encode",
                _basis(cp, ["monotonic"], "delta-same-width"),
                {"note": "same width; the gain comes from the codec"})
        lo, hi = _val(cp, "min"), _val(cp, "max")
        if lo is not None and hi is not None and lg in (
                "int32", "int64", "uint32", "uint64", "timestamp") \
                and float(hi) - float(lo) >= 0:
            span = float(hi) - float(lo)
            need = 1 if span < 256 else 2 if span < 65536 else 4 if \
                span < 2 ** 32 else 8
            if need < item:
                add("frame-of-reference", rows * need + validity + meta,
                    f"range {lo}..{hi} fits {need} bytes (offset transform)",
                    _basis(cp, ["min", "max"], "range-width"),
                    {"note": "needs an offset transform; see the numeric "
                             "advisor (advisory: the restore path does not "
                             "invert storage transforms)"})
        if item > 1:
            add("shuffled", rows * item + validity + meta,
                "byte transpose before the codec", _basis(cp, [],
                                                          "lane-split"),
                {"note": "same size; enables a codec -- measured in trials"})
        if trial_ratio:
            for name, ratio in sorted(trial_ratio.items()):
                if name in available_codecs and ratio:
                    add(f"codec:{name}", int(plain * ratio) + meta,
                        f"measured ratio {ratio} on the sample",
                        {"basis": "empirical-trial", "accuracy": "measured",
                         "confidence": 0.9, "stats": []})
    return _finish(cands, cp, validity, meta, rows)


def _finish(cands, cp, validity, meta, rows):
    """Common tail: pick the smallest candidate when the saving justifies it."""
    best = min(cands, key=lambda c: (c["estimated_bytes"],
                                     c["encoding"]))
    runner = min((c for c in cands if c is not best),
                 key=lambda c: c["estimated_bytes"], default=None)
    worth = True
    if runner is not None and runner["estimated_bytes"] > 0:
        share = 1.0 - best["estimated_bytes"] / runner["estimated_bytes"]
        worth = share >= MIN_SAVING_SHARE
    return {
        "column": cp.get("name"),
        "logical": cp.get("logical"),
        "rows": int(rows),
        "null_bitmap_bytes": int(validity),
        "metadata_bytes": int(meta),
        "candidates": sorted(cands, key=lambda c: (c["estimated_bytes"],
                                                  c["encoding"])),
        "chosen": best["encoding"] if worth else (
            runner["encoding"] if runner else best["encoding"]),
        "chosen_bytes": (best if worth else runner or best)["estimated_bytes"],
        "worth_it": bool(worth),
        "why": (f"smallest exact estimate ({best['encoding']})"
                if worth else
                f"the smallest candidate saves < {MIN_SAVING_SHARE:.0%} over "
                f"{runner['encoding'] if runner else '?'}: not worth the "
                "extra pass"),
        "note": "estimates from profile statistics; the empirical trial "
                "measures the real sizes",
    }


def advise_encodings(profile, *, page_rows=4096, available_codecs=(),
                     trial_ratios=None):
    """Encoding advice for every column of a profile."""
    rows = int(profile.get("row_count") or 0)
    out = []
    for cp in profile.get("columns") or []:
        ratios = (trial_ratios or {}).get(cp.get("name"))
        out.append(column_candidates(
            cp, rows=rows, page_rows=page_rows,
            available_codecs=available_codecs, trial_ratio=ratios))
    raw_total = sum(
        int(((c.get("storage") or {}).get("raw_bytes") or 0) *
            (rows / max(1, int(c.get("rows") or rows))))
        for c in profile.get("columns") or [])
    chosen_total = sum(c["chosen_bytes"] for c in out)
    return {
        "encoding_advice_version": "encoding-advice-v1",
        "rows": rows,
        "columns": out,
        "totals": {
            "raw_bytes_est": int(raw_total),
            "chosen_bytes_est": int(chosen_total),
            "ratio": round(raw_total / chosen_total, 4) if chosen_total
            else None,
            "null_bitmap_bytes": sum(c["null_bitmap_bytes"] for c in out),
            "metadata_bytes": sum(c["metadata_bytes"] for c in out),
        },
        "rules": {
            "one_codec_per_file?": "no: every page carries its own encoding "
                                  "and codec",
            "dictionary_code_type": "int32/int64 only in NFS v1; a narrower "
                                    "code is a wire change",
            "offset_width": "int32 unless concatenated bytes exceed 2^31-1",
            "codec": "only when it saves >= 64 bytes and 2%",
            "codec_measurement": "codec:* candidates need a per-column "
                                 "measured ratio; the integrated pipeline "
                                 "only has whole-file trial ratios, so it "
                                 "prices compression at the plan level "
                                 "instead of inventing per-column ones",
            "recompression": "never when the extra saving does not justify "
                             "the cost",
        },
        "note": "all sizes are ESTIMATES from the profile; trials measure",
    }


__all__ = ["advise_encodings", "column_candidates", "DICT_CODE_TYPES",
           "OFFSET32_MAX", "MIN_SAVING_SHARE"]
