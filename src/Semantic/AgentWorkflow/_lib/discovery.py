# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""Source discovery: what a file is, and a bounded, honest CSV type sniff.

The strict CSV reader refuses to guess: with no schema it infers int32 and
stops at the first non-integer cell instead of silently narrowing. An agent
handed an unknown CSV therefore needs a preliminary, clearly-labelled sample
before it can ask for a profile. This module provides exactly that: it reads
a bounded prefix, classifies the cells deterministically and returns an
explicit schema for the existing reader. Every answer is marked
``accuracy: sampled`` with its row coverage and confidence -- it is never
presented as a full-file investigation.
"""

from __future__ import annotations

import csv
import hashlib
import io
import os
import re

from . import security

_EXT_FORMAT = {".csv": "csv", ".tsv": "csv", ".parquet": "parquet",
               ".pq": "parquet", ".arrow": "arrow-ipc", ".ipc": "arrow-ipc",
               ".feather": "arrow-ipc", ".nfs": "nfs", ".json": "json"}
_INT = re.compile(r"^[+-]?[0-9]+$")
_FLOAT = re.compile(r"^[+-]?(\d+\.\d*|\.\d+|\d+)([eE][+-]?\d+)?$")
_TS = re.compile(r"^\d{4}-\d{2}-\d{2}([ T]\d{2}:\d{2}(:\d{2}(\.\d+)?)?)?$")
_BOOL = {"true", "false", "True", "False", "TRUE", "FALSE"}
_INT32_MIN, _INT32_MAX = -(2 ** 31), 2 ** 31 - 1
_INT64_MIN, _INT64_MAX = -(2 ** 63), 2 ** 63 - 1


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            b = fh.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def detect(source, *, format=None, allowed_roots=None):
    """Describe a source without reading its whole content."""
    if isinstance(source, (bytes, bytearray)):
        return {"kind": "memory", "format": format or "csv",
                "bytes": len(source), "sha256":
                hashlib.sha256(bytes(source)).hexdigest()}
    if not isinstance(source, (str, os.PathLike)):
        return {"kind": "memory", "format": format or "records",
                "sha256": None, "bytes": None,
                "why": f"{type(source).__name__} is already a column record"}
    path = security.check_path(source, allowed_roots=allowed_roots,
                               must_exist=True, want_file=True)
    ext = os.path.splitext(path)[1].lower()
    fmt = format or _EXT_FORMAT.get(ext)
    st = os.stat(path)
    out = {"kind": "file", "path": path, "format": fmt,
           "extension": ext, "bytes": st.st_size,
           "sha256": sha256_file(path), "exists": True}
    if fmt is None:
        out["warnings"] = [{"code": "UNKNOWN_FORMAT",
                            "message": f"extension {ext!r} is not known; "
                                       "name the format explicitly"}]
    return out


def _cell_kind(tok):
    if tok == "":
        return "null"
    if tok in _BOOL:
        return "bool"
    if _INT.match(tok):
        try:
            v = int(tok)
        except ValueError:
            return "text"
        return "int32" if _INT32_MIN <= v <= _INT32_MAX else (
            "int64" if _INT64_MIN <= v <= _INT64_MAX else "bigint")
    if _FLOAT.match(tok):
        return "float64"
    if _TS.match(tok):
        return "timestamp-text"
    return "text"


def _merge(a, b):
    """Widen two observed kinds without ever claiming a lossy conversion."""
    order = {"null": 0, "bool": 1, "int32": 2, "int64": 3, "float64": 4,
             "timestamp-text": 5, "bigint": 6, "text": 7}
    if a is None:
        return b
    if a == b:
        return a
    if "null" in (a, b):
        return b if a == "null" else a
    if {a, b} <= {"bool", "int32", "int64"}:
        return "int32" if {a, b} == {"bool", "int32"} else (
            "int64" if "int64" in (a, b) else "int32")
    if a in ("bigint", "text") or b in ("bigint", "text"):
        return "text"
    if "float64" in (a, b) and order.get(a, 9) <= order["float64"] and \
            order.get(b, 9) <= order["float64"]:
        return "float64"
    return "text"


def _propose(kinds):
    k = None
    for x in kinds:
        k = _merge(k, x)
    if k in (None, "null"):
        return "text", "every sampled cell was empty: a NULL-only column has " \
                      "no evidence for a narrower lane"
    if k == "bool":
        return "bool", "only true/false tokens"
    if k == "int32":
        return "int32", "integer literals inside int32"
    if k == "int64":
        return "int64", "integer literals inside int64"
    if k == "float64":
        return "float64", "numeric literals with a fraction or exponent"
    if k == "bigint":
        return "text", "integer exceeds int64; float64 would lose precision, " \
                      "so the exact carrier is text"
    if k == "timestamp-text":
        return "text", "ISO timestamps have no timestamp lane in CSV ingest: " \
                      "text keeps the value exact"
    return "text", "at least one non-numeric token"


def sniff_csv(path, *, sample_rows=4096, max_bytes=8 << 20, delimiter=",",
              allowed_roots=None):
    """Bounded sample -> an explicit schema for the strict CSV reader.

    Deterministic (first ``sample_rows`` data rows, no randomness), bounded
    (``max_bytes``), and honest: ``accuracy`` is ``sampled`` unless the whole
    file fits in the sample.
    """
    path = security.check_path(path, allowed_roots=allowed_roots,
                               must_exist=True, want_file=True)
    with open(path, "rb") as fh:
        raw = fh.read(max_bytes + 1)
    truncated_bytes = len(raw) > max_bytes
    if truncated_bytes:
        raw = raw[:max_bytes]
    if raw.startswith(b"\xef\xbb\xbf"):
        text = raw[3:].decode("utf-8", errors="strict")
    else:
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError as e:
            security.refuse(
                "SOURCE_NOT_UTF8",
                "the CSV is not valid UTF-8 in the sampled prefix: decode it "
                "explicitly instead of being guessed", byte=e.start)
    rows = list(csv.reader(io.StringIO(text), delimiter=delimiter))
    if not rows:
        security.refuse("SOURCE_EMPTY", "the CSV has no header")
    header = rows[0]
    body = rows[1:sample_rows + 1]
    kinds = {h: [] for h in header}
    nulls = {h: 0 for h in header}
    seen = {h: 0 for h in header}
    for row in body:
        for i, name in enumerate(header):
            tok = row[i] if i < len(row) else ""
            k = _cell_kind(tok)
            kinds[name].append(k)
            seen[name] += 1
            if k == "null":
                nulls[name] += 1
    columns = []
    schema = {}
    for name in header:
        proposed, why = _propose(kinds[name])
        schema[name] = proposed
        columns.append({
            "name": name,
            "proposed": proposed,
            "why": why,
            "observed": sorted(set(kinds[name])),
            "sample_rows": seen[name],
            "nulls_in_sample": nulls[name],
            "accuracy": "sampled",
            "confidence": (1.0 if len(body) < sample_rows and not truncated_bytes
                           else 0.7 if len(body) >= 1024 else 0.4),
        })
    return {
        "path": path,
        "schema": schema,
        "columns": columns,
        "sampled_rows": len(body),
        "sample_rows_requested": sample_rows,
        "truncated_bytes": truncated_bytes,
        "accuracy": "sampled",
        "note": "the sample proposes an explicit lane so the strict reader "
                "does not have to guess; the Data Profile is the authority on "
                "the full file",
        "delimiter": delimiter,
    }
