# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""Data Profiler: WHAT the data is, with provenance and confidence.

One entry point for four situations, one output shape:

``profile_records(records)``
    a whole table already in memory (the ColumnarIO readers' output) --
    profiles it without re-reading the source (fused with the ingest).
``profile_blocks(blocks)``
    a finite dataset delivered in row blocks (NFS v1 blocks) -- streaming
    full profiling with one-pass state per column.
``profile_source(kernel, path)``
    a file path: read once (CSV/Parquet/NFS), profile, optionally reuse a
    stored profile through the persistent cache.
``profile_series(...)`` / ``profile_table(...)``
    the numfast adapter's boundary (see src/numfast/adapters/intelligence.py).

Modes are explicit: ``fast`` (bias-aware stratified sample), ``full``
(every row), ``streaming`` (every row, block by block, bounded state).
A fast profile never claims a full-row check: every inferential statistic
is labelled ``sampled`` by provenance.py.

The profile is JSON-safe by construction (no numpy scalar, no NaN/Inf):
it is meant to be stored, hashed, cached and compared.
"""

import hashlib
import json
import math
import time

import numpy as np

from . import keys as K
from . import memory as M
from . import provenance as P
from . import reuse as R
from . import sampling as S
from .stats import ColumnState, MAX_DISTINCT, TOP_K

PROFILER_VERSION = "1.0.0"
PROFILE_VERSION = "data-profile-v1"
DEFAULT_SAMPLE_ROWS = 65_536
DEFAULT_BUDGET_BYTES = 2 << 30  # 2 GiB working-set budget

_box = {}


def set_kernel(kernel):
    _box["kernel"] = kernel


def kernel():
    k = _box.get("kernel")
    if k is None:
        import numfast as nf
        k = _box["kernel"] = nf.get_kernel()
    return k


def _jsonable(o):
    """Recursively normalise to JSON-safe values (numpy scalars -> python,
    non-finite floats -> None, bytes -> utf-8 text).

    The profile is meant to be stored, hashed and compared, so it must never
    carry a numpy scalar or a NaN/Inf that json(allow_nan=False) refuses.
    Non-finite float VALUES (an infinity in a data column) are not lost
    silently downstream: the column's nan_count records how many non-finite
    values were seen.
    """
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return _jsonable(o.tolist())
    if isinstance(o, np.generic):
        o = o.item()
    if isinstance(o, float):
        return o if math.isfinite(o) else None
    if isinstance(o, bytes):
        return o.decode("utf-8", "replace")
    if o is None or isinstance(o, (bool, int, float, str)):
        return o
    return str(o)


# -- normalization -----------------------------------------------------------

_TEXT_LANES = ("text", "utf8", "string", "str", "object", "category")


def _rows_of(values):
    """Row count of a column carrier: n for an (n, k) tensor, size for 1-D."""
    a = np.asarray(values)
    return int(a.shape[0]) if a.ndim else int(a.size)


def _logical_of(rec, values):
    lg = rec.get("logical") or rec.get("dtype")
    if lg is None:
        kind = np.asarray(values).dtype.kind
        lg = {"i": "int64", "u": "uint64", "f": "float64", "b": "bool",
              "O": "text", "U": "text", "S": "binary"}.get(kind, "null")
    lg = str(lg)
    if lg in _TEXT_LANES:
        return "text"
    if lg.startswith("timestamp"):
        return "timestamp"
    if lg.startswith("datetime"):
        return "timestamp"
    return lg


def _dictionary_of(rec):
    d = rec.get("dictionary", rec.get("sidecar"))
    if isinstance(d, dict):
        d = d.get("values")
    return d


def _is_missing(v):
    """A foreign-carrier missing value: None, or a float NaN."""
    if v is None:
        return True
    return isinstance(v, (float, np.floating)) and bool(np.isnan(v))


def normalize_record(rec):
    """One column record -> the profiler's uniform shape (no copy)."""
    values = rec.get("values")
    if values is None:
        raise ValueError("profiler: a column record needs 'values'")
    values = np.asarray(values)
    validity = rec.get("validity")
    validity = None if validity is None else np.asarray(validity, dtype=bool)
    if values.ndim == 1 and values.dtype.kind == "O":
        # A foreign object carrier carries missing values (None, or a float
        # NaN from pandas) INSIDE the array: they are NULLs, not the string
        # "None". Fold them into the validity mask so every consumer (stats,
        # keys, relations) sees one null convention and np.unique never has
        # to compare None with str.
        missing = np.fromiter((_is_missing(v) for v in values), dtype=bool,
                              count=values.size)
        if missing.any():
            validity = (~missing if validity is None
                        else (validity & ~missing))
            values = values.copy()
            values[missing] = ""
    logical = _logical_of(rec, values)
    if logical == "text" and values.dtype.kind in "OU" \
            and values.dtype != object:
        values = values.astype(object)
    return {"name": str(rec.get("name", "?")), "logical": logical,
            "values": values, "validity": validity,
            "dictionary": _dictionary_of(rec),
            "schema": rec.get("schema"),
            "provenance": rec.get("provenance")}


def normalize_records(records):
    """Accept the readers' shapes -> (columns list, row_count, meta)."""
    meta = {}
    if isinstance(records, dict) and "columns" in records:
        cols = records["columns"]
        meta = {k: records.get(k) for k in
                ("row_count", "format", "schema", "provenance", "object")}
    elif isinstance(records, dict):
        cols = records
    else:
        cols = records
    if isinstance(cols, dict):
        cols = list(cols.values())
    out = [normalize_record(c) for c in cols]
    if meta.get("row_count") is None and out:
        meta["row_count"] = _rows_of(out[0]["values"])
    meta["row_count"] = int(meta.get("row_count") or 0)
    return out, meta["row_count"], meta


# -- sampling ----------------------------------------------------------------

def _sample_records(columns, row_count, sample_rows, seed):
    """Stratified, row-aligned sample: one index array for all columns."""
    idx = S.stratified_indices(row_count, sample_rows, seed=seed)
    out = []
    for c in columns:
        vals = c["values"][idx]
        val = c["validity"][idx] if c["validity"] is not None else None
        out.append(dict(c, values=vals, validity=val))
    return out, idx


def _sample_blocks(sizes, sample_rows, seed):
    """Per-block stratified indices, budget split by block size."""
    total = int(sum(sizes))
    k = min(int(sample_rows), total)
    if k <= 0:
        return [np.empty(0, dtype=np.int64) for _ in sizes]
    out = []
    remaining = k
    for bi, n in enumerate(sizes):
        if remaining <= 0:
            out.append(np.empty(0, dtype=np.int64))
            continue
        share = max(1, int(round(k * n / total))) if n else 0
        share = min(share, remaining, n)
        out.append(S.stratified_indices(n, share, seed=seed, stream=bi))
        remaining -= share
    return out


# -- the column pass ---------------------------------------------------------

def _collect_state(columns, *, sampled, population_rows, max_distinct,
                   top_k, seed):
    states = []
    for i, c in enumerate(columns):
        st = ColumnState(c["name"], c["logical"], max_distinct=max_distinct,
                         top_k=top_k, seed=seed, stream=i,
                         dictionary=c["dictionary"])
        st.add(c["values"], c["validity"])
        states.append(st)
    return states


def _finish_columns(states, *, sampled, population_rows):
    cols = []
    for st in states:
        cols.append(st.finalize(sampled=sampled,
                                population_rows=population_rows))
    return cols


def _is_dictionary_text(c):
    return c["logical"] == "text" and c["dictionary"] is not None \
        and c["values"].dtype.kind in "iu"


def _physical_hint(c, col_profile):
    lg = c["logical"]
    if lg == "text":
        return "dictionary" if c["dictionary"] is not None else "utf8"
    if lg == "timestamp":
        return "int64"
    if lg == "bool":
        return "bool"
    if lg in ("binary",):
        return "binary"
    return lg if lg in ("int8", "int16", "int32", "int64", "uint8",
                        "uint16", "uint32", "uint64", "float16", "float32",
                        "float64") else "int64"


# -- table classification ----------------------------------------------------

def _classify_table(row_count, col_profiles, key_records):
    ncols = len(col_profiles)
    has_time_col = any(cp["logical"] == "timestamp" for cp in col_profiles)
    ordered_time = any((cp["stats"].get("time") or {}).get("value", {}).get(
        "ordered") for cp in col_profiles)
    numeric = sum(1 for cp in col_profiles if cp["logical"] in (
        "int32", "int64", "float32", "float64"))
    confirmed_keys = [k for k in key_records if k.get("confirmed")]
    likely_keys = [k for k in key_records if not k.get("confirmed")]
    has_key = bool(confirmed_keys or likely_keys)
    rows = int(row_count)
    if has_time_col and numeric:
        kind = "time_series"
        why = ("an ordered time index plus measures" if ordered_time else
               "a time column plus measures (the time order is NOT sorted)")
    elif ncols >= 50:
        kind, why = "wide", f"{ncols} columns: wide-table options apply"
    elif has_key and rows <= 100_000 and 2 <= ncols <= 3 and numeric <= 1:
        kind, why = "lookup", ("few columns, a (candidate) unique key and at "
                               "most one measure: lookup-table shape")
    elif has_key and rows <= 100_000 and numeric <= max(1, ncols // 2):
        kind, why = "dimension", ("small row count, a (candidate) unique "
                                  "key and mostly non-measure columns")
    elif numeric >= 2 and rows >= 10_000:
        kind, why = "fact", ("many rows and mostly numeric measures: "
                             "fact-table shape")
    else:
        kind, why = "mixed", "no single dominating shape"
    return {"likely_kind": kind, "why": why,
            "hypothesis": True,
            "confidence": 0.7 if kind != "mixed" else 0.4,
            "note": "a shape HYPOTHESIS from the profile, never a schema "
                    "guarantee"}


# -- assembly ----------------------------------------------------------------

def _options(mode, sample_rows, seed, max_distinct, top_k, budget_bytes,
             is_stream):
    return {"mode": mode, "sample_rows": int(sample_rows), "seed": int(seed),
            "max_distinct": int(max_distinct), "top_k": int(top_k),
            "budget_bytes": int(budget_bytes), "is_stream": bool(is_stream),
            "profiler_version": PROFILER_VERSION,
            "profile_version": PROFILE_VERSION}


def _assemble(columns, states, *, mode, sampled, population_rows, n_columns,
              meta, options, started, source_record, fd_columns=None,
              fd_sampled=None, overrides=None, column_meta=None):
    col_profiles = _finish_columns(states, sampled=sampled,
                                  population_rows=population_rows)
    meta_cols = column_meta if column_meta is not None else columns
    for c, cp in zip(meta_cols, col_profiles):
        cp["physical_hint"] = _physical_hint(c, cp)
        cp["dtype"] = (c.get("dtype_string") or str(c["values"].dtype)
                       if c.get("values") is not None
                       else c.get("dtype_string"))
        cp["dictionary"] = (None if c["dictionary"] is None else
                            int(len(c["dictionary"])) if not hasattr(
                                c["dictionary"], "d") else int(
                                c["dictionary"].d))
        if c.get("schema"):
            cp["schema"] = {k: v for k, v in c["schema"].items()
                            if k in ("scale", "offset", "unit", "timezone",
                                     "logical", "physical")}
    overrides = overrides or {}
    rows_for_keys = int(overrides.get("rows_seen")) if overrides.get(
        "rows_seen") is not None else (
        _rows_of(columns[0]["values"]) if columns else 0)
    if overrides.get("rows") is not None:
        dups = overrides["rows"]
    else:
        dups = K.duplicate_rows(columns, rows_for_keys, sampled=sampled,
                                population_rows=population_rows)
    if overrides.get("keys") is not None:
        cand = overrides["keys"].get("candidate_keys", [])
        fds = overrides["keys"].get("functional_dependencies", [])
    else:
        cand = K.candidate_keys(columns, rows_for_keys, sampled=sampled,
                                population_rows=population_rows)
        fd_cols = fd_columns if fd_columns is not None else columns
        fd_sampled = bool(sampled) if fd_sampled is None else bool(fd_sampled)
        fds = K.functional_dependencies(fd_cols, int(
            _rows_of(fd_cols[0]["values"])) if fd_cols else 0, sampled=fd_sampled,
            population_rows=population_rows)
    row_width = 0
    for cp in col_profiles:
        row_width += int(cp["storage"].get("raw_bytes") or 0) \
            + int(cp["storage"].get("validity_bytes") or 0)
    row_bytes = max(1, row_width // max(1, rows_for_keys)) if rows_for_keys \
        else 1
    resident = 0
    for cp in col_profiles:
        resident += int(cp["storage"].get("raw_bytes") or 0)
        if cp["storage"].get("dictionary_bytes_est"):
            resident += int(cp["storage"]["dictionary_bytes_est"])
        resident += int(cp["storage"].get("validity_bytes") or 0)
    if sampled and rows_for_keys:
        # The sample covers a fraction of the rows; the population's resident
        # size is scaled from the per-row share (an estimate that says so).
        resident = int(round(resident * population_rows / rows_for_keys))
    mem = M.classify_memory(
        row_count=population_rows, row_bytes=row_bytes,
        budget_bytes=options["budget_bytes"],
        is_stream=options["is_stream"], column_bytes=resident)
    # Label the basis: a sample-scaled resident size is an estimate, never a
    # measured whole-table number.
    mem["estimate_basis"] = ("sample-scaled" if sampled and rows_for_keys
                             else "one-pass-column-sum")
    if sampled and rows_for_keys:
        mem["estimate_note"] = (
            f"resident bytes scaled from {rows_for_keys} sampled rows to "
            f"{population_rows} population rows: an ESTIMATE, not a "
            "measurement")
    table = _classify_table(population_rows, col_profiles, cand)
    table["n_columns"] = int(n_columns)
    table["n_rows"] = int(population_rows)
    table["row_bytes_est"] = int(row_bytes)
    if fd_sampled and not sampled:
        table["fd_note"] = (
            f"functional dependencies were checked on at most "
            f"{K.FD_ROW_CAP} stratified rows, not all rows")

    return _jsonable({
        "profile_version": PROFILE_VERSION,
        "profiler_version": PROFILER_VERSION,
        "mode": mode,
        "exactness": "exact" if not sampled else "sampled",
        "seed": int(options["seed"]),
        "options": options,
        "source": source_record,
        "row_count": int(population_rows),
        "column_count": int(n_columns),
        "rows_profiled": int(rows_for_keys),
        "columns": col_profiles,
        "rows": dups,
        "keys": {"candidate_keys": cand,
                 "functional_dependencies": fds},
        "table": table,
        "memory": mem,
        "timing": {"profile_ms": round((time.perf_counter() - started)
                                       * 1000.0, 3)},
        "provenance": {
            "what": "data profile",
            "how": ("one pass over the seen rows; every statistic carries "
                    "its own provenance record"),
            "sample": ("bias-aware stratified sample over the whole row "
                       "range" if sampled else "all rows"),
            "never": "a sampled inference is never labelled exact",
        },
    })


def profile_records(records, *, mode="fast", sample_rows=DEFAULT_SAMPLE_ROWS,
                    seed=42, max_distinct=MAX_DISTINCT, top_k=TOP_K,
                    budget_bytes=DEFAULT_BUDGET_BYTES, source=None,
                    is_stream=False):
    """Profile a whole table held in memory (fused: no extra read)."""
    started = time.perf_counter()
    if mode not in ("fast", "full"):
        raise ValueError(f"profiler: in-memory mode must be 'fast' or "
                         f"'full', got {mode!r}")
    columns, row_count, meta = normalize_records(records)
    if not columns:
        raise ValueError("profiler: no columns to profile")
    src = source or _source_from_meta(meta)
    sampled = mode == "fast" and row_count > int(sample_rows)
    if sampled:
        columns, idx = _sample_records(columns, row_count, sample_rows, seed)
    else:
        idx = None
    states = _collect_state(columns, sampled=sampled,
                            population_rows=row_count,
                            max_distinct=max_distinct, top_k=top_k, seed=seed)
    options = _options(mode, sample_rows, seed, max_distinct, top_k,
                       budget_bytes, is_stream)
    fd_cols, fd_sampled = None, None
    if row_count > K.FD_ROW_CAP and not sampled and len(columns) > 1:
        # Bound the FD check: stratified subsample, labelled sampled.
        fd_cols, _fd_idx = _sample_records(columns, row_count, K.FD_ROW_CAP,
                                          seed)
        fd_sampled = True
    prof = _assemble(columns, states, mode=mode, sampled=sampled,
                     population_rows=row_count, n_columns=len(columns),
                     meta=meta, options=options, started=started,
                     source_record=src, fd_columns=fd_cols,
                     fd_sampled=fd_sampled)
    if idx is not None:
        prof["sample"] = {"rows": int(idx.size), "first": int(idx[0]),
                          "last": int(idx[-1]),
                          "scheme": "stratified"}
    return prof


def _source_from_meta(meta):
    prov = meta.get("provenance") or {}
    if not prov:
        return {"kind": "memory"}
    return {"kind": str(prov.get("format") or meta.get("format") or "file"),
            "path": prov.get("path"),
            "sha256": prov.get("sha256"),
            "row_count": prov.get("row_count")}


def profile_blocks(blocks, *, mode="streaming", sample_rows=DEFAULT_SAMPLE_ROWS,
                   seed=42, max_distinct=MAX_DISTINCT, top_k=TOP_K,
                   budget_bytes=DEFAULT_BUDGET_BYTES, source=None,
                   is_stream=True):
    """Profile a dataset delivered as row blocks (streaming, bounded state).

    ``blocks`` is an iterable of column-record mappings (the same shape the
    NFS reader returns per block). In ``fast`` mode a stratified share of
    every block is taken, so the sample covers the whole row range, never
    just the head. In ``full``/``streaming`` mode every row is consumed.
    """
    started = time.perf_counter()
    if mode not in ("fast", "full", "streaming"):
        raise ValueError(f"profiler: block mode must be fast/full/streaming,"
                         f" got {mode!r}")
    norm = [normalize_records(b) for b in blocks]
    if not norm:
        raise ValueError("profiler: no blocks to profile")
    names = [c["name"] for c in norm[0][0]]
    sizes = [n for _cols, n, _meta in norm]
    total = int(sum(sizes))
    sampled = mode == "fast" and total > int(sample_rows)
    picks = _sample_blocks(sizes, sample_rows, seed) if sampled else None
    kept = []
    for bi, (cols, _n, _meta) in enumerate(norm):
        if [c["name"] for c in cols] != names:
            raise ValueError(
                f"profiler: block {bi} columns {[c['name'] for c in cols]} "
                f"!= first block {names}")
        if picks is not None:
            keep = picks[bi]
            cols = [dict(c, values=c["values"][keep],
                         validity=(c["validity"][keep]
                                   if c["validity"] is not None else None))
                    for c in cols]
        kept.append(cols)
    first_cols = norm[0][0]
    by_first = {c["name"]: c for c in first_cols}
    states = [ColumnState(nm, by_first[nm]["logical"],
                          max_distinct=max_distinct, top_k=top_k,
                          seed=seed, stream=i,
                          dictionary=by_first[nm]["dictionary"])
              for i, nm in enumerate(names)]
    # A TEXT column is profiled in ONE domain: dictionary codes while its
    # carrier is a dictionary, value strings after any carrier change.
    text_mode = {
        nm: ("dict" if by_first[nm]["logical"] == "text"
             and by_first[nm]["dictionary"] is not None
             and by_first[nm]["values"].dtype.kind in "iu" else "strings")
        for nm in names}
    dict_seen = {nm: (by_first[nm]["dictionary"]
                      if text_mode[nm] == "dict" else None) for nm in names}
    text_notes = []
    row_hashes = []
    seen_cols = {nm: set() for nm in names}
    key_overflow = {nm: False for nm in names}
    nulls = {nm: 0 for nm in names}
    rows_seen = 0
    for bi, cols in enumerate(kept):
        for i, c in enumerate(cols):
            nm = c["name"]
            if c["logical"] == "text":
                codes = (c["dictionary"] is not None
                         and c["values"].dtype.kind in "iu")
                if text_mode[nm] == "dict" and (
                        not codes or _dict_identity(c["dictionary"])
                        != _dict_identity(dict_seen.get(nm))):
                    # The dictionary changed across blocks: fold the code
                    # domain into value strings and stay there.
                    states[i].switch_text_to_strings()
                    text_mode[nm] = "strings"
                    dict_seen[nm] = None
                    key_overflow[nm] = True
                    text_notes.append(
                        f"text of '{nm}' changed dictionary at block {bi}: "
                        "statistics are unified by value strings from there "
                        "on")
                    if codes:
                        # This block speaks the NEW dictionary: decode it
                        # too, or its codes would be read as strings "0"...
                        c = _decode_text_record(c)
                elif text_mode[nm] == "strings" and codes:
                    # A later block carries a dictionary: decode it so every
                    # block stays in the same string domain.
                    c = _decode_text_record(c)
                    key_overflow[nm] = True
                    text_notes.append(
                        f"text of '{nm}' arrived as dictionary codes at "
                        f"block {bi}: decoded to value strings to keep one "
                        "domain")
            states[i].add(c["values"], c["validity"])
            if c["validity"] is not None:
                nulls[nm] += (_rows_of(c["values"])
                              - int(np.count_nonzero(c["validity"])))
            if not key_overflow[nm]:
                seen_cols[nm].update(np.unique(c["values"]).tolist())
                if len(seen_cols[nm]) > max_distinct:
                    key_overflow[nm] = True
        row_hashes.append(K.row_hashes(cols))
        rows_seen += _rows_of(cols[0]["values"])
    hs = np.concatenate(row_hashes) if row_hashes else np.empty(0, np.uint64)
    uniq = np.unique(hs)
    dup = int(hs.size) - int(uniq.size)
    if sampled:
        share = dup / max(1, hs.size)
        rows_rec = {
            "duplicate_rows": P.sampled(int(round(share * total)),
                                        rows=hs.size,
                                        population_rows=total,
                                        algorithm="row-hash-exact-over-sample"),
            "unique_rows": P.sampled(int(round((1 - share) * total)),
                                     rows=hs.size, population_rows=total,
                                     algorithm="row-hash-exact-over-sample")}
    else:
        rows_rec = {
            "duplicate_rows": P.exact(dup, rows=hs.size,
                                      algorithm="row-hash-64"),
            "unique_rows": P.exact(int(uniq.size), rows=hs.size,
                                   algorithm="row-hash-64")}
    cand = []
    for nm in names:
        if key_overflow[nm]:
            continue
        if nulls[nm] == 0 and len(seen_cols[nm]) == total:
            cand.append({"columns": [nm], "logical": "single",
                         "reason": "unique and non-null over every row",
                         "confirmed": not sampled, "accuracy":
                         "exact" if not sampled else "sampled",
                         "status": "confirmed" if not sampled
                         else "hypothesis",
                         "confidence": 1.0 if not sampled else 0.5,
                         "rows": int(total), "guaranteed": not sampled,
                         "note": ("proved over all rows" if not sampled
                                  else "sample only: not a proof")})
    column_meta = [{"name": nm, "logical": by_first[nm]["logical"],
                    "dictionary": dict_seen.get(nm),
                    "dtype_string": str(by_first[nm]["values"].dtype)}
                   for nm in names]
    options = _options(mode, sample_rows, seed, max_distinct, top_k,
                       budget_bytes, is_stream)
    prof = _assemble(
        None, states, mode=mode, sampled=sampled, population_rows=total,
        n_columns=len(names), meta={}, options=options, started=started,
        source_record=source or {"kind": "stream"},
        overrides={"rows": rows_rec,
                   "keys": {"candidate_keys": cand,
                            "functional_dependencies": []},
                   "rows_seen": rows_seen},
        column_meta=column_meta)
    prof["keys"]["fd_note"] = ("functional dependencies need a second pass "
                               "over the data: not checked in streaming mode")
    for note in text_notes:
        prof["notes"] = prof.get("notes", []) + [note]
    if picks is not None:
        prof["sample"] = {"rows": int(rows_seen), "scheme":
                          "per-block-stratified", "blocks": len(kept)}
    return prof


def _dict_identity(d):
    if d is None:
        return None
    if hasattr(d, "utf8_data"):
        return hashlib.sha256(bytes(d.utf8_data) + np.asarray(
            d.offsets).tobytes()).hexdigest()
    return hashlib.sha256("\x1f".join(map(str, d)).encode(
        "utf-8", "surrogatepass")).hexdigest()


def _decode_text_record(c):
    """Codes + dictionary -> raw string carrier (for a changed dictionary)."""
    d = c["dictionary"]
    codes = np.asarray(c["values"], dtype=np.int64)
    if hasattr(d, "offsets") and hasattr(d, "utf8_data"):
        offs = np.asarray(d.offsets, dtype=np.int64)
        data = bytes(d.utf8_data)
        vals = np.array([data[int(offs[i]):int(offs[i + 1])].decode("utf-8")
                         for i in codes], dtype=object)
    else:
        vals = np.array([str(d[int(i)]) if 0 <= int(i) < len(d) else ""
                         for i in codes], dtype=object)
    return dict(c, values=vals, dictionary=None)


# -- source reading + cache reuse -------------------------------------------

def source_identity(kernel, path, fmt=None):
    """Content identity of a source file (SHA-256), computed once."""
    from pathlib import Path
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"profiler: source {p} does not exist")
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return {"kind": fmt or p.suffix.lstrip(".").lower() or "file",
            "path": str(p.resolve()), "sha256": h.hexdigest(),
            "bytes": int(p.stat().st_size)}


def _read_source(kernel, path, fmt, columns=None, schema=None):
    a = kernel.alias
    fmt = (fmt or "").lower()
    if fmt in ("csv",):
        return a["read_csv"](str(path), columns, schema)
    if fmt in ("parquet", "pq"):
        return a["read_parquet"](str(path), columns)
    if fmt in ("nfs",):
        handle = a["nfs_snapshot_open"](str(path))
        try:
            got = a["nfs_snapshot_read"](handle, columns=columns)
        finally:
            a["nfs_snapshot_close"](handle)
        return got
    raise ValueError(
        f"profiler: unsupported source format {fmt!r}. Fix: csv, parquet "
        "or nfs (pass format=... when the extension is ambiguous).")


def profile_source(path, *, format=None, columns=None, schema=None,
                   mode="fast", sample_rows=DEFAULT_SAMPLE_ROWS, seed=42,
                   budget_bytes=DEFAULT_BUDGET_BYTES,
                   cache_dir=None, reuse=True, max_bytes=None,
                   is_stream=False, with_records=False):
    """Read one file once, profile it, and reuse a stored profile if valid.

    With ``with_records`` the result is ``{"profile", "records"}``: the
    records are the buffers of the one read (None on a cache hit, which never
    re-reads the source). ``records`` are not JSON and are not part of the
    profile.
    """
    k = kernel()
    started = time.perf_counter()
    ident = source_identity(k, path, format)
    options = _options(mode, sample_rows, seed, MAX_DISTINCT, TOP_K,
                       budget_bytes, is_stream)
    fields = R.key_fields(ident, options)
    if reuse:
        hit = R.lookup(k, fields, cache_dir=cache_dir)
        if hit is not None:
            hit["timing"] = {"total_ms": round(
                (time.perf_counter() - started) * 1000.0, 3),
                "reused": True}
            return {"profile": hit, "records": None} if with_records else hit
    records = _read_source(k, path, format or ident["kind"], columns,
                           schema)
    prof = profile_records(records, mode=mode, sample_rows=sample_rows,
                           seed=seed, budget_bytes=budget_bytes,
                           source=ident, is_stream=is_stream)
    if reuse:
        try:
            key = R.store(k, fields, prof, ident, cache_dir=cache_dir,
                          max_bytes=max_bytes)
            prof["reuse"] = {"stored": True, "cache_key": key}
        except Exception as e:  # noqa: BLE001 - reuse is an optimisation
            prof["reuse"] = {"stored": False, "why": f"{type(e).__name__}: "
                                                    f"{e}"}
    else:
        prof["reuse"] = {"stored": False, "why": "disabled"}
    prof["timing"]["total_ms"] = round(
        (time.perf_counter() - started) * 1000.0, 3)
    return {"profile": prof, "records": records} if with_records else prof


def version_info():
    return {"profiler_version": PROFILER_VERSION,
            "profile_version": PROFILE_VERSION,
            "provenance_version": P.PROVENANCE_VERSION,
            "default_sample_rows": DEFAULT_SAMPLE_ROWS,
            "default_budget_bytes": DEFAULT_BUDGET_BYTES,
            "modes": ["fast", "full", "streaming"],
            "sample_scheme": "stratified",
            "seed_default": 42}


__all__ = ["PROFILER_VERSION", "PROFILE_VERSION", "DEFAULT_SAMPLE_ROWS",
           "DEFAULT_BUDGET_BYTES", "set_kernel", "kernel", "normalize_record",
           "normalize_records", "profile_records", "profile_blocks",
           "profile_source", "source_identity", "version_info"]
