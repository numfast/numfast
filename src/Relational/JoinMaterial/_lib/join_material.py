# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""Join result materialisation (internal helper, not public API).

Owner contract (2026-12-08): this module is an internal runtime
helper. `materialise_join`, its `report` dict and the `workers`
parameter carry NO public-API stability promise and may change
without notice. The legacy `materialise_left_join` name is kept
as a thin Q3-shaped wrapper for existing benchmark callers.

Semantics:
- Inputs are pyarrow tables and probe index arrays from nf.join
  (`left`/`right` row positions + `valid` mask). Output row
  order is probe order. Output dtypes equal input dtypes.
- how="left": every probe row survives; right columns get NULL
  exactly where join_valid is False (source NULLs preserved).
- how="inner": unmatched probe rows are dropped (filter-first
  inside this helper); no NULLs are injected.
- Any other `how`, mismatched index lengths, or workers outside
  [1, 16] raises ValueError before any work.
- Ownership: inputs are never mutated. Arrow buffers are
  immutable, so the identity fast path may share left-column
  buffers with the output table (read-only sharing, no aliasing
  hazard). Chunk layout is not part of the contract.
- matched_rows in the report = number of probe rows with
  join_valid True (matched probe rows, before duplicate-key
  expansion — the probe already expanded duplicates).
"""

import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

pa = None
pc = None


def _ensure_pyarrow():
    global pa, pc
    if pa is None:
        import pyarrow as _pa
        import pyarrow.compute as _pc
        pa, pc = _pa, _pc

Q3_LEFT_COLUMNS = ["id1", "id2", "id3", "id4", "id5", "id6", "v1"]
Q3_RIGHT_COLUMNS = ["medium_id1", "medium_id4", "medium_id5", "v2"]
Q3_COLUMNS = Q3_LEFT_COLUMNS + Q3_RIGHT_COLUMNS

_DEFAULT_WORKERS = 4


def _flatten(col):
    """Single-chunk ChunkedArray -> its one Array (zero copy).

    `combine_chunks()` on single-chunk input ALLOCATES and copies
    (measured on 10M rows); `.chunk(0)` returns the identical
    Array. Multi-chunk and zero-chunk inputs keep the original
    combine path unchanged, decided per call on the object.
    """
    if not hasattr(col, "combine_chunks"):
        return col
    if col.num_chunks == 1:
        return col.chunk(0)
    return col.combine_chunks()


def _take(col, idx):
    """`pc.take` with a numpy index (standalone/control callers)."""
    _ensure_pyarrow()
    return _take_at(col, pa.array(np.asarray(idx, dtype=np.int64)))


def _apply_mask(taken, mask):
    """Taken column with mask positions forced to NULL (flatten here)."""
    _ensure_pyarrow()
    return _apply_mask_flat(_flatten(taken), mask)


def null_mask_for(taken_column, join_valid, unmatched=None):
    """Arrow null mask for one gathered right column (see module docs)."""
    _ensure_pyarrow()
    return _null_mask_flat(_flatten(taken_column), join_valid, unmatched)


def _take_at(col, index_array):
    return pc.take(col, index_array)


def _take_all_at(right_tbl, names, sources, index_array, workers):
    """Right-column gathers issued concurrently, collected in order.

    Independent gathers share no buffer, so concurrency cannot
    change results (verified bit-identical vs serial in the
    benchmark evidence). One or zero columns never builds a pool.
    """
    _ensure_pyarrow()
    if len(names) < 2:
        return {n: _take_at(right_tbl.column((sources or {}).get(n, n)),
                            index_array) for n in names}
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures = [ex.submit(_take_at,
                             right_tbl.column((sources or {}).get(n, n)),
                             index_array) for n in names]
        return {n: f.result() for n, f in zip(names, futures)}


def _is_identity_index(idx):
    """True iff idx[k] == k for every k (one vectorised pass)."""
    idx = np.asarray(idx)
    if idx.size == 0:
        return True
    return bool(np.array_equal(idx, np.arange(idx.size, dtype=idx.dtype)))


def _null_mask_flat(flat, join_valid, unmatched):
    if unmatched is None:
        unmatched = ~np.asarray(join_valid, dtype=bool)
    if flat.null_count == 0:
        return unmatched
    source_valid = np.asarray(flat.is_valid(), dtype=bool)
    return (~source_valid) | unmatched


def _buffer_reusable(flat):
    """True iff replacing only the validity bitmap is provably correct.

    The masked array differs from `flat` in exactly one place - the
    validity bitmap - for primitive and string layouts; other types
    keep the proven pc.if_else path. (Same rule as the benchmark
    JoinMaterial module this helper generalizes.)
    """
    if not (isinstance(flat, pa.Array) or isinstance(flat, pa.ExtensionArray)):
        return False
    if flat.offset != 0:
        return False
    t = flat.type
    return bool(pa.types.is_primitive(t) or pa.types.is_string(t))


def _apply_mask_flat(flat, mask):
    """Apply an Arrow null mask (True = NULL) to a flat array.

    Fast path reuses the value buffers verbatim and attaches a fresh
    validity bitmap (Arrow bitmap: 1 = valid, LSB-first). Source
    NULLs union with the mask. Slow path (types whose layout cannot
    be proven) is the original pc.if_else.
    """
    _ensure_pyarrow()
    m = np.asarray(mask, dtype=bool)
    if not m.any():
        return flat
    if _buffer_reusable(flat):
        if flat.null_count:
            source_invalid = ~np.asarray(flat.is_valid(), dtype=bool)
            validity_bits = ~m & ~source_invalid
            nulls = int(np.count_nonzero(m | source_invalid))
        else:
            validity_bits = ~m
            nulls = int(np.count_nonzero(m))
        bitmap = pa.py_buffer(np.packbits(validity_bits, bitorder="little"))
        return pa.Array.from_buffers(flat.type, len(flat),
                                     [bitmap] + list(flat.buffers()[1:]),
                                     null_count=nulls, offset=0)
    keep = pa.array(~m, type=pa.bool_())
    return pc.if_else(keep, flat, pa.scalar(None, type=flat.type))


def materialise_join(left_tbl, right_tbl, left_index, right_index,
                     join_valid, *, left_cols=None, right_cols=None,
                     left_sources=None, right_sources=None,
                     how="left", workers=_DEFAULT_WORKERS):
    """Materialise a join result table from nf.join probe output.

    Returns (pa.Table, report) where report has keys:
    lane ("identity"|"gather"), in_rows, out_rows, matched_rows,
    filter_ms, gathers_ms, mask_ms, table_ms.

    matched_rows = probe rows with join_valid True.
    """
    _ensure_pyarrow()
    if how not in ("left", "inner"):
        raise ValueError(
            f"materialise_join: how must be 'left' or 'inner', got {how!r}.")
    if not isinstance(workers, (int, np.integer)) or isinstance(workers, bool) \
            or not (1 <= int(workers) <= 16):
        raise ValueError(
            f"materialise_join: workers must be an int in [1, 16], "
            f"got {workers!r}.")
    workers = int(workers)
    li = np.asarray(left_index, dtype=np.int64)
    ri = np.asarray(right_index, dtype=np.int64)
    jv = np.asarray(join_valid, dtype=bool)
    if not (len(li) == len(ri) == len(jv)):
        raise ValueError(
            f"materialise_join: index lengths must match, got "
            f"left={len(li)} right={len(ri)} valid={len(jv)}.")
    left_cols = list(left_cols) if left_cols is not None else list(left_tbl.column_names)
    right_cols = list(right_cols) if right_cols is not None else list(right_tbl.column_names)
    _dup = sorted(set(left_cols) & set(right_cols))
    if _dup:
        raise ValueError(
            f"materialise_join: output column name collision(s) {_dup}; "
            f"pass right_sources to rename right outputs explicitly.")
    # Range validation only over rows actually gathered: left join
    # gathers every probe row (incl. zero-filled unmatched slots);
    # inner joins gather only matched rows, so an empty right table
    # with no matches yields a valid 0-row result.
    _gather_ri = ri[jv] if how == "inner" else ri
    if len(_gather_ri) and (_gather_ri.min() < 0
                            or _gather_ri.max() >= int(right_tbl.num_rows)):
        raise ValueError(
            f"materialise_join: gathered right_index values must lie in "
            f"[0, {int(right_tbl.num_rows)}), got min={int(_gather_ri.min())} "
            f"max={int(_gather_ri.max())}.")
    if len(li):
        _li_check = li[jv] if how == "inner" else li
        if len(_li_check) and (_li_check.min() < 0
                               or _li_check.max() >= int(left_tbl.num_rows)):
            raise ValueError(
                f"materialise_join: gathered left_index values must lie in "
                f"[0, {int(left_tbl.num_rows)}), got "
                f"min={int(_li_check.min())} max={int(_li_check.max())}.")

    t0 = time.perf_counter()
    matched_rows = int(jv.sum())
    if how == "inner":
        li_f, ri_f = li[jv], ri[jv]
    else:
        li_f, ri_f = li, ri
    filter_ms = (time.perf_counter() - t0) * 1000

    identity = (how == "left" and len(li_f) == int(left_tbl.num_rows)
                and _is_identity_index(li_f))
    t0 = time.perf_counter()
    li_arrow = None if identity else pa.array(np.asarray(li_f, dtype=np.int64))
    ri_arrow = pa.array(np.asarray(ri_f, dtype=np.int64))
    out = {}
    if identity:
        for name in left_cols:
            src = (left_sources or {}).get(name, name)
            out[name] = left_tbl.column(src)
    else:
        taken_left = _take_all_at(left_tbl, left_cols, left_sources,
                                  li_arrow, workers)
        out.update(taken_left)
    taken_right = _take_all_at(right_tbl, right_cols, right_sources,
                               ri_arrow, workers)
    gathers_ms = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    if how == "left":
        unmatched = ~jv
        for name in right_cols:
            flat = _flatten(taken_right[name])
            out[name] = _apply_mask_flat(flat, _null_mask_flat(flat, jv, unmatched))
    else:
        for name in right_cols:
            out[name] = _flatten(taken_right[name])
    mask_ms = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    ordered = {name: out[name] for name in (left_cols + right_cols)}
    table = pa.table(ordered)
    table_ms = (time.perf_counter() - t0) * 1000

    if table.num_rows != len(li_f):
        raise AssertionError("column length mismatch in materialise_join")
    report = {
        "lane": "identity" if identity else "gather",
        "in_rows": int(len(li)),
        "out_rows": int(table.num_rows),
        "matched_rows": matched_rows,
        "filter_ms": round(filter_ms, 3),
        "gathers_ms": round(gathers_ms, 3),
        "mask_ms": round(mask_ms, 3),
        "table_ms": round(table_ms, 3),
    }
    return table, report


def materialise_left_join(left_tbl, right_tbl, left_index, right_index,
                          join_valid, left_sources=None, right_sources=None,
                          left_cols=None, right_cols=None):
    """Legacy Q3-shaped wrapper: bare pa.Table, official 11 columns.

    Thin compatibility shim over materialise_join (how='left');
    the generic helper's report is discarded here, as before.
    """
    if left_cols is None:
        left_cols = Q3_LEFT_COLUMNS
    if right_cols is None:
        right_cols = Q3_RIGHT_COLUMNS
    table, _report = materialise_join(
        left_tbl, right_tbl, left_index, right_index, join_valid,
        left_cols=left_cols, right_cols=right_cols,
        left_sources=left_sources, right_sources=right_sources,
        how="left")
    return table
