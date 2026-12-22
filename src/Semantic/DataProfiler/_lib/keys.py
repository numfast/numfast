# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""Table-level evidence: duplicate rows, candidate keys, functional deps.

Everything here is a HYPOTHESIS unless it was proved over all rows:
a sampled check can find a counter-example (which refutes) but can never
prove uniqueness. ``confirmed`` is therefore only ever True for a full-row
check, and every record carries its accuracy and confidence.

Rows are first grouped by a deterministic 64-bit hash (splitmix64 over the
raw bit patterns), then every hash group with more than one row is compared
on the ACTUAL values: a hash collision can only make the grouping coarser,
never invent a duplicate. Checks are O(rows) memory-bounded and independent
of the Python hash seed.
"""

import numpy as np

from . import provenance as P
from .stats import _mix64, _U64, _Distinct, _hash_u64

#: Rows verified value-by-value inside duplicate hash groups. Beyond it the
#: duplicate count is reported as hash-based rather than exact.
VERIFY_CAP = 1_000_000


def _col_hash(values):
    a = np.ascontiguousarray(values)
    if a.ndim > 1:
        # A column is a sequence of ROWS: a (n, k) tensor row is ONE value of
        # the column, so it hashes as one unit, never as k separate values.
        rows = a.reshape(a.shape[0], -1)
        return np.fromiter(
            (_Distinct._string_hash(
                repr(tuple(r.tolist())).encode("utf-8", "surrogatepass"))
             for r in rows), dtype=_U64, count=rows.shape[0])
    if a.dtype.kind in "fiub":
        # One shared lane-aware hash: float16/float32 are widened, never
        # reinterpreted pairwise (see stats._hash_u64).
        return _hash_u64(a)
    return np.fromiter((_Distinct._string_hash(
        str(v).encode("utf-8", "surrogatepass")) for v in a),
        dtype=_U64, count=a.size)


def row_hashes(columns, names=None):
    """One uint64 per row, combining the selected columns."""
    names = list(names) if names is not None else [c["name"] for c in columns]
    by_name = {c["name"]: c for c in columns}
    n = len(by_name[names[0]]["values"]) if names else 0
    h = np.full(n, 0x243F6A8885A308D3, dtype=_U64)
    for nm in names:
        h = _mix64(h ^ _col_hash(by_name[nm]["values"]))
    return h


def _row_tuples(columns, idx):
    """Python tuples of the actual row values at ``idx`` (verification)."""
    arrs = [c["values"][idx] for c in columns]
    out = []
    for i in range(len(idx)):
        row = []
        for a in arrs:
            v = a[i]
            if isinstance(v, np.ndarray):
                # A tensor row: the row itself is the value.
                row.append(tuple(v.tolist()))
            else:
                row.append(v.item() if hasattr(v, "item") else v)
        out.append(tuple(row))
    return out


def duplicate_rows(columns, row_count, *, sampled, population_rows):
    """Duplicate/unique row counts; exact for full rows when verifiable."""
    if not columns or row_count == 0:
        return {"duplicate_rows": P.exact(0, rows=row_count),
                "unique_rows": P.exact(0, rows=row_count)}
    h = row_hashes(columns)
    uniq, counts = np.unique(h, return_counts=True)
    del uniq
    dup_hash_rows = int(counts[counts > 1].sum())
    algorithm = "row-hash-64"
    exact = True
    if dup_hash_rows and row_count <= VERIFY_CAP:
        # Verify each multi-row hash group on the actual values.
        order = np.argsort(h, kind="stable")
        hs = h[order]
        dup_true = 0
        start = 0
        n = hs.size
        while start < n:
            stop = start + 1
            while stop < n and hs[stop] == hs[start]:
                stop += 1
            if stop - start > 1:
                rows = _row_tuples(columns, order[start:stop])
                dup_true += len(rows) - len(set(rows))
            start = stop
        algorithm = "row-hash-64+value-verified"
        dup_rows = dup_true
    else:
        dup_rows = dup_hash_rows
        if dup_hash_rows:
            exact = False
            algorithm = "row-hash-64 (verification cap exceeded)"
    unique_rows = row_count - dup_rows
    if sampled:
        share = dup_rows / max(1, row_count)
        return {"duplicate_rows": P.sampled(
                    int(round(share * population_rows)), rows=row_count,
                    population_rows=population_rows,
                    algorithm="row-hash-exact-over-sample",
                    note="the sample's duplicate share scaled to the "
                         "population is an estimate; the sample value is a "
                         "lower bound"),
                "unique_rows": P.sampled(
                    int(round((1 - share) * population_rows)), rows=row_count,
                    population_rows=population_rows,
                    algorithm="row-hash-exact-over-sample")}
    if exact:
        return {"duplicate_rows": P.exact(dup_rows, rows=row_count,
                                          algorithm=algorithm),
                "unique_rows": P.exact(unique_rows, rows=row_count,
                                       algorithm=algorithm)}
    return {"duplicate_rows": P.sampled(
                dup_rows, rows=row_count, population_rows=row_count,
                confidence=0.95, algorithm=algorithm,
                note="hash-based lower bound: rows with equal hashes were "
                     "not all value-verified"),
            "unique_rows": P.sampled(
                unique_rows, rows=row_count, population_rows=row_count,
                confidence=0.95, algorithm=algorithm)}


def _pair_unique_exact(a, b):
    """Exact uniqueness of (a, b) pairs by sorting, no hash assumptions."""
    order = np.lexsort((b, a))
    aa = a[order]
    bb = b[order]
    if aa.size < 2:
        return True
    same = (aa[1:] == aa[:-1]) & (bb[1:] == bb[:-1])
    return not bool(np.any(same))


def candidate_keys(columns, row_count, *, sampled, population_rows,
                   max_combo=2, max_candidates=16):
    """Columns/column pairs whose values are unique and non-null so far."""
    out = []
    if row_count == 0:
        return out
    singles = []
    for c in columns:
        vals = c["values"]
        if np.asarray(vals).ndim > 1:
            # A tensor row is not a scalar key: uniqueness of elements says
            # nothing about uniqueness of rows.
            continue
        validity = c.get("validity")
        nulls = 0 if validity is None else int(vals.size
                                             - np.count_nonzero(validity))
        if nulls == 0 and np.unique(vals).size == vals.size:
            singles.append(c["name"])
            out.append(_key_record([c["name"]], c["logical"], sampled,
                                   population_rows, row_count,
                                   reason="unique and non-null"))
    if max_combo >= 2:
        by = {c["name"]: c for c in columns}
        for i, a in enumerate(singles):
            for b in singles[i + 1:]:
                if len(out) >= max_candidates:
                    return out
                if _pair_unique_exact(by[a]["values"], by[b]["values"]):
                    out.append(_key_record(
                        [a, b], "composite", sampled, population_rows,
                        row_count, reason="composite unique (exact sort "
                                          "comparison)"))
    return out[:max_candidates]


def _key_record(names, logical, sampled, population_rows, rows, reason):
    return {
        "columns": list(names),
        "logical": logical,
        "reason": reason,
        "confirmed": not sampled,
        "status": "confirmed" if not sampled else "hypothesis",
        "accuracy": "exact" if not sampled else "sampled",
        "confidence": (1.0 if not sampled else
                       P.sample_confidence(rows, population_rows)),
        "rows": int(rows),
        "guaranteed": not sampled,
        "note": ("proved over all rows" if not sampled else
                 "no counter-example in the sample: NOT a proof of "
                 "uniqueness"),
    }


#: Exact FD checks run over at most this many rows; a larger population is
#: checked on a stratified subsample and the record says so.
FD_ROW_CAP = 200_000
FD_DET_CARD = 32
FD_MAX_PAIRS = 64


def functional_dependencies(columns, row_count, *, sampled,
                            population_rows, rng=None):
    """Hypotheses A -> B: every seen A value maps to exactly one B value.

    ``columns`` must already be the row set to check (a sample or the full
    rows). Determinants are columns with at most FD_DET_CARD distinct values
    (so the per-value masks stay cheap); the check itself is exact over the
    given rows.
    """
    if row_count == 0 or len(columns) < 2:
        return []
    out = []
    dets = []
    for c in columns:
        if np.asarray(c["values"]).ndim > 1:
            # A tensor column has no scalar determinant values.
            continue
        u = np.unique(c["values"])
        if u.size <= FD_DET_CARD:
            dets.append((int(u.size), c["name"], u))
    dets.sort(key=lambda t: (t[0], t[1]))
    by = {c["name"]: c for c in columns}
    for _card, det, uniq in dets:
        av = by[det]["values"]
        for b in columns:
            if b["name"] == det or len(out) >= FD_MAX_PAIRS:
                continue
            bv = b["values"]
            holds = True
            for u in uniq:
                mask = av == u
                if np.unique(bv[mask]).size > 1:
                    holds = False
                    break
            if not holds:
                continue
            out.append({
                "determinant": det, "dependent": b["name"],
                "confirmed": not sampled, "status":
                "confirmed" if not sampled else "hypothesis",
                "accuracy": "exact" if not sampled else "sampled",
                "confidence": (1.0 if not sampled else
                               P.sample_confidence(row_count,
                                                   population_rows)),
                "rows": int(row_count),
                "note": ("every determinant value had one dependent value "
                         "over all rows" if not sampled else
                         "no counter-example in the sample; a hidden "
                         "multi-valued determinant is still possible"),
            })
    return out


__all__ = ["row_hashes", "duplicate_rows", "candidate_keys",
           "functional_dependencies", "FD_ROW_CAP"]
