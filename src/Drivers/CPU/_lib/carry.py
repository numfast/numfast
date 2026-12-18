# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""ColumnCarry: primary internal groupby result (spec DELTA result-path).

ukeys (int64 sorted) + counts (int64) + sums per column (int64/float64).
`counts` is the group-set size (the key-valid rows of each group) and is
shared; when measure columns carry NULLs each one counts its OWN valid rows,
so those counts are kept per column and read back through counts_of(col).
Mean is always derived sum/count (vectorized, cached) — never a second pass,
never a per-key Python stage.
Python dict is explicit compatibility materialization only (to_dict_*),
never built on the hot path unless the caller asks for result='dict'.

STANDALONE module: numpy stdlib only, no Builder/Extension imports
(NO INTERNAL IMPORTS rule). Materializers are the proven _dict_* shapes
(same output, same Python scalar types); threads>1 chunks the key range
for compat builds where the caller needs dicts at scale.
"""

import numpy as np
from concurrent.futures import ThreadPoolExecutor


class ColumnCarry:
    """Columnar groupby result: ukeys/counts/sums, mean derived."""

    __slots__ = ("_keys", "_ukeys", "counts", "_counts_d", "sums", "_means",
                 "mins", "maxs", "_vars", "_stds")

    def __init__(self, ukeys, counts, sums, mins=None, maxs=None, counts_d=None,
                 vars=None):
        self._keys, self._ukeys = _key_store(ukeys)
        self.counts = np.ascontiguousarray(np.asarray(counts, dtype=np.int64))
        self._counts_d = ({c: np.ascontiguousarray(np.asarray(n, dtype=np.int64))
                           for c, n in (counts_d or {}).items()})
        self.sums = {c: np.ascontiguousarray(np.asarray(s)) for c, s in sums.items()}
        self._means = {}
        self.mins = ({c: np.ascontiguousarray(np.asarray(s))
                      for c, s in (mins or {}).items()})
        self.maxs = ({c: np.ascontiguousarray(np.asarray(s))
                      for c, s in (maxs or {}).items()})
        self._vars = ({c: np.ascontiguousarray(np.asarray(v, dtype=np.float64))
                       for c, v in (vars or {}).items()})
        self._stds = {}

    @property
    def ukeys(self):
        """Group keys as int64: 1-D for a packed key column, (ngroups,
        ncols) for a composite tuple key.

        The 2-D form is built on FIRST ACCESS only (ngroups reads it,
        the dict materializers never do), so a result='carry' hot path
        that only touches counts/sums/means pays nothing for it.
        """
        uk = self._ukeys
        if uk is None:
            uk = self._ukeys = np.ascontiguousarray(
                np.asarray(self._keys, dtype=np.int64))
        return uk

    @property
    def ngroups(self):
        return int(self.ukeys.shape[0])

    def counts_of(self, col):
        """The count lane of ONE measure column, in that column's own terms.

        `counts` is the group-set size: the number of key-valid rows in each
        group, and it is therefore ONE array for the whole carry. That is the
        right answer for a measure column with no NULLs, and for no others: a
        group where one column has NULLs counts each column over its OWN
        valid rows, and those counts differ per column. Columns without a
        per-column lane fall back to the shared array -- same object, so
        nothing is recomputed and a no-NULL carry behaves exactly as before.
        """
        n = self._counts_d.get(col)
        return self.counts if n is None else n

    def means(self, col):
        """Derived mean sums/counts (vectorized f64, cached per column).

        A group with no valid row for THIS column has count 0, and its mean
        is NaN -- an empty mean, never a divide warning. Counts are >= 1 for
        every group otherwise, so this never fires on a carry without
        per-column counts.
        """
        m = self._means.get(col)
        if m is None:
            n = self.counts_of(col)
            s = self.sums[col].astype(np.float64)
            m = np.full(s.shape, np.nan, dtype=np.float64)
            np.divide(s, n, out=m, where=n > 0)
            self._means[col] = m = np.ascontiguousarray(m)
        return m

    def variance(self, col):
        """Per-group variance, ddof already applied by the Rust kernel.

        NaN for an empty group or count <= ddof. A column with no var lane
        is a programming error, never a silent 0.
        """
        v = self._vars.get(col)
        if v is None:
            raise ValueError(
                f"ColumnCarry has no variance lane for {col!r} "
                f"(lanes: {sorted(self._vars)})")
        return v

    def stddev(self, col):
        """sqrt of the variance lane (vectorized f64, cached per column)."""
        s = self._stds.get(col)
        if s is None:
            self._stds[col] = s = np.ascontiguousarray(np.sqrt(self.variance(col)))
        return s

    # ---- explicit compatibility materialization (dict shapes) ----

    def to_dict_flat(self, op, threads=1):
        """{key: scalar} for op in sum/count/mean/min/max/var/std (groupby legacy shape)."""
        col = _flat_col(self)
        if op == "count":
            return _dict_from_cols(self._keys, self.counts_of(col), None, None,
                                   "count", threads)
        if op in ("mean", "var", "std"):
            lane = (self.means(col) if op == "mean"
                    else self.variance(col) if op == "var"
                    else self.stddev(col))
            return _dict_from_cols(self._keys, self.counts_of(col), None,
                                   lane, "mean", threads)
        if op == "min":
            return _dict_from_cols(self._keys, self.counts_of(col), self.mins[col],
                                   None, "sum", threads)
        if op == "max":
            return _dict_from_cols(self._keys, self.counts_of(col), self.maxs[col],
                                   None, "sum", threads)
        return _dict_from_cols(self._keys, self.counts_of(col), self.sums[col],
                               None, "sum", threads)

    def to_dict_single(self, col, ops, threads=1):
        """{key: {op: val}} (groupby_multi single-column legacy shape)."""
        counts = self.counts_of(col)
        mins = self.mins.get(col) if "min" in ops else None
        maxs = self.maxs.get(col) if "max" in ops else None
        vars_ = self.variance(col) if "var" in ops else None
        stds = self.stddev(col) if "std" in ops else None
        if mins is None and maxs is None and vars_ is None and stds is None:
            return _dict_single_from(self._keys, counts,
                                     self.sums[col],
                                     self.means(col) if "mean" in ops else None,
                                     ops, threads)
        return _dict_single_minmax(self._keys, counts,
                                   self.sums.get(col),
                                   self.means(col) if "mean" in ops else None,
                                   mins, maxs, ops, threads,
                                   vars_=vars_, stds=stds)

    def to_dict_multi(self, cols, ops_map, threads=1):
        """{key: {col: {op: val}}} (groupby_multi legacy shape)."""
        counts_list = [self.counts_of(c) for c in cols]
        if not any("min" in ops_map[c] or "max" in ops_map[c]
                   or "var" in ops_map[c] or "std" in ops_map[c] for c in cols):
            sums_list = [self.sums[c] for c in cols]
            means_list = [self.means(c) if "mean" in ops_map[c] else None
                          for c in cols]
            return _dict_multi_from(self._keys, counts_list, cols, sums_list,
                                    means_list, ops_map, threads)
        return _dict_multi_minmax(self._keys, counts_list, cols, ops_map,
                                  self.sums, self._means_lazy(cols, ops_map),
                                  self.mins, self.maxs, threads,
                                  vars_d=self._vars,
                                  stds_d=self._stds_lazy(cols, ops_map))

    def _means_lazy(self, cols, ops_map):
        return [self.means(c) if "mean" in ops_map[c] else None
                for c in cols]

    def _stds_lazy(self, cols, ops_map):
        return {c: self.stddev(c) for c in cols if "std" in ops_map[c]}


def _key_store(ukeys):
    """(keys, int64 array or None): the one place the two key layouts meet.

    Packed key column: an int64 array (1-D). That array IS the vector
    representation, and tolist() on it gives the scalar int keys the
    dict lanes have always produced -- so it is kept as is (same object
    for both slots, zero extra alloc) and the dict materializers keep
    paying exactly one tolist() per call, as before.

    Composite tuple key: groupindex already produced the Python
    list[tuple]. That list IS the key representation, so it is kept
    verbatim (shallow copy, no per-tuple rebuild) and the int64
    (ngroups, ncols) view is deferred to first `ukeys` access. A tuple
    carry therefore pays nothing for a representation it may never ask
    for -- which is the whole point of result='carry'.
    """
    if isinstance(ukeys, np.ndarray):
        a = np.ascontiguousarray(np.asarray(ukeys, dtype=np.int64))
        return a, a
    return list(ukeys), None


def _key_list(keys):
    """Python key list from a carry's key store (both key layouts).

    Packed: int64 array -> tolist(), scalar int keys. Composite: the
    verbatim list[tuple], returned as is. A 2-D int64 array (a caller
    that resolved `ukeys` and handed the array back) becomes a list of
    tuples, so no key path can produce an unhashable list.
    """
    if isinstance(keys, list):
        return keys
    kl = keys.tolist()
    return list(map(tuple, kl)) if kl and isinstance(kl[0], list) else kl


def _flat_col(carry):
    """The one measure column of a flat carry, whatever lane it came from.

    The flat shapes have no column in the key, so they are only well defined
    while exactly one column contributed a sum, a min, a max or a var lane.
    A var/std-only carry deliberately has no sum lane (the accumulator pass
    is skipped), so the variance lane is part of the column set. A multi-
    measure carry has no single answer -- that is the whole point of
    counts_of -- so it is refused here rather than answered with whichever
    array happens to be first.
    """
    cols = (set(carry.sums) | set(carry.mins) | set(carry.maxs)
            | set(carry._vars))
    if len(cols) != 1:
        raise ValueError(
            "ColumnCarry.to_dict_flat needs single-column carry, "
            f"got {sorted(cols)}")
    return next(iter(cols))


def _chunks(n, threads):
    threads = max(1, min(int(threads), n or 1))
    bounds = np.linspace(0, n, threads + 1).astype(np.int64)
    return [(int(bounds[i]), int(bounds[i + 1])) for i in range(threads)
            if int(bounds[i + 1]) > int(bounds[i])]


def _dict_from_cols(ukeys, counts, sums, means, op, threads):
    """Flat {key: scalar}: tolist slices + zip (proven shape)."""
    kl = _key_list(ukeys)
    if threads == 1:
        if op == "count":
            cl = counts.tolist()
            return {k: c for k, c in zip(kl, cl)}
        if op == "mean":
            ml = list(means.tolist())
            return {k: float(m) for k, m in zip(kl, ml)}
        sl = sums.tolist()
        return {k: s for k, s in zip(kl, sl)}
    rng = _chunks(len(kl), threads)
    with ThreadPoolExecutor(max_workers=len(rng)) as ex:
        if op == "count":
            parts = list(ex.map(
                lambda b: {k: c for k, c in
                           zip(kl[b[0]:b[1]], counts[b[0]:b[1]].tolist())},
                rng))
        elif op == "mean":
            parts = list(ex.map(
                lambda b: {k: float(m) for k, m in
                           zip(kl[b[0]:b[1]], means[b[0]:b[1]].tolist())},
                rng))
        else:
            parts = list(ex.map(
                lambda b: {k: s for k, s in
                           zip(kl[b[0]:b[1]], sums[b[0]:b[1]].tolist())},
                rng))
    res = {}
    for p in parts:
        res.update(p)
    return res


def _dict_single_from(ukeys, counts, sums, means, ops, threads):
    """Single-column {key: {op: val}} (proven shape)."""
    kl = _key_list(ukeys)
    want_sum, want_count, want_mean = ("sum" in ops, "count" in ops,
                                      "mean" in ops)
    if threads == 1:
        sl = sums.tolist() if want_sum else None
        cl = counts.tolist() if want_count else None
        ml = list(means.tolist()) if want_mean else None
        n = len(kl)
        if want_sum and want_count and want_mean:
            return {kl[i]: {"sum": sl[i], "count": cl[i], "mean": ml[i]}
                    for i in range(n)}
        if want_sum and want_count:
            return {kl[i]: {"sum": sl[i], "count": cl[i]} for i in range(n)}
        if want_sum and want_mean:
            return {kl[i]: {"sum": sl[i], "mean": ml[i]} for i in range(n)}
        if want_count and want_mean:
            return {kl[i]: {"count": cl[i], "mean": ml[i]} for i in range(n)}
        if want_sum:
            return {kl[i]: {"sum": sl[i]} for i in range(n)}
        if want_count:
            return {kl[i]: {"count": cl[i]} for i in range(n)}
        return {kl[i]: {"mean": ml[i]} for i in range(n)}
    rng = _chunks(len(kl), threads)

    def _one(b):
        a, e = b
        sl = sums[a:e].tolist() if want_sum else None
        cl = counts[a:e].tolist() if want_count else None
        ml = means[a:e].tolist() if want_mean else None
        kk = kl[a:e]
        out = {}
        for i, k in enumerate(kk):
            sub = {}
            if want_sum:
                sub["sum"] = sl[i]
            if want_count:
                sub["count"] = cl[i]
            if want_mean:
                sub["mean"] = ml[i]
            out[k] = sub
        return out

    with ThreadPoolExecutor(max_workers=len(rng)) as ex:
        parts = list(ex.map(_one, rng))
    res = {}
    for p in parts:
        res.update(p)
    return res


def _count_lists(counts_list):
    """tolist() each column's count lane, sharing one call when they are the
    same array. The shared object is the no-NULL / single-measure case and
    the overwhelmingly common one, so it keeps costing exactly one tolist."""
    first = counts_list[0] if counts_list else None
    shared = first.tolist() if first is not None and all(
        c is first for c in counts_list) else None
    return [shared if shared is not None else c.tolist() for c in counts_list]


def _dict_multi_from(ukeys, counts_list, cols, sums_list, means_list, ops_map,
                     threads):
    """Multi-column {key: {col: {op: val}}}: columns tolist once, one pass."""
    kl = _key_list(ukeys)
    if threads == 1:
        cl = _count_lists(counts_list)
        col_data = []
        for j, (c, sums, means) in enumerate(zip(cols, sums_list, means_list)):
            ops = ops_map[c]
            sl = sums.tolist() if "sum" in ops else None
            ml = list(means.tolist()) if means is not None else None
            col_data.append((c, sl, ml, cl[j], ops))
        n = len(kl)
        res = {}
        for i in range(n):
            cell = {}
            for c, sl, ml, clj, ops in col_data:
                sub = {}
                if "sum" in ops:
                    sub["sum"] = sl[i]
                if "count" in ops:
                    sub["count"] = clj[i]
                if "mean" in ops:
                    sub["mean"] = ml[i]
                cell[c] = sub
            res[kl[i]] = cell
        return res
    rng = _chunks(len(kl), threads)

    def _one(b):
        a, e = b
        cl = [c.tolist() for c in (x[a:e] for x in counts_list)]
        col_data = []
        for j, (c, sums, means) in enumerate(zip(cols, sums_list, means_list)):
            ops = ops_map[c]
            sl = sums[a:e].tolist() if "sum" in ops else None
            ml = means[a:e].tolist() if means is not None else None
            col_data.append((c, sl, ml, cl[j], ops))
        kk = kl[a:e]
        out = {}
        for i, k in enumerate(kk):
            cell = {}
            for c, sl, ml, clj, ops in col_data:
                sub = {}
                if "sum" in ops:
                    sub["sum"] = sl[i]
                if "count" in ops:
                    sub["count"] = clj[i]
                if "mean" in ops:
                    sub["mean"] = ml[i]
                cell[c] = sub
            out[k] = cell
        return out

    with ThreadPoolExecutor(max_workers=len(rng)) as ex:
        parts = list(ex.map(_one, rng))
    res = {}
    for p in parts:
        res.update(p)
    return res


def _dict_single_minmax(ukeys, counts, sums, means, mins, maxs, ops,
                        threads, vars_=None, stds=None):
    """Single-column {key: {op: val}} with min/max/var/std lanes."""
    kl = _key_list(ukeys)
    sl = sums.tolist() if sums is not None and "sum" in ops else None
    cl = counts.tolist() if "count" in ops else None
    ml = list(means.tolist()) if means is not None else None
    nl = mins.tolist() if mins is not None else None
    xl = maxs.tolist() if maxs is not None else None
    vl = vars_.tolist() if vars_ is not None else None
    tl = stds.tolist() if stds is not None else None
    res = {}
    for i in range(len(kl)):
        sub = {}
        if "sum" in ops:
            sub["sum"] = sl[i]
        if "count" in ops:
            sub["count"] = cl[i]
        if "mean" in ops:
            sub["mean"] = ml[i]
        if "min" in ops:
            sub["min"] = nl[i]
        if "max" in ops:
            sub["max"] = xl[i]
        if "var" in ops:
            sub["var"] = vl[i]
        if "std" in ops:
            sub["std"] = tl[i]
        res[kl[i]] = sub
    return res


def _dict_multi_minmax(ukeys, counts_list, cols, ops_map, sums_d, means_list,
                       mins_d, maxs_d, threads, vars_d=None, stds_d=None):
    """Multi-column {key: {col: {op: val}}} with min/max/var/std lanes."""
    kl = _key_list(ukeys)
    cl = _count_lists(counts_list)
    vars_d = vars_d or {}
    stds_d = stds_d or {}
    col_data = []
    for j, (c, means) in enumerate(zip(cols, means_list)):
        ops = ops_map[c]
        sl = sums_d[c].tolist() if c in sums_d and "sum" in ops else None
        ml = list(means.tolist()) if means is not None else None
        nl = mins_d[c].tolist() if c in mins_d and "min" in ops else None
        xl = maxs_d[c].tolist() if c in maxs_d and "max" in ops else None
        vl = vars_d[c].tolist() if c in vars_d and "var" in ops else None
        tl = stds_d[c].tolist() if c in stds_d and "std" in ops else None
        col_data.append((c, sl, ml, cl[j], nl, xl, vl, tl, ops))
    res = {}
    for i in range(len(kl)):
        cell = {}
        for c, sl, ml, clj, nl, xl, vl, tl, ops in col_data:
            sub = {}
            if "sum" in ops:
                sub["sum"] = sl[i]
            if "count" in ops:
                sub["count"] = clj[i]
            if "mean" in ops:
                sub["mean"] = ml[i]
            if "min" in ops:
                sub["min"] = nl[i]
            if "max" in ops:
                sub["max"] = xl[i]
            if "var" in ops:
                sub["var"] = vl[i]
            if "std" in ops:
                sub["std"] = tl[i]
            cell[c] = sub
        res[kl[i]] = cell
    return res
