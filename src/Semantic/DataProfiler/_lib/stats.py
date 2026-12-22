# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""Per-column profiling state: one pass, bounded memory, mergeable.

``ColumnState.add(values, validity)`` consumes one batch; ``finalize()``
turns the accumulated state into a JSON-safe column profile. The same state
serves a whole in-memory column (one batch) and a stream (many batches), so
a fast sample-based profile and a full streaming profile are the same
algorithm over different row sets.

Exactness is a property of the row set, not of the code: min/max/sums/counts
are exact OVER THE SEEN ROWS; when the seen rows are a sample, the record is
labelled ``sampled`` (see provenance.py) and its confidence is a heuristic
band. Distinct counts and heavy hitters are exact while they fit their caps
and estimates beyond them -- the record says which.

Text is handled in both carriers: a NumFast TEXT column (int32 codes plus a
sorted-unique dictionary) and a foreign UTF-8 column (object/str array). For
the dictionary carrier the value bytes are counted from the dictionary
itself, never by materialising N strings.
"""

import hashlib
import math
from collections import Counter

import numpy as np

from . import provenance as P
from .sampling import Reservoir

#: Default caps. They bound memory, not correctness: crossing one turns the
#: affected statistic into an estimate that says so.
MAX_DISTINCT = 100_000
TOP_K = 10
QUANTILE_SAMPLE = 8192
HLL_P = 14

#: Distinct values published in the profile for key/relation checks. Above
#: it the list is omitted (the count is still reported).
MAX_VALUE_LIST = 1024

_UNSET = object()

#: Text length histogram edges (bytes). One bucket per band plus an overflow
#: bucket; exact counts over the seen rows.
LEN_EDGES = (0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 1024, 4096)


def _len_histogram(lengths, weights=None):
    if lengths is None or len(lengths) == 0:
        return [0] * len(LEN_EDGES)
    h = np.histogram(lengths, bins=list(LEN_EDGES) + [np.inf],
                     weights=weights)[0]
    return [int(x) for x in h]


def _len_bands():
    return [f"{lo}-{hi - 1}" if hi != np.inf else f">={lo}"
            for lo, hi in zip(LEN_EDGES, list(LEN_EDGES[1:]) + [np.inf])]


#: Quantile probabilities published per numeric column, with their labels.
QUANTILE_PROBS = (("p01", 0.01), ("p25", 0.25), ("p50", 0.50),
                  ("p75", 0.75), ("p99", 0.99))


def _lerp_quantile(a, b, t):
    """Linear interpolation between two FINITE values without overflow.

    The textbook ``a + t * (b - a)`` is exact in real arithmetic but
    ``b - a`` overflows for two finite extremes (``1e308 - -1e308`` is
    2e308, beyond the float64 range) and turns a perfectly representable
    convex combination into +-inf. ``(1 - t) * a + t * b`` keeps every
    intermediate bounded by ``max(|a|, |b|)``: a quantile is always a
    convex combination of the data, so it is representable whenever the
    data is. The final clamp absorbs last-ulp rounding.
    """
    if t <= 0.0:
        return a
    if t >= 1.0:
        return b
    v = (1.0 - t) * a + t * b
    lo, hi = (a, b) if a <= b else (b, a)
    if not math.isfinite(v):
        return hi if t >= 0.5 else lo
    return min(max(v, lo), hi)


def _linear_quantiles(values, probs=QUANTILE_PROBS):
    """Quantiles of ``values`` with numpy's default ``linear`` semantics.

    Same position rule as ``np.quantile(..., method="linear")`` --
    ``(n - 1) * p`` -- but interpolated with :func:`_lerp_quantile`, so an
    extreme finite span cannot produce a non-finite result. Returns
    ``(quantiles, unrepresentable)``: a label maps to a finite float, or
    to None and is listed in ``unrepresentable`` when no finite float64
    can carry it (never with finite data, but the caller must not label
    such a record exact).
    """
    s = np.sort(np.asarray(values, dtype=np.float64))
    n = int(s.size)
    out = {}
    bad = []
    for label, p in probs:
        if n == 0:
            out[label] = None
            bad.append(label)
            continue
        pos = p * (n - 1)
        i = int(np.floor(pos))
        j = min(i + 1, n - 1)
        v = _lerp_quantile(float(s[i]), float(s[j]), float(pos - i))
        if math.isfinite(v):
            out[label] = v
        else:
            out[label] = None
            bad.append(label)
    return out, bad


_U64 = np.uint64


def _mix64(a):
    """splitmix64 finalizer over a uint64 array (deterministic hash)."""
    z = np.asarray(a, dtype=_U64) + _U64(0x9E3779B97F4A7C15)
    z = (z ^ (z >> _U64(30))) * _U64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> _U64(27))) * _U64(0x94D049BB133111EB)
    return z ^ (z >> _U64(31))


def _hash_u64(values):
    """Deterministic uint64 hash, one per element, for any first-class lane.

    Floats are widened to float64 before hashing instead of viewing the raw
    lane: ``float32.view(uint64)`` reinterprets PAIRS of lanes and refuses an
    odd element count, and float16 is not 8 bytes at all. -0.0 is
    canonicalised to 0.0 so values that compare equal also hash equal.
    """
    a = np.ascontiguousarray(values)
    if a.dtype.kind == "f":
        f = a.astype(np.float64)
        f = np.where(f == 0.0, 0.0, f)
        return _mix64(f.view(_U64))
    if a.dtype.kind == "b":
        return _mix64(a.astype(_U64))
    if a.dtype.kind in "iu":
        return _mix64(a.astype(np.int64).view(_U64))
    raise TypeError(f"cannot hash dtype {a.dtype}")


class _Hll:
    """HyperLogLog with a fixed seed-free hash (the caller supplies hashes)."""

    def __init__(self, p=HLL_P):
        self.p = int(p)
        self.m = 1 << self.p
        self.regs = bytearray(self.m)

    @classmethod
    def from_hashes(cls, hashes, p=HLL_P):
        self = cls(p)
        self.add_hashes(hashes)
        return self

    def add_hashes(self, hashes):
        h = np.asarray(hashes, dtype=_U64)
        if h.size == 0:
            return
        idx = (h >> _U64(64 - self.p)).astype(np.int64)
        rest = h << _U64(self.p)
        # rank = number of leading zeros in the remaining bits + 1
        rank = np.ones(h.size, dtype=np.int64)
        bits = np.zeros(h.size, dtype=np.int64)
        live = rest != 0
        for bi in range(64 - self.p):
            bit = ((rest >> _U64(63 - bi)) & _U64(1)).astype(np.int64)
            live = live & (bit == 0)
            bits += live
        rank += bits
        for i, r in zip(idx.tolist(), rank.tolist()):
            if r > self.regs[i]:
                self.regs[i] = r

    def count(self):
        m = self.m
        regs = np.frombuffer(bytes(self.regs), dtype=np.uint8)
        hist = np.bincount(regs)
        # Standard HLL estimator: E = alpha_m * m^2 / sum(2^-M[j]) with
        # alpha_m = 0.7213 / (1 + 1.079/m) for m >= 128. Without alpha_m the
        # estimate is biased high (about 40% at 200k distinct for p=14).
        # Empty registers contribute 2^-0 = 1 each, so they belong in the
        # sum: leaving them out hides the linear-counting regime below.
        alpha = 0.7213 / (1.0 + 1.079 / float(m))
        zeros = int(hist[0]) if hist.size else m
        denom = zeros + float(sum(hist[r] * 2.0 ** (-r)
                                  for r in range(1, len(hist))))
        E = alpha * m * m / denom
        if E <= 2.5 * m:
            # Small-range correction: linear counting over the empty
            # registers when the raw estimate is in the linear regime.
            if zeros:
                E = m * math.log(m / float(zeros))
        elif E > (1 << 64) / 30.0:
            E = -(1 << 64) * math.log(1.0 - E / (1 << 64))
        return int(round(E))


class _Distinct:
    """Exact value set up to a cap, then HLL (value is then an estimate).

    While exact, the ACTUAL values are kept (not only hashes), so the profile
    can publish a bounded distinct-value list for key/relation checks.
    """

    def __init__(self, cap=MAX_DISTINCT):
        self.cap = int(cap)
        # value -> occurrences, kept while exact: the occurrence counts are
        # what a richness estimator (Chao1) needs on a sample.
        self.exact = {}
        self.hashes = []
        self.hll = None

    def _overflow(self):
        self.hll = _Hll.from_hashes(np.array(self.hashes, dtype=_U64))

    @staticmethod
    def _string_hash(k):
        return int.from_bytes(
            hashlib.blake2b(k, digest_size=8, person=b"nfprof").digest(),
            "little")

    def add_u64(self, values):
        h = _hash_u64(values)
        if self.hll is not None:
            self.hll.add_hashes(h)
            return
        uniq, counts = np.unique(values, return_counts=True)
        for v, cnt in zip(uniq.tolist(), counts.tolist()):
            if v in self.exact:
                self.exact[v] += int(cnt)
                continue
            self.exact[v] = int(cnt)
            arr = np.asarray([v])
            if arr.dtype.kind in "iufb":
                self.hashes.append(int(_hash_u64(arr)[0]))
            else:
                self.hashes.append(self._string_hash(repr(v).encode()))
        if len(self.exact) > self.cap:
            self._overflow()

    def add_strings(self, values):
        for s in values:
            self.add_string_weighted(s, 1)

    def add_string_weighted(self, s, count):
        """Add ``count`` occurrences of one string without a per-row loop."""
        b = str(s).encode("utf-8", "surrogatepass")
        if self.hll is not None:
            self.hll.add_hashes(np.array([self._string_hash(b)], dtype=_U64))
            return
        n = int(count)
        if b in self.exact:
            self.exact[b] += n
            return
        self.exact[b] = n
        self.hashes.append(self._string_hash(b))
        if len(self.exact) > self.cap:
            self._overflow()

    def count(self):
        if self.hll is None:
            return len(self.exact), True
        return self.hll.count(), False

    def singletons_doubletons(self):
        """(f1, f2) of the exact sample, or (0, 0) when estimated."""
        if self.hll is not None:
            return 0, 0
        f1 = sum(1 for c in self.exact.values() if c == 1)
        f2 = sum(1 for c in self.exact.values() if c == 2)
        return int(f1), int(f2)

    def values(self):
        """Exact distinct values (strings decoded), or None when estimated."""
        if self.hll is not None:
            return None
        out = []
        for v in self.exact:
            if isinstance(v, bytes):
                out.append(v.decode("utf-8", "replace"))
            elif hasattr(v, "item"):
                out.append(v.item())
            else:
                out.append(v)
        return out


class _TopK:
    """Bounded heavy hitters: exact Counter until the cap, then a stated drop."""

    def __init__(self, k=TOP_K, cap=4096):
        self.k = int(k)
        self.cap = int(cap)
        self.counter = Counter()
        self.dropped = 0
        self.overflow = False

    def add(self, keys):
        self.counter.update(keys)
        self._trim()

    def add_weighted(self, key, count):
        """Add ``count`` occurrences of one key (used when folding domains)."""
        self.counter[key] += int(count)
        self._trim()

    def _trim(self):
        if len(self.counter) > self.cap:
            self.overflow = True
            keep = self.counter.most_common(max(self.k * 4, self.k))
            self.dropped += len(self.counter) - len(keep)
            self.counter = Counter(dict(keep))

    def top(self):
        return [{"value": k, "count": int(c)}
                for k, c in self.counter.most_common(self.k)]


def _dict_lengths(dictionary):
    """(byte lengths per value, total bytes) without building D strings."""
    if dictionary is None:
        return None, 0
    if hasattr(dictionary, "offsets") and hasattr(dictionary, "utf8_data"):
        offs = np.asarray(dictionary.offsets, dtype=np.int64)
        d = int(getattr(dictionary, "d", offs.size - 1))
        if offs.size < d + 1:
            return None, 0
        return np.diff(offs[:d + 1]), int(offs[d])
    lens = np.fromiter((len(str(s).encode("utf-8", "surrogatepass"))
                        for s in dictionary), dtype=np.int64,
                       count=len(dictionary))
    return lens, int(lens.sum()) if lens.size else 0


class ColumnState:
    """One column's profiling state over one row set (sample or full)."""

    def __init__(self, name, logical, *, max_distinct=MAX_DISTINCT,
                 top_k=TOP_K, quantile_rows=QUANTILE_SAMPLE, seed=42,
                 stream=0, dictionary=None):
        self.name = str(name)
        self.logical = str(logical)
        self.seed = int(seed)
        self.stream = int(stream)
        self.dictionary = dictionary
        self.rows = 0
        self.nulls = 0
        self.nan = 0
        self.bytes_in = 0
        # numeric: Welford (count, mean, M2) -- stable under any shift, so a
        # variance is never E[x^2] - E[x]^2 cancelled at 1e9
        self.min = None
        self.max = None
        self._n = 0
        self._mean = 0.0
        self._m2 = 0.0
        self.zeros = 0
        self.negatives = 0
        self.integral = True
        # order / runs
        self._prev = _UNSET
        self.transitions = 0
        self.non_decreasing = True
        self.non_increasing = True
        self.strict_increasing = True
        self.strict_decreasing = True
        # bool
        self.true_count = 0
        self.false_count = 0
        # text
        self.text_min_len = None
        self.text_max_len = None
        self.text_bytes = 0
        self.len_hist = np.zeros(len(LEN_EDGES), dtype=np.int64)
        self.code_counts = None
        self.text_switched = False
        # estimators
        self.distinct = _Distinct(max_distinct)
        self.top = _TopK(top_k)
        self._qcap = int(quantile_rows)
        self._qres = Reservoir(self._qcap, seed=seed, stream=stream)
        self._steps = []
        self._step_cap = int(quantile_rows)
        self._prev_ts = None
        self.ts_duplicates = 0
        self.ts_out_of_order = 0

    # -- ingest ---------------------------------------------------------
    def add(self, values, validity=None):
        values = np.asarray(values)
        # A column is a sequence of ROWS: a (n, k) tensor column has n rows,
        # not n*k. The validity mask and the row counter are per row.
        n = int(values.shape[0]) if values.ndim else int(values.size)
        if n == 0:
            return
        self.rows += n
        self.bytes_in += int(values.nbytes)
        if validity is not None:
            validity = np.asarray(validity, dtype=bool)
            if validity.size != n:
                raise ValueError(
                    f"profiler: column '{self.name}' validity has "
                    f"{validity.size} entries for {n} values")
            self.nulls += int(n - np.count_nonzero(validity))
            keep = validity
        else:
            keep = np.ones(n, dtype=bool)
        if self.logical in ("int32", "int64", "float32", "float64",
                            "timestamp", "int8", "int16", "uint8", "uint16",
                            "uint32", "uint64", "float16"):
            self._add_numeric(values, keep)
        elif self.logical == "bool":
            self._add_bool(values, keep)
        elif self.logical == "text":
            self._add_text(values, keep)
        else:
            # opaque/binary/tensor: structural facts only
            self.distinct.add_strings(
                [repr(v) for v in values[keep][: min(int(keep.sum()),
                                                    10_000)]])
        self._add_runs(values, keep)

    def _add_numeric(self, values, keep):
        v = values[keep]
        if v.size == 0:
            return
        if v.dtype.kind == "f":
            finite = np.isfinite(v)
            self.nan += int(v.size - np.count_nonzero(finite))
            v = v[finite]
            if v.size == 0:
                return
            self.integral = self.integral and bool(np.all(v == np.rint(v)))
        lo = v.min()
        hi = v.max()
        lo = lo.item() if hasattr(lo, "item") else lo
        hi = hi.item() if hasattr(hi, "item") else hi
        self.min = lo if self.min is None else (lo if lo < self.min else self.min)
        self.max = hi if self.max is None else (hi if hi > self.max else self.max)
        f = v.astype(np.float64)
        n_b = int(f.size)
        # Block mean without an intermediate overflow: f.mean() sums the raw
        # values, which is inf for values near +-1e308 even though the true
        # mean is bounded by max|f|.
        scale = float(np.max(np.abs(f)))
        mean_b = scale * float(np.mean(f / scale)) if scale else 0.0
        # Welford merge. A variance beyond the float64 range (values near
        # +-1e308) saturates to inf instead of raising: _finalize_numeric
        # then reports std as null with a note, never as a fake finite value.
        with np.errstate(over="ignore", invalid="ignore"):
            m2_b = float(np.sum((f - mean_b) ** 2))
            n_old = self._n
            n_new = n_old + n_b
            if n_old:
                delta = mean_b - self._mean
                self._m2 += m2_b + delta * delta * (n_old * n_b / n_new)
            else:
                # n_old == 0: the merge correction is exactly zero. Computing
                # it anyway is inf * 0 = NaN when delta**2 overflows, and a
                # NaN M2 used to finalize as std 0.0 labelled exact.
                self._m2 += m2_b
            # Weighted mean: mean_old + delta * share would be inf when the
            # two means have opposite signs near 1e308, although the true
            # mean is bounded by max|f|.
            self._mean = (self._mean * (n_old / n_new)
                          + mean_b * (n_b / n_new))
            if not math.isfinite(self._mean):
                # Last-ulp rounding past the float range: a mean can never
                # exceed the data's largest magnitude.
                bound = max(abs(self.min or 0.0), abs(self.max or 0.0))
                self._mean = math.copysign(bound, self._mean)
        self._n = n_new
        self.zeros += int(np.count_nonzero(v == 0))
        self.negatives += int(np.count_nonzero(v < 0))
        self.non_decreasing = self.non_decreasing and bool(
            np.all(v[1:] >= v[:-1]))
        self.non_increasing = self.non_increasing and bool(
            np.all(v[1:] <= v[:-1]))
        self.strict_increasing = self.strict_increasing and bool(
            np.all(v[1:] > v[:-1]))
        self.strict_decreasing = self.strict_decreasing and bool(
            np.all(v[1:] < v[:-1]))
        self.distinct.add_u64(v)
        if self.logical == "timestamp":
            if self._prev_ts is not None:
                self.ts_out_of_order += int(v[0] < self._prev_ts)
            diffs = np.diff(v.astype(np.int64))
            self.ts_duplicates += int(np.count_nonzero(diffs == 0))
            self.ts_out_of_order += int(np.count_nonzero(diffs < 0))
            if diffs.size and len(self._steps) < self._step_cap:
                take = min(self._step_cap - len(self._steps), diffs.size)
                self._steps.extend(np.asarray(diffs[:take]).tolist())
            self._prev_ts = v[-1]
        self._qres.add(v)

    def _add_bool(self, values, keep):
        v = values[keep].astype(bool)
        t = int(np.count_nonzero(v))
        self.true_count += t
        self.false_count += int(v.size) - t
        self.distinct.add_u64(v.astype(np.uint8))

    def _add_text(self, values, keep):
        v = values
        if self.code_counts is None and not self.text_switched \
                and self.dictionary is not None and v.dtype.kind in "iu":
            lens, _total = _dict_lengths(self.dictionary)
            d = 0 if lens is None else int(lens.size)
            self.code_counts = np.zeros(max(d, 1), dtype=np.int64)
        if self.code_counts is not None and v.dtype.kind not in "iu":
            # A caller handed raw strings after codes were seen without an
            # explicit switch: unify the domain first, never mix int and str.
            self.switch_text_to_strings()
        if self.code_counts is not None and v.dtype.kind in "iu":
            codes = v[keep].astype(np.int64, copy=False)
            lens, _total = _dict_lengths(self.dictionary)
            if codes.size:
                need = int(codes.max()) + 1
                if need > self.code_counts.size:
                    self.code_counts = np.pad(
                        self.code_counts,
                        (0, need - self.code_counts.size))
                cc = np.bincount(codes, minlength=self.code_counts.size)
                if cc.size > self.code_counts.size:
                    self.code_counts = np.pad(
                        self.code_counts,
                        (0, cc.size - self.code_counts.size))
                self.code_counts[:cc.size] += cc[:self.code_counts.size]
                if lens is not None:
                    # Per-batch counts, never the cumulative ones: the length
                    # histogram and the byte total must count each row once.
                    nl = min(cc.size, lens.size)
                    self.text_bytes += int(np.dot(cc[:nl], lens[:nl]))
                    appear = np.nonzero(cc[:nl] > 0)[0]
                    if appear.size:
                        ln = lens[appear]
                        mn, mx = int(ln.min()), int(ln.max())
                        self.text_min_len = mn if self.text_min_len is None \
                            else min(self.text_min_len, mn)
                        self.text_max_len = mx if self.text_max_len is None \
                            else max(self.text_max_len, mx)
                        self.len_hist += np.asarray(
                            _len_histogram(lens[:nl], weights=cc[:nl]),
                            dtype=np.int64)
            self.distinct.add_u64(codes)
            return
        # raw strings (foreign UTF-8 carrier, or after a dictionary change)
        vals = [s for s in v[keep]]
        self.distinct.add_strings(vals)
        # Every value is counted; _TopK bounds itself and says when it did.
        self.top.add(vals)
        if vals:
            lens = np.fromiter(
                (len(str(s).encode("utf-8", "surrogatepass")) for s in vals),
                dtype=np.int64, count=len(vals))
            self.text_bytes += int(lens.sum())
            self.len_hist += np.asarray(_len_histogram(lens),
                                        dtype=np.int64)
            mn, mx = int(lens.min()), int(lens.max())
            self.text_min_len = mn if self.text_min_len is None \
                else min(self.text_min_len, mn)
            self.text_max_len = mx if self.text_max_len is None \
                else max(self.text_max_len, mx)

    def _dictionary_value(self, code):
        """One dictionary entry as text (DictionaryBody offsets or a list)."""
        d = self.dictionary
        if d is None:
            return str(code)
        if hasattr(d, "offsets") and hasattr(d, "utf8_data"):
            offs = np.asarray(d.offsets, dtype=np.int64)
            n = int(getattr(d, "d", offs.size - 1))
            if 0 <= int(code) < n:
                data = bytes(d.utf8_data)
                return data[int(offs[code]):int(offs[code + 1])].decode(
                    "utf-8", "replace")
            return ""
        try:
            return str(d[int(code)])
        except (IndexError, KeyError):
            return ""

    def switch_text_to_strings(self):
        """Fold a TEXT column into the value-string domain after a change.

        Codes seen so far are decoded through the dictionary that produced
        them and merged into string-domain estimators, so the final profile
        never mixes int codes and str values and keeps covering every row.
        """
        if self.code_counts is None:
            return
        pairs = [(int(c), int(n)) for c, n in enumerate(self.code_counts) if n]
        top = _TopK(self.top.k, self.top.cap)
        distinct = _Distinct(self.distinct.cap)
        for code, count in pairs:
            s = self._dictionary_value(code)
            top.add_weighted(s, count)
            distinct.add_string_weighted(s, count)
        self.top, self.distinct = top, distinct
        if self._prev is not _UNSET and isinstance(self._prev, (int,
                                                               np.integer)):
            self._prev = self._dictionary_value(int(self._prev))
        self.code_counts = None
        self.dictionary = None
        self.text_switched = True

    def _add_runs(self, values, keep):
        seq = values[keep]
        if seq.ndim > 1:
            # One item is one ROW: compare whole rows, never element pairs.
            seq = seq.reshape(seq.shape[0], -1)
            n = int(seq.shape[0])
            if n == 0:
                return
            neq = np.any(seq[1:] != seq[:-1], axis=1) if n > 1 else None

            def row(r):
                return tuple(np.asarray(r).tolist())
        else:
            n = int(seq.size)
            if n == 0:
                return
            neq = seq[1:] != seq[:-1] if n > 1 else None

            def row(r):
                return r.item() if hasattr(r, "item") else r
        prev = self._prev
        if prev is not _UNSET:
            self.transitions += 0 if row(seq[0]) == prev else 1
        if neq is not None:
            self.transitions += int(np.count_nonzero(neq))
        self._prev = row(seq[-1])

    # -- finalize -------------------------------------------------------
    def finalize(self, *, sampled, population_rows, source_bytes=0):
        rows = self.rows
        pop = int(population_rows) if population_rows else rows
        col = {"name": self.name, "logical": self.logical,
               "rows": rows, "null_count": self.nulls,
               "null_share": (round(self.nulls / rows, 6) if rows else 0.0),
               "stats": {}}
        st = col["stats"]

        def rec(value, accuracy="exact", algorithm="full-scan", note=None):
            if accuracy == "exact":
                return P.exact(value, rows=rows,
                               bytes_processed=self.bytes_in,
                               algorithm=algorithm, note=note)
            if accuracy == P.UNKNOWN:
                return P.stat(value, accuracy=P.UNKNOWN, algorithm=algorithm,
                              rows=rows, bytes_processed=self.bytes_in,
                              note=note)
            return P.sampled(value, rows=rows, population_rows=pop,
                             bytes_processed=self.bytes_in,
                             algorithm=algorithm, note=note)

        acc = "sampled" if sampled else "exact"
        st["row_count"] = rec(rows if not sampled else pop,
                              "exact" if not sampled else "sampled",
                              note=None if not sampled else "population rows")
        st["null_count"] = rec(
            self.nulls, acc, "validity-mask",
            note=None if not sampled else "nulls in the sample")
        if self.logical in ("int32", "int64", "float32", "float64",
                            "timestamp", "int8", "int16", "uint8", "uint16",
                            "uint32", "uint64", "float16"):
            self._finalize_numeric(st, rec, acc, pop)
        elif self.logical == "bool":
            st["true_count"] = rec(self.true_count, acc, "bitmap-popcount")
            st["false_count"] = rec(self.false_count, acc, "bitmap-popcount")
        elif self.logical == "text":
            self._finalize_text(st, rec, acc)
        # distinct / cardinality
        d, exact_d = self.distinct.count()
        dst = (P.exact(d, rows=rows, bytes_processed=self.bytes_in,
                       algorithm="exact-set")
               if exact_d else
               P.sampled(d, rows=rows, population_rows=pop,
                         bytes_processed=self.bytes_in,
                         algorithm=f"hyperloglog-p{HLL_P}",
                         note="distinct cap exceeded: estimate"))
        if sampled and exact_d:
            f1, f2 = self.distinct.singletons_doubletons()
            chao = d + (f1 * (f1 - 1)) / (2.0 * (f2 + 1)) if f1 else float(d)
            chao = float(min(max(chao, d), pop))
            dst = P.sampled(
                int(round(chao)), rows=rows, population_rows=pop,
                bytes_processed=self.bytes_in,
                algorithm="chao1-over-sample",
                note=f"observed {d} distinct in the sample; Chao1 richness "
                     f"(f1={f1}, f2={f2}); approximate and can overshoot "
                     "for near-unique data, so it is not a guarantee")
        st["distinct_count"] = dst
        base = rows if not sampled else pop
        st["cardinality_ratio"] = rec(
            round(float(dst["value"]) / base, 6) if base else 0.0,
            dst["accuracy"], "distinct/rows")
        vals = self.distinct.values()
        if vals is not None and len(vals) <= MAX_VALUE_LIST:
            if self.code_counts is not None:
                vals = [self._dictionary_value(int(v))
                        if isinstance(v, (int, np.integer)) else v
                        for v in vals]
            col["distinct_values"] = sorted(vals, key=str)
        if self.code_counts is not None:
            st["top_values"] = rec(
                self._dictionary_top(), "sampled" if sampled else "exact",
                "code-counter+decode",
                note="actual occurrences per code, decoded through the "
                     "dictionary")
        else:
            st["top_values"] = rec(
                self.top.top(),
                "sampled" if sampled or self.top.overflow else "exact",
                "counter" if not self.top.overflow
                else "bounded-heavy-hitters",
                note=None if not self.top.overflow else
                f"{self.top.dropped} distinct keys dropped by the bound; "
                "counts are lower bounds")
        # repetition / compressibility potential
        runs = self.transitions + (1 if rows else 0)
        item = self._itemsize()
        raw_fixed = rows * item if item else self.text_bytes
        rle_bytes = runs * (max(item, 1) + 4) if runs else 0
        dict_bytes = None
        if self.code_counts is not None:
            lens, total = _dict_lengths(self.dictionary)
            dict_bytes = rows * 4 + ((lens.size + 1) * 4 if lens is not None
                                     else 0) + total
        elif self.logical == "text":
            dict_bytes = rows * 4 + self.text_bytes
        entropy = None
        if self.code_counts is not None and self.code_counts.sum() > 0:
            p = self.code_counts[self.code_counts > 0] / self.code_counts.sum()
            entropy = float(-np.sum(p * np.log2(p)))
        candidates = {"raw": int(raw_fixed), "rle": int(rle_bytes)}
        if dict_bytes is not None:
            candidates["dictionary"] = int(dict_bytes)
        best = min(candidates.values()) if candidates else 0
        st["repetition"] = rec(
            {"runs": int(runs), "run_share": round(runs / rows, 6) if rows
             else 0.0,
             "estimated_bytes": {k: int(v) for k, v in candidates.items()},
             "best_ratio": round(raw_fixed / best, 4) if best else None,
             "code_entropy_bits": (round(entropy, 4)
                                   if entropy is not None else None)},
            "sampled" if sampled else "exact",
            "one-pass-runs",
            note="entropy/ratio are one-pass ESTIMATES of compressibility "
                 "potential, not measured compressed sizes")
        col["storage"] = {
            "raw_bytes": int(raw_fixed),
            "valid_bytes": int(rows * max(item, 1)) if item else int(
                self.text_bytes),
            "validity_bytes": int((rows + 7) // 8) if self.nulls else 0,
            "dictionary_bytes_est": dict_bytes,
            "rle_bytes_est": int(rle_bytes),
        }
        return col

    def _itemsize(self):
        return {"int8": 1, "uint8": 1, "bool": 1, "int16": 2, "uint16": 2,
                "float16": 2, "int32": 4, "uint32": 4, "float32": 4,
                "int64": 8, "uint64": 8, "float64": 8, "timestamp": 8,
                "text": 0}.get(self.logical, 0)

    def _dictionary_top(self):
        """Heavy hitters of a dictionary TEXT column, decoded to values."""
        cc = self.code_counts
        if cc is None or not cc.size or not cc.sum():
            return []
        k = min(self.top.k, cc.size)
        order = np.argsort(-cc, kind="stable")[:k]
        return [{"value": self._dictionary_value(int(i)),
                 "count": int(cc[i])} for i in order if cc[i] > 0]

    def _finalize_numeric(self, st, rec, acc, pop):
        n_valid = self.rows - self.nulls - self.nan
        st["min"] = rec(self.min, acc, "running-min")
        st["max"] = rec(self.max, acc, "running-max")
        if self._n > 0:
            mean = self._mean
            var = self._m2 / self._n
            st["mean"] = rec(mean, acc, "welford-mean",
                             note=None if self.logical in (
                                 "float32", "float64", "float16") else
                             "float64 accumulator over the integer lane; "
                             "values beyond 2^53 lose precision")
            # max(0.0, NaN) is 0.0 in Python, so a NaN M2 (an overflowed
            # merge) must be caught BEFORE the clamp: an overflow is never
            # an exact zero.
            if math.isfinite(var):
                st["std"] = rec(math.sqrt(max(0.0, var)), acc, "welford")
            else:
                # Documented behaviour for an unrepresentable variance: the
                # profile stays JSON-safe and says why the value is null.
                # It is unknown, never exact and never an estimate.
                st["std"] = rec(
                    None, P.UNKNOWN, "welford",
                    note="variance exceeds the float64 range (values near "
                         "1e308): std is not representable and is null")
        st["zero_count"] = rec(self.zeros, acc, "running-count")
        st["negative_count"] = rec(self.negatives, acc, "running-count")
        st["nan_count"] = rec(self.nan, acc, "isfinite-count")
        flags = {"non_decreasing": self.non_decreasing,
                 "non_increasing": self.non_increasing,
                 "strict_increasing": self.strict_increasing,
                 "strict_decreasing": self.strict_decreasing}
        st["monotonic"] = rec(flags, acc, "pairwise-compare")
        st["integral_values"] = rec(bool(self.integral), acc,
                                   "rint-equality")
        q = np.asarray(self._qres.values(), dtype=np.float64)
        if q.size:
            qs, q_bad = _linear_quantiles(q)
            q_seen = int(self._qres.seen)
            capped = q.size < q_seen
            q_alg = "reservoir-algorithm-r" if capped else (
                "stratified-sample" if acc == "sampled" else "whole-column")
            if q_bad:
                # A quantile no finite float64 can carry is unknown, never
                # exact: the JSON normalization would turn it into null
                # anyway, but the label must say WHY instead of claiming
                # confidence 1.0. Cannot happen for finite data -- the
                # interpolation is overflow-free -- so this is the honest
                # fallback, not the expected path.
                st["quantiles"] = rec(
                    None, P.UNKNOWN, q_alg,
                    note="no finite float64 quantile for "
                         + ", ".join(q_bad) + "; value is null")
            else:
                st["quantiles"] = rec(
                    qs, "sampled" if (capped or acc == "sampled") else "exact",
                    q_alg,
                    note=(f"seeded uniform reservoir: {q.size} of {q_seen} "
                          "values" if capped else None))
        if self.logical == "timestamp":
            steps = np.asarray(self._steps, dtype=np.int64)
            info = {"ordered": bool(self.ts_out_of_order == 0),
                    "out_of_order_pairs": int(self.ts_out_of_order),
                    "duplicate_timestamps": int(self.ts_duplicates),
                    "span_us": (int(self.max - self.min)
                                if self.min is not None else None)}
            if steps.size:
                med = int(np.median(steps))
                info["median_step_us"] = med
                info["min_step_us"] = int(steps.min())
                info["max_step_us"] = int(steps.max())
                info["irregular_share"] = round(
                    float(np.count_nonzero(steps != med)) / steps.size, 6)
                info["step_sample"] = int(steps.size)
            st["time"] = rec(info, acc, "timestamp-diff",
                             note="irregularity from a bounded step sample"
                             if steps.size < max(0, n_valid - 1) else None)

    def _finalize_text(self, st, rec, acc):
        if self.code_counts is not None:
            lens, total = _dict_lengths(self.dictionary)
            d = int(lens.size) if lens is not None else 0
            seen_codes = int(np.count_nonzero(self.code_counts))
            st["text"] = rec(
                {"dictionary_size": d,
                 "dictionary_bytes": int(total),
                 "distinct_codes_seen": seen_codes,
                 "min_len": int(self.text_min_len or 0),
                 "max_len": int(self.text_max_len or 0),
                 "mean_bytes_per_row": (round(self.text_bytes / self.rows, 4)
                                        if self.rows else 0.0),
                 "total_value_bytes": int(self.text_bytes),
                 "length_histogram": {"bands": _len_bands(),
                                      "counts": [int(x) for x in
                                                 self.len_hist]}},
                acc, "dictionary-offsets",
                note="byte lengths from the dictionary; total is "
                     "sum(count[code] * len[code]) over the seen rows")
        else:
            st["text"] = rec(
                {"min_len": self.text_min_len, "max_len": self.text_max_len,
                 "total_value_bytes": int(self.text_bytes),
                 "length_histogram": {"bands": _len_bands(),
                                      "counts": [int(x) for x in
                                                 self.len_hist]}},
                acc, "string-lengths")

    # -- instead-of-a-second-pass helpers -------------------------------
    def estimated_resident_bytes(self):
        """Resident bytes of the column in its NumFast representation."""
        item = self._itemsize()
        vals = self.rows * item if item else self.rows * 4
        dict_bytes = 0
        if self.dictionary is not None:
            lens, total = _dict_lengths(self.dictionary)
            dict_bytes = total + (int(lens.size) + 1) * 4 if lens is not None \
                else 0
        validity = self.rows if self.nulls else 0
        return int(vals + dict_bytes + validity)


__all__ = ["ColumnState", "MAX_DISTINCT", "TOP_K", "HLL_P"]
