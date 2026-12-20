# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only

"""Generic Arrow C++ dense-dictionary encode for a flat TEXT column.

Contract
--------
dict_encode_arrow(values, validity=None, order="sorted")

  values : rank-1 flat column of str | None. Accepted carriers: python
           list, tuple, object ndarray, numpy <U ndarray, pyarrow
           Array, pyarrow ChunkedArray. Every other carrier (dict
           envelope, 2-D ndarray, non-string scalars, bytes, numbers) is
           an explicit error -- never a silent coercion.
  order  : "sorted"      -- code == lexicographic rank of the value
                             (the dictionary_encode contract: code order
                             == value order, so min(codes) == min(value),
                             ORDER BY over codes needs no rank LUT).
             "first_seen" -- code == rank of first appearance. Same value
                             set, same D, different numbering. For callers
                             that use codes ONLY as group keys and never
                             compare codes as values; NOT interchangeable
                             with the sorted contract.
  result : the dictionary_encode envelope --
           {"codes": int32[N] (always a writable array),
            "values": [str]*D,
            "dictionary": DictionaryBody (native UTF-8 body),
            "dtype": "text", "validity": bool[N] | None,
            "metadata": {encoding, d, n, sorted, nulls}}

NULL contract (DELTA-3, identical to dictionary_encode): a None row is
invalid, gets the code-0 placeholder, and never appears as a dictionary
value. `validity` is None when every row is valid. The value SET is built
from the column itself; the `validity` sidecar only masks codes, exactly
like dictionary_encode.

Why this is a separate op rather than a change to dictionary_encode
--------------------------------------------------------------------
The encode cost of a high-cardinality TEXT column was dominated by
per-row Python work: one Python-level dedup pass over every row plus a
``sorted()`` of D strings, a Python dict of D entries and a Python list
remap of D entries. Here every one of those is a single C++ call over D
or N:

  * one bulk transcode of the carrier into a pyarrow string Array;
  * ``pc.dictionary_encode`` -- the dedup, entirely in C++;
  * ``pc.sort_indices`` on the D-entry dictionary -- the sorted rank, in
    C++, instead of ``sorted()`` + dict + list comprehension;
  * one gather of the permutation over the N indices -- the codes;
  * ``take`` on the D-entry dictionary -- the sorted body, in C++;
  * the native UTF-8 body read straight out of the Arrow buffers.

No row ever reaches Python. That is the whole difference, and it is a
property of the column (D), not of any query.

Deliberately NOT here
---------------------
  * no regex / substring matching (Arrow has no vectorized Python-regex
    equivalent, and the two regex dialects disagree on ``$`` -- Python
    matches before a trailing newline, RE2 means end-of-text);
  * no int64 dictionaries (numeric dictionaries are not text);
  * no change to dictionary_encode's own behaviour -- it keeps its
    carrier set, its int64 lane and its error messages.
"""

import os

import numpy as np

try:
    import pyarrow as pa
    import pyarrow.compute as pc
    _HAS_PA = True
except ImportError:  # pragma: no cover -- Arrow-less install
    pa = pc = None
    _HAS_PA = False

from _lib.dictionary import BODY_FORMAT, ENCODING, TEXT_DTYPE, DictionaryBody, _body_build

ORDERS = ("sorted", "first_seen")


def _i32_np(arr) -> np.ndarray:
    """Arrow integer Array/ChunkedArray -> numpy int32, one copy.

    `to_numpy` goes through pyarrow's pandas compatibility layer, which
    imports pandas on first use; reading the values buffer is the same
    zero-copy view without that import. The source lane is honoured (Arrow
    returns uint64 sort indices, for example) and narrowed like the
    `astype(np.int32)` this replaces. Null slots keep their buffer value;
    callers that care fill nulls first.
    """
    chunks = arr.chunks if isinstance(arr, pa.ChunkedArray) else [arr]
    out = np.empty(len(arr), dtype=np.int32)
    off = 0
    for c in chunks:
        n = len(c)
        if n:
            src = np.dtype(
                f"{'u' if pa.types.is_unsigned_integer(c.type) else ''}"
                f"int{c.type.bit_width}")
            buf = c.buffers()[1]
            if buf is None:
                out[off:off + n] = 0
            else:
                out[off:off + n] = np.frombuffer(
                    buf, dtype=src, count=n, offset=c.offset * src.itemsize)
        off += n
    return out


def _i32_arrow(a: np.ndarray) -> pa.Array:
    """numpy int32 -> Arrow int32 without pyarrow's scalar/pandas bridge."""
    buf = pa.py_buffer(np.ascontiguousarray(a, dtype=np.int32))
    return pa.Array.from_buffers(pa.int32(), len(a), [None, buf])


def _i32_filled(arr) -> np.ndarray:
    """int32 Arrow array -> numpy int32 with null slots as 0.

    The numpy equivalent of fill_null(0): pc.fill_null builds a pyarrow
    scalar, and scalar construction goes through pyarrow's pandas bridge.
    """
    out = _i32_np(arr)
    if arr.null_count:
        out[_bool_np(arr.is_null())] = 0
    return out


def _bool_np(arr) -> np.ndarray:
    """Arrow boolean Array/ChunkedArray -> numpy bool, one copy.

    Same reason as `_i32_np`: no pandas bridge. Arrow packs bits
    least-significant first, hence bitorder="little".
    """
    chunks = arr.chunks if isinstance(arr, pa.ChunkedArray) else [arr]
    out = np.empty(len(arr), dtype=bool)
    off = 0
    for c in chunks:
        n = len(c)
        if n:
            buf = c.buffers()[1]
            if buf is None:
                out[off:off + n] = False
            else:
                bit = c.offset
                bits = np.frombuffer(buf, dtype=np.uint8,
                                     count=(bit + n + 7) // 8)
                out[off:off + n] = np.unpackbits(
                    bits, bitorder="little")[bit:bit + n].view(bool)
        off += n
    return out

# Chunked parallel dictionary encode (PROFILE: T16 ingest audit /
# T16_DICT_PROTO in the dev-env). The N-scale pc.dictionary_encode is
# single-threaded and dominated from_pandas ingest (94-97%); chunking
# it and merging with Arrow compute is bitwise exact (asserted in
# tests/fast/test_dict_parallel_encode.py). Gates are conservative and
# evidence-based:
#   * only for order="sorted", large inputs, NUMFAST_THREADS >= 2;
#   * distinct count estimated on a 1M-row sample: above
#     _D_SAMPLE_MAX the merge cost (workers * D) is not worth it and
#     the proven serial path runs unchanged.
_PARALLEL_MIN_ROWS = 1_000_000
_SAMPLE_ROWS = 1_000_000
_D_SAMPLE_MAX = 100_000
_MAX_WORKERS = 8


def _thread_budget():
    # Same env contract as Drivers/CPU _mt_threads (NUMFAST_THREADS),
    # clamped to the ladder this lane was measured on. Storage must not
    # import the CPU driver, so the read is duplicated deliberately; if
    # that ladder ever changes, revisit both places together.
    try:
        t = int(os.environ.get("NUMFAST_THREADS", "1"))
    except (TypeError, ValueError):
        return 1
    return max(1, min(16, t))


def _parallel_workers(arr, n):
    t = _thread_budget()
    if t < 2 or n < _PARALLEL_MIN_ROWS:
        return 0
    # Sample across the WHOLE column (head/middle/tail), not the head
    # only: on ordered data the head under-estimates distinct count.
    m = min(n, _SAMPLE_ROWS)
    third = m // 3
    pieces = [arr.slice(0, third),
              arr.slice(max(0, n // 2 - third // 2), third),
              arr.slice(n - third, third)]
    sample = pa.concat_arrays([p for p in pieces if len(p) > 0])
    d_sample = len(pc.unique(sample))
    if d_sample > _D_SAMPLE_MAX:
        return 0
    workers = min(t, _MAX_WORKERS)
    if d_sample > 10_000:
        workers = min(workers, 4)
    return max(2, workers)


def _dict_encode_parallel(arr, valid):
    """Chunked encode + Arrow-compute merge; None means "use serial".

    Exactness: the serial dictionary is in first-occurrence order and
    the final codes are sorted ranks; this path assigns sorted ranks
    directly (global unique via pc.unique, per-chunk map via
    pc.index_in, one rank table). NULL rows are excluded through
    `valid`: they keep chunk-local code 0 through the remap and are
    overwritten with the code-0 placeholder afterwards, exactly as
    the serial path does.
    """
    from concurrent.futures import ThreadPoolExecutor

    n = len(arr)
    workers = _parallel_workers(arr, n)
    if not workers or not bool(np.any(valid)):
        return None
    bounds = np.linspace(0, n, workers + 1).astype(np.int64)

    def enc(w):
        return pc.dictionary_encode(
            arr.slice(int(bounds[w]), int(bounds[w + 1]) - int(bounds[w])))

    with ThreadPoolExecutor(max_workers=workers) as ex:
        parts = list(ex.map(enc, range(workers)))
    dicts = [p.dictionary for p in parts]
    uniq = pc.unique(pa.concat_arrays(dicts))
    # int32 throughout: Arrow dictionary indices are int32, and every use
    # below (take needs int32, numpy indexing accepts it) works in that lane.
    # The int64 copies this replaces were n- and D-scale temporaries.
    sort_idx = _i32_np(pc.sort_indices(uniq))
    sorted_vals = uniq.take(_i32_arrow(sort_idx))
    rank_of_uniq = np.empty(len(uniq), dtype=np.int32)
    rank_of_uniq[sort_idx] = np.arange(len(uniq), dtype=np.int32)
    codes = np.empty(n, dtype=np.int32)
    for w, part in enumerate(parts):
        lo, hi = int(bounds[w]), int(bounds[w + 1])
        if len(part.dictionary) == 0:
            # A fully-NULL chunk has an empty dictionary; its codes are
            # placeholders overwritten by codes[~valid] = 0 below.
            codes[lo:hi] = 0
            continue
        pos = _i32_np(pc.index_in(part.dictionary, value_set=uniq))
        idx = _i32_filled(part.indices)
        # One fused gather (rank_of_uniq[pos[idx]]) instead of two n-scale
        # temporaries.
        codes[lo:hi] = rank_of_uniq[pos[idx]]
    return sorted_vals, codes


def _err(format_error, what, fix, doc=""):
    if format_error is not None:
        raise format_error(what, fix=fix, doc=doc)
    raise ValueError(f"{what} Fix: {fix}."
          + (f" See {doc}" if doc else ""))


def _reject(what, fix, format_error=None):
    _err(format_error, what, fix)


def _carrier(values, op, format_error=None):
    """Any accepted flat TEXT carrier -> one pyarrow string Array, or raise.

    The Arrow type is INFERRED, not forced: inference is both cheaper than
    a forced conversion and the type check itself. bytes / mixed
    bytes+str come back as ``binary`` and are rejected here instead of
    being silently decoded; numbers fail inference outright.
    """
    if not _HAS_PA:
        _reject(f"{op}: pyarrow is required for the bulk dense-dictionary "
                "encode (pip install pyarrow).",
                "install pyarrow, or use dictionary_encode on an Arrow-less "
                "install", format_error)
    if isinstance(values, dict):
        _reject(f"{op}: got a dict carrier (an encode envelope or a body "
                "dict), expected a flat string column.",
                "pass the flat str column, or pass the dictionary to a "
                "dictionary-domain op", format_error)
    if isinstance(values, np.ndarray):
        if values.ndim != 1:
            _reject(f"{op} needs a rank-1 column, got shape {values.shape}.",
                    "flatten the column before encoding it", format_error)
        if values.dtype.kind not in "UO":
            _reject(f"{op} is a TEXT encode, got a {values.dtype} ndarray.",
                    "pass a <U / object string column", format_error)
        seq = values
    elif isinstance(values, pa.ChunkedArray):
        seq = values
    elif isinstance(values, pa.Array):
        seq = values
    elif isinstance(values, (list, tuple)):
        seq = list(values)
    elif isinstance(values, (str, bytes)):
        _reject(f"{op}: got a single {type(values).__name__}, expected a "
                "flat string column.", "pass a column, not a scalar",
                format_error)
    else:
        try:
            seq = list(values)
        except TypeError:
            _reject(f"{op}: needs a string column, got "
                    f"{type(values).__name__}.", "pass a list[str|None] column",
                    format_error)
    try:
        arr = seq.combine_chunks() if isinstance(seq, pa.ChunkedArray) else seq
        arr = pa.array(arr) if not isinstance(arr, pa.Array) else arr
        # pa.array() itself chunks LARGE numpy string carriers by byte size and
        # answers with a ChunkedArray (<U61 x 2M -> 5 chunks). pc.dictionary_encode
        # on a ChunkedArray answers with a ChunkedArray, which has no .dictionary,
        # so the encode below died on AttributeError at the first .dictionary.
        # One merge here, in C++ (memcpy), before any row reaches Python.
        if isinstance(arr, pa.ChunkedArray):
            arr = arr.combine_chunks()
    except Exception as e:  # noqa: BLE001 -- every Arrow failure is a type error here
        _reject(f"{op} needs a string column ({e}).",
                "pass str or None per row, never raw numbers", format_error)
    if pa.types.is_null(arr.type):
        arr = pa.nulls(len(arr), pa.string())
    elif not pa.types.is_string(arr.type):
        _reject(f"{op} is a TEXT encode, got an Arrow {arr.type} column.",
                "pass a column of str|None", format_error)
    return arr


def _validity(arr, validity, n, op, format_error=None):
    """Arrow null mask merged with an optional validity sidecar -> bool[N]."""
    valid = np.ascontiguousarray(~_bool_np(arr.is_null()))
    if validity is None:
        return valid
    vb = np.asarray(validity, dtype=bool).reshape(-1)
    if vb.size != n:
        _err(format_error,
             f"{op} validity size {vb.size} != values {n}.",
             "pass validity matching values length",
             doc="")
    return np.ascontiguousarray(valid & vb)


def _body(sorted_array):
    """pyarrow string Array -> DictionaryBody, straight from the buffers."""
    bufs = sorted_array.buffers()
    if bufs[1] is None or bufs[2] is None:
        return None
    try:
        off = np.frombuffer(bufs[1], dtype=np.int32)
        if int(off.size) != len(sorted_array) + 1 or int(off[0]) != 0:
            return None
        off = np.ascontiguousarray(off)
        data = bytes(memoryview(bufs[2])[:int(off[-1])])
    except (TypeError, ValueError):
        return None
    if len(data) != int(off[-1]):
        return None
    return DictionaryBody(data, off)


def dict_encode_arrow_impl(values, validity=None, order="sorted", format_error=None,
                           materialize_values=True, assume_sorted_unique=False):
    """dict_encode_arrow_impl(values, validity, order, format_error) -> envelope.

    See the module docstring for the contract. Every failure mode is an
    explicit error; the Arrow C++ dense dictionary is never a partial
    answer.
    """
    op = "dict_encode_arrow"
    if order not in ORDERS:
        _err(format_error, f"{op} order must be one of {ORDERS}, got {order!r}.",
             "pass order='sorted' (code == value rank) or order='first_seen'")
    arr = _carrier(values, op, format_error)
    n = len(arr)
    valid = _validity(arr, validity, n, op, format_error)
    parallel = None
    if not assume_sorted_unique and order == "sorted":
        parallel = _dict_encode_parallel(arr, valid)
    # assume_sorted_unique: the CALLER proves the input is already the
    # sorted-unique dictionary (null-free) -- dedup and sort are skipped
    # and codes are the identity. Any other input shape is the caller's
    # contract violation; the default lane never takes this branch.
    if assume_sorted_unique:
        d = None
        dict_array = arr
    elif parallel is not None:
        dict_array, _par_codes = parallel
    else:
        d = pc.dictionary_encode(arr)
        dict_array = d.dictionary
    dd = len(dict_array)
    if dd > 2 ** 31 - 1:
        _err(format_error,
             f"{op} cardinality {dd} exceeds int32.", "use a wider code dtype path")
    if dd == 0:
        # every row invalid: no value ever enters the dictionary.
        return {"codes": np.zeros(n, dtype=np.int32), "values": [],
                "dictionary": DictionaryBody(b"", np.zeros(1, dtype=np.int32)),
                "dtype": TEXT_DTYPE, "order": order,
                "validity": None if bool(np.all(valid)) else np.ascontiguousarray(valid),
                "metadata": {"encoding": ENCODING, "d": 0, "n": int(n),
                             "sorted": order == "sorted",
                             "nulls": int(n - int(np.count_nonzero(valid)))}}
    if assume_sorted_unique:
        codes = np.arange(dd, dtype=np.int64)
        body_array = dict_array
    elif parallel is not None:
        codes = _par_codes
        body_array = dict_array
    else:
        indices = np.ascontiguousarray(
            _i32_filled(d.indices).reshape(-1))
        if order == "sorted":
            permutation = _i32_np(pc.sort_indices(dict_array))
            ranks = np.empty(dd, dtype=np.int32)
            ranks[permutation] = np.arange(dd, dtype=np.int32)
            codes = ranks[indices]
            body_array = dict_array.take(_i32_arrow(permutation))
        else:
            codes = indices
            body_array = dict_array
    codes = np.ascontiguousarray(codes, dtype=np.int32)
    # Contract: the envelope's codes are a writable int32 array. Most lanes
    # already build a fresh one; the zero-copy Arrow index view (order=
    # "first_seen", fully valid input) is the only read-only case, and a
    # caller must never get a result it cannot write to just because of the
    # order it asked for. One copy in that corner, none on the sorted paths.
    if not codes.flags.writeable:
        codes = codes.copy()
    if not bool(valid.all()):
        codes[~valid] = 0
    body = _body(body_array)
    if body is None:  # pragma: no cover -- non-standard Arrow buffer layout
        data, offsets = _body_build(body_array.to_pylist(), format_error)
        body = DictionaryBody(data, offsets)
    nulls = int(n - int(np.count_nonzero(valid)))
    # materialize_values=False: callers that retain the native body as
    # their dictionary carrier (Series sidecar) skip the D-scale
    # to_pylist() transcode entirely; the envelope then carries the
    # DictionaryBody under "values" (len()/iteration still work).
    return {"codes": codes,
            "values": body_array.to_pylist() if materialize_values else body,
            "dictionary": body, "dtype": TEXT_DTYPE, "order": order,
            "validity": None if nulls == 0 else np.ascontiguousarray(valid),
            "metadata": {"encoding": ENCODING, "d": int(dd), "n": int(n),
                         "sorted": bool(order == "sorted" or assume_sorted_unique),
                         "nulls": nulls, "format": BODY_FORMAT}}


def dict_encode_arrow_metadata_impl(enc, format_error=None):
    """Envelope -> the dictionary metadata view (dict + d + order)."""
    if not isinstance(enc, dict) or "codes" not in enc:
        _err(format_error,
             "dict_encode_arrow_metadata needs an encode envelope with codes.",
             "pass the dict returned by dict_encode_arrow")
    md = dict(enc.get("metadata") or {})
    md.setdefault("encoding", ENCODING)
    md.setdefault("d", len(enc.get("values") or []))
    md.setdefault("sorted", enc.get("order", "sorted") == "sorted")
    return md