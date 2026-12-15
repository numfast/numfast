# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""Series: one logical column (values + validity sidecar + Schema record).

Null contract (DELTA-3): missing rows live in `validity` (bool array),
never as sentinels in data. Float NaN on ingest means missing ->
validity False, data filled 0.0; to_numpy() restores NaN at invalid rows.
Int/bool invalid rows hold fill 0/False; read them via .validity.
"""

import numpy as np


_MAP_FNS = {"add": "add", "sub": "sub", "mul": "mul", "div": "div",
            "pow": "pow", "floordiv": "floor_div", "mod": "mod"}
_REDUCE_OPS = ("sum", "count", "mean", "min", "max", "var", "std")
_CMP_OPS = ("==", "!=", "<", "<=", ">", ">=")

# The exact logical width, and therefore the only window in which an integer
# operand narrows to nothing. Outside it an int32 column has no honest answer,
# and `docs/API.md` promises a ValueError rather than a narrowing.
_INT32_MIN = -(2 ** 31)
_INT32_MAX = 2 ** 31 - 1


def _text_right_operand_error(node_op, other):
    """A TEXT Series on the RIGHT of an elementwise op / comparison.

    THE SELF-SIDE GUARD IS NOT ENOUGH. `_elementwise` and `compare` both check
    `self._logical == "text"` and nothing else, so a NUMERIC Series on the left
    and a TEXT Series on the right went straight to the driver: `ir_map`'s
    second operand is a buffer, and `Series._source` emits a text Series as
    its int32 dictionary CODES. Those codes are RANKS.

    MEASURED, `n = [1, 2, 3]` int32, `p = ['b','a','c']` text (sidecar
    `['a','b','c']`, codes `[1, 0, 2]`):

        n + p -> [2, 2, 5]      n - p -> [0, 2, 1]
        n * p -> [1, 0, 6]      n / p -> [1, -2147483648, 2]
        n == p -> [True, False, False]   n != p -> [False, True, True]
        n <  p -> [False, False, False]  n <= p -> [True, False, False]
        n >  p -> [False, True, True]    n >= p -> [True, True, True]

    Every one of the ten is a correct-shaped wrong number with no exception.
    pandas raises `TypeError` for all ten -- there is no defined result --
    which is asserted in the tests next to this message.
    """
    return ValueError(
        f"{node_op} with the RIGHT operand Series {other.name!r} (text) is "
        "refused: a text Series is a dictionary_encode CODE vector, and those "
        "codes are RANKS, not values. Measured on ['b','a','c'] (codes "
        "[1, 0, 2]) against [1, 2, 3]: + -> [2, 2, 5], - -> [0, 2, 1], "
        "* -> [1, 0, 6], / -> [1, -2147483648, 2], == -> [True, False, "
        "False], < -> [False, False, False], >= -> [True, True, True]. "
        "The oracle is not uniform and is not claimed to be: pandas raises "
        "TypeError for + - / < <= > >=, but it DEFINES * as string "
        "repetition (['b','aa','ccc']) and == / != as real answers "
        "([False,False,False] / [True,True,True]) -- neither of which is "
        "what the codes produce. ir_map has no text mode: it is one numeric "
        "buffer plus a scalar, so there is no lowering that could be "
        "correct. Fix: decode the text first -- to_numpy() returns the "
        "strings, and `* 2` then means what pandas says it means -- or keep "
        "the arithmetic on a query chain and measure the text with "
        "q.c(name).str_len(), which is an int32 code-point COUNT and is "
        "defined to add to."
    )


def _int32_literal_error(node_op, name, value):
    """An int LITERAL outside the int32 window on an int32 Series.

    `docs/API.md` guards table: "a BIGINT key or literal above 2**31 ->
    ValueError rather than silent narrowing". MEASURED, `[1,2,3]` int32:
    every literal outside `[-2**31, 2**31-1]` -- 2**31, -2**31-1, 2**40 --
    raised CPython's own `OverflowError: Python int too large to convert to C
    long` from inside `Drivers/CPU/_lib/cpu.py` (`r = a + b`). It is not the
    engine's error, names no column, carries no `Fix:`, and arrives from a
    FROZEN driver, so the refusal belongs HERE, where the literal is in hand.
    """
    return ValueError(
        f"{node_op} with the literal {value!r} on int32 Series {name!r} is "
        f"refused: {value} is outside the int32 window [{_INT32_MIN}, "
        f"{_INT32_MAX}] and int32 is the exact logical width. Without this "
        "guard the FROZEN CPU driver raises CPython's own 'OverflowError: "
        "Python int too large to convert to C long', which names no column "
        "and carries no fix. Fix: load the column as int64 (nf.from_pandas / "
        "nf.from_numpy with int64 values) and do the arithmetic there, or use "
        "to_pandas() and let pandas hold the int64."
    )


def _int32_series_narrow_error(node_op, other, narrowed):
    """An int64 SERIES outside the int32 window, on an int32 Series.

    This is the WORSE of the two BIGINT leaks, because it does not raise: it
    narrows, and answers a plausible wrong number. `ir_map` computes on the
    LEFT operand's dtype, so the right operand is cast to int32 first --
    `4294967295 mod 2**32 == -1` -- and `[-1, 0, 1] + [4294967295]*3` answers
    `[-2, -1, 0]` where the correct answer is `[4294967294, 4294967295,
    4294967296]`. MEASURED, both `Series` and `Chain`, on add / sub / mul /
    div. `== != < <= > >=` are NOT affected: they were measured against the
    pandas oracle on the same fixture and agree row for row, so they carry no
    guard.
    """
    return ValueError(
        f"{node_op} with the RIGHT operand Series {other.name!r} (int64, "
        f"holding {other.to_numpy().tolist()}) on an int32 Series is refused: "
        f"its values are outside the int32 window [{_INT32_MIN}, "
        f"{_INT32_MAX}] and narrow to {narrowed}, and ir_map computes on the "
        "LEFT operand's dtype, so the result is a plausible wrong number with "
        "no exception (measured: [-1, 0, 1] + [4294967295] answers [-2, -1, "
        "0] where the answer is [4294967294, 4294967295, 4294967296]). "
        "Fix: make BOTH operands int64 -- reload the int32 column as int64 "
        "(nf.from_pandas / nf.from_numpy with int64 values) so the left "
        "dtype is int64 too."
    )


def _materialize(buf):
    """Engine buffer -> C-contiguous numpy (BitPack included via __array__)."""
    if isinstance(buf, np.ndarray):
        return np.ascontiguousarray(buf)
    return np.ascontiguousarray(np.asarray(buf))


class Series:
    def __init__(self, kernel, name, values, logical, validity=None, schema=None,
                 sidecar=None, backend=None):
        alias = kernel.alias
        self._kernel = kernel
        self._name = str(name)
        # WHICH BACKEND PRODUCED THIS COLUMN. None means no engine backend ran
        # -- the column was ingested on the host (nf.from_numpy / from_pandas /
        # from_arrow) -- and that is a fact, not a missing value: reporting
        # 'cpu' there would claim a CPU execution that never happened, which
        # is the same lie in the other direction.
        self._backend = backend
        if logical == "text":
            # Dictionary TEXT: int32 codes + sorted-unique sidecar values.
            # Compute on codes would be meaningless; only order/filter flow.
            codes = _materialize(values)
            if codes.dtype != np.dtype("int32"):
                raise ValueError(
                    f"Text Series '{self._name}' needs int32 codes, got {codes.dtype}. "
                    "Fix: build via nf.from_pandas/from_arrow (dictionary path)."
                )
            _vals = sidecar.get("values") if isinstance(sidecar, dict) else None
            # Body-backed carrier: a native DictionaryBody (duck-typed:
            # utf8_data + offsets + d) is stored AS the sidecar -- no
            # [str]*D list is built or retained. The list carrier stays
            # accepted everywhere for compatibility/back-compat paths.
            _is_body = (_vals is not None and not isinstance(_vals, list)
                        and hasattr(_vals, "utf8_data")
                        and hasattr(_vals, "offsets") and hasattr(_vals, "d"))
            if not isinstance(sidecar, dict) or not (
                    isinstance(_vals, list) or _is_body):
                raise ValueError(
                    f"Text Series '{self._name}' needs sidecar "
                    "{'values': [str, ...] | DictionaryBody}. "
                    "Fix: build via the dictionary path."
                )
            self._logical = "text"
            self._values = np.ascontiguousarray(codes)
            self._sidecar = {"values": list(_vals) if isinstance(_vals, list)
                             else _vals}
        else:
            info = alias["canonical_dtype"](logical)  # Schema layer validates dtype
            self._logical = info["logical"]
            self._values = _materialize(values)
            self._sidecar = None
            if self._values.ndim != 1:
                raise ValueError(
                    f"Series '{self._name}' must be rank-1, got shape {self._values.shape}. "
                    "Fix: pass a flat column (2D -> nf.table/from_numpy 2D)."
                )
        if self._values.ndim != 1:
            raise ValueError(
                f"Series '{self._name}' must be rank-1, got shape {self._values.shape}. "
                "Fix: pass a flat column (2D -> nf.table/from_numpy 2D)."
            )
        if validity is None:
            self._validity = None
        else:
            mask = np.ascontiguousarray(np.asarray(validity, dtype=bool))
            if mask.shape != self._values.shape:
                raise ValueError(
                    f"Series '{self._name}' validity shape {mask.shape} != "
                    f"values shape {self._values.shape}. "
                    "Fix: pass validity matching values length."
                )
            self._validity = mask
        if schema is None:
            if self._logical == "text":
                schema = alias["column_schema"](self._name, "int32")
                schema = dict(schema, logical="text")
            else:
                schema = alias["column_schema"](self._name, self._logical)
        self._schema = schema

    # -- accessors ------------------------------------------------------
    @property
    def name(self):
        return self._name

    @property
    def dtype(self):
        return self._logical

    @property
    def schema(self):
        return dict(self._schema)

    @property
    def validity(self):
        return None if self._validity is None else self._validity.copy()

    @property
    def backend(self):
        """'cpu' / 'gpu' -- the backend that produced this column.

        None when no engine backend produced it (host ingest via
        nf.from_numpy / from_pandas / from_arrow).
        """
        return self._backend

    def __len__(self):
        return int(self._values.shape[0])

    def __repr__(self):
        n = len(self)
        inv = "" if self._validity is None else f", invalid={int((~self._validity).sum())}"
        # The backend is in the repr, not only in a property: a result held in
        # a REPL has to say where it came from without a second call. Without
        # it, `repr` reported shape and dtype -- everything about the data and
        # nothing about which of the two backends produced it.
        be = "host" if self._backend is None else self._backend
        return f"Series({self._name!r}, {self._logical}[{n}][{be}]{inv})"

    # -- exit -----------------------------------------------------------
    def to_numpy(self):
        """Logical values (copy).

        Float invalid rows are restored as NaN. Nullable int/bool
        columns become an object array with Python ints/bools and None
        (never a silent 0, never a lossy float64 cast); fully valid
        columns keep their dtype. Text decodes via Dictionary
        (display-only boundary restore).
        """
        if self._logical == "text":
            out = self._kernel.alias["dictionary_decode"](
                self._values, self._sidecar["values"], self._validity)
            return np.asarray(out, dtype=object)
        out = self._values.copy()
        if self._validity is not None:
            invalid = ~np.asarray(self._validity, dtype=bool)
            if out.dtype.kind == "f":
                out[invalid] = np.nan
            elif invalid.any() and out.dtype.kind in "iub":
                # No NaN exists for integers/bools, and casting int64 to
                # float64 silently loses precision above 2^53 - so a
                # nullable int/bool column becomes an object array with
                # Python ints/bools and None (owner contract 2026-12-10).
                obj = np.empty(out.shape[0], dtype=object)
                obj[:] = out.tolist()
                obj[invalid] = None
                return obj
        return out

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        """NumPy ufunc protocol: maximum/minimum only (G5 fix).

        Without this hook NumPy wraps a Series in a 0-d object array
        and ``np.maximum(series, 0)`` silently returns the input
        values unchanged (object-loop comparison), i.e. a wrong
        answer with no error. Supported: ``np.maximum`` /
        ``np.minimum`` with (Series, scalar), (scalar, Series) and
        (Series, Series) operands. Lowered to IR compare + mask +
        where over the Rust driver kernels (see _maxmin_ir); validity
        propagates as AND of operand validities; invalid rows keep
        fill values in storage and are restored as NaN by to_numpy
        for floats, matching shift/sub semantics. Every other ufunc
        returns NotImplemented so NumPy raises a loud TypeError
        instead of a silent wrong result.
        """
        if method != "__call__" or kwargs.get("out") is not None:
            return NotImplemented
        if kwargs:
            return NotImplemented
        if ufunc not in (np.maximum, np.minimum) or len(inputs) != 2:
            return NotImplemented

        def _series_payload(x):
            if not isinstance(x, Series) or x._logical == "text":
                return None
            return x._values, x._validity, x

        def _scalar(x):
            if isinstance(x, bool):
                return None
            if isinstance(x, np.ndarray) and x.ndim == 0:
                return x.item()
            if isinstance(x, (int, float, np.integer, np.floating)):
                return x
            return None

        operands = []
        series_seen = []
        series_at = []  # Series or None, one per operand position
        for x in inputs:
            sp = _series_payload(x)
            if sp is not None:
                operands.append(sp)
                series_seen.append(x)
                series_at.append(x)
                continue
            sv = _scalar(x)
            if sv is None:
                return NotImplemented
            operands.append((sv, None, None))
            series_at.append(None)
        if not series_seen:
            return NotImplemented
        arrays = []
        validity = None
        for vals, val, _s in operands:
            if isinstance(vals, np.ndarray):
                arrays.append(np.asarray(vals))
                if val is not None:
                    validity = (np.asarray(val, dtype=bool) if validity is None
                                else validity & np.asarray(val, dtype=bool))
            else:
                arrays.append(vals)
        if len(series_seen) == 2 and len(arrays[0]) != len(arrays[1]):
            raise ValueError(
                f"maximum/minimum operands must have equal length, "
                f"got {len(arrays[0])} and {len(arrays[1])}.")
        # Promotion is NumPy's own: Series payloads stay in their storage
        # dtype and Python scalars pass through raw, so e.g. a float32
        # Series with scalar 0 stays float32 exactly like the oracle.
        result_type = np.dtype(np.result_type(*arrays))
        base = series_seen[0]
        # Dtype policy (rule 02): the result keeps the first Series
        # operand's storage dtype, like add/sub. Silent widening to
        # float64/int64 (e.g. a float32 Series with an np.float64
        # scalar) is refused loudly instead of being cast through.
        if result_type != base._values.dtype:
            raise TypeError(
                f"maximum/minimum would widen Series dtype "
                f"{base._values.dtype} to {result_type}; refused "
                f"(series dtype stability). Cast the operand yourself.")
        return self._maxmin_ir(ufunc, arrays, base, validity, series_at)

    def _maxmin_ir(self, ufunc, arrays, base, validity, series_at):
        """maximum/minimum as IR compare + mask + where (Rust kernels).

        maximum(x, y) = where((x > y) | isnan(x), x, y) and minimum with
        '<'. Strict compare keeps NumPy's tie rule (the SECOND operand
        wins, signed zero included); the isnan term is only emitted when
        the LEFT operand is a float (NaN on the right already wins via the
        false branch). Output validity is forced to the AND of operand
        validities (the where contract keeps the chosen branch's, which is
        not the ufunc's).
        """
        a = self._kernel.alias
        n = len(base)
        jobs, names = [], []
        for i, x in enumerate(arrays):
            tag = f"x{i}"
            if isinstance(x, np.ndarray):
                jobs.append(series_at[i]._source(tag))
            else:
                const = np.full(n, x, dtype=base._values.dtype)
                jobs.append(a["ir_series"](tag, values=const,
                                           dtype=base._logical))
            names.append(tag)
        lname, rname = names
        jobs.append(a["ir_compare"]("cmp", lname, rname,
                                    ">" if ufunc is np.maximum else "<"))
        mask = "cmp"
        if np.asarray(arrays[0]).dtype.kind == "f":
            jobs.append(a["ir_compare"]("nan", lname, lname, "!="))
            jobs.append(a["ir_mask"]("mx", "cmp", "nan", op="or"))
            mask = "mx"
        jobs.append(a["ir_where"]("w", mask, lname, rname))
        # `where` is CPU-only, so the graph runs on the CPU driver directly -
        # the same path shift/cumsum take - instead of Runtime.evaluate, whose
        # backend selection costs a fixed ~700 ms on this GPU-capable host.
        graph = a["optimize"](a["compile"](jobs))
        bufs = a["cpu_execute"](graph["nodes"])
        out = np.ascontiguousarray(_materialize(bufs["w"]),
                                   dtype=base._values.dtype)
        return Series(base._kernel, base._name, out, base._logical,
                      validity=(None if validity is None else
                                np.ascontiguousarray(validity)),
                      backend="cpu")

    def clip(self, a_min=None, a_max=None, **kwargs):
        """Clip values to [a_min, a_max] (either bound optional).

        np.clip is a function, not a ufunc, so __array_ufunc__ does
        not cover it; without this method np.clip(series, ...) fell
        back to NumPy's 0-d object path and silently returned the
        input unchanged. Delegates to the maximum/minimum ufunc
        support above (validity propagates as AND, as there).
        """
        if kwargs:
            raise TypeError(
                f"clip: unsupported keyword argument(s) {sorted(kwargs)}; "
                f"only a_min/a_max are supported.")
        result = self
        if a_min is not None:
            result = np.maximum(result, a_min)
        if a_max is not None:
            result = np.minimum(result, a_max)
        return result

    def __array_function__(self, func, types, args=(), kwargs=None):
        """NumPy function protocol: clip only (see clip() above).

        np.clip is a function, not a ufunc, so __array_ufunc__ does
        not cover it; without this hook np.clip(series, ...) fell
        back to NumPy's 0-d object path and silently returned the
        input unchanged. Only np.clip is handled (delegating to the
        maximum/minimum ufunc support); every other NumPy function
        returns NotImplemented so NumPy raises a loud TypeError
        instead of a silent wrong result.
        """
        if kwargs is None:
            kwargs = {}
        if func is not np.clip:
            return NotImplemented
        if not all(issubclass(t, Series) for t in types):
            return NotImplemented
        if kwargs.get("out") is not None:
            return NotImplemented
        if set(kwargs) - {"a_min", "a_max", "min", "max", "out"}:
            return NotImplemented
        if "a_min" in kwargs and "min" in kwargs:
            return NotImplemented
        if "a_max" in kwargs and "max" in kwargs:
            return NotImplemented
        a_min = kwargs.get("a_min", kwargs.get(
            "min", args[1] if len(args) > 1 else None))
        a_max = kwargs.get("a_max", kwargs.get(
            "max", args[2] if len(args) > 2 else None))
        return self.clip(a_min, a_max)

    def to_numpy_view(self):
        """Read-only NON-COPYING ndarray view of the logical values.

        `to_numpy()` copies; this does not. The returned array shares the
        Series' own buffer, so it is only handed out when the Series already
        stores the logical values verbatim -- no decode, no restore, no
        recast. Anything else raises TypeError rather than silently
        returning a private copy: a caller who asked for a view and got a
        copy would mutate it believing it writes through, and would never
        learn the buffer is private.

        Preconditions, all checked at call time (never assumed):
          * logical != "text"          -- text stores int32 CODES + a
            dictionary sidecar; the codes are not the logical values
          * `_values` is 1-D, C-contiguous, offset 0 inside its owner
          * no NULL restoration is due -- that is: validity is None, or
            validity is all-true, or the dtype is not float. Only float
            to_numpy() writes NaN into invalid rows; nullable int/bool
            to_numpy() returns an object array with None instead (owner
            contract 2026-12-10), so the view is still allowed there and
            deliberately differs from to_numpy().

        WRITE PROHIBITION SCOPE. `writeable` is False on the RETURNED
        ndarray only. It is not an immutability guarantee: when the Series
        was ingested zero-copy (`_shared`, e.g. nf.from_numpy on a plain
        contiguous array) the caller still holds the original array and can
        write through it, and any other alias of the same buffer can be
        written too. This method promises you cannot write through YOUR
        handle -- it does not promise the bytes are frozen.

        Validity is NOT represented in the view. An invalid row is
        indistinguishable from a valid one there: it reads as whatever the
        buffer holds (0 after a NaN-float ingest; after an explicit
        validity= ingest the original bytes are kept). For float columns
        that is exactly what to_numpy() reads; for nullable int/bool
        to_numpy() now returns an object array with None instead (owner
        contract 2026-12-10), so the two deliberately differ there.
        Read `.validity` for the sidecar.

        Fix: use to_numpy() when any precondition fails; it always copies
        and always restores NaN for float invalid rows.
        """
        if self._logical == "text":
            raise TypeError(
                f"Series '{self._name}' is text: a view would expose int32 "
                f"dictionary CODES, not the decoded strings. "
                f"Fix: call to_numpy() (decodes via Dictionary)."
            )
        v = self._values
        if v.ndim != 1 or not v.flags["C_CONTIGUOUS"]:
            raise TypeError(
                f"Series '{self._name}' buffer is rank-{v.ndim} / "
                f"C-contiguous={v.flags['C_CONTIGUOUS']}: a 1-D view cannot be "
                f"taken. Fix: call to_numpy() (materialises a contiguous copy)."
            )
        root, depth = v, 0
        while isinstance(root.base, np.ndarray):
            root = root.base
            depth += 1
            if depth > 64:
                break
        offset_ok = (root.base is None and depth <= 64
                     and int(root.__array_interface__["data"][0])
                     == int(v.__array_interface__["data"][0]))
        if not offset_ok:
            raise TypeError(
                f"Series '{self._name}' buffer starts {depth} level(s) into a "
                f"larger owner buffer (offset != 0): the view would alias a "
                f"window into data the Series does not own. "
                f"Fix: call to_numpy() (returns the Series' own extent)."
            )
        if (self._validity is not None and v.dtype.kind == "f"
                and not bool(self._validity.all())):
            raise TypeError(
                f"Series '{self._name}' is {self._logical} with "
                f"{int((~self._validity).sum())} invalid row(s): to_numpy() "
                f"restores NaN into them, so the logical values are NOT the "
                f"stored buffer. Fix: call to_numpy(), or to_masked()."
            )
        # .view() keeps `v` reachable as the returned array's .base, and `v`
        # keeps its own .base reachable, so the buffer outlives every handle
        # the caller may drop. numpy owns that reference; nothing to pin.
        out = v.view()
        out.flags.writeable = False
        return out

    def to_masked(self):
        """np.ma.MaskedArray (mask = invalid rows)."""
        mask = (np.zeros(len(self), dtype=bool) if self._validity is None
                else ~self._validity)
        return np.ma.MaskedArray(self._values.copy(), mask=mask)

    def to_pandas(self):
        """Thin wrapper over nf.to_pandas (no duplicate logic)."""
        import numfast as nf
        return nf.to_pandas(self)

    def to_arrow(self):
        """Thin wrapper over nf.to_arrow (no duplicate logic)."""
        import numfast as nf
        return nf.to_arrow(self)

    # -- engine plumbing ------------------------------------------------
    def _source(self, tag):
        kw = {"values": self._values,
              "dtype": "int32" if self._logical == "text" else self._logical}
        if self._validity is not None:
            kw["validity"] = self._validity
        return self._kernel.alias["ir_series"](tag, **kw)

    def _run_array(self, jobs, out):
        a = self._kernel.alias
        graph = a["optimize"](a["compile"](jobs))
        res = a["evaluate"](graph, "cpu", len(self))
        info = res["execution_info"]
        if info["actual"] != "cpu":
            raise RuntimeError(
                f"Series op routed to '{info['actual']}', cpu required. "
                "Fix: use explicit kernel paths for non-cpu backends."
            )
        buf = res["result"]
        values = _materialize(buf)
        sidecar = None
        if self._logical == "text" and values.dtype == np.dtype("int32"):
            logical, sidecar = "text", self._sidecar
        elif values.dtype.kind == "b" or getattr(buf, "width", 0) == 1:
            logical = "bool"
            values = np.ascontiguousarray(values.astype(bool, copy=False))
        elif values.dtype == self._values.dtype:
            logical = self._logical
        else:
            logical = "float64" if values.dtype.kind == "f" else "int32"
        valid = None
        if self._validity is not None or any(
                j.get("params", {}).get("validity") is not None for j in jobs):
            bufs = a["cpu_execute"](graph["nodes"])  # nullable path: sidecar only
            side = bufs.get(out + "#validity")
            if side is not None:
                valid = np.ascontiguousarray(np.asarray(side, dtype=bool))
        return Series(self._kernel, out, values, logical, validity=valid,
                      sidecar=sidecar, backend=info["actual"])

    def _refuse_operand(self, fn, other):
        """Every way the RIGHT operand can be wrong, before any node exists.

        Three refusals, one cause each, and none of them can be made after the
        jobs are built: `ir_map` / `ir_compare` take the second operand as a
        BUFFER, so a text Series arrives as its dictionary codes and an int64
        Series is cast to the left operand's dtype -- see
        `_text_right_operand_error` and `_int32_series_narrow_error`, which
        carry the measured wrong answers. The literal case is
        `_int32_literal_error`.

        `side` is "right" for every one of them: `_elementwise` and `compare`
        put the buffer on the left by construction (`ir_map(out, inp, fn,
        value)`), so the narrowing and the codes both land on the right.
        """
        if isinstance(other, Series):
            if other._logical == "text":
                raise _text_right_operand_error(fn, other)
            if self._logical == "int32" and other._logical == "int64":
                vals = np.asarray(other._values, dtype=np.int64)
                if (vals.size
                        and (int(vals.min()) < _INT32_MIN
                             or int(vals.max()) > _INT32_MAX)):
                    # the wrap the driver actually performs, shown to the user
                    narrowed = (((vals + (2 ** 31)) % (2 ** 32)) - (2 ** 31))
                    raise _int32_series_narrow_error(fn, other,
                                                     narrowed.tolist())
            return
        # An int LITERAL wider than int32 on an int32 column. `bool` is a
        # subclass of `int` and is deliberately exempt: pandas defines
        # `True + 1`, and it is inside the window anyway.
        if (self._logical == "int32" and isinstance(other, int)
                and not isinstance(other, bool)
                and not (_INT32_MIN <= other <= _INT32_MAX)):
            raise _int32_literal_error(fn, self._name, other)

    def _elementwise(self, fn, other):
        if self._logical == "text":
            raise ValueError(
                f"Text Series '{self._name}' has no arithmetic (codes are not values). "
                "Fix: filter/sort/to_numpy only."
            )
        self._refuse_operand(fn, other)
        a = self._kernel.alias
        jobs = [self._source("s")]
        if isinstance(other, Series):
            if len(other) != len(self):
                raise ValueError(
                    f"Series length mismatch {len(self)} != {len(other)}. "
                    "Fix: align lengths before elementwise ops."
                )
            jobs.append(other._source("o"))
            jobs.append(a["ir_map"]("m", "s", fn, "o"))
        else:
            jobs.append(a["ir_map"]("m", "s", fn, other))
        return self._run_array(jobs, "m")

    # -- arithmetic -----------------------------------------------------
    def __add__(self, other):
        return self._elementwise("add", other)

    def __sub__(self, other):
        return self._elementwise("sub", other)

    def __mul__(self, other):
        return self._elementwise("mul", other)

    def __truediv__(self, other):
        return self._elementwise("div", other)

    # -- compare -> bool Series ----------------------------------------
    def compare(self, op, other):
        if self._logical == "text":
            raise ValueError(
                f"Text Series '{self._name}' has no compare (dictionaries are "
                "per-column; codes are not cross-comparable). "
                "Fix: filter/sort/to_numpy only."
            )
        if op not in _CMP_OPS:
            raise ValueError(
                f"unknown compare op {op!r}: use one of {list(_CMP_OPS)}."
            )
        # A TEXT Series on the right is the same trap the arithmetic path had
        # and for the same reason: `ir_compare` takes its right operand as a
        # BUFFER, and a text Series IS a buffer -- of dictionary codes, which
        # are ranks. All six operators answered a number before this check.
        # The int32 window is NOT re-checked here: `ir_compare` was measured
        # against the pandas oracle on an int32-vs-int64-out-of-range fixture
        # and agrees row for row, so it does not narrow and carries no guard.
        if isinstance(other, Series) and other._logical == "text":
            raise _text_right_operand_error(op, other)
        a = self._kernel.alias
        jobs = [self._source("s")]
        if isinstance(other, Series):
            jobs.append(other._source("o"))
            jobs.append(a["ir_compare"]("c", "s", "o", op))
        else:
            jobs.append(a["ir_compare"]("c", "s", other, op))
        return self._run_array(jobs, "c")

    def __eq__(self, other):
        return self.compare("==", other)

    def __ne__(self, other):
        return self.compare("!=", other)

    def __lt__(self, other):
        return self.compare("<", other)

    def __le__(self, other):
        return self.compare("<=", other)

    def __gt__(self, other):
        return self.compare(">", other)

    def __ge__(self, other):
        return self.compare(">=", other)

    # -- filter / sort --------------------------------------------------
    def filter(self, mask):
        if not isinstance(mask, Series) or mask.dtype != "bool":
            raise ValueError(
                "filter needs a bool Series mask (e.g. s.compare('>', 0)). "
                "Fix: pass a compare/mask output."
            )
        a = self._kernel.alias
        jobs = [self._source("s"), mask._source("mk"),
                a["ir_filter"]("f", "s", "mk")]
        return self._run_array(jobs, "f")

    def sort(self, descending=False):
        a = self._kernel.alias
        jobs = [self._source("s"), a["ir_sort"]("p", "s", descending=descending),
                a["ir_gather"]("g", "s", "p")]
        return self._run_array(jobs, "g")

    def shift(self, periods, name=None):
        """Positional shift N->N right by periods (v1, CPU).

        Head rows (0:periods) become invalid (validity False, fill 0);
        values + validity travel together (NaN rides as a value).
        periods=0 is identity; negative raises; periods>=N -> all invalid.
        """
        if isinstance(periods, bool) or not isinstance(periods, int):
            raise ValueError(
                f"shift periods must be a non-negative int, got {periods!r}. "
                "Fix: pass periods>=0."
            )
        if periods < 0:
            raise ValueError(
                f"shift negative periods={periods} unsupported in v1. "
                "Fix: pass periods>=0."
            )
        if self._logical == "text":
            raise ValueError(
                f"Text Series '{self._name}' has no shift in v1. "
                "Fix: shift numeric series only."
            )
        a = self._kernel.alias
        jobs = [self._source("s"), a["ir_shift"]("h", "s", periods)]
        graph = a["optimize"](a["compile"](jobs))
        bufs = a["cpu_execute"](graph["nodes"])
        valid = bufs.get("h#validity")
        return Series(self._kernel, name or self._name, bufs["h"],
                      self._logical,
                      validity=None if valid is None else np.ascontiguousarray(
                          np.asarray(valid, dtype=bool)),
                      backend="cpu")

    def cumsum(self, name=None):
        """Inclusive prefix sum N->N (v1, CPU, cumsum only).

        Contract: out[i] = sum(x[0..i]) in the Series dtype
        (int32 wraps mod 2**32, floats keep their dtype); invalid
        input rows contribute 0 and stay invalid in the output
        (per-row validity carry, downstream resumes); NaN is a value
        with IEEE forward propagation; empty -> empty same dtype.
        """
        if self._logical == "text":
            raise ValueError(
                f"Text Series '{self._name}' has no cumsum in v1. "
                "Fix: cumsum numeric series only."
            )
        if self._logical == "bool":
            raise ValueError(
                f"Bool Series '{self._name}' has no cumsum in v1. "
                "Fix: cumsum int32/float32/float64 series only."
            )
        if self._logical not in ("int32", "float32", "float64"):
            raise ValueError(
                f"cumsum needs int32/float32/float64, got {self._logical!r}. "
                "Fix: cumsum numeric series only."
            )
        a = self._kernel.alias
        jobs = [self._source("s"), a["ir_cumsum"]("h", "s")]
        graph = a["optimize"](a["compile"](jobs))
        bufs = a["cpu_execute"](graph["nodes"])
        valid = bufs.get("h#validity")
        return Series(self._kernel, name or self._name, bufs["h"],
                      self._logical,
                      validity=None if valid is None else np.ascontiguousarray(
                          np.asarray(valid, dtype=bool)),
                      backend="cpu")

    def rolling_mean(self, window, min_periods=None, name=None):
        """Rolling mean N->N (v1, CPU, composition only, no new IR).

        Contract (specs/07 + 02): mean = RollingSum + MapBinary(div)
        by the FULL window: out[i] = rolling_sum(x, window, min_periods)[i]
        / window. NaN in window -> NaN; rows with fewer than min_periods
        VALID observations -> NaN (default min_periods = window, full windows
        only); NULL input rows are SKIPPED - they contribute neither value
        nor count (owner decision 2026-12-14, the same observation rule as
        Expr.rolling) - and absent rows ride as NaN in the data lane (no
        output sidecar); empty -> empty.
        Partial windows (min_periods < window) divide by the full window,
        NOT by the row count (composition-exact per spec, pandas differs
        there: pandas divides partials by count). int input always yields
        float64: the v1 rolling sum is float64 for an int32 source (owner
        decision F4 - no int32 narrowing), so the map div stays float64.
        """
        if self._logical == "text":
            raise ValueError(
                f"Text Series '{self._name}' has no rolling_mean in v1. "
                "Fix: rolling_mean numeric series only."
            )
        if self._logical == "bool":
            raise ValueError(
                f"Bool Series '{self._name}' has no rolling_mean in v1. "
                "Fix: rolling_mean int32/float32/float64 series only."
            )
        if self._logical not in ("int32", "float32", "float64"):
            raise ValueError(
                f"rolling_mean needs int32/float32/float64, got {self._logical!r}. "
                "Fix: rolling_mean numeric series only."
            )
        a = self._kernel.alias
        if min_periods is None:
            rs = a["ir_rolling_sum"]("rs", "s", window)
        else:
            rs = a["ir_rolling_sum"]("rs", "s", window, min_periods=min_periods)
        jobs = [self._source("s"), rs,
                a["ir_map"]("rm", "rs", "div", float(window))]
        graph = a["optimize"](a["compile"](jobs))
        bufs = a["cpu_execute"](graph["nodes"])
        out = _materialize(bufs["rm"])
        if out.dtype.kind == "f":
            logical = "float32" if out.dtype == np.dtype("float32") else "float64"
        elif out.dtype == self._values.dtype:
            logical = self._logical
        else:
            logical = "int32"
        valid = bufs.get("rm#validity")
        return Series(self._kernel, name or self._name, out,
                      logical,
                      validity=None if valid is None else np.ascontiguousarray(
                          np.asarray(valid, dtype=bool)),
                      backend="cpu")

    def returns(self, name=None):
        """Simple returns N->N (v1, CPU, composition only, no new IR).

        Contract (specs/02 + delta-11): out = Shift(1) +
        MapBinary(div, sub): out[0] is invalid (shift head, fill 0);
        out[i] = x[i]/x[i-1] - 1 for i>=1, no x100 factor (vs roc).
        NaN is a value with IEEE propagation; invalid input rows
        propagate via validity AND (head + gaps stay invalid,
        downstream resumes). Zeros in previous inherit MapBinary div
        as-is (float: IEEE +-inf/NaN; int32: deterministic INT_MIN
        cast, sub wraps mod 2**32 -- no new behavior invented);
        empty -> empty same composition dtype.
        """
        if self._logical == "text":
            raise ValueError(
                f"Text Series '{self._name}' has no returns in v1. "
                "Fix: returns numeric series only."
            )
        if self._logical == "bool":
            raise ValueError(
                f"Bool Series '{self._name}' has no returns in v1. "
                "Fix: returns int32/float32/float64 series only."
            )
        if self._logical not in ("int32", "float32", "float64"):
            raise ValueError(
                f"returns needs int32/float32/float64, got {self._logical!r}. "
                "Fix: returns numeric series only."
            )
        a = self._kernel.alias
        jobs = [self._source("s"), a["ir_shift"]("h", "s", 1),
                a["ir_map"]("d", "s", "div", "h"),
                a["ir_map"]("r", "d", "sub", 1)]
        graph = a["optimize"](a["compile"](jobs))
        bufs = a["cpu_execute"](graph["nodes"])
        out = _materialize(bufs["r"])
        if out.dtype.kind == "f":
            logical = "float32" if out.dtype == np.dtype("float32") else "float64"
        elif out.dtype == self._values.dtype:
            logical = self._logical
        else:
            logical = "int32"
        valid = bufs.get("r#validity")
        return Series(self._kernel, name or self._name, out,
                      logical,
                      validity=None if valid is None else np.ascontiguousarray(
                          np.asarray(valid, dtype=bool)),
                      backend="cpu")

    # -- reduce -> scalar ------------------------------------------------
    def reduce(self, op="sum"):
        if self._logical == "text":
            raise ValueError(
                f"Text Series '{self._name}' has no reduce. "
                "Fix: filter/sort/to_numpy only."
            )
        if op not in _REDUCE_OPS:
            raise ValueError(
                f"unknown reduce op {op!r}: use one of {list(_REDUCE_OPS)}."
            )
        a = self._kernel.alias
        jobs = [self._source("s"), a["ir_reduce"]("r", "s", op)]
        graph = a["optimize"](a["compile"](jobs))
        res = a["evaluate"](graph, "cpu", len(self))
        out = res["result"]
        return out.item() if isinstance(out, np.generic) else out

    # -- unique -> {uniq, inv, ng} --------------------------------------
    def unique(self, name=None):
        """Sorted unique + inverse (chains via ir_unique_inverse).

        Returns {"uniq": Series, "inv": Series, "ng": int} with
        uniq[inv] == self (valid rows); invalid rows -> inv -1.
        """
        import numfast as nf
        return nf.unique(self, name=name)
