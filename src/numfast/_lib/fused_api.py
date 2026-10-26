# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""nf.fused -- one dispatch, K elementwise indicator outputs, over nf.*.

THIN LAYER, NOT A SECOND IMPLEMENTATION. Every value here comes out of the
`Fused` Extension through `kernel.alias` -- flat assembly, no Extension
import, no IR, no Planner, no driver, no ABI change, nothing added to
`full.toml`. What this module owns is the part `Fused` deliberately does not
have: the Series-shaped boundary. It hands K outputs back as K Series, and it
refuses the two inputs on which a Series would have handed the kernel a
confident wrong number.

WHY THOSE TWO REFUSALS LIVE HERE AND NOT IN THE KERNEL. `Fused` reads NaN as
a VALUE with IEEE propagation; it has no validity sidecar and never claimed
one. A `Series` does have one. So a Series carrying an invalid row, handed
straight to a float32 kernel, produces a NUMBER for a row the caller believes
is missing -- and the number is the buffer's, not the column's:

  * the NaN-ingest path (`nf.from_numpy` on a column with NaN) fills the
    buffer with 0.0 at those rows (`adapters/numpy.py::_ingest_1d`), so the
    fused op computes on 0.0;
  * the explicit `validity=` path keeps the original bytes, so the fused op
    computes on a value the caller has declared absent.

Either way the output carries no validity channel, so the caller cannot even
recover which rows were missing. That is the plausible-wrong-value defect
class this engine refuses everywhere else (see
`series._int32_series_narrow_error`, whose message records the measured wrong
answers for exactly this reason), so it is refused here, by name, with the
invalid row count in the message.

WHAT IS NOT INVENTED HERE. The op set, the param budget, the one-dispatch
shape and every refusal under the boundary -- `src` (cross-output), unknown
op, unconsumed param key, budget exceeded, N cap, float32-only, rank-1 --
are the kernel's, verbatim. This module catches none of them and rewrites no
message: a refusal a user sees through `nf.fused` is the refusal `Fused`
raises, with its own measured reason and its own `Fix:`.
"""

import numpy as np

from .series import Series

#: Result key carrying the dispatch count. Present because "K outputs, ONE
#: dispatch" is the whole claim of the operation and a caller must be able to
#: check it without reaching into the kernel; the Series themselves cannot
#: report it.
_META = "dispatches"

#: numpy dtype kind -> the Series logical dtype the kernel's buffer holds.
#: Fused emits f32 (np.float32) or i32 (np.int32) and nothing else, so this
#: is a two-entry table rather than a lookup with a fallback: an unknown kind
#: would mean the kernel's contract changed, and guessing a logical width for
#: it would be the silent narrowing this engine does not do.
_LOGICAL = {"f": "float32", "i": "int32"}


def _refuse_name_collision(outputs):
    """An output named 'dispatches' would shadow the dispatch count."""
    if not isinstance(outputs, (list, tuple)):
        return  # not a spec list: let Fused refuse it, with its own message
    for o in outputs:
        if isinstance(o, dict) and o.get("name") == _META:
            raise ValueError(
                f"fused output named {_META!r} is refused: the result mapping "
                f"carries {_META!r} itself (the dispatch count of the run), and "
                "an output would shadow it -- the dispatch fact would then be "
                "unreachable for every run that produced one. "
                "Fix: rename the output, e.g. "
                "{'name': 'sma20_dispatches', 'op': 'sma', 'params': {'w': 20}}."
            )


def _f32_input(series):
    """-> the float32 1-D buffer Fused can read, or a shaped refusal.

    A `Series` is checked here; anything else is handed to the kernel
    untouched, so that Fused's OWN float32 / rank-1 refusal is what a caller
    passing a raw array sees -- not a second, differently-worded copy of it.
    """
    if not isinstance(series, Series):
        return series

    logical = series._logical
    if logical == "text":
        raise ValueError(
            f"fused input Series {series.name!r} is text ({logical!r}), and "
            "fused v1 has no text emitter. A text Series stores "
            "dictionary_encode CODES in its buffer, and those codes are "
            "RANKS, not values -- sma/rsi over them would answer confident "
            "nonsense. Fix: pass a numeric column (nf.from_numpy on the "
            "numbers), or decode with to_numpy() first."
        )
    if logical != "float32":
        raise ValueError(
            f"fused input Series {series.name!r} is {logical!r}; fused v1 is "
            "float32-only and does not cast. A float64 cast would round every "
            "value and an int/bool column has no float window semantics "
            "either. Fix: pass a float32 column -- "
            "nf.from_numpy(nf.to_numpy(s).astype(numpy.float32)) -- or run "
            "the numeric column through nf.rolling_mean / nf.returns, which "
            "are dtype-generic."
        )
    validity = series._validity
    if validity is not None and not bool(validity.all()):
        bad = int((~validity).sum())
        raise ValueError(
            f"fused input Series {series.name!r} carries a validity sidecar "
            f"with {bad} invalid row(s) of {len(series)}. fused v1 has no "
            "validity channel: it reads NaN as a VALUE with IEEE "
            "propagation, and its outputs carry no sidecar, so the caller "
            f"could not tell those {bad} rows from real ones. What it would "
            "read instead is the buffer's own value -- 0.0 on the NaN-ingest "
            "path (nf.from_numpy fills it), the original bytes on an explicit "
            f"validity= ingest -- and answer a number for a row that is "
            "missing. Fix: pass the MATERIALISED ARRAY -- "
            "nf.fused(nf.to_numpy(series), outputs) -- to_numpy() restores "
            "each invalid row as NaN, and NaN propagates through every fused "
            "op exactly as it does in the oracle. Re-ingesting it does NOT "
            "work: nf.from_numpy turns a NaN back into a validity sidecar "
            "with a 0.0 fill (adapters/numpy.py::_ingest_1d), so the round "
            "trip lands on this refusal again."
        )
    return np.ascontiguousarray(series._values)


def fused(kernel, series, outputs):
    """One dispatch, K outputs, as K Series. `Fused` via `kernel.alias`.

    `series` is a float32 `Series` or a rank-1 float32 numpy array.
    `outputs` is Fused's spec list: [{'name', 'op', 'params'?}, ...] in
    dependency order, one dict per output.

    Returns `{name: Series, ..., 'dispatches': int}` -- the Series in
    declaration order, and the dispatch count of the run (1 for any non-empty
    input, 0 for an empty one). Every Series carries `backend='gpu'`: Fused
    owns a wgpu device and always executes on it, there is no CPU path to
    fall back to.

    The op set, the param budget and every refusal are Fused's, verbatim;
    see `docs/API.md` for the contract and the list of what it does not do.
    """
    _refuse_name_collision(outputs)
    results, info = kernel.alias["fused_run"](_f32_input(series), outputs)
    out = {}
    for spec, arr in zip(outputs, results):
        logical = _LOGICAL[arr.dtype.kind]
        out[spec["name"]] = Series(kernel, spec["name"], arr, logical,
                                   backend="gpu")
    out[_META] = int(info["dispatches"])
    return out