# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""Canonical JSON form of an IR node list - the cross-language comparison.

The real IR cannot be compared between runtimes as-is: `out` names are
per-chain counters, `params` carry numpy arrays (not JSON serializable), and
key order is not defined. This module normalizes it without inventing a second
IR:

- `out` ids are renamed in node order (`n0`, `n1`, ...) and `inputs` are
  rewritten with the same map;
- buffers become `{"dtype", "shape", "b64"}`: little-endian raw bytes, base64,
  bool normalized to uint8 (the TS storage);
- scalars: integers -> ``"i:<n>"``, non-integral floats -> ``"f64:<16 hex>"
  of the IEEE bits``, NaN/+-Inf -> ``"NaN"/"Inf"/"-Inf"``, -0.0 ->
  ``"f64:8000000000000000"`` (the sign is data), None -> null;
- dict keys are sorted.

The TS runtime (`numfast-native/ts-relational/src/ir.ts`) implements the same
rules; both must equal the checked-in golden for the same fixture programs.
"""
import base64
import math
import struct

import numpy as np

#: IEEE bits of -0.0, spelled out so the sign of zero survives JSON.
_NEG_ZERO = "f64:8000000000000000"


def _canon_number(v):
    f = float(v)
    if math.isnan(f):
        return "NaN"
    if f == math.inf:
        return "Inf"
    if f == -math.inf:
        return "-Inf"
    if f == 0.0:
        return _NEG_ZERO if math.copysign(1.0, f) < 0 else "i:0"
    if f.is_integer() and abs(f) <= 2 ** 53:
        return f"i:{int(f)}"
    bits = struct.unpack("<Q", struct.pack("<d", f))[0]
    return "f64:%016x" % bits


def _canon_buffer(a):
    a = np.ascontiguousarray(a)
    if a.dtype == np.dtype(bool):
        a = a.astype(np.uint8)
    if a.dtype.byteorder == ">" or (a.dtype.byteorder == "=" and
                                   not np.little_endian):
        a = a.astype(a.dtype.newbyteorder("<"))
    return {"dtype": a.dtype.name, "shape": list(a.shape),
            "b64": base64.b64encode(a.tobytes()).decode("ascii")}


def canon_value(v):
    """One canonical param value (see the module docstring for the rules)."""
    if v is None:
        return None
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, str):
        return v
    if isinstance(v, np.ndarray):
        return _canon_buffer(v)
    if isinstance(v, (int, np.integer)):
        return f"i:{int(v)}"
    if isinstance(v, (float, np.floating)):
        return _canon_number(v)
    if isinstance(v, (list, tuple)):
        return [canon_value(x) for x in v]
    if isinstance(v, dict):
        return {k: canon_value(v[k]) for k in sorted(v)}
    raise TypeError(f"no canonical form for {type(v).__name__}")


def canonical_ir(jobs):
    """Canonical JSON-able form of a node list (see the module docstring)."""
    rename = {nd["out"]: f"n{i}" for i, nd in enumerate(jobs)}
    out = []
    for i, nd in enumerate(jobs):
        out.append({
            "op": nd["op"],
            "inputs": [rename[x] for x in nd["inputs"]],
            "params": {k: canon_value(nd["params"][k])
                       for k in sorted(nd["params"])},
            "out": f"n{i}",
        })
    return out
