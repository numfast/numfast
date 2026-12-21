# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""Content-addressed identity of IR nodes (a Merkle key over the job DAG).

Why this exists
---------------
The Planner's CSE key compares array params by OBJECT IDENTITY (see
``TableExpr/_lib/plan.py: node_identity``): it is correct inside one process
and one execution, and meaningless across runs. A persistent cache needs an
identity that survives a process restart, so every param is reduced to a
CONTENT digest here and every node key is the hash of (operation, input keys,
param digests). Two runs over the same bytes produce the same keys on any
machine; a changed byte anywhere upstream produces a different key for every
dependent node.

What the key covers
-------------------
* the operation name;
* each input node's key, recursively (so upstream results are covered);
* every param, content-addressed: scalars by exact value/bit pattern,
  arrays by dtype + shape + raw bytes, dictionaries/sequences element-wise,
  long sequences by a digest of their canonical form;
* the identity version below.

What it does NOT cover (by design, added later by the stage key):
* the semantic contract version of the operation, dtype/schema of the
  result, NULL rules, precision rules, backend and engine versions -- those
  live in ``keys.py`` so a contract change never has to reinterpret an
  identity.

Param values with no content identity (an opaque carrier object) make the
node -- and every node downstream of it -- non-cacheable with a named
reason. That is the only safe direction: a guessed identity could serve a
wrong result.
"""

from __future__ import annotations

import hashlib
import json
import struct
import weakref

import numpy as np

#: Bumped when the encoding below changes; part of every node key.
IDENTITY_VERSION = "stage-identity-v2"

#: Sequences longer than this are digested instead of stored element-wise
#: (they are only ever compared through their digest anyway).
_LONG_SEQ = 16


class Unsupported(Exception):
    """A param value has no content identity; the node is not cacheable."""


def _sha(data):
    h = hashlib.sha256()
    h.update(data)
    return h.hexdigest()


# Content digests of arrays, memoized per live array object.
#
# SAFE BECAUSE OF THE ENGINE'S OWN IMMUTABILITY CONTRACT, not because arrays
# are presumed constant: a chain's source arrays are snapshot copies taken at
# query() build (owner decision 2026-12-07: a later source mutation must not
# leak in) and driver-produced buffers are never mutated after they are
# written. The memo is keyed by object identity AND guarded by a weakref, so
# a freed array's id can never be reused for a different digest; an in-place
# mutation of a still-live array between two plans would be stale, which is
# exactly the mutation the engine contract forbids. Immutable NFS payload
# arrays benefit the most: one SHA-256 per array per process instead of one
# per plan.
_DIGEST_MEMO = {}
_MEMO_MAX = 4096


def clear_digest_memo():
    """Drop the per-process array digest memo (tests / embedders)."""
    _DIGEST_MEMO.clear()


def _prune_memo():
    dead = [k for k, (ref, _) in _DIGEST_MEMO.items() if ref() is None]
    for k in dead:
        del _DIGEST_MEMO[k]
    if len(_DIGEST_MEMO) > _MEMO_MAX:
        _DIGEST_MEMO.clear()


def _array_digest(ac):
    """SHA-256 of dtype + shape + raw bytes, memoized for live arrays."""
    shape = tuple(int(d) for d in ac.shape)
    key = id(ac)
    got = _DIGEST_MEMO.get(key)
    if got is not None:
        ref, (dt, sh, digest) = got
        if ref() is ac and dt == ac.dtype.str and sh == shape:
            return digest
    h = hashlib.sha256()
    h.update(ac.dtype.str.encode())
    h.update(b":")
    h.update(str(shape).encode())
    h.update(b":")
    h.update(memoryview(ac).cast("B"))
    digest = h.hexdigest()
    try:
        if len(_DIGEST_MEMO) >= _MEMO_MAX:
            _prune_memo()
        _DIGEST_MEMO[key] = (weakref.ref(ac), (ac.dtype.str, shape, digest))
    except TypeError:      # an array-like that cannot be weakly referenced
        pass
    return digest


def canonical(obj):
    """Canonical JSON text: sorted keys, no insignificant whitespace."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False)


def _scalar_identity(v):
    """Identity of one scalar, exact for every Python/NumPy scalar."""
    if v is None:
        return ["null"]
    if isinstance(v, (bool, np.bool_)):
        return ["b", bool(v)]
    if isinstance(v, (int, np.integer)):
        return ["i", int(v)]
    if isinstance(v, (float, np.floating)):
        # Bit pattern, not repr: -0.0, NaN payloads and subnormals stay
        # distinct, so two params are equal only when they are equal bits.
        return ["f", struct.pack(">d", float(v)).hex()]
    if isinstance(v, str):
        return ["s", v]
    if isinstance(v, complex):
        return ["c", struct.pack(">dd", v.real, v.imag).hex()]
    raise Unsupported(f"scalar of type {type(v).__name__}")


def _array_identity(a):
    """dtype + shape + exact bytes of one array (object arrays element-wise)."""
    a = np.asarray(a)
    if a.dtype == object:
        items = [_scalar_identity(x) for x in a.reshape(-1)]
        return ["ao", list(a.shape), _sha(canonical(items).encode())]
    if a.dtype.kind in ("U", "S"):
        return ["as", a.dtype.str, list(a.shape),
                _sha(canonical([str(x) for x in a.reshape(-1)]).encode())]
    ac = np.ascontiguousarray(a)
    return ["a", ac.dtype.str, list(ac.shape), _array_digest(ac)]


def param_identity(value):
    """Canonical content identity of ONE IR param value.

    Raises ``Unsupported`` when the value has no content identity; callers
    turn that into a non-cacheable node with the reason attached.
    """
    if isinstance(value, np.ndarray):
        if isinstance(value, np.ma.MaskedArray):
            # asarray would silently drop the mask: two arrays with equal
            # data and different masks would share an identity.
            raise Unsupported("masked array param (mask has no identity "
                              "here; pass data and mask separately)")
        return _array_identity(value)
    if isinstance(value, np.generic):
        return _scalar_identity(value)
    if isinstance(value, (bool, int, float, complex, str)) or value is None:
        return _scalar_identity(value)
    if isinstance(value, (bytes, bytearray, memoryview)):
        return ["y", _sha(bytes(value))]
    if hasattr(value, "dtype") and hasattr(value, "__array__"):
        # Array-like carriers (e.g. a masked array) reduce to their array.
        try:
            return _array_identity(np.asarray(value))
        except Exception as e:  # noqa: BLE001 - no identity is not an error
            raise Unsupported(
                f"{type(value).__name__} could not be reduced to an array "
                f"({e})") from None
    if isinstance(value, (list, tuple)):
        items = [param_identity(x) for x in value]
        tag = "list" if isinstance(value, list) else "tuple"
        if len(items) > _LONG_SEQ:
            return ["seq", tag, len(items), _sha(canonical(items).encode())]
        return ["seq", tag, items]
    if isinstance(value, dict):
        # A KEY's type is part of the identity: str(k) would give int 1 and
        # str "1" the same name, and {1: x} and {"1": x} the same digest.
        items = [[param_identity(k), param_identity(value[k])]
                 for k in value]
        items.sort(key=lambda kv: canonical(kv[0]))
        if len(items) > _LONG_SEQ:
            return ["map", len(items), _sha(canonical(items).encode())]
        return ["map", items]
    raise Unsupported(f"param of type {type(value).__name__} has no content "
                      "identity")


def _nrows(job):
    """Row count of a source leaf, or None for a derived node."""
    if job.get("op") != "series":
        return None
    values = (job.get("params") or {}).get("values")
    try:
        return int(len(values))
    except TypeError:
        return None


def node_records(jobs):
    """One identity record per job, in job order.

    Record: ``{out, op, inputs, key, reason, leaf, nrows, params}``.
    ``key`` is None exactly when the node (or an upstream) has no content
    identity; ``reason`` then names the first cause.
    """
    keys = {}
    records = []
    for job in jobs:
        op = str(job.get("op"))
        out = str(job.get("out"))
        inputs = [str(x) for x in (job.get("inputs") or ())]
        params = job.get("params") or {}
        names = sorted(params, key=str)
        rec = {"out": out, "op": op, "inputs": inputs, "params": names,
               "leaf": op == "series", "nrows": _nrows(job), "key": None,
               "reason": None}
        bad_input = next((i for i in inputs if keys.get(i) is None), None)
        if bad_input is not None:
            rec["reason"] = f"upstream node {bad_input!r} has no identity"
            keys[out] = None
            records.append(rec)
            continue
        try:
            pid = [[name, param_identity(params[name])] for name in names]
        except Unsupported as e:
            rec["reason"] = str(e)
            keys[out] = None
            records.append(rec)
            continue
        h = hashlib.sha256()
        h.update(IDENTITY_VERSION.encode())
        h.update(b"\0")
        h.update(op.encode())
        h.update(b"\0")
        for i in inputs:
            h.update(keys[i].encode())
            h.update(b"\0")
        h.update(canonical(pid).encode())
        key = h.hexdigest()
        rec["key"] = key
        keys[out] = key
        records.append(rec)
    return records


def version_info():
    return {"identity_version": IDENTITY_VERSION,
            "digest": "sha256(dtype, shape, raw bytes), memoized per live array",
            "param_rules": ["scalars: exact value or bit pattern",
                            "arrays: dtype + shape + raw bytes",
                            "sequences/maps: element-wise, digested when long;"
                            " map keys typed (int 1 != str '1')",
                            "opaque carrier: Unsupported (node not cached)"]}
