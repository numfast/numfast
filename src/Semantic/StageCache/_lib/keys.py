# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""The persistent compute-stage key: everything that can change a result.

A node identity (``identity.py``) answers "the same computation on the same
bytes". It deliberately does NOT answer "the same result may be served",
because that also depends on the engine's semantics and on the shape of the
stored value. This module adds the rest, and every added field is a reason a
stale entry must miss:

* the semantic contract of the operation and its family (a contract change
  bumps the version, so old entries are unreachable);
* the logical dtype of the result (an int64 rolling sum is not the float64
  one) and whether the result is nullable;
* the NULL/NaN rules and the numeric precision statement the operation was
  classified with (so an entry written under different rules is a miss);
* the execution settings that can change bits: backend, rounding mode,
  thread-order policy;
* the NFS format identity of the payload container (a payload written by an
  incompatible format version is never read as this key);
* the NumFast package version and this logic's own version.

Path, mtime, machine name and process are provenance only: they never enter
the key. Two machines that compute the same stage share the entry, which is
exact because the payload stores the result's bits -- not a re-rounded
approximation.
"""

from __future__ import annotations

from . import identity, registry

#: Bumped when the key's FIELD SET or meaning changes.
KEY_VERSION = "compute-stage-v1"

#: Bumped when this feature's logic changes in a way that can change what is
#: stored or how it is read. Part of every key, like the dataset adapter's
#: IMPORT/CONVERT logic versions.
LOGIC_VERSION = 1

#: Entry layout marker (payload + manifest conventions).
LAYOUT = "stage-cache-v1"

#: Determinism policy recorded in every key: which execution settings may
#: vary without changing the stored bits. `threads` is "any" because every
#: cacheable v1 op has a fixed accumulation order independent of the thread
#: count (window scans are per-segment sequential; no parallel float
#: reduction is in the whitelist). An op whose result depended on the thread
#: count would have to declare it here and include the setting.
DETERMINISM = {
    "backend": "cpu",
    "rounding": "ieee754-nearest-even",
    "threads": "any",
    "process_state": "none",
}


def _pkg_version():
    try:
        import numfast
        return str(numfast.__version__)
    except Exception:  # noqa: BLE001 - identity must not fail on a version
        return "unknown"


def nfs_format_fields(kernel):
    """Format identity of the payload container, as plain JSON."""
    info = kernel.alias["nfs_snapshot_format_info"]()
    return {
        "name": info["name"],
        "version": list(info["version"]),
        "min_reader": list(info["min_reader"]),
        "metadata_version": info["metadata_version"],
        "endianness": info["endianness"],
    }


def key_fields(kernel, record, dtype):
    """Canonical key fields of one stage (``record`` from identity.py).

    ``dtype`` is the LOGICAL dtype the graph declared for the result. It is
    part of the key so an entry written for another lane can never be served
    (an int64 rolling sum is not the float64 one), and it is checked again
    against the stored payload on read -- a key match is not a type proof by
    itself.
    """
    reg = registry.classify(record["op"])
    if record.get("key") is None:
        raise ValueError(f"stage {record['out']!r} has no content identity")
    if not reg["cacheable"]:
        raise ValueError(f"stage op {record['op']!r} is not cacheable")
    return {
        "kind": "compute-stage",
        "key_version": KEY_VERSION,
        "logic_version": LOGIC_VERSION,
        "layout": LAYOUT,
        "op": record["op"],
        "contract": reg["contract"],
        "contract_family": registry.CONTRACT_FAMILY,
        "registry_version": registry.REGISTRY_VERSION,
        "identity": record["key"],
        "identity_version": identity.IDENTITY_VERSION,
        "dtype": str(dtype),
        "null_rules": reg["null_rules"],
        "precision": reg["precision"],
        "determinism": dict(DETERMINISM),
        "nfs": nfs_format_fields(kernel),
        "numfast_version": _pkg_version(),
    }


def version_info():
    return {
        "key_version": KEY_VERSION,
        "logic_version": LOGIC_VERSION,
        "layout": LAYOUT,
        "determinism": dict(DETERMINISM),
    }
