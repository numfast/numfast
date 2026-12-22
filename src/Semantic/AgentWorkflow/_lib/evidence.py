# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""The Execution Evidence Report: what ran, where, how fast, validated how.

One JSON document per executed task, with the fields a reviewer needs to
reproduce or reject the claim: task and spec identity, every artifact ID,
the contracts, the execution graph, the chosen AND actually used backend,
labelled cost estimates, cache decisions, stages, timings, memory, output
schema and checksum, and the validation levels that really ran.

Validation levels are named separately -- structural, contract,
differential, property -- and a formal proof is never claimed: ordinary
testing is not a proof, and the report says so.
"""

from __future__ import annotations

import hashlib
import json

from . import security

EVIDENCE_VERSION = "execution-evidence-v1"
VALIDATION_LEVELS = ("structural", "contract", "differential", "property")
REQUIRED = ("evidence_version", "task_id", "spec_version", "spec_digest",
            "input_identity", "profile_id", "ingest_plan_id", "nfs_identity",
            "schema_artifact_id", "operation_contracts", "execution_graph",
            "backend", "cost", "cache_decisions", "stages", "timings",
            "peak_rss_bytes", "output_schema", "output_checksum",
            "validation", "warnings", "limitations")


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False)


def digest(obj):
    return "sha256:" + hashlib.sha256(canonical(obj).encode("utf-8")).hexdigest()


def table_checksum(table):
    """Content checksum of a result Table: names, dtypes, values, validity.

    Uses the public Arrow export when pyarrow exists; otherwise hashes the
    NumPy view plus the validity mask and SAYS that a TEXT dictionary is not
    covered exactly.
    """
    h = hashlib.sha256()
    exact = True
    for name in table.names:
        col = table.column(name)
        h.update(name.encode("utf-8"))
        h.update(b"\x00")
        h.update(str(col.dtype).encode("utf-8"))
        h.update(b"\x00")
        try:
            arr = col.to_arrow()
            h.update(_arrow_bytes(arr))
        except Exception:
            import numpy as np
            h.update(np.ascontiguousarray(col.to_numpy_view()).tobytes())
            v = col.validity
            if v is not None:
                h.update(np.ascontiguousarray(v).tobytes())
            if col.dtype == "text":
                exact = False
    return {"algorithm": "sha256" if exact else
            "sha256(values+validity; TEXT dictionary not covered)",
            "digest": "sha256:" + h.hexdigest(), "exact": exact}


def _arrow_bytes(arr):
    import pyarrow as pa
    buf = pa.BufferOutputStream()
    if isinstance(arr, pa.Table):
        with pa.ipc.new_stream(buf, arr.schema) as w:
            w.write_table(arr)
    else:
        t = pa.table({"v": arr})
        with pa.ipc.new_stream(buf, t.schema) as w:
            w.write_table(t)
    return buf.getvalue().to_pybytes()


def output_schema(table):
    return [{"name": n, "dtype": table.column(n).dtype,
             "backend": table.column(n).backend} for n in table.names]


def measure_rss():
    """Peak RSS in bytes when a meter exists, else None (never a fake 0)."""
    try:
        import psutil
        return {"peak_rss_bytes": int(psutil.Process().memory_info().rss),
                "basis": "psutil current RSS (a sample, not a peak)",
                "measured": True}
    except Exception:
        return {"peak_rss_bytes": None, "measured": False,
                "basis": "no RSS meter available in this process"}


def build(*, task_id, spec_version, spec_digest, input_identity, profile_id,
          ingest_plan_id, nfs_identity, schema_artifact_id, operation_contracts,
          execution_graph, backend, cost, cache_decisions, stages, timings,
          peak_rss_bytes, output_schema, output_checksum, validation,
          warnings=None, limitations=None, metadata=None):
    """Assemble and validate one report."""
    ev = {
        "evidence_version": EVIDENCE_VERSION,
        "task_id": task_id,
        "spec_version": spec_version,
        "spec_digest": spec_digest,
        "input_identity": input_identity,
        "profile_id": profile_id,
        "ingest_plan_id": ingest_plan_id,
        "nfs_identity": nfs_identity,
        "schema_artifact_id": schema_artifact_id,
        "operation_contracts": operation_contracts,
        "execution_graph": execution_graph,
        "backend": backend,
        "cost": cost,
        "cache_decisions": cache_decisions,
        "stages": stages,
        "timings": timings,
        "peak_rss_bytes": peak_rss_bytes,
        "output_schema": output_schema,
        "output_checksum": output_checksum,
        "validation": validation,
        "warnings": warnings or [],
        "limitations": limitations or [],
        "metadata": metadata or {},
    }
    ev["validation_summary"] = summarize_validation(validation)
    ev["evidence_digest"] = digest(ev)
    return ev


def summarize_validation(validation):
    """Which levels ran, and what the actual confirmation is."""
    out = {}
    for level in VALIDATION_LEVELS:
        rec = (validation or {}).get(level)
        out[level] = {
            "ran": bool(rec and rec.get("ran")),
            "passed": (rec.get("passed") if rec else None),
            "detail": (rec or {}).get("detail"),
        }
    proof = (validation or {}).get("formal_proof") or {}
    out["formal_proof"] = {"claimed": bool(proof.get("claimed")),
                           "why": proof.get("why") or
                           "ordinary testing is not a formal proof"}
    ran = [k for k in VALIDATION_LEVELS if out[k]["ran"]]
    all_ok = all(out[k]["passed"] for k in ran) if ran else None
    out["level"] = ("none" if not ran else
                    "differential" if "differential" in ran else
                    "property" if "property" in ran else
                    "contract" if "contract" in ran else "structural")
    out["confirmed"] = all_ok
    out["statement"] = (
        "no independent oracle ran: the confirmation is "
        f"{out['level']} only" if "differential" not in ran
        else "an independent oracle ran and passed" if all_ok
        else "an independent oracle ran and did not pass")
    return out


def validate(ev):
    errors, warnings = [], []
    for k in REQUIRED:
        if k not in ev:
            errors.append({"code": "EVIDENCE_MISSING_FIELD", "field": k})
    if ev.get("evidence_version") != EVIDENCE_VERSION:
        errors.append({"code": "EVIDENCE_VERSION", "field":
                       "evidence_version"})
    body = {k: v for k, v in ev.items() if k != "evidence_digest"}
    if ev.get("evidence_digest") != digest(body):
        errors.append({"code": "EVIDENCE_DIGEST", "field": "evidence_digest"})
    be = ev.get("backend") or {}
    if not be.get("chosen"):
        errors.append({"code": "EVIDENCE_NO_BACKEND", "field":
                       "backend.chosen"})
    if not be.get("used"):
        warnings.append({"code": "EVIDENCE_NO_USED_BACKEND",
                         "message": "the actually used backend was not "
                                    "recorded"})
    vs = ev.get("validation_summary") or summarize_validation(
        ev.get("validation"))
    if (vs.get("formal_proof") or {}).get("claimed"):
        errors.append({"code": "EVIDENCE_FALSE_PROOF",
                       "message": "a formal proof was claimed by ordinary "
                                  "testing"})
    if not (ev.get("output_checksum") or {}).get("digest"):
        errors.append({"code": "EVIDENCE_NO_CHECKSUM", "field":
                       "output_checksum"})
    graph = ev.get("execution_graph") or {}
    if not graph.get("nodes"):
        warnings.append({"code": "EVIDENCE_NO_GRAPH",
                         "message": "the execution graph is empty"})
    try:
        security.check_json(ev)
    except security.Refusal as r:
        errors.append({"code": r.code, "message": r.message})
    return {"valid": not errors, "errors": errors, "warnings": warnings,
            "validation_level": vs.get("level"),
            "confirmed": vs.get("confirmed")}
