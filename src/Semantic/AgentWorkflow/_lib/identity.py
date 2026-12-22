# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""Identity binding: a reference is checked against the artifact it names.

A Task Specification carries identifiers -- source content hash, Data Profile
id, Logical Schema id, Ingest Plan id, NFS dataset id. Syntactic validity is
not identity: an agent can write a well-formed hash that belongs to a
different file, a stale profile or a foreign plan. This module closes that
gap at the two points where the artifacts are actually in hand:

* ``prepare`` records the identities it really used in the NFS file's own
  metadata (source content hash, profile id, schema artifact id, plan id,
  rows, columns);
* ``execute`` compares the specification's references with that recorded
  provenance AND with the bytes it is about to compute on (the NFS file's
  SHA-256, its decoded schema and row count), before a single row moves and
  before any output file is written.

A mismatch is a NAMED refusal with the wanted and the found value. A missing
binding is refused too: "not checked" is never reported as "matched".
"""

from __future__ import annotations

import hashlib
import json
import os

from . import contracts, security

PROVENANCE_VERSION = "s26-dataset-provenance-v1"
PROVENANCE_KEY = "s26_provenance"
TRANSFORMATION_REGISTRY_VERSION = "s26-numeric-transforms-v1"


def _canon(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"),
                      default=str)


def profile_identity(profile):
    """The id of one Data Profile: SHA-256 over its canonical JSON.

    The same function the Python adapter uses, so a profile id in a
    specification is reproducible from the profile itself.
    """
    return "sha256:" + hashlib.sha256(
        _canon(profile).encode("utf-8")).hexdigest()


def transform_identity(t):
    """Stable id of one advisory transform record (version + content)."""
    body = {k: t.get(k) for k in ("column", "transform", "status",
                                 "reversible", "requires_tolerance",
                                 "applied", "why")}
    body["registry_version"] = TRANSFORMATION_REGISTRY_VERSION
    return "sha256:" + hashlib.sha256(
        _canon(body).encode("utf-8")).hexdigest()


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            b = fh.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _refuse(code, message, **details):
    security.refuse(code, message, **details)


def _same_path(a, b):
    if not a or not b:
        return None
    return os.path.normcase(os.path.realpath(os.path.abspath(str(a)))) == \
        os.path.normcase(os.path.realpath(os.path.abspath(str(b))))


# ------------------------------------------------------------------ prepare
def dataset_provenance(*, source=None, source_sha256=None, source_bytes=None,
                       source_format=None, records_origin="source-read",
                       profile_id=None, schema_id=None, plan=None, rows=None,
                       columns=None, contract_registry_version=None,
                       transforms=None):
    """The provenance record ``prepare`` writes into the NFS metadata.

    Every value is the identity of the artifact that was actually used, not
    a value copied from the request: ``source_sha256`` is the hash of the
    bytes that were read, ``plan_id`` is the plan's own canonical digest.
    """
    plan = plan or {}
    prov = {
        "version": PROVENANCE_VERSION,
        "source": (None if source is None else {
            "path": str(source),
            "sha256": source_sha256,
            "bytes": source_bytes,
            "format": source_format,
            "origin": records_origin,
        }),
        "profile_id": profile_id,
        "schema_id": schema_id,
        "plan_id": ("sha256:" + str(plan.get("digest"))
                    if plan.get("digest") else None),
        "plan_digest": plan.get("digest"),
        "contract_registry_version": contract_registry_version,
        "transformation_registry_version": TRANSFORMATION_REGISTRY_VERSION,
        "transforms": [dict(t, id=transform_identity(t),
                            registry_version=TRANSFORMATION_REGISTRY_VERSION)
                       for t in (transforms or [])],
        "rows": None if rows is None else int(rows),
        "columns": list(columns or []),
        "created_by": "numfast S26 prepare",
    }
    return prov


def matches(prov, spec):
    """Compare a dataset's provenance with a Task Specification.

    Returns ``(checks, errors)``: one record per bound identity with
    ``ok`` True/False/None (None = the specification does not claim it, so
    nothing is asserted) and a named error for every False.
    """
    spec = spec or {}
    prov = prov or {}
    src = (spec.get("source") or {})
    prof = (spec.get("profile") or {})
    sch = (spec.get("schema") or {})
    ip = (spec.get("ingest_plan") or {})
    ds = (spec.get("dataset") or {})
    psrc = prov.get("source") or {}
    checks, errors = [], []

    def one(name, want, got, code, detail=None):
        if want in (None, "", {}):
            checks.append({"binding": name, "ok": None, "want": None,
                           "got": got, "why": "not claimed by the spec"})
            return
        ok = want == got
        checks.append({"binding": name, "ok": ok, "want": want, "got": got})
        if not ok:
            errors.append({"code": code, "binding": name, "want": want,
                           "got": got, **({"detail": detail} if detail
                                          else {})})

    one("source.sha256", src.get("sha256"), psrc.get("sha256"),
        "SOURCE_IDENTITY_MISMATCH",
        "the dataset was not prepared from the source the spec names")
    if src.get("kind") == "file":
        same = _same_path(src.get("path"), psrc.get("path"))
        if same is False:
            errors.append({"code": "SOURCE_PATH_MISMATCH",
                           "binding": "source.path",
                           "want": src.get("path"), "got": psrc.get("path")})
            checks.append({"binding": "source.path", "ok": False,
                           "want": src.get("path"), "got": psrc.get("path")})
        else:
            checks.append({"binding": "source.path", "ok": same,
                           "want": src.get("path"), "got": psrc.get("path")})
    one("profile.id", prof.get("id"), prov.get("profile_id"),
        "PROFILE_IDENTITY_MISMATCH",
        "the dataset was prepared from a different (or unrecorded) profile")
    one("schema.id", sch.get("id"), prov.get("schema_id"),
        "SCHEMA_IDENTITY_MISMATCH",
        "the dataset was not prepared from this logical schema artifact")
    one("ingest_plan.id", ip.get("id"), prov.get("plan_id"),
        "INGEST_PLAN_IDENTITY_MISMATCH",
        "the Ingest Plan in the spec is not the plan that wrote this dataset")
    one("ingest_plan.contract_registry_version",
        ip.get("contract_registry_version"),
        prov.get("contract_registry_version"),
        "CONTRACT_REGISTRY_IDENTITY_MISMATCH",
        "the dataset was prepared under a different contract registry")
    if ds.get("rows") is not None:
        one("dataset.rows", int(ds["rows"]), prov.get("rows"),
            "DATASET_ROW_COUNT_MISMATCH")
    return checks, errors


# ------------------------------------------------------------------ execute
def check_dataset(spec, table, dataset_info, *, policy=None):
    """Prove the loaded dataset is the one the specification describes.

    Three independent comparisons, all before any computation:

    1. the NFS file's content hash equals ``dataset.dataset_id`` and its
       decoded row count equals ``dataset.rows`` -- the bytes on disk;
    2. the file's recorded provenance matches the source/profile/schema/
       plan references -- the artifact chain;
    3. the decoded columns and dtypes equal ``schema.fields`` -- the schema.

    Returns a report; raises a named :class:`security.Refusal` on mismatch.
    """
    spec = spec or {}
    ds = spec.get("dataset") or {}
    info = dataset_info or {}
    path = info.get("path")
    actual_sha = info.get("sha256")
    want_id = ds.get("dataset_id")
    if not want_id:
        _refuse("DATASET_IDENTITY_MISSING",
                "the Task Specification names no dataset_id: the NFS "
                "content identity is never assumed",
                path=path)
    if not actual_sha:
        _refuse("DATASET_IDENTITY_UNREADABLE",
                "the dataset's content hash could not be computed", path=path)
    if "sha256:" + actual_sha != want_id:
        _refuse("DATASET_IDENTITY_MISMATCH",
                "the NFS file is not the dataset the specification names "
                "(swapped or modified file)", path=path,
                want=want_id, got="sha256:" + actual_sha)
    rows = len(table)
    if ds.get("rows") is not None and int(ds["rows"]) != rows:
        _refuse("DATASET_ROW_COUNT_MISMATCH",
                "the decoded row count is not the specified one",
                want=int(ds["rows"]), got=rows)
    prov = (info.get("metadata") or {}).get(PROVENANCE_KEY)
    if prov is None:
        prov = ((info.get("metadata") or {}).get("user") or {}).get(
            PROVENANCE_KEY)
    if not isinstance(prov, dict):
        _refuse("DATASET_PROVENANCE_MISSING",
                "the NFS dataset carries no S26 provenance record: the "
                "specification's references cannot be bound to it",
                path=path, metadata_keys=sorted((info.get("metadata") or {})))
    checks, errors = matches(prov, spec)
    if errors:
        first = errors[0]
        _refuse(first["code"], first.get("detail") or "identity mismatch",
                binding=first.get("binding"), want=first.get("want"),
                got=first.get("got"), all_errors=errors[:8])
    # the contract registry and the transforms are identities too: a dataset
    # written under another registry, or with an applied transform, is not
    # the one a reader of this specification expects.
    prov_reg = prov.get("contract_registry_version")
    if prov_reg is not None and prov_reg != contracts.CONTRACT_VERSION:
        _refuse("CONTRACT_REGISTRY_MISMATCH",
                "the dataset was prepared under a different contract "
                "registry version", want=contracts.CONTRACT_VERSION,
                got=prov_reg)
    applied = [t for t in prov.get("transforms") or [] if t.get("applied")]
    if applied:
        _refuse("TRANSFORM_APPLIED",
                "the dataset was written with a storage transform applied; "
                "the restore path does not invert it", transforms=applied[:8])
    for t in prov.get("transforms") or []:
        if t.get("registry_version") != TRANSFORMATION_REGISTRY_VERSION:
            _refuse("TRANSFORM_REGISTRY_MISMATCH",
                    "the dataset records a transform from another registry",
                    want=TRANSFORMATION_REGISTRY_VERSION,
                    got=t.get("registry_version"))
        want = transform_identity(t)
        if t.get("id") != want:
            _refuse("TRANSFORM_IDENTITY_MISMATCH",
                    "the recorded transform does not match its own identity",
                    column=t.get("column"), transform=t.get("transform"),
                    want=want, got=t.get("id"))
    # schema: names, order and dtypes of the decoded table
    fields = (spec.get("schema") or {}).get("fields") or {}
    got_fields = {n: table.column(n).dtype for n in table.names}
    if list(table.names) != list(fields):
        _refuse("DATASET_SCHEMA_MISMATCH",
                "the decoded dataset columns differ from the accepted "
                "logical schema (names or order)",
                want=list(fields), got=list(table.names))
    bad = {n: {"want": fields[n], "got": got_fields.get(n)}
           for n in fields if fields[n] != got_fields.get(n)}
    if bad:
        _refuse("DATASET_DTYPE_MISMATCH",
                "the decoded dataset dtypes differ from the accepted "
                "logical schema", columns=bad)
    return {
        "dataset_id": want_id,
        "actual_content_sha256": "sha256:" + actual_sha,
        "rows": rows,
        "schema_fields": len(fields),
        "provenance": prov,
        "bindings": checks,
        "all_bound": all(c["ok"] for c in checks if c["ok"] is not None),
        "checked_before_computation": True,
    }


def bind_source(spec, *, allowed_roots=None, limits=None):
    """If the source file is reachable, its bytes must be the claimed ones."""
    src = (spec or {}).get("source") or {}
    if src.get("kind") != "file":
        return {"checked": False, "why": "the source is not a file"}
    want = src.get("sha256")
    if not want:
        _refuse("SOURCE_IDENTITY_MISSING",
                "a file source in an executed specification must carry its "
                "sha256", path=src.get("path"))
    real = security.check_path(src.get("path"), allowed_roots=allowed_roots,
                               must_exist=True, want_file=True, limits=limits)
    got = sha256_file(real)
    if got != want:
        _refuse("SOURCE_IDENTITY_MISMATCH",
                "the source file changed since the specification was made",
                path=real, want=want, got=got)
    return {"checked": True, "path": real, "sha256": got}
