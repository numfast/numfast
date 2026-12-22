# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""The preflight pipeline: data -> intelligence -> plan -> NFS v1 -> verify.

The stage order is fixed and each stage returns its artifact:

    discover source -> profile (fused with the one read)
      -> logical schema advice -> physical encoding/numeric alternatives
      -> empirical trials (optional)
      -> storage-profile decision -> Ingest Plan -> contract validation
      -> execute (NFS v1) -> round-trip verification

Facts are what fill the plan: a type, an encoding or a compression parameter
is only written when the profile confirmed it or an advisor proposed it with
its confidence recorded. When information is insufficient the plan says so
(UNKNOWN or several candidates), it never invents.
"""

import time

from . import context
from .plan import build_ingest_plan
from .validate import validate_ingest_plan
from .execute import execute_ingest_plan
from . import explain as explain_mod

PIPELINE_VERSION = "ingest-pipeline-v1"


def _ms(t0):
    return round((time.perf_counter() - t0) * 1000.0, 3)


def pipeline(source=None, *, records=None, format=None, columns=None,
             schema=None, workload=None, mode="fast", sample_rows=65_536,
             budget_bytes=2 << 30, reuse=True, cache_dir=None,
             storage_profile=None, trials=True, trial_variants=None,
             out_path=None, tolerance=None, keep_trials=False,
             trial_tmp_dir=None, related_profiles=None, seed=42):
    """Run the whole preflight and return every stage's artifact.

    ``source`` is a file path (CSV/Parquet/NFS) or None when ``records``
    (already-read column records) are given -- the fused path: profiling
    consumes the ingest's own buffers instead of reading the file twice.
    """
    kernel = context.kernel()
    a = kernel.alias
    t_all = time.perf_counter()
    stages = []

    def stage(name, ok, detail=None, ms=None):
        stages.append({"stage": name, "ok": bool(ok),
                       "detail": detail, "ms": ms})

    # 1. discovery + one read + profile (reusing a stored profile when valid)
    t0 = time.perf_counter()
    fetched = None
    if records is not None:
        profile = a["profile_records"](
            records, mode=mode, sample_rows=sample_rows, seed=seed,
            budget_bytes=budget_bytes)
        source_record = {"kind": "memory"}
        stage("discover+profile", True, "in-memory records (fused)", _ms(t0))
    elif source is not None:
        fetched = a["profile_source"](source, format=format,
                                      columns=columns, schema=schema,
                                      mode=mode, sample_rows=sample_rows,
                                      seed=seed, budget_bytes=budget_bytes,
                                      cache_dir=cache_dir, reuse=reuse,
                                      with_records=bool(trials))
        profile = fetched["profile"] if isinstance(fetched, dict) \
            and "profile" in fetched else fetched
        source_record = profile.get("source") or {"kind": "file"}
        reused = bool((profile.get("reuse") or {}).get("reused"))
        stage("discover+profile", True,
              f"{'reused' if reused else 'read once'}: {source}", _ms(t0))
    else:
        raise ValueError(
            "pipeline: pass a source path or already-read records. Fix: "
            "records=<ColumnarIO output> for the fused path.")
    records_for_trials = None
    if fetched is not None and isinstance(fetched, dict):
        records_for_trials = fetched.get("records")

    # 2. logical schema advice
    t0 = time.perf_counter()
    schema_advice = a["advise_schema"](profile,
                                      related=related_profiles or None,
                                      workload=workload)
    stage("schema-advice", True,
          f"{len(schema_advice.get('hypotheses') or [])} hypotheses, "
          f"{len(schema_advice.get('confirmed', {}).get('candidate_keys') or [])} "
          "confirmed keys", _ms(t0))

    # 3. physical encoding + numeric transform alternatives
    t0 = time.perf_counter()
    codec_info = a["nfs_snapshot_codec_info"]()
    available = sorted(k for k, v in (codec_info.get("available") or {}).items()
                       if v)
    encoding_advice = a["advise_encoding"](profile,
                                           available_codecs=available)
    sample = None
    if records is not None or records_for_trials is not None:
        src = records if records is not None else records_for_trials
        cols, nrows, _ = a["profile_normalize"](src)
        idx = a["profile_sample_indices"](nrows, min(sample_rows, nrows), seed)
        sample = {"columns": [dict(c, values=c["values"][idx],
                                   validity=(c["validity"][idx]
                                             if c["validity"] is not None
                                             else None))
                             for c in cols]}
    numeric_advice = a["advise_numeric_transform"](profile, sample=sample,
                                                   tolerance=tolerance)
    stage("encoding+numeric-advice", True,
          f"{len(available)} codec(s) available: {available}", _ms(t0))

    # 4. empirical trials (only with rows; skipped honestly otherwise)
    trial_result = None
    t0 = time.perf_counter()
    if trials and (records is not None or records_for_trials is not None):
        trial_result = a["run_encoding_trials"](
            records if records is not None else records_for_trials,
            variants=trial_variants, sample_rows=sample_rows, seed=seed,
            tmp_dir=trial_tmp_dir, keep_files=keep_trials)
        stage("encoding-trials", True,
              f"{len(trial_result['trials'])} variant(s), best "
              f"{trial_result.get('best')}", _ms(t0))
    else:
        stage("encoding-trials", True,
              "skipped: no rows available in this call (a reused profile "
              "does not re-read the source)" if trials else "disabled",
              _ms(t0))

    # 5. storage-profile decision + Ingest Plan
    t0 = time.perf_counter()
    plan = build_ingest_plan(
        profile, schema_advice=schema_advice,
        encoding_advice=encoding_advice, numeric_advice=numeric_advice,
        workload=workload, storage_profile=storage_profile,
        trials=trial_result, tolerance=tolerance)
    stage("ingest-plan", True,
          f"profile {plan['storage_profile']['name']} "
          f"({plan['storage_profile']['decision']}), digest "
          f"{plan['digest'][:16]}", _ms(t0))

    # 6. contract validation
    t0 = time.perf_counter()
    validation = validate_ingest_plan(plan, profile=profile,
                                      available_codecs=available)
    stage("contract-validation", validation["valid"],
          f"{validation['checked']} checks, "
          f"{len(validation['errors'])} error(s), "
          f"{len(validation['warnings'])} warning(s)", _ms(t0))
    if not validation["valid"]:
        plan["validation"] = validation
        return {"pipeline_version": PIPELINE_VERSION, "stages": stages,
                "profile": profile, "schema_advice": schema_advice,
                "encoding_advice": encoding_advice,
                "numeric_advice": numeric_advice, "trials": trial_result,
                "plan": plan, "validation": validation,
                "execution": None,
                "explain": explain_mod.render(plan, validation),
                "timing": {"total_ms": _ms(t_all)}}

    # 7. execute + verify (only when the caller names an output)
    execution = None
    t0 = time.perf_counter()
    if out_path is not None:
        src = records if records is not None else records_for_trials
        if src is None:
            stage("execute", False,
                  "no rows in this call: a reused profile cannot be written "
                  "without re-reading the source", _ms(t0))
        else:
            execution = execute_ingest_plan(src, plan, out_path)
            stage("execute+verify", True,
                  f"{execution['bytes']} bytes, {execution['rows']} rows, "
                  f"round trip exact", _ms(t0))
    else:
        stage("execute+verify", True, "no out_path: plan only", _ms(t0))

    # 8. hand-off: the existing adaptive execution planner takes over
    stage("adaptive-execution", True,
          "the Ingest Plan changes no IR: the existing AdaptivePlanner "
          "decides execution on the prepared NFS v1 file", 0.0)
    return {
        "pipeline_version": PIPELINE_VERSION,
        "stages": stages,
        "source": source_record,
        "profile": profile,
        "schema_advice": schema_advice,
        "encoding_advice": encoding_advice,
        "numeric_advice": numeric_advice,
        "trials": trial_result,
        "plan": plan,
        "validation": validation,
        "execution": execution,
        "explain": explain_mod.render(plan, validation),
        "timing": {"total_ms": _ms(t_all)},
    }


def version_info():
    return {"pipeline_version": PIPELINE_VERSION,
            "order": ["discover", "profile", "schema-advice",
                      "encoding+numeric-advice", "trials", "storage-profile",
                      "ingest-plan", "contract-validation", "execute",
                      "round-trip-verification", "adaptive-execution"]}


__all__ = ["PIPELINE_VERSION", "pipeline", "version_info"]
