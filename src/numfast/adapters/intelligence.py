# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""Data-intelligence adapter: Series/Table/path <-> profiler/plan records.

The numfast boundary of the DataProfiler, SchemaAdvisor, EncodingAdvisor and
IngestPlanner Extensions. It hands the Extensions plain column records (the
same shape ColumnarIO returns) and adds no logic of its own:

* a Series becomes one record: its int32 TEXT codes plus the dictionary
  sidecar, its validity mask, its Schema record -- never N materialised
  strings and never a copy of the values;
* a Table becomes one record per column;
* a path goes through the DataProfiler's source reader (CSV/Parquet/NFS,
  read once, profile fused with that read);
* a numpy array is exposed column by column with its real numpy dtype
  recorded (NumFast lanes are int32/int64/float32/float64/bool, so wider or
  unsigned dtypes are profiled under the nearest lane but their true dtype
  is what the profile reports).

Nothing here writes a file or changes a value.
"""

import numpy as np

from .._lib.series import Series
from .._lib.table import Table


def _kernel():
    import numfast as nf
    return nf.get_kernel()


def _lane(dtype):
    k = np.dtype(dtype).kind
    if k == "b":
        return "bool"
    if k == "f":
        return "float32" if np.dtype(dtype).itemsize <= 4 else "float64"
    if k == "u":
        return "int32" if np.dtype(dtype).itemsize <= 4 else "int64"
    if k in "i":
        return "int32" if np.dtype(dtype).itemsize <= 4 else "int64"
    return "text"


def series_record(s: Series) -> dict:
    """One Series -> one profiler record (no data copy)."""
    if not isinstance(s, Series):
        raise TypeError(f"expected a Series, got {type(s).__name__}")
    rec = {"name": s.name, "logical": s.dtype, "values": s._values,
           "validity": s._validity, "schema": dict(s._schema)}
    if s.dtype == "text":
        rec["dictionary"] = s._sidecar.get("values") if s._sidecar else None
    return rec


def table_records(t: Table) -> dict:
    if not isinstance(t, Table):
        raise TypeError(f"expected a Table, got {type(t).__name__}")
    return {"columns": {n: series_record(t.column(n)) for n in t.names},
            "row_count": len(t)}


def array_records(arr) -> dict:
    a = np.asarray(arr)
    if a.ndim == 0:
        raise ValueError("profile: a 0-d array has no rows. Fix: reshape it.")
    if a.ndim == 1:
        cols = [("v", a)]
    else:
        flat = a.reshape(a.shape[0], -1)
        cols = [(f"c{i}", flat[:, i]) for i in range(flat.shape[1])]
    return {"columns": [{"name": nm, "values": v, "logical": _lane(v.dtype),
                         "dtype_string": str(v.dtype)} for nm, v in cols],
            "row_count": int(a.shape[0])}


def records_of(source) -> dict:
    """Series | Table | ndarray -> the readers' column-record shape."""
    if isinstance(source, Series):
        return {"columns": {source.name: series_record(source)},
                "row_count": len(source)}
    if isinstance(source, Table):
        return table_records(source)
    if isinstance(source, np.ndarray):
        return array_records(source)
    raise TypeError(
        f"expected Series, Table or numpy.ndarray, got "
        f"{type(source).__name__}. Fix: pass one of those, or a file path.")


def profile(kernel, source, *, format=None, columns=None, schema=None,
            mode="fast", sample_rows=65_536, seed=42, budget_bytes=2 << 30,
            cache_dir=None, reuse=True, is_stream=False):
    """Profile a path or an in-memory object; returns the profile dict."""
    a = kernel.alias
    if isinstance(source, (Series, Table, np.ndarray)):
        return a["profile_records"](records_of(source), mode=mode,
                                    sample_rows=sample_rows, seed=seed,
                                    budget_bytes=budget_bytes,
                                    is_stream=is_stream)
    return a["profile_source"](source, format=format, columns=columns,
                               schema=schema, mode=mode,
                               sample_rows=sample_rows, seed=seed,
                               budget_bytes=budget_bytes,
                               cache_dir=cache_dir, reuse=reuse,
                               is_stream=is_stream)


def ingest_plan(kernel, source, *, format=None, columns=None, schema=None,
                workload=None, mode="fast", sample_rows=65_536,
                budget_bytes=2 << 30, cache_dir=None, reuse=True,
                storage_profile=None, trials=True, trial_variants=None,
                out_path=None, tolerance=None, keep_trials=False,
                trial_tmp_dir=None, related_profiles=None, seed=42):
    """The whole preflight: profile -> advice -> trials -> plan -> validate
    -> (optional) NFS write + round-trip verification."""
    a = kernel.alias
    kw = dict(records=None, format=format, columns=columns, schema=schema,
              workload=workload, mode=mode, sample_rows=sample_rows,
              budget_bytes=budget_bytes, cache_dir=cache_dir, reuse=reuse,
              storage_profile=storage_profile, trials=trials,
              trial_variants=trial_variants, out_path=out_path,
              tolerance=tolerance, keep_trials=keep_trials,
              trial_tmp_dir=trial_tmp_dir,
              related_profiles=related_profiles, seed=seed)
    if isinstance(source, (Series, Table, np.ndarray)):
        kw["records"] = records_of(source)
        return a["intelligence_pipeline"](**kw)
    return a["intelligence_pipeline"](source, **kw)


def storage_profiles(kernel):
    return kernel.alias["storage_profile_catalogue"]()


def steps():
    return ["discover source", "profile (fused with the one read)",
            "logical schema advice", "physical encoding/numeric alternatives",
            "empirical trials", "storage-profile decision", "Ingest Plan",
            "contract validation", "execute (NFS v1)",
            "round-trip verification", "adaptive execution planning"]


__all__ = ["series_record", "table_records", "array_records", "records_of",
           "profile", "ingest_plan", "storage_profiles", "steps"]
