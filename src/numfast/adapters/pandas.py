# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""Pandas adapter: DataFrame <-> Table, Series <-> Series (boundary only).

Nullable (Int64/boolean/string/Float64) NA -> validity sidecar + zero fill;
round-trip restores NA via nullable ExtensionDtypes. Column names and order
preserved. No execution here: translation + Series/Table construction only.
"""

import numpy as np

# pandas is imported on first use, not at package boot: a workload that never
# touches a DataFrame should not pay pandas' import cost.
pd = None
_PD_ERR = None

from .._lib.series import Series
from .._lib.table import Table
from .numpy import (_ingest_1d, _ingest_text, _text_series, _timestamp_series,
                    _timestamp_us)


def _require_pd():
    global pd, _PD_ERR
    if pd is None:
        try:
            import pandas as pd  # noqa: F811 - the lazy module global
        except ImportError as e:
            _PD_ERR = e
    if pd is None:
        raise ImportError(
            "from_pandas/to_pandas needs pandas: pip install numfast[pandas]. "
            f"Import failed: {_PD_ERR}"
        ) from None
    return pd


def _normalize_name(col, seen):
    name = str(col)
    if name in seen:
        raise ValueError(
            f"from_pandas: duplicate column name '{name}'. "
            "Fix: df.columns = [...] unique names first."
        )
    return name


def _arrow_string_col(col):
    """Underlying Arrow array if `col` is Arrow-backed string EA, else None.

    Covers both pandas string dtypes backed by Arrow (`StringDtype`
    storage=pyarrow / ArrowStringArray) and `pd.ArrowDtype` string
    columns (e.g. built from a multi-chunk ChunkedArray), whose dtype is
    not a `StringDtype` instance.
    """
    _arrow_ea = getattr(pd.arrays, "ArrowExtensionArray", None)
    if _arrow_ea is None or not isinstance(col.array, _arrow_ea):
        return None
    try:
        import pyarrow as pa

        arrow_col = col.array.__arrow_array__()
        if pa.types.is_string(arrow_col.type):
            return arrow_col
        if pa.types.is_large_string(arrow_col.type) or (
                hasattr(pa.types, "is_string_view")
                and pa.types.is_string_view(arrow_col.type)):
            return arrow_col.cast(pa.string())
    except Exception:  # noqa: BLE001 -- caller falls back to legacy path
        return None
    return None


def _ingest_ea(kernel, col, name):
    """Nullable ExtensionArray column -> (values, logical, validity)."""
    a = kernel.alias
    mask = np.ascontiguousarray(col.isna().to_numpy(dtype=bool))
    dtype = col.dtype
    _arrow_col = _arrow_string_col(col)
    if getattr(dtype, "kind", None) == "M":
        # DatetimeTZDtype (tz-aware) or ArrowDtype(timestamp): both are
        # datetime64-shaped EAs. A tz has no model in v1 -> refused by name;
        # a naive one converts exactly like the plain datetime64 path.
        tz = getattr(dtype, "tz", None)
        pa_dtype = getattr(dtype, "pyarrow_dtype", None)
        if tz is None and pa_dtype is not None:
            tz = getattr(pa_dtype, "tz", None)
        if tz is not None:
            raise ValueError(
                f"from_pandas: column '{name}' is tz-aware ({dtype}). "
                "v1 has no timezone model: dropping the offset would change "
                "the instant. Fix: convert to naive UTC first "
                "(col.dt.tz_convert('UTC').dt.tz_localize(None)).")
        return _timestamp_series(kernel, col.to_numpy(), name)
    if isinstance(dtype, pd.StringDtype) or dtype == object or _arrow_col is not None:
        # Arrow-backed fast path (Wave-1 slice 2): hand the underlying
        # Arrow column straight to the C++ dictionary encode -- no
        # `tolist()` Python-object materialization, no per-row Python
        # encode loop. `dict_encode_arrow(order="sorted")` guarantees the
        # same contract as `dictionary_encode` (sorted sidecar, code-0
        # placeholder for NULL rows, validity=None when all rows valid),
        # so codes+sidecar are identical to the legacy route below.
        # Any carrier the Arrow lane rejects (large_string is cast first)
        # falls through to the legacy Python path unchanged.
        if _arrow_col is not None:
            try:
                enc = a["dict_encode_arrow"](_arrow_col,
                                             materialize_values=False)
                valid = enc["validity"]
                return _text_series(
                    kernel, name, enc, len(col),
                    validity=None if valid is None else np.ascontiguousarray(
                        np.asarray(valid, dtype=bool)))
            except Exception:  # noqa: BLE001 -- legacy path below is the fallback
                pass
        vals = [None if m else v for m, v in zip(mask.tolist(), col.tolist())]
        enc = a["dictionary_encode"](vals)
        return _text_series(
            kernel, name, enc, len(col),
            validity=np.ascontiguousarray(~mask) if bool(mask.any()) else None)
    kind = dtype.kind
    if kind in "iu":
        data = np.asarray(col.to_numpy(dtype=np.float64, na_value=0))
        a["check_int32_range"](data[~mask] if bool((~mask).any()) else data,
                               f"from_pandas column '{name}'")
        data = np.ascontiguousarray(data).astype(np.int32)
        return Series(kernel, name, data, "int32",
                      validity=None if not bool(mask.any()) else ~mask)
    if kind == "f":
        data = np.ascontiguousarray(col.to_numpy(
            dtype=np.float32 if dtype == np.dtype(np.float32) else np.float64,
            na_value=np.nan))
        nan = np.isnan(data)
        eff = mask | nan
        data = data.copy()
        data[eff] = 0.0
        logical = "float32" if data.dtype == np.dtype(np.float32) else "float64"
        return Series(kernel, name, data, logical,
                      validity=None if not bool(eff.any()) else ~eff)
    if kind == "b":
        data = np.ascontiguousarray(col.to_numpy(dtype=bool, na_value=False))
        return Series(kernel, name, data, "bool",
                      validity=None if not bool(mask.any()) else ~mask)
    raise ValueError(
        f"from_pandas: column '{name}' dtype {dtype} unsupported. "
        "Fix: convert to numeric/bool/string first."
    )


def _ingest_plain(kernel, col, name):
    arr = col.to_numpy()
    if arr.dtype.kind == "M":
        # NaT rides in as NULL through the timestamp converter (mask ANDed).
        return _timestamp_series(
            kernel, arr, name,
            validity=None if not bool(col.isna().to_numpy().any())
            else np.ascontiguousarray(~col.isna().to_numpy(dtype=bool)))
    if arr.dtype == object or str(arr.dtype.kind) == "U":
        mask = col.isna().to_numpy(dtype=bool)
        if bool(np.asarray(mask).any()):
            vals = [None if m else v for m, v in zip(mask.tolist(), col.tolist())]
            a = kernel.alias
            enc = a["dictionary_encode"](vals)
            return _text_series(
                kernel, name, enc, len(col),
                validity=np.ascontiguousarray(~np.asarray(mask, dtype=bool)))
        return _ingest_text(kernel, np.asanyarray(col.tolist()), name)
    data, logical, det, shared = _ingest_1d(kernel, arr, name)
    s = Series(kernel, name, data, logical, validity=det)
    s._shared = shared
    return s


def _object_family(v):
    """Coarse family of one non-null object value (None = no opinion)."""
    if v is None:
        return None
    if isinstance(v, (bool, np.bool_)):
        return "bool"
    if isinstance(v, str):
        return "str"
    if isinstance(v, (int, float, np.integer, np.floating)):
        return "number"
    return None  # other carriers keep the existing path


def _check_object_column(col, name):
    """Refuse an object column that mixes text/bool with another family.

    The downstream encoders guess: [1, "a"] used to become the text
    ["1", "a"] silently (a value change) and [True, 1] died inside the
    Arrow encoder naming an internal kernel. Single-family columns keep
    the existing path unchanged.
    """
    fams = {f for f in map(_object_family, col.tolist()) if f is not None}
    if len(fams) > 1:
        raise ValueError(
            f"from_pandas: column '{name}' mixes Python object types "
            f"{sorted(fams)}. Fix: convert the column to one dtype before "
            "ingest (e.g. col.astype('string') or col.astype('float64')).")


def from_pandas(kernel, df, names=None):
    """DataFrame -> Table, Series -> Series. `names` overrides columns."""
    _require_pd()
    single = isinstance(df, pd.Series)
    if single:
        df = df.to_frame()
    if not isinstance(df, pd.DataFrame):
        raise ValueError(
            f"from_pandas: {type(df).__name__} is not DataFrame/Series. "
            "Fix: pass df or df['col']."
        )
    dup = df.columns[df.columns.duplicated()]
    if len(dup):
        raise ValueError(
            f"from_pandas: duplicate column name {dup[0]!r} "
            f"(columns: {list(df.columns)}). Fix: rename the columns so "
            "every label is unique.")
    cols = list(df.columns if names is None else names)
    if names is not None and len(names) != len(df.columns):
        raise ValueError(
            f"from_pandas: {len(df.columns)} columns but {len(names)} names. "
            "Fix: pass one name per column."
        )
    out, seen = {}, set()
    for src, want in zip(df.columns, cols):
        name = _normalize_name(want, seen)
        seen.add(name)
        col = df[src]
        if isinstance(col.dtype, pd.api.extensions.ExtensionDtype):
            out[name] = _ingest_ea(kernel, col, name)
        else:
            if col.dtype == object:
                _check_object_column(col, name)
            out[name] = _ingest_plain(kernel, col, name)
    if single:
        return next(iter(out.values()))
    return Table(kernel, out)


def _text_to_pd(s, name):
    """Text Series -> pandas string Series.

    Fast path (Wave-1 slice 5): build the pandas Arrow string array
    directly from resident codes + sidecar (dictionary take semantics),
    without materializing per-row Python strings through
    `dictionary_decode`. NULL rows use the Series validity as the Arrow
    null mask on the indices, so empty string and NULL stay distinct.
    Any carrier mismatch falls back to the legacy object path below,
    which decodes via `Series.to_numpy()` exactly as before.
    """
    codes = getattr(s, "_values", None)
    sidecar = getattr(s, "_sidecar", None)
    valid = s._valid_view()
    _vals = sidecar.get("values") if isinstance(sidecar, dict) else None
    _is_body = (_vals is not None and not isinstance(_vals, list)
                and hasattr(_vals, "utf8_data") and hasattr(_vals, "offsets")
                and hasattr(_vals, "d"))
    _d_len = len(_vals) if isinstance(_vals, list) or _is_body else -1
    if (isinstance(codes, np.ndarray) and codes.ndim == 1
            and codes.dtype == np.dtype("int32")
            and isinstance(sidecar, dict)
            and ((isinstance(_vals, list)
                  and all(isinstance(v, str) for v in _vals)) or _is_body)
            and (codes.size == 0
                 or (int(codes.min()) >= 0
                     and int(codes.max()) < _d_len))):
        try:
            import pyarrow as pa

            if _is_body:
                # Zero-copy Arrow view over the native body's own buffers:
                # no [str]*D transcode on the materialize path.
                dictionary = pa.Array.from_buffers(
                    pa.string(), int(_vals.d),
                    [None, pa.py_buffer(np.ascontiguousarray(_vals.offsets)),
                     pa.py_buffer(np.frombuffer(_vals.utf8_data,
                                                 dtype=np.uint8))])
            else:
                dictionary = pa.array(list(_vals), type=pa.string())
            if valid is None:
                indices = pa.array(codes, type=pa.int32())
            else:
                indices = pa.array(
                    codes, type=pa.int32(),
                    mask=np.ascontiguousarray(~np.asarray(valid, dtype=bool)))
            dict_arr = pa.DictionaryArray.from_arrays(indices, dictionary)
            return pd.Series(pd.arrays.ArrowStringArray(dict_arr), name=name)
        except Exception:  # noqa: BLE001 -- legacy object path below
            pass
    vals = s.to_numpy()
    arr = np.asarray([None if v is None else v for v in vals.tolist()],
                     dtype=object)
    return pd.Series(pd.array(arr, dtype="string"), name=name)


def _to_series_pd(s):
    name = s.name
    if s.dtype == "text":
        return _text_to_pd(s, name)
    if s.dtype == "timestamp":
        # datetime64[us] with NaT at NULL rows (the logical restore).
        return pd.Series(s.to_numpy(), name=name)
    vals, valid = s.to_numpy(), s._valid_view()
    if vals.dtype == object and valid is not None:
        # to_numpy() returns object with None for nullable int/bool
        # (owner contract 2026-12-10); pandas builds the nullable
        # extension array from it directly, exactly preserving values.
        pd_dtype = {"int64": "Int64", "int32": "Int32",
                    "bool": "boolean"}.get(s.dtype)
        if pd_dtype is not None:
            return pd.Series(pd.array(vals, dtype=pd_dtype), name=name)
    if valid is None:
        return pd.Series(vals, name=name)
    inv = ~valid
    if s.dtype == "int64":
        arr = pd.array(vals, dtype="int64").astype("Int64")
        arr[inv] = pd.NA
        return pd.Series(arr, name=name)
    if s.dtype == "int32":
        arr = pd.array(vals, dtype="int32").astype("Int32")
        arr[inv] = pd.NA
        return pd.Series(arr, name=name)
    if s.dtype in ("float32", "float64"):
        arr = pd.array(vals, dtype=s.dtype).astype(
            "Float32" if s.dtype == "float32" else "Float64")
        arr[inv] = pd.NA
        return pd.Series(arr, name=name)
    if s.dtype == "bool":
        arr = pd.array(vals, dtype="bool").astype("boolean")
        arr[inv] = pd.NA
        return pd.Series(arr, name=name)
    raise ValueError(f"to_pandas: Series dtype {s.dtype!r} unsupported.")


def to_pandas(obj):
    """Series -> pd.Series, Table -> pd.DataFrame (names/order preserved)."""
    _require_pd()
    if isinstance(obj, Series):
        return _to_series_pd(obj)
    if isinstance(obj, Table):
        return pd.DataFrame({n: _to_series_pd(obj.column(n)) for n in obj.names})
    raise ValueError(
        f"to_pandas: {type(obj).__name__} is not Series/Table. "
        "Fix: pass nf.from_pandas output."
    )


__all__ = ["from_pandas", "to_pandas"]
