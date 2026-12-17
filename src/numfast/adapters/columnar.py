# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""ColumnarIO adapter: file column records -> Table (boundary only).

The ColumnarIO Extension reads a Parquet/CSV file into plain column records
(values + validity + logical dtype + provenance). This adapter is the only
place those records become Series/Table; it adds no parsing of its own. Text
columns reuse the Arrow adapter's dictionary ingest, so a file text column and
an in-memory Arrow text column produce the same codes and sidecar.
"""

import numpy as np

from .._lib.series import Series
from .._lib.table import Table
from .arrow import _ingest_column


def _series(kernel, col):
    """One ColumnarIO column record -> Series (never a sentinel for a null)."""
    name = col["name"]
    dtype = col["dtype"]
    validity = np.asarray(col["validity"], dtype=bool)
    n = int(col["row_count"])
    if validity.shape != (n,) or len(col["values"]) != n:
        raise ValueError(
            f"from_parquet/from_csv: column '{name}' declares {n} rows but has "
            f"{len(col['values'])} values and {validity.size} validity entries. "
            f"Fix: this is a reader defect -- report it with the file.")
    if dtype == "text":
        s = _ingest_column(kernel, col["values"], name)
        if not bool(validity.all()):
            got = np.zeros(len(s), dtype=bool) if s.validity is None \
                else np.asarray(s.validity, dtype=bool)
            if not np.array_equal(got, validity):
                raise ValueError(
                    f"from_parquet/from_csv: column '{name}' validity differs "
                    f"from the Arrow null mask. "
                    f"Fix: this is a reader defect -- report it with the file.")
        return s
    valid = None if bool(validity.all()) else np.ascontiguousarray(validity)
    return Series(kernel, name, col["values"], dtype, validity=valid)


def _table(kernel, result):
    t = Table(kernel, {name: _series(kernel, col)
                       for name, col in result["columns"].items()})
    # A reader that cannot say where its values came from has thrown away
    # the columnar advantage; keep the record on the returned Table.
    t._provenance = result["provenance"]
    return t


def from_parquet(kernel, path, columns=None):
    """Parquet file -> Table (schema from the file, nulls in validity)."""
    return _table(kernel, kernel.alias["read_parquet"](path, columns))


def from_csv(kernel, path, columns=None, schema=None):
    """CSV file -> Table (strict int32 inference, or an explicit schema)."""
    return _table(kernel, kernel.alias["read_csv"](path, columns, schema))


__all__ = ["from_parquet", "from_csv"]
