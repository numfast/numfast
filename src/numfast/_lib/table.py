# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""Table: ordered named columns (2D boundary over Series)."""

import numpy as np

from .series import Series


class Table:
    def __init__(self, kernel, columns: dict):
        if not columns:
            raise ValueError(
                "Table needs >=1 column. Fix: pass {name: Series}."
            )
        names = list(columns)
        n = len(columns[names[0]])
        for nm, col in columns.items():
            if not isinstance(col, Series):
                raise ValueError(
                    f"Table column '{nm}' is {type(col).__name__}, not Series. "
                    "Fix: wrap via nf.from_numpy first."
                )
            if len(col) != n:
                raise ValueError(
                    f"Table column '{nm}' length {len(col)} != {n}. "
                    "Fix: align column lengths."
                )
        self._kernel = kernel
        self._columns = dict(columns)
        # Source-file provenance, set by the ColumnarIO adapter
        # (nf.from_parquet / nf.from_csv). None for an in-memory Table.
        self._provenance = None

    @property
    def names(self):
        return list(self._columns)

    @property
    def provenance(self):
        """Provenance of the file this Table was read from, or None.

        A dict with path, format, whole-file SHA-256, row count and one record
        per column (source dtype, logical dtype, null count, exact slices).
        """
        return self._provenance

    def __len__(self):
        return len(next(iter(self._columns.values())))

    @property
    def ncols(self):
        return len(self._columns)

    def __repr__(self):
        cols = ", ".join(f"{n}:{c.dtype}" for n, c in self._columns.items())
        return f"Table({len(self)}x{self.ncols} [{cols}])"

    def column(self, name):
        try:
            return self._columns[name]
        except KeyError:
            raise KeyError(
                f"Table has no column '{name}' (have {self.names}). "
                "Fix: use one of the existing names."
            ) from None

    def to_numpy(self):
        """Stack columns (C-contiguous 2D); mixed dtypes -> upcast via numpy.

        When any column is nullable int/bool, its to_numpy() is an object
        array with None; a mixed stack is then returned as an OBJECT 2D
        matrix (None preserved, never silently turned into 0).
        """
        mats = [c.to_numpy() for c in self._columns.values()]
        kinds = {m.dtype.kind for m in mats}
        has_text_object = any(
            c.dtype == "text" and m.dtype.kind == "O"
            for c, m in zip(self._columns.values(), mats))
        if has_text_object and any(c.dtype != "text"
                                    for c in self._columns.values()):
            # A text column mixed with anything non-text keeps the
            # documented ValueError, whatever the validity content.
            raise ValueError(
                f"Table.to_numpy needs uniform dtype kind, got {sorted(kinds)}. "
                "Fix: convert columns first or read per-column to_numpy().")
        if "O" in kinds and len(kinds) > 1:
            out = np.empty((len(self), len(mats)), dtype=object)
            for j, m in enumerate(mats):
                out[:, j] = m
            return out
        if len(kinds) > 1:
            raise ValueError(
                f"Table.to_numpy needs uniform dtype kind, got {sorted(kinds)}. "
                "Fix: convert columns first or read per-column to_numpy()."
            )
        return np.ascontiguousarray(np.column_stack(mats))

    def to_pandas(self):
        """Thin wrapper over nf.to_pandas (no duplicate logic)."""
        import numfast as nf
        return nf.to_pandas(self)

    def to_arrow(self):
        """Thin wrapper over nf.to_arrow (no duplicate logic)."""
        import numfast as nf
        return nf.to_arrow(self)

    def save(self, path, **kwargs):
        """Write this Table to one NFS v1 storage file (see nf.save)."""
        import numfast as nf
        return nf.save(self, path, **kwargs)

    @classmethod
    def open(cls, path, **kwargs):
        """Read a Table back from an NFS v1 storage file (see nf.open)."""
        import numfast as nf
        obj = nf.open(path, **kwargs)
        if not isinstance(obj, cls):
            raise ValueError(
                f"Table.open: {path!r} holds a {type(obj).__name__}, not a "
                "Table. Fix: use nf.open for a mixed object, or the matching "
                "class.")
        return obj
