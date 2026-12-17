# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""Shaped refusals for ColumnarIO: name the column, the value, the cause, a Fix.

Every refusal is a ValueError (or FileNotFoundError for a missing path) whose
message names the offending column and value, says why it is refused, and ends
with a `Fix:` line. Same house style as `series.py`, `chain.py` and
`develop/rolling_window/_lib/guards.py`: a refusal must be actionable without
reading the implementation.

Load-bearing rules here:
  * a value is never narrowed silently -- the int32 lane refuses a value that
    does not fit, and the int64 lane refuses one beyond int64;
  * a cell that does not parse as the column's declared dtype is refused by
    name and row, never coerced.
"""
from __future__ import annotations

import pathlib
import re

#: int32 logical lane (rule 02_numfast.md: "int32 for logical values").
INT32_MIN = -(2 ** 31)
INT32_MAX = 2 ** 31 - 1
INT64_MIN = -(2 ** 63)
INT64_MAX = 2 ** 63 - 1

#: The logical lanes a ColumnarIO column can carry. `text` is the Series
#: dictionary lane; the others are exactly the Series value lanes.
LOGICAL_DTYPES = ("int32", "int64", "bool", "float32", "float64", "text",
                  "timestamp")

#: A strict integer literal. Deliberately narrower than `int()`: `int("1_0")`
#: is 10 in Python and `int("1.0")` raises -- neither is an integer literal,
#: and accepting the first would be a silent, undocumented reinterpretation
#: of the file.
INT_LITERAL = re.compile(r"^[+-]?[0-9]+$")

#: The naive ISO-8601 grammar an explicitly-typed timestamp CSV column
#: accepts: YYYY-MM-DD, optionally with a time (T or space), seconds and up to
#: six fractional digits. No timezone designator: v1 has no tz model, and a
#: silently dropped offset would change the instant.
TIMESTAMP_LITERAL = re.compile(
    r"^[0-9]{4}-[0-9]{2}-[0-9]{2}"
    r"(?:[T ][0-9]{2}:[0-9]{2}(?::[0-9]{2}(?:\.[0-9]{1,6})?)?)?$")

#: A strict decimal literal for float columns: no underscores, no "inf"/"nan"
#: words, no hex. The same shape `float()` accepts for ordinary decimal text.
FLOAT_LITERAL = re.compile(
    r"^[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?$")

#: Boolean spellings accepted by an explicitly-typed bool CSV column.
BOOL_TOKENS = {"true": True, "false": False}

#: NA tokens recognised in CSV. A FIXED, EXPLICIT set -- not "whatever the
#: library defaults to" -- and it is reported verbatim in every CSV column's
#: provenance so a consumer can reproduce the null/non-null decision.
NA_TOKENS = ("", "#N/A", "N/A", "NA", "NULL", "NaN", "None", "nan", "null")


def require_pyarrow(err) -> None:
    """Controlled ImportError when pyarrow is absent (optional dependency).

    Same rule as `numfast/adapters/arrow.py::_require_pa`: importing the
    package must keep working without pyarrow (the NumPy CPU path never needs
    it); only CALLING a file reader raises, and it says how to install it.
    """
    if err is not None:
        raise ImportError(
            "from_parquet/from_csv needs pyarrow: pip install numfast[arrow]. "
            "Without it the NumPy CPU path keeps working. "
            f"Import failed: {err}"
        ) from None


def check_path(path) -> str:
    """path must exist and be a regular file. Returns it as a string."""
    p = pathlib.Path(path)
    if not p.exists():
        raise FileNotFoundError(
            f"ColumnarIO: file not found: {p}. "
            f"Cause: the reader is READ-ONLY and never creates or fetches a "
            f"file; it only opens a path that already exists. "
            f"Fix: pass an existing .parquet or .csv path."
        )
    if not p.is_file():
        raise ValueError(
            f"ColumnarIO: path {p} is a directory, not a file. "
            f"Cause: this reader opens one file per call and never scans a "
            f"directory tree. "
            f"Fix: pass the path of a single .parquet or .csv file."
        )
    return str(p)


def check_columns(requested, available, *, path: str, fmt: str):
    """Resolve a column projection against the file's own schema.

    `requested is None` means "every column the file declares, in file order".

    A requested name that the file does not declare is a REFUSAL, not an
    all-null column. This is the boundary that matters:

        * "column ABSENT"        -> the name is not in the file's schema. Refuse.
        * "column present, null" -> the name IS in the schema and the cells are
                                   NA. That is data: it lands in `validity`.

    Collapsing the two would make a typo indistinguishable from a null, so the
    reader refuses instead.
    """
    if requested is None:
        return list(available), list(available)
    if isinstance(requested, str):
        requested = [requested]
    names = [str(n) for n in requested]
    if not names:
        raise ValueError(
            f"ColumnarIO: columns=[] requests no columns from {path} "
            f"({fmt}). Cause: an empty projection reads none of the file and "
            f"leaves nothing to report; it is a mistake, not a request. "
            f"Fix: pass columns=None for every column, or name at least one "
            f"of {list(available)}."
        )
    seen = set()
    dupes = sorted({n for n in names if n in seen or seen.add(n)})
    if dupes:
        raise ValueError(
            f"ColumnarIO: columns={names} names {dupes} more than once for "
            f"{path} ({fmt}). Cause: a repeated projection would read the same "
            f"column twice under one key, so one result would silently "
            f"overwrite the other. "
            f"Fix: pass each column name exactly once."
        )
    missing = [n for n in names if n not in set(available)]
    if missing:
        raise ValueError(
            f"ColumnarIO: column(s) {missing} not present in {path} ({fmt}); "
            f"the file declares {list(available)}. "
            f"Cause: an ABSENT column and a column that is PRESENT-BUT-NULL "
            f"are different states, and only the second one carries data -- "
            f"returning an all-null column for an absent name would make a typo "
            f"indistinguishable from a null. "
            f"Fix: project only names from {list(available)}."
        )
    return names, list(available)


def check_schema(schema, available, *, path: str, fmt: str) -> dict:
    """Validate an explicit CSV schema {name: logical dtype} against the header.

    `None` means "no explicit schema": every column keeps the strict default
    inference (integer literals only). A named column that the file does not
    declare is refused for the same absent-vs-null reason as `check_columns`.
    """
    if schema is None:
        return {}
    if not isinstance(schema, dict):
        raise ValueError(
            f"ColumnarIO: schema for {path} ({fmt}) is "
            f"{type(schema).__name__}, not dict. "
            f"Fix: pass {{column_name: dtype, ...}} with dtype in "
            f"{list(LOGICAL_DTYPES)}."
        )
    out = {}
    for name, dtype in schema.items():
        name = str(name)
        if name not in set(available):
            raise ValueError(
                f"ColumnarIO: schema names column {name!r}, which {path} "
                f"({fmt}) does not declare (it has {list(available)}). "
                f"Cause: a schema entry for an absent column would silently "
                f"do nothing while the caller believes the column was typed. "
                f"Fix: use one of {list(available)}."
            )
        if dtype not in LOGICAL_DTYPES:
            raise ValueError(
                f"ColumnarIO: schema dtype {dtype!r} for column {name!r} in "
                f"{path} is not one of {list(LOGICAL_DTYPES)}. "
                f"Cause: the reader parses only lanes the engine can hold; "
                f"an unknown name would otherwise be a silent guess. "
                f"Fix: use one of {list(LOGICAL_DTYPES)} (float32 is read as "
                f"float64 and narrowed by an explicit cast afterwards)."
            )
        if dtype == "float32":
            raise ValueError(
                f"ColumnarIO: schema asks for float32 column {name!r} in "
                f"{path}. Cause: a decimal CSV cell is a float64 literal; "
                f"narrowing it to float32 during READ would round silently. "
                f"Fix: read it as float64 and call Expr.cast('float32') when "
                f"the rounding is intended."
            )
        out[name] = dtype
    return out


def fit_int32(value: int, *, column: str, row: int, source_dtype: str,
              what: str = "value") -> int:
    """Refuse a value outside the int32 lane. NEVER narrows, NEVER wraps."""
    if INT32_MIN <= value <= INT32_MAX:
        return value
    narrowed = np_int32_wrap(value)
    raise ValueError(
        f"ColumnarIO: column '{column}' {what} at row {row} is {value}, which "
        f"does not fit the int32 lane [{INT32_MIN}, {INT32_MAX}] (source dtype "
        f"{source_dtype}); it would narrow to {narrowed}. "
        f"Cause: int32 is the requested lane, and narrowing here would return "
        f"a WRONG NUMBER with no exception -- the exact failure this reader "
        f"exists to prevent. "
        f"Fix: declare the column int64 in the schema, or store it as int32."
    )


def fit_int64(value: int, *, column: str, row: int, source_dtype: str) -> int:
    """Refuse a value outside the int64 lane. There is no wider lane."""
    if INT64_MIN <= value <= INT64_MAX:
        return value
    raise ValueError(
        f"ColumnarIO: column '{column}' at row {row} is {value}, which does "
        f"not fit the int64 lane [{INT64_MIN}, {INT64_MAX}] (source dtype "
        f"{source_dtype}). "
        f"Cause: int64 is the widest integer lane the engine holds; wrapping "
        f"would return a WRONG NUMBER with no exception. "
        f"Fix: store the value as float64 if the approximation is acceptable."
    )


def np_int32_wrap(value: int) -> int:
    """What a truncating int32 cast WOULD have produced (for the message only)."""
    return ((value - INT32_MIN) % (2 ** 32)) + INT32_MIN


def check_not_text(cell: str, *, column: str, row: int, fmt: str) -> None:
    """A cell that is neither an NA token nor an integer literal is refused."""
    raise ValueError(
        f"ColumnarIO: column '{column}' at row {row} in {fmt} is {cell!r}, "
        f"which is neither an NA token {list(NA_TOKENS)} nor an integer "
        f"literal [+-]?[0-9]+. "
        f"Cause: with no explicit schema the reader infers int32 only and "
        f"REFUSES to guess. Coercing '1.0'/'1e3'/'1_000' to an int here is "
        f"exactly the silent float-to-int narrowing that returns wrong "
        f"numbers (2.5 -> 2). "
        f"Fix: pass schema={{'{column}': 'float64'}} (or 'text'/'bool'/'int64') "
        f"to declare the column's lane, or store it as int32 in the file."
    )
