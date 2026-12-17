# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""The ColumnarIO contract, as data. Layer-3 discoverability, no computation.

A reader you can query before you call is a reader you can trust after you
call. Everything the two readers guarantee -- lanes, null representation,
absent-vs-null boundary, refusal policy, provenance, ownership -- is stated
here as data, so it is assertable (and so it cannot drift from the code
without failing a test).
"""
from __future__ import annotations

from .guards import (BOOL_TOKENS, INT32_MAX, INT32_MIN, INT64_MAX, INT64_MIN,
                     LOGICAL_DTYPES, NA_TOKENS)


def columnar_io_contract() -> dict:
    """The contract of read_parquet / read_csv, as data."""
    return {
        "access": "read-only; no write path exists in this extension",
        "formats": ["parquet (pyarrow)", "csv (RFC4180-ish, comma, double quotes)"],
        "logical_lanes": list(LOGICAL_DTYPES),
        "int32_range": [INT32_MIN, INT32_MAX],
        "int64_range": [INT64_MIN, INT64_MAX],
        "narrowing": (
            "forbidden; a value outside the column's lane RAISES (never wraps, "
            "never truncates). An integer column is int32 when every value "
            "fits, int64 otherwise -- one file, one exact lane"
        ),
        "null_representation": (
            "validity mask (bool, True=present / False=null); a null row's "
            "value is 0 and is ONLY reachable together with validity=False"
        ),
        "validity_always_present": (
            "True: ColumnarIO always returns a bool validity array, even for a "
            "dense column (all entries True). Series.validity may be None; "
            "here it never is, so one rule covers every column"
        ),
        "null_never_becomes_a_value": (
            "a null cell is 0 in `values` AND False in `validity`; consumers "
            "must read the mask, never the 0"
        ),
        "absent_vs_null": (
            "column ABSENT = the name is not in the file's schema -> REFUSED "
            "with the file's column list; column PRESENT-BUT-NULL = the name is "
            "in the schema and its cells are NA -> data, validity=False. The "
            "two never collapse into the same result"
        ),
        "projection": "columns=None reads all columns in file order; a subset is read in the order requested",
        "empty_projection": "columns=[] REFUSES (a mistake, not a request)",
        "parquet_type_mapping": {
            "int8/int16/int32/uint8/uint16": "int32 (widened, exact)",
            "int64/uint32/uint64": "int32 when every value fits, else int64",
            "bool": "bool",
            "float/double": "float32/float64",
            "string/large_string/dictionary<string>": "text (dictionary lane)",
            "timestamp(unit, tz=None)": "timestamp (exact microseconds; a tz or a sub-us value is refused by name)",
            "null": "int32, every row invalid",
        },
        "parquet_refused_types": (
            "decimal, binary, date/time/duration, list/struct/map -- refused "
            "by name, with a Fix line"
        ),
        "csv_dtype_inference": (
            "without a schema: explicit and reported -- every cell is exactly "
            "one of {NA token, integer literal [+-]?[0-9]+}; anything else "
            "refuses naming column, row and cell. source_dtype is 'int32' when "
            "at least one integer cell exists, else 'null'"
        ),
        "csv_schema": (
            "schema={column: dtype} with dtype in int32/int64/bool/float64/"
            "text/timestamp parses exactly that lane; float32 is refused at "
            "read time (read float64, cast explicitly). timestamp is naive "
            "ISO-8601 text -> int64 microseconds; a timezone designator is "
            "refused by name. Columns not named keep the strict default "
            "inference"
        ),
        "csv_bool_tokens": sorted(BOOL_TOKENS),
        "csv_na_tokens": list(NA_TOKENS),
        "csv_blank_lines": (
            "a blank physical line is skipped and counted in "
            "provenance.blank_lines_skipped (never silently). CAVEAT: in a "
            "ONE-column CSV a bare empty line cannot be distinguished from a "
            "blank line; write the empty cell as the quoted field \"\""
        ),
        "csv_header": "required; missing, empty-named or duplicate header names REFUSE",
        "csv_short_record": "a record whose field count differs from the header REFUSES",
        "schema_inference": "never silent: source_dtype and dtype are carried per column in every read result",
        "provenance_per_column": [
            "name", "path", "sha256 (whole file, streamed)", "row_count",
            "source_dtype", "dtype", "nulls", "slices",
        ],
        "provenance_slices_parquet": (
            "one entry per row group actually read: {kind:'row_group', index, "
            "row_start, row_stop, rows}"
        ),
        "provenance_slices_csv": (
            "one entry per read: {kind:'csv_records', row_start, row_stop, "
            "rows, first_line, last_line}"
        ),
        "provenance_per_table": [
            "path", "format", "sha256", "row_count", "column_count",
            "columns{name -> column provenance}", "available_columns",
        ],
        "refusal_style": (
            "ValueError/FileNotFoundError naming the column, the value, the "
            "cause and a Fix: line (house style: series.py, chain.py)"
        ),
        "ownership": (
            "every returned array is freshly allocated (copy=True); no output "
            "aliases a pyarrow buffer or another output; repeated reads of one "
            "path return independent memory"
        ),
        "layer": 3,
        "in_v0_registry": False,
    }
