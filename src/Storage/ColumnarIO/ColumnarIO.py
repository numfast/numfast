# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""ColumnarIO Extension entry: re-exports _lib only + setup(kernel).

Read-only by construction: no write path, no file is created, truncated or
mutated anywhere in _lib/.

Public aliases are the three in ColumnarIO.toml; `_lib/` is private. The
readers return plain column records (values + validity + dtype + provenance);
the numfast package boundary (`nf.from_parquet` / `nf.from_csv`) is what turns
them into Series/Table.
"""
from _lib.csv_reader import read_csv as read_csv
from _lib.parquet_reader import read_parquet as read_parquet
from _lib.contract import columnar_io_contract as columnar_io_contract

PUBLIC = {
    "read_parquet": read_parquet,
    "read_csv": read_csv,
    "columnar_io_contract": columnar_io_contract,
}


def setup(kernel):
    kernel.metadata.setdefault("ColumnarIO", {})
    kernel.metadata["ColumnarIO"]["version"] = "0.2.0"
    kernel.metadata["ColumnarIO"]["types"] = [
        "read_parquet",
        "read_csv",
        "columnar_io_contract",
    ]
    kernel.metadata["ColumnarIO"]["layer"] = 3
    kernel.metadata["ColumnarIO"]["in_v0_registry"] = False
    kernel.metadata["ColumnarIO"]["lanes"] = [
        "int32", "int64", "bool", "float32", "float64", "text"]
    kernel.metadata["ColumnarIO"]["nulls"] = (
        "validity mask (True=present); never a sentinel value")
    kernel.metadata["ColumnarIO"]["access"] = "read-only (no write path)"
    kernel.metadata["ColumnarIO"]["formats"] = ["parquet", "csv"]
    kernel.metadata["ColumnarIO"]["provenance"] = (
        "path + sha256 + row_count + per-column dtype + row-group slice")
