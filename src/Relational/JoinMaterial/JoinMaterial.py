# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
from _lib.join_material import Q3_COLUMNS as Q3_COLUMNS
from _lib.join_material import Q3_LEFT_COLUMNS as Q3_LEFT_COLUMNS
from _lib.join_material import Q3_RIGHT_COLUMNS as Q3_RIGHT_COLUMNS
from _lib.join_material import materialise_join as materialise_join
from _lib.join_material import materialise_left_join as materialise_left_join


def setup(kernel):
    kernel.metadata.setdefault("JoinMaterial", {})["version"] = "0.1.0"
    kernel.metadata["JoinMaterial"]["types"] = [
        "materialise_join",
        "materialise_left_join",
        "Q3_COLUMNS",
        "Q3_LEFT_COLUMNS",
        "Q3_RIGHT_COLUMNS",
    ]


PUBLIC = {"materialise_join": materialise_join,
          "materialise_left_join": materialise_left_join,
          "Q3_COLUMNS": Q3_COLUMNS,
          "Q3_LEFT_COLUMNS": Q3_LEFT_COLUMNS,
          "Q3_RIGHT_COLUMNS": Q3_RIGHT_COLUMNS}
