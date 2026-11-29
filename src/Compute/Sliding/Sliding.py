# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
from _lib.sliding import sliding_available as sliding_available
from _lib.sliding import gpu_info as gpu_info
from _lib.sliding import sliding_dot as sliding_dot
from _lib.sliding import sliding_profile as sliding_profile
from _lib.sliding import df_status as df_status
from _lib.sliding import sliding_dot_df as sliding_dot_df
from _lib.sliding import sliding_mass as sliding_mass

_box = {}


def setup(kernel):
    _box["kernel"] = kernel
    kernel.metadata.setdefault("Sliding", {})["version"] = "0.1.0"
    kernel.metadata["Sliding"]["types"] = [
        "sliding_dot", "sliding_dot_df", "df_status", "gpu_info", "sliding_mass", "sliding_profile", "sliding_available",
    ]


PUBLIC = {
    "sliding_dot": sliding_dot,
    "sliding_dot_df": sliding_dot_df,
    "gpu_info": gpu_info,
    "sliding_profile": sliding_profile,
    "df_status": df_status,
    "sliding_mass": sliding_mass,
    "sliding_available": sliding_available,
}
