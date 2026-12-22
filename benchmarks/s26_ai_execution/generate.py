# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""Generate the machine-readable interface artifacts from the ONE registry.

Writes schemas/<op>.input.json, schemas/<op>.output.json, the MCP-compatible
tool manifest and the interface registry snapshot. Nothing here is
hand-written: the protocol registry is the only source.
"""

from __future__ import annotations

import json

import numfast as nf

from common import RESULTS, SCHEMAS, write_json


def main():
    k = nf.get_kernel()
    a = k.alias
    reg = nf.agent_ops()
    SCHEMAS.mkdir(parents=True, exist_ok=True)
    ops = reg["operations"]
    written = []
    for op in sorted(ops):
        write_json(SCHEMAS / f"{op}.input.json", a["aw_protocol_schema"](op))
        write_json(SCHEMAS / f"{op}.output.json",
                   a["aw_protocol_output_schema"](op))
        written.extend([f"{op}.input.json", f"{op}.output.json"])
    mcp = a["aw_mcp_tools"]()
    write_json(SCHEMAS / "mcp_tools.json", mcp)
    write_json(SCHEMAS / "interface_registry.json", {
        "protocol_version": reg["protocol_version"],
        "count": reg["count"],
        "operations": {op: {"summary": r["summary"],
                            "handler": r["handler"],
                            "side_effects": r["side_effects"]}
                       for op, r in ops.items()},
        "versions": reg["versions"],
        "backends": {"engine": reg["backends"]["engine"],
                     "executor": reg["backends"]["executor"],
                     "reach": reg["backends"]["reach"]},
        "generated_from": "AgentWorkflow aw_registry",
    })
    write_json(RESULTS / "generation.json",
               {"operations": len(ops), "schemas": written,
                "mcp_tools": len(mcp), "protocol_version":
                reg["protocol_version"]})
    print(f"generated {len(written)} schemas + {len(mcp)} MCP tools from "
          f"{len(ops)} operations")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
