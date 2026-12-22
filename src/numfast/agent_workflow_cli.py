# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""JSON CLI adapter for the S26 workflow -- the same dispatch as ``nf.*``.

    python -m numfast.agent_workflow_cli ops
    python -m numfast.agent_workflow_cli schema <operation>
    python -m numfast.agent_workflow_cli call <operation> --input payload.json
    echo '{"source": "x.csv"}' | python -m numfast.agent_workflow_cli call discover
    python -m numfast.agent_workflow_cli call execute --input spec.json \
        --allowed-root C:/data

Every command prints one JSON document to stdout. This adapter adds no
logic: it bounds the input size BEFORE parsing, parses strict JSON (no
NaN/Infinity, no duplicate keys), injects the caller's root policy when
``--allowed-root`` is given, and calls ``nf.agent_workflow``. The MCP tool
manifest (benchmarks/s26_ai_execution/schemas/mcp_tools.json) maps to the
same operations; there is no MCP protocol server in this package.
"""

from __future__ import annotations

import argparse
import json
import sys


def _print(obj):
    json.dump(obj, sys.stdout, indent=2, sort_keys=False, default=str)
    sys.stdout.write("\n")


def _refusal(code, message, **details):
    return {"status": "refused", "code": code, "message": message,
            "details": details}


def _strict(raw):
    """Bounded strict JSON: caller must pass a byte/str document."""
    def no_const(tok):
        raise ValueError(f"{tok} is not JSON")
    def uniq(pairs):
        out = {}
        for k, v in pairs:
            if k in out:
                raise ValueError(f"duplicate key {k!r}")
            out[k] = v
        return out
    return json.loads(raw, parse_constant=no_const, object_pairs_hook=uniq)


def main(argv=None):
    from . import agent_ops, agent_workflow
    p = argparse.ArgumentParser(prog="numfast.agent_workflow_cli",
                                description="S26 JSON workflow adapter")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("ops", help="the operation registry")
    s = sub.add_parser("schema", help="one operation's input schema")
    s.add_argument("operation")
    c = sub.add_parser("call", help="dispatch one operation")
    c.add_argument("operation")
    c.add_argument("--input", help="JSON payload file (default: stdin)")
    c.add_argument("--json", help="inline JSON payload")
    c.add_argument("--allowed-root", action="append", default=[],
                   help="caller root policy, repeated; the real boundary")
    args = p.parse_args(argv)
    if args.cmd == "ops":
        reg = agent_ops()
        _print({"protocol_version": reg.get("protocol_version"),
                "count": reg.get("count"),
                "operations": {k: {"summary": v["summary"],
                                   "handler": v["handler"],
                                   "side_effects": v["side_effects"]}
                               for k, v in (reg.get("operations") or {}).items()},
                "versions": reg.get("versions"),
                "limits": reg.get("limits"),
                "trust_boundaries": reg.get("trust_boundaries")})
        return 0
    if args.cmd == "schema":
        reg = agent_ops()
        rec = (reg.get("operations") or {}).get(args.operation)
        if rec is None:
            _print({"status": "refused", "code": "UNKNOWN_OPERATION",
                    "operation": args.operation,
                    "known": sorted(reg.get("operations") or {})})
            return 2
        _print({"operation": args.operation, "summary": rec["summary"],
                "input": rec["input"], "output": rec["output"]})
        return 0
    limits = (agent_ops().get("limits") or {})
    cap = int(limits.get("max_spec_bytes") or (4 << 20))
    if args.json is not None:
        raw = args.json
    elif args.input:
        with open(args.input, "rb") as fh:
            data = fh.read(cap + 1)
        if len(data) > cap:
            _print(_refusal("SPEC_TOO_LARGE",
                            f"{args.input}: more than {cap} bytes"))
            return 2
        raw = data
    else:
        data = sys.stdin.buffer.read(cap + 1)
        if len(data) > cap:
            _print(_refusal("SPEC_TOO_LARGE",
                            f"stdin: more than {cap} bytes"))
            return 2
        raw = data
    if isinstance(raw, str) and len(raw.encode("utf-8")) > cap:
        _print(_refusal("SPEC_TOO_LARGE", f"payload: more than {cap} bytes"))
        return 2
    try:
        payload = _strict(raw) if (raw.strip() if isinstance(raw, str)
                                   else raw.strip()) else {}
    except (json.JSONDecodeError, ValueError) as e:
        _print(_refusal("PAYLOAD_NOT_JSON", str(e)))
        return 2
    if not isinstance(payload, dict):
        _print(_refusal("PAYLOAD_NOT_AN_OBJECT",
                        f"payload must be an object, got "
                        f"{type(payload).__name__}"))
        return 2
    if args.allowed_root:
        payload = dict(payload)
        payload.setdefault("allowed_roots", list(args.allowed_root))
    out = agent_workflow(args.operation, payload)
    _print(out)
    return 0 if out.get("status") != "refused" else 2


if __name__ == "__main__":
    raise SystemExit(main())
