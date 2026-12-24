# The integrated agent workflow

`nf.agent_ops()` is the machine-readable registry; `nf.agent_workflow(op, payload)` runs one operation. The protocol is `s26-agent-protocol-v1` with 13 operations:

discover -> profile -> recommend -> plan_ingest -> prepare -> design_schema -> build_plan -> execute -> validate -> report (plus inspect_contract, explain, compare_variants).

Every call returns one of two forms: the success payload, or a refusal `{"status": "refused", "code": <NAMED>, "message": ..., "details": ...}` with no success payload (for example `prepare` has no `execution` on refusal; a refusal may carry shared diagnostic fields such as `errors`, `stages`, `ok`, `found` or `validation`). Always check `out.get("status") == "refused"` before reading any success field.

`prepare` needs the source schema when the file has TEXT columns (`schema=` in the payload or `import_params={"schema": ...}` on `nf.prepare`). `execute` consumes a Task Specification; `save_result=True` with `result_path=` writes the result NFS file and a refusal writes nothing.
