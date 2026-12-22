# Agent guide — write real NumFast programs

Audience: an AI coding agent that must build an application with
NumFast. This is a paradigm guide, not a function list; `docs/API.md`
is the exact surface of the documented API (consumer and
kernel-level names).

## The model in one page

1. **Boundary.** Data enters as a `Table`:
   `nf.from_pandas(df)` / `nf.from_arrow(t)` / `nf.from_numpy(arr)`
   (1-D -> Series, 2-D -> Table). It leaves as
   `table.to_pandas()` / `to_arrow()` / `to_numpy()`.
2. **Chain.** `table.query()` opens a lazy chain. You append ops
   (`filter`, `derive`, `group`, `sort`, `limit`, `reduce`) and call
   `.compile()` exactly once; the whole chain becomes one execution
   graph. Nothing runs before `compile()`.
3. **Expressions.** `app = nf.app()`, then `app.c("col")` is a column
   reference; compare/combine with `> 0`, `.and_()`, `.isin([...])`,
   `app.c("a") + app.c("b")`. `derive("name", expr)` adds a column.
4. **group.** `group(key_or_keys, {"col": ("sum", "count")})` returns
   a grouped chain; aggregates: sum/count/mean/min/max/nunique.
   Composite keys: `group(["k1", "k2"], ...)` (v1: integer or text
   keys, sum/count/mean only; rows are lex-sorted by the key tuple;
   NULL keys are refused, so filter them first).
5. **join.** `nf.join(left_keys, left_values, right_keys,
   right_values, how="left")` returns dict-like Series outputs
   (`left`, `right`, `valid`, plus `keys`/`backend`/`ms`); it is a raw-level op, not a Table
   method. Materialise the right columns yourself with `valid`.
6. **Series and validity.** A Series is values + a validity sidecar.
   Invalid rows never hold sentinel values in storage; `to_numpy()`
   restores NaN for invalid float rows. Never treat NaN as a NULL
   marker in the engine.
7. **GPU path.** `nf.tensor(...)`, `nf.kernel(wgsl)`, `nf.graph()`,
   `nf.run_into(...)` expose raw buffers and WGSL compute. Use this
   only when the task needs custom GPU shaders; the Chain API above
   is the default.

## Rules for agents

- Do the compute IN NumFast. Do not import pandas/numpy as the compute
  engine and wrap it in NumFast types; pandas is allowed only for
  loading a DataFrame and for the final oracle check.
- Check the result against an independent oracle (pandas) with an
  assertion; do not print a table and call it correct.
- Prefer the public Chain API. Do not reach into private `_lib`
  modules or `numfast._lib` internals.
- Read `KNOWN_LIMITATIONS.md` before relying on an op; if an op is
  absent, say so instead of substituting another library silently.
- Pin a seed (42) for any synthetic data; report exact commands.

## Recipes (L3)

### Group + sort + export
```python
out = (nf.from_pandas(df).query()
       .group("region", {"revenue": ("sum", "count")})
       .sort("revenue.sum", desc=True).compile())
out.to_pandas().to_csv("result.csv", index=False)
```

### Composite group
```python
out = (nf.from_pandas(df).query()
       .group(["id1", "id2"], {"v1": ("sum", "count")}).compile())
```

### Join then materialise
```python
j = nf.join(nf.from_numpy(left_keys), nf.from_numpy(left_idx),
            nf.from_numpy(right_keys), nf.from_numpy(right_idx),
            how="left")
right = np.asarray(j["right"].to_numpy())
valid = np.asarray(j["valid"].to_numpy(), bool)
values = np.full(len(left_idx), np.nan)
values[valid] = right_payload[right[valid]]
```

### Filter text by contains
```python
out = (nf.from_pandas(df).query()
       .filter(nf.app().c("url").str_contains("google"))
       .compile())
```

### From an unknown file to a checked result (S26)

When the task starts from an unfamiliar source and must end in a checked
result, use the one protocol instead of stitching stages by hand:

```python
reg = nf.agent_ops()             # 13 operations + their JSON schemas
disc = nf.agent_workflow("discover", {"source": "x.csv",
                                     "allowed_roots": ["C:/data"]})
prof = nf.agent_workflow("profile", {"source": "x.csv",
                                    "schema": disc["proposed_schema"],
                                    "allowed_roots": ["C:/data"]})
rec = nf.agent_workflow("recommend", {"profile": prof["profile"]})
pl = nf.agent_workflow("plan_ingest", {"profile": prof["profile"],
                                      "schema_advice": rec["schema_advice"],
                                      "encoding_advice": rec["encoding_advice"],
                                      "numeric_advice": rec["numeric_advice"]})
prep = nf.agent_workflow("prepare", {
    "plan": pl["plan"], "out_path": "C:/data/x.nfs",
    "source": "C:/data/x.csv", "format": "csv",
    "allowed_roots": ["C:/data"],
    "profile_id": prof["profile_id"], "profile": prof["profile"]})
# the spec binds prep["dataset_id"], the profile/schema/plan ids ...
out = nf.agent_workflow("execute", {"task_spec": spec})
nf.agent_workflow("report", {"evidence": out["evidence"]})
```

`allowed_roots` is the caller's path policy: a path inside the payload is
never its own boundary. `execute` refuses by name when the specification's
identifiers do not match the dataset that was loaded or its recorded
provenance, before computing and before writing anything. A refusal is
`{"status": "refused", "code": <NAMED>, ...}`.

## Numeric dtype rules (read before mixing int and float)

NumFast arithmetic keeps the **left operand's dtype**: the
result is cast to it, so mixing `int64 * float64` silently
truncates the computed product to integers:

```python
import numpy as np, pandas as pd, numfast as nf
app = nf.app()
df = pd.DataFrame({"units": np.array([3, 5], dtype=np.int64),
                   "price": np.array([10.5, 2.25])})
trap = (nf.from_pandas(df).query()
        .derive("rev", app.c("units") * app.c("price"))
        .compile().to_pandas())
assert trap["rev"].tolist() == [31, 11]        # 31.5 and 11.25 truncated!

# Fix: convert EXPLICITLY before the operation (there is no in-engine
# cast verb in v0; conversion happens at the boundary).
df["units"] = df["units"].astype(np.float64)
ok = (nf.from_pandas(df).query()
      .derive("rev", app.c("units") * app.c("price"))
      .compile().to_pandas())
assert ok["rev"].tolist() == [31.5, 11.25]
```

Rules:
- check dtypes before any mixed int/float math (`series.dtype`);
- convert explicitly at the boundary
  (`pandas .astype`, `from_numpy` with the target dtype, or Arrow cast
  before `from_arrow`);
- do not rely on operand order to save you: float-on-the-left happens
  to work today, but it is not a documented contract.

## Verifying a run

Every recipe above ends in `compile()`; assert against the pandas
equivalent, group by group (keys, values, counts), not just row count.
The repository's `examples/quickstart.py` and
`examples/quickstart_join.py` do exactly this and exit non-zero on
mismatch.
