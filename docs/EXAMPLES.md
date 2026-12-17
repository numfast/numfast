# NumFast examples

A small number of real programs. Every output block below was produced by running
the code against this tree; nothing here is illustrative pseudocode.

The quickstart is in the [README](../README.md) and as a runnable file at
[`examples/quickstart.py`](../examples/quickstart.py).

**Want to run it rather than read it?** The five notebooks in
[`showcase/`](../showcase/README.md) demonstrate the same surface end to end —
`Table`/`Series`, the GPU path and its honest crossover, the WASM package, the
comparative matrix including where NumFast loses, and a full task cross-checked
against pandas. Every notebook output was produced by executing it against this
tree.

```python
import pandas as pd
import numfast as nf

orders = pd.DataFrame({
    "region":  ["emea", "apac", "emea", "amer", "apac", "emea"],
    "revenue": [120.0, 80.0, 240.5, 60.0, 95.5, 310.0],
})

result = (nf.from_pandas(orders)
          .query()
          .group("region", {"revenue": ("sum", "count")})
          .sort("revenue.sum", desc=True)
          .compile())

print(result.to_pandas())
```

```
region  revenue.sum  revenue.count
  emea        670.5              3
  apac        175.5              2
  amer         60.0              1
```

---

## 1. Filter and derive

```python
import pandas as pd
import numfast as nf

app = nf.app()

t = nf.from_pandas(pd.DataFrame({
    "region": ["emea", "apac", "emea", "amer"],
    "units":  [10, 3, 7, 1],
    "price":  [2.5, 9.0, 4.0, 11.0],
}))

out = (t.query()
       .filter(app.c("units") > 2)
       .derive("gross", app.c("units") * app.c("price"))
       .compile())

print(out.to_pandas().to_string(index=False))
```

```
region  units  price  gross
  emea     10    2.5     25
  apac      3    9.0     27
  emea      7    4.0     28
```

`derive` adds a column; it does not replace one. The chain is lazy until
`compile()`, and `jobs()` shows the IR without executing anything.

---

## 2. A NULL key refuses — and the fix is one line

Grouping on a column that contains NULL **raises**, because a NULL group would be
*absent* rather than wrong, and an absent group cannot be told apart from an
answer:

```python
nullable = nf.from_pandas(pd.DataFrame({
    "plan": pd.array(["a", None, "b", "a"], dtype="string"),
    "rev":  [1.0, 2.0, 3.0, 4.0],
}))

nullable.query().group("plan", {"rev": ("sum",)}).compile()
```

```
ValueError: group: key column 'plan' has 1 NULL rows; v0 does not group NULL keys --
NULL keys are silently dropped (Drivers/CPU/_lib/cpu.py:3325), so a NULL group is an
ABSENT value, not a wrong one, and cannot be told apart from the answer. Fix: filter
those rows out before group().
```

`is_null()` exists precisely so that advice is executable:

```python
clean = (nullable.query()
         .filter(app.c("plan").is_null().not_())
         .group("plan", {"rev": ("sum", "count")})
         .compile())

print(clean.to_pandas().to_string(index=False))
```

```
plan  rev.sum  rev.count
   a      5.0          2
   b      3.0          1
```

---

## 3. Text columns: measure the text, then compute

Arithmetic on a text column is refused, because a text column in the DAG is a
`dictionary_encode` **code** vector and those codes are ranks, not values:

```python
txt = nf.from_pandas(pd.DataFrame({"utm": pd.array(["ab", "cde", None, "fghij"],
                                               dtype="string")}))

txt.query().derive("bad", app.c("utm") + 1).compile()
```

```
ValueError: derive: add on TEXT column 'utm' (the left operand) is refused: a text
column is a dictionary_encode CODE vector in the DAG, and those codes are RANKS, not
values.
```

`str_len()` is the honest route. It returns an int32 code-point count, and
arithmetic on a count is defined:

```python
lens = (txt.query()
        .derive("utm_len_plus1", app.c("utm").str_len() + 1)
        .filter(app.c("utm").isin(["ab", "cde"]))
        .compile())

print(lens.to_pandas().to_string(index=False))
```

```
utm  utm_len_plus1
 ab              3
cde              4
```

`isin` is point membership — the exact values, never a substring hit — and it
never matches NULL, so the NULL row is not in the result.

---

## 4. Sorting with NULL keys

NULL sort keys are **supported**, and they come back last in input order, in both
directions — the same answer pandas gives with `na_position="last"`:

```python
print(nullable.query().sort("plan").compile().to_pandas().to_string(index=False))
```

```
plan  rev
   a  1.0
   a  4.0
   b  3.0
<NA>  2.0
```

The sort is stable: rows with equal keys keep their input order. That is pinned by
a test, and it is still not a contract you should depend on across data changes or
a different planner path.

---

## 5. `or_` is Kleene three-valued

```python
frame = pd.DataFrame({"a": pd.array([1, None, 3], dtype="Int64"),
                      "b": pd.array([10, 20, None], dtype="Int64")})
out = (nf.from_pandas(frame).query()
       .filter((app.c("a") > 1) | (app.c("b") > 10))
       .compile().to_pandas())
```

```
      a     b
0  <NA>    20
1     3  <NA>
```

Row 0 is `FALSE | FALSE` and is dropped. Row 1 is `UNKNOWN | TRUE` and row 2 is
`TRUE | UNKNOWN`; both are kept because one side already decides the answer.
`AND` follows the same rule (`FALSE AND UNKNOWN` is FALSE), and `NOT` preserves
UNKNOWN. Combine predicates with `and_` / `&`, `or_` / `|` and `not_` / `~`.

---

## 6. Kernel-level operations on a `Series`

These names are below the consumer facade and are **not** part of the 57-name v0
registry:

```python
import numpy as np

s = nf.from_numpy(np.array([3, 1, 4, 1, 5], dtype=np.int32), name="v")

nf.to_numpy(s).tolist()                 # [3, 1, 4, 1, 5]
nf.to_numpy(nf.cumsum(s)).tolist()       # [3, 4, 8, 9, 14]
nf.to_numpy(nf.shift(s, 1)).tolist()     # [0, 3, 1, 4, 1]

u = nf.unique(s)                        # a dict, not a Series
u["ng"]                                  # 4
list(nf.to_numpy(u["uniq"]))             # [1, 3, 4, 5]
```

---

## 7. Ask the engine what it can do

Nothing about the runtime has to be guessed:

```python
caps = app.capabilities()
print(caps["op_count"], caps["gpu_op_count"], caps["cpu_only_op_count"])
# 41 15 26

print(caps["gpu_ops"])
# ['compare', 'cumsum', 'filter', 'gather', 'groupby', 'groupby_multi', 'map',
#  'mask', 'pack_keys', 'reduce', 'rng_fill_i32', 'series', 'shift', 'slice', 'sort']

print(nf.native_info())
# {'disabled': False, 'dll': '.../numfast/_native/numfast_native.dll', 'dll_exists': True}
```

On Linux x86-64 the native path is live. On macOS `native_info()` reports
`dll: None, dll_exists: False`, because there is no wheel for it yet: the native
path is absent by construction, not broken. On the same machine, a GPU
operation that is CPU-only raises rather than falling back:

```
ValueError: GPU driver: op 'unique' CPU-only in v0.2 (encode/gather-text need CPU
path) Fix: run this op with backend='cpu'.
```

---

## 8. Grouping: what the contract actually is

Everything below was executed against this tree. The aggregates are exactly
`sum`, `count`, `mean`, `min`, `max`, plus `nunique` — and all of these
spellings of the same request work:

```python
import numfast as nf, pandas as pd

df = pd.DataFrame({"k": ["a", "b", "a"], "v": [1.0, 2.0, 3.0]})

for aggs in ({"v": "mean"}, {"v": ("mean", "sum")}, {"v": ["mean"]}):
    out = nf.from_pandas(df).query().group("k", aggs).compile()
    print(list(nf.to_pandas(out).columns))

# ['k', 'v.mean']
# ['k', 'v.mean', 'v.sum']
# ['k', 'v.mean']
```

```python
print(nf.to_pandas(
    nf.from_pandas(df).query().group("k", {"v": "mean"}).compile()
).to_string(index=False))
```

```
k  v.mean
a     2.0
b     2.0
```

`"avg"` is not a spelling of anything and refuses loudly:

```
ValueError: group: unknown aggregate 'avg' for 'v'.
Fix: use one of sum/count/mean/min/max/nunique.
```

### `group` with one key or a key list (composite)

`group("k", ...)` and `group(["k"], ...)` are the single-key spellings.
A list of two or more key names groups by the tuple instead
(`group(["id1", "id2"], ...)`; sum/count/mean only in v1). Packing
yourself into a derived column also still works:

```python
composite = pd.DataFrame({"id1": [1, 1, 2, 2],
                          "id2": [10, 20, 10, 20],
                          "v":   [1.0, 2.0, 3.0, 4.0]})
app = nf.app()

print((nf.from_pandas(composite).query()
       .derive("ck", app.c("id1") * 1000003 + app.c("id2"))
       .group("ck", {"v": ("sum", "count")})
       .compile().to_pandas().to_string(index=False)))
```

```
     ck  v.sum  v.count
1000013    1.0        1
1000023    2.0        1
2000016    3.0        1
2000026    4.0        1
```

The multiplier must exceed the maximum value of the right-hand key, or two
different pairs collide into one group. `1000003` is safe here because
`id2 < 1000003`.

### More than one measure column

```python
m = pd.DataFrame({"k": ["a", "b", "a"],
                  "x": [1.0, 2.0, 3.0], "y": [10.0, 20.0, 30.0]})
print(nf.to_pandas(
    nf.from_pandas(m).query().group("k", {"x": ("sum", "count"), "y": "sum"}).compile()
).to_string(index=False))
```

```
k  x.sum  x.count  y.sum
a    4.0        2   40.0
b    2.0        1   20.0
```

**This raises `ValueError` on released 0.2.1** and works in this tree. The
multi-measure lowering is unreleased; check which one you are describing before
you put it in a claim.

---

## 9. Join

There is no `join` on `app` or on a `Chain`; the stable spelling is the
module-level `nf.join` (see [API.md](API.md#join) and
[KNOWN_LIMITATIONS.md §3](../KNOWN_LIMITATIONS.md)). The kernel-level
aliases below it are what this example uses:

```python
K = nf.get_kernel().alias
import numpy as np

x_keys = np.array([10, 20, 20, 40], dtype=np.int32)
x_v1   = np.array([9,   1,  2,  3],  dtype=np.int32)

b, build_ms = K["join_build"](np.array([10, 20, 30], dtype=np.int32),
                              np.array([1,  2,  3],  dtype=np.int32))
(ok, out_x_v1, out_payload), _ = K["join_inner"](x_keys, x_v1, b)

print(out_x_v1, out_payload)   # [9 1 2] [1 2 2]
```

INNER drops the row whose key `40` had no match, and the surviving rows come
back **compacted in probe order**, not input order — `out_x_v1` is the x-side
payload, `out_payload` is the build-side payload. The join keys themselves are
not returned; recover them with the same compaction (`x_keys[:3]` here).

`join_build` returns a **2-tuple** `(build, ms)`; passing that tuple where a
build belongs gives `AttributeError: 'tuple' object has no attribute 'u'`.
`join_left` returns a fourth element, a validity mask. Build-side keys must be
unique or it raises.

Treat anything built on these three names as version-local.

---

## 10. Comparing a result with pandas

```python
got  = result.to_pandas()
want = (orders.groupby("region", as_index=False)["revenue"]
        .agg(["sum", "count"])
        .sort_values("sum", ascending=False)
        .rename(columns={"sum": "revenue.sum", "count": "revenue.count"}))

pd.testing.assert_frame_equal(got.reset_index(drop=True), want.reset_index(drop=True),
                              check_dtype=False)
```

Use `check_dtype=False`: NumFast returns a **nullable** dtype where pandas' own
assignment of `None` upcast to a plain `float64` with `NaN`. Values and order
must match; the dtype label need not. That is the one systematic difference, and
it is documented rather than smoothed over.

---

## 11. Rolling window aggregates

`Expr.rolling(agg, window, min_periods=None)` is a TRAILING window over the
current row order: `agg` is `"sum"`, `"mean"`, `"min"`, `"max"` or `"stddev"`.

```python
frame = pd.DataFrame({"v": pd.array([3, None, 4, 1, 5, 9], dtype="Int64")})
out = (nf.from_pandas(frame).query()
       .derive("s", app.c("v").rolling("sum", 3, min_periods=1))
       .derive("m", app.c("v").rolling("mean", 3, min_periods=1))
       .compile().to_pandas())
```

```
   v  s        m
   3  3 3.000000
<NA>  3 3.000000
   4  7 3.500000
   1  5 2.500000
   5 10 3.333333
   9 15 5.000000
```

The NULL row is skipped (row 1 keeps only `3`), and `min_periods=1` lets a
partial window answer; with the default `min_periods=window` a row stays absent
until the window holds `window` valid observations. `mean` divides by the number
of valid observations, not by `window`, and `stddev` is ddof=0. Integer sums
widen to int64 with a loud overflow error; bool and text columns are refused.
