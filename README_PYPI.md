# NumFast

**Columnar compute for Python and JavaScript — native CPU and GPU,
WebAssembly kernels, and browser execution.**

A columnar compute engine for Python and JavaScript, with a small, NumPy- and
pandas-shaped Python surface. Hand it columns; it hands you columns back. Integer columns are computed
exactly in `int32`, NULLs are carried explicitly rather than as `NaN`, and a
query is one lazy chain that a single planner call turns into one execution graph.

```bash
pip install numfast
pip install "numfast[pandas]"   # + pandas adapters
pip install "numfast[arrow]"    # + pyarrow adapters
pip install "numfast[gpu]"      # + wgpu, required to execute on the GPU path
```

Python 3.11+. `numpy>=1.26.4` is the only hard dependency.

- **How to install, all five channels** — Python, JavaScript, Browser, Linux
  native, Windows native: <https://github.com/numfast/numfast/blob/main/docs/INSTALL.md>
- **The same kernels as WebAssembly** for Node:
  <https://www.npmjs.com/package/@numfast/kernels>
- **Source and issues**: <https://github.com/numfast/numfast>

---

## Quick start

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

The vocabulary is the whole of it: `query` → `filter` / `derive` / `group` /
`sort` / `limit` / `reduce` → `compile`, with expressions built from
`app.c("col")` and `app.c("col") > 10`. No query language to learn, no index to
declare.

---

## Read this before you rely on it

**The API is 57 names.** It is small on purpose, and it is **new in 0.2.1**.
The `window` verb, `replace` and `fill_null` are **not** in it (`join` is:
`nf.join`, `or_` is, and trailing window aggregates are `Expr.rolling`).
Each absence has a stated reason.

**Where NumFast is slower than DuckDB.** On high-cardinality grouping and
distinct-count shapes it is **several times slower, not a few percent** — a
property of the CPU driver being a NumPy reference executor, not of missing
effort. **If your workload is high-cardinality grouping, DuckDB is the better
tool today.** Where NumFast wins, it wins on small aggregate-shaped queries,
because one planner call replaces a fixed per-query setup: read that as *low
fixed cost*, not as a large speedup.

This distribution quotes **no wall-clock numbers**. A benchmark claim is only
worth reading if the artefact and the command that produced it are both in the
package, and neither is: the inputs are external and too large to ship. Benchmark
the operation mix you actually have.

**What raises rather than guesses.** A BIGINT key or literal above `int32` —
`UserID`-shaped identifiers, for instance — raises and names the column, because
logical values are `int32` and narrowing them silently would be a wrong answer
rather than a slow one. A query needing a conditional (`CASE`) cannot be
expressed at all: there is no such primitive.

**The GPU does 15 of 41 operations**, measured on one RTX 2060 over Vulkan. The
other 26 run on the CPU and are listed by `nf.app().gpu_capabilities()`. The
recorded GPU timings at the sizes measured were **slower than the CPU path**. The
GPU backend produces the same computed results and supports batch execution, but
the current API does **not** provide a GPU-resident Table/Series; operation
results are returned to host memory. **No GPU speedup is claimed.** Asking for
`backend='gpu'` on a CPU-only operation raises rather than falling back.

**Group semantics.** The grouping keys decide the group set, in every runtime:
a key whose measure is entirely NULL is still a group, and that measure answers
`sum=0`, `count=0`, `mean=NaN`, `min/max=NaN`. Also: `to_numpy()` reads an
integer NULL as `0` — use `to_pandas()`.

The complete register, with a certainty tag and a reproduction on every entry, is
[`KNOWN_LIMITATIONS.md`](https://github.com/numfast/numfast/blob/main/KNOWN_LIMITATIONS.md).
It is not a short list, and it is not apologetics.

---

## What is in the box

- **A 57-name consumer facade** — `filter`, `derive`, `group`, `sort`, `limit`,
  `reduce`, `compile`, a 36-name expression vocabulary including `isin`, `where`, `or_`, `rolling`, `cast` and the data-preparation verbs `fill_null`, `coalesce`, `replace`, `str_upper`, `str_lower`, `str_trim`, `str_to_number`,
  `is_null`, `cumsum`, `shift` and five text predicates.
- **30 Builder Extensions** forming the engine: a semantic IR of one node per
  column, a cost-calibrated planner, a NumPy reference CPU driver, a wgpu-py/WGSL
  GPU driver, and the storage layer.
- **A Rust kernel layer** (`numfast-native`, no third-party dependencies) loaded
  through `ctypes`: sort, join, group-by, carry, segmented reduce, shortest
  paths, cost travel, RNG. It is **kernels, not an executor** — it does not
  schedule, stream or own memory.
- **A WebAssembly build of the same kernels** (`@numfast/kernels` on npm): a
  portable kernel library, 213 function exports, one memory, zero imports, 17
  typed wrappers. **Not a compute core** — there is no executor inside the `.wasm`.
  The `.wasm` is host-independent; the published npm package is **Node-only** and
  has no browser entry point.
- **Refusals you can rely on**: NULL group keys, arithmetic or ordering on a text
  column, out-of-`int32` values, BIGINT keys and literals, CPU-only operations on
  the GPU. Each raises and names the cause.

## Two wheels, one version

| Artefact | Native library | Who gets it |
|---|---|---|
| `py3-none-win_amd64` | yes | Windows x86-64 |
| `py3-none-manylinux_2_28_x86_64` | yes | Linux x86-64, glibc 2.28+ |

Linux x86-64 users get the native library live, built inside
`quay.io/pypa/manylinux_2_28_x86_64` and audited by `auditwheel repair`. On macOS there
is no wheel yet: pip falls back to the sdist and the Rust-backed calls degrade to
the numpy reference executor. That is visible rather than latent:

```python
>>> import numfast as nf
>>> nf.native_info()
{'disabled': False, 'dll': None, 'dll_exists': False}
```

The native directory is simply absent and every Rust-backed call falls back to the
NumPy CPU path — not a binary that fails to load at run time. **No Linux native
wheel is published**; a Linux user who wants the native kernels can build them
from the Corresponding Source this wheel already carries, and
[the installation page](https://github.com/numfast/numfast/blob/main/docs/INSTALL.md)
gives the one command. It is unsupported, and the Linux test suite is red.

## Licence

**AGPL-3.0-only.** The wheel conveys `numfast_native.dll` — object code — so
AGPL-3.0 §6 is discharged by construction: the Corresponding Source (47 `.rs`
files, the crate manifest and lockfile, the cargo config, the link shims, and a
`SHA256SUMS` over exactly those bytes) ships inside the wheel under
`numfast/_corresp_src/`. The written-offer route is deliberately not used.

There is **no "paid AGPL"**. A separate proprietary commercial licence is
announced but its **terms do not exist yet** — not written, not priced, not an
offer. The AGPL grant is free, unconditional and complete. Support and consulting
are available now and need no further paperwork.

Full text: <https://github.com/numfast/numfast/blob/main/LICENSE>

## Documentation

- [How to install, all five channels](https://github.com/numfast/numfast/blob/main/docs/INSTALL.md) — the single installation page
- [README](https://github.com/numfast/numfast/blob/main/README.md) — the front door
- [docs/API.md](https://github.com/numfast/numfast/blob/main/docs/API.md) — the 57-name surface and every guard
- [docs/ARCHITECTURE.md](https://github.com/numfast/numfast/blob/main/docs/ARCHITECTURE.md) — how it fits together
- [docs/EXAMPLES.md](https://github.com/numfast/numfast/blob/main/docs/EXAMPLES.md) — runnable programs with real output
- [KNOWN_LIMITATIONS.md](https://github.com/numfast/numfast/blob/main/KNOWN_LIMITATIONS.md) — what does not work, tagged by certainty
- [SECURITY.md](https://github.com/numfast/numfast/blob/main/SECURITY.md) — how to report a vulnerability
- [CHANGELOG.md](https://github.com/numfast/numfast/blob/main/CHANGELOG.md) — what 0.2.1 is

---

*Publishing note:* this file **is** the PyPI long description —
`pyproject.toml` declares `readme = "README_PYPI.md"`. Publishing to PyPI is a
**manual** step; there is no publish workflow in this repository and no tag
trigger in CI. The PyPI project name `numfast` also carries three earlier
releases from a superseded design generation (`0.0.1`, yanked; `1.0.0a1`;
`1.0.0a2`). `pip install numfast` selects **0.2.1**; `pip install numfast --pre`
selects `1.0.0a2`, which is not this project.

**Using an AI coding agent?** After installing, run `python -m numfast.agent` for the agent entry page and a copyable `AGENTS.md` snippet.
