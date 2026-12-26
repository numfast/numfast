# @numfast/kernels

NumFast's compute kernels, compiled to WebAssembly, wrapped for JavaScript and
TypeScript.

```
npm install @numfast/kernels
```

**The bare entry bundles for a browser; Node gets its own face of it.**
The `.wasm` has zero imports and instantiates in any host with a WebAssembly
runtime, but the Node entry's `loadKernels()` reads the packaged module with
`node:fs`, so `import "@numfast/kernels"` cannot resolve to *that* file in a
browser build. The package's `exports` map therefore carries a `browser`
condition pointing at a second entry, `dist/index.browser.js`, which has no
`node:` specifier anywhere in its graph and takes the `.wasm` bytes as an
optional argument to `loadKernels(bytes)`. Both entries export the same names
with the same types; only the loader differs. A real call is measured working
from a `--platform=browser` bundle of the bare entry — see
[Browser](#browser-the-bare-entry-bundles). Node 22.18 or newer.

**Where everything else is:**

| | |
|---|---|
| Engine (Python) | <https://pypi.org/project/numfast/> · <https://github.com/numfast/numfast> |
| How to install, all five channels | <https://github.com/numfast/numfast/blob/main/docs/INSTALL.md> |
| This package's source | <https://github.com/numfast/numfast/tree/main/numfast-native/ts> |
| The Rust crate these kernels come from | <https://github.com/numfast/numfast/tree/main/numfast-native> |
| Issues | <https://github.com/numfast/numfast/issues> |

```js
import { loadKernels, ssspCsr } from "@numfast/kernels";

const k = await loadKernels();               // the packaged .wasm, verified
// 3 vertices: 0 -> 1 -> 2, and 2 -> 0
const dist = ssspCsr(k,
  new Uint32Array([0, 1, 2, 3]),             // indptr
  new Uint32Array([1, 2, 0]),                // indices
  new Uint32Array([10, 20, 30]),             // weights
  0);                                        // source
// Uint32Array [ 0, 10, 30 ] -- one lane per vertex, and all 3 are reachable
console.log(dist[1], dist[2]);               // 10 30
```

Five lines, and the answer is checkable by hand. **`dist` has one lane per
vertex: `V = indptr.length - 1`, so this graph is 3 lanes and none of them is
unreachable.** An unreachable vertex is what `Q_INF` looks like — add a fourth
vertex and the answer becomes `[0, 10, 30, 4294967295]`.

---

## What this is, stated exactly

> NumFast compiles its compute kernels to WebAssembly: a 215-function module
> with one memory and no imports, so the module itself instantiates in any host
> with a WebAssembly runtime. This package wraps 17 of those 215 kernels with
> typed wrappers and is a portable kernel library, not a compute core:
> orchestration, buffer management and the type layer stay in the host. Its own
> entry point is Node-only (it reads the packaged .wasm with node:fs); the
> browser-facing module is dist/bridge.js, which takes the bytes you give it.
> The remaining 198 kernels are reachable by name through `callRaw` and have no
> documented argument order.

That paragraph is not typed by hand. `SCOPE.statement` generates it from
`TOTAL_EXPORTS` and `WRAPPED`, `npm test` checks both of those against the
bytes of the shipped `.wasm`, and the block above reproduces that generated
sentence word for word — the only difference is the markdown code formatting
around `callRaw`. Including the Node-only clause is why it also appears at the
top of this file.

**What this package is not.** There is no executor, no graph runtime, no IR
dispatch and no buffer allocator inside the `.wasm`. It exports functions and a
memory. That is the whole surface, and it is the Rust source's own position:
`numfast-native/src/router.rs:18` — *"Python owns orchestration/data/ABI"*.
Building the missing executor was measured at **3,515–5,875 lines of Rust**; it
is a separate project and this package does not start it.

**Licence.** AGPL-3.0-only, inherited from the Rust core. A JavaScript consumer
of this package is a consumer of AGPL-licensed software. `LICENSE` and `NOTICE`
ship at the root of this package, byte-identical to the repository's copies.

**Corresponding Source.** This tarball conveys `dist/numfast_native.wasm`, so
AGPL-3.0 section 6 applies to it exactly as it applies to the wheel — and it is
discharged by the **same mechanism**, not by a second one. `corresp-src.mjs`
runs at `prepack` and copies the crate's **62 `.rs` files**, its `Cargo.toml`,
`Cargo.lock`, `REUSE.md`, `.cargo/config.toml` and `tools/nf-link.{bat,py}`,
plus this repository's `CORRESPONDING-SOURCE.md`, into
`corresp_src/numfast-native/` — **68 files** — and writes `SHA256SUMS` over
exactly the bytes that shipped. In an unpacked tarball:

```bash
cd corresp_src/numfast-native
sha256sum -c SHA256SUMS        # 68 files, all OK
cargo build --release --target wasm32-unknown-unknown
```

In the repository, `npm run corresp` re-verifies the vendored copy against
`numfast-native/`: every `SHA256SUMS` line must verify and every shipped byte
must equal the crate's. It is vendored at pack time rather than committed under
`ts/` on purpose — a committed second copy would let `SHA256SUMS` hash stale
bytes and pass, satisfying the obligation in appearance only. **The written
offer is not used on this channel either**, for the reason
`CORRESPONDING-SOURCE.md` gives for the Python distribution.

---

## Coverage is a constant, not a paragraph

```js
import { WRAPPED, TOTAL_EXPORTS, SCOPE } from "@numfast/kernels";
WRAPPED.length;   // 17
TOTAL_EXPORTS;    // 213
SCOPE.statement;  // the paragraph above, generated from those two numbers
```

17 wrapped:

| family | kernels |
|---|---|
| graph | `nf_sssp_csr`, `nf_sssp_csr_pred`, `nf_sssp_batch`, `nf_cost_travel_batch`, `nf_cost_intern`, `nf_rowwise_kway_time_argmin_gather`, `nf_adjacency_slice`, `nf_adjacency_gather` |
| elementwise `map` | `nf_map_i32`, `nf_map_scalar_i32`, `nf_map_fscalar_i32`, `nf_map_f32`, `nf_map_f32_divpow`, `nf_map_scalar_f32`, `nf_map_scalar_f32_divpow`, `nf_map_f64`, `nf_map_scalar_f64` |

196 **not** wrapped. They are listed by `WRAPPED`'s absence and reachable through
`callRaw(bridge, "nf_group_sum_count", ...)`. They are unwrapped on purpose: the
pointer-vs-length order of each argument is recorded nowhere in the repository,
so a wrapper written from the signature alone would be a guess dressed as an
API. `test/abi.test.mjs` fails if a kernel is wrapped without an ABI entry, or
documented with a signature that disagrees with the `.wasm`.

Parity fixtures cover **9** of the 17. The eight graph kernels are wrapped but
have **no** Python parity fixture yet, and `test/parity.test.mjs` prints their
names on every run so the gap cannot be mistaken for coverage.

---

## Browser: the bare entry bundles

**Node still gets its own entry, and the difference is one argument.**
`dist/index.js` statically imports `node:module`, `node:fs` and `node:crypto`,
because its `loadKernels()` reads the packaged `.wasm` and `dist/BUILD.json` off
disk so the caller need not. That is a real Node dependency, not a packaging
oversight. A bundler that honours the `browser` condition in the `exports` map
resolves the bare specifier to `dist/index.browser.js` instead, which has no
`node:` specifier in its graph and reads nothing off disk.

**The difference between the two entries is one optional parameter.**
`loadKernels(bytes?)` returns the same `Bridge`, checks the same export names
against the same `WRAPPED` table, and accepts no argument in Node — where it
reads the packaged `.wasm` itself. In a browser the bytes have to be handed in,
because there is no disk and no synchronous read:

```js
import { loadKernels, ssspCsr } from "@numfast/kernels";

const bytes = new Uint8Array(await (await fetch(wasmUrl)).arrayBuffer());
const k = await loadKernels(bytes);
```

`wasmPath()` returns the `.wasm`'s URL (`import.meta.url` is universal, so this
works in a browser), and `@numfast/kernels/wasm` resolves to the file for a
bundler that treats it as an asset — `?url`, an asset rule, or esbuild's
`loader: { ".wasm": "binary" }`. Called with no argument in a browser,
`loadKernels()` throws and names both ways out; it does not silently hand
`loadBridge` an empty module.

**The subpaths remain, and are still the lowest-level way in.** Every module
except `index.js` is free of Node imports, so the package exports it:

```js
import wasmBinary from "@numfast/kernels/wasm";       // the conveyed .wasm
import { loadBridge } from "@numfast/kernels/bridge";  // raw ABI + allocator
import { ssspCsr } from "@numfast/kernels/kernels";    // the typed wrappers
```

Both subpaths are needed: `loadBridge` is what instantiates the module and it
lives in `bridge.js`, while the wrappers live in `kernels.js`. Your bundler
resolves `@numfast/kernels/wasm` as an asset — `?url`, an asset rule, or
esbuild's `loader: { ".wasm": "binary" }`.

Measured against the packed tarball, not the build tree, with
`esbuild --bundle --platform=browser` on the **bare** `import "@numfast/kernels"`:

| | |
|---|---|
| package modules in the bundle | 7 — `bridge.js`, `errors.js`, `abi.js`, `kernels.js`, `identity.js`, `index.browser.js` |
| `node:` specifiers in the bundle | **none** |
| `require()` in the bundle | **none** |
| exports reachable from the entry | **the same 53** as the Node entry, same names |
| `ssspCsr(...)` through the typed wrapper | `[0, 10, 30]` — the example above, unchanged |
| `k.base` / `k.staticDataEnd` | `1114112` / `1061411`, and `base > staticDataEnd` |
| `k.assertGuard()` | OK |

The same bundle on the same tree resolves `dist/index.js` and fails on three
unresolved specifiers — `node:module`, `node:fs`, `node:crypto`. That is the
`browser` condition doing its job, and it is why the two entries exist.

`--platform=browser` is what makes that table evidence rather than assertion: it
forbids the Node builtins, so any Node dependency surviving in the graph is a
build error, not a surprise in someone's browser. **This is a real kernel
returning a correct result from a browser-shaped bundle — not "the `.wasm` is
reachable".**

`demo.html` in the repository demonstrates the raw-`Bridge` pattern against the
build tree. It is **not** shipped, and as written it could not run from the
tarball: it fetches `../target/wasm32-unknown-unknown/release/numfast_native.wasm`,
a cargo build path that does not exist in a published package. The table above is
the shipped-and-verified version of the same thing.

---

## Three rules a caller must know

### 1. The caller owns every buffer

There is no allocator in the module. `Bridge` hands out byte offsets in the one
exported `WebAssembly.Memory`; you fill them and read them back. Every wrapper
copies its output out, so the array you get back is yours.

### 2. `memory.grow` detaches every view you already have

Not theoretical: it detached a view during this package's own audit. If you grow
the memory — and every large call does — **every `TypedArray` you took before
the growth is detached** and reads from it return zeros. `Bridge.ensure()` grows
and returns a fresh view; that is why the wrappers use it. If you hold offsets
and build views yourself, re-fetch the view after any allocation.

### 3. Caller buffers must sit above the module's own data

This is the rule that is easy to get wrong, and getting it wrong is **silent**.

The `.wasm` initialises `[0x100000, 0x103203)` of its own linear memory — the
float constants that `powf` reads live there — and the module's shadow stack
grows *down* from `0x100000`. A caller buffer placed inside that region
overwrites the constants, and `powf` then returns plausible, wrong numbers with
`rc = 0`. Measured: at a `0x101000` buffer base, **any input longer than 8632
bytes** did it; the same input at `0x20000` was correct, and the native ctypes
path was correct at every size.

So `Bridge` does not use a constant base. It probes the instantiated memory for
the top of the module's initialised image and places the first buffer above it:

```js
k.staticDataEnd;  // 1061411 on the current build
k.base;           // 1114112
```

`test/abi.test.mjs` asserts `base > staticDataEnd` and `base >= stackPointer`
against the artefact. **If you bypass `Bridge` and place buffers yourself, you
own this rule.**

---

## The error contract: two channels, both closed

The kernels report failure in two shapes. Neither is an unrecoverable abort.

**A return code.** `0` is ok. Negative codes are frozen by the C ABI
(`numfast-native/src/core/errors.rs`) but their *meaning is per symbol*: `-1` is
"null pointer" for `nf_group_*` and "unsorted abort" for `nf_sorted_run_*`. No
bare number is ever surfaced. Every code the package can meet is resolved
through the per-symbol table in `abi.ts` and thrown as:

```js
class NumFastError extends Error { symbol; code; reason; }
```

A code with no entry in the table is reported as *not in this package's table*
— never as a number pretending to mean something.

**A trap.** `WebAssembly.RuntimeError`. Measured on the pre-S3 build: **63 of
the 86 kernels trap on a negative length** (the S3 rebuild changed the export
set; the count was not re-measured). The cause: kernels build a slice with
`n: usize` and a negative `i32` becomes a ~4·10⁹ element slice. Catchable in
JavaScript, but an unhandled one terminates the host process.

This package **prevents** that rather than catching it: every wrapper validates
its lengths before the call, so for the wrapped surface the trap channel is
unreachable. Where it cannot be prevented — the unvalidated `callRaw` escape
hatch — it is caught and named:

```js
class NumFastTrap extends Error { symbol; cause; }   // cause is the RuntimeError
```

Catch `NumFastError | NumFastTrap` and you have caught everything this package
can throw.

**On any failure, outputs past the abort point are caller-owned garbage.**
`errors.rs` documents partial writes, and nothing in WebAssembly rolls linear
memory back — `test/traps.test.mjs` asserts that a trap leaves what it wrote.
That is the reason prevention beats catching, and the reason no wrapper returns
a buffer on a failure path.

---

## i64 and the BigInt boundary

**25 of the 213 exports** declare `i64` somewhere in their `FuncType`. On the
JavaScript side that is a hard type boundary, not a coercion:

```js
nf_rng_fill_i32(out, n, 12345, state, ...)   // TypeError: Cannot convert 12345 to a BigInt
nf_rng_fill_i32(out, n, 12345n, state, ...)  // accepted
```

A `Number` is **rejected**, not truncated. The one wrapped kernel on the i64
side is `nf_cost_intern`, whose *return* is the group count:

```js
const { ng, ids, uniq } = costIntern(k, vecs, n, width);   // ng is a number here
```

It crosses the boundary as a `bigint` and is narrowed explicitly. `callGuarded`
and `callTrapped` are kept separate for exactly this reason: `nf_cost_intern`
answers with a **count**, so a successful call returns `3` and running it
through a return-code check would turn every success into an error.

The list of the 23 is in `dist/BUILD.json`, written by every build.

---

## Parity with Python

```bash
npm run build
npm test
```

`npm test` runs four suites and **refuses to run at all** unless `dist/` holds
the build it was written against — no fallback, no skip.

* `test/abi.test.mjs` — the published numbers, the ABI table, and the memory
  layout, all checked against the bytes of the `.wasm`.
* `test/traps.test.mjs` — prevention, the two channels, the BigInt rule, and the
  partial-write property.
* `test/parity.test.mjs` — 203 cases of Python ↔ JS/WASM.
* `test/readme.test.mjs` — the documented results in **this file**, parsed out of
  the prose and compared against the `.wasm`, so a documented example cannot
  drift off the kernel without failing.

### And against the packed tarball

```bash
npm run test:packed
```

`npm test` runs against `dist/` in this checkout. It is not the same thing as
testing what a consumer installs: `files` ships `dist/` and not `test/`, so in an
**installed** package the published `npm test` reports `tests 0, pass 0, fail 0`
and exits 0 — it cannot fail. That script is left exactly as it is, because a
consumer who installs the tarball has no test tree and a script that demanded
one would break for exactly the people it exists to serve.

`npm run test:packed` is the evidence instead. It `npm pack`s the real tarball
(prepack included), installs **that file** into a clean project outside this
repository, resolves `@numfast/kernels` by name through the `exports` map, and
asserts 9 things against the installed package: the quick-start result above, the
published counts read from the packed bytes, that the packed `.wasm` is the one
`dist/BUILD.json` names, 62 `.rs` with 68/68 `SHA256SUMS` verifying, the
browser-shaped subpaths resolving, `assertGuard()` passing, and **the shipped
README's own documented result against the shipped kernel**. It is not shipped
in the tarball and is not part of `npm test`.

Current run: **9 checks passed**.

The parity expectations are **not** written in JavaScript. They come from
`test/fixtures/parity.json`, produced by `test/gen_fixtures.py` from **two**
Python paths that were compared against each other first:

```
NumPy + the documented int32 round-trip   (the frozen public semantic)
ctypes into the committed native DLL      (the engine's own path)
```

If those two disagreed the generator aborts, so a fixture never records a
disagreement as if it were truth. Regenerate with:

```bash
python numfast-native/ts/test/gen_fixtures.py
```

Inputs are reproduced from an explicit 32-bit LCG rather than stored, so the
fixture file is 121 kB instead of 31 MB. Small cases carry their expected bytes
verbatim so a reader can check them by hand; large cases carry a sha256 of the
expected bytes plus the head and tail lanes.

**Comparison rules.** Integer lanes: byte-exact, no tolerance ever. Float lanes:
exact, except inside the project's own published budget —
`specs-rebuilt/conformance-profile.toml` grants f32 4 ULP and f64 2 ULP. The
budget is read by the generator and applied by the test; it is not chosen here,
and lanes that need it are **counted and printed**.

Today exactly one family needs it: `pow`, and `div` on f32, where the wasm32
build uses Rust's bundled `libm` and the host uses the platform `libm`. The two
differ by **1 ULP** on a few percent of lanes — for example `nf_map_f64 pow` at
`n=64`: 2 of 64 lanes, both exactly 1 ULP, both inside the 2-ULP budget. That is
a real measured difference, reported rather than hidden.

**The known divergence that was not a kernel bug.** An earlier revision recorded
WASM i32 `map pow` with a fractional exponent as agreeing at `n=6` and diverging
at `n=100000`, while the native path agreed at both, and suspected a stale
`.wasm`. Re-measured on the current 213-function build: **it was neither a stale
artefact nor a `powf` difference.** It was the caller writing its buffer over
the module's constant pool — see rule 3. Native agreed with NumPy at every size
and every exponent, and so does WASM once the buffers are placed correctly.
`test/parity.test.mjs` pins parity at `n=6`, `n=64` **and** `n=100000` for five
fractional exponents, and asserts those lanes are bit-exact rather than merely
inside a budget.

---

## Building

```bash
cargo build --manifest-path numfast-native/Cargo.toml \
      --target wasm32-unknown-unknown --release
cd numfast-native/ts && npm install && npm run build
```

`npm run build` runs `tsc`, copies the release `.wasm` into `dist/`, and writes
`dist/BUILD.json`. The values below are the ones the current build emits; every
one is checked against the bytes, so a build that moves any of them fails:

```json
{ "sha256": "aaa3785c...", "bytes": 386899, "exportCount": 214, "funcCount": 213,
  "importCount": 0, "i64Count": 25, "i64Exports": [...],
  "initialMemoryPages": 17, "stackPointer": 1048576,
  "dataSectionEnd": 1048587, "version": "0.3.0", "builtFrom": "<git sha>" }
```

The `sha256` and `bytes` above are the Windows release build's. The bytes are
host- and toolchain-dependent, so a Linux build of the same source is a
different module with the same export surface; `abi/census.json` records the
accepted release hashes and `tools/release_check.py --strict-hashes` checks a
build against them.

`builtFrom` is `GITHUB_SHA` when the build runs in CI and the result of
`git rev-parse HEAD` when it runs in a checkout. It reads `unknown` when the
build runs from an unpacked tarball, which has no `.git` — so a `BUILD.json`
that says `unknown` is a locally packed artefact, not a release build.

The build **fails** — it does not warn — if the export count has moved, if the
module has gained an import, if the i64 count has moved, if any `abi.ts` entry
disagrees with the `.wasm`, or if `package.json` or `numfast-native/Cargo.toml`
disagrees with `pyproject.toml` on the version. Those checks are the reason a
56-function build cannot sit in git unnoticed again: a `numfast_native.wasm`
under `numfast-native/tools/` survived for a long time 29 symbols behind the
current build, with four parity scripts validating it and reporting green. It
has since been deleted.

**The `.wasm` is not committed.** `numfast-native/.gitignore` excludes `target/`
and that is correct — it is a build product, and a committed copy is precisely
how a stale one survived. `dist/` is likewise not committed; it is produced by
the command above.

**Version.** `0.3.0`, read from the engine's `pyproject.toml` at build time and
cross-checked against `package.json`. A kernel package that reported a different
version from the engine could not be traced to a commit, so the build refuses to
produce one.

---

## Coverage of the acceptance criteria

| criterion | status |
|---|---|
| W1 obtain the artefact | met — one documented cargo line, verified by CI |
| W2 export introspection | met — 214 = 213 Func + 1 Memory, 0 imports, asserted from the bytes |
| W3 no unrecoverable abort | met **for the wrapped surface** — lengths are validated before the call, so the trap channel is unreachable through a typed wrapper; `callRaw` normalises it to `NumFastTrap` |
| W4 per-symbol error table | met for the 17 wrapped kernels (`abi.ts`), checked against the `.wasm`. The other 196 are not tabulated, and are not wrapped |
| W5 parity with Python | met for the 9 elementwise kernels (203 cases, fixture-backed, CI-gated). The 8 graph kernels are **not** parity-fixtured |
| W6 installable artefact | met — `package.json`, `exports`, declarations, `dist/`, CI, a clean-room install of the packed tarball that runs a real call, and the Corresponding Source in `corresp_src/` (68 files, `SHA256SUMS`-verified). Browser: met by the **bare entry**, through the `browser` condition in the `exports` map, measured from a `--platform=browser` bundle of the packed tarball — 7 modules, no `node:` specifier, 53 exports identical to the Node entry, `ssspCsr` returning `[0, 10, 30]`. The subpaths still work — see [Browser](#browser-the-bare-entry-bundles) |
| W7 not a compute core | held — no doc calls it an executor, a graph runtime or a compute core |

## Layout

```
ts/
  package.json  tsconfig.json  build.mjs   wasm-info.mjs
  corresp-src.mjs   prepack: vendor the crate source + SHA256SUMS into the tarball
  LICENSE  NOTICE   copies of the repository's, shipped in the tarball
  bridge.ts     raw ABI, allocator, memory probe
  errors.ts     NumFastError / NumFastTrap / NumFastArgumentError, callGuarded
  abi.ts        per-symbol argument order and return-code meanings
  kernels.ts    the 17 typed wrappers
  index.ts      public surface, loadKernels, SCOPE
  corresp_src/  GENERATED at prepack: numfast-native/ (62 .rs + 6 build inputs
                + SHA256SUMS) and CORRESPONDING-SOURCE.md. Gitignored; ships
                in the tarball.
  test/
    artifact.mjs     the artefact guard
    abi.test.mjs     published numbers vs the bytes
    traps.test.mjs   the error contract
    parity.test.mjs  Python <-> JS/WASM
    gen_fixtures.py  produces test/fixtures/parity.json from the Python host
  qlookup.ts    a benchmark driver, outside the tsc program
  demo.html     a browser demo against the build tree (not shipped)
```