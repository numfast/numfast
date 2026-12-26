# Installing NumFast — all five channels in one place

**NumFast 0.3.0** (current source tree; the artefacts below are the published
**0.2.1** release). AGPL-3.0-only. This page is the single answer to "how do I
get this, and what will I actually get". Every statement on it was measured
against the built artefacts, not against a checkout.

The five channels are **not** interchangeable and they are **not** equally
supported. The table is the honest summary:

| Channel | Install | Native kernels | Status |
|---|---|---|---|
| [Python / PyPI](#1-python--pypi) | `pip install numfast` | Windows x86-64 and manylinux x86-64 | **supported** |
| [JavaScript / npm](#2-javascript--npm) | `npm install @numfast/kernels` | WebAssembly, Node host | **supported (Node only)** |
| [Browser / WASM](#3-browser--wasm) | npm `@numfast/kernels` + `@numfast/core` | browser export conditions, Worker-backed | **not published yet** |
| [Linux native](#4-linux-native) | no artefact | buildable by hand, not shipped | **not supported** |
| [Windows native](#5-windows-native) | arrives with the Windows wheel | yes | **supported** |

---

## 1. Python / PyPI

### Install

```bash
pip install numfast            # the engine
pip install "numfast[pandas]"  # + pandas adapters
pip install "numfast[arrow]"   # + pyarrow adapters
pip install "numfast[gpu]"     # + wgpu, required to execute on the GPU path
pip install "numfast[mem]"     # + psutil, for process/memory reporting
```

### Requirements

- Python **3.11 or newer**. (3.11, 3.12 and 3.14 have been exercised; see
  [What is verified](#what-is-verified) below.)
- `numpy>=1.26.4` — the only hard dependency.
- Everything else is an extra. Without `pandas` the engine still works from
  NumPy; without `pyarrow` the CPU path keeps a NumPy fallback.

### What you get

Two wheels are published at the same version. `pip` picks the right one:

| Artefact | Tag | Carries the native library | Who gets it |
|---|---|---|---|
| `numfast-0.2.1-py3-none-win_amd64.whl` | `py3-none-win_amd64` | **yes** | Windows x86-64 |
| `numfast-0.2.1-py3-none-manylinux_2_28_x86_64.whl` | `py3-none-manylinux_2_28_x86_64` | **yes** | Linux x86-64, glibc 2.28+ |
| `numfast-0.2.1.tar.gz` | sdist | source | anyone building from source |

The tag is `py3`, not `cp3xx`, on purpose: nothing in the distribution is a
CPython extension module — the native library is loaded through `ctypes` — so
neither wheel is pinned to one interpreter version.

### Minimal example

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
0   emea        670.5              3
1   apac         175.5              2
2   amer          60.0              1
```

### How to verify it works

```bash
python -c "import numfast as nf; print(nf.__version__); print(nf.native_info())"
```

```
0.2.1
{'disabled': False, 'dll': '.../site-packages/numfast/_native/numfast_native.dll', 'dll_exists': True}
```

On Windows x86-64 and on Linux x86-64 `dll_exists` is `True`. **On macOS there
is no wheel, so `False` is the expected result, not a failure**: pip installs the
sdist, and until the Rust library is built from it every Rust-backed call falls
back to the NumPy CPU path. It is not a
binary that fails to load at run time. `NUMFAST_NATIVE_DISABLE=1` forces the
same path off on Windows; `NUMFAST_NATIVE_DLL` points at a locally built binary.

Full walkthrough with output: **[EXAMPLES.md](EXAMPLES.md)**.

### Running from a clone instead

```bash
export PYTHONPATH="<repo>/src;<path-to-app-builder>"
python examples/quickstart.py
```

The Builder (`app-builder`) is needed only to run the test suite from a
checkout; the installed package carries its own builder and needs nothing else.

---

## 2. JavaScript / npm

### Install

```bash
npm install @numfast/kernels
```

### Requirements

- **Node 22.18 or newer.**
- Nothing else. No native addon, no postinstall step, no compiler.

### What you get

`@numfast/kernels` is a **portable kernel library, not a compute core**: 213
WebAssembly function exports, one memory, zero imports, 17 typed wrappers. There
is no executor, no graph runtime, no IR dispatch and no buffer allocator inside
the `.wasm`. Orchestration, buffer ownership and the type layer stay in your
host.

It is a different artefact from the Python package, not a wrapper around it. If
you want a compute engine, use the Python package.

### Minimal example

```js
import { loadKernels, ssspCsr } from "@numfast/kernels";

const k = await loadKernels();
const dist = ssspCsr(k,
  new Uint32Array([0, 1, 2, 3]),      // indptr  -> V = indptr.length - 1 = 3
  new Uint32Array([1, 2, 0]),         // indices -> 0->1, 1->2, 2->0
  new Uint32Array([10, 20, 30]),      // weights
  0);                                 // source
// dist is [0, 10, 30]: one lane per vertex, all reachable from 0
console.log(dist[1], dist[2]);        // 10 30
```

Both snippets here, and the quick-start in the package README, state the same
result; `numfast-native/ts/test/readme.test.mjs` extracts all of them from the
prose and checks them against the shipped `.wasm`, so the three cannot drift
apart or away from the kernel.

### How to verify it works

```bash
npm install @numfast/kernels
node --input-type=module -e "
import { loadKernels, ssspCsr, TOTAL_EXPORTS } from '@numfast/kernels';
const k = await loadKernels();
const d = ssspCsr(k, new Uint32Array([0,1,2,3]), new Uint32Array([1,2,0]), new Uint32Array([10,20,30]), 0);
console.log(TOTAL_EXPORTS, d[1], d[2]);   // 215 10 30
"
```

The engine's Python side, and everything else:
**[numfast on GitHub](https://github.com/numfast/numfast)**.

---

## 3. Browser / WASM

### **No artefact is published yet. The browser entries exist in the tree.**

Nothing is on npm yet, so there is nothing to install. What the tree contains:

- The `.wasm` has **zero imports** and instantiates in a browser.
- `@numfast/kernels` has a `browser` export condition (`index.browser.ts`):
  `loadKernels(bytes)` takes the bytes the host fetched, and `wasmPath()`
  gives their URL. The Node entry keeps using `node:fs`.
- `@numfast/core` has a `browser` export condition too (S7): `app()` starts a
  Web Worker, loads the WASM there and runs every CPU operation in it - there
  is no main-thread compute and no fallback. `worker.js` is exported as
  `@numfast/core/worker`.
- The repository ships `numfast-native/ts/demo.html`, which demonstrates the
  raw pattern against the build tree. It is not in the npm tarball.

Until the packages are published, using them from a browser means vendoring the
built `dist/` and the `.wasm` yourself - unsupported and unversioned as a
public API.

---

## 4. Linux native

### **No artefact is published yet. Not supported as an install.**

- There is no release job, so nothing is published for you to install. CI does
  build and test the Linux tree (`ci.yml`, ubuntu jobs), but a CI build is not a
  published artefact.
- **A portable wheel is now buildable and is built with a real
  `auditwheel repair`**, not by renaming the linux-tagged one.
  `tools/build_manylinux_wheel.sh` is the whole recipe:

  ```bash
  docker run -d --name nfbuild quay.io/pypa/manylinux_2_28_x86_64 sleep infinity
  docker cp . nfbuild:/src
  docker exec -w /src nfbuild bash tools/build_manylinux_wheel.sh
  ```

  It produces `numfast-0.2.1-py3-none-manylinux_2_28_x86_64.whl`. Measured, in
  that image (AlmaLinux 8.10, glibc 2.28, Python 3.12.15, rustc 1.98.1):
  `auditwheel show` reports the file *"is consistent with the following
  platform tag: manylinux_2_28_x86_64"*, and the wheel carries
  `numfast/_native/libnumfast_native.so`, 47 `.rs`, `SHA256SUMS` 53/53 and
  `LICENSE` + `NOTICE` under `dist-info/licenses/`.

  **The build must run inside that image.** What makes the wheel portable is the
  build host's glibc: built on Ubuntu 24.04 (2.39) the same crate picks up
  symbols the image's libc lacks and `auditwheel` refuses to lower the tag. The
  image also carries no `rustc`, so the script installs the toolchain.

  A tracked `src/numfast/_native/numfast_native.dll` rides along in every
  `git archive HEAD`, and it is a Windows artefact. `setup.py:resolve_flavour`
  hard-fails it under a linux tag — verified, exit 1: *"numfast_native.dll is a
  .dll file but the build host is linux_x86_64"* — so the script stages the
  `.so` explicitly instead of relying on what the archive happened to carry.

- **The library is also buildable straight from the Corresponding Source** the
  wheel ships, with no Docker at all. `numfast-native/.cargo/config.toml` is
  scoped to `[target.x86_64-pc-windows-gnu]`, so a plain `cargo build --release`
  needs no `zig` and no other host-specific tool. Measured on Ubuntu 24.04
  x86-64 with rustc 1.98.1:

  ```bash
  cd "$(python -c 'import numfast,os;print(os.path.dirname(numfast.__file__))')/_corresp_src/numfast-native"
  cargo build --release          # -> target/release/libnumfast_native.so
  cp target/release/libnumfast_native.so ../../_native/numfast_native.so
  ```

  After that, `nf.native_info()` reports the library live and the native path is
  used. The crate has no third-party dependencies and no build script, which is
  why this is a single command.

**A tag is not a test.** Whether the Linux native path passes the suite is
measured separately, in [the table below](#what-was-verified-where), and is not
implied by the wheel existing.

---

## 5. Windows native

### **Supported. Nothing separate to install.**

The native library ships inside the Windows wheel. There is no separate
download, no installer and no build step:

```bash
pip install numfast     # on Windows x86-64 this is the wheel that carries it
```

### Requirements

- Windows **x86-64**.
- Python 3.11+. No Visual Studio, no Rust toolchain, nothing to compile.

### How to verify it works

```bash
python -c "import numfast as nf; print(nf.native_info())"
```

```
{'disabled': False, 'dll': '...\\numfast\\_native\\numfast_native.dll', 'dll_exists': True}
```

`dll_exists: True` is the whole check. Then:

```python
import numfast as nf
print(nf.to_numpy(nf.from_numpy([1, 2, 3]) * 2))   # [2 4 6]
print(nf.from_numpy([1.5, 2.5]).reduce("sum"))       # 4.0
```

### To disable or relocate it

| variable | effect |
|---|---|
| `NUMFAST_NATIVE_DISABLE=1` | force the NumPy CPU path, even with the library present |
| `NUMFAST_NATIVE_DLL=<path>` | load a specific binary instead of the packaged one |
| `NUMFAST_CACHE_DIR=<path>` | root of the NumFast-managed caches (default: `%LOCALAPPDATA%/numfast` on Windows, `$XDG_CACHE_HOME/numfast` or `~/.cache/numfast` elsewhere). The layout under that root is fixed and each cache owns its own directory: `import-guard/` (AST guard verdicts), `adaptive/` (local cost calibration), `cache/datasets/` (the managed dataset cache with its `.numfast-cache` marker). A legacy `NUMFAST_CACHE_DIR` directory that itself carries the `.numfast-cache` marker keeps being used as the dataset cache root. |

---

## What is verified, and what is not

The point of this section is that the claims above are bounded by what was
actually run.

| Claim | How it was checked |
|---|---|
| Windows wheel installs and imports | built from a `git archive HEAD` extraction into an empty directory, installed into a clean venv, imported |
| `native_info()` shape on Linux | the `py3-none-manylinux_2_28_x86_64` wheel installed on Ubuntu 24.04 / CPython 3.12 |
| The quick-start output above | the README example run verbatim in both wheel flavours |
| Corresponding Source rebuilds | `cargo build --release` in the wheel's own `_corresp_src/`, on Linux, no `zig` |
| npm tarball works | `npm pack`, installed into a clean project, `loadKernels()` + `ssspCsr()` run against the packed tarball |
| npm browser claim | `esbuild --bundle --platform=browser` against the installed tarball — **fails**, and is documented as unsupported above |
| Windows suite | installed-wheel run (0.3.0, wgpu 0.31.1): 1503 passed, 82 skipped, 0 failed. Measured before the final documentation edits; the checkout suite was re-run on the final tree (2165 passed, 6 skipped, 0 failed) |
| Linux suite, checkout, one process | WSL2 Ubuntu 24.04 / CPython 3.12.3, `.so` built from this tree, `wgpu` 0.33: **2144 passed, 27 skipped, 0 failed** (S17, final tree). Each file in its own process is no longer needed |
| Linux TEXT SIGSEGV | **not reproducible at 0.3.0**. Three full single-process runs were made in S17 and none crashed; the FIRST one (pre-fix snapshot) was red -- 70 failed, 47 errors, 2027 passed -- and only the final-tree run is clean (2144 passed, 27 skipped, 0 failed). S16 re-keyed the optional-ABI memos on the CDLL object; the old truncation (`0xffffffffbd5f16c0`, `text::text_length_scan`, 3/3) is recorded in `tests/fast/test_release_blockers.py` |
| Linux native wheel tag | `py3-none-linux_x86_64`, parsed by `packaging.utils.parse_wheel_filename` and read from the wheel's own `WHEEL`: `Root-Is-Purelib: true`, no `cp3xx` anywhere. The `.so` loads from the extracted wheel through `ctypes` |
| Linux native wheel installs | clean venv, `pip install` of the built wheel, `numfast.get_kernel()`, and real primitives: RNG (native == numpy fallback), `filter`/`map`/`reduce`, `cumsum`, `unique_inverse` against `np.unique(return_inverse=True)`, bit-identical numpy round-trip |
| Linux installed-wheel suite | the built wheel installed into a clean venv with `tests/` and `specs-rebuilt/` copied outside the repository: **488 passed, 20 skipped, 0 failed**; 21 source-tree-only modules named, not dropped |
| AGPL §6 on the Linux wheel | 47 `.rs` present (the crate now has 62), `SHA256SUMS` 53/53 OK against the shipped bytes, and `cargo build --release` in the installed `_corresp_src/` produces an 86-export `.so` on Linux (measured before the S3 rebuild; the wasm surface is now 215) |
| Linux wheel is reproducible from the sdist | a wheel built from the unpacked sdist has 214 entries and all 214 are byte-identical to the one built from the checkout |

**Not verified, and therefore not claimed anywhere:**

- **The full suite on Python 3.11 and 3.12 (Windows) / 3.11 and 3.14 (Linux).**
  `pyproject.toml` says `>=3.11`. The S17 matrix ran a real-compute smoke
  (filter, group, join, reduce, rolling, unique, pandas/Arrow round trips,
  all oracle-checked) on 3.11, 3.12 and 3.14 on Windows and on 3.12 on Linux,
  and the full suite on 3.14 (Windows) and 3.12 (Linux). Every other
  interpreter/platform pair is installed but not fully run.
- **macOS.** No macOS artefact is built or tested. pip falls back to the sdist,
  which builds the native library from source on the user's machine; nothing
  beyond that is known here.
- **Browsers beyond the Worker replay.** The NFIX conformance set is replayed
  in a real Chrome Worker on Windows and Linux (S17); other browsers are not
  tested.
- **A published Linux native wheel.** It builds and the single-process suite is
  green at 0.3.0, but S17 published nothing; publishing stays a manual step.

---

## Licence

**AGPL-3.0-only.** The wheel conveys `numfast_native.dll` — object code — so
AGPL-3.0 §6 is discharged by construction: the crate's `.rs` files, its
manifest, lockfile, cargo config and link shims travel inside the wheel under
`numfast/_corresp_src/`, with a `SHA256SUMS` over exactly those bytes. See
**[CORRESPONDING-SOURCE.md](../CORRESPONDING-SOURCE.md)**.

The npm package conveys the compiled `.wasm` and, as of this release, **not** the
Rust source. See the licence section of
[`numfast-native/ts/README.md`](../numfast-native/ts/README.md).

There is no "paid AGPL". See
**[COMMERCIAL-LICENCE.md](../COMMERCIAL-LICENCE.md)**.