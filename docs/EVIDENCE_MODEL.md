# Evidence model

What is known about a claim, and how it is known - one vocabulary for the
whole repository (adapted from Anthropic's Rattle project,
https://github.com/anthropics/rattle, `rattle/docs/THREAT_MODEL.md` and
`GUIDE.md`; the methodology, not the language).

## Levels (never upgraded for free)

| Level | Meaning | Does it prove? |
|---|---|---|
| example / regression | one recorded case pinned by a test | no |
| differential | compared against an independently implemented oracle | no, but strong |
| property | an invariant over generated inputs, with shrinking | no |
| fuzz | generated inputs, looking for crashes only | no |
| mutation | a deliberate break is caught by the tests | the tests' sensitivity |
| exhaustive | every input of a stated finite domain | yes, for that domain |
| formally proven | machine-checked proof under stated assumptions | yes, for the spec |

`SUPPORTED` is not a proof. A test is never called a proof, and a performance
number is never mixed with a correctness claim. No API in this repository is
formally verified; there is no proof assistant in the build.

## Evidence per selected API (S20 contracts)

| API | Evidence that exists | What is NOT proven |
|---|---|---|
| `tabular.group` | differential vs pandas (vectors), property (sum/count conservation, key set), 32-cell interaction matrix, negative control (a dropped group row is caught) | an implementation mutant at the IR seam was ineffective (M8 in `contracts/MUTATION_RECORD.md`), so no group implementation mutant is claimed; exact sum overflow beyond int64; parallel determinism beyond "same answer"; the GPU dense-hybrid path against the full contract |
| `tabular.sort` | differential vs pandas mergesort (32-cell matrix over NULL x ties x desc x multi-key x TEXT), property (permutation, monotonicity, idempotence, stability), negative controls for NULL order and stability | tie order across planner paths (explicitly not a contract); GPU multi-key/int64 |
| `series.rolling` | differential vs pandas (window x NULL pattern x length matrix), property (window=1 identity, constant input), mutation of the rolling IR constructor detected | float sum outside the documented dynamic range; stddev ddof choice is project-internal |
| `series.shift` | differential vs pandas, property through the shift/diff recipe, mutation (periods+1) detected | negative periods are refused, not supported |
| `numeric.reduce_sum` | differential vs `math.fsum`, property through the join/group identities, mutation (op changed) detected | float order is unspecified; `Series.reduce` NULL propagation is an open inconsistency |

All of this is example/differential/property/mutation level. None of it is
exhaustive or formally proven. The mutation runs are listed one by one, with
the cases each mutant was caught by, in `contracts/MUTATION_RECORD.md` (seven
IR mutants, two WASM backend mutants and the negative controls; one mutant was
initially missed and is now caught by an added vector; the classes that have
no mutant are named there too).

## Interaction / orthogonality matrices

| Area | Dimensions | Coverage | Status |
|---|---|---|---|
| sort | NULL x stable ties x desc x multi-key x TEXT | full 32-cell product | executed (`test_interaction_matrix.py`) |
| join | composite x duplicate build x duplicate probe x NULL keys | full 16-cell product vs a nested-loop oracle | executed |
| series | window {1,2,3,5} x NULL pattern {none,leading,trailing,middle,all} x length {0,1,2,4,8} | full product (100 cells) vs pandas | executed |
| memory | ownership x aliasing x read-only x slicing | the four documented cells of the zero-copy contract | executed |
| Browser | Worker x Transferable x concurrency x lifecycle | Worker: W3; Transferable input: not used (inputs are copied by design); concurrency: FIFO pinned by a test; lifecycle: residency release/GC/close pinned by a test | PARTIAL: Transferable inputs are a deliberate non-goal |
| GPU | initialization x device loss x buffer reuse x concurrency | initialization measured (`b4_gpu_cold.py`); device and pipeline objects are cached per process; buffer reuse is not separately measured; device loss and concurrency | device loss and concurrent use are NOT_VERIFIED - a lost device cannot be simulated here and the queue is single |

A counterexample found by a matrix is kept as a permanent regression test.
One was found: a multi-key sort does not consult later keys among rows whose
first key is NULL (they keep input order, matching `KNOWN_LIMITATIONS`
"NULL last, input order" but not pandas). It is pinned in the matrix test
and recorded as an ambiguity of `tabular.sort`.

## Large-input arithmetic audit

The risk class: JS numbers are float64 (exact below 2^53) while wasm32
pointers are i32; Python indices are arbitrary precision but numpy slices
clamp silently.

| Site | Arithmetic | Verdict |
|---|---|---|
| `numfast-native/ts/bridge.ts` `alloc` | offset + bytes, arena growth | **fixed**: `checkWasmBytes` refuses byte counts above the wasm32 address space (2^31-1) before an offset can wrap |
| `numfast-native/ts/kernels.ts` | element_count x item_size (`v*4`, `k*v*4`, `n*width*4`, ...) | **fixed**: every product goes through `wasmBytes(elements, itemSize)`; tested at the exact limit (`ts/test/limits.test.mjs`) |
| `ColumnarIO/_lib/csv_reader.py` `_bool_np` | `(bit + n + 7) // 8`, bit slice | safe: Python ints, and `np.frombuffer(count=...)` refuses a short buffer |
| `ColumnarIO/_lib/csv_reader.py` `_i32_np`, `_gather_lane` | `chunk.offset * itemsize` | safe: Python ints; numpy validates the offset/length against the buffer |
| `_NativeSink._flush` | `values[offset:offset+n] = ...` | safe: numpy raises on a shape mismatch and `finish()` refuses unless the total equals `row_count` |
| `adapters/columnar.py` `_series` | validity length vs values length | checked explicitly (`shape != (n,)` refuses) |
| Browser `w3_page.mjs` | `byteLength / 4` | checked by the TypedArray constructor (RangeError on non-integer length / misalignment) |
| Rust ABI (`numfast-native/src`) | `i32` offsets -> `usize`; element-count products; raw pointer + length | **boundary audited**: sign check before the audited `i32` casts, zero-length borrows never touch the pointer, element counts use `saturating_mul` and the geometry is refused (`nf_cost_intern`); helpers tested at the type limits (`numfast-native/tests/arithmetic_limits.rs`). The 213 exports are NOT each audited - see the verdict table below |

The helpers are the production path: `bridge.alloc` refuses before anything
else runs, and the `kernels.ts` products are the helper itself.

### Rust ABI arithmetic - explicit verdicts

| Site | Pattern | Verdict |
|---|---|---|
| `core/buffers.rs` `borrow`/`borrow_mut` | length -> `slice::from_raw_parts` | zero-length handled and tested (null + 0 never dereferenced); a non-zero length's validity is the caller contract - **TRUSTED FFI BOUNDARY** |
| `core/checks.rs` `offset_in_bounds` | `i32` -> `usize` | the sign is checked before the cast - **PROVEN**, tested at `i32::MIN`/`i32::MAX` |
| `core/checks.rs` `key_in_range` | `usize < usize` | no arithmetic - **PROVEN**, tested at the `usize` limits |
| `lib.rs` allocation products (`n.saturating_mul(width)`, `g.saturating_mul(k)`) | element count x width | saturation can only make a geometry check fail, never wrap to a small value - **CHECKED**, tested at `usize::MAX` via `nf_cost_intern` |
| `adjacency.rs` `indptr`/`query` -> `usize` | `u32` -> `usize` | every value is compared with `indices.len()` / the vertex count before it indexes - **CHECKED** |
| `adjacency.rs` gather `total` | sum of `u32` ranges | can wrap only for adversarial sizes on wasm32, and the subsequent `out[p]` is a bounds-checked slice index - **SAFE-RUST TRAP**, not out-of-bounds |
| `bounded_select.rs` `offs` -> `usize` | `i32` -> `usize` | validated monotone and `0..=n` before the cast - **CHECKED** |
| `groupby/hash_grouped.rs` `starts`/`toff` -> `usize` | `i32` -> `usize`, then subtraction | engine-produced offsets used under an internal monotonicity invariant - **NOT INDIVIDUALLY AUDITED** (trusted internal invariant; a violation traps in checked slicing, it is not proven here) |
| `series/*.rs` slice lengths (`n_stations * n_samples`, `mm * mm`, ...) | `usize` products from FFI params | no per-site saturation; the caller contract (Python `c_size_t`, TS `wasmBytes`) owns the sizes - **TRUSTED CALLER CONTRACT** |

No Rust library source changed for this audit: the limit tests are a new
integration test file, so the shipped DLL/SO/WASM stay the S18 artifacts.

## S26 AI-to-execution evidence (what is and is not shown)

| Claim | Evidence | What is NOT shown |
|---|---|---|
| the Task Specification is bounded and machine-checked | adversarial tests over size/depth/width/strings/operations/graph edges/params/oracle; duplicate keys, NaN, oversized input refused before parsing | that a bound is the right *product* bound for every deployment; the numbers are policy, documented in `security.LIMITS` |
| identity is bound, not assumed | mutation tests changing the source hash, path, profile id, schema id, plan id, dataset id, row count, contract registry -- and a swapped NFS file; each is a NAMED refusal before computation and before any output write | the NFS metadata is written by the same process that prepares the data: a compromised process could lie consistently; the chain is checkable, not signed |
| the backend is observed, not labelled | Node/WASM descriptor read from the executor (WebAssembly memory, ABI handshake, kernel dispatch trace) with a swapped-expectation negative control; Browser Worker run in Chromium/Edge with `is_worker` from the real `Worker` and the worker's own handshake | other browsers; that every kernel call is visible to the counter (only the `_fn` dispatch path is counted) |
| the encoding is what the file contains | per-field requested vs applied encodings read back from the written pages, plus the exact value/validity/dictionary round trip | that the writer's per-page heuristic is optimal -- it is a measurement, not a choice the plan commands |
| the Browser Worker path is real | W5: main thread -> Web Worker -> WASM, result checked by an independent pandas oracle, Evidence Report validated | that the browser path is production-hardened: one Chromium engine, one fixture |

The AI arms of the evaluation are **unconfirmed**: no real language model
ran, and their calls are not simulated. Only the offline conformance arm is
executed (54/54 tasks against the real library).

## Trusted boundaries (outside the proven part)

- **FFI / native DLL**: the Rust kernels are trusted to implement the ABI;
  the Python-Rust boundary is tested by handshake and parity tests, not
  proven.
- **GPU runtime**: wgpu-native, Vulkan/D3D12 drivers, and the WGSL compiler
  are third-party and trusted; the f32 accuracy gate is checked per kernel
  against a NumPy oracle, but the device's arithmetic is not proven.
- **Browser APIs**: Chrome's Worker, structured clone, transferables and
  WebGPU implementation are trusted; only their observable behaviour is
  tested.
- **Third-party libraries**: pandas/NumPy/pyarrow are trusted as oracles
  for I/O formats; where they disagree with a NumFast contract the contract
  is stated explicitly (e.g. NA tokens, strict literal grammar).
- **The oracles themselves**: an oracle that shares an algorithm with the
  engine would be circular. The oracles here are chosen to be different in
  algorithm (pandas hash groupby vs the engine's dense path; nested loops
  for joins; `math.fsum` for float sums).

## What this model does not claim

- It does not claim the contracts are complete: a contract can be too weak
  and still pass. The audit checks the examples, not the universe.
- It does not claim the vectors are exhaustive.
- It does not claim performance from correctness evidence, or the reverse.
