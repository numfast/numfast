---
name: numfast-tensor-gpu
description: WebGPU work in NumFast - TensorGPU resident tensors, custom WGSL kernels, cold-start cost and when the GPU is actually worth it.
license: AGPL-3.0-only
---

# Tensor and GPU work

Read `skills/numfast/SKILL.md` first. There is NO CPU fallback for a device
tensor: without a WebGPU adapter the call is an explicit error.

## Cost model (measured, S20 b4)

| stage | ms |
|---|---:|
| import wgpu | ~54 |
| request adapter | ~1600-1700 |
| request device | ~350-415 |
| compile one small pipeline | ~240-290 |
| first dispatch + readback | ~160-200 |
| warm dispatch + readback | ~2-3 |

The adapter/device bring-up (~1.9-2.1 s) dominates every one-shot. It is paid
once per process and cached (GPU driver `_adapter`, TensorGPU `_ctx`).
`numfast._lib.exec_plan.plan` can estimate whether it would amortize, but it
is a decision helper with no caller in the GPU dispatch path: asking for a
device tensor or running `nf.kernel` dispatches on the device regardless.
Check the estimate before asking; never quote the warm kernel time as
application speed.

## Writing a kernel

`nf.kernel(...)` takes WGSL source plus typed buffers, dispatches once and
downloads the result. Rules that matter:

- sized types: f32/i32/u32 only - unscaled f64 is rejected (MapF64);
- one dispatch is one grid: bake no N/K/M into the source when a uniform can
  carry them (the pipeline then serves any shape);
- pipelines are cached per (source, binding layout) inside the device, so
  repeating a kernel is cheap after the first compile;
- a workgroup size is a performance decision: measure it, do not assume;
- results are f32 unless the kernel writes integers - the f32 gate must be
  declared by the caller (the Wigner demo uses 2e-6) and checked against an
  independent NumPy oracle.

## Limits

The GPU driver serves a subset: dense groupby, filter/reduce partials,
bitonic sort (single int32/finite-f32 key, pow2 valid rows), elementwise
kernels. It refuses rather than falling back. `capabilities.describe(op)`
prints the current per-backend status; `KNOWN_LIMITATIONS.md` has the long
form.

## Browser

In a browser the runtime is the CPU Worker; `navigator.gpu` is a separate
device layer. Node has no `navigator.gpu` (v26): GPU work is Python-side or
browser-side, never assumed in Node.
