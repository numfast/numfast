// Copyright (c) 2026 NumFast
// SPDX-License-Identifier: AGPL-3.0-only
// TS bridge over the raw cdylib ABI of numfast-native (no wasm-bindgen).
// ESM-only, zero-copy TypedArray views (subarray, never slice).
// Runs in Node >=22.18 (native type-stripping) and browsers (via tsc build).
// Decision: raw ABI — wasm-bindgen rejected (zero deps, usize->i32 ABI stable).
//
// BUFFER PLACEMENT - a measured defect this file now avoids.
//
// Caller buffers live in the same linear memory as the wasm module, and the
// module's Rust allocator hands out memory for kernel-internal scratch
// (rolling deques, cost intern, sssp). An earlier revision placed caller
// buffers directly above the module's data, i.e. at the allocator's own
// `__heap_base`. Non-allocating kernels never noticed; an allocating kernel
// could receive a chunk the bridge had already written, corrupt the
// allocator's metadata and panic (measured: rolling min/max trapped on the
// second call once buffers crossed the heap top).
//
// So the arena is no longer raw memory: the bridge RESERVES its blocks FROM
// THE SAME ALLOCATOR (`nf_arena_reserve`), which therefore can never hand the
// same bytes to a kernel. Blocks are never freed or moved, so every offset
// the bridge returns stays valid for the lifetime of the instance; a query
// resets the bump pointer and reuses them.

export const GUARD = 0x1000;
export const CANARY = 0x9e3779b9;
const PAGE = 65536;
const INF = 0xffffffff;
/** Smallest arena block reserved from the wasm allocator. */
const GROWTH = 1 << 20;

/**
 * Largest byte count the wasm32 address space can hold.
 *
 * Offsets cross into the module as i32 parameters, so an offset above 2^31-1
 * would arrive negative. The check is at the allocation, the one place every
 * length arithmetic ends up.
 */
export const WASM_MAX_BYTES = 2 ** 31 - 1;

/** Byte count of `elements x itemSize`, refusing what wasm32 cannot address.
 *
 *  A JS number is a float64: the product is exact below 2^53 and silently
 *  wraps only when it is handed to wasm as i32. This helper is the single
 *  checked path for element_count x item_size arithmetic. */
export function wasmBytes(elements: number, itemSize: number,
                          what = "wasm buffer"): number {
  if (!Number.isSafeInteger(elements) || elements < 0) {
    throw new RangeError(
      `${what}: element count ${elements} is not a non-negative safe integer`);
  }
  const bytes = elements * itemSize;
  if (!Number.isSafeInteger(bytes) || bytes > WASM_MAX_BYTES) {
    throw new RangeError(
      `${what}: ${elements} x ${itemSize} = ${bytes} bytes exceeds the ` +
      `wasm32 address space (${WASM_MAX_BYTES}). Fix: process the input in ` +
      "batches.");
  }
  return bytes;
}

export function checkWasmBytes(bytes: number, what = "wasm buffer"): number {
  if (!Number.isSafeInteger(bytes) || bytes < 0) {
    throw new RangeError(
      `${what}: byte count ${bytes} is not a non-negative safe integer`);
  }
  if (bytes > WASM_MAX_BYTES) {
    throw new RangeError(
      `${what}: ${bytes} bytes exceed the wasm32 address space ` +
      `(${WASM_MAX_BYTES}); the offset would wrap when passed as an i32 ` +
      "pointer. Fix: process the input in batches.");
  }
  return bytes;
}

const alignUp = (off: number, a: number): number => (off + a - 1) & ~(a - 1);

export type WasmExports = WebAssembly.Exports & {
  memory: WebAssembly.Memory;
  /** S11 ABI handshake: the export-set generation of the artefact. */
  nf_abi_version: () => number;
  nf_arena_reserve: (bytes: number) => number;
  nf_sssp_csr: (indptr: number, np: number, indices: number, weights: number, e: number, source: number, dist: number) => number;
  nf_sssp_csr_pred: (indptr: number, np: number, indices: number, weights: number, e: number, source: number, dist: number, pred: number) => number;
  nf_sssp_batch: (indptr: number, np: number, indices: number, weights: number, e: number, sources: number, k: number, out: number, nthreads: number) => number;
  nf_cost_travel_batch: (dist: number, speed: number, k: number, n: number, out: number) => number;
  nf_cost_intern: (vecs: number, n: number, width: number, ids: number, uniq: number, total: number) => bigint;
  nf_rowwise_kway_time_argmin_gather: (tPtrs: number, dPtrs: number, k: number, n: number, tBest: number, dBest: number, mBest: number) => number;
  nf_adjacency_slice: (indptr: number, np: number, indices: number, e: number, query: number, k: number, begins: number, ends: number) => number;
  nf_adjacency_gather: (indices: number, e: number, begins: number, ends: number, k: number, out: number, total: number) => number;
  // elementwise map -- see series/map.rs for the op codes
  nf_map_i32: (a: number, b: number, n: number, op: number, out: number) => number;
  nf_map_scalar_i32: (a: number, n: number, s: number, op: number, out: number) => number;
  nf_map_fscalar_i32: (a: number, n: number, s: number, op: number, out: number) => number;
  nf_map_f32: (a: number, b: number, n: number, op: number, out: number) => number;
  nf_map_f32_divpow: (a: number, b: number, n: number, op: number, out: number) => number;
  nf_map_scalar_f32: (a: number, n: number, s: number, op: number, out: number) => number;
  nf_map_scalar_f32_divpow: (a: number, n: number, s: number, op: number, out: number) => number;
  nf_map_f64: (a: number, b: number, n: number, op: number, out: number) => number;
  nf_map_scalar_f64: (a: number, n: number, s: number, op: number, out: number) => number;
};

/** ABI generation this package requires (mirrors the Rust NF_ABI_VERSION). */
export const ABI_VERSION_REQUIRED = 1;

export async function loadBridge(wasmBytes: ArrayBuffer | Uint8Array): Promise<Bridge> {
  const bytes = wasmBytes instanceof Uint8Array ? wasmBytes : new Uint8Array(wasmBytes);
  const { instance } = await WebAssembly.instantiate(bytes, {});
  const ex = instance.exports as WasmExports;
  // ABI handshake, checked ONCE at load. A stale .wasm that still exports the
  // same names with old semantics cannot be caught by symbol probing; this
  // generation number can. It is never a silent fallback.
  const ver = (ex as unknown as Record<string, unknown>).nf_abi_version;
  if (typeof ver !== "function") {
    throw new Error(
      "bridge: the WASM artefact has no nf_abi_version export " +
      `(found=none, required=${ABI_VERSION_REQUIRED}). Fix: rebuild ` +
      "@numfast/kernels from the current Rust crate.");
  }
  const found = Number((ver as () => number)());
  if (found !== ABI_VERSION_REQUIRED) {
    throw new Error(
      `bridge: incompatible WASM ABI version (found=${found}, ` +
      `required=${ABI_VERSION_REQUIRED}). Fix: rebuild @numfast/kernels ` +
      "from the current Rust crate.");
  }
  return new Bridge(ex);
}

export class Bridge {
  readonly ex: WasmExports;
  /** First byte a caller buffer may occupy (after the guard in block 0). */
  readonly base: number;
  /** End of the module's own initialised data, measured not assumed. */
  readonly staticDataEnd: number;
  private _blocks: { start: number; end: number }[];
  private _block: number;
  private _cur: number;

  constructor(ex: WasmExports) {
    this.ex = ex;
    this.staticDataEnd = probeStaticDataEnd(ex.memory);
    this._blocks = [];
    this._block = 0;
    // The arena comes FROM THE WASM ALLOCATOR, never from the raw heap region:
    // an allocating kernel (rolling deques, cost intern, sssp) and the caller
    // buffers must never be handed the same bytes.
    const first = this._reserve(GUARD + GROWTH);
    this.base = first.start + GUARD;
    this._cur = this.base;
    this.fillGuard();
  }

  get mem(): WebAssembly.Memory { return this.ex.memory; }
  get u8(): Uint8Array { return new Uint8Array(this.mem.buffer); }
  /** The guard page immediately below the first caller buffer. */
  get guardBase(): number { return this._blocks[0]!.start; }

  private _reserve(minBytes: number): { start: number; end: number } {
    const bytes = Math.max(minBytes, GROWTH);
    const start = this.ex.nf_arena_reserve(bytes);
    if (!start) {
      throw new Error(
        "bridge: the wasm allocator refused an arena block. Fix: this build " +
        "must export nf_arena_reserve (nf_arena_reserve(bytes) -> offset).");
    }
    if (start < this.staticDataEnd) {
      throw new Error(
        `bridge: the allocator returned ${start}, below the module data end ` +
        `${this.staticDataEnd}`);
    }
    const block = { start, end: start + bytes };
    this._blocks.push(block);
    return block;
  }

  private fillGuard(): void {
    // The guard lives INSIDE our own reserved block, below the first buffer:
    // it must never touch allocator metadata.
    new Uint32Array(this.mem.buffer, this.guardBase, GUARD / 4).fill(CANARY);
  }

  assertGuard(): void {
    const g = new Uint32Array(this.mem.buffer, this.guardBase, GUARD / 4);
    for (let i = 0; i < g.length; i++) {
      if (g[i] !== CANARY) throw new Error("bridge: wasm stack drifted into buffers");
    }
  }

  ensure(need: number): Uint8Array {
    const have = this.mem.buffer.byteLength;
    if (need > have) this.mem.grow(Math.ceil((need - have) / PAGE));
    return new Uint8Array(this.mem.buffer);
  }

  alloc(bytes: number, align = 8): number {
    bytes = checkWasmBytes(bytes, "bridge.alloc");
    let off = alignUp(this._cur, align);
    if (off + bytes > this._blocks[this._block]!.end) {
      // An existing later block may still fit (reset reuses blocks), else
      // reserve a fresh one from the allocator. Offsets already handed out
      // stay valid: blocks are never freed or moved.
      let next = -1;
      for (let i = this._block + 1; i < this._blocks.length; i++) {
        const start = alignUp(this._blocks[i]!.start, align);
        if (start + bytes <= this._blocks[i]!.end) {
          next = i;
          break;
        }
      }
      if (next < 0) {
        this._reserve(bytes + align);
        next = this._blocks.length - 1;
      }
      this._block = next;
      off = alignUp(this._blocks[next]!.start, align);
    }
    this._cur = off + bytes;
    // Grow NOW, so the caller can never write past the end of memory: an
    // output buffer is allocated and then written by a kernel, with no
    // intermediate put() to ensure capacity. Growing here detaches existing
    // views, which is why every caller re-views after its last alloc.
    this.ensure(this._cur);
    return off;
  }

  reset(): void { this._block = 0; this._cur = this.base; }

  // Zero-copy views (subarray) — invalidated by grow; re-fetch via u8 after ensure.
  u32(off: number, n: number): Uint32Array { return new Uint32Array(this.mem.buffer, off, n); }
  i32(off: number, n: number): Int32Array { return new Int32Array(this.mem.buffer, off, n); }
  u16(off: number, n: number): Uint16Array { return new Uint16Array(this.mem.buffer, off, n); }
  f32(off: number, n: number): Float32Array { return new Float32Array(this.mem.buffer, off, n); }
  f64(off: number, n: number): Float64Array { return new Float64Array(this.mem.buffer, off, n); }
  u8v(off: number, n: number): Uint8Array { return new Uint8Array(this.mem.buffer, off, n); }
  /** int64 lane: exact bits, never through a JS number. 8-byte aligned. */
  i64(off: number, n: number): BigInt64Array { return new BigInt64Array(this.mem.buffer, off, n); }

  /**
   * Copy a typed array into wasm memory and return its offset.
   *
   * Any ArrayBufferView is accepted, including BigInt64Array: the copy goes
   * through the raw bytes, so int64 values cross exactly and never as a JS
   * number. The view is re-fetched AFTER `ensure`, because growing memory
   * detaches every existing TypedArray view.
   */
  put<T extends Uint32Array | Int32Array | Uint16Array | Float32Array
    | Float64Array | Uint8Array | BigInt64Array | BigUint64Array>(v: T): number {
    const off = this.alloc(v.byteLength, 8);
    this.ensure(off + v.byteLength);
    this.u8.set(new Uint8Array(v.buffer as ArrayBuffer, v.byteOffset, v.byteLength), off);
    return off;
  }

  /** Raw-offset call of `nf_cost_travel_batch`, returning the rc untranslated.
   *
   *  Kept for the two benchmark drivers (`qlookup.ts`, `demo.html`) that own
   *  their own layout and measure the kernel alone. It is deliberately NOT
   *  the library entry point: `kernels.costTravelBatch` validates, resolves
   *  the return code, and converts traps. Use that one. */
  costTravelInto(dOff: number, sOff: number, kOff: number, n: number, outOff: number): number {
    return this.ex.nf_cost_travel_batch(dOff, sOff, kOff, n, outOff);
  }
}

/**
 * End of the module's own initialised data, found by scanning the exported
 * memory of a freshly instantiated module.
 *
 * wasm-ld merges `.rodata` and `.data` into segments whose declaration in the
 * data section does NOT reveal the true extent (the shipped .wasm declares
 * 2 data segments ending at 0x10000B while its real initialised image runs to
 * 0x103203). The image itself is authoritative: everything the module did not
 * initialise is zero, and this build leaves nothing below its first page, so
 * the highest non-zero byte is the top of its data.
 *
 * A future build that pre-faults memory above its data would make this
 * over-estimate, which costs a few kilobytes and is safe. A build that
 * initialises nothing would make it return 0 and place buffers over live
 * data — so `Bridge.alloc` re-checks every offset against the result.
 */
export function probeStaticDataEnd(mem: WebAssembly.Memory): number {
  const u8 = new Uint8Array(mem.buffer);
  let hi = 0;
  for (let i = u8.length - 1; i >= 0; i--) {
    if (u8[i] !== 0) { hi = i + 1; break; }
  }
  return hi;
}