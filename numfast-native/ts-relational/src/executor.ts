// Copyright (c) 2026 NumFast
// SPDX-License-Identifier: AGPL-3.0-only
/**
 * The executable CPU/WASM slice of the relational driver.
 *
 * It orchestrates the Rust kernels through the `@numfast/kernels` bridge - it
 * implements no per-row compute of its own. Mixed-lane operands are promoted
 * in Rust (cast kernels) and cast back exactly like the CPU driver's NumPy
 * expressions; NULL/validity travel as sidecars, never as NaN.
 *
 * Ops with no wasm-executable kernel refuse loudly by name: a missing
 * capability is never a silent fallback, and a symbol being exported is not
 * accepted as proof.
 */
import type { Bridge, MapOpName } from "@numfast/kernels";

import type { ExecContext, Executor, GroupSpec } from "./chain.js";
import { RuntimeError, resultType } from "./chain.js";
import type { LogicalDType } from "./dtypes.js";
import { cmpCodePoint as _cmpCodePoint } from "./expr.js";
import type { IRNode } from "./ir.js";
import { Series, ValueError, type TypedData } from "./series.js";
import { Table } from "./table.js";

/** The subset of the kernels package this executor drives directly. */
export interface KernelApi {
  mapI32(bridge: Bridge, a: Int32Array, b: Int32Array, op: MapOpName): Int32Array;
  mapScalarI32(bridge: Bridge, a: Int32Array, s: number, op: MapOpName): Int32Array;
}

export type OutputSpec =
  Record<string, { node: string; dtype: LogicalDType | null }>;

/** Options of the equi-join (Python `nf.join(..., how=)`). */
export interface JoinOptions {
  how?: "inner" | "left" | "right" | "outer" | "semi" | "anti";
  name?: string;
}

/** Join outputs: fresh, owned Series (Python returns the same dict shape). */
export interface JoinResult {
  keys: Series | Series[];
  left: Series;
  right?: Series;
  valid?: Series;
  backend: string;
  ms: number;
}

/** Lookup outputs; `k` is the distinct valid build count. */
export interface LookupResult {
  positions: Series;
  hit: Series;
  k: number;
}

/**
 * Unique outputs (Python `nf.unique`): `uniq` ascending in the input dtype,
 * `inv` int64 codes (-1 for invalid rows), `ng` distinct valid count.
 */
export interface UniqueResult {
  uniq: Series;
  inv: Series;
  ng: number;
}

const _MAP_OP: Record<string, MapOpName> = {
  add: "add", sub: "sub", mul: "mul", div: "div", pow: "pow",
  floor_div: "floorDiv", mod: "mod",
};

//: IR map fn codes (series/map.rs): the same codes on every lane.
const _MAP_CODE: Record<string, number> = {
  add: 0, sub: 1, mul: 2, div: 3, pow: 4, floor_div: 5, mod: 6,
};

//: Comparison op codes, the IR order `==, !=, <, <=, >, >=`.
const _CMP_OP: Record<string, number> = {
  "==": 0, "!=": 1, "<": 2, "<=": 3, ">": 4, ">=": 5,
};

//: The join kinds (S14-B4; Python JOIN_HOWS is the same list).
const _JOIN_HOWS = new Set(
  ["inner", "left", "right", "outer", "semi", "anti"]);

//: Key lanes a join accepts (text joins text, the rest share one lane).
const _JOIN_KEY_LANES = new Set<LogicalDType>(
  ["int32", "int64", "bool", "text", "timestamp"]);

//: Reduce op codes for min/max (`series/relational.rs` R_MIN/R_MAX).
const _MM_OP: Record<string, number> = { min: 1, max: 2 };

interface Buf {
  data: TypedData;
  validity: Uint8Array | null;
  dtype: LogicalDType;
  dictionary: readonly string[] | null;
}

const _NUMERIC = new Set<LogicalDType>(
  ["int32", "int64", "float32", "float64"]);

/** wasm ABI lane tag of a logical dtype (text values are dictionary codes). */
function _lane(d: LogicalDType): "i32" | "i64" | "f32" | "f64" | "u8" {
  switch (d) {
    case "int32": return "i32";
    case "int64": return "i64";
    case "float32": return "f32";
    case "float64": return "f64";
    case "bool": return "u8";
    case "text": return "i32"; // dictionary codes
    case "timestamp": return "i64"; // int64 microseconds
  }
}

/** Value width in bytes of a logical dtype (text: int32 codes). */
function _width(d: LogicalDType): number {
  switch (d) {
    case "int32":
    case "float32":
    case "text": return 4;
    case "int64":
    case "float64":
    case "timestamp": return 8;
    case "bool": return 1;
  }
}

const _SCAN_OK = new Set<LogicalDType>(["int32", "float32", "float64"]);

export class WasmExecutor implements Executor {
  private readonly _bridge: Bridge;
  private readonly _kernels: KernelApi;
  private _kernelCalls = 0;
  private readonly _kernelNames = new Set<string>();

  constructor(bridge: Bridge, kernels: KernelApi) {
    this._bridge = bridge;
    this._kernels = kernels;
  }

  /** What this executor really is, read from the loaded instance.
   *
   *  Not a label: the backend is "wasm" only when the bridge holds a real
   *  WebAssembly.Memory and the ABI handshake answers; the runtime is the
   *  global scope this code is executing in; the dispatch trace counts the
   *  kernel functions actually resolved and called.
   */
  describe(): Record<string, unknown> {
    const ex = this._bridge.ex as unknown as Record<string, unknown>;
    const funcs = Object.keys(ex).filter((n) => typeof ex[n] === "function");
    const mem = ex.memory as unknown;
    const isWasm = typeof WebAssembly !== "undefined" &&
      mem instanceof WebAssembly.Memory;
    const abi = typeof ex.nf_abi_version === "function"
      ? Number((ex.nf_abi_version as () => number)()) : null;
    const g = globalThis as { WorkerGlobalScope?: unknown; window?: unknown;
                              process?: unknown };
    const runtime = typeof g.WorkerGlobalScope !== "undefined"
      ? "browser-worker" : typeof g.window !== "undefined" ? "browser-main"
        : typeof g.process !== "undefined" ? "node" : "unknown";
    return {
      backend: (isWasm && abi !== null) ? "wasm" : "unknown",
      executor: "WasmExecutor",
      runtime,
      is_worker: typeof g.WorkerGlobalScope !== "undefined",
      wasm: {
        abi_version: abi,
        function_exports: funcs.length,
        memory_bytes: isWasm
          ? (mem as WebAssembly.Memory).buffer.byteLength : null,
        memory_is_webassembly: isWasm,
      },
      dispatch: {
        kernel_calls: this._kernelCalls,
        distinct_kernels: this._kernelNames.size,
        trace: [...this._kernelNames].sort(),
      },
    };
  }

  // ------------------------------------------------------- memory helpers

  /** Contract dtype of a rolling aggregate (WINDOW_CONTRACT section 4). */
  private _rollingOutDtype(src: LogicalDType, agg: string): LogicalDType {
    if (agg === "mean" || agg === "stddev") return "float64";
    if (agg === "sum") {
      return src === "int32" || src === "int64" ? "int64" : src;
    }
    return src; // min / max keep the source lane
  }

  private _fn(name: string): (...args: unknown[]) => unknown {
    const fn = (this._bridge.ex as unknown as Record<string, unknown>)[name];
    if (typeof fn !== "function") {
      throw new RuntimeError(
        `WASM executor: kernel '${name}' is not exported by this WASM build. ` +
        "Fix: rebuild @numfast/kernels from the current Rust crate.");
    }
    this._kernelCalls += 1;
    this._kernelNames.add(name);
    return fn as (...args: unknown[]) => unknown;
  }

  private _num(name: string, ...args: unknown[]): number {
    return Number((this._fn(name)(...args) as number | bigint));
  }

  private _putData(b: Buf): number {
    return this._bridge.put(b.data as Int32Array);
  }

  private _validityOf(b: Buf): Uint8Array {
    return b.validity ?? new Uint8Array(b.data.length).fill(1);
  }

  private _putValidity(b: Buf): number {
    return this._bridge.put(this._validityOf(b));
  }

  private _view(d: LogicalDType, off: number, n: number): TypedData {
    switch (_lane(d)) {
      case "i32": return this._bridge.i32(off, n);
      case "i64": return this._bridge.i64(off, n);
      case "f32": return this._bridge.f32(off, n);
      case "f64": return this._bridge.f64(off, n);
      case "u8": return this._bridge.u8v(off, n);
    }
  }

  private _take(d: LogicalDType, off: number, n: number): TypedData {
    return this._view(d, off, n).slice() as TypedData;
  }

  /**
   * A validity sidecar as a value: null when every row is valid, exactly like
   * the CPU driver, which leaves no sidecar in that case. The scan is a Rust
   * kernel, never a JS loop.
   */
  private _validityOrNull(off: number, n: number): Uint8Array | null {
    if (n === 0) return null;
    if (this._num("nf_all_valid", off, n) !== 0) return null;
    return this._bridge.u8v(off, n).slice();
  }

  /** AND of two validity sidecars (CPU `_valid_mask`), null when both absent. */
  private _andValidity(a: Buf, b: Buf): Uint8Array | null {
    if (a.validity === null && b.validity === null) return null;
    if (a.validity === null) return b.validity!.slice();
    if (b.validity === null) return a.validity.slice();
    const n = a.data.length;
    const ap = this._bridge.put(a.validity);
    const bp = this._bridge.put(b.validity);
    const o = this._bridge.alloc(n, 8);
    if (this._num("nf_mask_and", ap, bp, n, o) !== 0) {
      throw new RuntimeError("WASM executor: validity combine failed");
    }
    return this._bridge.u8v(o, n).slice();
  }

  /** NumPy `astype` between value lanes, in Rust (never a TS row loop). */
  private _cast(b: Buf, to: LogicalDType): Buf {
    if (b.dtype === to) return b;
    if (b.dtype === "text" || to === "text") {
      throw new RuntimeError(
        "WASM executor: cannot cast text (dictionary codes are ranks, not values)");
    }
    const n = b.data.length;
    const p = this._putData(b);
    const o = this._bridge.alloc(n * _width(to), 8);
    const rc = this._num(`nf_cast_${_lane(b.dtype)}_${_lane(to)}`, p, n, o);
    if (rc !== 0) {
      throw new RuntimeError(`WASM executor: cast ${b.dtype}->${to} rc=${rc}`);
    }
    return {
      data: this._take(to, o, n),
      validity: b.validity?.slice() ?? null,
      dtype: to,
      dictionary: null,
    };
  }

  /** A 1-row buffer of `d` read from wasm memory. */
  private _scalarBuf(d: LogicalDType, off: number, validity: Uint8Array | null = null): Buf {
    return { data: this._take(d, off, 1), validity, dtype: d, dictionary: null };
  }

  // ------------------------------------------------------------- execution

  async execute(nodes: IRNode[],
                outputs: OutputSpec,
                context: ExecContext = {}): Promise<Record<string, Series>> {
    const bufs = new Map<string, Buf>();
    this._bridge.reset();
    for (const nd of nodes) {
      switch (nd.op) {
        case "series": {
          const validity = (nd.params.validity as Uint8Array | undefined) ?? null;
          // A timestamp is an int64 lane inside the executor; only the
          // boundary label (output spec) says timestamp (S14 Block 3).
          const declared = nd.params.dtype as LogicalDType;
          bufs.set(nd.out, {
            data: nd.params.values as TypedData,
            validity,
            dtype: declared === "timestamp" ? "int64" : declared,
            dictionary: context.dictionaries?.get(nd.out) ?? null,
          });
          break;
        }
        case "map": {
          const a = this._get(bufs, nd, nd.inputs[0]);
          const b = nd.inputs.length === 2 ? this._get(bufs, nd, nd.inputs[1]) : null;
          const fn = nd.params.fn as string;
          const out = b !== null
            ? this._mapArray(a, b, fn)
            : this._mapScalar(a, nd.params.value, fn);
          bufs.set(nd.out, out);
          break;
        }
        case "cast": {
          const a = this._get(bufs, nd, nd.inputs[0]);
          bufs.set(nd.out, this._cast(a, nd.params.dtype as LogicalDType));
          break;
        }
        case "compare": {
          const a = this._get(bufs, nd, nd.inputs[0]);
          const right = nd.inputs.length === 2
            ? this._get(bufs, nd, nd.inputs[1]) : null;
          const op = _CMP_OP[nd.params.op as string];
          const out = right !== null
            ? this._compareArray(a, right, op)
            : this._compareScalar(a, nd.params.value, op, nd.params.op as string);
          bufs.set(nd.out, out);
          break;
        }
        case "mask": {
          const a = this._get(bufs, nd, nd.inputs[0]);
          const b = nd.inputs.length === 2 ? this._get(bufs, nd, nd.inputs[1]) : null;
          bufs.set(nd.out, this._mask(a, b, nd.params.op as string));
          break;
        }
        case "where": {
          const m = this._get(bufs, nd, nd.inputs[0]);
          const t = this._get(bufs, nd, nd.inputs[1]);
          const f = this._get(bufs, nd, nd.inputs[2]);
          bufs.set(nd.out, this._where(m, t, f));
          break;
        }
        case "gather": {
          const a = this._get(bufs, nd, nd.inputs[0]);
          const idx = this._get(bufs, nd, nd.inputs[1]);
          bufs.set(nd.out, this._gather(a, idx));
          break;
        }
        case "filter": {
          const a = this._get(bufs, nd, nd.inputs[0]);
          const m = this._get(bufs, nd, nd.inputs[1]);
          bufs.set(nd.out, this._filter(a, m));
          break;
        }
        case "sort": {
          bufs.set(nd.out, this._sort(nd, bufs));
          break;
        }
        case "slice": {
          const a = this._get(bufs, nd, nd.inputs[0]);
          const n = a.data.length;
          const off = Math.min(nd.params.offset as number, n);
          const end = nd.params.limit === null ? n
            : Math.min(n, off + (nd.params.limit as number));
          // metadata glue (design G, L5): a copy, no compute loop
          bufs.set(nd.out, {
            data: a.data.slice(off, end) as TypedData,
            validity: a.validity === null ? null : a.validity.slice(off, end),
            dtype: a.dtype,
            dictionary: a.dictionary,
          });
          break;
        }
        case "rolling_agg": {
          const a = this._get(bufs, nd, nd.inputs[0]);
          const w = nd.params.window as number;
          const mp = nd.params.min_periods as number;
          if (!Number.isInteger(w) || w < 1 || !Number.isInteger(mp)
              || mp < 1 || mp > w) {
            throw new RuntimeError(
              `WASM executor: rolling needs 1 <= min_periods <= window, ` +
              `got window=${w} min_periods=${mp}`);
          }
          if (nd.params.partition === true) {
            const part = this._get(bufs, nd, nd.inputs[1]);
            bufs.set(nd.out, this._partitioned(a, part,
              (s) => this._rollingCore(s, nd.params.agg as number, w, mp)));
          } else {
            bufs.set(nd.out, this._rollingCore(a, nd.params.agg as number, w, mp));
          }
          break;
        }
        case "expanding_agg": {
          const a = this._get(bufs, nd, nd.inputs[0]);
          const mp = nd.params.min_periods as number;
          if (!Number.isInteger(mp) || mp < 1) {
            throw new RuntimeError(
              `WASM executor: expanding needs min_periods >= 1, got ${mp}`);
          }
          const n = a.data.length;
          if (nd.params.partition === true) {
            const part = this._get(bufs, nd, nd.inputs[1]);
            bufs.set(nd.out, this._partitioned(a, part,
              (s, len) => this._rollingCore(s, nd.params.agg as number,
                                            Math.max(len, mp), mp)));
          } else {
            bufs.set(nd.out, this._rollingCore(a, nd.params.agg as number,
                                              Math.max(n, mp), mp));
          }
          break;
        }
        case "ewm_agg": {
          const a = this._get(bufs, nd, nd.inputs[0]);
          bufs.set(nd.out, this._ewm(a, nd.params.alpha as number,
            nd.params.adjust !== false, nd.params.min_periods as number));
          break;
        }
        case "cumsum":
        case "shift": {
          const a = this._get(bufs, nd, nd.inputs[0]);
          bufs.set(nd.out, nd.op === "cumsum"
            ? this._cumsum(a)
            : this._shift(a, nd.params.periods as number));
          break;
        }
        case "reduce": {
          const a = this._get(bufs, nd, nd.inputs[0]);
          bufs.set(nd.out, this._reduce(
            a, nd.params.op as string, nd.params.skipna === true,
            (nd.params.ddof as number) ?? 0));
          break;
        }
        case "text_decode": {
          // Codes + dictionary in the current row space: a passthrough in
          // this runtime (the dict-code path). The dictionary travels with
          // the codes through every row-space op; the param is the bind-time
          // snapshot of the same dictionary and is only a fallback.
          const a = this._get(bufs, nd, nd.inputs[0]);
          const dict = a.dictionary
            ?? (nd.params.dictionary as readonly string[] | undefined) ?? null;
          bufs.set(nd.out, {
            data: a.data, validity: a.validity, dtype: "text",
            dictionary: dict === null ? null : [...dict],
          });
          break;
        }
        case "text_length":
        case "text_contains":
        case "text_startswith":
        case "text_endswith":
        case "text_equals": {
          bufs.set(nd.out, this._textExpr(nd, bufs));
          break;
        }
        case "unique_inverse": {
          const a = this._get(bufs, nd, nd.inputs[0]);
          const r = this._uniqueInverse(a);
          bufs.set(nd.out, r.uniq);
          bufs.set(nd.out + "#inv", {
            data: r.inv, validity: null, dtype: "int64", dictionary: null,
          });
          bufs.set(nd.out + "#ng", {
            data: BigInt64Array.of(BigInt(r.ng)), validity: null,
            dtype: "int64", dictionary: null,
          });
          break;
        }
        case "is_null": {
          const a = this._get(bufs, nd, nd.inputs[0]);
          bufs.set(nd.out, this._isNull(a));
          break;
        }
        case "datetime_extract": {
          const a = this._get(bufs, nd, nd.inputs[0]);
          bufs.set(nd.out, this._datetimeExtract(
            a, nd.params.component as string));
          break;
        }
        case "isin": {
          bufs.set(nd.out, this._isin(nd, bufs));
          break;
        }
        default:
          throw new RuntimeError(
            `WASM executor: op '${nd.op}' has no wasm-executable kernel in ` +
            "this slice. Fix: it stays out of the capability matrix until " +
            "its Rust kernel is added and executed in wasm32.");
      }
    }
    const out: Record<string, Series> = {};
    for (const [col, spec] of Object.entries(outputs)) {
      const b = bufs.get(spec.node);
      if (b === undefined) {
        throw new RuntimeError(`WASM executor: no buffer for column '${col}'`);
      }
      const dtype = spec.dtype ?? b.dtype;
      out[col] = new Series(col, dtype, b.data, {
        validity: b.validity,
        dictionary: dtype === "text" ? b.dictionary : null,
      });
    }
    return out;
  }

  // ------------------------------------------------------------------- map

  private _mapArray(a: Buf, b: Buf, fn: string): Buf {
    if (a.dtype === "text" || b.dtype === "text") {
      throw new RuntimeError(
        "WASM executor: map over TEXT is refused (a text column is a " +
        "dictionary code vector; measure it first, e.g. with a numeric column)");
    }
    if (fn === "pow") {
      throw new RuntimeError(
        "WASM executor: map pow with an array exponent is not supported " +
        "(spec 01: '**' is scalar-exp only)");
    }
    const n = a.data.length;
    const op = _MAP_CODE[fn];
    const validity = this._andValidity(a, b);
    let p = resultType(a.dtype, b.dtype);
    if (p === "bool") p = "int32"; // both bool: compute 0/1, cast back below

    const compute = (lane: LogicalDType): Buf => {
      const aa = this._cast(a, lane);
      const bb = this._cast(b, lane);
      const ap = this._putData(aa);
      const bp = this._putData(bb);
      const o = this._bridge.alloc(n * _width(lane), 8);
      let outDtype: LogicalDType = lane;
      let rc: number;
      if (lane === "float32" && (fn === "div" || fn === "pow")) {
        rc = this._num("nf_map_f32_divpow", ap, bp, n, op, o);
        outDtype = "float64";
      } else {
        rc = this._num(`nf_map_${_lane(lane)}`, ap, bp, n, op, o);
      }
      if (rc !== 0) throw new RuntimeError(`WASM executor: map returned rc=${rc}`);
      return {
        data: this._take(outDtype, o, n), validity: validity?.slice() ?? null,
        dtype: outDtype, dictionary: null,
      };
    };

    let r: Buf;
    if (fn === "div" || fn === "pow") {
      if (a.dtype === "float32" || a.dtype === "float64" || a.dtype === "bool") {
        return compute("float64");
      }
      // Integer source: the CPU driver rounds the quotient back to the
      // source lane (`np.rint(...).astype(a.dtype)`).
      if (p === "int32" || p === "int64") {
        return this._cast(compute(p), a.dtype);
      }
      return this._rintCast(compute("float64"), a.dtype);
    }
    r = compute(p);
    if (fn === "add" || fn === "sub" || fn === "mul") {
      return this._cast(r, a.dtype);
    }
    return r;
  }

  /** `np.rint` then `astype`: the CPU driver's float-map-to-int-lane step. */
  private _rintCast(q: Buf, to: LogicalDType): Buf {
    const n = q.data.length;
    const qp = this._putData(q);
    const o = this._bridge.alloc(n * 8, 8);
    const rc = this._num("nf_round_f64", qp, n, o);
    if (rc !== 0) throw new RuntimeError(`WASM executor: rint returned rc=${rc}`);
    return this._cast({
      data: this._take("float64", o, n),
      validity: q.validity,
      dtype: "float64",
      dictionary: null,
    }, to);
  }

  private _mapScalar(a: Buf, value: unknown, fn: string): Buf {
    if (a.dtype === "text") {
      throw new RuntimeError(
        "WASM executor: map over TEXT is refused (dictionary codes are ranks)");
    }
    const n = a.data.length;
    const op = _MAP_CODE[fn];
    const validity = a.validity?.slice() ?? null;
    const isBig = typeof value === "bigint";
    const num = typeof value === "number" ? value
      : isBig ? Number(value) : (value ? 1 : 0);
    const intScalar = isBig || typeof value === "boolean"
      || (typeof value === "number" && Number.isInteger(value));

    if (a.dtype === "bool") {
      if (fn === "div" || fn === "pow") {
        // CPU: bool is not an integer subtype, so div/pow keep the f64 result.
        return this._mapScalarAt(this._cast(a, "float64"), num, op, "float64", false);
      }
      // add/sub/mul are cast back to bool; floor_div/mod keep the promoted
      // lane (the CPU driver only casts for add/sub/mul).
      const back = fn !== "floor_div" && fn !== "mod";
      if (intScalar) {
        const r = this._mapScalarAt(
          this._cast(a, "int32"), Math.trunc(num), op, "int32", true);
        return back ? this._cast(r, "bool") : r;
      }
      const r = this._mapScalarAt(
        this._cast(a, "float64"), num, op, "float64", false);
      return back ? this._cast(r, "bool") : r;
    }
    if (a.dtype === "int32" || a.dtype === "int64") {
      if (isBig) {
        const r = this._mapScalarAt(
          this._cast(a, "int64"), value as bigint, op, "int64", true);
        return fn === "floor_div" || fn === "mod" ? r : this._cast(r, a.dtype);
      }
      if (intScalar && a.dtype === "int32"
          && (num < -2147483648 || num > 2147483647)) {
        // NumPy promotes such a scalar to int64; the CPU driver casts the
        // result back to int32 for add/sub/mul/div/pow (not floor/mod).
        const r = this._mapScalarAt(
          this._cast(a, "int64"), BigInt(Math.trunc(num)), op, "int64", true);
        return fn === "floor_div" || fn === "mod" ? r : this._cast(r, a.dtype);
      }
      if (intScalar && a.dtype === "int64" && !Number.isSafeInteger(num)) {
        throw new RuntimeError(
          `WASM executor: int64 map scalar ${num} is not a safe integer. ` +
          "Fix: pass a bigint.");
      }
      if (!intScalar && (fn === "floor_div" || fn === "mod")) {
        return this._mapScalarAt(this._cast(a, "float64"), num, op, "float64", false);
      }
      return this._mapScalarAt(a, intScalar ? Math.trunc(num) : num, op,
                               a.dtype, intScalar);
    }
    if (a.dtype === "float32") {
      if (fn === "div" || fn === "pow") {
        return this._mapScalarAt(a, num, op, "float64", false);
      }
      return this._mapScalarAt(a, num, op, "float32", false);
    }
    // float64
    return this._mapScalarAt(a, num, op, "float64", false);
  }

  /**
   * One scalar-map kernel at `lane`. `s` is a number for every lane except
   * int64, which takes a bigint. `intScalar` selects the integer-scalar kernel
   * (NumPy value-based casting keeps an int scalar in the array lane).
   */
  private _mapScalarAt(a: Buf, s: number | bigint, op: number,
                       lane: LogicalDType, intScalar: boolean): Buf {
    const n = a.data.length;
    const validity = a.validity?.slice() ?? null;
    if (lane === "int32" && intScalar) {
      const data = this._kernels.mapScalarI32(
        this._bridge, a.data as Int32Array, s as number, _MAP_OP[this._opName(op)]);
      return { data, validity, dtype: "int32", dictionary: null };
    }
    const ap = this._putData(a);
    const o = this._bridge.alloc(n * _width(lane), 8);
    let rc: number;
    switch (_lane(lane)) {
      case "i32":
        rc = this._num("nf_map_fscalar_i32", ap, n, s as number, op, o);
        break;
      case "i64":
        rc = intScalar
          ? this._num("nf_map_scalar_i64", ap, n,
                      typeof s === "bigint" ? s : BigInt(s as number), op, o)
          : this._num("nf_map_fscalar_i64", ap, n, s as number, op, o);
        break;
      case "f32":
        rc = op === 3 || op === 4
          ? this._num("nf_map_scalar_f32_divpow", ap, n, s as number, op, o)
          : this._num("nf_map_scalar_f32", ap, n, s as number, op, o);
        break;
      default:
        rc = this._num("nf_map_scalar_f64", ap, n, s as number, op, o);
    }
    if (rc !== 0) throw new RuntimeError(`WASM executor: map scalar rc=${rc}`);
    return { data: this._take(lane, o, n), validity, dtype: lane, dictionary: null };
  }

  private _opName(op: number): MapOpName {
    return (Object.keys(_MAP_CODE) as string[]).find((k) => _MAP_CODE[k] === op) as MapOpName;
  }

  // --------------------------------------------------------------- compare

  private _compareArray(a: Buf, b: Buf, op: number): Buf {
    if (a.dtype === "text" || b.dtype === "text") {
      throw new RuntimeError(
        "WASM executor: text-to-text comparison is refused (no collation; " +
        "the CPU driver has no text-to-text compare node either)");
    }
    const p = resultType(a.dtype, b.dtype);
    const aa = this._cast(a, p);
    const bb = this._cast(b, p);
    const n = a.data.length;
    const ap = this._putData(aa), bp = this._putData(bb);
    const vap = this._putValidity(aa), vbp = this._putValidity(bb);
    const o = this._bridge.alloc(n, 8), ov = this._bridge.alloc(n, 8);
    const rc = this._num(`nf_compare_${_lane(p)}`,
                         ap, bp, vap, vbp, n, op, o, ov);
    if (rc !== 0) throw new RuntimeError(`WASM executor: compare rc=${rc}`);
    return {
      data: this._bridge.u8v(o, n).slice(),
      validity: this._validityOrNull(ov, n),
      dtype: "bool", dictionary: null,
    };
  }

  private _compareScalar(a: Buf, value: unknown, op: number, opName: string): Buf {
    if (a.dtype === "text") {
      if (typeof value !== "string") {
        throw new RuntimeError(
          `WASM executor: text comparison needs a string scalar, got ${typeof value}`);
      }
      if (opName !== "==" && opName !== "!=") {
        throw new RuntimeError(
          `WASM executor: '${opName}' on TEXT has no lowering: ordering on ` +
          "text needs a collation the engine does not define (dictionary " +
          "codes are ranks, not values)");
      }
      const dict = a.dictionary;
      if (dict === null) {
        throw new RuntimeError(
          "WASM executor: text comparison needs the column dictionary, " +
          "which was not passed to the executor");
      }
      const n = a.data.length;
      const code = dict.indexOf(value);
      if (code < 0) {
        // No row can hold the value: == is all-false, != all-true; NULL rows
        // stay UNKNOWN through the validity sidecar.
        return {
          data: new Uint8Array(n).fill(opName === "!=" ? 1 : 0),
          validity: a.validity?.slice() ?? null,
          dtype: "bool", dictionary: null,
        };
      }
      // text values ARE int32 dictionary codes; compare them as such
      const asI32: Buf = {
        data: a.data, validity: a.validity, dtype: "int32",
        dictionary: a.dictionary,
      };
      return this._compareScalarLane(asI32, code, op, "int32");
    }
    if (a.dtype === "bool" && typeof value === "boolean") {
      return this._compareScalarLane(a, value ? 1 : 0, op, "bool");
    }
    let p: LogicalDType;
    let s: number | bigint;
    if (typeof value === "bigint") {
      p = resultType(a.dtype, "int64");
      s = value;
    } else if (typeof value === "boolean") {
      p = a.dtype; // bool is a weak scalar against a numeric column
      s = value ? 1 : 0;
    } else if (typeof value === "number") {
      if (Number.isInteger(value)) {
        if ((a.dtype === "int32" || a.dtype === "bool")
            && (value < -2147483648 || value > 2147483647)) {
          // NumPy promotes an out-of-range scalar to int64; wasm i32 would
          // silently wrap it instead.
          if (!Number.isSafeInteger(value)) {
            throw new RuntimeError(
              `WASM executor: compare scalar ${value} is not a safe integer. ` +
              "Fix: pass a bigint.");
          }
          p = "int64";
        } else {
          p = a.dtype === "bool" ? "int32"
            : _NUMERIC.has(a.dtype) ? a.dtype : "int32";
        }
        s = value;
      } else {
        p = "float64";
        s = value;
      }
    } else {
      throw new RuntimeError(
        `WASM executor: unsupported compare scalar ${String(value)}`);
    }
    if (p === "int64" && typeof s === "number") {
      if (!Number.isSafeInteger(s)) {
        throw new RuntimeError(
          `WASM executor: int64 compare scalar ${s} is not a safe integer. ` +
          "Fix: pass a bigint.");
      }
    }
    return this._compareScalarLane(a, s, op, p);
  }

  private _compareScalarLane(a: Buf, s: number | bigint, op: number,
                             lane: LogicalDType): Buf {
    const aa = this._cast(a, lane);
    const n = aa.data.length;
    const ap = this._putData(aa);
    const vap = this._putValidity(aa);
    const o = this._bridge.alloc(n, 8), ov = this._bridge.alloc(n, 8);
    // The scalar must arrive as the kernel's wasm type: i64 takes a bigint,
    // every other lane a number (wasm would reject/coerce a bigint).
    let sv: number | bigint = s;
    switch (_lane(lane)) {
      case "i64":
        sv = typeof sv === "bigint" ? sv : BigInt(sv);
        break;
      case "f32":
      case "f64":
        sv = typeof sv === "bigint" ? Number(sv) : sv;
        break;
      default:
        sv = Number(sv);
    }
    const rc = this._num(`nf_compare_scalar_${_lane(lane)}`,
                         ap, vap, n, sv, op, o, ov);
    if (rc !== 0) throw new RuntimeError(`WASM executor: compare scalar rc=${rc}`);
    return {
      data: this._bridge.u8v(o, n).slice(),
      validity: this._validityOrNull(ov, n),
      dtype: "bool", dictionary: null,
    };
  }

  // ------------------------------------------------------------------ mask

  private _mask(a: Buf, b: Buf | null, op: string): Buf {
    if (a.dtype !== "bool" || (b !== null && b.dtype !== "bool")) {
      throw new RuntimeError(
        `WASM executor: mask ${op} needs boolean masks, got ` +
        `${a.dtype}/${b?.dtype ?? "-"}`);
    }
    const n = a.data.length;
    const ap = this._putData(a);
    const vap = this._putValidity(a);
    const o = this._bridge.alloc(n, 8);
    if (op === "not") {
      const rc = this._num("nf_mask_not", ap, n, o);
      if (rc !== 0) throw new RuntimeError(`WASM executor: mask not rc=${rc}`);
      // NOT preserves the input's validity; an all-ones sidecar is dropped
      // like the CPU driver's "no NA" representation.
      const ovOff = this._bridge.alloc(n, 8);
      this._bridge.u8v(ovOff, n).set(this._bridge.u8v(vap, n));
      return {
        data: this._bridge.u8v(o, n).slice(),
        validity: this._validityOrNull(ovOff, n),
        dtype: "bool", dictionary: null,
      };
    }
    const bp = this._putData(b!);
    const vbp = this._putValidity(b!);
    const rc = this._num(op === "and" ? "nf_mask_and" : "nf_mask_or",
                         ap, bp, n, o);
    if (rc !== 0) throw new RuntimeError(`WASM executor: mask ${op} rc=${rc}`);
    const ov = this._bridge.alloc(n, 8);
    const rc2 = this._num("nf_kleene_valid",
                          ap, vap, bp, vbp, n, op === "and" ? 1 : 0, ov);
    if (rc2 !== 0) throw new RuntimeError(`WASM executor: Kleene validity rc=${rc2}`);
    return {
      data: this._bridge.u8v(o, n).slice(),
      validity: this._validityOrNull(ov, n),
      dtype: "bool", dictionary: null,
    };
  }

  // ----------------------------------------------------------------- where

  private _where(m: Buf, t: Buf, f: Buf): Buf {
    if (m.dtype !== "bool") {
      throw new RuntimeError(
        `WASM executor: where needs a boolean mask, got ${m.dtype}`);
    }
    for (const [side, b] of [["then", t], ["else", f]] as const) {
      if (b.dtype === "text") {
        throw new RuntimeError(
          `WASM executor: where ${side}-branch is TEXT; v1 CASE is ` +
          "numeric/bool only (same as the CPU driver)");
      }
    }
    // A length-1 branch is a scalar literal and broadcasts to the mask's
    // length (the same rule as the CPU driver). Without it a literal branch
    // would need the CURRENT row count at bind time, which a lazy chain does
    // not know after filter/limit.
    t = this._broadcast(t, m.data.length);
    f = this._broadcast(f, m.data.length);
    const p = resultType(t.dtype, f.dtype);
    const tt = this._cast(t, p);
    const ff = this._cast(f, p);
    const n = m.data.length;
    const mp = this._putData(m), mvp = this._putValidity(m);
    const tp = this._putData(tt), tvp = this._putValidity(tt);
    const fp = this._putData(ff), fvp = this._putValidity(ff);
    const o = this._bridge.alloc(n * _width(p), 8);
    const ov = this._bridge.alloc(n, 8);
    const rc = this._num(`nf_where_${_lane(p)}`,
                         mp, mvp, tp, tvp, fp, fvp, n, o, ov);
    if (rc !== 0) throw new RuntimeError(`WASM executor: where rc=${rc}`);
    return {
      data: this._take(p, o, n),
      validity: this._validityOrNull(ov, n),
      dtype: p, dictionary: null,
    };
  }

  // ---------------------------------------------------------------- gather

  /**
   * Broadcast a length-1 branch to `n`: the scalar-literal rule `where` shares
   * with the CPU driver. Any other length is returned untouched (the kernels
   * own the equal-length contract).
   */
  private _broadcast(b: Buf, n: number): Buf {
    if (b.data.length !== 1 || n === 1) return b;
    const data = new (b.data.constructor as
      new (len: number) => typeof b.data)(n);
    (data as unknown as { fill(v: number | bigint): void }).fill(b.data[0]);
    const validity = b.validity === null ? null : (() => {
      const v = new Uint8Array(n);
      v.fill(b.validity[0]);
      return v;
    })();
    return { data, validity, dtype: b.dtype, dictionary: b.dictionary };
  }

  private _gather(a: Buf, idx: Buf): Buf {
    if (idx.dtype !== "int32") {
      throw new RuntimeError(
        `WASM executor: gather needs int32 indices, got ${idx.dtype}`);
    }
    const n = (idx.data as Int32Array).length;
    const vp = this._putData(a);
    const vvp = this._putValidity(a);
    const ip = this._putData(idx);
    const o = this._bridge.alloc(n * _width(a.dtype), 8);
    const ov = this._bridge.alloc(n, 8);
    const rc = this._num(`nf_gather_${_lane(a.dtype)}`,
                         vp, vvp, a.data.length, ip, n, o, ov);
    if (rc !== 0) {
      throw new RuntimeError(
        `WASM executor: gather rc=${rc} (out-of-range index?)`);
    }
    return {
      data: this._take(a.dtype, o, n),
      validity: this._validityOrNull(ov, n),
      dtype: a.dtype, dictionary: a.dictionary,
    };
  }

  // ---------------------------------------------------------------- filter

  private _filter(a: Buf, m: Buf): Buf {
    if (m.dtype !== "bool") {
      throw new RuntimeError(
        `WASM executor: filter needs a boolean mask, got ${m.dtype}`);
    }
    const n = a.data.length;
    const mp = this._putData(m);
    const mvp = this._putValidity(m);
    // effective mask = mask data AND mask validity (SQL: only TRUE keeps)
    const eff = this._bridge.alloc(n, 8);
    if (this._num("nf_mask_and", mp, mvp, n, eff) !== 0) {
      throw new RuntimeError("WASM executor: filter mask combine failed");
    }
    const cnt = this._num("nf_select_count", eff, n);
    const ap = this._putData(a);
    const avp = this._putValidity(a);
    const o = this._bridge.alloc(cnt * _width(a.dtype), 8);
    const ov = this._bridge.alloc(cnt, 8);
    const lane = _lane(a.dtype);
    const rc = this._num(`nf_select_scatter_${lane}`, ap, eff, n, o);
    const rc2 = this._num("nf_select_scatter_u8", avp, eff, n, ov);
    if (rc !== cnt || rc2 !== cnt) {
      throw new RuntimeError(
        `WASM executor: filter scatter returned ${rc}/${rc2}, expected ${cnt}`);
    }
    return {
      data: this._take(a.dtype, o, cnt),
      validity: this._validityOrNull(ov, cnt),
      dtype: a.dtype, dictionary: a.dictionary,
    };
  }

  // ------------------------------------------------------------------ isin

  /**
   * Validity as a value: True exactly where the input row is NULL.
   *
   * The answer is a FACT per row, so the output is fully valid (no sidecar):
   * a NULL row answers True, never UNKNOWN. `nf_mask_not` is the kernel -
   * the validity bytes are an ordinary boolean vector and NOT of it is the
   * answer; an absent sidecar means "no NULL rows" (all ones in).
   */
  private _isNull(a: Buf): Buf {
    const n = a.data.length;
    const src = a.validity === null ? new Uint8Array(n).fill(1) : a.validity;
    const sp = this._bridge.put(src);
    const o = this._bridge.alloc(Math.max(n, 1), 8);
    const rc = this._num("nf_mask_not", sp, n, o);
    if (rc !== 0) throw new RuntimeError(`WASM executor: is_null rc=${rc}`);
    return {
      data: this._bridge.u8v(o, n).slice(), validity: null,
      dtype: "bool", dictionary: null,
    };
  }

  // -------------------------------------------------------------- datetime

  /**
   * Calendar field of an int64 microsecond lane (S14 B3 contract section 5).
   *
   * Proleptic Gregorian, floor arithmetic (negative instants included), no
   * tables and no loop: every step is an existing WASM map/compare/where
   * kernel, and intermediates are local so memory stays O(1) buffers.
   */
  private _datetimeExtract(a: Buf, component: string): Buf {
    if (a.dtype !== "int64") {
      throw new RuntimeError(
        `WASM executor: datetime_extract needs an int64 timestamp lane, ` +
        `got ${a.dtype}`);
    }
    const m = (v: Buf, fn: string, s: number | Buf): Buf =>
      typeof s === "number" ? this._mapScalar(v, s, fn) : this._mapArray(v, s, fn);
    const day = m(a, "floor_div", 86_400_000_000);
    const sod = m(a, "mod", 86_400_000_000);
    if (component === "hour") return m(sod, "floor_div", 3_600_000_000);
    if (component === "minute") {
      return m(m(sod, "mod", 3_600_000_000), "floor_div", 60_000_000);
    }
    if (component === "second") {
      return m(m(sod, "mod", 60_000_000), "floor_div", 1_000_000);
    }
    // civil_from_days (Hinnant), every division a floor division.
    const z = m(day, "add", 719468);
    const era = m(z, "floor_div", 146097);
    const doe = m(z, "sub", m(era, "mul", 146097));
    let yoe = m(doe, "sub", m(doe, "floor_div", 1460));
    yoe = m(yoe, "add", m(doe, "floor_div", 36524));
    yoe = m(yoe, "sub", m(doe, "floor_div", 146096));
    yoe = m(yoe, "floor_div", 365);
    const y0 = m(yoe, "add", m(era, "mul", 400));
    let doy = m(m(yoe, "mul", 365), "add", m(yoe, "floor_div", 4));
    doy = m(doy, "sub", m(yoe, "floor_div", 100));
    doy = m(doe, "sub", doy);
    const mp = m(m(m(doy, "mul", 5), "add", 2), "floor_div", 153);
    if (component === "year" || component === "month") {
      const lt10 = this._compareScalar(mp, 10, _CMP_OP["<"], "<");
      const month = this._where(lt10, m(mp, "add", 3), m(mp, "sub", 9));
      if (component === "month") return month;
      const le2 = this._compareScalar(month, 2, _CMP_OP["<="], "<=");
      return this._where(le2, m(y0, "add", 1), y0);
    }
    // component === "day"
    return m(m(doy, "sub", m(m(m(mp, "mul", 153), "add", 2), "floor_div", 5)),
      "add", 1);
  }

  /**
   * Dictionary membership over int32 codes (the shared `isin` node).
   *
   * The LUT is D bytes built in wasm memory: memory proportional to the
   * dictionary, never to the rows or the needle count beyond O(K).
   * `nf_gather_u8` gathers it by the codes; `nf_mask_and` gates NULL rows to
   * false and the output validity is a COPY of the input validity (a NULL row
   * stays UNKNOWN, never a match).
   */
  private _isin(nd: IRNode, bufs: Map<string, Buf>): Buf {
    const a = this._get(bufs, nd, nd.inputs[0]);
    if (!(a.data instanceof Int32Array)) {
      throw new RuntimeError(
        `WASM executor: isin needs int32 dictionary codes, got ${a.dtype}`);
    }
    const d = nd.params.d as number;
    const ranks = nd.params.ranks as number[];
    if (!Number.isInteger(d) || d < 0 || !Array.isArray(ranks)) {
      throw new RuntimeError("WASM executor: isin needs params {d, ranks}");
    }
    for (const r of ranks) {
      if (!Number.isInteger(r) || r < 0 || r >= d) {
        throw new RuntimeError(
          `WASM executor: isin rank ${String(r)} is outside the dictionary (d=${d})`);
      }
    }
    const n = a.data.length;
    const validity = a.validity?.slice() ?? null;
    if (n === 0) {
      return { data: new Uint8Array(0), validity, dtype: "bool", dictionary: null };
    }
    if (d === 0) {
      // Empty dictionary (owner decision): no entry can be a member. An
      // all-NULL column answers all-false and KEEPS its NULL validity; a
      // VALID row carrying a code is an internal contract violation (a valid
      // code would have to be in [0, 0)) and is a NAMED error - never a
      // silent all-false and never an index into a zero-length LUT (none is
      // allocated).
      const badRow = a.validity === null
        ? (n > 0 ? 0 : -1)
        : a.validity.findIndex((v) => v !== 0);
      if (badRow >= 0) {
        throw new RuntimeError(
          `WASM executor: isin code ${String(a.data[badRow])} is outside the dictionary (d=0)`);
      }
      return { data: new Uint8Array(n), validity, dtype: "bool", dictionary: null };
    }
    const lutPtr = this._bridge.alloc(d, 8);
    const lut = this._bridge.u8v(lutPtr, d);
    lut.fill(0);
    for (const r of ranks) lut[r] = 1;
    const onesPtr = this._bridge.alloc(d, 8);
    this._bridge.u8v(onesPtr, d).fill(1);
    const codesPtr = this._putData(a);
    const vp = a.validity === null ? -1 : this._putValidity(a);
    const outPtr = this._bridge.alloc(n, 8);
    const ovPtr = this._bridge.alloc(n, 8); // gather's out_valid: discarded
    const gather = (src: number): number =>
      this._num("nf_gather_u8", lutPtr, onesPtr, d, src, n, outPtr, ovPtr);
    let rc = gather(codesPtr);
    if (rc !== 0) {
      // A NULL row's placeholder code is meaningless (the validity gate
      // zeroes it), so it is zeroed and the gather retried. Only a code
      // outside [0, d) on a VALID row is a real violation.
      const bad = this._firstBadCode(this._bridge.i32(codesPtr, n), a.validity, d);
      if (bad.row < 0 || bad.valid) {
        throw new RuntimeError(
          `WASM executor: isin code ${bad.code} is outside the dictionary (d=${d})`);
      }
      const safePtr = this._bridge.alloc(n * 4, 8);
      if (this._num("nf_zero_invalid_i32", codesPtr, vp, n, safePtr) !== 0) {
        throw new RuntimeError("WASM executor: isin NULL-placeholder cleanup failed");
      }
      rc = gather(safePtr);
      if (rc !== 0) {
        throw new RuntimeError(
          `WASM executor: isin gather failed (rc=${rc}) after NULL-placeholder cleanup`);
      }
    }
    if (a.validity !== null) {
      const gatedPtr = this._bridge.alloc(n, 8);
      if (this._num("nf_mask_and", outPtr, vp, n, gatedPtr) !== 0) {
        throw new RuntimeError("WASM executor: isin validity gate failed");
      }
      return { data: this._bridge.u8v(gatedPtr, n).slice(), validity,
               dtype: "bool", dictionary: null };
    }
    return { data: this._bridge.u8v(outPtr, n).slice(), validity,
             dtype: "bool", dictionary: null };
  }

  /** First code outside [0, d): its row, value and validity (row -1 = none). */
  private _firstBadCode(codes: Int32Array, validity: Uint8Array | null,
                        d: number): { row: number; code: number; valid: boolean } {
    for (let i = 0; i < codes.length; i++) {
      const c = codes[i];
      if (c < 0 || c >= d) {
        return { row: i, code: c, valid: validity === null || validity[i] !== 0 };
      }
    }
    return { row: -1, code: 0, valid: false };
  }

  // ------------------------------------------------------------------ sort

  private _sort(nd: IRNode, bufs: Map<string, Buf>): Buf {
    const rawKeys = nd.inputs.map((i) => this._get(bufs, nd, i));
    const keys = rawKeys.map((k) => this._textSortKey(k));
    const raw = nd.params.descending;
    // Strict bools, no Boolean() coercion: the Python ir_sort contract.
    let desc: boolean[];
    if (typeof raw === "boolean") {
      desc = keys.map(() => raw);
    } else if (Array.isArray(raw) && raw.length === keys.length
               && raw.every((d) => typeof d === "boolean")) {
      desc = [...raw] as boolean[];
    } else {
      throw new RuntimeError(
        `WASM executor: sort needs one bool descending flag per key ` +
        `(${keys.length}), got ${String(raw)}`);
    }
    const n = keys[0].data.length;
    for (const k of keys) {
      if (k.data.length !== n) {
        throw new RuntimeError(
          `WASM executor: sort keys size mismatch ${k.data.length} != ${n}`);
      }
    }
    if (n === 0) {
      return { data: new Int32Array(), validity: null,
               dtype: "int32", dictionary: null };
    }
    // A row is sortable only if EVERY key is valid. Stamping that combined
    // mask on every key makes each pass's nf_valid_last park the same rows at
    // the end, and each pass is stable, so that block keeps its input order
    // across passes: the pinned NULL-last-once rule, with no split and no
    // final remap.
    let valid: Uint8Array | null = null;
    for (const k of keys) {
      if (k.validity === null) continue;
      if (valid === null) {
        valid = k.validity.slice();
      } else {
        for (let i = 0; i < n; i++) valid[i] = valid[i] & k.validity[i];
      }
    }
    if (valid !== null && !valid.includes(0)) valid = null;
    const stamped: Buf[] = valid === null
      ? keys : keys.map((k): Buf => ({ ...k, validity: valid }));
    return this._sortKeysWithDesc(stamped, desc);
  }

  /**
   * A TEXT key with its codes remapped to the rank in the SORTED dictionary.
   *
   * Sort order is the lexicographic order of the text VALUES (owner decision
   * 2026-12-13), never of whatever code numbers a caller-supplied dictionary
   * happens to use. Engine-built dictionaries are already ascending, so this
   * is the identity there; a hand-built one is remapped by one Rust gather
   * (`nf_gather_i32` over the rank LUT) and the returned buffer carries the
   * SORTED dictionary, so a second normalization is the identity.
   *
   * Code discipline (both runtimes, S13):
   * - a NULL row does NOT participate: its code is a placeholder (-1 or any
   *   invalid value), zeroed by `nf_zero_invalid_i32` before the gather, so
   *   it can never index the dictionary (no `gather rc=-2`);
   * - a VALID row must carry a code in [0, d); the gather is the check and a
   *   failure is rethrown as a NAMED sort error with row and code, never a
   *   bare rc.
   */
  private _textSortKey(k: Buf): Buf {
    if (k.dtype !== "text") return k;
    const dict = k.dictionary ?? null;
    if (dict === null) {
      throw new RuntimeError(
        "WASM executor: sort of a TEXT key needs its dictionary. " +
        "Fix: pass the dictionary with the Series.");
    }
    const d = dict.length;
    const n = k.data.length;
    // NULL placeholders never index the dictionary: zero them first.
    let codes: Buf = {
      data: k.data, validity: k.validity, dtype: "int32", dictionary: null,
    };
    if (k.validity !== null && n > 0) {
      const cp = this._putData(codes);
      const vp = this._bridge.put(k.validity);
      const safePtr = this._bridge.alloc(n * 4, 8);
      if (this._num("nf_zero_invalid_i32", cp, vp, n, safePtr) !== 0) {
        throw new RuntimeError(
          "WASM executor: sort TEXT NULL-placeholder cleanup failed");
      }
      codes = { ...codes, data: this._bridge.i32(safePtr, n).slice() };
    }
    if (d === 0) {
      // A valid row cannot carry a code in [0, 0): only all-NULL is legal.
      if (n > 0) {
        const vp = this._bridge.put(this._validityOf(k));
        if (this._num("nf_select_count", vp, n) !== 0) {
          throw new RuntimeError(
            "WASM executor: sort TEXT key has a valid row but the dictionary " +
            "is empty (a valid code must be in [0, 0))");
        }
      }
      return { ...k, data: codes.data };
    }
    const sorted = [...dict].sort(_cmpCodePoint);
    const rank = new Map(sorted.map((v, i) => [v, i]));
    const lut: Buf = {
      data: Int32Array.from(dict, (v) => rank.get(v)!),
      validity: null, dtype: "int32", dictionary: null,
    };
    let gathered: Buf;
    try {
      gathered = this._gather(lut, codes);
    } catch (e) {
      const bad = this._firstBadCode(codes.data as Int32Array, null, d);
      if (bad.row < 0) throw e;
      throw new RuntimeError(
        `WASM executor: sort TEXT row ${bad.row} has dictionary code ` +
        `${bad.code} outside [0, ${d}); a valid row must carry a real ` +
        "dictionary code (rebuild it with dictionary_encode)");
    }
    if (sorted.every((v, i) => v === dict[i])) {
      // Already rank-ordered: the gather proved every valid code is real.
      return { ...k, data: codes.data };
    }
    return {
      ...gathered, validity: k.validity,
      dtype: "text", dictionary: sorted,
    };
  }

  /** Stable sort of one key column; returns the int32 permutation. */
  private _sortKey(key: Buf, desc: boolean): Buf {
    let k = key;
    if (key.dtype === "bool") k = this._cast(key, "int32");
    else if (key.dtype === "float32") k = this._cast(key, "float64");
    // TEXT arrives here as int32 dictionary codes; the VALUE order is already
    // applied by _textSortKey (plain sort) or by group()'s rank normalization.
    const n = k.data.length;
    const lane = k.dtype === "int64" ? "i64"
      : k.dtype === "float64" ? "f64" : "i32";
    const tmpWidth = lane === "i32" ? 4 : 8;
    const kp = this._putData(k);
    const perm = this._bridge.alloc(n * 4, 8);
    const t0 = this._bridge.alloc(n * tmpWidth, 8);
    const t1 = this._bridge.alloc(n * tmpWidth, 8);
    const tp = this._bridge.alloc(n * 4, 8);
    const rc = this._num(`nf_sort_perm_${lane}`,
      kp, n, desc ? 1 : 0, perm, t0, t1, tp);
    if (rc !== 0) throw new RuntimeError(`WASM executor: sort rc=${rc}`);
    if (k.validity !== null) {
      // NULL keys go last, in input order, like the CPU driver's _sort_perm.
      const vp = this._putValidity(k);
      if (this._num("nf_valid_last", perm, tp, vp, n) !== 0) {
        throw new RuntimeError("WASM executor: sort NULL ordering failed");
      }
    }
    return {
      data: this._bridge.i32(perm, n).slice(),
      validity: null, dtype: "int32", dictionary: null,
    };
  }

  // ----------------------------------------------------------- cumsum/shift

  private _cumsum(a: Buf): Buf {
    if (!_SCAN_OK.has(a.dtype)) {
      throw new RuntimeError(
        `WASM executor: cumsum needs int32/float32/float64, got ${a.dtype}. ` +
        "Fix: cumsum v1 covers int32/float32/float64 only " +
        "(bool/text/int64 have no cumsum semantics in the CPU driver).");
    }
    const n = a.data.length;
    const lane = _lane(a.dtype);
    let src: TypedData = a.data;
    if (a.validity !== null) {
      // CPU: invalid rows contribute 0 to the running sum.
      const filled = this._bridge.alloc(n * _width(a.dtype), 8);
      const rc = this._num(`nf_zero_invalid_${lane}`,
                           this._putData(a), this._putValidity(a), n, filled);
      if (rc !== 0) throw new RuntimeError(`WASM executor: cumsum fill rc=${rc}`);
      src = this._take(a.dtype, filled, n);
    }
    const sp = this._bridge.put(src as Int32Array);
    const o = this._bridge.alloc(n * _width(a.dtype), 8);
    const rc = this._num(`nf_cumsum_${lane}`, sp, n, o);
    if (rc !== 0) throw new RuntimeError(`WASM executor: cumsum rc=${rc}`);
    return {
      data: this._take(a.dtype, o, n),
      validity: a.validity?.slice() ?? null,
      dtype: a.dtype, dictionary: null,
    };
  }

  private _shift(a: Buf, periods: number): Buf {
    if (!Number.isInteger(periods) || periods < 0) {
      throw new RuntimeError(
        `WASM executor: shift needs periods >= 0, got ${periods}`);
    }
    if (!_NUMERIC.has(a.dtype)) {
      throw new RuntimeError(
        `WASM executor: shift needs a numeric lane, got ${a.dtype}`);
    }
    const n = a.data.length;
    const lane = _lane(a.dtype);
    const sp = this._putData(a);
    const o = this._bridge.alloc(n * _width(a.dtype), 8);
    const rc = this._num(`nf_shift_${lane}`, sp, n, periods, o);
    if (rc !== 0) throw new RuntimeError(`WASM executor: shift rc=${rc}`);
    let ov: Uint8Array | null;
    if (periods === 0) {
      ov = a.validity?.slice() ?? null;
    } else {
      // CPU: head `periods` rows are invalid, the rest carry the input mask.
      const vp = this._putValidity(a);
      const vo = this._bridge.alloc(n, 8);
      const rc2 = this._num("nf_shift_u8", vp, n, periods, vo);
      if (rc2 !== 0) throw new RuntimeError(`WASM executor: shift validity rc=${rc2}`);
      ov = this._bridge.u8v(vo, n).slice();
    }
    return {
      data: this._take(a.dtype, o, n),
      validity: ov, dtype: a.dtype, dictionary: null,
    };
  }

  // ---------------------------------------------------------------- reduce

  private _reduce(a: Buf, op: string, skipna: boolean, ddof: number): Buf {
    if (a.dtype === "text") {
      throw new RuntimeError(
        "WASM executor: reduce over TEXT has no meaning. Fix: measure the " +
        "text first (e.g. a numeric column), then reduce.");
    }
    if (!skipna) {
      throw new RuntimeError(
        "WASM executor: reduce with skipna=false is not in this slice " +
        "(the public Chain.reduce is skipna=true, the v0 aggregate rule)");
    }
    const n = a.data.length;
    const valid = this._putValidity(a);
    if (op === "count") {
      const o = this._bridge.alloc(8, 8);
      const rc = _NUMERIC.has(a.dtype) && (a.dtype === "float32" || a.dtype === "float64")
        ? this._num(`nf_reduce_count_${_lane(a.dtype)}`, this._putData(a), valid, n, o)
        : this._num("nf_reduce_count", valid, n, o);
      if (rc !== 0) throw new RuntimeError(`WASM executor: reduce count rc=${rc}`);
      return this._scalarBuf("int64", o);
    }
    if (op === "sum") {
      if (a.dtype === "float32" || a.dtype === "float64") {
        const o = this._bridge.alloc(8, 8);
        const rc = this._num(`nf_reduce_sum_${_lane(a.dtype)}`,
                             this._putData(a), valid, n, o);
        if (rc !== 0) throw new RuntimeError(`WASM executor: reduce sum rc=${rc}`);
        return this._scalarBuf("float64", o);
      }
      const src = a.dtype === "bool" ? this._cast(a, "int32") : a;
      const o = this._bridge.alloc(8, 8);
      const rc = this._num(`nf_reduce_sum_${_lane(src.dtype)}`,
                           this._putData(src), valid, n, o);
      if (rc !== 0) throw new RuntimeError(`WASM executor: reduce sum rc=${rc}`);
      return this._scalarBuf("int64", o);
    }
    if (op === "mean") {
      const src = a.dtype === "bool" ? this._cast(a, "float64") : a;
      const o = this._bridge.alloc(8, 8);
      const rc = this._num(`nf_reduce_mean_${_lane(src.dtype)}`,
                           this._putData(src), valid, n, o);
      if (rc !== 0) throw new RuntimeError(`WASM executor: reduce mean rc=${rc}`);
      return this._scalarBuf("float64", o);
    }
    if (op === "min" || op === "max") {
      const src = a.dtype === "bool" ? this._cast(a, "int32") : a;
      const o = this._bridge.alloc(_width(src.dtype), 8);
      const found = this._bridge.alloc(1, 8);
      const rc = this._num(`nf_reduce_minmax_${_lane(src.dtype)}`,
                           this._putData(src), valid, n, _MM_OP[op], o, found);
      if (rc !== 0) throw new RuntimeError(`WASM executor: reduce ${op} rc=${rc}`);
      if (this._bridge.u8v(found, 1)[0] === 0) {
        if (n === 0) {
          throw new RuntimeError(
            `WASM executor: reduce '${op}' over an empty column has no identity`);
        }
        // all-NULL / all-NaN: the CPU driver answers NaN, whatever the lane
        return { data: new Float64Array([NaN]), validity: null,
                 dtype: "float64", dictionary: null };
      }
      if (a.dtype === "bool") {
        const v = this._bridge.i32(o, 1)[0] !== 0;
        return { data: new Uint8Array([v ? 1 : 0]), validity: null,
                 dtype: "bool", dictionary: null };
      }
      return this._scalarBuf(a.dtype, o);
    }
    if (op === "var" || op === "std") {
      const src = a.dtype === "bool" ? this._cast(a, "float64") : a;
      const o = this._bridge.alloc(8, 8);
      const rc = this._num(`nf_reduce_var_${_lane(src.dtype)}`,
                           this._putData(src), valid, n, ddof,
                           op === "std" ? 1 : 0, o);
      if (rc !== 0) throw new RuntimeError(`WASM executor: reduce ${op} rc=${rc}`);
      return this._scalarBuf("float64", o);
    }
    if (op === "median") {
      // NULL and NaN are never observations (np.nanmedian rule); the kernel
      // selects exactly and answers f64.
      const src = a.dtype === "bool" ? this._cast(a, "int32") : a;
      const o = this._bridge.alloc(8, 8);
      const rc = this._num(`nf_reduce_median_${_lane(src.dtype)}`,
                           this._putData(src), valid, n, o);
      if (rc !== 0) throw new RuntimeError(`WASM executor: reduce median rc=${rc}`);
      return this._scalarBuf("float64", o);
    }
    throw new RuntimeError(`WASM executor: unknown reduce op '${op}'`);
  }

  // ---------------------------------------------------------------- group

  /**
   * Materialize a grouped Table: the TS analog of Python `Chain.group`
   * executing `groupby_multi` and reading its `ColumnCarry`.
   *
   * The shared IR's groupby node yields a CARRY, not a column, so a lazy Chain
   * cannot reference it; grouping is therefore an executor entry point that
   * runs the same kernels and returns a fresh Table (design note in README).
   *
   * Semantics copied from the CPU driver:
   * - NULL keys are refused by the facade;
   * - the GROUP SET is the key validity alone, whatever the number of
   *   measures (owner contract 2026-12-15): a measure's validity decides what
   *   that measure sees, never whether a group exists. A measure can have
   *   count 0 in an existing group (sum 0, mean NaN, min/max NaN);
   * - each measure is aggregated over its own valid rows (`counts_of`);
   * - keys are sorted ascending (TEXT by dictionary rank);
   * - integer sums wrap int64; means are f64 `sum/count` (NaN at count 0);
   * - an int min/max column with any empty group becomes f64 with NaN there
   *   (CPU `_empty_as_nan`).
   */
  async group(table: Table, spec: GroupSpec): Promise<Table> {
    this._bridge.reset();
    const keys = spec.keys.map((k) => table.column(k));
    const measures = spec.measures.map((m) => ({
      name: m.name, ops: [...m.ops], series: table.column(m.name),
    }));
    const composite = keys.length > 1;
    for (const k of keys) {
      if (k.dtype !== "int32" && k.dtype !== "int64" && k.dtype !== "text"
          && k.dtype !== "timestamp") {
        throw new RuntimeError(
          `group: key column '${k.name}' has dtype ${k.dtype}; v1 keys must be ` +
          "integer, timestamp or text (encode other dtypes first)");
      }
    }
    for (const m of measures) {
      if (m.series.dtype === "text") {
        throw new RuntimeError(
          `group: aggregate over TEXT column '${m.name}' is meaningless ` +
          "(dictionary codes are ranks, not values)");
      }
      if (m.series.dtype === "timestamp"
          && m.ops.some((op) => op !== "count")) {
        throw new RuntimeError(
          `group: aggregate over timestamp column '${m.name}' supports count ` +
          "only (sum/mean/min/max of instants have no meaning)");
      }
      if (composite) {
        for (const op of m.ops) {
          if (op === "nunique") {
            throw new RuntimeError(
              "group: nunique on composite keys is not supported in v1 " +
              "(count_distinct has no tuple path)");
          }
          if (op === "min" || op === "max") {
            throw new RuntimeError(
              `group: aggregate '${op}' on composite keys is not supported ` +
              "in v1 (tuple lane is sum/count/mean)");
          }
        }
      }
      if (m.ops.includes("nunique")
          && m.series.dtype !== "int32" && m.series.dtype !== "int64") {
        // the CPU count_distinct lane is integer-only
        throw new RuntimeError(
          `group: count_distinct needs integer values, got ${m.series.dtype} ` +
          `for '${m.name}'`);
      }
    }
    const n0 = table.nrows;
    // NULL keys: the CPU has no NULL group (a NULL group would be absent,
    // not wrong); counted with a kernel, never a JS scan.
    for (const k of keys) {
      if (k.validity === null) continue;
      const vp = this._bridge.put(k.validity);
      const nvalid = this._num("nf_select_count", vp, n0);
      if (nvalid !== n0) {
        throw new RuntimeError(
          `group: key column '${k.name}' has ${n0 - nvalid} NULL rows; v0 ` +
          "does not group NULL keys. Fix: filter those rows out before group().");
      }
    }
    if (n0 === 0) {
      return this._groupedEmpty(keys, measures, composite);
    }

    // --- dense-by-code lane (single integer key): the same decision the
    // Python Planner makes (plan_groupby_impl dense_by_code) and the same
    // aggregation code space, so the two runtimes agree on which shapes
    // skip the sort. The sorted tuple lane below stays the general path.
    const denseGid = this._densePlan(keys, measures, n0);
    if (denseGid !== null) {
      return this._groupByCode(keys, measures, denseGid.gid, denseGid.m,
        spec.ddof ?? 0);
    }

    // --- group-set row mask: the KEYS decide who is in a group, never a
    // measure. One and several measures follow the same rule; a measure's
    // validity is applied inside its own aggregate lane below.
    const keep = this._andAllValidity(keys);

    // --- compact every key and measure by that mask (same row space)
    const keyBufs = keys.map((k) => this._maybeFilter(this._seriesBuf(k), keep));
    // TEXT keys order by their lexicographic VALUE, not by whatever order a
    // caller-supplied dictionary happens to have: codes are remapped to the
    // rank in the sorted dictionary (engine dictionaries are already sorted,
    // so this is the identity there).
    const textDicts = new Map<number, string[]>();
    keyBufs.forEach((buf, i) => {
      if (keys[i].dtype !== "text") return;
      const dict = buf.dictionary ?? [];
      const sorted = [...dict].sort(_cmpCodePoint);
      const rank = new Map(sorted.map((v, r) => [v, r]));
      const lut = Int32Array.from(dict, (v) => rank.get(v)!);
      keyBufs[i] = { ...buf, data: this._applyLut(buf.data as Int32Array, lut) };
      textDicts.set(i, sorted);
    });
    const measureBufs = measures.map((m) =>
      this._maybeFilter(this._seriesBuf(m.series), keep));

    // --- lexicographic sort of the key tuple (stable passes, later keys first)
    const perm = this._sortKeys(keyBufs);
    const sortedKeys = keyBufs.map((k) => this._gather(k, perm));
    const sortedMeasures = measureBufs.map((m) => this._gather(m, perm));
    const n = sortedKeys[0].data.length;

    // --- dense group ids from the sorted tuple (all lanes as i64)
    // text keys travel as their int32 dictionary codes
    const k64 = sortedKeys.map((k) => this._cast(
      k.dtype === "text" ? { ...k, dtype: "int32" } : k, "int64"));
    const keyBlock = this._bridge.alloc(n * keys.length * 8, 8);
    k64.forEach((k, c) => {
      this._bridge.i64(keyBlock + c * n * 8, n).set(k.data as BigInt64Array);
    });
    const gidOff = this._bridge.alloc(Math.max(n, 1) * 4, 8);
    const ukeysOff = this._bridge.alloc(Math.max(n * keys.length, 1) * 8, 8);
    const ngOff = this._bridge.alloc(8, 8);
    const rc0 = this._num("nf_group_id_sorted_i64",
      keyBlock, n, keys.length, gidOff, ukeysOff, ngOff);
    if (rc0 !== 0) throw new RuntimeError(`group: key index rc=${rc0}`);
    const ng = Number(this._bridge.i64(ngOff, 1)[0]);
    const gid: Buf = {
      data: this._bridge.i32(gidOff, n).slice(),
      validity: null, dtype: "int32", dictionary: null,
    };
    const ukeys = this._bridge.i64(ukeysOff, ng * keys.length).slice();

    // --- output columns
    const out: Record<string, Series> = {};
    keys.forEach((k, c) => {
      const vals = ukeys.subarray(c * ng, (c + 1) * ng);
      if (k.dtype === "text") {
        const codes = this._cast({
          data: new BigInt64Array(vals), validity: null,
          dtype: "int64", dictionary: null,
        }, "int32").data as Int32Array;
        out[k.name] = new Series(k.name, "text", codes,
          { dictionary: textDicts.get(c) ?? k.dictionary });
      } else {
        // the CPU's grouped key column is int64, whatever the input width;
        // a timestamp key keeps its calendar label (same int64 lane).
        out[k.name] = k.dtype === "timestamp"
          ? new Series(k.name, "timestamp", new BigInt64Array(vals))
          : new Series(k.name, "int64", new BigInt64Array(vals));
      }
    });
    measures.forEach((m, mi) => {
      const series = sortedMeasures[mi];
      for (const op of m.ops) {
        out[`${m.name}.${op}`] = this._groupAggregate(
          `${m.name}.${op}`, op, series, gid, ng, spec.ddof ?? 0);
      }
    });
    return new Table(out);
  }

  // ------------------------------------------------------- dense group lane

  /**
   * Dense-by-code decision for a single integer key.
   *
   * Mirrors the Python Planner's `plan_groupby_impl`
   * (`Runtime/Planner/_lib/planner.py`): dense_by_code iff kmin >= 0,
   * M = kmax+1 <= min(r_max, k_rn*n), total_code <= budget and
   * total_code <= total_shift. The code of a row is then its key value, no
   * shift array, no LUT and no inverse.
   *
   * Shapes the dense lane does not own keep the sorted tuple path: composite
   * keys (Python's tuple path), TEXT keys (codes are dictionary ranks, not a
   * dense domain), float keys (no key lane), and `nunique` (needs value runs
   * inside each group).
   */
  private _densePlan(
    keys: Series[],
    measures: { name: string; ops: string[]; series: Series }[],
    n: number,
  ): { gid: Buf; m: number } | null {
    if (keys.length !== 1) return null;
    const key = this._seriesBuf(keys[0]);
    if (key.dtype !== "int32" && key.dtype !== "int64") return null;
    for (const me of measures) {
      if (me.ops.includes("nunique")) return null;
    }
    const lane = _lane(key.dtype);
    const kp = this._putData(key);
    const vp = this._putValidity(key);
    const outOff = this._bridge.alloc(_width(key.dtype), 8);
    const foundOff = this._bridge.alloc(1, 8);
    const read = (): number => key.dtype === "int32"
      ? this._bridge.i32(outOff, 1)[0]
      : Number(this._bridge.i64(outOff, 1)[0]);
    if (this._num(`nf_reduce_minmax_${lane}`, kp, vp, n, 1, outOff, foundOff) !== 0
        || this._bridge.u8v(foundOff, 1)[0] === 0) {
      return null;
    }
    const kmin = read();
    if (kmin < 0) return null;
    if (this._num(`nf_reduce_minmax_${lane}`, kp, vp, n, 2, outOff, foundOff) !== 0) {
      return null;
    }
    const kmax = read();
    const m = kmax + 1;
    const cap = Math.min(64_000_000, 4 * n);
    if (m > cap) return null;
    // Byte model of plan_groupby_impl, unchanged (span R, code M, naggs).
    const is64 = key.dtype === "int64";
    const naggs = Math.max(1, measures.length);
    const span = kmax - kmin + 1;
    const estCode = 16 * m + (is64 ? 0 : 8 * n);
    const totalCode = estCode + naggs * 8 * Math.min(m, n);
    const estShift = 16 * span + 8 * n;
    const totalShift = estShift + naggs * (8 * Math.min(span, n) + 8 * n);
    const budget = 256 * 1024 * 1024;
    if (totalCode > budget || totalCode > totalShift) return null;
    const gid = key.dtype === "int32" ? key : this._cast(key, "int32");
    return { gid, m };
  }

  /**
   * Grouped Table over dense codes (kmin >= 0, so a row's group id is its
   * key). Aggregates run in code space exactly like the Python dense_by_code
   * lane, then one forward compaction (`nf_carry_build_i64`) emits the
   * present groups in ascending code order - the sorted-key order the
   * general lane produces. M-sized state, never a sort of the rows.
   */
  private _groupByCode(
    keys: Series[],
    measures: { name: string; ops: string[]; series: Series }[],
    gid: Buf, m: number, ddof: number,
  ): Table {
    const n = gid.data.length;
    const g = Math.max(m, 1);
    // Occupancy of the KEY: the group set, exactly like the key validity in
    // the sorted lane (a measure never decides who is in a group).
    const gp = this._putData(gid);
    const keyCounts = this._bridge.alloc(g * 8, 8);
    if (this._num("nf_group_count_only", gp, n, keyCounts, m) !== 0) {
      throw new RuntimeError("group: dense key count failed");
    }
    // Forward compaction: ukeys (ascending code) + counts in one pass.
    const zeroSums = this._bridge.alloc(g * 8, 8);
    this._bridge.u8v(zeroSums, g * 8).fill(0);
    const ukOff = this._bridge.alloc(g * 8, 8);
    const cOff = this._bridge.alloc(g * 8, 8);
    const sOff = this._bridge.alloc(g * 8, 8);
    const ng = Number(this._num("nf_carry_build_i64",
      keyCounts, zeroSums, m, ukOff, cOff, sOff));
    if (ng < 0) throw new RuntimeError(`group: dense compaction rc=${ng}`);
    const posI64 = this._bridge.i64(ukOff, ng).slice();
    const pos = this._cast(
      { data: posI64, validity: null, dtype: "int64", dictionary: null },
      "int32");

    const out: Record<string, Series> = {};
    const k = keys[0];
    // The CPU's grouped key column is int64 (a timestamp keeps its label).
    out[k.name] = k.dtype === "timestamp"
      ? new Series(k.name, "timestamp", posI64)
      : new Series(k.name, "int64", posI64);
    for (const measure of measures) {
      const series = this._seriesBuf(measure.series);
      for (const op of measure.ops) {
        out[`${measure.name}.${op}`] = this._groupAggregate(
          `${measure.name}.${op}`, op, series, gid, m, ddof, pos);
      }
    }
    return new Table(out);
  }

  /** Empty input: every output column is empty, dtypes as the non-empty case. */
  private _groupedEmpty(
    keys: Series[], measures: { name: string; ops: string[]; series: Series }[],
    composite: boolean,
  ): Table {
    const out: Record<string, Series> = {};
    for (const k of keys) {
      out[k.name] = k.dtype === "text"
        // the same sorted-dictionary normalization as the non-empty path
        ? new Series(k.name, "text", new Int32Array(),
            { dictionary: [...(k.dictionary ?? [])].sort(_cmpCodePoint) })
        : k.dtype === "timestamp"
          ? new Series(k.name, "timestamp", new BigInt64Array())
          : new Series(k.name, "int64", new BigInt64Array());
    }
    for (const m of measures) {
      for (const op of m.ops) {
        const field = `${m.name}.${op}`;
        switch (op) {
          case "count":
          case "nunique":
            out[field] = new Series(field, "int64", new BigInt64Array());
            break;
          case "min":
          case "max":
            if (m.series.dtype === "bool") {
              out[field] = new Series(field, "bool", new Uint8Array());
            } else if (m.series.dtype === "float32") {
              out[field] = new Series(field, "float32", new Float32Array());
            } else if (m.series.dtype === "float64") {
              out[field] = new Series(field, "float64", new Float64Array());
            } else if (m.series.dtype === "int32") {
              out[field] = new Series(field, "int32", new Int32Array());
            } else {
              out[field] = new Series(field, "int64", new BigInt64Array());
            }
            break;
          case "mean":
            out[field] = new Series(field, "float64", new Float64Array());
            break;
          default: // sum
            out[field] = m.series.dtype === "int32" || m.series.dtype === "int64"
              ? new Series(field, "int64", new BigInt64Array())
              : new Series(field, "float64", new Float64Array());
        }
      }
    }
    return new Table(out);
  }

  /** Apply a small LUT to codes with the existing gather kernel. */
  private _applyLut(codes: Int32Array, lut: Int32Array): Int32Array {
    const n = codes.length;
    if (n === 0) return new Int32Array();
    if (lut.length === 0) {
      throw new RuntimeError("group: text key dictionary is empty");
    }
    const ones = new Uint8Array(lut.length).fill(1);
    const lp = this._bridge.put(lut);
    const vp = this._bridge.put(ones);
    const cp = this._bridge.put(codes);
    const o = this._bridge.alloc(n * 4, 8), ov = this._bridge.alloc(n, 8);
    const rc = this._num("nf_gather_i32", lp, vp, lut.length, cp, n, o, ov);
    if (rc !== 0) {
      throw new RuntimeError(
        `group: text key code outside its dictionary (rc=${rc})`);
    }
    return this._bridge.i32(o, n).slice();
  }

  private _seriesBuf(s: Series): Buf {
    return {
      data: s.data, validity: s.validity,
      // A timestamp is an int64 lane inside the executor (S14 Block 3).
      dtype: s.dtype === "timestamp" ? "int64" : s.dtype,
      dictionary: s.dictionary,
    };
  }

  /** AND of every present validity sidecar (null when none is present). */
  private _andAllValidity(
    items: { validity: Uint8Array | null; length: number }[],
  ): Uint8Array | null {
    const present = items.filter((s) => s.validity !== null);
    if (present.length === 0) return null;
    let acc = present[0].validity!;
    for (let i = 1; i < present.length; i++) {
      const n = acc.length;
      const ap = this._bridge.put(acc);
      const bp = this._bridge.put(present[i].validity!);
      const o = this._bridge.alloc(n, 8);
      if (this._num("nf_mask_and", ap, bp, n, o) !== 0) {
        throw new RuntimeError("group: validity combine failed");
      }
      acc = this._bridge.u8v(o, n).slice();
    }
    return acc.slice();
  }

  private _maybeFilter(a: Buf, mask: Uint8Array | null): Buf {
    if (mask === null) return a;
    return this._filter(a, {
      data: mask, validity: null, dtype: "bool", dictionary: null,
    });
  }

  // ------------------------------------------------------------- windows

  /** One rolling aggregate over a Buf (the IR rolling kernel dispatch). */
  private _rollingCore(a: Buf, aggCode: number, w: number, mp: number): Buf {
    if (!_NUMERIC.has(a.dtype)) {
      throw new RuntimeError(
        `WASM executor: rolling needs a numeric lane, got ${a.dtype}`);
    }
    const n = a.data.length;
    const aggName = ["sum", "mean", "min", "max", "stddev"][aggCode];
    if (aggName === undefined) {
      throw new RuntimeError(
        `WASM executor: unknown rolling agg code ${aggCode}`);
    }
    const lane = _lane(a.dtype);
    const outDtype = this._rollingOutDtype(a.dtype, aggName);
    const sp = this._putData(a);
    const vp = this._putValidity(a);
    const o = this._bridge.alloc(Math.max(n, 1) * _width(outDtype), 8);
    const ov = this._bridge.alloc(Math.max(n, 1), 8);
    let rc: number;
    // The exactness lanes (int sum, int stddev) are the `rolling_err_ffi`
    // ABI: one extra err_row pointer. The others take seven arguments.
    const errLane = (aggName === "stddev" || aggName === "sum")
      && (lane === "i32" || lane === "i64");
    if (errLane) {
      const errRow = this._bridge.alloc(8, 8);
      rc = this._num(`nf_rolling_${aggName}_${lane}`,
        sp, vp, n, w, mp, o, ov, errRow);
      if (rc !== 0) {
        const row = this._bridge.u32(errRow, 1)[0];
        throw new RuntimeError(
          `WASM executor: rolling ${aggName} failed (rc=${rc}, row=${row})`);
      }
    } else {
      rc = this._num(`nf_rolling_${aggName}_${lane}`,
        sp, vp, n, w, mp, o, ov);
      if (rc !== 0) {
        throw new RuntimeError(
          `WASM executor: rolling ${aggName} failed (rc=${rc})`);
      }
    }
    return {
      data: this._take(outDtype, o, n),
      validity: this._validityOrNull(ov, n),
      dtype: outDtype, dictionary: null,
    };
  }

  /** Zero-copy sub-range of a Buf (typed-array views). */
  private _subBuf(b: Buf, start: number, end: number): Buf {
    const data = (b.data as Int32Array).subarray(start, end) as TypedData;
    return {
      data,
      validity: b.validity === null ? null : b.validity.subarray(start, end),
      dtype: b.dtype, dictionary: b.dictionary,
    };
  }

  /** Concatenate same-dtype Bufs (the inverse of `_subBuf`). */
  private _concatManyBufs(bs: Buf[]): Buf {
    const total = bs.reduce((s, b) => s + b.data.length, 0);
    const Ctor = bs[0].data.constructor as new (n: number) => TypedData;
    const data = new Ctor(total);
    let at = 0;
    for (const b of bs) {
      (data as Int32Array).set(b.data as Int32Array, at);
      at += b.data.length;
    }
    let validity: Uint8Array | null = null;
    if (bs.some((b) => b.validity !== null)) {
      validity = new Uint8Array(total);
      at = 0;
      for (const b of bs) {
        if (b.validity === null) validity.fill(1, at, at + b.data.length);
        else validity.set(b.validity, at);
        at += b.data.length;
      }
    }
    return { data, validity, dtype: bs[0].dtype, dictionary: bs[0].dictionary };
  }

  /**
   * Run `fn` on every partition, in the ORIGINAL row order.
   *
   * One stable native sort of the key (TEXT by sorted-dictionary rank, never
   * by raw codes), one call per contiguous segment on typed-array views and
   * one native gather back: no per-group copy of the whole column.
   */
  private _partitioned(a: Buf, part: Buf,
                       fn: (b: Buf, len: number) => Buf): Buf {
    const n = a.data.length;
    if (part.data.length !== n) {
      throw new RuntimeError(
        `WASM executor: partition key length ${part.data.length} != ${n}`);
    }
    if (n === 0) return fn(a, 0);
    let pk = part;
    if (pk.dtype === "text") pk = this._textSortKey(pk);
    if (!_NUMERIC.has(pk.dtype) && pk.dtype !== "bool"
        && pk.dtype !== "timestamp") {
      throw new RuntimeError(
        `WASM executor: partition key needs a groupable lane, got ${pk.dtype}`);
    }
    if (pk.validity !== null && pk.validity.includes(0)) {
      throw new RuntimeError(
        "WASM executor: partition_by key has NULL rows (a NULL key belongs " +
        "to no partition)");
    }
    const perm = this._sortKey(pk, false);
    const sortedA = this._gather(a, perm);
    const codes = this._gather(pk, perm).data;
    const outs: Buf[] = [];
    let start = 0;
    for (let i = 1; i <= n; i++) {
      if (i === n || codes[i] !== codes[start]) {
        outs.push(fn(this._subBuf(sortedA, start, i), i - start));
        start = i;
      }
    }
    const o = outs.length === 1 ? outs[0] : this._concatManyBufs(outs);
    const inv = this._sortKey(perm, false); // argsort of a permutation
    return this._gather(o, inv);
  }

  /** Exponentially weighted mean (nf_ewm_f64; the kernel is the only impl). */
  private _ewm(a: Buf, alpha: number, adjust: boolean, mp: number): Buf {
    if (!_NUMERIC.has(a.dtype)) {
      throw new RuntimeError(
        `WASM executor: ewm needs a numeric lane, got ${a.dtype}`);
    }
    const f = a.dtype === "float64" ? a : this._cast(a, "float64");
    const n = f.data.length;
    const sp = this._putData(f);
    const vp = this._putValidity(f);
    const o = this._bridge.alloc(Math.max(n, 1) * 8, 8);
    const ov = this._bridge.alloc(Math.max(n, 1), 8);
    const rc = this._num("nf_ewm_f64", sp, vp, n, alpha, adjust ? 1 : 0, mp, o, ov);
    if (rc !== 0) {
      throw new RuntimeError(`WASM executor: ewm failed rc=${rc}`);
    }
    return {
      data: this._take("float64", o, n),
      validity: this._validityOrNull(ov, n),
      dtype: "float64", dictionary: null,
    };
  }

  /** Lexicographic stable sort of the key tuple; returns the int32 perm. */
  private _sortKeys(keyBufs: Buf[]): Buf {
    return this._sortKeysWithDesc(keyBufs, keyBufs.map(() => false));
  }

  /**
   * Lexicographic stable sort with one direction per key.
   *
   * Successive stable passes from the LAST key to the first (lexicographic by
   * stability), key[0] major. A caller with NULL keys hands every key the same
   * combined validity (see `_sort`): `_sortKey` parks invalid rows last on
   * every pass, and since each pass is stable that block keeps its input order.
   */
  private _sortKeysWithDesc(keyBufs: Buf[], descs: boolean[]): Buf {
    let perm = this._sortKey(keyBufs[keyBufs.length - 1],
                             descs[descs.length - 1]);
    for (let c = keyBufs.length - 2; c >= 0; c--) {
      const keyInPerm = this._gather(keyBufs[c], perm);
      const p = this._sortKey(keyInPerm, descs[c]);
      perm = this._gather(perm, p);
    }
    return perm;
  }

  /**
   * One aggregate column of a measure, already in group order.
   *
   * `pos` is the dense lane's present-group position vector (ascending codes,
   * int32): the aggregate runs over the full dense code space and its output
   * is gathered down to the present groups afterwards. null = the sorted
   * tuple lane, where the group ids are already compact and every position is
   * present.
   */
  private _groupAggregate(
    field: string, op: string, series: Buf, gid: Buf, ng: number,
    ddof = 0, pos: Buf | null = null,
  ): Series {
    const s = this._groupAggregateAt(field, op, series, gid, ng, ddof, pos);
    return pos === null ? s : this._gatherSeries(s, pos);
  }

  /** Gather a finished aggregate column down to the present groups. */
  private _gatherSeries(s: Series, pos: Buf): Series {
    const g = this._gather(this._seriesBuf(s), pos);
    return new Series(s.name, s.dtype, g.data, {
      validity: g.validity, dictionary: s.dictionary,
    });
  }

  /** Number of nonzero int64 entries in `counts[0..len)` (kernel pass). */
  private _nonzeroCountI64(off: number, len: number): number {
    if (len === 0) return 0;
    const mask = this._bridge.alloc(len, 8);
    const ov = this._bridge.alloc(len, 8);
    const valid = this._bridge.put(new Uint8Array(len).fill(1));
    const rc = this._num("nf_compare_scalar_i64",
      off, valid, len, 0n, _CMP_OP["!="], mask, ov);
    if (rc !== 0) throw new RuntimeError(`group: dense count compare rc=${rc}`);
    return this._num("nf_select_count", mask, len);
  }

  private _groupAggregateAt(
    field: string, op: string, series: Buf, gid: Buf, ng: number,
    ddof: number, pos: Buf | null,
  ): Series {
    if (op === "nunique") {
      if (pos !== null) {
        throw new RuntimeError(
          "group: nunique is not served by the dense code lane");
      }
      return new Series(field, "int64", this._nunique(series, gid, ng));
    }
    const n = series.data.length;
    if (op === "var" || op === "std") {
      // The kernel reads the STORAGE lane (i64 exact / f64 shifted): a bool
      // rides int32->int64, an int32 measure widens to int64, f32 to f64.
      let src = series.dtype === "bool" ? this._cast(series, "int32") : series;
      const lane = src.dtype === "float32" || src.dtype === "float64"
        ? "f64" : "i64";
      src = this._cast(src, lane === "f64" ? "float64" : "int64");
      const g = Math.max(ng, 1);
      const varOff = this._bridge.alloc(g * 8, 8);
      const countsOff = this._bridge.alloc(g * 8, 8);
      const foundOff = this._bridge.alloc(g, 8);
      // Every pointer is put into a const BEFORE the call: a later put may
      // grow the arena, so an inline argument list could pass a stale offset.
      const sp = this._putData(src);
      const vp = this._putValidity(src);
      const gp = this._putData(gid);
      const rc = this._num(`nf_group_var_${lane}`,
        gp, sp, vp, n, ng, ddof, varOff, countsOff, foundOff);
      if (rc !== 0) throw new RuntimeError(`group: ${op} rc=${rc}`);
      const v = this._bridge.f64(varOff, ng).slice();
      if (op === "var") return new Series(field, "float64", v);
      return new Series(field, "float64", v.map((x) => Math.sqrt(x)));
    }
    // The lane each aggregate is accumulated in, matching the CPU driver:
    // integer sums are int64; float32 sums/means run on the f64 dense lane
    // but min/max keep float32; bool sums ride f64.
    let accumDtype: LogicalDType;
    if (op === "min" || op === "max") {
      accumDtype = series.dtype === "float32" ? "float32"
        : series.dtype === "float64" ? "float64"
        : "int64"; // int32/int64/bool
    } else if (op === "count") {
      accumDtype = series.dtype === "int32" || series.dtype === "int64"
        ? "int64" : "float64";
    } else { // sum / mean
      accumDtype = series.dtype === "int32" || series.dtype === "int64"
        ? "int64" : "float64";
    }
    const src = this._cast(series, accumDtype);
    const g = Math.max(ng, 1);
    const sumsOff = this._bridge.alloc(g * _width(accumDtype), 8);
    const countsOff = this._bridge.alloc(g * 8, 8);
    const minsOff = this._bridge.alloc(g * _width(accumDtype), 8);
    const maxsOff = this._bridge.alloc(g * _width(accumDtype), 8);
    const foundOff = this._bridge.alloc(g, 8);
    const emptyOff = this._bridge.alloc(8, 8);
    const lane = _lane(accumDtype);
    const sp = this._putData(src);
    const vp = this._putValidity(src);
    const gp = this._putData(gid);
    const rc = this._num(`nf_group_accum_${lane}`,
      gp, sp, vp, n, ng, sumsOff, countsOff, minsOff, maxsOff, foundOff, emptyOff);
    if (rc !== 0) throw new RuntimeError(`group: ${op} accumulate rc=${rc}`);
    // The kernel's `empty` counts zero-count groups over the whole dense code
    // space, absent groups included. With `pos`, only present groups count:
    // nonzero counts can only sit on present codes, so the present empties
    // are pos.length - nonzero.
    const empty = pos === null
      ? Number(this._bridge.i64(emptyOff, 1)[0])
      : pos.data.length - this._nonzeroCountI64(countsOff, ng);

    switch (op) {
      case "count":
        return new Series(field, "int64", this._bridge.i64(countsOff, ng).slice());
      case "sum":
        return accumDtype === "int64"
          ? new Series(field, "int64", this._bridge.i64(sumsOff, ng).slice())
          : new Series(field, "float64", this._bridge.f64(sumsOff, ng).slice());
      case "mean": {
        const sumsF = this._cast({
          data: this._take(accumDtype, sumsOff, ng),
          validity: null, dtype: accumDtype, dictionary: null,
        }, "float64");
        const sp2 = this._putData(sumsF);
        const o = this._bridge.alloc(g * 8, 8);
        const rc2 = this._num("nf_group_mean_f64", sp2, countsOff, ng, o);
        if (rc2 !== 0) throw new RuntimeError(`group: mean rc=${rc2}`);
        return new Series(field, "float64", this._bridge.f64(o, ng).slice());
      }
      case "min":
      case "max": {
        const off = op === "min" ? minsOff : maxsOff;
        if (accumDtype === "float32") {
          if (empty > 0) {
            const minF = this._bridge.alloc(g * 8, 8);
            const maxF = this._bridge.alloc(g * 8, 8);
            const rc4 = this._num("nf_group_minmax_f32_to_f64",
              minsOff, maxsOff, foundOff, ng, minF, maxF);
            if (rc4 !== 0) throw new RuntimeError(`group: minmax f32 rc=${rc4}`);
            return new Series(field, "float64",
              this._bridge.f64(op === "min" ? minF : maxF, ng).slice());
          }
          return new Series(field, "float32", this._bridge.f32(off, ng).slice());
        }
        if (accumDtype === "float64") {
          return new Series(field, "float64", this._bridge.f64(off, ng).slice());
        }
        if (empty > 0) {
          // CPU `_empty_as_nan`: the whole int column becomes float64
          const minF = this._bridge.alloc(g * 8, 8);
          const maxF = this._bridge.alloc(g * 8, 8);
          const rc3 = this._num("nf_group_minmax_to_f64",
            minsOff, maxsOff, foundOff, ng, minF, maxF);
          if (rc3 !== 0) throw new RuntimeError(`group: minmax rc=${rc3}`);
          return new Series(field, "float64",
            this._bridge.f64(op === "min" ? minF : maxF, ng).slice());
        }
        if (series.dtype === "bool") {
          const raw = this._bridge.i64(off, ng);
          return new Series(field, "bool",
            Uint8Array.from(raw, (v) => (v !== 0n ? 1 : 0)));
        }
        // the CPU returns min/max in the MEASURE lane, not the accumulator
        const rawBuf: Buf = {
          data: this._bridge.i64(off, ng).slice(), validity: null,
          dtype: "int64", dictionary: null,
        };
        const outLane = series.dtype === "int32" ? "int32" : "int64";
        return new Series(field, outLane, this._cast(rawBuf, outLane).data);
      }
      default:
        throw new RuntimeError(`group: unknown aggregate '${op}'`);
    }
  }

  /** Distinct values per group: sort by value, then count run starts. */
  private _nunique(series: Buf, gid: Buf, ng: number): BigInt64Array {
    // Per-measure validity: a NULL row is not a distinct value (the CPU's
    // count_distinct receives the validity mask). Rows are already compacted
    // by the key validity, so this only drops the measure's own NULLs:
    // a group that exists with no valid value answers 0.
    let vals = series;
    let groups = gid;
    if (series.validity !== null) {
      const m: Buf = {
        data: series.validity, validity: null, dtype: "bool",
        dictionary: null,
      };
      vals = this._filter(series, m);
      groups = this._filter(gid, m);
    }
    const n = vals.data.length;
    const pv = this._sortKey(vals, false);
    const gidSorted = this._gather(groups, pv);
    let valSorted = this._gather(vals, pv);
    // run-count kernels exist for i32/i64/f64: bool and f32 normalize.
    if (valSorted.dtype === "bool") valSorted = this._cast(valSorted, "int32");
    else if (valSorted.dtype === "float32") valSorted = this._cast(valSorted, "float64");
    const g = Math.max(ng, 1);
    const o = this._bridge.alloc(g * 8, 8);
    const gp = this._putData(gidSorted);
    const vp = this._putData(valSorted);
    const lane = _lane(valSorted.dtype);
    const rc = this._num(`nf_group_run_count_${lane}`, gp, vp, n, ng, o);
    if (rc !== 0) throw new RuntimeError(`group: nunique rc=${rc}`);
    return this._bridge.i64(o, ng).slice();
  }

  // ------------------------------------------------------------ join / lookup

  /**
   * Equi-join (Python `nf.join`): one key column or a composite key,
   * inner/left/right/outer/semi/anti, TEXT keys, many-to-many.
   *
   * The one-key int32/int64 inner/left path is the historical `_joinSimple`
   * (hash build + probe); anything wider or newer runs `_joinGeneral`, the
   * same shared-key-id sort pipeline Python runs, over the same WASM kernels.
   * Contract: `_specs/numfast/S14_B4_JOIN_CONTRACT.md`.
   */
  async join(
    leftKeys: Series | Series[], leftValues: Series,
    rightKeys: Series | Series[], rightValues: Series,
    opts: JoinOptions = {},
  ): Promise<JoinResult> {
    const how = opts.how ?? "inner";
    if (!_JOIN_HOWS.has(how)) {
      throw new ValueError(
        `join how must be one of ${[..._JOIN_HOWS].join("/")}, got '${how}'`);
    }
    const lks = Array.isArray(leftKeys) ? leftKeys : [leftKeys];
    const rks = Array.isArray(rightKeys) ? rightKeys : [rightKeys];
    if (lks.length === 0 || lks.length !== rks.length) {
      throw new ValueError(
        `join needs the same key column count on both sides, got ` +
        `${lks.length} left and ${rks.length} right. Fix: pass matching key lists.`);
    }
    for (const [label, ks] of [["left", lks], ["right", rks]] as const) {
      for (const k of ks) {
        if (!_JOIN_KEY_LANES.has(k.dtype)) {
          throw new ValueError(
            `join ${label} key '${k.name}' has dtype ${k.dtype}; a join key is ` +
            "int32/int64/bool/text/timestamp. Fix: encode it first " +
            "(float has no join-key semantics).");
        }
      }
    }
    for (let i = 0; i < lks.length; i++) {
      const a = lks[i].dtype, b = rks[i].dtype;
      if (a === b) continue;
      if (a === "text" || b === "text") {
        throw new ValueError(
          `join key column ${i} is TEXT on one side and ` +
          `${a === "text" ? b : a} on the other. Fix: join columns of the ` +
          "same logical type (text joins text only).");
      }
      throw new ValueError(
        `join key column ${i}: left is ${a} and right is ${b}; both sides of ` +
        "one key column must share ONE lane (int32+int32, int64+int64, " +
        "bool+bool, text+text, timestamp+timestamp). Fix: cast one side.");
    }
    const n = lks[0].length, m = rks[0].length;
    if (lks.some((k) => k.length !== n) || leftValues.length !== n) {
      throw new ValueError(
        "join probe keys/values length mismatch. Fix: pass equal-length Series.");
    }
    if (rks.some((k) => k.length !== m) || rightValues.length !== m) {
      throw new ValueError(
        "join build keys/values length mismatch. Fix: pass equal-length Series.");
    }
    if (leftValues.dtype !== "int32" || rightValues.dtype !== "int32") {
      throw new ValueError("join payloads must be int32");
    }
    // The historical fast path: one int key, inner/left, unique build side.
    // A non-unique build side is a supported many-to-many join now, so the
    // documented "not unique" ValueError falls through.
    if (lks.length === 1
        && (lks[0].dtype === "int32" || lks[0].dtype === "int64")
        && (how === "inner" || how === "left")) {
      try {
        return this._joinSimple(lks[0], leftValues, rks[0], rightValues,
                                how as "inner" | "left", opts.name);
      } catch (e) {
        if (!(e instanceof ValueError) || !/not unique/.test(e.message)) throw e;
      }
    }
    return this._joinGeneral(lks, leftValues, rks, rightValues, how, opts.name);
  }

  private _joinSimple(
    leftKeys: Series, leftValues: Series,
    rightKeys: Series, rightValues: Series,
    how: "inner" | "left", name?: string,
  ): JoinResult {
    const keyLane = leftKeys.dtype;
    if (keyLane !== "int32" && keyLane !== "int64") {
      throw new ValueError(`join keys must be int32/int64, got ${keyLane}`);
    }
    if (rightKeys.dtype !== keyLane) {
      throw new ValueError(
        "join: left and right keys must have the SAME width; got " +
        `${keyLane} vs ${rightKeys.dtype}`);
    }
    if (leftValues.dtype !== "int32" || rightValues.dtype !== "int32") {
      throw new ValueError("join payloads must be int32");
    }
    if (leftKeys.length !== leftValues.length
        || rightKeys.length !== rightValues.length) {
      throw new ValueError("join: keys and payloads must have equal lengths");
    }
    this._bridge.reset();
    const n = leftKeys.length;
    const t0 = performance.now();

    // --- build side: valid key rows only, payload raw (CPU contract)
    let rk = this._seriesBuf(rightKeys);
    let rv = this._seriesBuf(rightValues);
    if (rk.validity !== null) {
      const m: Buf = { data: rk.validity, validity: null, dtype: "bool",
                       dictionary: null };
      rk = this._filter(rk, m);
      rv = this._filter(rv, m);
    }
    const m = rk.data.length;
    // sorted build keys, with the payloads aligned
    const bperm = this._sortKey(rk, false);
    const sortedK = this._gather(rk, bperm);
    const sortedV = this._gather(rv, bperm);
    // unique over valid build rows: duplicates are refused
    const uniq = this._uniqueCount(sortedK);
    if (uniq.ng !== m) {
      throw new ValueError(
        `join: build keys are not unique (${m - uniq.ng} duplicate rows). ` +
        "Fix: dedupe the right side before joining.");
    }

    // --- probe: binary search per row; invalid rows never match
    const pk = this._seriesBuf(leftKeys);
    const pos = this._probePositions(sortedK, pk);
    const hit = this._hitMask(pos);

    // Every output owns its buffer (CPU _own): inner filters already copy,
    // the left lanes are copied explicitly - never an alias of the caller's
    // input, which the caller may mutate afterwards.
    const keysOut = how === "inner"
      ? this._filter(pk, hit)
      : { ...pk, data: pk.data.slice() as TypedData };
    const leftSrc = this._seriesBuf(leftValues);
    const leftOut = how === "inner"
      ? this._filter(leftSrc, hit)
      : { ...leftSrc, data: leftSrc.data.slice() as TypedData };
    let rightOut: Buf;
    let validOut: Buf | null = null;
    if (how === "inner") {
      const posBuf: Buf = { data: pos, validity: null, dtype: "int32",
                            dictionary: null };
      const posKept = this._filter(posBuf, hit);
      rightOut = this._gather(sortedV, posKept);
    } else {
      // effective position: misses probe slot 0, then the payload is zeroed
      const zeros = this._constI32(n, 0);
      const posBuf: Buf = { data: pos, validity: null, dtype: "int32",
                            dictionary: null };
      if (m === 0) {
        // no build rows: nothing to gather, every probe row misses
        rightOut = zeros;
      } else {
        const eff = this._where(hit, posBuf, zeros);
        const gathered = this._gather(sortedV, eff);
        rightOut = this._where(hit, gathered, zeros);
      }
      validOut = hit;
    }
    const tag = name ?? leftKeys.name;
    // The CPU contract returns plain value arrays: no validity sidecar on
    // any output lane (invalid rows are represented by the probe filters and
    // the `valid` mask, not by NULLs).
    const plain = (b: Buf): Buf => ({ ...b, validity: null });
    const result: JoinResult = {
      keys: this._finishSeries(tag, plain(keysOut)),
      left: this._finishSeries(leftValues.name, plain(leftOut)),
      right: this._finishSeries(rightValues.name, plain(rightOut)),
      backend: "wasm-bsearch",
      ms: performance.now() - t0,
    };
    if (validOut !== null) {
      result.valid = this._finishSeries(tag + "#valid", plain(validOut));
    }
    return result;
  }

  // ------------------------------------------------- general join (S14-B4)
  //
  // The same pipeline Python runs in Relational/Join/_lib/general.py:
  // shared int64 key codes -> stable lexicographic tuple sort ->
  // nf_group_id_sorted_i64 -> build ranges per key id -> nf_join_expand_i32
  // -> gathers. Every per-row step is a WASM kernel; this code decides
  // sizes and moves buffers.

  /** u8 validity as a bool Buf (null -> all ones). */
  private _joinValidBuf(v: Uint8Array | null, n: number): Buf {
    return {
      data: v ?? new Uint8Array(n).fill(1), validity: null, dtype: "bool",
      dictionary: null,
    };
  }

  /** Concatenate two value Bufs of one dtype (validity concatenated too). */
  private _concatBufs(a: Buf, b: Buf): Buf {
    if (a.dtype !== b.dtype) {
      throw new RuntimeError(
        `WASM executor: concat lanes differ ${a.dtype} vs ${b.dtype}`);
    }
    const na = a.data.length, nb = b.data.length;
    const Ctor = a.data.constructor as new (n: number) => TypedData;
    const data = new Ctor(na + nb);
    (data as Int32Array).set(a.data as Int32Array, 0);
    (data as Int32Array).set(b.data as Int32Array, na);
    let validity: Uint8Array | null = null;
    if (a.validity !== null || b.validity !== null) {
      validity = new Uint8Array(na + nb).fill(1);
      if (a.validity !== null) validity.set(a.validity, 0);
      if (b.validity !== null) validity.set(b.validity, na);
    }
    return { data, validity, dtype: a.dtype, dictionary: a.dictionary };
  }

  private _sliceBuf(b: Buf, start: number, len: number): Buf {
    return {
      data: (b.data as Int32Array).subarray(start, start + len),
      validity: b.validity === null
        ? null : b.validity.subarray(start, start + len),
      dtype: b.dtype, dictionary: b.dictionary,
    };
  }

  /** Gather a validity sidecar (null stays null). */
  private _gatherValid(v: Uint8Array | null, idx: Buf): Uint8Array | null {
    if (v === null) return null;
    const g = this._gather(
      { data: v, validity: null, dtype: "bool", dictionary: null }, idx);
    return g.data as Uint8Array;
  }

  /** Filter a validity sidecar (null stays null). */
  private _selectValid(v: Uint8Array | null, keep: Buf): Uint8Array | null {
    if (v === null) return null;
    const f = this._filter(
      { data: v, validity: null, dtype: "bool", dictionary: null }, keep);
    return f.data as Uint8Array;
  }

  /** Any int/bool/timestamp Buf widened to the int64 code lane. */
  private _asI64(b: Buf): Buf {
    if (b.dtype === "int64" || b.dtype === "timestamp") return b;
    if (b.dtype === "bool") b = this._cast(b, "int32");
    if (b.dtype === "int32") return this._cast(b, "int64");
    throw new RuntimeError(
      `WASM executor: join key lane ${b.dtype} has no int64 code space`);
  }

  /**
   * TEXT key codes with NULL placeholders zeroed and valid codes checked.
   * A valid row must carry a code in [0, d): anything else is a NAMED error.
   */
  private _joinTextCodes(k: Series, d: number, label: string): Int32Array {
    let codes = k.data as Int32Array;
    const bad = this._firstBadCode(codes, k.validity, d);
    if (bad.row >= 0) {
      throw new ValueError(
        `join ${label} TEXT row ${bad.row} has dictionary code ${bad.code} ` +
        `outside [0, ${d}). Fix: rebuild the column with dictionary_encode ` +
        "so the codes index its own dictionary.");
    }
    if (k.validity !== null && codes.length > 0) {
      const cp = this._bridge.put(codes);
      const vp = this._bridge.put(k.validity);
      const safe = this._bridge.alloc(codes.length * 4, 8);
      if (this._num("nf_zero_invalid_i32", cp, vp, codes.length, safe) !== 0) {
        throw new RuntimeError(
          "WASM executor: join TEXT placeholder cleanup failed");
      }
      codes = this._bridge.i32(safe, codes.length).slice();
    }
    return codes;
  }

  /** Count of build rows per dense key id (int32; counts <= m). */
  private _joinGroupCount(gid: Buf, ng: number): Int32Array {
    const gp = this._putData(gid);
    const cp = this._bridge.alloc(Math.max(ng, 1) * 8, 8);
    if (this._num("nf_group_count_only", gp, gid.data.length, cp, ng) !== 0) {
      throw new RuntimeError("WASM executor: join key count failed");
    }
    const counts = this._bridge.i64(cp, Math.max(ng, 1)).slice(0, ng);
    return this._cast(
      { data: counts, validity: null, dtype: "int64", dictionary: null },
      "int32").data as Int32Array;
  }

  /**
   * nf_join_expand_i32: (probe key id, build range) -> output rows.
   * `probePos[i]` is the dense build id of probe row i (-1 = miss);
   * `counts[p]` is the build row count of id p.
   */
  private _joinExpand(
    probePos: Buf, counts: Int32Array, emitMiss: boolean,
  ): { probe: Buf; pos: Buf; valid: Uint8Array } {
    const n = probePos.data.length;
    const u = counts.length;
    const pp = this._putData(probePos);
    const cp = this._bridge.put(counts);
    const sp = this._bridge.alloc(Math.max(u + 1, 1) * 4, 8);
    const call = (cap: number, op: number, ov: number, vv: number): number =>
      this._num("nf_join_expand_i32", pp, n, cp, u, emitMiss ? 1 : 0, sp,
                op, ov, vv, cap);
    const total = call(0,
      this._bridge.alloc(4, 8), this._bridge.alloc(4, 8),
      this._bridge.alloc(1, 8));
    if (total < 0) {
      throw new RuntimeError(`WASM executor: join expand rc=${total}`);
    }
    const cap = Math.max(total, 1);
    const op = this._bridge.alloc(cap * 4, 8);
    const ov = this._bridge.alloc(cap * 4, 8);
    const vv = this._bridge.alloc(cap, 8);
    const got = call(total, op, ov, vv);
    if (got !== total) {
      throw new RuntimeError(
        `WASM executor: join expand second pass ${got} != ${total}`);
    }
    const mk = (data: TypedData): Buf =>
      ({ data, validity: null, dtype: "int32", dictionary: null });
    return {
      probe: mk(this._bridge.i32(op, total).slice()),
      pos: mk(this._bridge.i32(ov, total).slice()),
      valid: this._bridge.u8v(vv, total).slice(),
    };
  }

  /** A key code column finished back into its original logical lane. */
  private _joinFinishKey(
    name: string, b: Buf, lane: LogicalDType, dict: readonly string[] | null,
    validity: Uint8Array | null = b.validity,
  ): Series {
    if (lane === "text") {
      // Codes are already int32 when the source Buf is text; a composite key
      // carries them as int64, so narrow only that case.
      const c = b.dtype === "text" ? b : this._cast({ ...b, validity }, "int32");
      return new Series(name, "text", c.data as Int32Array, {
        validity, dictionary: dict ?? [],
      });
    }
    if (lane === "bool") {
      const c = this._compareScalar(
        this._cast({ ...b, validity }, "int32"), 0, _CMP_OP["!="], "!=");
      return new Series(name, "bool", c.data, { validity });
    }
    if (lane === "int32") {
      const c = this._cast({ ...b, validity }, "int32");
      return new Series(name, "int32", c.data, { validity });
    }
    if (lane === "timestamp") {
      return new Series(name, "timestamp", b.data, { validity });
    }
    return new Series(name, "int64", b.data, { validity });
  }

  private _joinGeneral(
    leftKeys: Series[], leftValues: Series,
    rightKeys: Series[], rightValues: Series,
    how: string, name?: string,
  ): JoinResult {
    this._bridge.reset();
    const t0 = performance.now();
    const n = leftKeys[0].length;
    const m = rightKeys[0].length;
    const N = n + m;
    if (N > 0x7fffffff) {
      throw new ValueError(
        "join: more than 2^31-1 rows over both sides; positions are int32.");
    }
    const nk = leftKeys.length;

    // --- 0. one int64 code lane per key column, shared by both sides
    const lcols: Buf[] = [], rcols: Buf[] = [];
    const outDicts: (readonly string[] | null)[] = [];
    for (let c = 0; c < nk; c++) {
      const lk = leftKeys[c], rk = rightKeys[c];
      if (lk.dtype === "text") {
        const dl = lk.dictionary ?? [], dr = rk.dictionary ?? [];
        const union = [...new Set([...dl, ...dr])].sort(_cmpCodePoint);
        const rank = new Map(union.map((v, i) => [v, i]));
        const cl = this._joinTextCodes(lk, dl.length, `column ${c} left`);
        const cr = this._joinTextCodes(rk, dr.length, `column ${c} right`);
        const ml = dl.length
          ? this._applyLut(cl, Int32Array.from(dl, (v) => rank.get(v)!))
          : new Int32Array(cl.length);
        const mr = dr.length
          ? this._applyLut(cr, Int32Array.from(dr, (v) => rank.get(v)!))
          : new Int32Array(cr.length);
        lcols.push(this._asI64({
          data: ml, validity: lk.validity, dtype: "int32", dictionary: null,
        }));
        rcols.push(this._asI64({
          data: mr, validity: rk.validity, dtype: "int32", dictionary: null,
        }));
        outDicts.push(union);
      } else {
        lcols.push(this._asI64(this._seriesBuf(lk)));
        rcols.push(this._asI64(this._seriesBuf(rk)));
        outDicts.push(null);
      }
    }

    // --- 1. row validity (a row is a valid key only when every column is)
    const lvalid = this._andAllValidity(
      lcols.map((b) => ({ validity: b.validity, length: n })));
    const rvalid = this._andAllValidity(
      rcols.map((b) => ({ validity: b.validity, length: m })));
    const combValid = lvalid === null && rvalid === null ? null : (() => {
      const v = new Uint8Array(N).fill(1);
      if (lvalid !== null) v.set(lvalid, 0);
      if (rvalid !== null) v.set(rvalid, n);
      return v;
    })();

    // --- 2. combined rows, stable lexicographic sort (values only: invalid
    //        rows may share a group, they are excluded by the masks below)
    const cols = lcols.map((b, c) => this._concatBufs(b, rcols[c]));
    const perm = this._sortKeys(cols.map((b) => ({ ...b, validity: null })));
    const block = this._bridge.alloc(Math.max(N * nk, 1) * 8, 8);
    cols.forEach((b, c) => {
      const g = this._gather(b, perm);
      this._bridge.i64(block + c * N * 8, N).set(g.data as BigInt64Array);
    });

    // --- 3. shared dense key ids over the combined rows
    const gidOff = this._bridge.alloc(Math.max(N, 1) * 4, 8);
    const ukeysOff = this._bridge.alloc(Math.max(N * nk, 1) * 8, 8);
    const ngOff = this._bridge.alloc(8, 8);
    if (this._num("nf_group_id_sorted_i64", block, N, nk, gidOff, ukeysOff,
                  ngOff) !== 0) {
      throw new RuntimeError("WASM executor: join key index failed");
    }
    const ng = Number(this._bridge.i64(ngOff, 1)[0]);
    const gid: Buf = {
      data: this._bridge.i32(gidOff, N).slice(), validity: null,
      dtype: "int32", dictionary: null,
    };

    // --- 4. build rows in the sorted space and their counts per key id
    const side = new Int32Array(N);
    side.fill(1, n);
    const sideSorted = this._gather(
      { data: side, validity: null, dtype: "int32", dictionary: null }, perm);
    let keepB = this._compareScalar(sideSorted, 1, _CMP_OP["=="], "==");
    if (combValid !== null) {
      keepB = this._mask(keepB, this._gather(
        { data: combValid, validity: null, dtype: "bool", dictionary: null },
        perm), "and");
    }
    const buildRows = this._filter(perm, keepB);
    const counts = this._joinGroupCount(this._filter(gid, keepB), ng);

    // --- 5. probe key id in the original probe order (inverse permutation)
    const inv = this._sortKey(perm, false);
    const gidOrig = this._gather(gid, inv);
    const probeGid = this._sliceBuf(gidOrig, 0, n);
    const probePos = lvalid !== null
      ? this._where(this._joinValidBuf(lvalid, n), probeGid,
                    this._constI32(n, -1))
      : probeGid;

    // --- semi / anti: probe rows by match existence, no expansion
    const tag = name ?? leftKeys[0].name;
    if (how === "semi" || how === "anti") {
      const countsBuf: Buf = {
        data: counts, validity: null, dtype: "int32", dictionary: null,
      };
      const has = this._compareScalar(
        this._gather(countsBuf, probeGid), 0, _CMP_OP[">"], ">");
      let keep = has;
      if (lvalid !== null) {
        keep = this._mask(keep, this._joinValidBuf(lvalid, n), "and");
      }
      const keepK = how === "semi"
        ? keep : this._compareScalar(keep, 0, _CMP_OP["=="], "==");
      const keys = leftKeys.map((k, c) => {
        // the SHARED code lane: for TEXT these are union-dictionary ranks
        const b = this._filter(lcols[c], keepK);
        return this._joinFinishKey(k.name, b, k.dtype, outDicts[c]);
      });
      return {
        keys: keys.length === 1 ? keys[0] : keys,
        left: this._finishSeries(leftValues.name,
                                this._filter(this._seriesBuf(leftValues),
                                             keepK)),
        backend: "wasm-join-general", ms: performance.now() - t0,
      };
    }

    // --- 6. expansion (misses kept when one side may be absent)
    const emitMiss = how === "left" || how === "right" || how === "outer";
    const ex = this._joinExpand(probePos, counts, emitMiss);

    // --- 7. primary direction: probe rows preserved (inner / left)
    const lvBuf = this._seriesBuf(leftValues);
    const leftOut = this._gather(lvBuf, ex.probe);
    const rvBuf = this._seriesBuf(rightValues);
    const buildPayload = this._gather(
      rvBuf, this._mapScalar(buildRows, n, "sub"));
    const rightOut = this._where(
      this._joinValidBuf(ex.valid, ex.valid.length),
      buildPayload.data.length
        ? this._gather(buildPayload, ex.pos)
        : this._constI32(ex.pos.data.length, 0),
      this._constI32(ex.pos.data.length, 0));
    const keysOut = (): Series[] => leftKeys.map((k, c) => {
      // the SHARED code lane: for TEXT these are union-dictionary ranks
      const b = this._gather(lcols[c], ex.probe);
      return this._joinFinishKey(k.name, b, k.dtype, outDicts[c]);
    });

    if (how === "inner") {
      const ks = keysOut();
      return {
        keys: ks.length === 1 ? ks[0] : ks,
        left: this._finishSeries(leftValues.name, leftOut),
        right: this._finishSeries(rightValues.name, rightOut),
        backend: "wasm-join-general", ms: performance.now() - t0,
      };
    }
    if (how === "left") {
      const ks = keysOut();
      return {
        keys: ks.length === 1 ? ks[0] : ks,
        left: this._finishSeries(leftValues.name, leftOut),
        right: this._finishSeries(rightValues.name, rightOut),
        valid: this._finishSeries(tag + "#valid", {
          data: ex.valid, validity: null, dtype: "bool", dictionary: null,
        }),
        backend: "wasm-join-general", ms: performance.now() - t0,
      };
    }

    // --- 8. mirror direction for right / outer: build rows as probe
    let mirrorPos = this._sliceBuf(gidOrig, n, m);
    if (rvalid !== null) {
      mirrorPos = this._where(this._joinValidBuf(rvalid, m), mirrorPos,
                              this._constI32(m, -1));
    }
    const keepL = combValid !== null
      ? this._mask(this._compareScalar(sideSorted, 0, _CMP_OP["=="], "=="),
                   this._gather(
                     { data: combValid, validity: null, dtype: "bool",
                       dictionary: null }, perm), "and")
      : this._compareScalar(sideSorted, 0, _CMP_OP["=="], "==");
    const leftRows = this._filter(perm, keepL);
    const countsL = this._joinGroupCount(this._filter(gid, keepL), ng);
    const exM = this._joinExpand(mirrorPos, countsL, true);

    const keysM = rightKeys.map((k, c) => {
      const b = this._gather(rcols[c], exM.probe);
      return this._joinFinishKey(k.name, b, k.dtype, outDicts[c]);
    });
    const leftPayload = this._gather(lvBuf, leftRows);
    const leftM = this._where(
      this._joinValidBuf(exM.valid, exM.valid.length),
      leftPayload.data.length
        ? this._gather(leftPayload, exM.pos)
        : this._constI32(exM.pos.data.length, 0),
      this._constI32(exM.pos.data.length, 0));
    const rightM = this._gather(rvBuf, exM.probe);

    if (how === "right") {
      return {
        keys: keysM.length === 1 ? keysM[0] : keysM,
        left: this._finishSeries(leftValues.name, leftM),
        right: this._finishSeries(rightValues.name, rightM),
        valid: this._finishSeries(tag + "#valid", {
          data: exM.valid, validity: null, dtype: "bool", dictionary: null,
        }),
        backend: "wasm-join-general", ms: performance.now() - t0,
      };
    }

    // --- outer: the left result, then the build-only rows in build order
    const miss = this._compareScalar(
      this._joinValidBuf(exM.valid, exM.valid.length), 0, _CMP_OP["=="], "==");
    const nMiss = this._num("nf_select_count", this._putData(miss),
                            miss.data.length);
    const ksOut = keysOut();
    const keysO = ksOut.map((ks, c) => {
      const km = keysM[c];
      const mv = this._filter(km, miss);
      const merged = this._concatBufs(ks, mv);
      const kv = ks.validity ?? new Uint8Array(ks.data.length).fill(1);
      const mvv = this._selectValid(km.validity, miss)
        ?? new Uint8Array(mv.data.length).fill(1);
      const validity = new Uint8Array(merged.data.length).fill(1);
      validity.set(kv.subarray(0, ks.data.length), 0);
      validity.set(mvv.subarray(0, mv.data.length), ks.data.length);
      return this._joinFinishKey(leftKeys[c].name, merged, leftKeys[c].dtype,
                                 outDicts[c], validity);
    });
    const validO = new Uint8Array(ex.valid.length + nMiss);
    validO.set(ex.valid, 0);
    return {
      keys: keysO.length === 1 ? keysO[0] : keysO,
      left: this._finishSeries(leftValues.name,
                             this._concatBufs(leftOut, this._filter(leftM, miss))),
      right: this._finishSeries(rightValues.name,
                              this._concatBufs(rightOut, this._filter(rightM, miss))),
      valid: this._finishSeries(tag + "#valid", {
        data: validO, validity: null, dtype: "bool", dictionary: null,
      }),
      backend: "wasm-join-general", ms: performance.now() - t0,
    };
  }

  /**
   * Build-probe lookup (Python `nf.lookup`): int32 or int64 keys (both sides
   * one width), unique valid build keys, positions index the SORTED-UNIQUE
   * build order (miss -1), `hit` is True on a match, `k` is the distinct
   * valid build count.
   */
  async lookup(
    build: Series, probe: Series, name?: string,
  ): Promise<LookupResult> {
    for (const [label, s] of [["build", build], ["probe", probe]] as const) {
      if (s.dtype !== "int32" && s.dtype !== "int64") {
        throw new ValueError(
          `lookup ${label} needs int32/int64 keys, got ${s.dtype}`);
      }
    }
    if (build.dtype !== probe.dtype) {
      throw new ValueError(
        `lookup build/probe key widths differ: ${build.dtype} vs ` +
        `${probe.dtype}. Fix: cast both sides to one width.`);
    }
    this._bridge.reset();
    let bb = this._seriesBuf(build);
    if (bb.validity !== null) {
      const m: Buf = { data: bb.validity, validity: null, dtype: "bool",
                       dictionary: null };
      bb = this._filter(bb, m);
    }
    const m = bb.data.length;
    const u = this._uniqueCount(bb);
    if (u.ng !== m) {
      throw new ValueError(
        `lookup: build keys are not unique (${m - u.ng} duplicate rows). ` +
        "Fix: dedupe the build side.");
    }
    const sortedUnique: Buf = { data: u.uniq, validity: null,
                                dtype: bb.dtype, dictionary: null };
    const pos = this._probePositions(sortedUnique, this._seriesBuf(probe));
    const hit = this._hitMask(pos);
    const tag = name ?? probe.name;
    return {
      positions: new Series(tag, "int32", pos),
      hit: new Series(tag, "bool", hit.data),
      k: u.ng,
    };
  }

  /** `pos >= 0` as a bool mask, through the compare kernel (no JS loop). */
  private _hitMask(pos: Int32Array): Buf {
    const posBuf: Buf = {
      data: pos, validity: null, dtype: "int32", dictionary: null,
    };
    const hit = this._compareScalar(posBuf, 0, _CMP_OP[">="], ">=");
    // positions are never NULL, so the hit mask has no sidecar
    return { ...hit, validity: null };
  }

  /** Sorted-unique keys + count, from the existing radix unique kernel. */
  private _uniqueCount(a: Buf): { uniq: Int32Array | BigInt64Array; ng: number } {
    const n = a.data.length;
    const lane = a.dtype === "int64" ? "i64" : "i32";
    const perm = this._bridge.alloc(Math.max(n, 1) * 4, 8);
    const inv = this._bridge.alloc(Math.max(n, 1) * 4, 8);
    const uniq = this._bridge.alloc(Math.max(n, 1) * (lane === "i64" ? 8 : 4), 8);
    const tmpWidth = lane === "i64" ? 8 : 4;
    const t0 = this._bridge.alloc(Math.max(n, 1) * tmpWidth, 8);
    const t1 = this._bridge.alloc(Math.max(n, 1) * tmpWidth, 8);
    const tp = this._bridge.alloc(Math.max(n, 1) * 4, 8);
    const ng = this._num(`nf_unique_inverse_${lane}`,
      this._putData(a), n, uniq, inv, perm, t0, t1, tp);
    return {
      uniq: lane === "i64"
        ? this._bridge.i64(uniq, ng).slice()
        : this._bridge.i32(uniq, ng).slice(),
      ng,
    };
  }

  /** Binary-search probe positions (-1 miss, invalid rows forced to miss). */
  private _probePositions(sortedKeys: Buf, probe: Buf): Int32Array {
    const n = probe.data.length;
    const out = this._bridge.alloc(Math.max(n, 1) * 4, 8);
    if (n === 0) return new Int32Array();
    const lane = probe.dtype === "int64" ? "i64" : "i32";
    const rc = this._num(`nf_bsearch_${lane}`,
      this._putData(sortedKeys), sortedKeys.data.length,
      this._putData(probe), this._putValidity(probe), n, out);
    if (rc !== 0) throw new RuntimeError(`join/lookup probe rc=${rc}`);
    return this._bridge.i32(out, n).slice();
  }

  // ------------------------------------------------------------------ text
  //
  // The five `nf_text_*` kernels take a UTF-8 blob plus int32 offsets, never
  // dictionary codes. The IR node carries decoded values (Python's
  // `ir_text_*` shape), so this encodes them back to the kernel wire.

  /** UTF-8 blob + offsets + validity for one text IR param. */
  private _textBuffers(values: ReadonlyArray<string | null>): {
    data: Uint8Array; offs: Int32Array; valid: Uint8Array;
  } {
    const enc = new TextEncoder();
    const n = values.length;
    const valid = new Uint8Array(n);
    const offs = new Int32Array(n + 1);
    const parts: Uint8Array[] = new Array(n);
    let total = 0;
    for (let i = 0; i < n; i++) {
      const v = values[i];
      const bytes = typeof v === "string" ? enc.encode(v) : new Uint8Array(0);
      if (typeof v === "string") valid[i] = 1;
      parts[i] = bytes;
      total += bytes.length;
      offs[i + 1] = total;
    }
    const data = new Uint8Array(total);
    let at = 0;
    for (const p of parts) {
      data.set(p, at);
      at += p.length;
    }
    return { data, offs, valid };
  }

  /**
   * Decoded strings of a TEXT Buf in the CURRENT row space.
   *
   * A text column is int32 dictionary codes plus the dictionary that built
   * them (preserved by filter/sort/limit/gather), so decoding through the
   * buffer's OWN dictionary can never compare codes across dictionaries. A
   * NULL row never indexes the dictionary; a valid code outside [0, D) is a
   * named error, never an index wrap.
   */
  private _decodedText(a: Buf): (string | null)[] {
    if (a.dtype !== "text") {
      throw new RuntimeError(
        `WASM executor: a text expression needs a TEXT input, got ${a.dtype}`);
    }
    const dict = a.dictionary;
    if (dict === null) {
      throw new RuntimeError(
        "WASM executor: text input carries no dictionary. " +
        "Fix: pass the dictionary with the Series.");
    }
    const d = dict.length;
    const n = a.data.length;
    const codes = a.data as Int32Array;
    const out: (string | null)[] = new Array(n);
    for (let i = 0; i < n; i++) {
      if (a.validity !== null && a.validity[i] === 0) {
        out[i] = null;
        continue;
      }
      const c = codes[i];
      if (c < 0 || c >= d) {
        throw new RuntimeError(
          `WASM executor: text row ${i} has dictionary code ${c} outside ` +
          `[0, ${d}); a valid row must carry a real dictionary code`);
      }
      out[i] = dict[c];
    }
    return out;
  }

  private _textExpr(nd: IRNode, bufs: Map<string, Buf>): Buf {
    let values: ReadonlyArray<string | null>;
    if (nd.inputs.length > 0) {
      // Current row space: the codes and their dictionary come from the
      // input buffer, decoded HERE (execute time), never from the bind-time
      // dictionary order.
      values = this._decodedText(this._get(bufs, nd, nd.inputs[0]));
    } else {
      values = nd.params.values as ReadonlyArray<string | null>;
      if (!Array.isArray(values)) {
        throw new RuntimeError(
          `WASM executor: ${nd.op} values must be a decoded string array`);
      }
    }
    const n = values.length;
    const { data, offs, valid } = this._textBuffers(values);
    const validity = valid.includes(0) ? valid : null;
    const dp = this._bridge.put(data.length > 0 ? data : new Uint8Array(1));
    const op = this._bridge.put(offs);
    if (nd.op === "text_length") {
      const o = this._bridge.alloc(Math.max(n, 1) * 4, 8);
      const rc = this._num("nf_text_length", dp, data.length, op, n, o);
      if (rc !== 0) {
        throw new RuntimeError(`WASM executor: nf_text_length rc=${rc}`);
      }
      return {
        data: this._bridge.i32(o, n).slice(), validity,
        dtype: "int32", dictionary: null,
      };
    }
    const key = nd.op === "text_contains" ? "substr"
      : nd.op === "text_startswith" ? "prefix"
      : nd.op === "text_endswith" ? "suffix" : "key";
    const needle = nd.params[key];
    if (typeof needle !== "string") {
      throw new RuntimeError(
        `WASM executor: ${nd.op} needs a string '${key}', got ${typeof needle}`);
    }
    const nb = new TextEncoder().encode(needle);
    const np = this._bridge.put(nb.length > 0 ? nb : new Uint8Array(1));
    const o = this._bridge.alloc(Math.max(n, 1), 8);
    const rc = this._num(`nf_${nd.op}`, dp, data.length, op, n, np,
                         nb.length, o);
    if (rc !== 0) throw new RuntimeError(`WASM executor: nf_${nd.op} rc=${rc}`);
    const hit = this._bridge.u8v(o, n).slice();
    // 3VL: a NULL row is never a match, whatever the kernel said about the
    // empty placeholder it was given.
    if (validity !== null) {
      for (let i = 0; i < n; i++) if (!valid[i]) hit[i] = 0;
    }
    return { data: hit, validity, dtype: "bool", dictionary: null };
  }

  // ---------------------------------------------------------------- unique

  /**
   * Sorted unique + inverse over int32/int64 keys, the kernel's own widths.
   * `uniq` ascending in the input dtype, `inv` int64 (-1 for invalid rows),
   * `ng` distinct valid count. Mirrors the Python driver's unique_inverse op.
   */
  private _uniqueInverse(a: Buf): {
    uniq: Buf; inv: BigInt64Array; ng: number;
  } {
    if (a.dtype !== "int32" && a.dtype !== "int64") {
      throw new RuntimeError(
        `WASM executor: unique needs int32/int64 keys, got ${a.dtype}`);
    }
    const n = a.data.length;
    if (a.validity !== null) {
      const mask: Buf = {
        data: a.validity, validity: null, dtype: "bool", dictionary: null,
      };
      const compact = this._filter(a, mask);
      const core = this._uniqueInverse(compact);
      const inv = new BigInt64Array(n).fill(-1n);
      let at = 0;
      for (let i = 0; i < n; i++) if (a.validity[i]) inv[i] = core.inv[at++];
      return { uniq: core.uniq, inv, ng: core.ng };
    }
    if (n === 0) {
      return {
        uniq: { ...a, data: a.data.slice(0, 0), validity: null },
        inv: new BigInt64Array(), ng: 0,
      };
    }
    const lane = a.dtype === "int64" ? "i64" : "i32";
    const width = a.dtype === "int64" ? 8 : 4;
    const uniq = this._bridge.alloc(n * width, 8);
    // The Rust inverse codes are int32 (ng <= n <= i32::MAX); the PUBLIC
    // contract is int64, so the widening is an explicit cast kernel.
    const inv32 = this._bridge.alloc(n * 4, 8);
    const perm = this._bridge.alloc(n * 4, 8);
    const t0 = this._bridge.alloc(n * width, 8);
    const t1 = this._bridge.alloc(n * width, 8);
    const tp = this._bridge.alloc(n * 4, 8);
    const ng = this._num(`nf_unique_inverse_${lane}`,
      this._putData(a), n, uniq, inv32, perm, t0, t1, tp);
    const inv64 = this._bridge.alloc(n * 8, 8);
    const rc = this._num("nf_cast_i32_i64", inv32, n, inv64);
    if (rc !== 0) throw new RuntimeError(`WASM executor: unique cast rc=${rc}`);
    return {
      uniq: { data: this._take(a.dtype, uniq, ng), validity: null,
              dtype: a.dtype, dictionary: null },
      inv: this._bridge.i64(inv64, n).slice(),
      ng,
    };
  }

  /** Python `nf.unique` / `Series.unique`: {uniq, inv int64, ng}. */
  async unique(series: Series, name?: string): Promise<UniqueResult> {
    const r = this._uniqueInverse(this._seriesBuf(series));
    const tag = name ?? series.name;
    return {
      uniq: new Series(tag, r.uniq.dtype, r.uniq.data),
      inv: new Series(tag + "#inv", "int64", r.inv),
      ng: r.ng,
    };
  }

  private _constI32(n: number, v: number): Buf {
    const off = this._bridge.alloc(Math.max(n, 1) * 4, 8);
    const view = this._bridge.i32(off, Math.max(n, 1));
    view.fill(v);
    return {
      data: view.subarray(0, n).slice(), validity: null,
      dtype: "int32", dictionary: null,
    };
  }

  private _finishSeries(name: string, b: Buf): Series {
    return new Series(name, b.dtype, b.data, {
      validity: b.validity, dictionary: b.dictionary,
    });
  }

  private _get(bufs: Map<string, Buf>, nd: IRNode, name: string): Buf {
    const b = bufs.get(name);
    if (b === undefined) {
      throw new RuntimeError(`WASM executor: ${nd.op} input '${name}' not bound`);
    }
    return b;
  }
}
