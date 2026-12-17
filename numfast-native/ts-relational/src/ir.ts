// Copyright (c) 2026 NumFast
// SPDX-License-Identifier: AGPL-3.0-only
/**
 * The shared IR vocabulary, TS side.
 *
 * The node shapes are Python's (`Semantic/IR/_lib/nodes.py`); this module only
 * re-expresses them with TS types plus a canonical form and a validator driven
 * by the checked-in `ir_spec.json` contract. It is NOT a second IR: both
 * runtimes emit the same `{op, inputs, params, out}` dictionaries and the
 * cross-language test compares their canonical forms.
 */
import rawSpec from "./ir_spec.json" with { type: "json" };

export type DType = "int32" | "int64" | "float32" | "float64" | "bool" | "text" | "timestamp";

export interface IRNode {
  op: string;
  inputs: string[];
  params: Record<string, unknown>;
  out: string;
}

export interface ParamSpec {
  type: "buffer" | "enum" | "number" | "int" | "bool" | "scalar" | "bool[]";
  values?: Array<string | number>;
  required?: boolean;
  default?: unknown;
}

export interface OpSpec {
  inputs: number | "none" | "1+" | "1-2";
  params: Record<string, ParamSpec>;
}

export interface IRSpec {
  ir_version: number;
  ops: Record<string, OpSpec>;
}

export const IR_SPEC = rawSpec as unknown as IRSpec;
export const IR_VERSION = IR_SPEC.ir_version;

export class IRValidationError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "IRValidationError";
  }
}

// ------------------------------------------------------------ constructors

export function irSeries(
  out: string, values: ArrayBufferView | number[], dtype: DType = "int32",
  validity: ArrayBufferView | number[] | null = null,
  scale = 1, offset = 0,
): IRNode {
  const params: Record<string, unknown> = { values, dtype };
  if (validity !== null) params.validity = validity;
  if (scale !== 1 || offset !== 0) {
    params.scale = scale;
    params.offset = offset;
  }
  return { op: "series", inputs: [], params, out };
}

export type MapFn = "add" | "sub" | "mul" | "div" | "pow" | "floor_div" | "mod";
export type CmpOp = "==" | "!=" | "<" | "<=" | ">" | ">=";
export type MaskOp = "and" | "or" | "not";
export type ReduceOp = "sum" | "count" | "mean" | "min" | "max" | "var" | "std" | "median";

export function irMap(out: string, inp: string, fn: MapFn = "mul",
                      value: number | string | boolean | bigint = 1): IRNode {
  if (typeof value === "string") {
    return { op: "map", inputs: [inp, value], params: { fn }, out };
  }
  return { op: "map", inputs: [inp], params: { fn, value }, out };
}

/**
 * Explicit lane cast of one series (S14 arithmetic-promotion contract): the
 * frontend promotes an operand to the lane an op needs instead of letting
 * `map` truncate to its left operand. The kernels are the Rust `nf_cast_*`
 * exports (NumPy astype semantics); TEXT is refused by the executor because
 * a text column is int32 dictionary CODES - ranks, not values.
 */
export function irCast(out: string, inp: string, dtype: DType): IRNode {
  if (dtype === "text") {
    throw new IRValidationError(
      "cast to TEXT has no kernel: text is a dictionary lane, not a value lane");
  }
  return { op: "cast", inputs: [inp], params: { dtype }, out };
}

export function irCompare(out: string, left: string,
                          right: number | string | boolean | bigint | null,
                          op: CmpOp = "=="): IRNode {
  if (typeof right === "string") {
    return { op: "compare", inputs: [left, right], params: { op }, out };
  }
  return { op: "compare", inputs: [left], params: { op, value: right }, out };
}

export function irMask(out: string, a: string, b: string | null = null,
                       op: MaskOp = "and"): IRNode {
  if (op === "not") {
    if (b !== null) throw new IRValidationError("mask 'not' takes a single input");
    return { op: "mask", inputs: [a], params: { op }, out };
  }
  if (typeof b !== "string") {
    throw new IRValidationError(`mask '${op}' needs two masks`);
  }
  return { op: "mask", inputs: [a, b], params: { op }, out };
}

export function irWhere(out: string, mask: string, t: string, f: string): IRNode {
  return { op: "where", inputs: [mask, t, f], params: {}, out };
}

export function irFilter(out: string, values: string, mask: string): IRNode {
  return { op: "filter", inputs: [values, mask], params: {}, out };
}

export function irGather(out: string, values: string, indices: string): IRNode {
  return { op: "gather", inputs: [values, indices], params: {}, out };
}

/**
 * Validity as a value (Python `ir_is_null`): True exactly where the input row
 * is NULL, as an ordinary fully-valid boolean. The output has NO validity
 * sidecar - a NULL input row answers True, never UNKNOWN - so the result is
 * usable in `filter`, `not_()` and after any row-space change.
 */
export function irIsNull(out: string, values: string): IRNode {
  if (!values) throw new IRValidationError("is_null needs an input series name");
  return { op: "is_null", inputs: [values], params: {}, out };
}

export type DatetimeComponent =
  "year" | "month" | "day" | "hour" | "minute" | "second";

//: Calendar fields, mirroring Semantic/IR DATETIME_COMPONENTS.
export const DATETIME_COMPONENTS: readonly DatetimeComponent[] = [
  "year", "month", "day", "hour", "minute", "second",
] as const;

/**
 * Calendar field of a timestamp column -> int64 (Python `ir_datetime_extract`).
 *
 * The input is a timestamp series (int64 microseconds since the epoch,
 * naive); the answer is a plain int64 column. NULL rows stay NULL: the
 * output validity is the input's. Negative instants use floor arithmetic,
 * never truncation (S14_B3_DATETIME_CONTRACT.md section 5).
 */
export function irDatetimeExtract(out: string, inp: string,
                                  component: DatetimeComponent = "year"): IRNode {
  if (!DATETIME_COMPONENTS.includes(component)) {
    throw new IRValidationError(
      `unknown datetime component '${component}': use one of ` +
      DATETIME_COMPONENTS.join(","));
  }
  if (!inp) throw new IRValidationError("datetime_extract needs an input series name");
  return { op: "datetime_extract", inputs: [inp],
           params: { component }, out };
}

export function irSort(out: string, keys: string[],
                       descending: boolean | boolean[] = false): IRNode {
  if (keys.length === 0) throw new IRValidationError("sort needs >=1 key series");
  // Strict bools, exactly like Python ir_sort (nodes.py): no implicit
  // coercion of 0/1/"" - a flag that is not a bool is a NAMED error.
  let desc: boolean[];
  if (typeof descending === "boolean") {
    desc = keys.map(() => descending);
  } else if (Array.isArray(descending)) {
    if (descending.length !== keys.length) {
      throw new IRValidationError(
        `sort descending must be bool or per-key bools for ${keys.length} keys, ` +
        `got ${descending.length} flags`);
    }
    descending.forEach((d, i) => {
      if (typeof d !== "boolean") {
        throw new IRValidationError(
          `sort descending[${i}] must be a bool, got ${String(d)} ` +
          `(${typeof d})`);
      }
    });
    desc = [...descending];
  } else {
    throw new IRValidationError(
      `sort descending must be bool or per-key bools for ${keys.length} keys, ` +
      `got ${String(descending)}`);
  }
  return { op: "sort", inputs: [...keys], params: { descending: desc }, out };
}

export function irSlice(out: string, values: string, limit: number | null = null,
                        offset = 0): IRNode {
  return { op: "slice", inputs: [values], params: { limit, offset }, out };
}

export function irReduce(out: string, inp: string, op: ReduceOp = "sum",
                         skipna = false, ddof = 0): IRNode {
  return { op: "reduce", inputs: [inp], params: { op, skipna, ddof }, out };
}

export function irCumsum(out: string, inp: string): IRNode {
  return { op: "cumsum", inputs: [inp], params: {}, out };
}

export function irShift(out: string, inp: string, periods: number): IRNode {
  return { op: "shift", inputs: [inp], params: { periods }, out };
}

export function irRollingSum(out: string, inp: string, window: number,
                             minPeriods: number): IRNode {
  return { op: "rolling_sum", inputs: [inp],
           params: { window, min_periods: minPeriods }, out };
}

export type TextOp = "length" | "contains" | "startswith" | "endswith" | "equals";

//: text op -> [IR op, needle param name] (Python nodes.TEXT_OP_NODE family).
const _TEXT_OP: Record<TextOp, [string, string | null]> = {
  length: ["text_length", null],
  contains: ["text_contains", "substr"],
  startswith: ["text_startswith", "prefix"],
  endswith: ["text_endswith", "suffix"],
  equals: ["text_equals", "key"],
};

/**
 * TEXT expression node, the Python shape (`ir_text_*` in nodes.py): decoded
 * values travel in `params.values` (null = NULL, never a sentinel) and the
 * needle is the op's scalar param. Every op is an exact code-point operation;
 * no collation is defined.
 */
/** TEXT expression over embedded values (legacy IR shape, no input node). */
export function irText(out: string, values: ReadonlyArray<string | null>,
                       fn: TextOp, needle?: string): IRNode {
  const spec = _TEXT_OP[fn];
  if (spec === undefined) throw new IRValidationError(`unknown text op '${fn}'`);
  const [op, key] = spec;
  const params: Record<string, unknown> = { values: [...values] };
  if (key !== null) {
    if (typeof needle !== "string") {
      throw new IRValidationError(`text ${fn} needs a string needle`);
    }
    params[key] = needle;
  }
  return { op, inputs: [], params, out };
}

/**
 * TEXT expression over an INPUT node (the current-row-space shape): the
 * values are resolved at execute time from `inp` (a text_decode or any TEXT
 * node), never embedded at bind time. The needle is the op's scalar param.
 */
export function irTextOn(out: string, inp: string, fn: TextOp,
                         needle?: string): IRNode {
  const spec = _TEXT_OP[fn];
  if (spec === undefined) throw new IRValidationError(`unknown text op '${fn}'`);
  const [op, key] = spec;
  const params: Record<string, unknown> = {};
  if (key !== null) {
    if (typeof needle !== "string") {
      throw new IRValidationError(`text ${fn} needs a string needle`);
    }
    params[key] = needle;
  }
  return { op, inputs: [inp], params, out };
}

/**
 * Dictionary codes -> TEXT in the current row space (the shared
 * materialization node). The browser executor is a passthrough: codes and
 * dictionary stay together and text expressions decode at execute time.
 */
export function irTextDecode(out: string, codes: string,
                            dictionary: readonly string[]): IRNode {
  return { op: "text_decode", inputs: [codes],
           params: { dictionary: [...dictionary] }, out };
}

/** Sorted unique + inverse over int32/int64 keys (Python `ir_unique_inverse`). */
export function irUniqueInverse(out: string, inp: string): IRNode {
  return { op: "unique_inverse", inputs: [inp], params: {}, out };
}

/**
 * Dictionary membership over int32 codes (Python `ir_isin`).
 *
 * `codes` is a TEXT column's int32 dictionary codes in the current row space,
 * `d` the dictionary length, `ranks` the ascending unique dictionary ranks of
 * the needles. Params are O(K) ints: the executor builds the D-entry LUT.
 */
export function irIsin(out: string, codes: string, d: number, ranks: number[]): IRNode {
  if (typeof codes !== "string" || codes.length === 0) {
    throw new IRValidationError("isin input must be a non-empty series name");
  }
  if (!Number.isInteger(d) || d < 0) {
    throw new IRValidationError(`isin d must be an int >= 0, got ${String(d)}`);
  }
  let prev = -1;
  for (const r of ranks) {
    if (!Number.isInteger(r)) {
      throw new IRValidationError(`isin ranks must be ints, got ${String(r)}`);
    }
    if (r <= prev) {
      throw new IRValidationError(
        `isin ranks must be strictly ascending and unique, got [${ranks.join(",")}]`);
    }
    if (r >= d) {
      throw new IRValidationError(
        `isin rank ${r} is outside the dictionary (d=${d})`);
    }
    prev = r;
  }
  return { op: "isin", inputs: [codes], params: { d, ranks: [...ranks] }, out };
}

/** agg: 0 sum, 1 mean, 2 min, 3 max, 4 stddev (ABI v2 typed codes). */
export function irRollingAgg(out: string, inp: string, agg: number,
                             window: number, minPeriods: number,
                             partition: string | null = null): IRNode {
  const inputs = partition === null ? [inp] : [inp, partition];
  const params: Record<string, unknown> = { agg, window, min_periods: minPeriods };
  if (partition !== null) params.partition = true;
  return { op: "rolling_agg", inputs, params, out };
}

/** Expanding aggregate: window [0, i]; the same agg codes as rolling. */
export function irExpandingAgg(out: string, inp: string, agg: number,
                               minPeriods: number,
                               partition: string | null = null): IRNode {
  const inputs = partition === null ? [inp] : [inp, partition];
  const params: Record<string, unknown> = { agg, min_periods: minPeriods };
  if (partition !== null) params.partition = true;
  return { op: "expanding_agg", inputs, params, out };
}

/** Exponentially weighted mean (alpha in (0,1], adjust, min_periods). */
export function irEwmAgg(out: string, inp: string, alpha: number,
                         adjust: boolean, minPeriods: number): IRNode {
  return { op: "ewm_agg", inputs: [inp],
           params: { alpha, adjust, min_periods: minPeriods }, out };
}

// ------------------------------------------------------- canonical form

// `number` is allowed in Canon only for buffer SHAPE (exact small ints that
// Python also emits as JSON numbers); canonicalParam never returns a raw
// number for a param value - numbers become "i:.." / "f64:.." strings.
export type Canon =
  | null | boolean | number | string
  | Canon[]
  | { [k: string]: Canon };

const _B64 = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

function b64(bytes: Uint8Array): string {
  let out = "";
  for (let i = 0; i < bytes.length; i += 3) {
    const b0 = bytes[i];
    const b1 = i + 1 < bytes.length ? bytes[i + 1] : 0;
    const b2 = i + 2 < bytes.length ? bytes[i + 2] : 0;
    out += _B64[b0 >> 2];
    out += _B64[((b0 & 3) << 4) | (b1 >> 4)];
    out += i + 1 < bytes.length ? _B64[((b1 & 15) << 2) | (b2 >> 6)] : "=";
    out += i + 2 < bytes.length ? _B64[b2 & 63] : "=";
  }
  return out;
}

//: TS typed array -> canonical dtype name, identical to numpy's dtype names.
const _ARRAY_DTYPE: Record<string, string> = {
  Int8Array: "int8", Uint8Array: "uint8",
  Int16Array: "int16", Uint16Array: "uint16",
  Int32Array: "int32", Uint32Array: "uint32",
  BigInt64Array: "int64", BigUint64Array: "uint64",
  Float32Array: "float32", Float64Array: "float64",
};

function typedBytes(v: ArrayBufferView): { dtype: string; shape: number[]; b64: string } {
  const name = v.constructor.name;
  const dtype = _ARRAY_DTYPE[name];
  if (dtype === undefined) throw new IRValidationError(`no canonical dtype for ${name}`);
  const len = (v as unknown as { length: number }).length;
  return {
    dtype,
    shape: [len],
    b64: b64(new Uint8Array(v.buffer, v.byteOffset, v.byteLength)),
  };
}

const _F64 = new Float64Array(1);
const _U64 = new BigUint64Array(_F64.buffer);

function numberCanon(n: number): Canon {
  if (Number.isNaN(n)) return "NaN";
  if (n === Infinity) return "Inf";
  if (n === -Infinity) return "-Inf";
  if (Object.is(n, -0)) return "f64:8000000000000000";
  // Python's canonical bound is `abs(f) <= 2**53` (inclusive), not
  // Number.MAX_SAFE_INTEGER: 2**53 itself is an integer there.
  if (Number.isInteger(n) && Math.abs(n) <= 9007199254740992) {
    return `i:${n}`;
  }
  _F64[0] = n;
  return `f64:${_U64[0].toString(16).padStart(16, "0")}`;
}

/** Canonicalize one param value: buffers by dtype+shape+base64 bytes. */
export function canonicalParam(v: unknown): Canon {
  if (v === null || v === undefined) return null;
  if (typeof v === "boolean") return v;
  if (typeof v === "string") return v;
  if (typeof v === "bigint") return `i:${v}`;
  if (typeof v === "number") return numberCanon(v);
  if (ArrayBuffer.isView(v)) return typedBytes(v);
  if (Array.isArray(v)) return v.map(canonicalParam);
  if (typeof v === "object") {
    const obj = v as Record<string, unknown>;
    const keys = Object.keys(obj).sort();
    const out: { [k: string]: Canon } = {};
    for (const k of keys) out[k] = canonicalParam(obj[k]);
    return out;
  }
  return String(v);
}

export interface CanonNode {
  op: string;
  inputs: string[];
  params: { [k: string]: Canon };
  out: string;
}

/**
 * The cross-language comparison form.
 *
 * - `out` ids are renamed in node order (`n0`, `n1`, ...): they are per-chain
 *   counters in the real IR, so two runtimes can never agree on them;
 * - `inputs` references are rewritten together with the renames;
 * - params are canonicalized (buffers by bytes, scalars by the rules above);
 * - object keys are sorted by construction.
 */
export function canonicalIR(nodes: IRNode[]): CanonNode[] {
  const rename = new Map<string, string>();
  nodes.forEach((nd, i) => rename.set(nd.out, `n${i}`));
  return nodes.map((nd, i) => {
    const params: { [k: string]: Canon } = {};
    for (const k of Object.keys(nd.params).sort()) {
      params[k] = canonicalParam(nd.params[k]);
    }
    return {
      op: nd.op,
      inputs: nd.inputs.map((inp) => {
        const r = rename.get(inp);
        if (r === undefined) {
          throw new IRValidationError(`node ${nd.out}: input ${inp} is not defined earlier`);
        }
        return r;
      }),
      params,
      out: `n${i}`,
    };
  });
}

// ------------------------------------------------------------ validation

/** Validate a node list against the checked-in spec. Throws on any violation. */
export function validateIR(nodes: IRNode[]): void {
  const defined = new Set<string>();
  for (const nd of nodes) {
    const spec = IR_SPEC.ops[nd.op];
    if (!spec) {
      throw new IRValidationError(
        `unknown IR op '${nd.op}' for ir_version ${IR_VERSION}`);
    }
    const n = nd.inputs.length;
    const arity = spec.inputs;
    const range = typeof arity === "string" ? /^(\d+)-(\d+)$/.exec(arity) : null;
    const arityOk = arity === "none" ? n === 0
      : arity === "1+" ? n >= 1
      : range !== null ? (n >= Number(range[1]) && n <= Number(range[2]))
      : n === arity;
    if (!arityOk) {
      throw new IRValidationError(
        `${nd.op}: ${n} inputs, spec says ${String(arity)}`);
    }
    for (const inp of nd.inputs) {
      if (!defined.has(inp)) {
        throw new IRValidationError(`${nd.op}: input ${inp} is not defined earlier`);
      }
    }
    for (const [name, ps] of Object.entries(spec.params)) {
      const present = Object.prototype.hasOwnProperty.call(nd.params, name);
      if (!present) {
        if (ps.required) {
          throw new IRValidationError(`${nd.op}: missing required param '${name}'`);
        }
        continue;
      }
      const v = nd.params[name];
      if (ps.type === "enum" && !(ps.values as unknown[]).includes(v as never)) {
        throw new IRValidationError(
          `${nd.op}: param '${name}' = ${String(v)} not in ${JSON.stringify(ps.values)}`);
      }
      if (ps.type === "bool[]"
          && (!Array.isArray(v) || v.some((x) => typeof x !== "boolean"))) {
        // Same strict rule as Python ir_sort: 0/1 is not a bool.
        throw new IRValidationError(
          `${nd.op}: param '${name}' must be an array of bools, got ` +
          JSON.stringify(v));
      }
    }
    for (const name of Object.keys(nd.params)) {
      if (!(name in spec.params)) {
        throw new IRValidationError(`${nd.op}: undeclared param '${name}'`);
      }
    }
    defined.add(nd.out);
  }
}
