// Copyright (c) 2026 NumFast
// SPDX-License-Identifier: AGPL-3.0-only
/** One typed column: values plus the validity sidecar (design section D). */
import { bufferCtor, type LogicalDType } from "./dtypes.js";

export type TypedData =
  | Int32Array | BigInt64Array | Float32Array | Float64Array | Uint8Array;

export interface SeriesOptions {
  /** null = all valid. 0 = NULL, 1 = present, one byte per row. */
  validity?: Uint8Array | null;
  /** text only: the dictionary the int32 codes index. */
  dictionary?: readonly string[] | null;
  /** fixed-point contract for float64 (ir_series params). */
  scale?: number;
  offset?: number;
}

export class Series {
  readonly name: string;
  readonly dtype: LogicalDType;
  readonly data: TypedData;
  readonly validity: Uint8Array | null;
  readonly dictionary: readonly string[] | null;
  readonly scale: number;
  readonly offset: number;

  constructor(name: string, dtype: LogicalDType, data: TypedData,
              opts: SeriesOptions = {}) {
    if (!name) throw new ValueError("series needs a non-empty name");
    const want = bufferCtor(dtype);
    if (data.constructor !== want) {
      throw new TypeError(
        `series '${name}': dtype ${dtype} needs a ${want.name}, got ` +
        `${data.constructor.name}`);
    }
    const validity = opts.validity ?? null;
    if (validity !== null && validity.length !== data.length) {
      throw new ValueError(
        `series '${name}': validity length ${validity.length} != data ${data.length}`);
    }
    if (dtype === "text") {
      const dict = opts.dictionary ?? null;
      if (dict === null) throw new ValueError(`text series '${name}' needs a dictionary`);
      for (let i = 0; i < data.length; i++) {
        if (validity === null || validity[i]) {
          const code = (data as Int32Array)[i];
          if (code < 0 || code >= dict.length) {
            throw new ValueError(`text series '${name}': code ${code} outside dictionary`);
          }
        }
      }
      this.dictionary = dict;
    } else {
      this.dictionary = null;
    }
    this.name = name;
    this.dtype = dtype;
    this.data = data;
    this.validity = validity;
    this.scale = opts.scale ?? 1;
    this.offset = opts.offset ?? 0;
  }

  get length(): number { return this.data.length; }

  isValid(i: number): boolean {
    return this.validity === null || this.validity[i] !== 0;
  }

  /** One logical value; null for NULL (never NaN-as-NULL). */
  get(i: number): number | bigint | boolean | string | null {
    if (!this.isValid(i)) return null;
    if (this.dtype === "bool") return (this.data as Uint8Array)[i] !== 0;
    if (this.dtype === "text") {
      return (this.dictionary as string[])[(this.data as Int32Array)[i]];
    }
    return this.data[i];
  }

  /** Snapshot copy: buffers are independent of this Series. */
  copy(): Series {
    const data = this.data.slice() as TypedData;
    const validity = this.validity === null ? null : this.validity.slice();
    return new Series(this.name, this.dtype, data, {
      validity,
      dictionary: this.dictionary === null ? null : [...this.dictionary],
      scale: this.scale,
      offset: this.offset,
    });
  }

  /** Infer the logical dtype of a plain JS array (NaN stays a valid value). */
  static dtypeOf(values: readonly unknown[]): LogicalDType {
    let hasBig = false, hasFloat = false, hasStr = false, hasBool = false, hasInt = false;
    for (const v of values) {
      if (v === null) continue;
      if (typeof v === "bigint") hasBig = true;
      else if (typeof v === "boolean") hasBool = true;
      else if (typeof v === "string") hasStr = true;
      else if (typeof v === "number") {
        if (Number.isInteger(v)) hasInt = true; else hasFloat = true;
      } else throw new TypeError(`series: unsupported value ${String(v)}`);
    }
    if (hasStr) return "text";
    if (hasBig) return "int64";
    if (hasFloat) return "float64";
    if (hasBool && !hasInt) return "bool";
    return "int32";
  }
}

export class ValueError extends Error {
  constructor(message: string) { super(message); this.name = "ValueError"; }
}
