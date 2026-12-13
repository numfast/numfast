// Copyright (c) 2026 NumFast
// SPDX-License-Identifier: AGPL-3.0-only
/** Logical dtype contract and the typed-array mapping (design section D). */

export type LogicalDType =
  | "int32" | "int64" | "float32" | "float64" | "bool" | "text";

export const LOGICAL_DTYPES: readonly LogicalDType[] = [
  "int32", "int64", "float32", "float64", "bool", "text",
] as const;

export const NUMERIC_DTYPES: readonly LogicalDType[] = [
  "int32", "int64", "float32", "float64",
] as const;

export function isNumeric(d: LogicalDType): boolean {
  return (NUMERIC_DTYPES as readonly string[]).includes(d);
}

/** Constructor of the value buffer for a logical dtype (text: dictionary codes). */
export function bufferCtor(d: LogicalDType):
  | Int32ArrayConstructor | BigInt64ArrayConstructor | Float32ArrayConstructor
  | Float64ArrayConstructor | Uint8ArrayConstructor {
  switch (d) {
    case "int32": return Int32Array;
    case "int64": return BigInt64Array;
    case "float32": return Float32Array;
    case "float64": return Float64Array;
    case "bool": return Uint8Array;
    case "text": return Int32Array; // dictionary codes
  }
}

export class NarrowingError extends RangeError {
  constructor(v: bigint) {
    super(`int64 value ${v} does not fit a JS number exactly (|v| > 2^53). ` +
          "Fix: keep it as bigint or narrow deliberately.");
    this.name = "NarrowingError";
  }
}

/** int64 -> number ONLY when exact; never narrows silently (owner decision 2). */
export function toNumberSafe(v: bigint): number {
  if (v > 9007199254740991n || v < -9007199254740991n) throw new NarrowingError(v);
  return Number(v);
}
