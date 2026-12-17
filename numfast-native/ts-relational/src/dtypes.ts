// Copyright (c) 2026 NumFast
// SPDX-License-Identifier: AGPL-3.0-only
/** Logical dtype contract and the typed-array mapping (design section D).
 *
 * `timestamp` (S14 Block 3) is a calendar instant stored as int64
 * microseconds since the epoch, naive. Its engine lane is int64; the label
 * exists so the boundary can restore datetime64 and the chain can refuse
 * arithmetic an instant has no meaning for. The unit is recorded in the
 * Series metadata (v1: always "us").
 */

export type LogicalDType =
  | "int32" | "int64" | "float32" | "float64" | "bool" | "text" | "timestamp";

export const LOGICAL_DTYPES: readonly LogicalDType[] = [
  "int32", "int64", "float32", "float64", "bool", "text", "timestamp",
] as const;

export const NUMERIC_DTYPES: readonly LogicalDType[] = [
  "int32", "int64", "float32", "float64",
] as const;

export function isNumeric(d: LogicalDType): boolean {
  return (NUMERIC_DTYPES as readonly string[]).includes(d);
}

/** The engine lane a logical dtype executes in (timestamp is int64). */
export function physicalLane(d: LogicalDType): LogicalDType {
  return d === "timestamp" ? "int64" : d;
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
    case "timestamp": return BigInt64Array; // int64 microseconds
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
