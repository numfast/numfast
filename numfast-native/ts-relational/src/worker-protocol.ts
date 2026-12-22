// Copyright (c) 2026 NumFast
// SPDX-License-Identifier: AGPL-3.0-only
/**
 * The message contract between the main thread and the CPU Worker.
 *
 * Inputs travel by structured clone WITHOUT a transfer list: the Worker gets
 * its own copy, so a Table's snapshot/alias semantics are unchanged on the
 * main thread. Outputs are fresh buffers and are transferred back.
 *
 * Requests are handled in FIFO order by the Worker (one message queue), and
 * every response carries the request id.
 */
import type { LogicalDType } from "./dtypes.js";
import type { GroupAgg } from "./chain.js";
import type { IRNode } from "./ir.js";

/** One column on the wire (plain data, no class instances). */
export interface SeriesWire {
  name: string;
  dtype: LogicalDType;
  data: ArrayBufferView;
  validity: Uint8Array | null;
  dictionary: string[] | null;
}

export interface TableWire {
  columns: SeriesWire[];
}

export interface OutputSpecWire {
  [column: string]: { node: string; dtype: LogicalDType | null };
}

export interface GroupSpecWire {
  keys: string[];
  measures: { name: string; ops: GroupAgg[] }[];
}

export interface JoinWire {
  leftKeys: SeriesWire[];
  leftValues: SeriesWire;
  rightKeys: SeriesWire[];
  rightValues: SeriesWire;
  how: "inner" | "left" | "right" | "outer" | "semi" | "anti";
  name?: string;
}

export interface LookupWire {
  build: SeriesWire;
  probe: SeriesWire;
  name?: string;
}

export interface UniqueWire {
  series: SeriesWire;
  name?: string;
}

/** What the Worker reports after loading the WASM module. */
export interface Capabilities {
  funcCount: number;
  /** Logical operations the executor can run against this artefact. */
  ops: string[];
  /** Observed by the Worker itself, not a preset label. */
  backend?: string;
  runtime?: string;
  abiVersion?: number | null;
  memoryBytes?: number | null;
}

export type WorkerRequest =
  | { id: number; kind: "init"; wasm: ArrayBuffer }
  | { id: number; kind: "execute"; nodes: IRNode[]; outputs: OutputSpecWire;
      dictionaries: [string, string[]][] }
  | { id: number; kind: "register_table"; table: TableWire }
  | { id: number; kind: "release_table"; tableId: number }
  | { id: number; kind: "group"; table?: TableWire; tableId?: number;
      spec: GroupSpecWire }
  | { id: number; kind: "join"; args: JoinWire }
  | { id: number; kind: "lookup"; args: LookupWire }
  | { id: number; kind: "unique"; args: UniqueWire };

/** A request without its id (the executor assigns it). */
export type RequestBody =
  WorkerRequest extends infer R ? (R extends WorkerRequest ? Omit<R, "id"> : never) : never;

/** Errors cross the boundary as data, with the fields the contract names. */
export interface WireError {
  name: string;
  message: string;
  code?: string;
  op?: string;
  cause?: string;
  fix?: string;
}

export type WorkerResponse =
  | { id: number; ok: true; result: unknown }
  | { id: number; ok: false; error: WireError };

export function wireError(e: unknown): WireError {
  const err = e as Error & { code?: string; op?: string; fix?: string };
  const out: WireError = {
    name: err?.name ?? "Error",
    message: err?.message ?? String(e),
  };
  if (err?.code !== undefined) out.code = String(err.code);
  if (err?.op !== undefined) out.op = String(err.op);
  if (err?.cause !== undefined) out.cause = String(err.cause);
  if (err?.fix !== undefined) out.fix = String(err.fix);
  return out;
}
