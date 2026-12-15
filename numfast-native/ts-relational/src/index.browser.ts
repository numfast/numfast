// Copyright (c) 2026 NumFast
// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Browser entry: the same relational runtime, with all CPU execution in a
 * Web Worker (owner amendment: no main-thread compute in the Browser).
 *
 * `app()` starts one Worker per App, hands it the WASM bytes, waits for the
 * capability handshake and returns the expression factory. The module-level
 * `join`/`lookup` use one lazily started shared Worker (`closeShared()` ends
 * it), mirroring Python's module-level functions.
 */
import { App } from "./chain.js";
import { BrowserExecutor } from "./browser-executor.js";
import type { JoinOptions, JoinResult, LookupResult, UniqueResult } from "./executor.js";
import type { Series } from "./series.js";

export { App, Chain, RuntimeError, rollingDtype } from "./chain.js";
export { Table } from "./table.js";
export { Series, ValueError } from "./series.js";
export { Expr, c, exprKey, ROLLING_AGG_CODE } from "./expr.js";
export { toNumberSafe, NarrowingError, LOGICAL_DTYPES } from "./dtypes.js";
export { WasmExecutor } from "./executor.js";
export { BrowserExecutor } from "./browser-executor.js";
export type { ExecContext, Executor, GroupAgg, GroupSpec } from "./chain.js";
export type {
  JoinOptions, JoinResult, KernelApi, LookupResult, OutputSpec, UniqueResult,
} from "./executor.js";
export type {
  Capabilities, SeriesWire, TableWire, WorkerRequest, WorkerResponse,
} from "./worker-protocol.js";
export * as ir from "./ir.js";

export interface BrowserOptions {
  /** An existing Worker (tests, custom bundling). */
  worker?: Worker;
  /** URL of the compiled `worker.js` (default: next to this module). */
  workerUrl?: string | URL;
  /** The WASM bytes; fetched from `wasmUrl` when omitted. */
  wasm?: ArrayBuffer | Uint8Array;
  /** URL of `numfast_native.wasm` (default: `@numfast/kernels` `wasmPath()`). */
  wasmUrl?: string | URL;
}

let _shared: Promise<BrowserExecutor> | null = null;

async function createExecutor(opts: BrowserOptions): Promise<BrowserExecutor> {
  const own = opts.worker === undefined;
  const worker = opts.worker ?? new Worker(
    opts.workerUrl ?? new URL("./worker.js", import.meta.url),
    { type: "module" });
  try {
    const wasm = opts.wasm ?? await (await fetch(
      opts.wasmUrl ?? await defaultWasmUrl())).arrayBuffer();
    return await BrowserExecutor.start(worker, wasm);
  } catch (e) {
    // never leave a Worker we created running after a failed start
    if (own) worker.terminate();
    throw e;
  }
}

async function defaultWasmUrl(): Promise<string> {
  const kernels = await import("@numfast/kernels");
  return kernels.wasmPath();
}

/**
 * Start the Browser runtime: one Worker, WASM loaded there, capability
 * handshake completed. Async by contract.
 */
export async function app(opts: BrowserOptions = {}): Promise<App> {
  return new App(await createExecutor(opts));
}

function shared(opts: BrowserOptions): Promise<BrowserExecutor> {
  // Deliberately its OWN options: never reuses an App's Worker (that would
  // overwrite its onmessage and strand its pending requests).
  if (_shared === null) {
    const pending = createExecutor(opts);
    _shared = pending;
    // One failed start must not poison every later call: clear the slot so
    // the next join/lookup can retry.
    pending.catch(() => {
      if (_shared === pending) _shared = null;
    });
  }
  return _shared;
}

/** Join through the shared Worker (Python `nf.join` shape). */
export async function join(
  leftKeys: Series, leftValues: Series,
  rightKeys: Series, rightValues: Series,
  opts: JoinOptions & BrowserOptions = {},
): Promise<JoinResult> {
  return (await shared(opts)).join(leftKeys, leftValues, rightKeys, rightValues,
    { how: opts.how, name: opts.name });
}

/** Lookup through the shared Worker (Python `nf.lookup` shape). */
export async function lookup(
  build: Series, probe: Series, name?: string,
  opts: BrowserOptions = {},
): Promise<LookupResult> {
  return (await shared(opts)).lookup(build, probe, name);
}

/** Unique through the shared Worker (Python `nf.unique` shape). */
export async function unique(
  series: Series, name?: string,
  opts: BrowserOptions = {},
): Promise<UniqueResult> {
  return (await shared(opts)).unique(series, name);
}

/** Terminate the shared Worker used by `join`/`lookup`/`unique`. */
export async function closeShared(): Promise<void> {
  const pending = _shared;
  _shared = null;
  if (pending === null) return;
  try {
    (await pending).close();
  } catch {
    // it never started: nothing to close
  }
}
