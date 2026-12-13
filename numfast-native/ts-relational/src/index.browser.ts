// Copyright (c) 2026 NumFast
// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Browser entry: same exports as index.ts.
 *
 * The difference is where things come from: the WASM bytes are fetched, and
 * CPU execution runs in a Worker (owner amendment). Until the Worker-backed
 * executor is wired (S7), `app()` resolves without an executor and
 * `toTable()` rejects loudly - it never falls back to a main-thread compute.
 */
import { App } from "./chain.js";

export { App, Chain, RuntimeError, rollingDtype } from "./chain.js";
export { Table } from "./table.js";
export { Series, ValueError } from "./series.js";
export { Expr, c, exprKey, ROLLING_AGG_CODE } from "./expr.js";
export { toNumberSafe, NarrowingError, LOGICAL_DTYPES } from "./dtypes.js";
export * as ir from "./ir.js";

export async function app(): Promise<App> {
  // S7: fetch the kernels WASM, start the CPU Worker and handshake its
  // capability list. No main-thread compute is ever accepted as a fallback.
  return new App(null);
}
