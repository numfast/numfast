// Copyright (c) 2026 NumFast
// SPDX-License-Identifier: AGPL-3.0-only
/** Node entry: the relational runtime over the shared WASM kernels. */
import { App } from "./chain.js";
import { WasmExecutor } from "./executor.js";

export { App, Chain, RuntimeError, rollingDtype } from "./chain.js";
export { Table } from "./table.js";
export { Series, ValueError } from "./series.js";
export { Expr, c, exprKey, ROLLING_AGG_CODE } from "./expr.js";
export { toNumberSafe, NarrowingError, LOGICAL_DTYPES } from "./dtypes.js";
export { WasmExecutor } from "./executor.js";
export type { ExecContext, Executor, GroupAgg, GroupSpec } from "./chain.js";
export type { KernelApi, OutputSpec } from "./executor.js";
export * as ir from "./ir.js";

/**
 * Create the expression factory. Async by contract (owner decision 3):
 * loads the WASM kernels and wires the Node WasmExecutor.
 */
export async function app(): Promise<App> {
  const { loadKernels, mapI32, mapScalarI32 } = await import("@numfast/kernels");
  const bridge = await loadKernels();
  return new App(new WasmExecutor(bridge, { mapI32, mapScalarI32 }));
}
