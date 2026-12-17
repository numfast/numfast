// Copyright (c) 2026 NumFast
// SPDX-License-Identifier: AGPL-3.0-only
/** Node entry: the relational runtime over the shared WASM kernels. */
import { App } from "./chain.js";
import { WasmExecutor } from "./executor.js";
import type { JoinOptions, JoinResult, LookupResult, UniqueResult } from "./executor.js";
import type { Series } from "./series.js";

export { App, Chain, RuntimeError, rollingDtype } from "./chain.js";
export { Table } from "./table.js";
export { Series, ValueError } from "./series.js";
export { Expr, c, exprKey, ROLLING_AGG_CODE } from "./expr.js";
export { toNumberSafe, NarrowingError, LOGICAL_DTYPES } from "./dtypes.js";
export { WasmExecutor } from "./executor.js";
export type { ExecContext, Executor, GroupAgg, GroupSpec } from "./chain.js";
export type {
  JoinOptions, JoinResult, KernelApi, LookupResult, OutputSpec, UniqueResult,
} from "./executor.js";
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

/** Fresh executor on a loaded kernels bridge (each call gets its own memory). */
async function _executor(): Promise<WasmExecutor> {
  const { loadKernels, mapI32, mapScalarI32 } = await import("@numfast/kernels");
  const bridge = await loadKernels();
  return new WasmExecutor(bridge, { mapI32, mapScalarI32 });
}

/**
 * Equi-join on one key column (Python `nf.join(left_keys, left_values,
 * right_keys, right_values, how=)`). Async because it executes; a Chain-shaped
 * builder was rejected since the result carries metadata (backend/ms) and the
 * Python contract returns a dict of Series. The Browser entry routes it
 * through the shared Worker (S7).
 */
export async function join(
  leftKeys: Series | Series[], leftValues: Series,
  rightKeys: Series | Series[], rightValues: Series,
  opts: JoinOptions = {},
): Promise<JoinResult> {
  return (await _executor()).join(leftKeys, leftValues, rightKeys, rightValues, opts);
}

/**
 * Build-probe lookup (Python `nf.lookup(build, probe)`): positions into the
 * sorted-unique build order, hit mask and k (distinct valid build keys).
 */
export async function lookup(
  build: Series, probe: Series, name?: string,
): Promise<LookupResult> {
  return (await _executor()).lookup(build, probe, name);
}

/**
 * Sorted unique + inverse (Python `nf.unique` / `Series.unique`): `uniq`
 * ascending in the input dtype, `inv` int64 (-1 for invalid rows), `ng`
 * distinct valid count. int32/int64 keys only.
 */
export async function unique(
  series: Series, name?: string,
): Promise<UniqueResult> {
  return (await _executor()).unique(series, name);
}
