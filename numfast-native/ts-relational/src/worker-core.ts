// Copyright (c) 2026 NumFast
// SPDX-License-Identifier: AGPL-3.0-only
/**
 * The Worker's request handling, kept free of Worker globals so Node tests can
 * drive it directly. `worker.ts` is only the message binding.
 */
import { loadBridge, mapI32, mapScalarI32 } from "@numfast/kernels";

import { WasmExecutor } from "./executor.js";
import { Series, ValueError } from "./series.js";
import { Table } from "./table.js";
import type { JoinResult, LookupResult } from "./executor.js";
import {
  wireError, type Capabilities, type SeriesWire, type TableWire,
  type WorkerRequest, type WorkerResponse,
} from "./worker-protocol.js";

export interface WorkerState {
  executor: WasmExecutor | null;
  capabilities: Capabilities | null;
  /** Resident input tables by handle (see BrowserExecutor table residency). */
  tables: Map<number, Table>;
  nextTableId: number;
}

/** Symbols the handshake insists on: one per capability family. */
const REQUIRED = [
  "nf_abi_version", // S11 ABI handshake (loadBridge checks the value)
  "nf_arena_reserve", // bridge arena
  "nf_reduce_sum_i32", // reduce
  "nf_group_id_sorted_i64", // group
  "nf_bsearch_i32", // join / lookup
  "nf_rolling_sum_i32", // rolling
  "nf_sort_perm_i32", // sort
  "nf_select_count", // filter
];

/**
 * Logical family -> the IR ops (or direct entry points) it covers.
 *
 * The list is EXHAUSTIVE by contract, not a subset: every op in
 * `WasmExecutor.execute`'s switch and every direct executor entry point
 * (`group`, `join`, `lookup`, `unique`) appears here exactly once. Families
 * are logical names (`rolling` covers `rolling_agg`), not raw IR op names.
 * The `capabilities` drift test extracts the switch labels from executor.ts
 * and fails when an op has no family, so a new op cannot ship unadvertised.
 */
export const OPS_BY_FAMILY: Readonly<Record<string, readonly string[]>> = {
  series: ["series"],
  map: ["map"],
  cast: ["cast"],
  compare: ["compare"],
  mask: ["mask"],
  where: ["where"],
  filter: ["filter"],
  gather: ["gather"],
  slice: ["slice"],
  sort: ["sort"],
  cumsum: ["cumsum"],
  shift: ["shift"],
  reduce: ["reduce"],
  rolling: ["rolling_agg", "expanding_agg", "ewm_agg"],
  text: ["text_length", "text_contains", "text_startswith", "text_endswith",
         "text_equals", "text_decode"],
  is_null: ["is_null"],
  datetime: ["datetime_extract"],
  isin: ["isin"],
  unique: ["unique_inverse", "unique"],
  group: ["group"],
  join: ["join"],
  lookup: ["lookup"],
};

/** Logical ops this runtime executes (the capability list the App sees). */
export const OPS = Object.keys(OPS_BY_FAMILY);

export function seriesToWire(s: Series): SeriesWire {
  return {
    name: s.name,
    dtype: s.dtype,
    data: s.data,
    validity: s.validity,
    dictionary: s.dictionary === null ? null : [...s.dictionary],
  };
}

export function wireToSeries(w: SeriesWire): Series {
  return new Series(w.name, w.dtype, w.data as Series["data"], {
    validity: w.validity,
    dictionary: w.dictionary,
  });
}

export function tableToWire(t: Table): TableWire {
  return { columns: t.names().map((n) => seriesToWire(t.column(n))) };
}

export function wireToTable(w: TableWire): Table {
  const cols: Record<string, Series> = {};
  for (const c of w.columns) cols[c.name] = wireToSeries(c);
  return new Table(cols);
}

/** Every ArrayBuffer reachable from `value`, deduplicated (transfer list). */
export function transferablesOf(value: unknown): ArrayBuffer[] {
  const seen = new Set<ArrayBuffer>();
  const walk = (v: unknown): void => {
    if (v === null || v === undefined) return;
    if (ArrayBuffer.isView(v)) {
      const buf = v.buffer as ArrayBuffer;
      if (!seen.has(buf)) seen.add(buf);
      return;
    }
    if (Array.isArray(v)) {
      v.forEach(walk);
      return;
    }
    if (typeof v === "object") {
      for (const x of Object.values(v as Record<string, unknown>)) walk(x);
    }
  };
  walk(value);
  return [...seen];
}

export interface Handled {
  response: WorkerResponse;
  transfer: ArrayBuffer[];
}

export async function handleRequest(
  req: WorkerRequest, state: WorkerState,
): Promise<Handled> {
  try {
    switch (req.kind) {
      case "init": {
        const bytes = new Uint8Array(req.wasm);
        const bridge = await loadBridge(bytes);
        const ex = bridge.ex as unknown as Record<string, unknown>;
        const missing = REQUIRED.filter((s) => typeof ex[s] !== "function");
        if (missing.length > 0) {
          throw new Error(
            `browser worker: the WASM artefact lacks ${missing.join(", ")}. ` +
            "Fix: rebuild @numfast/kernels from the current Rust crate.");
        }
        state.executor = new WasmExecutor(bridge, { mapI32, mapScalarI32 });
        // The Worker reports what it really instantiated: a WebAssembly
        // memory, the ABI handshake value and its own runtime identity.
        const mem = (ex as { memory?: unknown }).memory;
        const isWasm = typeof WebAssembly !== "undefined" &&
          mem instanceof WebAssembly.Memory;
        const abi = typeof ex.nf_abi_version === "function"
          ? Number((ex.nf_abi_version as () => number)()) : null;
        state.capabilities = {
          funcCount: Object.keys(ex).filter((n) => n !== "memory").length,
          ops: [...OPS],
          backend: (isWasm && abi !== null) ? "wasm" : "unknown",
          runtime: (typeof (globalThis as { WorkerGlobalScope?: unknown })
            .WorkerGlobalScope !== "undefined") ? "browser-worker" : "unknown",
          abiVersion: abi,
          memoryBytes: isWasm
            ? (mem as WebAssembly.Memory).buffer.byteLength : null,
        };
        return ok(req.id, state.capabilities);
      }
      case "execute": {
        const ex = need(state);
        const dictionaries = new Map(req.dictionaries);
        const result = await ex.execute(req.nodes, req.outputs, { dictionaries });
        const wire: Record<string, SeriesWire> = {};
        for (const [name, s] of Object.entries(result)) wire[name] = seriesToWire(s);
        return ok(req.id, wire);
      }
      case "register_table": {
        const id = state.nextTableId++;
        state.tables.set(id, wireToTable(req.table));
        return ok(req.id, { tableId: id });
      }
      case "release_table": {
        state.tables.delete(req.tableId);
        return ok(req.id, { released: req.tableId });
      }
      case "group": {
        const ex = need(state);
        let table: Table;
        if (req.tableId !== undefined) {
          const resident = state.tables.get(req.tableId);
          if (resident === undefined) {
            throw new ValueError(
              `browser worker: no resident table with id ${req.tableId}. ` +
              "Fix: it was released; send the table again.");
          }
          table = resident;
        } else if (req.table !== undefined) {
          table = wireToTable(req.table);
        } else {
          throw new ValueError(
            "browser worker: group needs a table or a tableId");
        }
        const grouped = await ex.group(table, req.spec);
        return ok(req.id, tableToWire(grouped));
      }
      case "join": {
        const ex = need(state);
        const a = req.args;
        const r = await ex.join(
          a.leftKeys.map(wireToSeries), wireToSeries(a.leftValues),
          a.rightKeys.map(wireToSeries), wireToSeries(a.rightValues),
          { how: a.how, name: a.name });
        return ok(req.id, joinToWire(r));
      }
      case "lookup": {
        const ex = need(state);
        const a = req.args;
        const r = await ex.lookup(wireToSeries(a.build), wireToSeries(a.probe),
          a.name);
        return ok(req.id, {
          positions: seriesToWire(r.positions),
          hit: seriesToWire(r.hit),
          k: r.k,
        });
      }
      case "unique": {
        const ex = need(state);
        const a = req.args;
        const r = await ex.unique(wireToSeries(a.series), a.name);
        return ok(req.id, {
          uniq: seriesToWire(r.uniq),
          inv: seriesToWire(r.inv),
          ng: r.ng,
        });
      }
      default:
        throw new ValueError(`browser worker: unknown request kind`);
    }
  } catch (e) {
    return { response: { id: req.id, ok: false, error: wireError(e) }, transfer: [] };
  }
}

function need(state: WorkerState): WasmExecutor {
  if (state.executor === null) {
    throw new Error(
      "browser worker: not initialised. Fix: await nf.app() before any query.");
  }
  return state.executor;
}

function joinToWire(r: JoinResult): Record<string, unknown> {
  const out: Record<string, unknown> = {
    keys: Array.isArray(r.keys) ? r.keys.map(seriesToWire) : seriesToWire(r.keys),
    left: seriesToWire(r.left),
    backend: r.backend,
    ms: r.ms,
  };
  if (r.right !== undefined) out.right = seriesToWire(r.right);
  if (r.valid !== undefined) out.valid = seriesToWire(r.valid);
  return out;
}

function ok(id: number, result: unknown): Handled {
  return {
    response: { id, ok: true, result },
    transfer: transferablesOf(result),
  };
}
