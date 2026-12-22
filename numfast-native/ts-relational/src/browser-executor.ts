// Copyright (c) 2026 NumFast
// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Main-thread Executor backed by the CPU Worker.
 *
 * Inputs are posted WITHOUT a transfer list (structured clone copies them), so
 * the caller's Table keeps its snapshot/alias semantics. Outputs are fresh
 * buffers and the Worker transfers them back. Requests are FIFO (one message
 * queue), responses are matched by id.
 *
 * Table residency: a Table sent to `group` is registered in the Worker once
 * and referenced by handle afterwards, so repeating a query over the same
 * Table does not re-copy its columns per call. The Worker keeps its own copy
 * (the snapshot taken at first use); the caller's Table is never detached and
 * must not be mutated in place after it is first used, exactly like any other
 * value crossing this boundary. Handles are released explicitly with
 * `release(table)`, automatically when the Table is garbage-collected, or all
 * at once when the executor closes.
 */
import type { ExecContext, Executor, GroupSpec } from "./chain.js";
import { RuntimeError } from "./chain.js";
import { Series, ValueError } from "./series.js";
import { Table } from "./table.js";
import type {
  JoinOptions, JoinResult, LookupResult, UniqueResult,
} from "./executor.js";
import { seriesToWire, tableToWire, wireToSeries, wireToTable } from "./worker-core.js";
import type {
  Capabilities, RequestBody, SeriesWire, TableWire, WorkerRequest,
  WorkerResponse, WireError,
} from "./worker-protocol.js";

interface Pending {
  resolve: (v: unknown) => void;
  reject: (e: Error) => void;
  timer: ReturnType<typeof setTimeout> | null;
}

export interface BrowserExecutorOptions {
  /**
   * Per-request deadline in ms; 0 disables it. Default 120_000.
   *
   * A Worker can die without an `error` event (killed by the browser under
   * memory pressure, or externally), and then no request is ever answered.
   * On expiry the Worker is treated as dead: it is terminated, the executor
   * is closed and every pending request rejects - a slow computation pays
   * this only when it exceeds the deadline.
   */
  requestTimeoutMs?: number;
}

const DEFAULT_REQUEST_TIMEOUT_MS = 120_000;

export class BrowserExecutor implements Executor {
  private readonly _worker: Worker;
  private readonly _timeoutMs: number;
  private _nextId = 1;
  private readonly _pending = new Map<number, Pending>();
  private _capabilities: Capabilities | null = null;
  private _closed = false;
  private _requests = 0;
  /** Table identity -> Worker handle (the Worker holds its own snapshot). */
  private readonly _tableIds = new WeakMap<Table, Promise<number>>();
  private readonly _releaseOnCollect =
    new FinalizationRegistry<{ exec: WeakRef<BrowserExecutor>; id: number }>(
      (held) => { held.exec.deref()?._release(held.id); });

  private constructor(worker: Worker, timeoutMs: number) {
    this._worker = worker;
    this._timeoutMs = timeoutMs;
    worker.onmessage = (e: MessageEvent<WorkerResponse>) => this._onMessage(e.data);
    worker.onerror = (e: ErrorEvent) => {
      // The Worker is dead: no request can ever be answered, so the
      // executor is CLOSED (new requests reject instead of hanging) and
      // everything pending rejects now.
      this._fail(new RuntimeError(
        `browser worker error: ${e.message || "unknown"}`));
    };
    worker.onmessageerror = () => {
      this._fail(new RuntimeError("browser worker sent an unreadable message"));
    };
  }

  /** Create the executor and complete the capability handshake. */
  static async start(
    worker: Worker, wasm: ArrayBuffer | Uint8Array,
    options: BrowserExecutorOptions = {},
  ): Promise<BrowserExecutor> {
    const timeout = options.requestTimeoutMs ?? DEFAULT_REQUEST_TIMEOUT_MS;
    const ex = new BrowserExecutor(worker, Math.max(0, timeout));
    const bytes = wasm instanceof Uint8Array
      ? wasm.buffer.slice(wasm.byteOffset, wasm.byteOffset + wasm.byteLength) as ArrayBuffer
      : wasm;
    try {
      ex._capabilities = await ex._send({ kind: "init", wasm: bytes }) as Capabilities;
    } catch (e) {
      // A Worker whose handshake failed is unusable: stop it and reject
      // anything queued behind the init instead of leaking a live Worker.
      ex._closed = true;
      worker.terminate();
      ex._rejectAll(e as Error);
      throw e;
    }
    return ex;
  }

  get capabilities(): Capabilities | null { return this._capabilities; }

  /** What this executor really is, from its own Worker handle and the
   *  Worker's handshake -- never from a preset label. */
  describe(): Record<string, unknown> {
    const caps = this._capabilities;
    const hasWorker = typeof Worker !== "undefined" &&
      this._worker instanceof Worker;
    return {
      backend: caps?.backend ?? "unknown",
      executor: "BrowserExecutor",
      runtime: "browser-main",
      is_worker: hasWorker,
      worker_handle_is_real_worker: hasWorker,
      worker: caps === null ? null : {
        backend: caps.backend,
        runtime: caps.runtime,
        funcCount: caps.funcCount,
        abiVersion: caps.abiVersion,
        memoryBytes: caps.memoryBytes,
        ops: caps.ops.length,
      },
      dispatch: { requests_sent: this._requests },
    };
  }

  private _send(req: RequestBody): Promise<unknown> {
    const id = this._nextId++;
    this._requests += 1;
    const message = { ...req, id } as WorkerRequest;
    if (this._closed) {
      return Promise.reject(new RuntimeError("browser executor closed"));
    }
    return new Promise<unknown>((resolve, reject) => {
      const timer = this._timeoutMs > 0
        ? setTimeout(() => this._onTimeout(), this._timeoutMs)
        : null;
      this._pending.set(id, { resolve, reject, timer });
      try {
        this._worker.postMessage(message); // no transfer list: inputs are copied
      } catch (e) {
        this._pending.delete(id);
        if (timer !== null) clearTimeout(timer);
        reject(e as Error);
      }
    });
  }

  private _onTimeout(): void {
    if (this._pending.size === 0) return;
    this._fail(new RuntimeError(
      `browser worker did not answer within ${this._timeoutMs} ms; `
      + "it is treated as dead and terminated"));
  }

  private _onMessage(res: WorkerResponse): void {
    const p = this._pending.get(res.id);
    if (p === undefined) return;
    this._pending.delete(res.id);
    if (p.timer !== null) clearTimeout(p.timer);
    if (res.ok) p.resolve(res.result);
    else p.reject(errorOf(res.error));
  }

  /** Close on an unrecoverable Worker failure: terminate, reject all. */
  private _fail(e: Error): void {
    this._closed = true;
    this._worker.terminate();
    this._rejectAll(e);
  }

  private _rejectAll(e: Error): void {
    for (const p of this._pending.values()) {
      if (p.timer !== null) clearTimeout(p.timer);
      p.reject(e);
    }
    this._pending.clear();
  }

  async execute(
    nodes: import("./ir.js").IRNode[],
    outputs: Record<string, { node: string; dtype: import("./dtypes.js").LogicalDType | null }>,
    context: ExecContext = {},
  ): Promise<Record<string, Series>> {
    const dictionaries = [...(context.dictionaries
      ?? new Map<string, readonly string[]>())]
      .map(([k, v]) => [k, [...v]] as [string, string[]]);
    const wire = await this._send({
      kind: "execute", nodes, outputs, dictionaries,
    }) as Record<string, SeriesWire>;
    const out: Record<string, Series> = {};
    for (const [name, w] of Object.entries(wire)) out[name] = wireToSeries(w);
    return out;
  }

  async group(table: Table, spec: GroupSpec): Promise<Table> {
    const tableId = await this._tableIdOf(table);
    const wire = await this._send({
      kind: "group", tableId, spec,
    }) as TableWire;
    return wireToTable(wire);
  }

  /** Worker handle of `table`, registering its snapshot on first use. */
  private _tableIdOf(table: Table): Promise<number> {
    let id = this._tableIds.get(table);
    if (id === undefined) {
      id = this._send({ kind: "register_table", table: tableToWire(table) })
        .then((r) => {
          const got = (r as { tableId: number }).tableId;
          this._releaseOnCollect.register(
            table, { exec: new WeakRef(this), id: got });
          return got;
        });
      this._tableIds.set(table, id);
    }
    return id;
  }

  /** Drop a resident Worker snapshot now (also happens on GC/close). */
  release(table: Table): void {
    const id = this._tableIds.get(table);
    if (id === undefined) return;
    // Forget the handle first: a later group() on the same Table registers a
    // fresh snapshot instead of reusing a released id.
    this._tableIds.delete(table);
    id.then((got) => this._release(got)).catch(() => {});
  }

  private _release(id: number): void {
    if (this._closed) return;
    this._send({ kind: "release_table", tableId: id }).catch(() => {});
  }

  async join(
    leftKeys: Series | Series[], leftValues: Series,
    rightKeys: Series | Series[], rightValues: Series,
    opts: JoinOptions = {},
  ): Promise<JoinResult> {
    const lks = Array.isArray(leftKeys) ? leftKeys : [leftKeys];
    const rks = Array.isArray(rightKeys) ? rightKeys : [rightKeys];
    const wire = await this._send({
      kind: "join",
      args: {
        leftKeys: lks.map(seriesToWire), leftValues: seriesToWire(leftValues),
        rightKeys: rks.map(seriesToWire), rightValues: seriesToWire(rightValues),
        how: opts.how ?? "inner", name: opts.name,
      },
    }) as Record<string, unknown>;
    const rawKeys = wire.keys as SeriesWire | SeriesWire[];
    const result: JoinResult = {
      keys: Array.isArray(rawKeys)
        ? rawKeys.map(wireToSeries) : wireToSeries(rawKeys),
      left: wireToSeries(wire.left as SeriesWire),
      backend: wire.backend as string,
      ms: wire.ms as number,
    };
    if (wire.right !== undefined) {
      result.right = wireToSeries(wire.right as SeriesWire);
    }
    if (wire.valid !== undefined) result.valid = wireToSeries(wire.valid as SeriesWire);
    return result;
  }

  async lookup(build: Series, probe: Series, name?: string): Promise<LookupResult> {
    const wire = await this._send({
      kind: "lookup",
      args: { build: seriesToWire(build), probe: seriesToWire(probe), name },
    }) as { positions: SeriesWire; hit: SeriesWire; k: number };
    return {
      positions: wireToSeries(wire.positions),
      hit: wireToSeries(wire.hit),
      k: wire.k,
    };
  }

  async unique(series: Series, name?: string): Promise<UniqueResult> {
    const wire = await this._send({
      kind: "unique",
      args: { series: seriesToWire(series), name },
    }) as { uniq: SeriesWire; inv: SeriesWire; ng: number };
    return {
      uniq: wireToSeries(wire.uniq),
      inv: wireToSeries(wire.inv),
      ng: wire.ng,
    };
  }

  /** Terminate the Worker; pending requests reject. */
  close(): void {
    this._closed = true;
    this._worker.terminate();
    this._rejectAll(new RuntimeError("browser executor closed"));
  }
}

function errorOf(w: WireError): Error {
  let e: Error;
  if (w.name === "ValueError") e = new ValueError(w.message);
  else if (w.name === "RuntimeError") e = new RuntimeError(w.message);
  else if (w.name === "RangeError") e = new RangeError(w.message);
  else e = new Error(w.message);
  e.name = w.name;
  const extra = e as Error & { code?: string; op?: string; fix?: string };
  if (w.code !== undefined) extra.code = w.code;
  if (w.op !== undefined) extra.op = w.op;
  if (w.fix !== undefined) extra.fix = w.fix;
  if (w.cause !== undefined) e.cause = w.cause;
  return e;
}
