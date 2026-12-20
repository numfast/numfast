// Copyright (c) 2026 NumFast
// SPDX-License-Identifier: AGPL-3.0-only
/**
 * The CPU Worker: a thin message binding over `worker-core.ts`.
 *
 * Requests run strictly in arrival order (one promise queue), which is the
 * FIFO contract the main-thread executor relies on.
 */
import { handleRequest, type WorkerState } from "./worker-core.js";
import type { WorkerRequest } from "./worker-protocol.js";

interface WorkerScope {
  onmessage: ((e: MessageEvent<WorkerRequest>) => void) | null;
  postMessage(value: unknown, transfer?: Transferable[]): void;
}

const scope = self as unknown as WorkerScope;
const state: WorkerState = {
  executor: null, capabilities: null, tables: new Map(), nextTableId: 1,
};
let queue: Promise<void> = Promise.resolve();

scope.onmessage = (event: MessageEvent<WorkerRequest>) => {
  const req = event.data;
  queue = queue.then(async () => {
    const { response, transfer } = await handleRequest(req, state);
    scope.postMessage(response, transfer);
  });
};
