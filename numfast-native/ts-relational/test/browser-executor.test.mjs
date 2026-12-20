// Copyright (c) 2026 NumFast
// SPDX-License-Identifier: AGPL-3.0-only
// S7 protocol: the real worker-core behind a loopback port that clones like the
// browser (inputs copied, fresh outputs transferred). The REAL Worker wiring is
// covered by browser-real.test.mjs in a real browser.
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

import { BrowserExecutor } from "../dist/browser-executor.js";
import { handleRequest } from "../dist/worker-core.js";
import { Series } from "../dist/series.js";
import { Table } from "../dist/table.js";

const WASM = readFileSync(
  new URL("../../ts/dist/numfast_native.wasm", import.meta.url));

/** A Worker-like port: FIFO queue, clone-on-post, transfer on reply. */
function fakeWorker() {
  const state = { executor: null, capabilities: null, tables: new Map(), nextTableId: 1 };
  const inbox = [];
  let running = false;
  const w = {
    onmessage: null,
    onerror: null,
    terminated: false,
    sent: [],
    postMessage(msg) {
      w.sent.push(msg.kind);
      inbox.push(structuredClone(msg)); // no transfer: the caller keeps its data
      void pump();
    },
    terminate() { w.terminated = true; },
    reply(response, transfer) {
      const cloned = structuredClone(response, { transfer });
      queueMicrotask(() => w.onmessage?.({ data: cloned }));
    },
  };
  async function pump() {
    if (running) return;
    running = true;
    while (inbox.length > 0) {
      const req = inbox.shift();
      const { response, transfer } = await handleRequest(req, state);
      w.reply(response, transfer);
    }
    running = false;
  }
  return w;
}

async function started() {
  return BrowserExecutor.start(fakeWorker(), WASM);
}

const S = (name, dtype, data, opts = {}) => new Series(name, dtype, data, opts);

test("init handshake reports capabilities", async () => {
  const ex = await started();
  assert.ok(ex.capabilities !== null);
  assert.ok(ex.capabilities.funcCount > 100);
  assert.ok(ex.capabilities.ops.includes("rolling"));
  assert.ok(ex.capabilities.ops.includes("join"));
  assert.ok(ex.capabilities.ops.includes("is_null"));
  assert.ok(ex.capabilities.ops.includes("text"));
  ex.close();
});

test("the capability families cover every executor op (no silent drift)", async () => {
  const { OPS, OPS_BY_FAMILY } = await import("../dist/worker-core.js");
  // The IR ops are the `case "..."` labels of WasmExecutor.execute's switch,
  // read from the source (one region, so dtype switches elsewhere do not
  // count); the direct entry points are methods, not switch cases.
  const src = readFileSync(
    new URL("../src/executor.ts", import.meta.url), "utf8");
  const start = src.indexOf("async execute(");
  const end = src.indexOf(
    "// ------------------------------------------------------------------- map");
  assert.ok(start > 0 && end > start, "executor.ts shape changed");
  const ran = new Set([...src.slice(start, end)
    .matchAll(/case "([a-z_]+)":/g)].map((m) => m[1]));
  for (const entry of ["group", "join", "lookup", "unique"]) ran.add(entry);
  const covered = new Set(Object.values(OPS_BY_FAMILY).flat());
  assert.deepEqual([...ran].filter((op) => !covered.has(op)), []);
  assert.deepEqual(Object.keys(OPS_BY_FAMILY), OPS);
});

test("execute runs a chain inside the worker", async () => {
  const ex = await started();
  const app = (await import("../dist/chain.js")).App;
  const a = new app(ex);
  const t = new Table({ v: S("v", "int32", new Int32Array([1, 2, 3])) });
  const out = await a.query(t).derive("s", a.c("v").cumsum()).toTable();
  assert.deepEqual([...out.column("s").data], [1, 3, 6]);
  ex.close();
});

test("group, join and lookup run in the worker", async () => {
  const ex = await started();
  const t = new Table({
    k: S("k", "int32", new Int32Array([2, 1, 2])),
    v: S("v", "int32", new Int32Array([10, 20, 30])),
  });
  const grouped = await ex.group(t, { keys: ["k"], measures: [{ name: "v", ops: ["sum", "count"] }] });
  assert.deepEqual([...grouped.column("k").data], [1n, 2n]);
  assert.deepEqual([...grouped.column("v.sum").data], [20n, 40n]);

  const joined = await ex.join(
    S("lk", "int32", new Int32Array([2, 1, 9])),
    S("lv", "int32", new Int32Array([200, 100, 900])),
    S("rk", "int32", new Int32Array([1, 2])),
    S("rv", "int32", new Int32Array([10, 20])), { how: "left" });
  assert.deepEqual([...joined.right.data], [20, 10, 0]);
  assert.deepEqual([...joined.valid.data], [1, 1, 0]);

  const looked = await ex.lookup(
    S("b", "int32", new Int32Array([30, 10, 20])),
    S("p", "int32", new Int32Array([20, 99])));
  assert.deepEqual([...looked.positions.data], [1, -1]);
  assert.deepEqual([...looked.hit.data], [1, 0]);
  assert.equal(looked.k, 3);
  ex.close();
});

test("requests are FIFO even when issued without awaiting", async () => {
  const ex = await started();
  const t = new Table({ v: S("v", "int32", new Int32Array([1, 2])) });
  const { App } = await import("../dist/chain.js");
  const a = new App(ex);
  const p1 = a.query(t).derive("x", a.c("v").add(1)).toTable();
  const p2 = a.query(t).derive("x", a.c("v").add(2)).toTable();
  const p3 = a.query(t).derive("x", a.c("v").add(3)).toTable();
  const [r1, r2, r3] = await Promise.all([p1, p2, p3]);
  assert.deepEqual([...r1.column("x").data], [2, 3]);
  assert.deepEqual([...r2.column("x").data], [3, 4]);
  assert.deepEqual([...r3.column("x").data], [4, 5]);
  ex.close();
});

test("inputs are copied: mutating them after the call changes nothing", async () => {
  const ex = await started();
  const { App } = await import("../dist/chain.js");
  const a = new App(ex);
  const vals = new Int32Array([1, 2, 3]);
  const t = new Table({ v: S("v", "int32", vals) });
  const pending = a.query(t).derive("s", a.c("v").cumsum()).toTable();
  vals[0] = 100; // the message was cloned synchronously
  const out = await pending;
  assert.deepEqual([...out.column("s").data], [1, 3, 6]);
  ex.close();
});

test("a Table is registered once, reused by handle and released", async () => {
  const ex = await started();
  const t = new Table({
    k: S("k", "int32", new Int32Array([2, 1, 2])),
    v: S("v", "int32", new Int32Array([10, 20, 30])),
  });
  const spec = { keys: ["k"], measures: [{ name: "v", ops: ["sum"] }] };
  for (let i = 0; i < 3; i++) await ex.group(t, spec);
  const kinds = ex._worker.sent;
  assert.equal(kinds.filter((k) => k === "register_table").length, 1,
    "the table payload must cross the boundary once, not per query");
  assert.equal(kinds.filter((k) => k === "group").length, 3);
  ex.release(t);
  await new Promise((r) => setTimeout(r, 0));
  assert.equal(ex._worker.sent.filter((k) => k === "release_table").length, 1);
  // a released Table can be used again: it is registered anew
  await ex.group(t, spec);
  assert.equal(ex._worker.sent.filter((k) => k === "register_table").length, 2);
  // after close nothing is sent any more
  ex.close();
  const n = ex._worker.sent.length;
  ex.release(t);
  await new Promise((r) => setTimeout(r, 0));
  assert.equal(ex._worker.sent.length, n);
});

test("errors cross as the same named error", async () => {
  const ex = await started();
  const { App } = await import("../dist/chain.js");
  const a = new App(ex);
  const t = new Table({ v: S("v", "int32", new Int32Array([1])) });
  // an op the executor refuses crosses as the same named error
  await assert.rejects(
    ex.execute([{ op: "bogus", inputs: [], params: {}, out: "x" }],
      { x: { node: "x", dtype: null } }),
    (e) => e.name === "RuntimeError" && /no wasm-executable kernel/.test(e.message));
  const empty = new Table({ v: S("v", "int32", new Int32Array()) });
  await assert.rejects(
    a.query(empty).reduce("min", "v"),
    (e) => e.name === "RuntimeError" && /empty/.test(e.message));
  ex.close();
});

test("two executors are independent", async () => {
  const e1 = await started();
  const e2 = await started();
  const t = new Table({ v: S("v", "int32", new Int32Array([1, 2, 3])) });
  const { App } = await import("../dist/chain.js");
  const a1 = new App(e1), a2 = new App(e2);
  const [r1, r2] = await Promise.all([
    a1.query(t).derive("s", a1.c("v").cumsum()).toTable(),
    a2.query(t).derive("s", a2.c("v").cumsum()).toTable(),
  ]);
  assert.deepEqual([...r1.column("s").data], [1, 3, 6]);
  assert.deepEqual([...r2.column("s").data], [1, 3, 6]);
  e1.close();
  e2.close();
});

test("close rejects pending work and stops the worker", async () => {
  const w = fakeWorker();
  const ex = await BrowserExecutor.start(w, WASM);
  const t = new Table({ v: S("v", "int32", new Int32Array([1])) });
  const { App } = await import("../dist/chain.js");
  const a = new App(ex);
  const pending = a.query(t).derive("s", a.c("v").cumsum()).toTable();
  ex.close();
  assert.equal(w.terminated, true);
  await assert.rejects(pending, /closed/);
});

test("a handshake failure is a named error before any query", async () => {
  const broken = {
    onmessage: null, onerror: null, terminated: false,
    postMessage(msg) {
      queueMicrotask(() => broken.onmessage?.({ data: {
        id: msg.id, ok: false,
        error: { name: "Error", message: "browser worker: the WASM artefact lacks nf_x" },
      } }));
    },
    terminate() { broken.terminated = true; },
  };
  await assert.rejects(BrowserExecutor.start(broken, WASM),
    /WASM artefact lacks nf_x/);
  // the unusable Worker was stopped, not leaked
  assert.equal(broken.terminated, true);
});

test("a worker crash rejects pending work", async () => {
  const w = fakeWorker();
  const ex = await BrowserExecutor.start(w, WASM);
  const t = new Table({ v: S("v", "int32", new Int32Array([1])) });
  const { App } = await import("../dist/chain.js");
  const a = new App(ex);
  const pending = a.query(t).derive("s", a.c("v").cumsum()).toTable();
  w.onerror?.({ message: "worker died" });
  await assert.rejects(pending, /worker died/);
  // the crash CLOSED the executor: a later request rejects instead of hanging
  await assert.rejects(ex.execute([], {}), /closed/);
  ex.close();
});

test("a silently dead worker rejects pending work within the timeout", async () => {
  // The Worker answers the handshake, then stops answering and is killed
  // without an `error` event - exactly the case onerror cannot observe.
  const w = fakeWorker();
  const ex = await BrowserExecutor.start(w, WASM, { requestTimeoutMs: 250 });
  const t = new Table({ v: S("v", "int32", new Int32Array([1])) });
  const { App } = await import("../dist/chain.js");
  const a = new App(ex);
  w.postMessage = () => {}; // silent from now on
  const pending = a.query(t).derive("s", a.c("v").cumsum()).toTable();
  await assert.rejects(pending, /did not answer within 250 ms/);
  assert.equal(w.terminated, true, "the dead worker was not terminated");
  // the timeout CLOSED the executor: a later request rejects instead of hanging
  await assert.rejects(ex.execute([], {}), /closed/);
});

test("a fresh worker starts after a previous one died", async () => {
  const dead = fakeWorker();
  const ex1 = await BrowserExecutor.start(dead, WASM);
  ex1.close();
  const ex2 = await BrowserExecutor.start(fakeWorker(), WASM);
  assert.ok(ex2.capabilities !== null);
  const t = new Table({ v: S("v", "int32", new Int32Array([3, 1])) });
  const { App } = await import("../dist/chain.js");
  const a = new App(ex2);
  const out = await a.query(t).sort("v").toTable();
  assert.deepEqual([...out.column("v").data], [1, 3]);
  ex2.close();
});

test("a worker messageerror rejects pending work", async () => {
  const w = fakeWorker();
  const ex = await BrowserExecutor.start(w, WASM);
  const t = new Table({ v: S("v", "int32", new Int32Array([1])) });
  const { App } = await import("../dist/chain.js");
  const a = new App(ex);
  const pending = a.query(t).derive("s", a.c("v").cumsum()).toTable();
  w.onmessageerror?.({});
  await assert.rejects(pending, /unreadable message/);
  assert.equal(w.terminated, true);
});
