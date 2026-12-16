// Copyright (c) 2026 NumFast
// SPDX-License-Identifier: AGPL-3.0-only
// S12 isin: Browser Worker data-transfer cost of the LUT/ranks path.
//
// What crosses the Worker boundary for `isin`, and how many times:
//   request  (main -> worker): one structured clone, NO transfer list
//            (worker-protocol.ts header: inputs are copied, never moved);
//            it carries the IR nodes (isin = O(K) ints), the out-of-band
//            dictionaries (the EXISTING channel, not isin-specific) and the
//            output spec. Input buffers were uploaded earlier by the table.
//   response (worker -> main): fresh buffers WITH a transfer list, so the
//            mask data + validity are moved, not copied.
//
// This bench runs a real isin query through BrowserExecutor over a
// clone-on-post port (the S7 loopback pattern) and records, per config, the
// request payload by part and its clone time, plus the response bytes.
//
// Run: node bench/worker_isin_transfer.mjs
import { readFileSync } from "node:fs";

import { BrowserExecutor } from "../dist/browser-executor.js";
import { handleRequest } from "../dist/worker-core.js";
import { App } from "../dist/chain.js";
import { Series } from "../dist/series.js";
import { Table } from "../dist/table.js";

const WASM = readFileSync(
  new URL("../../ts/dist/numfast_native.wasm", import.meta.url));

const NS = [1_000, 100_000, 10_000_000];
const DS = [1_000, 1_000_000];
const KS = [1, 2, 8, 64, 1024];

function rng(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** JSON text of the serializable parts + raw bytes of the typed arrays. */
function requestBytes(msg) {
  const raw = { bytes: 0 };
  const replacer = (_key, value) => {
    if (ArrayBuffer.isView(value)) {
      raw.bytes += value.byteLength;
      return `<${value.constructor.name}:${value.byteLength}>`;
    }
    if (value instanceof ArrayBuffer) {
      raw.bytes += value.byteLength;
      return `<ArrayBuffer:${value.byteLength}>`;
    }
    return value;
  };
  let nodes = 0, dicts = 0, outputs = 0;
  if (msg.nodes) nodes = JSON.stringify(msg.nodes, replacer).length;
  if (msg.outputs) outputs = JSON.stringify(msg.outputs).length;
  if (msg.dictionaries) dicts = JSON.stringify(msg.dictionaries).length;
  return { nodes, dicts, outputs, raw: raw.bytes,
    total: nodes + dicts + outputs + raw.bytes };
}

/** JSON text (strings, incl. dictionaries) vs raw typed-array bytes. */
function replyBytes(response) {
  let raw = 0;
  const json = JSON.stringify(response, (_key, value) => {
    if (ArrayBuffer.isView(value)) {
      raw += value.byteLength;
      return `<${value.constructor.name}:${value.byteLength}>`;
    }
    if (value instanceof ArrayBuffer) {
      raw += value.byteLength;
      return `<ArrayBuffer:${value.byteLength}>`;
    }
    return value;
  }).length;
  return { json, raw };
}

/** A Worker-like port: clone on post (measured), transfer on reply. */
function port(stats) {
  const state = { executor: null, capabilities: null };
  const inbox = [];
  let running = false;
  const w = {
    onmessage: null,
    onerror: null,
    terminated: false,
    postMessage(msg) {
      const bytes = requestBytes(msg);
      const t0 = performance.now();
      const cloned = structuredClone(msg); // the browser's copy
      const cloneMs = performance.now() - t0;
      stats.push({ kind: msg.kind, ...bytes, cloneMs });
      inbox.push(cloned);
      void pump();
    },
    terminate() { w.terminated = true; },
    reply(response, transfer) {
      const t0 = performance.now();
      const bytes = replyBytes(response);
      const cloned = structuredClone(response, { transfer });
      stats.push({ kind: "reply", raw: bytes.raw, json: bytes.json,
        cloneMs: performance.now() - t0 });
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

const rand = rng(42);
const rows = [];
for (const d of DS) {
  const dictionary = Array.from({ length: d }, (_, i) => `v${i}`);
  for (const n of NS) {
    for (const k of KS) {
      if (k > d) continue;
      const needles = dictionary.slice(0, k);
      const codes = new Int32Array(n);
      for (let i = 0; i < n; i++) codes[i] = Math.floor(rand() * d);
      const validity = new Uint8Array(n);
      for (let i = 0; i < n; i++) validity[i] = rand() >= 0.05 ? 1 : 0;
      const table = new Table({
        t: new Series("t", "text", codes, { dictionary, validity }),
      });
      const rowsThis = [];
      for (let rep = 0; rep < 3; rep++) {
        const stats = [];
        const ex = await BrowserExecutor.start(port(stats), WASM);
        const app = new App(ex);
        const out = await app.query(table)
          .derive("m", app.c("t").isin(needles)).toTable();
        const hit = [...out.column("m").data].reduce((a, b) => a + b, 0);
        const req = stats.find((s) => s.kind === "execute");
        const reply = [...stats].reverse().find((s) => s.kind === "reply");
        rowsThis.push({ hit, req, reply });
        ex.close();
      }
      const med = (xs) => xs.sort((a, b) => a - b)[Math.floor(xs.length / 2)];
      const req = rowsThis[0].req;
      const reply = rowsThis[0].reply;
      const row = {
        n, d, k,
        node_json: req.nodes, dict_json: req.dicts, outputs_json: req.outputs,
        request_bytes: req.total,
        request_clone_ms: Number(med(rowsThis.map((r) =>
          r.req.cloneMs)).toFixed(3)),
        response_bytes: reply.raw,
        response_json: reply.json,
        response_clone_ms: Number(med(rowsThis.map((r) =>
          r.reply.cloneMs)).toFixed(4)),
        hit_rows: med(rowsThis.map((r) => r.hit)),
      };
      rows.push(row);
      console.log(JSON.stringify(row));
    }
  }
}
const { mkdirSync, writeFileSync } = await import("node:fs");
mkdirSync(new URL("./out", import.meta.url), { recursive: true });
writeFileSync(new URL("./out/worker_isin_transfer.json", import.meta.url),
  JSON.stringify(rows, null, 1) + "\n");
console.log(`\nwrote ${rows.length} rows`);
