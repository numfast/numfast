// Copyright (c) 2026 NumFast
// SPDX-License-Identifier: AGPL-3.0-only
// S7 in a REAL browser: the whole NFIX set through the Worker-backed runtime,
// plus multiple Workers, repeated rolling calls and error handling. Bundled by
// esbuild and served over HTTP by browser-real.test.mjs.
import * as nf from "../../dist/index.browser.js";
import { runCases } from "../conformance-core.mjs";
import { readNFix } from "../nfix-reader.mjs";

const out = { cases: [], extra: {}, fatal: null };

async function bytes(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`fetch ${url}: ${r.status}`);
  return new Uint8Array(await r.arrayBuffer());
}

try {
  // 1. the full shared NFIX set through app()/the worker
  const manifest = await (await fetch("/fixtures/manifest.json")).json();
  out.cases = await runCases(nf, manifest.cases, async (file) =>
    readNFix(await bytes(`/fixtures/${file}`)));

  // 2. capability handshake
  const a = await nf.app();
  const caps = a.executor.capabilities;
  out.debug = { caps, ctor: a.executor?.constructor?.name };
  out.extra.capabilities = caps !== null && caps !== undefined
    && caps.funcCount > 100 && caps.ops.includes("rolling")
    && caps.ops.includes("join");
  // 3. two independent Workers running in parallel
  const wasm = await bytes("/numfast_native.wasm");
  const t = new nf.Table({
    v: new nf.Series("v", "int32", new Int32Array([1, 2, 3, 4])),
  });
  const pa = a.query(t).derive("s", a.c("v").cumsum()).toTable();
  const b = await nf.app({ wasm: wasm.buffer.slice(0) });
  const pb = b.query(t).derive("s", b.c("v").cumsum()).toTable();
  const [x, y] = await Promise.all([pa, pb]);
  b.executor.close();
  out.extra.debug = `${x?.constructor?.name}|${y?.constructor?.name}`;
  // the executor is the Worker-backed one: it owns a Worker and has no
  // in-thread wasm bridge (esbuild may rename the class, so check the wiring)
  out.extra.executorIsWorker = a.executor._worker !== undefined
    && a.executor._bridge === undefined;
  out.extra.twoWorkers = [...x.column("s").data].join(",") === "1,3,6,10"
    && [...y.column("s").data].join(",") === "1,3,6,10";

  // 4. repeated rolling calls with increasing sizes (the allocator/arena case)
  const big = new Int32Array(200000);
  for (let i = 0; i < big.length; i++) big[i] = (i * 13) % 97;
  const tb = new nf.Table({ v: new nf.Series("v", "int32", big) });
  let rollingOk = true;
  for (const n of [4000, 8000, 20000, 200000]) {
    const r = await a.query(tb).limit(n)
      .derive("o", a.c("v").rolling("min", 50, 1))
      .toTable().catch(() => null);
    const lastRow = n - 1;
    let want = big[lastRow];
    for (let j = Math.max(0, lastRow - 49); j <= lastRow; j++) want = Math.min(want, big[j]);
    rollingOk &&= r !== null && r.column("o").length === n
      && r.column("o").data[lastRow] === want;
  }
  const roll = await a.query(tb).derive("o", a.c("v").rolling("min", 50, 1)).toTable();
  const roll2 = await a.query(tb).derive("o", a.c("v").rolling("stddev", 50, 1)).toTable();
  const last = big.length - 1;
  let wantMin = big[last];
  for (let j = last - 49; j <= last; j++) wantMin = Math.min(wantMin, big[j]);
  rollingOk &&= roll.column("o").length === big.length
    && roll2.column("o").length === big.length
    && roll.column("o").data[last] === wantMin;
  out.extra.repeatedRolling = rollingOk;

  // 5. errors cross the boundary with their name
  try {
    await a.query(new nf.Table({ v: new nf.Series("v", "int32", new Int32Array()) }))
      .reduce("min", "v");
    out.extra.error = false;
  } catch (e) {
    out.extra.error = e.name === "RuntimeError" && /empty/.test(e.message);
  }

  // 6. join/lookup through the shared worker
  const j = await nf.join(
    new nf.Series("lk", "int32", new Int32Array([2, 1, 9])),
    new nf.Series("lv", "int32", new Int32Array([200, 100, 900])),
    new nf.Series("rk", "int32", new Int32Array([1, 2])),
    new nf.Series("rv", "int32", new Int32Array([10, 20])),
    { how: "left", wasm });
  const l = await nf.lookup(
    new nf.Series("b", "int32", new Int32Array([30, 10, 20])),
    new nf.Series("p", "int32", new Int32Array([20, 99])), undefined, { wasm });
  out.extra.joinLookup = [...j.right.data].join(",") === "20,10,0"
    && [...l.positions.data].join(",") === "1,-1" && l.k === 3;
  // S14-B4: the general join (composite key with a TEXT column, outer) in
  // the Worker too - same executor code as Node, one model for every runtime.
  const g = await nf.join(
    [new nf.Series("i", "int32", new Int32Array([1, 1, 2])),
     new nf.Series("t", "text", new Int32Array([0, 1, 0]),
                   { dictionary: ["a", "b"] })],
    new nf.Series("lv", "int32", new Int32Array([10, 11, 20])),
    [new nf.Series("i", "int32", new Int32Array([1, 2])),
     new nf.Series("t", "text", new Int32Array([1, 0]),
                   { dictionary: ["a", "b"] })],
    new nf.Series("rv", "int32", new Int32Array([100, 200])),
    { how: "outer", wasm });
  out.extra.generalJoin = [...g.right.data].join(",") === "0,100,200"
    && [...g.valid.data].join(",") === "0,1,1"
    && Array.isArray(g.keys) && g.keys.length === 2
    && [...g.keys[1].data].map((c) => g.keys[1].dictionary[c]).join(",")
       === "a,b,a";
  await nf.closeShared();
  // a shared executor that FAILED TO START must not poison the next call:
  // garbage wasm makes the handshake fail (and the Worker terminate), then
  // the same shared slot must retry successfully.
  let recovered = false;
  try {
    await nf.lookup(
      new nf.Series("b", "int32", new Int32Array([1])),
      new nf.Series("p", "int32", new Int32Array([1])), undefined,
      { wasm: new Uint8Array([0, 1, 2, 3]) });
  } catch {
    const again = await nf.lookup(
      new nf.Series("b", "int32", new Int32Array([30, 10, 20])),
      new nf.Series("p", "int32", new Int32Array([10])), undefined, { wasm });
    recovered = again.k === 3;
  }
  out.extra.sharedRecovery = recovered;
  await nf.closeShared();
} catch (e) {
  out.fatal = `${e.name}: ${e.message}
${e.stack ?? ""}`;
}

window.__s7 = out;
