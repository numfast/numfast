// Copyright (c) 2026 NumFast
// SPDX-License-Identifier: AGPL-3.0-only
// W5 browser page: the SAME exported logical fixture as W4 is computed by the
// real Browser Worker path (main thread posts to a Web Worker, the Worker owns
// the WASM kernels). The backend descriptor is read from the executor itself.
import * as nf from "../../../numfast-native/ts-relational/dist/index.browser.js";

const FIXTURE = "/fixture";
const out = { stage: "page-load", ok: null };
window.__s26result = out;

function fail(where, e) {
  out.stage = where;
  out.ok = false;
  out.error = `${e?.name ?? "Error"}: ${e?.message ?? e}`;
}
try {
  out.stage = "manifest";
  const manifest = await (await fetch(`${FIXTURE}/manifest.json`)).json();
  out.rows = manifest.rows;

  async function loadColumn(c) {
    const raw = await (await fetch(`${FIXTURE}/${c.file}`)).arrayBuffer();
    let data;
    if (c.logical === "int32" || c.logical === "text") data = new Int32Array(raw);
    else if (c.logical === "int64") data = new BigInt64Array(raw);
    else if (c.logical === "float64") data = new Float64Array(raw);
    else if (c.logical === "float32") data = new Float32Array(raw);
    else if (c.logical === "bool") data = new Uint8Array(raw);
    else throw new Error(`unsupported lane ${c.logical}`);
    const validity = c.validity_file
      ? new Uint8Array(await (await fetch(
        `${FIXTURE}/${c.validity_file}`)).arrayBuffer())
      : null;
    const dictionary = c.dictionary_file
      ? await (await fetch(`${FIXTURE}/${c.dictionary_file}`)).json()
      : null;
    return new nf.Series(c.name, c.logical, data, { validity, dictionary });
  }

  out.stage = "load-table";
  const columns = await Promise.all(manifest.columns.map(async (c) =>
    [c.name, await loadColumn(c)]));
  const table = new nf.Table(Object.fromEntries(columns));

  out.stage = "start-worker-app";
  const t0 = performance.now();
  const app = await nf.app({
    workerUrl: "/browser/worker.bundle.js",
    wasmUrl: "/kernels/numfast_native.wasm",
  });
  out.app_start_ms = performance.now() - t0;
  out.executor_at_start = app.executor.constructor.name;
  out.executor_describe_available = typeof app.executor.describe === "function";
  out.executor_instanceof_browser_executor =
    app.executor instanceof nf.BrowserExecutor;
  out.executorIsWorker = app.executor.describe().is_worker;

  out.stage = "query";
  const q = manifest.query;
  const tQuery = performance.now();
  let chain = app.query(table);
  if (q.filter) {
    chain = chain.filter(app.c(q.filter.column)[q.filter.op](q.filter.value));
  }
  for (const d of q.derives ?? []) {
    chain = chain.derive(d.name, app.c(d.column)[d.op](d.value));
  }
  chain = await chain.group(q.group.key, q.group.aggs);
  const result = await chain.toTable();
  out.query_ms = performance.now() - tQuery;

  const outCols = {};
  for (const name of result.names()) {
    const col = result.column(name);
    if (col.dictionary) {
      outCols[name] = Array.from(col.data,
        (code, i) => (col.isValid(i) ? col.dictionary[code] : null));
    } else {
      outCols[name] = Array.from(col.data,
        (v) => (typeof v === "bigint" ? Number(v) : v));
    }
  }
  // The descriptor is read AFTER the query, from the executor instance.
  const descriptor = app.executor.describe();
  out.stage = "done";
  out.ok = true;
  out.backend = descriptor;
  out.worker_capabilities = app.executor.capabilities;
  out.result = { names: result.names(), columns: outCols };
  out.runtime = {
    userAgent: navigator.userAgent,
    has_worker_global: typeof Worker !== "undefined",
    hardware_concurrency: navigator.hardwareConcurrency,
  };
  app.close();
} catch (e) {
  fail(out.stage, e);
}
