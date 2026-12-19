// Copyright (c) 2026 NumFast
// SPDX-License-Identifier: AGPL-3.0-only
// W3 page entry: the H2O groupby-1e6 workload through the Worker-backed
// browser runtime (@numfast/core), the JS baseline on the main thread, and
// the same baseline inside a plain dedicated Worker. Bundled by esbuild and
// served over HTTP by w3_h2o_browser_worker.mjs.
import * as nf from "../../../numfast-native/ts-relational/dist/index.browser.js";
import { baseline, checkAnswer, keyMaxOf } from "./w3_baseline.mjs";

const out = { fatal: null, queries: {}, extra: {} };
const now = () => performance.now();
const med = (xs) => [...xs].sort((a, b) => a - b)[Math.floor(xs.length / 2)];
const iqr = (xs) => {
  const s = [...xs].sort((a, b) => a - b);
  if (s.length < 4) return s[s.length - 1] - s[0];
  return s[Math.floor((3 * s.length) / 4)] - s[Math.floor(s.length / 4)];
};

async function bytes(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`fetch ${url}: ${r.status}`);
  return new Uint8Array(await r.arrayBuffer());
}
const i32 = (b) => new Int32Array(b.buffer, b.byteOffset, b.byteLength / 4);
const f64 = (b) => new Float64Array(b.buffer, b.byteOffset, b.byteLength / 8);

function plainWorkerRun(data, key, pairs, n, keyMax, repeats) {
  return new Promise((resolve, reject) => {
    // the round trip is timed, not just the compute inside the worker: the
    // engine's number also includes its Worker boundary
    const t0 = performance.now();
    const w = new Worker("/plain_worker.js", { type: "module" });
    w.onmessage = (e) => {
      resolve({ ...e.data, wall_ms: performance.now() - t0 });
      w.terminate();
    };
    w.onerror = (e) => { reject(new Error(e.message || (e.error && e.error.stack) || "worker error")); w.terminate(); };
    const copy = { [key]: data[key].slice() };
    for (const m of new Set(pairs.map(([m]) => m))) copy[m] = data[m].slice();
    w.postMessage({ data: copy, key, pairs, n, keyMax, repeats });
  });
}

try {
  const REPEATS = 5;
  const tStart = now();
  const manifest = await (await fetch("/fixture/manifest.json")).json();
  const columns = await (await fetch("/fixture/columns.json")).json();
  const oracle = await (await fetch("/fixture/oracle.json")).json();

  const tLoad = now();
  const data = {};
  for (const c of columns) {
    const raw = await bytes(`/fixture/${c.file}`);
    data[c.name] = c.lane === "int32" ? i32(raw) : f64(raw);
  }
  const loadMs = now() - tLoad;
  const N = manifest.rows;

  const a = await nf.app();
  out.extra.executorIsWorker =
    a.executor._worker !== undefined && a.executor._bridge === undefined;
  const tBuild = now();
  const series = {};
  for (const c of columns) series[c.name] = new nf.Series(c.name, c.lane, data[c.name]);
  const table = new nf.Table(series);
  const buildMs = now() - tBuild;

  // One cold pass over all queries (answers materialised), then repeats are
  // warm. The interval from tStart covers fetch + app + table + first pass.
  for (const qname of Object.keys(oracle)) {
    const { key, aggs } = manifest.queries[qname];
    await (await a.query(table).group(key, aggs)).toTable();
  }
  out.e2e_cold_wall_ms = now() - tStart;

  for (const qname of Object.keys(oracle)) {
    const { key, aggs } = manifest.queries[qname];
    const pairs = [];
    for (const [m, ops] of Object.entries(aggs)) for (const o of ops) pairs.push([m, o]);
    const keyMax = keyMaxOf(data[key]);

    // 1. engine, Worker-backed
    const engine = [];
    let last = null;
    let matMs = 0;
    for (let r = 0; r < REPEATS; r++) {
      const t0 = now();
      const chain = await a.query(table).group(key, aggs);
      const t1 = now();
      last = await chain.toTable();
      engine.push(now() - t0);
      matMs = now() - t1;
    }
    const cols = {};
    for (const name of last.names()) cols[name] = last.column(name).data;
    const engineCheck = checkAnswer(oracle[qname], last.column(key).data, cols);

    // 2. baseline, main thread
    const base = [];
    let bl = null;
    for (let r = 0; r < REPEATS; r++) {
      const t0 = now();
      bl = baseline(data[key], pairs, N, keyMax, data);
      base.push(now() - t0);
    }
    const baseCheck = checkAnswer(oracle[qname], bl.keys, bl.columns);

    // 3. baseline, plain dedicated Worker
    const wr = await plainWorkerRun(data, key, pairs, N, keyMax, REPEATS);
    const workerCheck = checkAnswer(oracle[qname], wr.keys, wr.columns);

    out.queries[qname] = {
      key, aggs,
      engine_ms: med(engine), engine_repeats: engine, materialize_ms: matMs,
      baseline_main_ms: med(base), baseline_main_repeats: base,
      baseline_worker_ms: wr.wall_ms / REPEATS, baseline_worker_repeats: wr.times,
      rows: last.column(key).length,
      engine_check: engineCheck, baseline_check: baseCheck,
      worker_check: workerCheck,
    };
  }

  // Classification by medians against the strongest JS alternative per
  // query (the faster of main thread and plain Worker), and against each
  // one separately. The margin and the engine IQR are recorded next to the
  // verdict so a reader can see when it sits inside the observed spread.
  const tally = { wins: 0, losses: 0 };
  for (const q of Object.values(out.queries)) {
    const best = Math.min(q.baseline_main_ms, q.baseline_worker_ms);
    q.classification = {
      vs_main: q.engine_ms <= q.baseline_main_ms ? "win" : "loss",
      vs_worker: q.engine_ms <= q.baseline_worker_ms ? "win" : "loss",
      vs_best: q.engine_ms <= best ? "win" : "loss",
      margin_vs_best_pct: 100 * (q.engine_ms - best) / best,
      engine_iqr: iqr(q.engine_repeats),
    };
    tally[q.classification.vs_best === "win" ? "wins" : "losses"]++;
  }
  out.tally_vs_best = tally;

  // One full warm pass (engine only, answers materialised), one interval.
  const warmT0 = now();
  for (const qname of Object.keys(oracle)) {
    const { key, aggs } = manifest.queries[qname];
    await (await a.query(table).group(key, aggs)).toTable();
  }
  out.warm_query_pass_wall_ms = now() - warmT0;

  out.load_ms = loadMs;
  out.build_table_ms = buildMs;
  out.rows = N;
  out.repeats = REPEATS;
  out.queries_total_ms = Object.values(out.queries)
    .reduce((s, q) => s + q.engine_ms + q.materialize_ms, 0);
  out.sum_of_stage_medians_ms = loadMs + buildMs + out.queries_total_ms;
  out.correct = Object.values(out.queries).every((q) => q.engine_check.ok);
  out.baseline_correct = Object.values(out.queries).every((q) => q.baseline_check.ok);
  out.worker_correct = Object.values(out.queries).every((q) => q.worker_check.ok);
  out.heap_mb = performance.memory ? performance.memory.usedJSHeapSize / 2 ** 20 : null;
} catch (err) {
  out.fatal = String(err && err.stack || err);
}
window.__w3 = out;
