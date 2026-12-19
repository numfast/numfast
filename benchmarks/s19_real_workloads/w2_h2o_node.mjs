// Copyright (c) 2026 NumFast
// SPDX-License-Identifier: AGPL-3.0-only
// W2: the H2O groupby-1e6 workload in Node through @numfast/core (WASM).
//
//   node w2_h2o_node.mjs --fixture data/h2o_1e6 --repeats 5 --out results/w2.json
//
// One full applied workflow: load the shared fixture prepared by
// prepare_h2o.py (raw int32/float64 columns + dictionary), run Q1..Q5,
// materialise every answer, and check it against the pandas oracle in
// oracle.json. The baseline is a hand-written JS hash groupby over the same
// typed arrays, with a dense-array fast path when the key space is small
// (what a JS engineer writes when Map overhead dominates).
import { readFileSync, writeFileSync, mkdirSync } from "node:fs";
import { createHash } from "node:crypto";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

import * as nf from "../../numfast-native/ts-relational/dist/index.js";

const HERE = dirname(fileURLToPath(import.meta.url));
const ROOT = join(HERE, "..", "..");
const argv = process.argv.slice(2);
const arg = (name, dflt) => {
  const i = argv.indexOf(`--${name}`);
  return i >= 0 ? argv[i + 1] : dflt;
};
const FIXTURE = arg("fixture", join(HERE, "data", "h2o_1e6"));
const REPEATS = Number(arg("repeats", "5"));
const OUT = arg("out", join(HERE, "results", "w2_h2o_node.json"));

const now = () => Number(process.hrtime.bigint()) / 1e6;
const rssMb = () => process.memoryUsage().rss / 2 ** 20;

function readI32(path) {
  const b = readFileSync(path);
  return new Int32Array(b.buffer, b.byteOffset, b.byteLength / 4);
}
function readF64(path) {
  const b = readFileSync(path);
  return new Float64Array(b.buffer, b.byteOffset, b.byteLength / 8);
}

// ---------------------------------------------------------------- baseline
// Hash groupby straight over the typed arrays. Dense counters when the key
// space is small; a Map otherwise. Returns { keys, columns } in ascending
// key order - the same order the engine answers. No NULLs exist in this
// fixture, so count is the group size.
function baseline(keys, pairs, n, keyMax) {
  const G = keyMax + 1;
  const names = pairs.map(([m, o]) => `${m}.${o}`);
  const measures = [...new Set(pairs.map(([m]) => m))];
  const sums = {}, mins = {}, maxs = {}, cnt = {};
  for (const m of measures) {
    sums[m] = new Float64Array(G);
    mins[m] = new Float64Array(G).fill(Infinity);
    maxs[m] = new Float64Array(G).fill(-Infinity);
    cnt[m] = new Float64Array(G);
  }
  const seen = new Uint8Array(G);
  for (let i = 0; i < n; i++) {
    const k = keys[i];
    seen[k] = 1;
    for (const m of measures) {
      const v = DATA[m][i];
      cnt[m][k]++;
      sums[m][k] += v;
      if (v < mins[m][k]) mins[m][k] = v;
      if (v > maxs[m][k]) maxs[m][k] = v;
    }
  }
  let nk = 0;
  for (let k = 0; k < G; k++) nk += seen[k];
  const outKeys = new Int32Array(nk);
  const outCols = {};
  for (const name of names) outCols[name] = new Float64Array(nk);
  let r = 0;
  for (let k = 0; k < G; k++) {
    if (!seen[k]) continue;
    outKeys[r] = k;
    for (const [m, o] of pairs) {
      outCols[`${m}.${o}`][r] = o === "sum" ? sums[m][k]
        : o === "count" ? cnt[m][k]
        : o === "mean" ? sums[m][k] / cnt[m][k]
        : o === "min" ? mins[m][k]
        : o === "max" ? maxs[m][k] : NaN;
    }
    r++;
  }
  return { keys: outKeys, columns: outCols };
}

// ------------------------------------------------------------------ driver
const tStart = now();
const manifest = JSON.parse(readFileSync(join(FIXTURE, "manifest.json"), "utf8"));
const columns = JSON.parse(readFileSync(join(FIXTURE, "columns.json"), "utf8"));
const oracle = JSON.parse(readFileSync(join(FIXTURE, "oracle.json"), "utf8"));

const tLoad0 = now();
const DATA = {};
const DICTS = {};
for (const c of columns) {
  if (c.lane === "int32") DATA[c.name] = readI32(join(FIXTURE, c.file));
  else DATA[c.name] = readF64(join(FIXTURE, c.file));
  if (c.text) DICTS[c.name] = c.dictionary;
}
const loadMs = now() - tLoad0;
const N = manifest.rows;

const a = await nf.app();
const series = {};
for (const c of columns) {
  series[c.name] = new nf.Series(c.name, c.lane, DATA[c.name]);
}
const table = new nf.Table(series);
const buildMs = now() - tLoad0 - loadMs;

const aggFor = (aggs) => {
  const aggObj = {};
  for (const [m, ops] of Object.entries(aggs)) aggObj[m] = ops;
  return aggObj;
};

// One full cold pass (engine only, answers materialised), one interval.
for (const qname of Object.keys(oracle)) {
  const { key, aggs } = manifest.queries[qname];
  await (await a.query(table).group(key, aggFor(aggs))).toTable();
}
const e2eColdWallMs = now() - tStart;

function check(qname, keys, cols) {
  const o = oracle[qname];
  const problems = [];
  if (keys.length !== o.keys.length) problems.push(`rows ${keys.length} != ${o.keys.length}`);
  let keyDiff = 0;
  for (let i = 0; i < Math.min(keys.length, o.keys.length); i++) {
    if (Number(keys[i]) !== o.keys[i]) keyDiff++;
  }
  if (keyDiff) problems.push(`key mismatches ${keyDiff}`);
  const details = {};
  for (const [name, want] of Object.entries(o.columns)) {
    const got = cols[name];
    if (got === undefined) { problems.push(`missing ${name}`); continue; }
    let maxRel = 0, exact = true;
    const denom = Math.max(1e-300, Math.max(...want.map(Math.abs)));
    for (let i = 0; i < Math.min(got.length, want.length); i++) {
      const g = Number(got[i]), w = want[i];
      if (g !== w) exact = false;
      maxRel = Math.max(maxRel, Math.abs(g - w) / denom);
    }
    details[name] = { maxRel, exact };
    if (maxRel > 1e-9) problems.push(`${name} maxRel ${maxRel}`);
  }
  return { ok: problems.length === 0, problems, details };
}

const results = {};
for (const qname of Object.keys(oracle)) {
  const { key, aggs } = manifest.queries[qname];
  const aggObj = aggFor(aggs);

  // engine
  const comp = [];
  let last = null;
  for (let r = 0; r < REPEATS; r++) {
    const t0 = now();
    const chain = await a.query(table).group(key, aggObj);
    const out = await chain.toTable();
    comp.push(now() - t0);
    last = out;
  }
  const mat0 = now();
  const gotCols = {};
  for (const name of last.names()) gotCols[name] = last.column(name).data;
  const gotKeys = last.column(key).data;
  const matMs = now() - mat0;
  const c = check(qname, gotKeys, gotCols);

  // baseline
  const pairs = [];
  for (const [m, ops] of Object.entries(aggs)) for (const o of ops) pairs.push([m, o]);
  let keyMax = 0;
  for (let i = 0; i < N; i++) if (DATA[key][i] > keyMax) keyMax = DATA[key][i];
  const bt = [];
  let base = null;
  for (let r = 0; r < REPEATS; r++) {
    const t0 = now();
    base = baseline(DATA[key], pairs, N, keyMax);
    bt.push(now() - t0);
  }
  const bc = check(qname, base.keys, base.columns);

  const med = (xs) => {
    const s = [...xs].sort((x, y) => x - y);
    return s[Math.floor(s.length / 2)];
  };
  results[qname] = {
    key, aggs,
    engine_ms: med(comp), engine_repeats: comp,
    materialize_ms: matMs,
    baseline_ms: med(bt), baseline_repeats: bt,
    rows: gotKeys.length,
    check: c, baseline_check: bc,
    speedup: med(bt) / Math.max(1e-9, med(comp)),
  };
}

// One full warm pass (engine only, answers materialised), one interval.
const warmT0 = now();
for (const qname of Object.keys(oracle)) {
  const { key, aggs } = manifest.queries[qname];
  await (await a.query(table).group(key, aggFor(aggs))).toTable();
}
const e2eWarmWallMs = now() - warmT0;

const corePkg = JSON.parse(readFileSync(
  join(ROOT, "numfast-native", "ts-relational", "package.json"), "utf8"));
const kernelsPkg = JSON.parse(readFileSync(
  join(ROOT, "numfast-native", "ts", "package.json"), "utf8"));
const wasmFile = join(ROOT, "numfast-native", "ts", "dist", "numfast_native.wasm");
const wasmSha256 = createHash("sha256").update(readFileSync(wasmFile)).digest("hex");

const queriesTotalMs = Object.values(results)
  .reduce((s, q) => s + q.engine_ms + q.materialize_ms, 0);
const out = {
  runtime: `@numfast/core ${corePkg.version} on @numfast/kernels ${kernelsPkg.version}`,
  versions: {
    node: process.version,
    core: corePkg.version,
    kernels: kernelsPkg.version,
    wasm_sha256: wasmSha256,
  },
  fixture: "data/h2o_1e6",
  source_csv_sha256: manifest.source_csv_sha256,
  rows: N,
  load_ms: loadMs,
  build_table_ms: buildMs,
  queries: results,
  queries_total_ms: queriesTotalMs,
  sum_of_stage_medians_ms: loadMs + buildMs + queriesTotalMs,
  e2e_cold_wall_ms: e2eColdWallMs,
  warm_query_pass_wall_ms: e2eWarmWallMs,
  rss_mb: rssMb(),
  peak_rss_mb: process.resourceUsage().maxRSS / 1024,
  node: process.version,
  correct: Object.values(results).every((q) => q.check.ok),
  baseline_correct: Object.values(results).every((q) => q.baseline_check.ok),
};

mkdirSync(dirname(OUT), { recursive: true });
writeFileSync(OUT, JSON.stringify(out, null, 1));
console.log(JSON.stringify(out, null, 1));
