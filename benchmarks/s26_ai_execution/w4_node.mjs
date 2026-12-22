// Copyright (c) 2026 NumFast
// SPDX-License-Identifier: AGPL-3.0-only
// W4: the verified NFS dataset exported as a portable fixture, computed in
// Node through @numfast/core (WASM), with the result written as JSON.
//
//   node w4_node.mjs --fixture <dir> --out <json>
//
// The Python driver owns discovery, profiling, ingest and the independent
// check; this runner owns ONLY the cross-runtime compute. It never reads the
// CSV and never re-infers types: the manifest is the accepted logical schema.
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
const FIXTURE = arg("fixture", join(HERE, "fixtures", "w4"));
const OUT = arg("out", join(HERE, "results", "w4_node.json"));

const now = () => Number(process.hrtime.bigint()) / 1e6;
const tStart = now();
const manifest = JSON.parse(readFileSync(join(FIXTURE, "manifest.json"), "utf8"));

function loadColumn(c) {
  const raw = readFileSync(join(FIXTURE, c.file));
  let data;
  if (c.logical === "int32" || c.logical === "text") data = new Int32Array(raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.byteLength));
  else if (c.logical === "int64") data = new BigInt64Array(raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.byteLength));
  else if (c.logical === "float64") data = new Float64Array(raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.byteLength));
  else if (c.logical === "float32") data = new Float32Array(raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.byteLength));
  else if (c.logical === "bool") data = new Uint8Array(raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.byteLength));
  else throw new Error(`unsupported lane ${c.logical}`);
  const validity = c.validity_file
    ? new Uint8Array(readFileSync(join(FIXTURE, c.validity_file)))
    : null;
  const dictionary = c.dictionary_file
    ? JSON.parse(readFileSync(join(FIXTURE, c.dictionary_file), "utf8"))
    : null;
  return new nf.Series(c.name, c.logical, data, { validity, dictionary });
}

const table = new nf.Table(Object.fromEntries(
  manifest.columns.map((c) => [c.name, loadColumn(c)])));
const tableMs = now() - tStart;

const a = await nf.app();
const q = manifest.query;
const tQuery = now();
let chain = a.query(table);
if (q.filter) {
  chain = chain.filter(a.c(q.filter.column)[q.filter.op](q.filter.value));
}
for (const d of q.derives ?? []) {
  chain = chain.derive(d.name, a.c(d.column)[d.op](d.value));
}
chain = await chain.group(q.group.key, q.group.aggs);
const result = await chain.toTable();
const queryMs = now() - tQuery;
// The backend descriptor comes from the executor instance itself (real
// WebAssembly memory + ABI handshake + runtime scope + dispatch trace of
// the kernels the query above actually called).
const backend = a.executor?.describe?.() ?? {
  backend: "unknown", executor: a.executor?.constructor?.name ?? "none",
  runtime: "unknown", is_worker: null,
  why: "the executor exposes no runtime descriptor",
};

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
const h = createHash("sha256");
h.update(JSON.stringify(outCols));
const corePkg = JSON.parse(readFileSync(
  join(ROOT, "numfast-native", "ts-relational", "package.json"), "utf8"));
const kernelsPkg = JSON.parse(readFileSync(
  join(ROOT, "numfast-native", "ts", "package.json"), "utf8"));

const report = {
  runtime: `@numfast/core ${corePkg.version} on @numfast/kernels ${kernelsPkg.version}`,
  versions: { node: process.version, core: corePkg.version, kernels: kernelsPkg.version },
  rows: manifest.rows,
  columns: Object.fromEntries(manifest.columns.map((c) => [c.name, c.logical])),
  table_ms: tableMs,
  query_ms: queryMs,
  total_ms: now() - tStart,
  result: { names: result.names(), columns: outCols },
  result_sha256: h.digest("hex"),
  backend,
  executorIsWorker: backend.is_worker,
  checked_against_oracle: false,
  oracle_note: "the independent check runs in Python from the CSV, not here",
};
const expect = arg("expect-backend", null);
if (expect !== null) {
  const observed = backend.backend;
  const match = observed === expect;
  report.backend_check = { expected: expect, observed, match,
    source: "a.executor.describe() in this process" };
  if (!match) {
    // The control's job: a swapped expectation must be DETECTED.
    report.backend_mismatch_detected = true;
    mkdirSync(dirname(OUT), { recursive: true });
    writeFileSync(OUT, JSON.stringify(report, null, 1));
    console.error(`BACKEND MISMATCH detected: expected ${expect}, observed ${observed}`);
    process.exit(3);
  }
}
mkdirSync(dirname(OUT), { recursive: true });
writeFileSync(OUT, JSON.stringify(report, null, 1));
console.log(`W4 node OK: ${result.names().length} columns, query ${queryMs.toFixed(1)} ms, ${OUT}`);
