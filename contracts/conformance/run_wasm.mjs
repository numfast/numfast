// Copyright (c) 2026 NumFast
// SPDX-License-Identifier: AGPL-3.0-only
// Run the shared conformance vectors on the WASM backend (Node).
//
//   node contracts/conformance/run_wasm.mjs [--out results_wasm.json]
//
// The same vectors/families.json the Python runner uses: expected values
// come from independent oracles, never from NumFast. An operation the WASM
// runtime does not serve is UNSUPPORTED, never a silent fallback.
import { readFileSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

import * as nf from "../../numfast-native/ts-relational/dist/index.js";

const HERE = dirname(fileURLToPath(import.meta.url));
const VECTORS = join(HERE, "vectors", "families.json");

const a = await nf.app();

function makeSeries(name, spec) {
  const values = spec.values;
  const validity = spec.validity;
  const val = (i) => (validity && !validity[i] ? null : values[i]);
  const dtype = spec.dtype;
  if (dtype === "text") {
    const dict = [...new Set(values.filter((v) => v !== null))].sort();
    const rank = new Map(dict.map((v, i) => [v, i]));
    const codes = new Int32Array(values.length);
    for (let i = 0; i < values.length; i++) {
      codes[i] = val(i) === null ? 0 : rank.get(val(i));
    }
    const v = validity ? Uint8Array.from(validity, (x) => (x ? 1 : 0)) : null;
    return new nf.Series(name, "text", codes, { validity: v, dictionary: dict });
  }
  const Ctor = { int32: Int32Array, int64: BigInt64Array, float32: Float32Array,
    float64: Float64Array, bool: Uint8Array }[dtype];
  if (!Ctor) throw new Error(`unsupported vector dtype ${dtype}`);
  const data = new Ctor(values.length);
  for (let i = 0; i < values.length; i++) {
    const x = val(i);
    const fill = x === null ? 0 : x;
    data[i] = dtype === "int64" ? BigInt(Math.trunc(fill))
      : dtype === "bool" ? (fill ? 1 : 0) : fill;
  }
  const v = validity ? Uint8Array.from(validity, (x) => (x ? 1 : 0)) : null;
  return new nf.Series(name, dtype, data, { validity: v });
}

function makeTable(spec) {
  const cols = {};
  for (const [name, c] of Object.entries(spec.columns)) cols[name] = makeSeries(name, c);
  return new nf.Table(cols);
}

function plainSeries(s) {
  const n = s.length;
  const out = [];
  for (let i = 0; i < n; i++) {
    const valid = s.validity === null || s.validity[i] !== 0;
    if (!valid) { out.push(null); continue; }
    let v = s.data[i];
    if (typeof v === "bigint") v = Number(v);
    else if (typeof v === "boolean") v = v;
    else if (s.dtype === "text") v = s.dictionary ? s.dictionary[Number(v)] : String(v);
    else if (s.dtype === "bool") v = Boolean(v);
    out.push(v);
  }
  return out;
}

function plainTable(t) {
  const cols = {};
  for (const name of t.names()) cols[name] = plainSeries(t.column(name));
  return cols;
}

function checkColumn(got, want, rtol) {
  const values = plainSeries(got);
  const wantValid = want.validity ?? want.values.map(() => true);
  if (values.length !== want.values.length) return `length ${values.length} != ${want.values.length}`;  for (let i = 0; i < values.length; i++) {
    if (!wantValid[i]) {
      if (values[i] !== null) return `row ${i}: expected NULL, got ${values[i]}`;
      continue;
    }
    const g = values[i], w = want.values[i];
    if (w !== null && typeof w === "object") {
      if (w.nan) {
        if (typeof g !== "number" || !Number.isNaN(g)) return `row ${i}: ${g} is not NaN`;
        continue;
      }
      return `row ${i}: unknown expected marker ${JSON.stringify(w)}`;
    }
    if (w === null) continue;
    if (typeof w === "string" || typeof w === "boolean") {
      if (g !== w) return `row ${i}: ${g} != ${w}`;
    } else if (rtol === undefined) {
      if (g !== w) return `row ${i}: ${g} != ${w}`;
    } else if (Math.abs(g - w) > rtol * Math.max(1, Math.abs(w))) {
      return `row ${i}: ${g} != ${w} (rtol ${rtol})`;
    }
  }
  // Same lane rule as the Python runner: int32/int64 may differ (the package
  // narrows losslessly by policy), every other dtype must match.
  const ints = (d) => d === "int32" || d === "int64";
  if (got.dtype !== want.dtype && !(ints(got.dtype) && ints(want.dtype))) {
    return `dtype ${got.dtype} != ${want.dtype}`;
  }
  return null;
}

async function runCase(fam, c) {
  const p = c.params ?? {};
  if (fam.op === "group") {
    const t = makeTable(c.table);
    const out = await (await a.query(t).group(p.key, p.measures)).toTable();
    return ["table", out];
  }
  if (fam.op === "sort") {
    const t = makeTable(c.table);
    const ch = a.query(t).sort(...p.keys, { desc: p.desc });
    const out = await ch.toTable();
    return ["table", out];
  }
  if (fam.op === "rolling") {
    const t = makeTable(c.table);
    const e = nf.c(p.column).rolling(p.agg, p.window, p.min_periods, p.partition_by);
    const out = await a.query(t).derive("r", e).toTable();
    return ["column", out.column("r")];
  }
  if (fam.op === "shift") {
    const t = makeTable({ columns: { v: c.series } });
    const out = await a.query(t).derive("r", nf.c("v").shift(p.periods)).toTable();
    return ["column", out.column("r")];
  }
  if (fam.op === "reduce") {
    const t = makeTable({ columns: { v: c.series } });
    return ["scalar", await a.query(t).reduce(p.agg, "v")];
  }
  throw new Error(`unknown op ${fam.op}`);
}

export async function runAll(doc) {
  const entries = [];
  for (const fam of doc.families) {
    for (const c of fam.cases) {
      const entry = { contract: fam.contract, case: c.id, backend: "wasm" };
      const exp = c.expect;
      if (c.backends && !c.backends.includes("wasm")) {
        entry.status = "SKIP";
        entry.detail = "case is not applicable to this backend";
        entries.push(entry);
        continue;
      }
      try {
        const [kind, got] = await runCase(fam, c);
        if (exp.kind === "error") {
          entry.status = "FAIL";
          entry.detail = "expected a refusal, got a result";
        } else if (kind === "table") {
          let problem = null;
          const have = got.names();
          for (const [name, want] of Object.entries(exp.columns)) {
            if (!have.includes(name)) { problem = `missing ${name}`; break; }
            problem = checkColumn(got.column(name), want, exp.rtol);
            if (problem) { problem = `${name}: ${problem}`; break; }
          }
          entry.status = problem ? "FAIL" : "PASS";
          entry.detail = problem ?? "";
        } else if (kind === "column") {
          const problem = checkColumn(got, exp.column, exp.rtol);
          entry.status = problem ? "FAIL" : "PASS";
          entry.detail = problem ?? "";
        } else {
          let ok;
          const g = typeof got === "bigint" ? Number(got) : got;
          if (exp.value === null) ok = g === null || Number.isNaN(g);
          else if (exp.atol !== undefined) ok = Math.abs(g - exp.value) <= exp.atol;
          else if (exp.rtol !== undefined) {
            ok = Math.abs(g - exp.value) <= exp.rtol * Math.max(1, Math.abs(exp.value));
          } else ok = g === exp.value;
          entry.status = ok ? "PASS" : "FAIL";
          entry.detail = ok ? "" : `got ${String(got)}`;
        }
      } catch (e) {
        const msg = `${e.name ?? "Error"}: ${e.message}`;
        const unsupported = /unsupported|not supported|no .*capab|unknown op/i.test(msg);
        if (exp.kind === "error" && exp.match && msg.toLowerCase().includes(exp.match.toLowerCase())) {
          entry.status = "PASS";
          entry.detail = "refused as specified";
        } else if (unsupported) {
          entry.status = "UNSUPPORTED";
          entry.detail = msg.slice(0, 300);
        } else {
          entry.status = "FAIL";
          entry.detail = msg.slice(0, 300);
        }
      }
      entries.push(entry);
    }
  }
  return entries;
}

async function main() {
  const argv = process.argv.slice(2);
  const outArg = argv.indexOf("--out");
  const OUT = outArg >= 0 ? argv[outArg + 1] : join(HERE, "results_wasm.json");
  const doc = JSON.parse(readFileSync(VECTORS, "utf8"));
  const entries = await runAll(doc);
  writeFileSync(OUT, JSON.stringify(entries, null, 1) + "\n");
  const pass = entries.filter((e) => e.status === "PASS").length;
  console.log(`wasm: ${pass}/${entries.length} cases pass -> ${OUT}`);
  for (const e of entries) if (e.status !== "PASS") console.log(`  ${e.case}: ${e.status} ${e.detail}`);
}

if (process.argv[1] && pathToFileURL(process.argv[1]).href === import.meta.url) {
  await main();
}
