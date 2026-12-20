// Copyright (c) 2026 NumFast
// SPDX-License-Identifier: AGPL-3.0-only
//
// Cross-language check: read a Python-written NFS v1 file with the independent
// JavaScript reader and compare every column to the expected JSON (which was
// produced from the original in-memory Series, not from a NumFast reader).
//
//   node benchmarks/s21_storage/js/test_reader.mjs \
//        benchmarks/s21_storage/js/golden/sample-fast.nfs
//
// Every *.nfs in the folder is checked against its .expected.json.

import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { openNfs } from "./nfs_reader.mjs";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const GOLD = path.join(HERE, "golden");

function sameValue(a, b) {
  if (typeof b === "string" && ["NaN", "Infinity", "-Infinity"].includes(b)) {
    if (b === "NaN") return typeof a === "number" && Number.isNaN(a);
    return a === (b === "Infinity" ? Infinity : -Infinity);
  }
  if (typeof b === "string") return String(a) === b; // int64 as decimal text
  if (typeof b === "boolean") return Boolean(a) === b;
  if (typeof a === "bigint") return Number(a) === b;
  return a === b;
}

function asArray(values) {
  if (values === null || values === undefined) return [];
  if (ArrayBuffer.isView(values)) return Array.from(values);
  return Array.from(values);
}

let failed = 0;
const files = fs.readdirSync(GOLD).filter((f) => f.endsWith(".nfs")).sort();
if (files.length === 0) throw new Error("no golden files: run make_golden.py");
for (const f of files) {
  const snap = await openNfs(fs.readFileSync(path.join(GOLD, f)));
  const exp = JSON.parse(fs.readFileSync(path.join(GOLD, f + ".expected.json"), "utf8"));
  let bad = 0;
  for (const c of exp.columns) {
    const got = await snap.readColumn(c.name);
    const vals = asArray(got.values);
    if (vals.length !== c.values.length) {
      console.log(`FAIL ${f} ${c.name}: length ${vals.length} != ${c.values.length}`);
      bad++;
      continue;
    }
    for (let i = 0; i < vals.length; i++) {
      if (!sameValue(vals[i], c.values[i])) {
        console.log(`FAIL ${f} ${c.name}[${i}]: ${vals[i]} != ${c.values[i]}`);
        bad++;
        break;
      }
    }
    if (c.dictionary !== null) {
      const dict = got.dictionary.values;
      if (dict.length !== c.dictionary.length) {
        console.log(`FAIL ${f} ${c.name}: dictionary ${dict.length} != ${c.dictionary.length}`);
        bad++;
      } else {
        for (let i = 0; i < dict.length; i++) {
          if (String(dict[i]) !== c.dictionary[i]) {
            console.log(`FAIL ${f} ${c.name}: dict[${i}] ${dict[i]} != ${c.dictionary[i]}`);
            bad++;
            break;
          }
        }
      }
    }
    if (c.validity === null) {
      if (got.validity !== null && got.validity !== undefined) {
        console.log(`FAIL ${f} ${c.name}: unexpected validity mask`);
        bad++;
      }
    } else {
      const v = asArray(got.validity);
      if (v.length !== c.validity.length || v.some((x, i) => Number(x) !== c.validity[i])) {
        console.log(`FAIL ${f} ${c.name}: validity differs`);
        bad++;
      }
    }
  }
  if (bad === 0) console.log(`PASS ${f}: ${exp.columns.length} columns, ${exp.rows} rows`);
  else failed += bad;
}
if (failed) {
  console.log(`FAILED: ${failed} mismatches`);
  process.exit(1);
}
console.log("PASS: every golden file matches the independent JS reader");
