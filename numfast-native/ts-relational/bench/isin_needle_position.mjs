// Copyright (c) 2026 NumFast
// SPDX-License-Identifier: AGPL-3.0-only
// S12 isin: the OR-of-equals baseline's needle-position sensitivity.
//
// The OR composition resolves each needle with `dict.indexOf(value)` - a
// linear scan from position 0 (executor.ts compare case). The main matrix
// uses needles = the FIRST K dictionary entries, so that baseline is
// measured at its best case. This probe measures the same query with the
// needle at the START, MIDDLE and END of a D = 1e6 dictionary.
//
// Run: node bench/isin_needle_position.mjs
import * as nf from "../dist/index.js";

const D = 1_000_000;
const NS = [1_000, 100_000];
const ROUNDS = 5;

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

async function median(fn) {
  const vals = [];
  for (let r = 0; r < ROUNDS; r++) {
    const t0 = performance.now();
    await fn();
    vals.push(performance.now() - t0);
  }
  vals.sort((a, b) => a - b);
  return vals[Math.floor(vals.length / 2)];
}

const rand = rng(42);
const dictionary = Array.from({ length: D }, (_, i) => `v${i}`);
const app = await nf.app();
const q = app.c;
const rows = [];
for (const n of NS) {
  const codes = new Int32Array(n);
  const validity = new Uint8Array(n).fill(1);
  for (let i = 0; i < n; i++) codes[i] = Math.floor(rand() * D);
  const t = new nf.Table({
    t: new nf.Series("t", "text", codes, { dictionary, validity }),
  });
  for (const [label, needle] of [
    ["start", dictionary[0]],
    ["middle", dictionary[D >> 1]],
    ["end", dictionary[D - 1]],
  ]) {
    const eqMs = await median(async () => (
      await app.query(t).derive("m", q("t").eq(needle)).toTable()));
    const isinMs = await median(async () => (
      await app.query(t).derive("m", q("t").isin([needle])).toTable()));
    const row = { n, d: D, k: 1, needle_pos: label,
      or_eq_ms: Number(eqMs.toFixed(3)),
      isin_node_ms: Number(isinMs.toFixed(3)) };
    rows.push(row);
    console.log(JSON.stringify(row));
  }
}
