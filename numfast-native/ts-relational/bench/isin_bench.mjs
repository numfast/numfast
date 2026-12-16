// Copyright (c) 2026 NumFast
// SPDX-License-Identifier: AGPL-3.0-only
// S12 isin benchmark, Node/WASM side: the dictionary-LUT `isin` node vs the
// OR-of-equals composition (K compare passes + K masks), the only form the TS
// runtime had before the node (S12_ISIN_CONTRACT §1.2).
//
// Matrix: N {1e3, 1e5, 1e7} x D {10, 1e3, 1e6} x K {1, 2, 8, 64, 1024} x
// H {0, .5, 1}. Seed 42, fixed 5% NULL rows, median of 5. The composition is
// O(K*D) and skipped above the budget. Run:
//   node bench/isin_bench.mjs
import { mkdirSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

import { loadKernels, mapI32, mapScalarI32 } from "../../ts/dist/index.js";
import * as nf from "../dist/index.js";

const HERE = dirname(fileURLToPath(import.meta.url));
const SEED = 42, ROUNDS = 5, COMP_BUDGET = 5e7, COMP_ROW_BUDGET = 2e8;
const NULL_RATE = 0.05;
const NS = [1_000, 100_000, 10_000_000];
const DS = [10, 1_000, 1_000_000];
const KS = [1, 2, 8, 64, 1024];
const HS = [0, 0.5, 1];

// mulberry32: a deterministic PRNG so seed 42 means the same matrix every run
// (Node has no default_rng; the exact stream need not match Python, only the
// configuration does).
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

const bridge = await loadKernels();


function fixture(rand, n, d, k, h) {
  const dictionary = Array.from({ length: d }, (_, i) => `v${i}`);
  const kEff = Math.min(k, d);
  const needles = dictionary.slice(0, kEff);
  const codes = new Int32Array(n);
  const validity = new Uint8Array(n);
  let hits = 0;
  for (let i = 0; i < n; i++) {
    const hit = rand() < h;
    if (kEff === d) { codes[i] = Math.floor(rand() * d); hits += 1; }
    else if (hit) { codes[i] = Math.floor(rand() * kEff); hits += 1; }
    else codes[i] = kEff + Math.floor(rand() * (d - kEff));
    validity[i] = rand() >= NULL_RATE ? 1 : 0;
  }
  return { dictionary, needles, codes, validity,
    effH: kEff === d ? 1 : hits / n };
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

function tableOf({ dictionary, codes, validity }) {
  return new nf.Table({
    t: new nf.Series("t", "text", codes, { dictionary, validity }),
  });
}

function orEqExpr(q, needles) {
  let e = q("t").eq(needles[0]);
  for (const v of needles.slice(1)) e = e.or_(q("t").eq(v));
  return e;
}

// Stage split: the LUT build in wasm memory, one gather, one gate - exactly
// the buffers the executor uses.
function stages(d, ranks, codes, validity) {
  bridge.reset(); // the arena is a bump allocator: reuse blocks across rows
  const lutPtr = bridge.alloc(d, 8);
  let t0 = performance.now();
  const lut = bridge.u8v(lutPtr, d);
  lut.fill(0);
  for (const r of ranks) lut[r] = 1;
  const lutMs = performance.now() - t0;
  const onesPtr = bridge.alloc(d, 8);
  bridge.u8v(onesPtr, d).fill(1);
  const codePtr = bridge.put(codes);
  const outPtr = bridge.alloc(Math.max(codes.length, 1), 8);
  const ovPtr = bridge.alloc(Math.max(codes.length, 1), 8);
  t0 = performance.now();
  const rc = bridge.ex.nf_gather_u8(
    lutPtr, onesPtr, d, codePtr, codes.length, outPtr, ovPtr);
  const gatherMs = performance.now() - t0;
  if (rc !== 0) throw new Error(`gather rc=${rc}`);
  let gateMs = 0;
  if (validity !== null) {
    const vp = bridge.put(validity);
    const gatedPtr = bridge.alloc(codes.length, 8);
    t0 = performance.now();
    const rc2 = bridge.ex.nf_mask_and(outPtr, vp, codes.length, gatedPtr);
    gateMs = performance.now() - t0;
    if (rc2 !== 0) throw new Error(`mask_and rc=${rc2}`);
  }
  return { lutMs, gatherMs, gateMs };
}

// --- rank resolution stages ------------------------------------------------
// Mirrors chain.ts _resolveRanks: below RANK_SORTED_MIN the O(D) Map lane is
// kept; above it the dictionary gets one ascending scan and, when it is
// already sorted, every needle is one binary search. No index is cached in
// TS, so "cold" and "warm" are the same by construction.
const RANK_SORTED_MIN = 100;

function ascending(dict) {
  for (let i = 1; i < dict.length; i++) if (dict[i - 1] >= dict[i]) return false;
  return true;
}

function mapResolve(dict, needles) {
  const rank = new Map();
  for (let i = 0; i < dict.length; i++) {
    if (rank.has(dict[i])) throw new Error("duplicate " + dict[i]);
    rank.set(dict[i], i);
  }
  const out = new Set();
  for (const n of needles) {
    const r = rank.get(n);
    if (r !== undefined) out.add(r);
  }
  return [...out].sort((a, b) => a - b);
}

function bisectResolve(dict, needles) {
  const out = new Set();
  for (const n of needles) {
    let lo = 0, hi = dict.length;
    while (lo < hi) {
      const mid = (lo + hi) >>> 1;
      if (dict[mid] < n) lo = mid + 1; else hi = mid;
    }
    if (lo < dict.length && dict[lo] === n) out.add(lo);
  }
  return [...out].sort((a, b) => a - b);
}

async function rankStages(dict, needles) {
  const mapMs = await median(() => mapResolve(dict, needles));
  const scanMs = await median(() => ascending(dict));
  const sorted = ascending(dict);
  const bisMs = await median(() => bisectResolve(dict, needles));
  const path = dict.length >= RANK_SORTED_MIN && sorted ? "sorted" : "map";
  return {
    rank_path: path,
    rank_map_ms: Number(mapMs.toFixed(3)),
    rank_scan_ms: Number(scanMs.toFixed(4)),
    rank_bisect_ms: Number(bisMs.toFixed(4)),
    rank_policy_ms: Number((path === "sorted" ? scanMs + bisMs : mapMs).toFixed(3)),
  };
}

const rand = rng(SEED);
const rows = [];
for (const n of NS) {
  for (const d of DS) {
    for (const k of KS) {
      if (k > d) continue; // impossible: no K distinct needles above D
      for (const h of HS) {
        const fx = fixture(rand, n, d, k, h);
        const app = await nf.app(); // fresh arena per config (see above)
        const q = app.c;
        const table = tableOf(fx);
        const rank = new Map(fx.dictionary.map((v, i) => [v, i]));
        const ranks = [...new Set(fx.needles.map((v) => rank.get(v)))].sort((a, b) => a - b);
        const bindMs = await median(
          () => app.query(table).derive("m", q("t").isin(fx.needles)));
        const nodeMs = await median(
          async () => (await app.query(table).derive("m", q("t").isin(fx.needles)).toTable()));
        const st = stages(d, ranks, fx.codes, fx.validity);
        const rk = await rankStages(fx.dictionary, fx.needles);
        let compMs = null;
        if (k * d <= COMP_BUDGET && k * n <= COMP_ROW_BUDGET) {
          compMs = await median(async () => {
            app.query(table);
            await app.query(table).derive("m", orEqExpr(q, fx.needles)).toTable();
          });
        }
        let strEqMs = null;
        if (k === 1) {
          strEqMs = await median(async () => (
            await app.query(table).derive("e", q("t").strEq(fx.needles[0])).toTable()));
        }
        const row = {
          n, d, k, h, eff_h: Number(fx.effH.toFixed(3)),
          bind_ms: Number(bindMs.toFixed(3)),
          ...rk,
          lut_ms: Number(st.lutMs.toFixed(4)),
          gather_ms: Number(st.gatherMs.toFixed(3)),
          gate_ms: Number(st.gateMs.toFixed(3)),
          node_ms: Number(nodeMs.toFixed(3)),
          comp_ms: compMs === null ? null : Number(compMs.toFixed(3)),
          speedup: compMs === null ? null : Number((compMs / nodeMs).toFixed(2)),
          str_eq_ms: strEqMs === null ? null : Number(strEqMs.toFixed(3)),
          node_vs_str_eq: strEqMs === null ? null : Number((nodeMs / strEqMs).toFixed(2)),
        };
        rows.push(row);
        console.log(JSON.stringify(row));
      }
    }
  }
}
// --- rank-resolution threshold sweep (both dictionary orders) -------------
// The matrix dictionary is `v0..v{D-1}` (NOT lexicographically sorted), so it
// exercises the Map lane. The engine's own dictionaries are sorted; the
// sweep records both shapes so the crossover is visible.
const SWEEP_DS = [10, 30, 100, 300, 1000, 3000, 10000, 30000, 100000,
  300000, 1000000];
const sweep = [];
for (const [order, mk] of [["lex", (i) => `v${String(i).padStart(7, "0")}`],
  ["v", (i) => `v${i}`]]) {
  for (const d of SWEEP_DS) {
    const dict = Array.from({ length: d }, (_, i) => mk(i));
    for (const k of [1, 8, 1024]) {
      if (k > d) continue;
      const r = {
        sweep_d: d, sweep_k: k, sweep_order: order,
        ...await rankStages(dict, dict.slice(0, k)),
      };
      sweep.push(r);
      console.log(JSON.stringify(r));
    }
  }
}
mkdirSync(join(HERE, "out"), { recursive: true });
const { writeFileSync } = await import("node:fs");
writeFileSync(join(HERE, "out", "isin_bench_results.json"),
  JSON.stringify({ matrix: rows, rank_sweep: sweep }, null, 1) + "\n");
console.log(`\nwrote ${rows.length} matrix rows + ${sweep.length} sweep rows`);
