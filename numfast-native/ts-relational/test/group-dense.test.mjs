// Copyright (c) 2026 NumFast
// SPDX-License-Identifier: AGPL-3.0-only
// S15: differential check of the dense-by-code group lane against the sorted
// tuple lane on random tables. Both lanes are the same executor; forcing
// `_densePlan` to reject makes the sorted lane own the shape, so the two
// Tables must agree group by group (exact on integer lanes and min/max,
// within f64 rounding on floating sums/means/var, whose accumulation order
// legitimately differs between the strategies - Python's two lanes differ the
// same way).
import { test } from "node:test";
import assert from "node:assert/strict";

import { loadKernels, mapI32, mapScalarI32 } from "../../ts/dist/index.js";
import { App } from "../dist/index.js";
import { WasmExecutor } from "../dist/executor.js";
import { Series } from "../dist/series.js";
import { Table } from "../dist/table.js";

const bridge = await loadKernels();
const exec = new WasmExecutor(bridge, { mapI32, mapScalarI32 });
const app = new App(exec);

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

async function grouped(table, spec) {
  return (await app.query(table).group(spec.keys, spec.aggs, spec.ddof)).toTable();
}

async function withSortedLane(fn) {
  exec._densePlan = () => null;
  try {
    return await fn();
  } finally {
    delete exec._densePlan;
  }
}

function sameValue(a, b) {
  if (typeof a === "bigint" || typeof b === "bigint") return a === b;
  if (Number.isNaN(a) && Number.isNaN(b)) return true;
  if (a === b) return true;
  const scale = Math.max(Math.abs(a), Math.abs(b), 1e-300);
  return Math.abs(a - b) <= 1e-12 * scale;
}

function assertSameTable(dense, sorted, label) {
  assert.deepEqual(dense.names(), sorted.names(), label);
  for (const name of dense.names()) {
    const a = dense.column(name), b = sorted.column(name);
    assert.equal(a.dtype, b.dtype, `${label}: dtype of ${name}`);
    assert.equal(a.data.length, b.data.length, `${label}: length of ${name}`);
    for (let i = 0; i < a.data.length; i++) {
      assert.ok(sameValue(a.data[i], b.data[i]),
        `${label}: ${name}[${i}] dense=${a.data[i]} sorted=${b.data[i]}`);
    }
  }
}

function randomTable(r, opts) {
  const n = opts.n;
  const m = opts.m;
  const key = opts.key64 ? new BigInt64Array(n) : new Int32Array(n);
  for (let i = 0; i < n; i++) {
    const k = Math.floor(r() * m);
    if (opts.key64) key[i] = BigInt(k); else key[i] = k;
  }
  const iv = new Int32Array(n), fv = new Float64Array(n);
  const ivv = new Uint8Array(n), fvv = new Uint8Array(n);
  for (let i = 0; i < n; i++) {
    iv[i] = Math.floor(r() * 1000) - 500;
    fv[i] = r() * 100 - 50;
    if (opts.nulls && r() < 0.2) {
      ivv[i] = 0;
      fvv[i] = 0;
    } else {
      ivv[i] = 1;
      fvv[i] = 1;
      if (r() < 0.02) fv[i] = NaN;
    }
  }
  return new Table({
    k: new Series("k", opts.key64 ? "int64" : "int32", key),
    iv: new Series("iv", "int32", iv,
      { validity: opts.nulls ? ivv : null }),
    fv: new Series("fv", "float64", fv,
      { validity: opts.nulls ? fvv : null }),
  });
}

const OPS = ["sum", "count", "mean", "min", "max", "var", "std"];

for (const [label, opts] of [
  ["int32 key, 7 groups, no NULLs", { n: 5000, m: 7, key64: false, nulls: false }],
  ["int32 key, 40 groups, NULLs + NaN", { n: 5000, m: 40, key64: false, nulls: true }],
  ["int64 key, sparse domain", { n: 3000, m: 250, key64: true, nulls: true }],
  ["one group", { n: 1000, m: 1, key64: false, nulls: true }],
]) {
  test(`dense lane == sorted lane: ${label}`, async () => {
    const r = rng(42);
    const table = randomTable(r, opts);
    for (const ddof of [0, 1]) {
      const spec = {
        keys: ["k"],
        aggs: { iv: OPS, fv: OPS },
        ddof,
      };
      const dense = await grouped(table, spec);
      const sorted = await withSortedLane(() => grouped(table, spec));
      assertSameTable(dense, sorted, `${label} ddof=${ddof}`);
    }
  });
}

test("dense lane is actually taken for the small-domain shapes", async () => {
  const r = rng(42);
  const table = randomTable(r, { n: 5000, m: 40, key64: false, nulls: true });
  const key = exec._seriesBuf(table.column("k"));
  const plan = exec._densePlan([table.column("k")],
    [{ name: "iv", ops: ["sum"], series: table.column("iv") }], table.nrows);
  assert.notEqual(plan, null);
  assert.equal(plan.m, 40);
  // and it is rejected when the domain is far larger than the rows
  const wide = new Table({
    k: new Series("k", "int32", new Int32Array([0, 1_000_000_000])),
    v: new Series("v", "int32", new Int32Array([1, 2])),
  });
  assert.equal(exec._densePlan([wide.column("k")],
    [{ name: "v", ops: ["sum"], series: wide.column("v") }], wide.nrows), null);
  void key;
});
