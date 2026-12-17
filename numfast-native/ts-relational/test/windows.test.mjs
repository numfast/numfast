// Copyright (c) 2026 NumFast
// SPDX-License-Identifier: AGPL-3.0-only
// S14 Block 7: expanding, ewm and partition_by through the public Chain API
// over the shipped WASM kernels. Contract: S14_B7_WINDOW_CONTRACT.md.
import { test } from "node:test";
import assert from "node:assert/strict";

import { loadKernels, mapI32, mapScalarI32 } from "../../ts/dist/index.js";
import { App, RuntimeError, ValueError } from "../dist/index.js";
import { WasmExecutor } from "../dist/executor.js";
import { Series } from "../dist/series.js";
import { Table } from "../dist/table.js";

const bridge = await loadKernels();
const app = new App(new WasmExecutor(bridge, { mapI32, mapScalarI32 }));

const S = (name, dtype, data, opts = {}) => new Series(name, dtype, data, opts);
const T = (cols) => new Table(cols);

const near = (got, want, tol = 1e-12) => {
  assert.ok(Math.abs(got - want) <= tol * Math.max(Math.abs(got), Math.abs(want), 1),
    `${got} != ${want}`);
};

const base = T({
  v: S("v", "float64", new Float64Array([1, 2, 3, 4, 5])),
  k: S("k", "int32", new Int32Array([0, 1, 0, 0, 1])),
});

test("expanding aggregates over the growing window", async () => {
  const t = await (await app.query(base).derive("e", app.c("v").expanding("sum"))).toTable();
  assert.deepEqual([...t.column("e").data], [1, 3, 6, 10, 15]);
  const m = await (await app.query(base).derive(
    "e", app.c("v").expanding("mean", 2))).toTable();
  assert.equal(m.column("e").validity?.[0] ?? 1, 0);
  near(m.column("e").data[2], 2);
  const sd = await (await app.query(base).derive(
    "e", app.c("v").expanding("stddev"))).toTable();
  near(sd.column("e").data[4], Math.sqrt(2));
});

test("ewm adjust=true and adjust=false match the pinned formulas", async () => {
  const t = await (await app.query(base).derive(
    "e", app.c("v").ewm(0.5, null, true))).toTable();
  // N/W recurrence: 1, (0.5*1+2)/1.5, ...
  let num = 0, den = 0;
  const want = [1, 2, 3, 4, 5].map((x) => {
    num = num * 0.5 + x;
    den = den * 0.5 + 1;
    return num / den;
  });
  [...t.column("e").data].forEach((g, i) => near(g, want[i]));
  const f = await (await app.query(base).derive(
    "e", app.c("v").ewm(0.5, null, false))).toTable();
  const wantF = [1, 2, 3, 4, 5].reduce((acc, x) => {
    acc.push(acc.length === 0 ? x : 0.5 * acc[acc.length - 1] + 0.5 * x);
    return acc;
  }, []);
  [...f.column("e").data].forEach((g, i) => near(g, wantF[i]));
});

test("ewm span, min_periods and refusals", async () => {
  const t = await (await app.query(base).derive(
    "e", app.c("v").ewm(null, 2, true, 2))).toTable();
  assert.equal(t.column("e").validity?.[0] ?? 1, 0);
  assert.equal(t.column("e").validity?.[1], 1);
  const q = app.query(base);
  assert.throws(() => app.c("v").ewm(), /exactly one/);
  assert.throws(() => app.c("v").ewm(0.5, 3), /exactly one/);
  assert.throws(() => app.c("v").ewm(1.5), /alpha/);
  assert.throws(() => app.c("v").ewm(null, 0), /span/);
  assert.throws(() => app.c("v").ewm(0.5, null, true, -1), /min_periods/);
  void q;
});

test("partition_by restarts the window and keeps the input order", async () => {
  for (const agg of ["sum", "mean", "min", "max", "stddev"]) {
    const t = await (await app.query(base).derive(
      "e", app.c("v").rolling(agg, 2, 1, "k"))).toTable();
    const got = [...t.column("e").data].map(Number);
    const want = [];
    const v = [1, 2, 3, 4, 5], k = [0, 1, 0, 0, 1];
    for (let i = 0; i < v.length; i++) {
      // The last `window` rows of THIS row's partition, in input order.
      const win = [];
      for (let j = i; j >= 0 && win.length < 2; j--) if (k[j] === k[i]) win.push(v[j]);
      win.reverse();
      if (agg === "sum") want.push(win.reduce((a, b) => a + b, 0));
      else if (agg === "mean") want.push(win.reduce((a, b) => a + b, 0) / win.length);
      else if (agg === "min") want.push(Math.min(...win));
      else if (agg === "max") want.push(Math.max(...win));
      else {
        const m = win.reduce((a, b) => a + b, 0) / win.length;
        want.push(Math.sqrt(win.reduce((a, b) => a + (b - m) * (b - m), 0) / win.length));
      }
    }
    got.forEach((g, i) => near(g, want[i], 1e-9));
  }
});

test("partition_by expanding and its refusals", async () => {
  const t = await (await app.query(base).derive(
    "e", app.c("v").expanding("mean", 1, "k"))).toTable();
  const v = [1, 2, 3, 4, 5], k = [0, 1, 0, 0, 1];
  const want = [];
  for (let i = 0; i < v.length; i++) {
    const win = [];
    for (let j = 0; j <= i; j++) if (k[j] === k[i]) win.push(v[j]);
    want.push(win.reduce((a, b) => a + b, 0) / win.length);
  }
  [...t.column("e").data].forEach((g, i) => near(g, want[i]));
  const nullKey = T({
    v: S("v", "float64", new Float64Array([1, 2])),
    k: S("k", "int32", new Int32Array([0, 1]), { validity: new Uint8Array([1, 0]) }),
  });
  await assert.rejects(
    app.query(nullKey).derive("e", app.c("v").rolling("sum", 2, 1, "k")).toTable(),
    /NULL/);
});
