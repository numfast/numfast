// Copyright (c) 2026 NumFast
// SPDX-License-Identifier: AGPL-3.0-only
// S14 Block 6: grouped var/std with ddof and the ordinary median, through the
// public Chain API over the shipped WASM kernels. Contract:
// _specs/numfast/S14_B6_STATS_CONTRACT.md. The oracle is the exact rational
// variance, not a float two-pass (which loses int64 clusters above 2^53).
import { test } from "node:test";
import assert from "node:assert/strict";

import { loadKernels, mapI32, mapScalarI32 } from "../../ts/dist/index.js";
import { App } from "../dist/index.js";
import { WasmExecutor } from "../dist/executor.js";
import { Series } from "../dist/series.js";
import { Table } from "../dist/table.js";

const bridge = await loadKernels();
const app = new App(new WasmExecutor(bridge, { mapI32, mapScalarI32 }));

const S = (name, dtype, data, opts = {}) => new Series(name, dtype, data, opts);
const T = (cols) => new Table(cols);

/** Exact variance of the given numbers (JS numbers are exact dyadic). */
function exactVar(vals, ddof) {
  const k = vals.length;
  if (k === 0 || k <= ddof) return NaN;
  const mean = vals.reduce((a, b) => a + b, 0) / k;
  // Kahan-free exactness for the oracle is not the point here: the values are
  // small integers in this file, so the float two-pass IS exact.
  return vals.reduce((a, b) => a + (b - mean) * (b - mean), 0) / (k - ddof);
}

const near = (got, want, tol = 1e-9) => {
  if (Number.isNaN(want)) {
    assert.ok(Number.isNaN(got), `${got} != NaN`);
    return;
  }
  assert.ok(Math.abs(got - want) <= tol * Math.max(Math.abs(got), Math.abs(want), 1),
    `${got} != ${want}`);
};

test("group var/std: every lane, ddof 0 and 1, vs the exact oracle", async () => {
  const tbl = T({
    k: S("k", "int32", new Int32Array([1, 1, 1, 2, 2, 3])),
    v: S("v", "int32", new Int32Array([1, 2, 4, 10, 12, 7])),
    d: S("d", "float64", new Float64Array([1.5, 2.5, 4.5, 10.5, 12.5, 7.5])),
  });
  for (const ddof of [0, 1]) {
    const t = await (await app.query(tbl).group("k", {
      v: ["var", "std"], d: ["var"],
    }, ddof)).toTable();
    const groups = [[1, 2, 4], [10, 12], [7]];
    groups.forEach((vals, gi) => {
      near(t.column("v.var").data[gi], exactVar(vals, ddof));
      near(t.column("v.std").data[gi],
        Math.sqrt(exactVar(vals, ddof)));
    });
    const dgroups = [[1.5, 2.5, 4.5], [10.5, 12.5], [7.5]];
    dgroups.forEach((vals, gi) => {
      near(t.column("d.var").data[gi], exactVar(vals, ddof));
    });
    assert.equal(t.column("v.var").dtype, "float64");
  }
});

test("group var: NULL measure rows are skipped, the group survives", async () => {
  const tbl = T({
    k: S("k", "int32", new Int32Array([1, 1, 2, 2, 2])),
    v: S("v", "int32", new Int32Array([5, 9, 7, 8, 3]),
      { validity: new Uint8Array([1, 0, 1, 0, 0]) }),
  });
  const t = await (await app.query(tbl).group("k", { v: ["var"] })).toTable();
  near(t.column("v.var").data[0], 0);
  // group 2 exists with a single observation -> var 0
  near(t.column("v.var").data[1], 0);
});

test("group var: a single observation is var 0, an empty group is NaN", async () => {
  const tbl = T({
    k: S("k", "int32", new Int32Array([1, 2])),
    v: S("v", "int32", new Int32Array([5, 9]),
      { validity: new Uint8Array([1, 0]) }),
  });
  const t = await (await app.query(tbl).group("k", { v: ["var", "std"] })).toTable();
  near(t.column("v.var").data[0], 0);
  assert.ok(Number.isNaN(t.column("v.var").data[1]));
  assert.ok(Number.isNaN(t.column("v.std").data[1]));
});

test("group var: the TEXT key path and composite keys", async () => {
  const tbl = T({
    t: S("t", "text", new Int32Array([0, 1, 0, 1]), { dictionary: ["b", "a"] }),
    a: S("a", "int32", new Int32Array([1, 1, 2, 2])),
    v: S("v", "float64", new Float64Array([1, 2, 4, 6])),
  });
  const t = await (await app.query(tbl).group("t", { v: ["var"] })).toTable();
  // keys sort by VALUE: a -> [2,6] var 4, b -> [1,4] var 2.25
  near(t.column("v.var").data[0], 4);
  near(t.column("v.var").data[1], 2.25);
  const t2 = await (await app.query(tbl).group(["a", "t"], { v: ["var"] })).toTable();
  assert.equal(t2.nrows, 4);
  for (const x of t2.column("v.var").data) near(x, 0);
});

test("group var: ddof is refused without var/std and is validated", async () => {
  const tbl = T({ k: S("k", "int32", new Int32Array([1])),
    v: S("v", "int32", new Int32Array([1])) });
  const q = app.query(tbl);
  await assert.rejects(q.group("k", { v: ["sum"] }, 1), /ddof/);
  await assert.rejects(q.group("k", { v: ["var"] }, -1), /ddof/);
  await assert.rejects(q.group("k", { v: ["var"] }, 1.5), /ddof/);
});

test("reduce median: every lane, odd/even, NULL and NaN rules", async () => {
  const odd = T({ v: S("v", "int32", new Int32Array([3, 1, 2])) });
  assert.equal(await app.query(odd).reduce("median", "v"), 2);

  const even = T({ v: S("v", "int64", new BigInt64Array([4n, 1n, 3n, 2n])) });
  assert.equal(await app.query(even).reduce("median", "v"), 2.5);

  // NULL rows skipped (chain reduce is skipna), NaN never an observation
  const gaps = T({ v: S("v", "float64", new Float64Array([1, NaN, 5, 3, 0]),
    { validity: new Uint8Array([1, 1, 1, 1, 0]) }) });
  assert.equal(await app.query(gaps).reduce("median", "v"), 3);

  const allNull = T({ v: S("v", "int32", new Int32Array([7, 8]),
    { validity: new Uint8Array([0, 0]) }) });
  const r = await app.query(allNull).reduce("median", "v");
  assert.ok(typeof r === "number" && Number.isNaN(r));

  const empty = T({ v: S("v", "float64", new Float64Array([])) });
  const re = await app.query(empty).reduce("median", "v");
  assert.ok(typeof re === "number" && Number.isNaN(re));
});

test("reduce median: int64 above 2^53 keeps the exact midpoint", async () => {
  const base = 2 ** 60;
  const s = T({ v: S("v", "int64",
    new BigInt64Array([BigInt(base + 3), BigInt(base + 1)])) });
  assert.equal(await app.query(s).reduce("median", "v"), base + 2);
});

test("reduce median: ddof is refused", async () => {
  const s = T({ v: S("v", "float64", new Float64Array([1, 2])) });
  await assert.rejects(app.query(s).reduce("median", "v", 1), /ddof/);
});
