// Copyright (c) 2026 NumFast
// SPDX-License-Identifier: AGPL-3.0-only
// S4: grouping and aggregation through the public Chain API over the shipped
// WASM kernels. Expectations are the CPU driver's (probed independently).
import { test } from "node:test";
import assert from "node:assert/strict";

import { loadKernels, mapI32, mapScalarI32 } from "../../ts/dist/index.js";
import { App, RuntimeError, ValueError } from "../dist/index.js";
import { WasmExecutor } from "../dist/executor.js";
import { Series } from "../dist/series.js";
import { bufferCtor } from "../dist/dtypes.js";
import { Table } from "../dist/table.js";

const bridge = await loadKernels();
const app = new App(new WasmExecutor(bridge, { mapI32, mapScalarI32 }));

const S = (name, dtype, data, opts = {}) => new Series(name, dtype, data, opts);
const T = (cols) => new Table(cols);

const base = T({
  k: S("k", "int32", new Int32Array([3, 1, 3, 2, 1, 3])),
  v: S("v", "int32", new Int32Array([10, 20, 30, 40, 50, 60])),
  f: S("f", "float64", new Float64Array([1.5, 2.5, 3.5, 4.5, 5.5, 6.5])),
});

test("single-key group: every aggregate over int32", async () => {
  const grouped = await app.query(base).group("k", {
    v: ["sum", "count", "mean", "min", "max", "nunique"],
  });
  const t = await grouped.toTable();
  assert.deepEqual([...t.column("k").data], [1n, 2n, 3n]);
  assert.equal(t.column("k").dtype, "int64"); // CPU: grouped key is int64
  assert.deepEqual([...t.column("v.sum").data], [70n, 40n, 100n]);
  assert.deepEqual([...t.column("v.count").data], [2n, 1n, 3n]);
  assert.deepEqual([...t.column("v.mean").data], [35, 40, 100 / 3]);
  assert.deepEqual([...t.column("v.min").data], [20, 40, 10]);
  assert.equal(t.column("v.min").dtype, "int32");
  assert.deepEqual([...t.column("v.max").data], [50, 40, 60]);
  assert.deepEqual([...t.column("v.nunique").data], [2n, 1n, 3n]);
  for (const n of t.names()) assert.equal(t.column(n).validity, null);
});

test("group is async by contract and returns a Chain", async () => {
  const p = app.query(base).group("k", { v: ["sum"] });
  assert.ok(p instanceof Promise);
  const chain = await p;
  assert.equal(typeof chain.filter, "function");
  const t = await chain.filter(app.c("v.sum").gt(50)).toTable();
  assert.deepEqual([...t.column("k").data], [1n, 3n]);
});

test("an all-NULL measure keeps its group (key set decides)", async () => {
  const tbl = T({
    k: S("k", "int32", new Int32Array([1, 1, 2, 2, 3])),
    v: S("v", "int32", new Int32Array([10, 20, 30, 40, 50]),
      { validity: new Uint8Array([1, 0, 1, 0, 0]) }),
  });
  const t = await (await app.query(tbl).group("k", { v: ["sum", "count", "mean", "min"] })).toTable();
  // owner contract 2026-12-15: the group set is the key validity; a measure's
  // NULLs decide only what that measure sees (sum 0, count 0, mean/min NaN).
  assert.deepEqual([...t.column("k").data], [1n, 2n, 3n]);
  assert.deepEqual([...t.column("v.sum").data], [10n, 30n, 0n]);
  assert.deepEqual([...t.column("v.count").data], [1n, 1n, 0n]);
  assert.ok(Number.isNaN(t.column("v.mean").data[2]));
  assert.ok(Number.isNaN(t.column("v.min").data[2]));
});

test("multi-measure group keeps the key set and per-measure counts", async () => {
  const tbl = T({
    k: S("k", "int32", new Int32Array([1, 1, 2])),
    a: S("a", "int32", new Int32Array([5, 6, 7]),
      { validity: new Uint8Array([0, 0, 1]) }),
    b: S("b", "int32", new Int32Array([5, 6, 7])),
  });
  const t = await (await app.query(tbl).group("k", {
    a: ["sum", "count", "mean", "min"], b: ["sum", "count"],
  })).toTable();
  assert.deepEqual([...t.column("k").data], [1n, 2n]);
  assert.deepEqual([...t.column("a.sum").data], [0n, 7n]);
  assert.deepEqual([...t.column("a.count").data], [0n, 1n]);
  assert.ok(Number.isNaN(t.column("a.mean").data[0]));
  // an empty int min group turns the whole column into float64 NaN
  assert.equal(t.column("a.min").dtype, "float64");
  assert.ok(Number.isNaN(t.column("a.min").data[0]));
  assert.deepEqual([...t.column("b.sum").data], [11n, 7n]);
  assert.deepEqual([...t.column("b.count").data], [2n, 1n]);
});

test("NaN is a value in a measure (sum/min/max propagate, count counts it)", async () => {
  const tbl = T({
    k: S("k", "int32", new Int32Array([1, 1, 2])),
    d: S("d", "float64", new Float64Array([1, NaN, 3])),
  });
  const t = await (await app.query(tbl).group("k", {
    d: ["sum", "count", "min", "max"],
  })).toTable();
  assert.ok(Number.isNaN(t.column("d.sum").data[0]));
  assert.deepEqual([...t.column("d.count").data], [2n, 1n]);
  assert.ok(Number.isNaN(t.column("d.min").data[0]));
  assert.ok(Number.isNaN(t.column("d.max").data[0]));
});

test("int64 keys and measures stay exact", async () => {
  const tbl = T({
    k: S("k", "int64", new BigInt64Array([2n, 1n, 2n])),
    v: S("v", "int64", new BigInt64Array([2n ** 60n, 1n, 2n ** 60n + 1n])),
  });
  const t = await (await app.query(tbl).group("k", {
    v: ["sum", "min", "max"],
  })).toTable();
  assert.deepEqual([...t.column("k").data], [1n, 2n]);
  // exact int64: the CPU's f64 carry lane would round 2^61+1 to 2^61
  assert.deepEqual([...t.column("v.sum").data], [1n, 2n ** 61n + 1n]);
  assert.deepEqual([...t.column("v.min").data], [1n, 2n ** 60n]);
  assert.deepEqual([...t.column("v.max").data], [1n, 2n ** 60n + 1n]);
});

test("int64 sum wraps like NumPy int64", async () => {
  const tbl = T({
    k: S("k", "int32", new Int32Array([1, 1])),
    v: S("v", "int64", new BigInt64Array([2n ** 62n, 2n ** 62n])),
  });
  const t = await (await app.query(tbl).group("k", { v: ["sum"] })).toTable();
  assert.equal(t.column("v.sum").data[0], -9223372036854775808n);
});

test("text keys: group by dictionary rank, dictionary preserved", async () => {
  const tbl = T({
    t: S("t", "text", new Int32Array([1, 0, 1, 0]), { dictionary: ["a", "b"] }),
    v: S("v", "int32", new Int32Array([1, 2, 3, 4])),
  });
  const t = await (await app.query(tbl).group("t", { v: ["sum", "count"] })).toTable();
  assert.equal(t.column("t").dtype, "text");
  assert.deepEqual([...t.column("t").dictionary], ["a", "b"]);
  assert.deepEqual([...t.column("t").data], [0, 1]);
  assert.deepEqual([...t.column("v.sum").data], [6n, 4n]);
  assert.deepEqual([...t.column("v.count").data], [2n, 2n]);
});

test("composite group: lexicographic key order, sum/count/mean", async () => {
  const tbl = T({
    a: S("a", "int32", new Int32Array([1, 2, 1, 2])),
    b: S("b", "int32", new Int32Array([10, 10, 20, 10])),
    v: S("v", "int32", new Int32Array([1, 2, 3, 4])),
  });
  const t = await (await app.query(tbl).group(["a", "b"], {
    v: ["sum", "count", "mean"],
  })).toTable();
  assert.deepEqual([...t.column("a").data], [1n, 1n, 2n]);
  assert.deepEqual([...t.column("b").data], [10n, 20n, 10n]);
  assert.deepEqual([...t.column("v.sum").data], [1n, 3n, 6n]);
  assert.deepEqual([...t.column("v.count").data], [1n, 1n, 2n]);
  assert.deepEqual([...t.column("v.mean").data], [1, 3, 3]);
});

test("composite group with text key and nullable measure", async () => {
  const tbl = T({
    a: S("a", "int32", new Int32Array([1, 1, 2])),
    t: S("t", "text", new Int32Array([0, 1, 0]), { dictionary: ["x", "y"] }),
    v: S("v", "float64", new Float64Array([1.5, 2.5, 3.5]),
      { validity: new Uint8Array([1, 0, 1]) }),
  });
  const t = await (await app.query(tbl).group(["a", "t"], {
    v: ["sum", "count", "mean"],
  })).toTable();
  // owner contract 2026-12-15: one measure follows the same key rule as
  // several, so the (1,y) all-NULL group exists with sum 0 and count 0.
  assert.deepEqual([...t.column("a").data], [1n, 1n, 2n]);
  assert.deepEqual([...t.column("t").data], [0, 1, 0]);
  assert.deepEqual([...t.column("v.sum").data], [1.5, 0, 3.5]);
  assert.deepEqual([...t.column("v.count").data], [1n, 0n, 1n]);
  assert.ok(Number.isNaN(t.column("v.mean").data[1]));
});

test("empty input: empty grouped table with the contract dtypes", async () => {
  const tbl = T({
    k: S("k", "int32", new Int32Array()),
    v: S("v", "int32", new Int32Array()),
  });
  const t = await (await app.query(tbl).group("k", { v: ["sum", "count"] })).toTable();
  assert.equal(t.nrows, 0);
  assert.equal(t.column("k").dtype, "int64");
  assert.equal(t.column("v.sum").dtype, "int64");
  assert.equal(t.column("v.count").dtype, "int64");
});

test("group refusals match the v0 contract", async () => {
  const nullKey = T({
    k: S("k", "int32", new Int32Array([1, 2]), { validity: new Uint8Array([1, 0]) }),
    v: S("v", "int32", new Int32Array([1, 2])),
  });
  await assert.rejects(app.query(nullKey).group("k", { v: ["sum"] }),
    /NULL rows; v0 does not group NULL keys/);
  const textMeasure = T({
    k: S("k", "int32", new Int32Array([1])),
    t: S("t", "text", new Int32Array([0]), { dictionary: ["a"] }),
  });
  await assert.rejects(app.query(textMeasure).group("k", { t: ["sum"] }),
    /TEXT column/);
  await assert.rejects(app.query(base).group("zzz", { v: ["sum"] }), /no column/);
  await assert.rejects(app.query(base).group("k", { zzz: ["sum"] }), /no column/);
  await assert.rejects(app.query(base).group("k", { v: ["median"] }),
    /unknown aggregate/);
  await assert.rejects(app.query(base).group("k", {}), /non-empty/);
  const comp = T({
    a: S("a", "int32", new Int32Array([1])),
    b: S("b", "int32", new Int32Array([1])),
    v: S("v", "int32", new Int32Array([1])),
  });
  await assert.rejects(app.query(comp).group(["a", "b"], { v: ["min"] }),
    /composite keys/);
  await assert.rejects(app.query(comp).group(["a", "b"], { v: ["nunique"] }),
    /composite keys/);
  await assert.rejects(app.query(comp).group(["a", "a"], { v: ["sum"] }),
    /duplicate key columns/);
});

test("an executor without group refuses by name", async () => {
  const noGroup = new App({
    async execute(nodes, outputs) {
      const out = {};
      for (const [name, spec] of Object.entries(outputs)) {
        const dtype = spec.dtype ?? "int32";
        const ctor = bufferCtor(dtype);
        out[name] = new Series(name, dtype,
          new ctor(dtype === "int64" ? [1n] : [1]));
      }
      return out;
    },
  });
  await assert.rejects(noGroup.query(base).group("k", { v: ["sum"] }),
    /no group capability/);
});

test("nunique with per-measure NULLs", async () => {
  const tbl = T({
    k: S("k", "int32", new Int32Array([1, 1, 1, 2, 2])),
    v: S("v", "int32", new Int32Array([5, 5, 6, 7, 7]),
      { validity: new Uint8Array([1, 0, 1, 1, 1]) }),
  });
  const t = await (await app.query(tbl).group("k", { v: ["nunique"] })).toTable();
  // group 1: valid values [5,6] -> 2 ; group 2: [7,7] -> 1
  assert.deepEqual([...t.column("v.nunique").data], [2n, 1n]);
});

test("group output feeds the rest of the chain", async () => {
  const grouped = await app.query(base).group("k", { v: ["sum"] });
  const t = await grouped.sort("v.sum", { desc: true }).limit(2).toTable();
  assert.deepEqual([...t.column("k").data], [3n, 1n]);
  assert.deepEqual([...t.column("v.sum").data], [100n, 70n]);
});

test("group over a filtered chain (row space is current)", async () => {
  const t = await (await app.query(base)
    .filter(app.c("v").gt(25))
    .group("k", { v: ["sum", "count"] })).toTable();
  assert.deepEqual([...t.column("k").data], [1n, 2n, 3n]);
  assert.deepEqual([...t.column("v.sum").data], [50n, 40n, 90n]);
});

test("nunique in a multi-measure group skips NULL rows", async () => {
  const tbl = T({
    k: S("k", "int32", new Int32Array([1, 1, 1, 2, 2])),
    v: S("v", "int32", new Int32Array([5, 5, 6, 7, 7]),
      { validity: new Uint8Array([1, 0, 1, 1, 1]) }),
    w: S("w", "int32", new Int32Array([1, 2, 3, 4, 5])),
  });
  const t = await (await app.query(tbl).group("k", {
    v: ["nunique"], w: ["count"],
  })).toTable();
  // group 1 valid v values are [5,6] -> 2 (the NULL 5 must not count)
  assert.deepEqual([...t.column("v.nunique").data], [2n, 1n]);
});

test("nunique is integer-measure only", async () => {
  const tbl = T({
    k: S("k", "int32", new Int32Array([1, 1])),
    f: S("f", "float64", new Float64Array([1.5, 2.5])),
  });
  await assert.rejects(app.query(tbl).group("k", { f: ["nunique"] }),
    /needs integer values/);
});

test("empty input keeps the aggregate dtypes", async () => {
  const tbl = T({
    k: S("k", "int32", new Int32Array()),
    v: S("v", "int32", new Int32Array()),
  });
  const t = await (await app.query(tbl).group("k", {
    v: ["sum", "count", "mean", "min", "max"],
  })).toTable();
  assert.equal(t.column("v.sum").dtype, "int64");
  assert.equal(t.column("v.count").dtype, "int64");
  assert.equal(t.column("v.mean").dtype, "float64");
  assert.equal(t.column("v.min").dtype, "int32");
  assert.equal(t.column("v.max").dtype, "int32");
});

test("signed zero in a group min/max: the SECOND operand wins ties", async () => {
  // measured CPU rule (np.minimum/np.maximum reduceat):
  // [0.0, -0.0] -> -0.0 for both; [-0.0, 0.0] -> +0.0 for both
  const tbl = T({
    k: S("k", "int32", new Int32Array([1, 1, 2, 2])),
    z: S("z", "float64", new Float64Array([0, -0, -0, 0])),
  });
  const t = await (await app.query(tbl).group("k", { z: ["min", "max"] })).toTable();
  assert.ok(Object.is(t.column("z.min").data[0], -0));
  assert.ok(Object.is(t.column("z.max").data[0], -0));
  assert.ok(Object.is(t.column("z.min").data[1], 0));
  assert.ok(Object.is(t.column("z.max").data[1], 0));
});

test("float32 min/max with an empty group promotes to float64", async () => {
  const tbl = T({
    k: new Series("k", "int32", new Int32Array([1, 2])),
    f: new Series("f", "float32", new Float32Array([1.5, 2.5]),
      { validity: new Uint8Array([1, 0]) }),
    w: new Series("w", "int32", new Int32Array([1, 2])),
  });
  const t = await (await app.query(tbl).group("k", {
    f: ["min"], w: ["count"],
  })).toTable();
  assert.equal(t.column("f.min").dtype, "float64");
  assert.equal(t.column("f.min").data[0], 1.5);
  assert.ok(Number.isNaN(t.column("f.min").data[1]));
});

test("text keys order lexicographically even with an unsorted dictionary", async () => {
  const tbl = T({
    t: S("t", "text", new Int32Array([0, 1, 0]), { dictionary: ["b", "a"] }),
    v: S("v", "int32", new Int32Array([1, 2, 3])),
  });
  const t = await (await app.query(tbl).group("t", { v: ["sum"] })).toTable();
  // owner decision: text keys order by VALUE, not by code number
  assert.deepEqual([...t.column("t").dictionary], ["a", "b"]);
  assert.deepEqual([...t.column("t").data], [0, 1]); // a then b
  assert.deepEqual([...t.column("v.sum").data], [2n, 4n]);
});

test("bool min/max over int64 keys", async () => {
  const tbl = T({
    k: S("k", "int64", new BigInt64Array([2n, 1n, 2n, 1n])),
    b: S("b", "bool", new Uint8Array([1, 0, 0, 1])),
  });
  const t = await (await app.query(tbl).group("k", { b: ["min", "max"] })).toTable();
  assert.deepEqual([...t.column("k").data], [1n, 2n]);
  assert.deepEqual([...t.column("b.min").data], [0, 0]);
  assert.deepEqual([...t.column("b.max").data], [1, 1]);
});

test("nunique of an existing group with no valid values is 0", async () => {
  const tbl = T({
    k: S("k", "int32", new Int32Array([1, 1, 2])),
    v: S("v", "int32", new Int32Array([5, 5, 6]),
      { validity: new Uint8Array([0, 0, 1]) }),
    w: S("w", "int32", new Int32Array([1, 2, 3])), // keeps group 1 alive
  });
  const t = await (await app.query(tbl).group("k", {
    v: ["nunique"], w: ["count"],
  })).toTable();
  // owner decision: 0 for a group that exists but has no valid v
  assert.deepEqual([...t.column("v.nunique").data], [0n, 1n]);
});

test("empty group normalizes the text key dictionary too", async () => {
  const tbl = T({
    t: S("t", "text", new Int32Array(), { dictionary: ["b", "a"] }),
    v: S("v", "int32", new Int32Array()),
  });
  const t = await (await app.query(tbl).group("t", { v: ["sum"] })).toTable();
  assert.equal(t.nrows, 0);
  assert.deepEqual([...t.column("t").dictionary], ["a", "b"]);
});
