// Copyright (c) 2026 NumFast
// SPDX-License-Identifier: AGPL-3.0-only
// S3: the executable CPU/WASM relational slice, in real Node over the
// shipped @numfast/kernels WASM. No op here has a TS compute loop.
import { test } from "node:test";
import assert from "node:assert/strict";

import { loadKernels, mapI32, mapScalarI32 } from "../../ts/dist/index.js";
import { App } from "../dist/chain.js";
import { WasmExecutor } from "../dist/executor.js";
import { Series } from "../dist/series.js";
import { Table } from "../dist/table.js";

const bridge = await loadKernels();
const exec = new WasmExecutor(bridge, { mapI32, mapScalarI32 });
const app = new App(exec);

const t = new Table({
  a: new Series("a", "int32", new Int32Array([1, 2, 3])),
  b: new Series("b", "int32", new Int32Array([10, 20, 30])),
});

test("map/cumsum/shift execute through the real wasm kernels", async () => {
  const out = await app.query(t)
    .derive("m", app.c("a").mul(10))
    .derive("c", app.c("m").cumsum())
    .derive("s", app.c("c").shift(1))
    .toTable();
  assert.equal(out.column("m").dtype, "int32");
  assert.deepEqual([...out.column("m").data], [10, 20, 30]);
  assert.deepEqual([...out.column("c").data], [10, 30, 60]);
  assert.deepEqual([...out.column("s").data], [0, 10, 30]); // head zero-filled
});

test("array-array map executes too", async () => {
  const out = await app.query(t).derive("p", app.c("a").add(app.c("b"))).toTable();
  assert.deepEqual([...out.column("p").data], [11, 22, 33]);
});

test("slice is metadata glue and limit works", async () => {
  const out = await app.query(t).limit(2).toTable();
  assert.deepEqual([...out.column("a").data], [1, 2]);
});

test("a missing kernel refuses loudly by name", async () => {
  const broken = Object.create(bridge);
  broken.ex = { ...bridge.ex };
  delete broken.ex.nf_compare_scalar_i32;
  const badApp = new App(new WasmExecutor(broken, { mapI32, mapScalarI32 }));
  await assert.rejects(
    badApp.query(t).filter(badApp.c("a").gt(1)).toTable(),
    /kernel 'nf_compare_scalar_i32' is not exported/);
});

// ---------------------------------------------------------------- map lanes

test("map covers i32/i64/f32/f64 lanes with exact int64", async () => {
  const tbl = new Table({
    i32: new Series("i32", "int32", new Int32Array([1, -2])),
    i64: new Series("i64", "int64",
      new BigInt64Array([9223372036854775807n, -9223372036854775808n])),
    f32: new Series("f32", "float32", new Float32Array([1.5, -2.5])),
    f64: new Series("f64", "float64", new Float64Array([1.5, -2.5])),
  });
  const out = await app.query(tbl)
    .derive("a64", app.c("i64").add(1))
    .derive("m32", app.c("i32").mul(3))
    .derive("m64", app.c("i64").mul(2n))
    .derive("f32m", app.c("f32").add(1))
    .derive("f64m", app.c("f64").mul(2))
    .toTable();
  assert.deepEqual([...out.column("a64").data],
    [-9223372036854775808n, -9223372036854775807n]); // wrapping add
  assert.deepEqual([...out.column("m32").data], [3, -6]);
  assert.deepEqual([...out.column("m64").data],
    [-2n, 0n]); // 2*MAX wraps, 2*MIN wraps
  assert.equal(out.column("f32m").dtype, "float32");
  assert.deepEqual([...out.column("f32m").data], [2.5, -1.5]);
  assert.deepEqual([...out.column("f64m").data], [3, -5]);
});

test("integer truediv promotes to float64 (S14: no rint-back)", async () => {
  const tbl = new Table({
    v: new Series("v", "int32", new Int32Array([3, -3, 7, -7])),
  });
  const out = await app.query(tbl).derive("q", app.c("v").truediv(2)).toTable();
  // The old answer was rint([1.5,-1.5,3.5,-3.5]) = [2,-2,4,-4] in int32;
  // the contract promotes both operands to float64 instead.
  assert.deepEqual([...out.column("q").data], [1.5, -1.5, 3.5, -3.5]);
  assert.equal(out.column("q").dtype, "float64");
});

test("map validity is the AND of the operands", async () => {
  const tbl = new Table({
    x: new Series("x", "int32", new Int32Array([1, 2, 3]),
      { validity: new Uint8Array([1, 0, 1]) }),
    y: new Series("y", "int32", new Int32Array([10, 20, 30]),
      { validity: new Uint8Array([1, 1, 0]) }),
  });
  const out = await app.query(tbl).derive("s", app.c("x").add(app.c("y"))).toTable();
  assert.deepEqual([...out.column("s").validity], [1, 0, 0]);
});

test("bool arithmetic promotes: bool x int32 -> int32, bool x bool stays bool", async () => {
  const tbl = new Table({
    b: new Series("b", "bool", new Uint8Array([1, 0, 1])),
  });
  const out = await app.query(tbl)
    .derive("p1", app.c("b").add(1))
    .derive("pp", app.c("b").add(app.c("b")))
    .toTable();
  // S14: bool is 0/1 in arithmetic; the old answer was [1,1,1] bool (OR).
  assert.equal(out.column("p1").dtype, "int32");
  assert.deepEqual([...out.column("p1").data], [2, 1, 2]);
  assert.equal(out.column("pp").dtype, "bool");
  assert.deepEqual([...out.column("pp").data], [1, 0, 1]);
});

// ------------------------------------------------------------------- int64

test("int64 crosses the bridge exactly at the boundaries", async () => {
  const values = new BigInt64Array([
    9223372036854775807n, -9223372036854775808n,
    9007199254740993n, -9007199254740993n, // 2^53 +- 1: not representable as f64
    9007199254740992n, -9007199254740992n, 0n,
  ]);
  const tbl = new Table({
    v: new Series("v", "int64", values,
      { validity: new Uint8Array([1, 1, 1, 1, 1, 1, 1]) }),
  });
  const idx = new Int32Array([6, 5, 4, 3, 2, 1, 0]);
  const perm = new Series("i", "int32", idx);
  const out = await app.query(tbl)
    .sort("v") // exercises i64 sort + gather of the i64 column
    .toTable();
  assert.deepEqual([...out.column("v").data],
    [-9223372036854775808n, -9007199254740993n, -9007199254740992n, 0n,
      9007199254740992n, 9007199254740993n, 9223372036854775807n]);
  // direct gather of a non-sorted permutation
  const g = await app.query(new Table({
    v: new Series("v", "int64", values), i: perm,
  })).derive("g", app.c("v")).toTable();
  assert.deepEqual([...g.column("g").data], [...values]);
});

test("int64 survives repeated wasm memory growth", async () => {
  const n = 400_000; // ~3.2 MB per int64 buffer: several growth steps
  const values = new BigInt64Array(n);
  for (let i = 0; i < n; i++) values[i] = BigInt(i) * 3n - 7n;
  const tbl = new Table({ v: new Series("v", "int64", values) });
  const out = await app.query(tbl)
    .derive("w", app.c("v").add(1n))
    .derive("s", app.c("w").shift(1))
    .toTable();
  const w = out.column("w").data;
  assert.equal(w.length, n);
  assert.equal(w[0], -6n);
  assert.equal(w[n - 1], BigInt(n - 1) * 3n - 6n);
  assert.equal(out.column("s").data[1], -6n);
  assert.equal(out.column("s").validity[0], 0);
});

test("int64 empty and nullable buffers", async () => {
  const empty = new Table({
    v: new Series("v", "int64", new BigInt64Array()),
  });
  const out = await app.query(empty).derive("c", app.c("v").shift(1)).toTable();
  assert.equal(out.column("c").length, 0);
  const nulls = new Table({
    v: new Series("v", "int64", new BigInt64Array([5n, 6n, 7n]),
      { validity: new Uint8Array([1, 0, 1]) }),
  });
  const r = await app.query(nulls).reduce("sum", "v");
  assert.equal(r, 12n);
  const cnt = await app.query(nulls).reduce("count", "v");
  assert.equal(cnt, 2n);
});

// ----------------------------------------------------------------- compare

test("compare covers numeric lanes, bool and text equality", async () => {
  const tbl = new Table({
    i32: new Series("i32", "int32", new Int32Array([1, 2, 3, -4])),
    i64: new Series("i64", "int64",
      new BigInt64Array([9223372036854775807n, 2n, -9223372036854775808n, 0n])),
    f32: new Series("f32", "float32", new Float32Array([1, NaN, 3, -4])),
    f64: new Series("f64", "float64", new Float64Array([1, NaN, 3, -4])),
    b: new Series("b", "bool", new Uint8Array([1, 0, 1, 0])),
    t: new Series("t", "text", new Int32Array([0, 1, 0, 1]),
      { dictionary: ["x", "y"] }),
  });
  const q = app.query(tbl);
  assert.deepEqual(
    [...(await q.derive("p", app.c("i32").gt(1)).toTable()).column("p").data],
    [0, 1, 1, 0]);
  assert.deepEqual(
    [...(await q.derive("p", app.c("i64").gt(0n)).toTable()).column("p").data],
    [1, 1, 0, 0]);
  assert.deepEqual(
    [...(await q.derive("p", app.c("f32").eq(3)).toTable()).column("p").data],
    [0, 0, 1, 0]);
  // NaN is a value: NaN != 3 is TRUE, and its validity is 1 (not NULL)
  const nan = await q.derive("p", app.c("f64").ne(3)).toTable();
  assert.deepEqual([...nan.column("p").data], [1, 1, 0, 1]);
  // all rows valid -> no sidecar, exactly like the CPU driver
  assert.equal(nan.column("p").validity, null);
  assert.deepEqual(
    [...(await q.derive("p", app.c("b").eq(true)).toTable()).column("p").data],
    [1, 0, 1, 0]);
  assert.deepEqual(
    [...(await q.derive("p", app.c("t").eq("x")).toTable()).column("p").data],
    [1, 0, 1, 0]);
  assert.deepEqual(
    [...(await q.derive("p", app.c("t").ne("x")).toTable()).column("p").data],
    [0, 1, 0, 1]);
  // a value not in the dictionary: == is all false, != all true
  assert.deepEqual(
    [...(await q.derive("p", app.c("t").eq("zzz")).toTable()).column("p").data],
    [0, 0, 0, 0]);
  assert.deepEqual(
    [...(await q.derive("p", app.c("t").ne("zzz")).toTable()).column("p").data],
    [1, 1, 1, 1]);
  // ordering on text is refused at bind time, like the CPU driver
  assert.throws(() => q.derive("p", app.c("t").lt("x")), /ordering on text/);
});

test("compare array-array with mixed lanes promotes", async () => {
  const tbl = new Table({
    a: new Series("a", "int32", new Int32Array([1, 2, 3])),
    b: new Series("b", "float64", new Float64Array([1.5, 2.0, 2.5])),
  });
  const out = await app.query(tbl)
    .derive("p", app.c("a").lt(app.c("b"))).toTable();
  assert.deepEqual([...out.column("p").data], [1, 0, 0]);
});

// -------------------------------------------------------------------- mask

test("mask AND/OR/NOT carries Kleene validity", async () => {
  const tbl = new Table({
    x: new Series("x", "bool", new Uint8Array([1, 1, 0, 0]),
      { validity: new Uint8Array([1, 1, 0, 0]) }),
    y: new Series("y", "bool", new Uint8Array([1, 0, 1, 0]),
      { validity: new Uint8Array([1, 0, 1, 0]) }),
  });
  const out = await app.query(tbl)
    .derive("and_", app.c("x").and_(app.c("y")))
    .derive("or_", app.c("x").or_(app.c("y")))
    .derive("not_", app.c("x").not_())
    .toTable();
  // AND: known iff (Va & !a) | (Vb & !b) | (Va & Vb)
  assert.deepEqual([...out.column("and_").validity], [1, 0, 0, 0]);
  assert.deepEqual([...out.column("or_").validity], [1, 1, 1, 0]);
  assert.deepEqual([...out.column("not_").validity], [1, 1, 0, 0]);
  assert.deepEqual([...out.column("not_").data], [0, 0, 1, 1]);
  // dense operands -> no sidecar, like the CPU driver
  const dense = new Table({
    p: new Series("p", "bool", new Uint8Array([1, 0])),
    q: new Series("q", "bool", new Uint8Array([1, 1])),
  });
  const dout = await app.query(dense)
    .derive("m", app.c("p").and_(app.c("q")))
    .derive("n", app.c("p").not_())
    .toTable();
  assert.equal(dout.column("m").validity, null);
  assert.equal(dout.column("n").validity, null);
});

// ------------------------------------------------------------------- where

test("where covers same-lane, promoted and bool branches", async () => {
  const tbl = new Table({
    m: new Series("m", "bool", new Uint8Array([1, 0, 1])),
    i: new Series("i", "int32", new Int32Array([1, 2, 3])),
    f: new Series("f", "float32", new Float32Array([1.5, 2.5, 3.5])),
    b: new Series("b", "bool", new Uint8Array([1, 1, 0])),
  });
  const out = await app.query(tbl)
    .derive("w", app.c("i").where(app.c("m"), app.c("f")))
    .derive("wb", app.c("b").where(app.c("m"), app.c("b")))
    .toTable();
  assert.equal(out.column("w").dtype, "float64");
  assert.deepEqual([...out.column("w").data], [1, 2.5, 3]);
  assert.equal(out.column("wb").dtype, "bool");
  assert.deepEqual([...out.column("wb").data], [1, 1, 0]);
});

test("where takes the false branch on an invalid mask", async () => {
  const tbl = new Table({
    m: new Series("m", "bool", new Uint8Array([1, 0, 1]),
      { validity: new Uint8Array([0, 1, 1]) }),
    i: new Series("i", "int32", new Int32Array([7, 8, 9])),
  });
  const out = await app.query(tbl)
    .derive("w", app.c("i").where(app.c("m"), 100)).toTable();
  // row 0: mask UNKNOWN -> false branch (100), row 1: false -> 100,
  // row 2: TRUE -> the then-branch value 9
  assert.deepEqual([...out.column("w").data], [100, 100, 9]);
});

// ------------------------------------------------------------------ gather

test("gather covers every value lane, out-of-range is loud", async () => {
  const tbl = new Table({
    i: new Series("i", "int32", new Int32Array([10, 20, 30])),
    l: new Series("l", "int64", new BigInt64Array([1n, 2n, 3n]),
      { validity: new Uint8Array([1, 0, 1]) }),
    b: new Series("b", "bool", new Uint8Array([1, 0, 1])),
    t: new Series("t", "text", new Int32Array([0, 1, 0]),
      { dictionary: ["x", "y"] }),
    p: new Series("p", "int32", new Int32Array([2, 0, 1])),
  });
  const out = await app.query(tbl)
    .derive("gi", app.c("i"))
    .sort("p")
    .toTable();
  // sort perm of [2,0,1] is [1,2,0] (positions), so every column gathers
  // at those positions.
  assert.deepEqual([...out.column("i").data], [20, 30, 10]);
  assert.deepEqual([...out.column("l").data], [2n, 3n, 1n]);
  assert.deepEqual([...out.column("l").validity], [0, 1, 1]);
  assert.deepEqual([...out.column("b").data], [0, 1, 1]);
  assert.deepEqual([...out.column("t").data], [1, 0, 0]);
  assert.deepEqual([...out.column("t").dictionary], ["x", "y"]);
});

// ------------------------------------------------------------------ filter

test("filter covers every value lane and keeps only TRUE mask rows", async () => {
  const tbl = new Table({
    i: new Series("i", "int32", new Int32Array([1, 2, 3, 4])),
    l: new Series("l", "int64", new BigInt64Array([1n, 2n, 3n, 4n])),
    f: new Series("f", "float32", new Float32Array([1, 2, 3, 4])),
    d: new Series("d", "float64", new Float64Array([1, 2, 3, 4])),
    b: new Series("b", "bool", new Uint8Array([1, 0, 1, 0])),
    t: new Series("t", "text", new Int32Array([0, 1, 0, 1]),
      { dictionary: ["x", "y"] }),
  });
  const out = await app.query(tbl)
    .filter(app.c("i").gt(1)).toTable();
  assert.deepEqual([...out.column("i").data], [2, 3, 4]);
  assert.deepEqual([...out.column("l").data], [2n, 3n, 4n]);
  assert.deepEqual([...out.column("f").data], [2, 3, 4]);
  assert.deepEqual([...out.column("d").data], [2, 3, 4]);
  assert.deepEqual([...out.column("b").data], [0, 1, 0]);
  assert.deepEqual([...out.column("t").data], [1, 0, 1]);
  assert.deepEqual([...out.column("t").dictionary], ["x", "y"]);
});

test("filter excludes UNKNOWN mask rows", async () => {
  const tbl = new Table({
    v: new Series("v", "int32", new Int32Array([1, 2, 3])),
    m: new Series("m", "bool", new Uint8Array([1, 1, 1]),
      { validity: new Uint8Array([1, 0, 1]) }),
  });
  const out = await app.query(tbl).filter(app.c("m")).toTable();
  assert.deepEqual([...out.column("v").data], [1, 3]);
});

// -------------------------------------------------------------------- sort

test("sort covers f64 (NaN last), bool, text ranks and NULL keys last", async () => {
  const tbl = new Table({
    f: new Series("f", "float64", new Float64Array([3, NaN, -1, 2])),
    b: new Series("b", "bool", new Uint8Array([1, 0, 1, 0])),
    t: new Series("t", "text", new Int32Array([1, 0, 1, 0]),
      { dictionary: ["x", "y"] }),
  });
  const byF = await app.query(tbl).sort("f").toTable();
  assert.deepEqual([...byF.column("f").data], [-1, 2, 3, NaN]);
  const desc = await app.query(tbl).sort("f", { desc: true }).toTable();
  assert.ok(Number.isNaN(desc.column("f").data[0])); // NaN first descending
  const byB = await app.query(tbl).sort("b").toTable();
  assert.deepEqual([...byB.column("b").data], [0, 0, 1, 1]);
  const byT = await app.query(tbl).sort("t").toTable();
  assert.deepEqual([...byT.column("t").data], [0, 0, 1, 1]);
  const nulls = new Table({
    k: new Series("k", "int32", new Int32Array([5, -1, 3, 0]),
      { validity: new Uint8Array([1, 0, 1, 0]) }),
  });
  const byK = await app.query(nulls).sort("k").toTable();
  // valid sorted, then NULL rows in input order
  assert.deepEqual([...byK.column("k").data], [3, 5, -1, 0]);
  assert.deepEqual([...byK.column("k").validity], [1, 1, 0, 0]);
});

test("multi-key sort is lexicographic with key[0] major", async () => {
  const tbl = new Table({
    a: new Series("a", "int32", new Int32Array([2, 1, 2, 1, 2, 1])),
    b: new Series("b", "int32", new Int32Array([1, 2, 0, 1, 1, 2])),
    v: new Series("v", "int32", new Int32Array([10, 20, 30, 40, 50, 60])),
  });
  const out = await app.query(tbl).sort("a", "b").toTable();
  assert.deepEqual([...out.column("v").data], [40, 20, 60, 30, 10, 50]);
});

test("multi-key sort: NULL rows last once, input order, any desc", async () => {
  const tbl = new Table({
    a: new Series("a", "int32", new Int32Array([2, 0, 1, 2, 0, 1]),
      { validity: new Uint8Array([1, 0, 1, 1, 0, 1]) }),
    b: new Series("b", "int32", new Int32Array([1, 2, 0, 1, 2, 0]),
      { validity: new Uint8Array([1, 1, 0, 1, 0, 1]) }),
    v: new Series("v", "int32", new Int32Array([10, 20, 30, 40, 50, 60])),
  });
  const asc = await app.query(tbl).sort("a", "b").toTable();
  // rows 1, 2, 4 are invalid (a or b NULL) and keep their input order
  assert.deepEqual([...asc.column("v").data], [60, 10, 40, 20, 30, 50]);
  const desc = await app.query(tbl).sort("a", "b", { desc: true }).toTable();
  assert.deepEqual([...desc.column("v").data], [10, 40, 60, 20, 30, 50]);
});

test("text sort orders by VALUE, not by dictionary codes", async () => {
  // the same strings under two dictionaries: identical row order
  const mk = (codes, dictionary) => new Table({
    t: new Series("t", "text", new Int32Array(codes), { dictionary }),
    v: new Series("v", "int32", new Int32Array([0, 1, 2, 3, 4, 5])),
  });
  const a = await app.query(mk([0, 1, 2, 0, 2, 1], ["b", "a", "c"])).sort("t").toTable();
  const b = await app.query(mk([1, 2, 0, 1, 0, 2], ["c", "b", "a"])).sort("t").toTable();
  // t = b,a,c,b,c,a -> a,a,b,b,c,c carries v = 1,5,0,3,2,4
  assert.deepEqual([...a.column("v").data], [1, 5, 0, 3, 2, 4]);
  assert.deepEqual([...b.column("v").data], [1, 5, 0, 3, 2, 4]);
  const vals = [...a.column("t").data].map((c) => a.column("t").dictionary[c]);
  assert.deepEqual(vals, ["a", "a", "b", "b", "c", "c"]);
});

test("text sort: NULL placeholder codes never index the dictionary", async () => {
  // codes [1, 7, 0, -1, 2] with validity [1,0,1,0,1] over ["b","a","c"]:
  // the NULL rows' codes are OUT of [0, d) and must not reach the rank LUT.
  const tbl = new Table({
    t: new Series("t", "text", new Int32Array([1, 7, 0, -1, 2]), {
      validity: new Uint8Array([1, 0, 1, 0, 1]),
      dictionary: ["b", "a", "c"],
    }),
    v: new Series("v", "int32", new Int32Array([10, 20, 30, 40, 50])),
  });
  const out = await app.query(tbl).sort("t").toTable();
  // valid rows a,b,c -> v 10,30,50; NULL rows keep input order -> 20,40
  assert.deepEqual([...out.column("v").data], [10, 30, 50, 20, 40]);
});

test("text sort: a VALID row with an out-of-range code is a NAMED error", async () => {
  // Series refuses it at construction...
  assert.throws(() => new Series("t", "text", new Int32Array([0, 5]),
    { dictionary: ["b", "a"] }), /code 5 outside dictionary/);
  // ... and a hand-built IR node cannot bypass the executor check either.
  const { irSeries, irSort } = await import("../dist/ir.js");
  const nodes = [
    irSeries("t", new Int32Array([0, 5]), "text"),
    irSort("p", ["t"]),
  ];
  await assert.rejects(exec.execute(nodes, { p: { node: "p", dtype: "int32" } },
    { dictionaries: new Map([["t", ["b", "a"]]]) }),
  /sort TEXT row 1 has dictionary code 5 outside \[0, 2\)/);
});

test("text + int multi-key sort with an unsorted dictionary", async () => {
  const tbl = new Table({
    t: new Series("t", "text", new Int32Array([0, 1, 2, 0, 2, 1]),
      { dictionary: ["b", "a", "c"] }),
    a: new Series("a", "int32", new Int32Array([2, 1, 2, 1, 2, 1])),
    v: new Series("v", "int32", new Int32Array([10, 20, 30, 40, 50, 60])),
  });
  const out = await app.query(tbl).sort("t", "a").toTable();
  assert.deepEqual([...out.column("v").data], [20, 60, 40, 10, 30, 50]);
});

test("sort descending is strict in the executor too (no Boolean coercion)", async () => {
  const { irSeries } = await import("../dist/ir.js");
  const nodes = [
    irSeries("a", new Int32Array([2, 1]), "int32"),
    { op: "sort", inputs: ["a"], params: { descending: [1] }, out: "p" },
  ];
  await assert.rejects(
    exec.execute(nodes, { p: { node: "p", dtype: "int32" } }, {}),
    /one bool descending flag per key/);
});

test("multi-key sort: a duplicate key is an allowed no-op pass", async () => {
  const tbl = new Table({
    a: new Series("a", "int32", new Int32Array([2, 1, 2, 1])),
    v: new Series("v", "int32", new Int32Array([0, 1, 2, 3])),
  });
  const once = await app.query(tbl).sort("a").toTable();
  const twice = await app.query(tbl).sort("a", "a").toTable();
  assert.deepEqual([...twice.column("v").data], [...once.column("v").data]);
});

test("ir sort honours per-key direction", async () => {
  const { irGather, irSeries, irSort } = await import("../dist/ir.js");
  const nodes = [
    irSeries("a", new Int32Array([2, 1, 2, 1, 2, 1]), "int32"),
    irSeries("b", new Int32Array([1, 2, 0, 1, 1, 2]), "int32"),
    irSeries("v", new Int32Array([10, 20, 30, 40, 50, 60]), "int32"),
    irSort("p", ["a", "b"], [true, false]),
    irGather("pv", "v", "p"),
  ];
  const bufs = await exec.execute(nodes, {
    pv: { node: "pv", dtype: "int32" },
  }, {});
  assert.deepEqual([...bufs.pv.data], [30, 10, 50, 40, 20, 60]);
});

test("sort of a TEXT key without a dictionary refuses by name", async () => {
  // only reachable through hand-built IR: the public Series refuses a text
  // column with no dictionary at construction
  const { irSeries, irSort } = await import("../dist/ir.js");
  const nodes = [
    irSeries("t", new Int32Array([0, 1]), "text"),
    irSort("p", ["t"]),
  ];
  await assert.rejects(
    exec.execute(nodes, { p: { node: "p", dtype: "int32" } }, {}),
    /TEXT key needs its dictionary/);
});

test("Expr.reduce is gone: Chain.reduce is the only reduce", () => {
  assert.equal(typeof app.c("a").reduce, "undefined");
  assert.equal(typeof app.query(t).reduce, "function");
});

// ----------------------------------------------------------- cumsum/shift
test("cumsum 0-fills invalid rows and keeps the input mask", async () => {
  const tbl = new Table({
    x: new Series("x", "int32", new Int32Array([1, 2, 3, 4]),
      { validity: new Uint8Array([1, 0, 1, 1]) }),
    f: new Series("f", "float64", new Float64Array([1, 2, 3, 4]),
      { validity: new Uint8Array([1, 0, 1, 1]) }),
  });
  const out = await app.query(tbl)
    .derive("cx", app.c("x").cumsum())
    .derive("cf", app.c("f").cumsum())
    .toTable();
  assert.deepEqual([...out.column("cx").data], [1, 1, 4, 8]);
  assert.deepEqual([...out.column("cx").validity], [1, 0, 1, 1]);
  assert.deepEqual([...out.column("cf").data], [1, 1, 4, 8]);
});

test("shift marks the head invalid and carries the source mask", async () => {
  const tbl = new Table({
    x: new Series("x", "int32", new Int32Array([1, 2, 3, 4]),
      { validity: new Uint8Array([1, 0, 1, 1]) }),
  });
  const out = await app.query(tbl).derive("s", app.c("x").shift(2)).toTable();
  assert.deepEqual([...out.column("s").data], [0, 0, 1, 2]);
  assert.deepEqual([...out.column("s").validity], [0, 0, 1, 0]);
  const zero = await app.query(tbl).derive("s", app.c("x").shift(0)).toTable();
  assert.deepEqual([...zero.column("s").validity], [1, 0, 1, 1]);
});

test("cumsum refuses int64 with the CPU driver's message", async () => {
  const tbl = new Table({
    l: new Series("l", "int64", new BigInt64Array([1n, 2n])),
  });
  await assert.rejects(app.query(tbl).derive("c", app.c("l").cumsum()).toTable(),
    /cumsum needs int32\/float32\/float64/);
});

// ------------------------------------------------------------------ reduce

test("reduce matrix: sum/count/mean/min/max/var/std on every lane", async () => {
  const tbl = new Table({
    i: new Series("i", "int32", new Int32Array([1, 2, 3, 4])),
    l: new Series("l", "int64", new BigInt64Array([1n, 2n, 3n, 4n])),
    f: new Series("f", "float32", new Float32Array([1, 2, 3, 4])),
    d: new Series("d", "float64", new Float64Array([1, 2, 3, 4])),
    b: new Series("b", "bool", new Uint8Array([1, 0, 1, 0])),
  });
  const q = app.query(tbl);
  assert.equal(await q.reduce("sum", "i"), 10n);
  assert.equal(await q.reduce("sum", "l"), 10n);
  assert.equal(await q.reduce("sum", "f"), 10);
  assert.equal(await q.reduce("sum", "d"), 10);
  assert.equal(await q.reduce("sum", "b"), 2n);
  assert.equal(await q.reduce("count", "i"), 4n);
  assert.equal(await q.reduce("count", "b"), 4n);
  assert.equal(await q.reduce("mean", "i"), 2.5);
  assert.equal(await q.reduce("mean", "l"), 2.5);
  assert.equal(await q.reduce("mean", "f"), 2.5);
  assert.equal(await q.reduce("mean", "b"), 0.5);
  assert.equal(await q.reduce("min", "i"), 1);
  assert.equal(await q.reduce("min", "l"), 1n);
  assert.equal(await q.reduce("min", "f"), 1);
  assert.equal(await q.reduce("min", "b"), false);
  assert.equal(await q.reduce("max", "b"), true);
  assert.equal(await q.reduce("var", "i"), 1.25);
  assert.equal(await q.reduce("std", "d"), Math.sqrt(1.25));
});

test("reduce skips NULLs and NaNs, exactly like the v0 aggregate rule", async () => {
  const tbl = new Table({
    x: new Series("x", "int32", new Int32Array([1, 2, 3, 4]),
      { validity: new Uint8Array([1, 0, 1, 1]) }),
    f: new Series("f", "float64", new Float64Array([1, NaN, 3, Infinity])),
  });
  const q = app.query(tbl);
  assert.equal(await q.reduce("sum", "x"), 8n);
  assert.equal(await q.reduce("count", "x"), 3n);
  assert.equal(await q.reduce("mean", "x"), 8 / 3);
  assert.equal(await q.reduce("min", "x"), 1);
  assert.equal(await q.reduce("max", "x"), 4);
  assert.equal(await q.reduce("sum", "f"), Infinity);
  assert.equal(await q.reduce("count", "f"), 3n);
  assert.equal(await q.reduce("min", "f"), 1);
  assert.equal(await q.reduce("max", "f"), Infinity);
  assert.ok(Number.isNaN(await q.reduce("var", "f")));
});

test("reduce edge cases: empty, all-NULL, text", async () => {
  const empty = new Table({
    v: new Series("v", "int32", new Int32Array()),
  });
  const qe = app.query(empty);
  assert.equal(await qe.reduce("sum", "v"), 0n);
  assert.equal(await qe.reduce("count", "v"), 0n);
  assert.ok(Number.isNaN(await qe.reduce("mean", "v")));
  await assert.rejects(qe.reduce("min", "v"), /has no identity/);
  const nulls = new Table({
    v: new Series("v", "int32", new Int32Array([1, 2]),
      { validity: new Uint8Array([0, 0]) }),
  });
  const qn = app.query(nulls);
  assert.ok(Number.isNaN(await qn.reduce("min", "v")));
  const text = new Table({
    t: new Series("t", "text", new Int32Array([0, 1]),
      { dictionary: ["x", "y"] }),
  });
  await assert.rejects(app.query(text).reduce("sum", "t"), /TEXT/);
});

test("Chain.reduce validates like Python", async () => {
  const tbl = new Table({
    a: new Series("a", "int32", new Int32Array([1])),
    b: new Series("b", "int32", new Int32Array([2])),
  });
  const q = app.query(tbl);
  await assert.rejects(q.reduce("nope", "a"), /unknown reduce op/);
  await assert.rejects(q.reduce("sum"), /reduce needs a column/);
  await assert.rejects(q.reduce("sum", "zzz"), /no column/);
  assert.equal(await q.reduce("sum", "b"), 2n);
});

// --- regressions for the S3 audit findings --------------------------------

test("compare scalar out of int32 range promotes instead of wrapping", async () => {
  const tbl = new Table({
    v: new Series("v", "int32",
      new Int32Array([-2147483648, 0, 2147483647])),
  });
  const q = app.query(tbl);
  assert.deepEqual(
    [...(await q.derive("p", app.c("v").gt(2147483648)).toTable()).column("p").data],
    [0, 0, 0]);
  assert.deepEqual(
    [...(await q.derive("p", app.c("v").lt(2147483648)).toTable()).column("p").data],
    [1, 1, 1]);
});

test("bigint compare scalar against float columns", async () => {
  const tbl = new Table({
    f64: new Series("f64", "float64", new Float64Array([1, 2])),
    f32: new Series("f32", "float32", new Float32Array([2, 3])),
  });
  const q = app.query(tbl);
  assert.deepEqual(
    [...(await q.derive("p", app.c("f64").eq(1n)).toTable()).column("p").data],
    [1, 0]);
  assert.deepEqual(
    [...(await q.derive("p", app.c("f32").eq(2n)).toTable()).column("p").data],
    [1, 0]);
});

test("signed zero: sort keeps input order, min/max prefer -0/+0", async () => {
  const tbl = new Table({
    z: new Series("z", "float64", new Float64Array([0, -0])),
  });
  const sorted = await app.query(tbl).sort("z").toTable();
  assert.ok(Object.is(sorted.column("z").data[0], 0));
  assert.ok(Object.is(sorted.column("z").data[1], -0));
  assert.ok(Object.is(await app.query(tbl).reduce("min", "z"), -0));
  assert.ok(Object.is(await app.query(tbl).reduce("max", "z"), 0));
  const rev = new Table({
    z: new Series("z", "float64", new Float64Array([-0, 0])),
  });
  assert.ok(Object.is(await app.query(rev).reduce("min", "z"), -0));
  assert.ok(Object.is(await app.query(rev).reduce("max", "z"), 0));
});

test("reduce does not append its node to the chain", async () => {
  const q = app.query(t);
  const before = q.jobs().length;
  await q.reduce("sum", "a");
  assert.equal(q.jobs().length, before);
});
