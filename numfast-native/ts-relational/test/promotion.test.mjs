// Copyright (c) 2026 NumFast
// SPDX-License-Identifier: AGPL-3.0-only
// S14 Block 1: arithmetic promotion and explicit cast, at the Chain level.
// Every case runs in real Node over the shipped @numfast/kernels WASM.
import { test } from "node:test";
import assert from "node:assert/strict";

import { loadKernels, mapI32, mapScalarI32 } from "../../ts/dist/index.js";
import { App } from "../dist/chain.js";
import { ValueError } from "../dist/expr.js";
import { WasmExecutor } from "../dist/executor.js";
import { Series } from "../dist/series.js";
import { Table } from "../dist/table.js";

const bridge = await loadKernels();
const app = new App(new WasmExecutor(bridge, { mapI32, mapScalarI32 }));

function table() {
  return new Table({
    b: new Series("b", "bool", new Uint8Array([1, 0, 1])),
    i32: new Series("i32", "int32", new Int32Array([1, -2, 2147483647])),
    i64: new Series("i64", "int64",
      new BigInt64Array([9007199254740993n, -1n, 4611686018427387904n])),
    f32: new Series("f32", "float32", new Float32Array([1.5, -2.5, 0.5])),
    f64: new Series("f64", "float64", new Float64Array([1.5, -2.5, 0.25])),
  });
}

async function derive(expr, name = "x") {
  const out = await app.query(table()).derive(name, expr).toTable();
  return out.column(name);
}

test("int x float computes in the float lane (the release blocker)", async () => {
  // the old answer, recomputed live: compute on the left int lane and truncate
  const src = [1, -2, 2147483647];
  const old = Int32Array.from(src.map((v) => v * 2.5)); // truncate + wrap
  assert.deepEqual([...old].slice(0, 2), [2, -5]);
  assert.notEqual(old[2], src[2] * 2.5);
  const got = await derive(app.c("i32").mul(2.5));
  assert.equal(got.dtype, "float64");
  assert.deepEqual([...got.data], src.map((v) => v * 2.5));
});

test("int32 x int64 computes in int64 (no wrap at 2^31)", async () => {
  const got = await derive(app.c("i32").add(app.c("i64")));
  assert.equal(got.dtype, "int64");
  assert.deepEqual([...got.data],
    [9007199254740994n, -3n, 4611686020574871551n]);
});

test("int64 stays exact above 2^53 in int64 arithmetic", async () => {
  const got = await derive(app.c("i64").add(1n));
  assert.equal(got.dtype, "int64");
  assert.deepEqual([...got.data],
    [9007199254740994n, 0n, 4611686018427387905n]);
});

test("truediv is always float64", async () => {
  for (const [expr, want] of [
    [app.c("i32").truediv(2), [0.5, -1, 1073741823.5]],
    [app.c("i32").truediv(app.c("i64")),
      [1 / 9007199254740993, 2, 2147483647 / 4611686018427387904]],
  ]) {
    const got = await derive(expr);
    assert.equal(got.dtype, "float64");
    [...got.data].forEach((v, i) => assert.equal(v, want[i], `row ${i}`));
  }
});

test("bool is 0/1 in arithmetic; bool x bool stays bool", async () => {
  const mixed = await derive(app.c("b").add(1));
  assert.equal(mixed.dtype, "int32");
  assert.deepEqual([...mixed.data], [2, 1, 2]);
  const both = await derive(app.c("b").add(app.c("b")));
  assert.equal(both.dtype, "bool");
  assert.deepEqual([...both.data], [1, 0, 1]);
});

test("a wide integer literal promotes instead of wrapping", async () => {
  const got = await derive(app.c("i32").add(2 ** 31));
  assert.equal(got.dtype, "int64");
  assert.deepEqual([...got.data],
    [2147483649n, 2147483646n, 4294967295n]);
  assert.throws(() => app.query(table()).derive("y", app.c("i32").add(2 ** 60)),
    ValueError);
});

test("float32 scalar keeps the lane only when exact", async () => {
  assert.equal((await derive(app.c("f32").add(2.5))).dtype, "float32");
  assert.equal((await derive(app.c("f32").add(0.1))).dtype, "float64");
});

test("cast covers every lane pair against the JS value rules", async () => {
  const cases = [
    ["i32", "float64", [1, -2, 2147483647]],
    ["i64", "float64", [9007199254740992, -1, 4611686018427387904]],
    ["f64", "int32", [1, -2, 0]],
    ["b", "int64", [1n, 0n, 1n]],
    ["f32", "bool", [1, 1, 1]],
  ];
  for (const [col, dtype, want] of cases) {
    const got = await derive(app.c(col).cast(dtype));
    assert.equal(got.dtype, dtype, `${col}->${dtype}`);
    assert.deepEqual([...got.data], want, `${col}->${dtype}`);
  }
});

test("cast preserves validity and refuses text", async () => {
  const tbl = new Table({
    v: new Series("v", "int32", new Int32Array([1, 2, 3]),
      { validity: new Uint8Array([1, 0, 1]) }),
    t: new Series("t", "text", new Int32Array([0, 1, 0]),
      { dictionary: ["x", "y"] }),
  });
  const out = await app.query(tbl).derive("z", app.c("v").cast("float64")).toTable();
  assert.deepEqual([...out.column("z").validity], [1, 0, 1]);
  assert.throws(() => app.query(tbl).derive("q", app.c("t").cast("int32")),
    /TEXT/);
});

test("the promotion is one cast node, not a copy chain", async () => {
  const ch = app.query(table()).derive("x", app.c("i32").mul(2.5));
  const ops = ch.jobs().map((j) => j.op);
  // one cast for the operand, then the map -- never a chain of casts
  assert.equal(ops.filter((o) => o === "cast").length, 1, ops);
  assert.deepEqual(ops.slice(-2), ["cast", "map"], ops);
  assert.deepEqual(ch.jobs().at(-2).params, { dtype: "float64" });
});

test("dtypeOf declares the promoted lane", () => {
  const q = app.query(table());
  assert.equal(q.dtypeOf(app.c("i32").mul(2.5)), "float64");
  assert.equal(q.dtypeOf(app.c("i32").add(app.c("i64"))), "int64");
  assert.equal(q.dtypeOf(app.c("i32").truediv(2)), "float64");
  assert.equal(q.dtypeOf(app.c("b").add(app.c("b"))), "bool");
  assert.equal(q.dtypeOf(app.c("f32").add(2.5)), "float32");
  assert.equal(q.dtypeOf(app.c("i32").cast("float32")), "float32");
});
