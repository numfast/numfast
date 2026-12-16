// Copyright (c) 2026 NumFast
// SPDX-License-Identifier: AGPL-3.0-only
// S2: expressions, bind memoization, dtype inference, async terminal.
import { test } from "node:test";
import assert from "node:assert/strict";

import { App, RuntimeError } from "../dist/chain.js";
import { exprKey } from "../dist/expr.js";
import { Series } from "../dist/series.js";
import { Table } from "../dist/table.js";

const app = new App(null);

function table() {
  return new Table({
    i32: new Series("i32", "int32", new Int32Array([1, 2, 3])),
    i64: new Series("i64", "int64", new BigInt64Array([1n, 2n, 3n])),
    f32: new Series("f32", "float32", new Float32Array([1, 2, 3])),
    f64: new Series("f64", "float64", new Float64Array([1, 2, 3])),
    b: new Series("b", "bool", new Uint8Array([1, 0, 1])),
    t: new Series("t", "text", new Int32Array([0, 1, 0]),
                  { dictionary: ["x", "y"] }),
  });
}

test("exprKey carries the SOURCE of rolling/scan/where, not a repr", () => {
  const a = app.c("i32").rolling("sum", 2);
  const b = app.c("i64").rolling("sum", 2);
  assert.notEqual(exprKey(a), exprKey(b));
  assert.equal(exprKey(a), exprKey(app.c("i32").rolling("sum", 2)));
  assert.notEqual(exprKey(app.c("i32").cumsum()), exprKey(app.c("i64").cumsum()));
  assert.notEqual(
    exprKey(app.c("i32").cumsum().where(app.c("b"), 0)),
    exprKey(app.c("i64").cumsum().where(app.c("b"), 0)));
});

test("rolling dtype matrix matches WINDOW_CONTRACT section 4", () => {
  const q = app.query(table());
  const want = {
    sum: { i32: "int64", i64: "int64", f32: "float32", f64: "float64" },
    mean: { i32: "float64", i64: "float64", f32: "float64", f64: "float64" },
    min: { i32: "int32", i64: "int64", f32: "float32", f64: "float64" },
    max: { i32: "int32", i64: "int64", f32: "float32", f64: "float64" },
    stddev: { i32: "float64", i64: "float64", f32: "float64", f64: "float64" },
  };
  for (const [agg, per] of Object.entries(want)) {
    for (const [col, d] of Object.entries(per)) {
      assert.equal(q.dtypeOf(app.c(col).rolling(agg, 3)), d, `${agg}/${col}`);
    }
  }
  assert.equal(q.dtypeOf(app.c("b").rolling("sum", 2)), null);
  assert.equal(q.dtypeOf(app.c("t").rolling("sum", 2)), null);
});

test("where promotes like np.result_type", () => {
  const q = app.query(table());
  assert.equal(q.dtypeOf(app.c("i32").where(app.c("b"), app.c("f64"))), "float64");
  assert.equal(q.dtypeOf(app.c("i32").where(app.c("b"), app.c("i64"))), "int64");
  assert.equal(q.dtypeOf(app.c("i32").where(app.c("b"), 0)), "int32");
  assert.equal(q.dtypeOf(app.c("f32").where(app.c("b"), app.c("i32"))), "float64");
});

test("bool/text rolling refused at bind", () => {
  const q = app.query(table());
  assert.throws(() => q.derive("r", app.c("b").rolling("sum", 2)), /rolling needs/);
  assert.throws(() => q.derive("r", app.c("t").rolling("sum", 2)), /rolling needs/);
});

test("rolling params validated at the facade", () => {
  assert.throws(() => app.c("i32").rolling("nope", 2), /agg must be one of/);
  assert.throws(() => app.c("i32").rolling("sum", 0), /window must be an int/);
  assert.throws(() => app.c("i32").rolling("sum", 2, 3), /min_periods/);
  assert.throws(() => app.c("i32").rolling("sum", 2, 0), /min_periods/);
});

test("two rolling derives on different columns do not share a memo slot", () => {
  const q = app.query(table())
    .derive("ra", app.c("i32").rolling("sum", 2, 1))
    .derive("rb", app.c("i64").rolling("sum", 2, 1));
  const rolls = q.jobs().filter((j) => j.op === "rolling_agg");
  assert.equal(rolls.length, 2);
  assert.notEqual(rolls[0].inputs[0], rolls[1].inputs[0]);
});

test("filter/sort/limit emit the IR shapes", () => {
  const base = app.query(table());
  const filtered = base.filter(app.c("i32").gt(1));
  const ops = filtered.explain().ops;
  assert.equal(ops.filter((o) => o === "compare").length, 1);
  assert.equal(ops.filter((o) => o === "filter").length, 6); // one per column
  const sorted = base.sort("i32", { desc: true });
  assert.equal(sorted.explain().ops.filter((o) => o === "sort").length, 1);
  assert.equal(sorted.explain().ops.filter((o) => o === "gather").length, 6);
  const limited = base.limit(2);
  assert.equal(limited.explain().ops.filter((o) => o === "slice").length, 6);
});

test("toTable is ALWAYS a Promise and never throws synchronously", async () => {
  const q = app.query(table());
  const p = q.toTable();
  assert.ok(p instanceof Promise);
  await assert.rejects(p, RuntimeError);
  // a validation failure rejects too - it is not thrown synchronously
  const bad = app.query(table()).derive("r", app.c("i32").rolling("sum", 2));
  const p2 = bad.toTable();
  assert.ok(p2 instanceof Promise);
  await assert.rejects(p2, RuntimeError);
  // sync metadata never executes
  assert.ok(!(q.jobs() instanceof Promise));
  assert.ok(!(q.explain() instanceof Promise));
  assert.equal(typeof q.nrows, "function");
});

test("toTable resolves through an injected executor", async () => {
  const exec = {
    async execute(nodes, outputs) {
      assert.ok(nodes.length > 0);
      const out = {};
      for (const col of Object.keys(outputs)) {
        out[col] = new Series(col, "int32", new Int32Array([7, 8, 9]));
      }
      return out;
    },
  };
  const q = new App(exec).query(table()).derive("r", app.c("i32").rolling("sum", 2, 1));
  const t = await q.toTable();
  assert.deepEqual([...t.column("r").data], [7, 8, 9]);
  assert.deepEqual([...t.column("i32").data], [7, 8, 9]);
});

test("sibling chains do not share the bind memo", () => {
  const base = app.query(table());
  const f1 = base.filter(app.c("i32").gt(1));
  const x = f1.derive("x", app.c("i32").cumsum());
  const f2 = base.filter(app.c("i32").lt(3));
  const y = f2.derive("y", app.c("i32").cumsum());
  const sx = x.jobs().filter((j) => j.op === "cumsum");
  const sy = y.jobs().filter((j) => j.op === "cumsum");
  assert.equal(sx.length, 1);
  assert.equal(sy.length, 1);
  assert.notEqual(sx[0].inputs[0], sy[0].inputs[0]);
});

test("is_null works after a row-space change: one is_null node, no refusal", () => {
  const q = app.query(table()).filter(app.c("i32").gt(0)).sort("i32", "i64");
  const r = q.derive("n", app.c("i32").isNull());
  const nodes = r.jobs().filter((j) => j.op === "is_null");
  assert.equal(nodes.length, 1);
  assert.deepEqual(nodes[0].params, {});
  assert.equal(r.dtypeOf(app.c("i32").isNull()), "bool");
});
