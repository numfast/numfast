// Copyright (c) 2026 NumFast
// SPDX-License-Identifier: AGPL-3.0-only
// S14 Block 5: data preparation through the TS chain and the WASM executor.
// Contract: _specs/numfast/S14_B5_DATA_PREP_CONTRACT.md. No new IR node - the
// numeric verbs compose is_null + series + where, the TEXT verbs emit one
// series node; this suite proves both runtimes answer the same values.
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

function table() {
  return new Table({
    x: new Series("x", "int32", new Int32Array([1, 2, 3]),
                  { validity: new Uint8Array([1, 0, 1]) }),
    f: new Series("f", "float64", new Float64Array([1.5, 2.5, NaN]),
                  { validity: new Uint8Array([1, 1, 0]) }),
    s: new Series("s", "text", new Int32Array([0, 1, 0]),
                  { dictionary: ["b", "a"],
                    validity: new Uint8Array([1, 0, 1]) }),
  });
}

async function values(chain, name = "y") {
  const t = await chain.toTable();
  const s = t.column(name);
  const out = [];
  for (let i = 0; i < s.length; i++) out.push(s.get(i));
  return out;
}

const q = () => app.query(table());

test("fillNull fills the NULL rows and keeps the lane", async () => {
  assert.deepEqual(await values(q().derive("y", app.c("x").fillNull(0))), [1, 0, 3]);
  assert.deepEqual(await values(q().derive("y", app.c("f").fillNull(0))), [1.5, 2.5, 0]);
});

test("fillNull after filter/limit (a length-1 literal broadcasts)", async () => {
  // f > 0 keeps rows 0 and 1 (row 1 is a NULL x); limit keeps both.
  const ch = q().filter(app.c("f").gt(0)).limit(2);
  assert.deepEqual(await values(ch.derive("y", app.c("x").fillNull(9))), [1, 9]);
});

test("coalesce is the first non-NULL of two", async () => {
  const t = table();
  const ch = app.query(t).derive("z", app.c("x").fillNull(10));
  assert.deepEqual(await values(ch.derive("y", app.c("x").coalesce(app.c("z"))), "y"),
                   [1, 10, 3]);
  assert.deepEqual(await values(q().derive("y", app.c("x").coalesce(7))), [1, 7, 3]);
});

test("fillNull / coalesce on TEXT columns", async () => {
  assert.deepEqual(await values(q().derive("y", app.c("s").fillNull("zz"))),
                   ["b", "zz", "b"]);
  assert.deepEqual(await values(q().derive("y", app.c("s").coalesce("zz"))),
                   ["b", "zz", "b"]);
});

test("replace maps one value map (LUT/hash, never per value)", async () => {
  // row 1 is NULL in x: replace PRESERVES NULL (only a TEXT map to null
  // creates one), so the replaced value 2 is never visible there.
  assert.deepEqual(await values(q().derive("y", app.c("x").replace({ 2: 20 }))),
                   [1, null, 3]);
  assert.deepEqual(
    await values(q().derive("y", app.c("s").replace({ b: "B", a: null }))),
    ["B", null, "B"]);
});

test("strUpper / strLower / strTrim run at dictionary scale", async () => {
  assert.deepEqual(await values(q().derive("y", app.c("s").strUpper())),
                   ["B", null, "B"]);
  const ws = new Table({
    s: new Series("s", "text", new Int32Array([0, 1, 2]),
                  { dictionary: [" b ", "A", "\tc"] }),
  });
  assert.deepEqual(
    await values(app.query(ws).derive("y", app.c("s").strTrim())),
    ["b", "A", "c"]);
  assert.deepEqual(
    await values(app.query(ws).derive("y", app.c("s").strLower())),
    [" b ", "a", "\tc"]);
});

test("strToNumber parses the grammar and honours errors", async () => {
  const t = new Table({
    s: new Series("s", "text", new Int32Array([0, 1, 2]),
                  { dictionary: ["1", "-2", "3.5"] }),
  });
  assert.deepEqual(
    await values(app.query(t).derive("y", app.c("s").strToNumber())),
    [1, -2, 3.5]);
  assert.deepEqual(
    await values(app.query(t).derive("y", app.c("s").strToNumber("int32", "null"))),
    [1, -2, null]);
  // bind-time refusal: strToNumber("int32") on '3.5' throws synchronously
  assert.throws(() => app.query(t).derive("y", app.c("s").strToNumber("int32")),
                /not a int32/);
});

test("the contract refusals are named in TS too", () => {
  assert.throws(() => app.c("x").fillNull(null), /fill_null\(None\) is refused/);
  assert.throws(() => (app.c("x").add(1)).fillNull(0), /needs a column reference/);
  assert.throws(() => app.c("x").replace({}), /empty map/);
  assert.throws(() => app.c("s").strToNumber("float16"), /dtype must be one of/);
  assert.throws(() => app.c("s").strToNumber("float64", "ignore"),
                /errors must be 'raise' or 'null'/);
});

test("TEXT verbs after a row-changing op are a named TS-slice refusal", () => {
  const ch = q().filter(app.c("x").gt(0));
  assert.throws(() => ch.derive("y", app.c("s").strUpper()),
                /after filter\/sort\/limit is not in this slice/);
});
