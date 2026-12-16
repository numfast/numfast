// Copyright (c) 2026 NumFast
// SPDX-License-Identifier: AGPL-3.0-only
// S12: `isin` as one IR node over dictionary codes - the TS half.
//
// The facade resolves needle strings against the source column's OWN
// dictionary into ranks; the node carries {d, ranks} and the executor builds
// the D-entry LUT, gathers it with nf_gather_u8 and gates NULL rows with
// nf_mask_and. Works after filter/sort/limit (codes-based, not values).
import { test } from "node:test";
import assert from "node:assert/strict";

import { loadKernels, mapI32, mapScalarI32 } from "../../ts/dist/index.js";
import { App } from "../dist/chain.js";
import { WasmExecutor } from "../dist/executor.js";
import { Series } from "../dist/series.js";
import { Table } from "../dist/table.js";
import * as ir from "../dist/ir.js";
import { exprKey } from "../dist/expr.js";

const bridge = await loadKernels();
const exec = new WasmExecutor(bridge, { mapI32, mapScalarI32 });
const app = new App(exec);

function textSeries(name, values, dictionary) {
  const codes = new Int32Array(values.length);
  const validity = new Uint8Array(values.length).fill(1);
  values.forEach((v, i) => {
    if (v === null) { validity[i] = 0; codes[i] = 0; }
    else codes[i] = dictionary.indexOf(v);
  });
  return new Series(name, "text", codes, { dictionary, validity });
}

const valid = (s) => s.validity === null ? null : [...s.validity];
const DICT = ["", "a", "ab", "b", "c"];

function tableOf(values) {
  return new Table({ t: textSeries("t", values, DICT) });
}

test("isin matches a JS Set oracle", async () => {
  const values = ["a", "b", null, "c", "ab", ""];
  const t = tableOf(values);
  for (const needles of [["a"], ["a", "c"], ["zzz"], ["", "ab"],
    ["ab", "a", "a"]]) {
    const out = await app.query(t)
      .derive("m", app.c("t").isin(needles)).toTable();
    const want = values.map((v) =>
      (v !== null && new Set(needles).has(v) ? 1 : 0));
    assert.deepEqual([...out.column("m").data], want, JSON.stringify(needles));
  }
});

test("NULL is UNKNOWN: data 0, validity 0, never a match", async () => {
  const t = tableOf(["a", null, "b"]);
  const out = await app.query(t).derive("m", app.c("t").isin(["a"])).toTable();
  assert.deepEqual([...out.column("m").data], [1, 0, 0]);
  assert.deepEqual(valid(out.column("m")), [1, 0, 1]);
  const kept = await app.query(t).filter(app.c("t").isin(["a"])).toTable();
  assert.deepEqual([...kept.column("t").data], [1]); // only "a" survived
});

test("isin works after filter/sort/limit (codes-based row space)", async () => {
  const t = tableOf(["b", "a", null, "c", "ab"]);
  const out = await app.query(t)
    .filter(app.c("t").ne("zzz")) // drops the NULL row (UNKNOWN)
    .sort("t").limit(3)
    .derive("m", app.c("t").isin(["a", "ab", "zzz"]))
    .toTable();
  assert.deepEqual([...out.column("t").data], [1, 2, 3]); // a, ab, b
  assert.deepEqual([...out.column("m").data], [1, 1, 0]);
});

test("duplicates and order are one expression", () => {
  const one = app.c("t").isin(["b", "a", "a"]);
  const two = app.c("t").isin(["a", "b"]);
  assert.equal(exprKey(one), exprKey(two));
  assert.deepEqual(one.arg, ["a", "b"]);
  // every iterable form is consumed once at bind: tuple-array, Set, generator
  for (const form of [["b", "a"], new Set(["b", "a"]),
    (function* () { yield "b"; yield "a"; })()]) {
    assert.equal(exprKey(app.c("t").isin(form)), exprKey(one));
  }
});

test("exact code points: no normalization, no folding, NUL, empty", async () => {
  const dict = ["😀", "e\u0301", "é", "", "a\u0000b", "a"];
  const t = new Table({ t: textSeries("t", dict, dict) });
  const check = async (needles, want) => {
    const out = await app.query(t).derive("m", app.c("t").isin(needles)).toTable();
    assert.deepEqual([...out.column("m").data], want, JSON.stringify(needles));
  };
  await check(["e\u0301"], [0, 1, 0, 0, 0, 0]);
  await check(["é"], [0, 0, 1, 0, 0, 0]);
  await check(["😀"], [1, 0, 0, 0, 0, 0]);
  await check([""], [0, 0, 0, 1, 0, 0]);
  await check(["a\u0000b"], [0, 0, 0, 0, 1, 0]);
  await check(["😀😀"], [0, 0, 0, 0, 0, 0]);
});

test("the rank is resolved against each column's own dictionary", async () => {
  const t = new Table({
    a: textSeries("a", ["x", "y"], ["x", "y"]),
    b: textSeries("b", ["y", "x"], ["y", "x"]), // codes [0,1], rank(x) = 1
  });
  const out = await app.query(t)
    .derive("ma", app.c("a").isin(["x"]))
    .derive("mb", app.c("b").isin(["x"]))
    .toTable();
  assert.deepEqual([...out.column("ma").data], [1, 0]);
  // b's code 0 is "y", not "x": sharing a's dictionary would answer [1, 0]
  assert.deepEqual([...out.column("mb").data], [0, 1]);
});

test("the executor calls nf_gather_u8 once and nf_mask_and once", async () => {
  const calls = [];
  const ex = { ...bridge.ex };
  const realGather = bridge.ex.nf_gather_u8;
  const realMask = bridge.ex.nf_mask_and;
  ex.nf_gather_u8 = (...args) => { calls.push("gather"); return realGather(...args); };
  ex.nf_mask_and = (...args) => { calls.push("mask_and"); return realMask(...args); };
  const spyBridge = Object.create(bridge);
  spyBridge.ex = ex;
  const spyExec = new WasmExecutor(spyBridge, { mapI32, mapScalarI32 });
  const nodes = [
    ir.irSeries("s", new Int32Array([1, 0, 2]), "int32",
      new Uint8Array([1, 0, 1])),
    ir.irIsin("o", "s", 3, [0, 2]),
  ];
  const out = await spyExec.execute(nodes, { o: { node: "o", dtype: "bool" } });
  assert.deepEqual([...out.o.data], [0, 0, 1]);
  assert.deepEqual(calls, ["gather", "mask_and"]);
});

test("IR-level empties are total: empty ranks and d = 0", async () => {
  const emptyRanks = await exec.execute(
    [
      ir.irSeries("s", new Int32Array([1, 2, 0]), "int32",
        new Uint8Array([1, 0, 1])),
      ir.irIsin("o", "s", 3, []),
    ],
    { o: { node: "o", dtype: "bool" } });
  assert.deepEqual([...emptyRanks.o.data], [0, 0, 0]);
  assert.deepEqual(valid(emptyRanks.o), [1, 0, 1]);
  const d0 = await exec.execute(
    [
      ir.irSeries("s", new Int32Array([0, 0]), "int32",
        new Uint8Array([0, 0])),
      ir.irIsin("o", "s", 0, []),
    ],
    { o: { node: "o", dtype: "bool" } });
  assert.deepEqual([...d0.o.data], [0, 0]);
  assert.deepEqual(valid(d0.o), [0, 0]);
});

test("d = 0: a VALID row is a named error, never a zero-length LUT index",
  async () => {
    // A valid code would have to be in [0, 0): impossible. Both the
    // explicit-validity and the no-sidecar (every row valid) shapes raise
    // the same named error instead of answering all-false.
    for (const validity of [new Uint8Array([1, 0]), null]) {
      await assert.rejects(
        exec.execute(
          [
            ir.irSeries("s", new Int32Array([0, 0]), "int32", validity),
            ir.irIsin("o", "s", 0, []),
          ],
          { o: { node: "o", dtype: "bool" } }),
        /isin code 0 is outside the dictionary \(d=0\)/);
    }
  });

test("a code outside the dictionary: valid row errors, NULL row ignored",
  async () => {
    const run = (validity) => exec.execute(
      [
        ir.irSeries("s", new Int32Array([0, 7]), "int32", validity),
        ir.irIsin("o", "s", 3, [0]),
      ],
      { o: { node: "o", dtype: "bool" } });
    await assert.rejects(run(new Uint8Array([1, 1])),
      /isin code 7 is outside the dictionary \(d=3\)/);
    const ok = await run(new Uint8Array([1, 0]));
    assert.deepEqual([...ok.o.data], [1, 0]);
    assert.deepEqual(valid(ok.o), [1, 0]);
  });

test("named errors: bare str, NULL needle, non-str, Series, scalar, empty",
  () => {
    const t = tableOf(["a", "b"]);
    const cases = [
      [() => app.c("t").isin("ab"), /bare string/],
      [() => app.c("t").isin(["a", null]), /NULL needle/],
      [() => app.c("t").isin([1]), /needs str values/],
      [() => app.c("t").isin(t.column("t")), /Series of needles/],
      [() => app.c("t").isin(123), /iterable of str/],
      [() => app.c("t").isin([]), /empty needle list/],
      [() => app.c("t").strEq("a").isin(["a"]), /column reference/],
    ];
    for (const [build, re] of cases) assert.throws(build, re);
  });

test("a non-text column is refused by name", () => {
  const t = new Table({ v: new Series("v", "int32", new Int32Array([1])) });
  assert.throws(() => app.query(t).derive("m", app.c("v").isin(["a"])),
    /dictionary path only/);
});

test("irIsin validates its invariants", () => {
  assert.throws(() => ir.irIsin("o", "", 3, []), /non-empty series name/);
  assert.throws(() => ir.irIsin("o", "s", -1, []), /int >= 0/);
  assert.throws(() => ir.irIsin("o", "s", 3, [0.5]), /ranks must be ints/);
  assert.throws(() => ir.irIsin("o", "s", 3, [2, 0]), /strictly ascending/);
  assert.throws(() => ir.irIsin("o", "s", 3, [1, 1]), /strictly ascending/);
  assert.throws(() => ir.irIsin("o", "s", 3, [3]), /outside the dictionary/);
  assert.deepEqual(ir.irIsin("o", "s", 3, [0, 2]),
    { op: "isin", inputs: ["s"], params: { d: 3, ranks: [0, 2] }, out: "o" });
});

// --- S12 adaptive rank resolution (owner decision 2026-12-16) -------------

function textCodes(name, codes, dictionary) {
  return new Series(name, "text", Int32Array.from(codes), { dictionary });
}

test("large dictionary: sorted index and Map fallback agree", async () => {
  const d = 10000;
  const values = Array.from({ length: d }, (_, i) =>
    `k${String(i).padStart(5, "0")}`);
  const shuffled = values.slice();
  let seed = 42;
  const rand = () => {
    seed = (seed * 1664525 + 1013904223) >>> 0;
    return seed / 4294967296;
  };
  for (let i = shuffled.length - 1; i > 0; i--) {
    const j = Math.floor(rand() * (i + 1));
    [shuffled[i], shuffled[j]] = [shuffled[j], shuffled[i]];
  }
  const codes = Int32Array.from({ length: 500 }, (_, i) => (i * 37) % d);
  const needles = ["k00007", "k09999", "nope", "k05000", "k00007"];
  for (const dict of [values, shuffled]) {
    const t = new Table({ t: textCodes("t", codes, dict) });
    const out = await app.query(t)
      .derive("m", app.c("t").isin(needles)).toTable();
    const want = [...codes].map((c) => (needles.includes(dict[c]) ? 1 : 0));
    assert.deepEqual([...out.column("m").data], want);
  }
});

test("a duplicate dictionary entry is refused by name", async () => {
  const dict = Array.from({ length: 200 }, (_, i) => `k${i}`);
  dict[100] = dict[99];
  const t = new Table({ t: textCodes("t", [0, 99], dict) });
  await assert.rejects(
    async () => app.query(t).derive("m", app.c("t").isin(["k99"])).toTable(),
    /duplicate entry/);
});

test("search order is UTF-16, matching stays exact code points", async () => {
  // \uFFFD sorts AFTER the non-BMP emoji in UTF-16 code-unit order but
  // BEFORE it by code point: the index must still match exact strings.
  const specials = ["", "😀", "\uFFFD", "é", "e\u0301"];
  const dict = [...Array.from({ length: 100 }, (_, i) => `k${i}`), ...specials]
    .sort(); // default sort = the UTF-16 order the binary search uses
  const codes = specials.map((v) => dict.indexOf(v));
  const t = new Table({ t: textCodes("t", codes, dict) });
  const out = await app.query(t)
    .derive("m", app.c("t").isin(specials)).toTable();
  assert.deepEqual([...out.column("m").data], specials.map(() => 1));
  const pre = await app.query(t)
    .derive("m", app.c("t").isin(["é"])).toTable();
  assert.deepEqual([...pre.column("m").data], [0, 0, 0, 1, 0]);
});
