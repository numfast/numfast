// Copyright (c) 2026 NumFast
// SPDX-License-Identifier: AGPL-3.0-only
// S0: the TS IR canonical form must equal the checked-in cross-language
// golden (the Python test validates the same file from its side).
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

import {
  canonicalIR, irCompare, irCumsum, irDatetimeExtract, irFilter, irIsin,
  irIsNull, irMap, irRollingAgg, irSeries, irShift, irSort, irText,
  irUniqueInverse, irWhere, validateIR, IRValidationError, IR_VERSION,
} from "../dist/ir.js";

const GOLDEN = JSON.parse(readFileSync(
  new URL("./fixtures/canonical_ir.json", import.meta.url)));

const i32 = (a) => new Int32Array(a);
const f64 = (a) => new Float64Array(a);

function fixtures() {
  return {
    map_scalar: [
      irSeries("s", i32([1, 2, 3]), "int32"),
      irMap("m", "s", "add", 10),
    ],
    scan_chain: [
      irSeries("s", i32([3, -1, 7, 2]), "int32", new Uint8Array([1, 0, 1, 1])),
      irCumsum("c", "s"),
      irShift("sh", "c", 1),
    ],
    rolling_chain: [
      irSeries("s", f64([1.5, -2.5, 0.0]), "float64"),
      irCompare("p", "s", 0.0, ">"),
      irFilter("f", "s", "p"),
      irRollingAgg("r", "f", 0, 2, 1),
    ],
    map_array_where: [
      irSeries("a", i32([1, 2, 3]), "int32"),
      irSeries("b", i32([10, 20, 30]), "int32"),
      irMap("m", "a", "mul", "b"),
      irCompare("p", "m", 25, ">="),
      irWhere("w", "p", "m", "a"),
    ],
    text_ops: [
      irText("l", ["abc", "héllo", null], "length"),
      irText("c", ["abc", "héllo", null], "contains", "é"),
      irText("s", ["abc", "héllo", null], "startswith", "a"),
      irText("e", ["abc", "héllo", null], "endswith", "o"),
      irText("q", ["abc", "héllo", null], "equals", "abc"),
    ],
    unique_chain: [
      irSeries("k", i32([3, 1, 3]), "int32"),
      irUniqueInverse("u", "k"),
    ],
    isin_chain: [
      irSeries("s", i32([1, 0, 2, 1]), "int32", new Uint8Array([1, 0, 1, 1])),
      irIsin("o", "s", 3, [0, 2]),
    ],
    is_null_chain: [
      irSeries("s", i32([1, 0, 2]), "int32", new Uint8Array([1, 0, 1])),
      irIsNull("m", "s"),
    ],
    datetime_extract_chain: [
      irSeries("ts", BigInt64Array.from([0n, -1n, 951782400000000n]),
        "timestamp", new Uint8Array([1, 1, 0])),
      irDatetimeExtract("y", "ts", "year"),
      irDatetimeExtract("d", "ts", "day"),
    ],
  };
}

test("TS canonical IR equals the cross-language golden", () => {
  const got = {};
  for (const [k, v] of Object.entries(fixtures())) got[k] = canonicalIR(v);
  for (const fid of Object.keys(GOLDEN)) {
    assert.ok(fid in got, `missing TS fixture ${fid}`);
    assert.deepEqual(got[fid], GOLDEN[fid], fid);
  }
  assert.deepEqual(Object.keys(got).sort(), Object.keys(GOLDEN).sort());
});

test("canonicalIR rewrites inputs together with the out renames", () => {
  const nodes = fixtures().scan_chain;
  const canon = canonicalIR(nodes);
  assert.deepEqual(canon.map((n) => n.out), ["n0", "n1", "n2"]);
  assert.deepEqual(canon[1].inputs, ["n0"]);
  assert.deepEqual(canon[2].inputs, ["n1"]);
});

test("canonicalIR refuses a forward reference", () => {
  assert.throws(() => canonicalIR([
    { op: "map", inputs: ["later"], params: { fn: "add", value: 1 }, out: "m" },
  ]), IRValidationError);
});

test("validateIR accepts the fixtures and pins the spec version", () => {
  assert.equal(IR_VERSION, 2);
  for (const nodes of Object.values(fixtures())) validateIR(nodes);
});

test("sort descending is strictly bool, never coerced (Python ir_sort parity)", () => {
  // The constructor: every entry must be a real boolean.
  assert.throws(() => irSort("p", ["a", "b"], [true, 1]),
    /descending\[1\] must be a bool/);
  assert.throws(() => irSort("p", ["a"], [0]),
    /descending\[0\] must be a bool/);
  assert.throws(() => irSort("p", ["a"], "yes"),
    /must be bool or per-key bools/);
  assert.throws(() => irSort("p", ["a", "b"], [true]),
    /per-key bools for 2 keys/);
  // The validator: a hand-built node with a coerced flag is refused too.
  assert.throws(() => validateIR([
    { op: "series", inputs: [], params: { values: new Int32Array([1]) }, out: "s" },
    { op: "sort", inputs: ["s"], params: { descending: [1] }, out: "p" },
  ]), /'descending' must be an array of bools/);
  // ... while the real booleans pass.
  validateIR([
    { op: "series", inputs: [], params: { values: new Int32Array([1]) }, out: "s" },
    { op: "sort", inputs: ["s"], params: { descending: [true] }, out: "p" },
  ]);
});

test("validateIR refuses an unknown op, a bad enum and an undeclared param", () => {
  assert.throws(() => validateIR([
    { op: "nope", inputs: [], params: {}, out: "x" },
  ]), /unknown IR op 'nope'/);
  assert.throws(() => validateIR([
    { op: "series", inputs: [], params: { values: new Int32Array([1]) }, out: "s" },
    { op: "map", inputs: ["s"], params: { fn: "bogus" }, out: "x" },
  ]), /not in/);
  assert.throws(() => validateIR([
    { op: "series", inputs: [], params: { values: new Int32Array([1]) }, out: "s" },
    { op: "cumsum", inputs: ["s"], params: { extra: 1 }, out: "x" },
  ]), /undeclared param/);
});
