// Copyright (c) 2026 NumFast
// SPDX-License-Identifier: AGPL-3.0-only
// S1: the data model - dtypes, validity, int64, text dictionary, ownership.
import { test } from "node:test";
import assert from "node:assert/strict";

import { Series, ValueError } from "../dist/series.js";
import { Table } from "../dist/table.js";
import { toNumberSafe, NarrowingError } from "../dist/dtypes.js";

test("int32 series with a validity sidecar: NULL is never NaN", () => {
  const s = new Series("v", "int32", new Int32Array([1, 2, 3]),
                       { validity: new Uint8Array([1, 0, 1]) });
  assert.equal(s.isValid(0), true);
  assert.equal(s.isValid(1), false);
  assert.equal(s.get(1), null);
  assert.equal(s.get(2), 3);
  assert.ok(!Number.isNaN(s.get(1)));
});

test("valid NaN stays a valid observation", () => {
  const s = new Series("v", "float64", new Float64Array([1.0, NaN]));
  assert.equal(s.isValid(1), true);
  assert.ok(Number.isNaN(s.get(1)));
});

test("int64 is BigInt64Array / bigint and never narrows silently", () => {
  const s = new Series("v", "int64", new BigInt64Array([1n, 2n ** 53n + 1n]));
  assert.equal(typeof s.get(0), "bigint");
  assert.equal(s.get(1), 2n ** 53n + 1n);
  assert.equal(toNumberSafe(3n), 3);
  assert.throws(() => toNumberSafe(2n ** 53n + 1n), NarrowingError);
});

test("text is dictionary-encoded codes with validity", () => {
  const s = new Series("t", "text", new Int32Array([0, 1, 0]),
                       { dictionary: ["ab", "cd"], validity: new Uint8Array([1, 1, 0]) });
  assert.equal(s.get(0), "ab");
  assert.equal(s.get(1), "cd");
  assert.equal(s.get(2), null);
  assert.throws(() => new Series("t", "text", new Int32Array([0, 5]),
                                 { dictionary: ["ab"] }), ValueError);
});

test("bool is a byte per value and keeps 0/1", () => {
  const s = new Series("b", "bool", new Uint8Array([1, 0]));
  assert.equal(s.get(0), true);
  assert.equal(s.get(1), false);
});

test("dtype/validity invariants are enforced", () => {
  assert.throws(() => new Series("v", "int32", new Float64Array([1])), TypeError);
  assert.throws(() => new Series("v", "int32", new Int32Array([1]),
                                 { validity: new Uint8Array([1, 0]) }), ValueError);
  assert.throws(() => new Series("", "int32", new Int32Array([1])), ValueError);
});

test("Table: schema, nrows, column lookup and snapshot ownership", () => {
  const a = new Series("a", "int32", new Int32Array([1, 2]));
  const t = new Table({ a });
  assert.equal(t.nrows, 2);
  assert.deepEqual(t.schema, [{ name: "a", dtype: "int32", nullable: false }]);
  assert.equal(t.column("a"), a); // toColumns/column alias the stored series
  assert.throws(() => t.column("zzz"), ValueError);

  // snapshot: copying the table and mutating the source must not leak in
  const source = new Int32Array([10, 20]);
  const b = new Series("b", "int32", source);
  const snap = new Table({ b }).copy();
  source[0] = 999;
  assert.equal(snap.column("b").data[0], 10);
});

test("Table refuses ragged columns and key/name mismatches", () => {
  const a = new Series("a", "int32", new Int32Array([1, 2]));
  const b = new Series("b", "int32", new Int32Array([1]));
  assert.throws(() => new Table({ a, b }), ValueError);
  assert.throws(() => new Table({ x: a }), ValueError);
  assert.throws(() => new Table({}), ValueError);
});
