// Copyright (c) 2026 NumFast
// SPDX-License-Identifier: AGPL-3.0-only
// S5: join/lookup through the WasmExecutor. Expected values are the CPU
// contract (probe order preserved, invalid rows never match, owned outputs).
import { test } from "node:test";
import assert from "node:assert/strict";

import { loadKernels, mapI32, mapScalarI32 } from "../../ts/dist/index.js";
import { WasmExecutor } from "../dist/executor.js";
import { Series } from "../dist/series.js";

const bridge = await loadKernels();
const exec = new WasmExecutor(bridge, { mapI32, mapScalarI32 });

const S = (name, dtype, data, opts = {}) => new Series(name, dtype, data, opts);

test("inner join keeps probe order and matches payloads", async () => {
  const r = await exec.join(
    S("lk", "int32", new Int32Array([3, 1, 2, 5])),
    S("lv", "int32", new Int32Array([30, 10, 20, 50])),
    S("rk", "int32", new Int32Array([1, 2, 3])),
    S("rv", "int32", new Int32Array([100, 200, 300])),
  );
  assert.equal(r.keys.dtype, "int32");
  assert.deepEqual([...r.keys.data], [3, 1, 2]);
  assert.deepEqual([...r.left.data], [30, 10, 20]);
  assert.deepEqual([...r.right.data], [300, 100, 200]);
  assert.equal(r.valid, undefined);
  assert.equal(typeof r.backend, "string");
  assert.equal(typeof r.ms, "number");
});

test("left join keeps every probe row with a valid mask", async () => {
  const r = await exec.join(
    S("lk", "int32", new Int32Array([3, 1, 2, 5])),
    S("lv", "int32", new Int32Array([30, 10, 20, 50])),
    S("rk", "int32", new Int32Array([1, 2, 3])),
    S("rv", "int32", new Int32Array([100, 200, 300])),
    { how: "left" },
  );
  assert.deepEqual([...r.keys.data], [3, 1, 2, 5]);
  assert.deepEqual([...r.left.data], [30, 10, 20, 50]);
  assert.deepEqual([...r.right.data], [300, 100, 200, 0]);
  assert.deepEqual([...r.valid.data], [1, 1, 1, 0]);
});

test("invalid probe rows never match (even on an equal raw key)", async () => {
  const lk = S("lk", "int32", new Int32Array([3, 1, 2, 5]),
    { validity: new Uint8Array([1, 0, 1, 1]) });
  const lv = S("lv", "int32", new Int32Array([30, 10, 20, 50]));
  const rk = S("rk", "int32", new Int32Array([1, 2, 3]));
  const rv = S("rv", "int32", new Int32Array([100, 200, 300]));
  const inner = await exec.join(lk, lv, rk, rv);
  assert.deepEqual([...inner.keys.data], [3, 2]);
  assert.deepEqual([...inner.right.data], [300, 200]);
  const left = await exec.join(lk, lv, rk, rv, { how: "left" });
  assert.deepEqual([...left.keys.data], [3, 1, 2, 5]);
  assert.deepEqual([...left.right.data], [300, 0, 200, 0]);
  assert.deepEqual([...left.valid.data], [1, 0, 1, 0]);
});

test("invalid build rows leave the table", async () => {
  const rk = S("rk", "int32", new Int32Array([1, 2, 3]),
    { validity: new Uint8Array([1, 0, 0]) });
  const rv = S("rv", "int32", new Int32Array([100, 200, 300]));
  const r = await exec.join(
    S("lk", "int32", new Int32Array([1, 2, 3])),
    S("lv", "int32", new Int32Array([10, 20, 30])), rk, rv);
  assert.deepEqual([...r.keys.data], [1]);
  assert.deepEqual([...r.right.data], [100]);
});

test("int64 keys join exactly at the boundaries", async () => {
  const r = await exec.join(
    S("lk", "int64", new BigInt64Array([9223372036854775807n, -9223372036854775808n, 7n])),
    S("lv", "int32", new Int32Array([1, 2, 3])),
    S("rk", "int64", new BigInt64Array([-9223372036854775808n, 9223372036854775807n])),
    S("rv", "int32", new Int32Array([20, 10])),
  );
  assert.equal(r.keys.dtype, "int64");
  assert.deepEqual([...r.keys.data],
    [9223372036854775807n, -9223372036854775808n]);
  assert.deepEqual([...r.right.data], [10, 20]);
});

test("duplicate build keys fan out (many-to-many, S14-B4)", async () => {
  const r = await exec.join(
    S("lk", "int32", new Int32Array([1])),
    S("lv", "int32", new Int32Array([10])),
    S("rk", "int32", new Int32Array([1, 1])),
    S("rv", "int32", new Int32Array([100, 200])),
  );
  assert.deepEqual([...r.left.data], [10, 10]);
  assert.deepEqual([...r.right.data], [100, 200]);
});

test("join refuses bad lanes and shapes", async () => {
  const ok = S("ok", "int32", new Int32Array([1]));
  await assert.rejects(exec.join(ok, ok,
    S("rk", "int64", new BigInt64Array([1n])), ok), /share ONE lane/);
  await assert.rejects(exec.join(ok,
    S("lv", "float64", new Float64Array([1])), ok, ok), /payloads must be int32/);
  await assert.rejects(exec.join(ok, ok, ok, ok, { how: "cross" }),
    /how must be/);
  await assert.rejects(exec.join(
    S("lk", "float64", new Float64Array([1])), ok, ok, ok), /a join key is/);
});

test("empty sides are defined", async () => {
  const empty = S("e", "int32", new Int32Array());
  const one = S("o", "int32", new Int32Array([1]));
  const inner = await exec.join(empty, empty, one, one);
  assert.equal(inner.keys.length, 0);
  assert.equal(inner.right.length, 0);
  const left = await exec.join(one, one, empty, empty, { how: "left" });
  assert.deepEqual([...left.keys.data], [1]);
  assert.deepEqual([...left.right.data], [0]);
  assert.deepEqual([...left.valid.data], [0]);
  const leftEmptyProbe = await exec.join(empty, empty, one, one, { how: "left" });
  assert.equal(leftEmptyProbe.keys.length, 0);
  assert.equal(leftEmptyProbe.valid.length, 0);
});

test("join outputs own their buffers on both how lanes", async () => {
  for (const how of ["inner", "left"]) {
    const lk = S("lk", "int32", new Int32Array([1, 2]));
    const lv = S("lv", "int32", new Int32Array([10, 20]));
    const rk = S("rk", "int32", new Int32Array([1, 2]));
    const rv = S("rv", "int32", new Int32Array([100, 200]));
    const r = await exec.join(lk, lv, rk, rv, { how });
    assert.notEqual(r.keys.data, lk.data, how);
    assert.notEqual(r.left.data, lv.data, how);
    assert.notEqual(r.right.data, rv.data, how);
    lk.data[0] = -1;
    lv.data[0] = -2;
    rv.data[0] = -3;
    assert.deepEqual([...r.keys.data], [1, 2], how);
    assert.deepEqual([...r.left.data], [10, 20], how);
    assert.deepEqual([...r.right.data], [100, 200], how);
  }
});

test("lookup returns sorted-unique positions, hit and k", async () => {
  const r = await exec.lookup(
    S("b", "int32", new Int32Array([30, 10, 20])),
    S("p", "int32", new Int32Array([10, 20, 99, 30])));
  assert.deepEqual([...r.positions.data], [0, 1, -1, 2]);
  assert.deepEqual([...r.hit.data], [1, 1, 0, 1]);
  assert.equal(r.k, 3);
});

test("lookup excludes invalid build rows and never matches invalid probe rows", async () => {
  const build = S("b", "int32", new Int32Array([30, 10, 20]),
    { validity: new Uint8Array([1, 0, 1]) });
  const probe = S("p", "int32", new Int32Array([10, 20, 30]),
    { validity: new Uint8Array([1, 0, 1]) });
  const r = await exec.lookup(build, probe);
  // valid build = [30, 20] -> sorted unique [20, 30]
  assert.deepEqual([...r.positions.data], [-1, -1, 1]);
  assert.deepEqual([...r.hit.data], [0, 0, 1]);
  assert.equal(r.k, 2);
});

test("lookup refuses duplicates and non-integer keys", async () => {
  await assert.rejects(exec.lookup(
    S("b", "int32", new Int32Array([5, 5])),
    S("p", "int32", new Int32Array([5]))), /not unique/);
  await assert.rejects(exec.lookup(
    S("b", "float32", new Float32Array([5])),
    S("p", "float32", new Float32Array([5]))), /needs int32\/int64 keys/);
  // one width on both sides (S11): mixed widths name both dtypes
  await assert.rejects(exec.lookup(
    S("b", "int64", new BigInt64Array([5n])),
    S("p", "int32", new Int32Array([5]))), /key widths differ: int64 vs int32/);
});

test("lookup accepts int64 keys end to end", async () => {
  const build = new BigInt64Array([
    -(2n ** 63n), 0n, 2n ** 53n + 1n, 2n ** 63n - 1n,
  ]);
  const probe = new BigInt64Array([
    2n ** 63n - 1n, 2n ** 53n, -(2n ** 63n), 7n, 0n,
  ]);
  const r = await exec.lookup(S("b", "int64", build), S("p", "int64", probe));
  // sorted build: [-(2^63), 0, 2^53+1, 2^63-1]
  assert.deepEqual([...r.positions.data], [3, -1, 0, -1, 1]);
  assert.deepEqual([...r.hit.data], [1, 0, 1, 0, 1]);
  assert.equal(r.k, 4);
});

test("lookup with an empty build is all misses with k=0", async () => {
  const r = await exec.lookup(
    S("b", "int32", new Int32Array()),
    S("p", "int32", new Int32Array([1, 2])));
  assert.deepEqual([...r.positions.data], [-1, -1]);
  assert.deepEqual([...r.hit.data], [0, 0]);
  assert.equal(r.k, 0);
});
