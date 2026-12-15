// Copyright (c) 2026 NumFast
// SPDX-License-Identifier: AGPL-3.0-only
// S11 Block 3: the shared `unique` contract.
//
// Pinned: int32/int64 keys only; `uniq` ascending in the input dtype;
// `inv` int64 (-1 for invalid rows); `ng` = distinct valid count;
// `uniq[inv] == keys` on every valid row. The Rust inverse codes are int32
// (ng <= n <= i32::MAX) and widen to int64 at the public surface.
import { test } from "node:test";
import assert from "node:assert/strict";

import { loadKernels, mapI32, mapScalarI32 } from "../../ts/dist/index.js";
import { WasmExecutor } from "../dist/executor.js";
import { Series } from "../dist/series.js";
import * as ir from "../dist/ir.js";

const bridge = await loadKernels();
const exec = new WasmExecutor(bridge, { mapI32, mapScalarI32 });

const S = (name, dtype, data, opts = {}) => new Series(name, dtype, data, opts);

test("unique: sorted uniq, int64 inverse, ng", async () => {
  const r = await exec.unique(S("k", "int32", new Int32Array([3, 1, 3, 2, 1])));
  assert.deepEqual([...r.uniq.data], [1, 2, 3]);
  assert.equal(r.inv.dtype, "int64");
  assert.deepEqual([...r.inv.data], [2n, 0n, 2n, 1n, 0n]);
  assert.equal(r.ng, 3);
  for (let i = 0; i < r.inv.data.length; i++) {
    assert.equal(r.uniq.data[Number(r.inv.data[i])], [3, 1, 3, 2, 1][i]);
  }
});

test("unique: int64 keys keep their width and their extremes", async () => {
  const keys = new BigInt64Array([
    2n ** 63n - 1n, -(2n ** 63n), 0n, 2n ** 53n + 1n, 0n,
  ]);
  const r = await exec.unique(S("k", "int64", keys));
  assert.deepEqual([...r.uniq.data],
    [-(2n ** 63n), 0n, 2n ** 53n + 1n, 2n ** 63n - 1n]);
  assert.deepEqual([...r.inv.data], [3n, 0n, 1n, 2n, 1n]);
  assert.equal(r.ng, 4);
});

test("unique: NULL rows are excluded and coded -1", async () => {
  const r = await exec.unique(S("k", "int32", new Int32Array([7, 7, 5, 9]),
    { validity: new Uint8Array([1, 0, 1, 1]) }));
  assert.deepEqual([...r.uniq.data], [5, 7, 9]);
  assert.deepEqual([...r.inv.data], [1n, -1n, 0n, 2n]);
  assert.equal(r.ng, 3);
});

test("unique: empty input", async () => {
  const r = await exec.unique(S("k", "int32", new Int32Array()));
  assert.equal(r.uniq.length, 0);
  assert.equal(r.inv.length, 0);
  assert.equal(r.ng, 0);
});

test("unique: text and float are refused by name", async () => {
  await assert.rejects(exec.unique(S("t", "text", new Int32Array([0]),
    { dictionary: ["a"] })), /needs int32\/int64 keys/);
  await assert.rejects(exec.unique(S("f", "float64", new Float64Array([1.5]))),
    /needs int32\/int64 keys/);
});

test("unique_inverse IR node exposes #inv (int64) and #ng", async () => {
  const nodes = [
    ir.irSeries("k", new Int32Array([2, 1, 2]), "int32"),
    ir.irUniqueInverse("u", "k"),
  ];
  const out = await exec.execute(nodes, {
    uniq: { node: "u", dtype: "int32" },
    inv: { node: "u#inv", dtype: "int64" },
    ng: { node: "u#ng", dtype: "int64" },
  });
  assert.deepEqual([...out.uniq.data], [1, 2]);
  assert.deepEqual([...out.inv.data], [1n, 0n, 1n]);
  assert.equal(out.ng.data[0], 2n);
});
