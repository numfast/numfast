// Copyright (c) 2026 NumFast
// SPDX-License-Identifier: AGPL-3.0-only
// S6: rolling aggregates through the existing Rust rolling kernels. Expected
// values are computed by hand from the documented contract (trailing window,
// min_periods counts VALID observations, NaN is an observation and poisons
// the window, stddev ddof=0).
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
const S = (name, dtype, data, opts = {}) => new Series(name, dtype, data, opts);
const T = (cols) => new Table(cols);

const run = async (table, out, expr) =>
  (await app.query(table).derive(out, expr).toTable()).column(out);

test("rolling sum: growing head, int64 output, exact int64", async () => {
  const t = T({ v: S("v", "int32", new Int32Array([1, 2, 3, 4])) });
  const c = await run(t, "o", app.c("v").rolling("sum", 3, 1));
  assert.equal(c.dtype, "int64");
  assert.deepEqual([...c.data], [1n, 3n, 6n, 9n]);
  assert.equal(c.validity, null);

  const t64 = T({
    v: S("v", "int64", new BigInt64Array([2n ** 60n, 2n ** 60n + 1n, 1n])),
  });
  const c64 = await run(t64, "o", app.c("v").rolling("sum", 2, 1));
  assert.deepEqual([...c64.data], [2n ** 60n, 2n ** 61n + 1n, 2n ** 60n + 2n]);
});

test("rolling sum skips NULL rows and counts valid observations", async () => {
  const t = T({
    v: S("v", "int32", new Int32Array([1, 2, 3, 4]),
      { validity: new Uint8Array([1, 0, 1, 1]) }),
  });
  const c = await run(t, "o", app.c("v").rolling("sum", 3, 1));
  assert.deepEqual([...c.data], [1n, 1n, 4n, 7n]);
  assert.equal(c.validity, null);
  const c2 = await run(t, "o", app.c("v").rolling("sum", 3, 2));
  assert.deepEqual([...c2.validity], [0, 0, 1, 1]);
  assert.deepEqual([...c2.data].slice(2), [4n, 7n]);
});

test("rolling mean/stddev are float64 and skip to min_periods", async () => {
  const t = T({ v: S("v", "float64", new Float64Array([1, 2, 3, 4])) });
  const mean = await run(t, "m", app.c("v").rolling("mean", 2, 2));
  assert.equal(mean.dtype, "float64");
  assert.deepEqual([...mean.validity], [0, 1, 1, 1]);
  assert.deepEqual([...mean.data].slice(1), [1.5, 2.5, 3.5]);
  const std = await run(t, "s", app.c("v").rolling("stddev", 2, 2));
  assert.equal(std.dtype, "float64");
  assert.deepEqual([...std.data].slice(1), [0.5, 0.5, 0.5]); // ddof=0
});

test("rolling min/max keep the source lane", async () => {
  const t = T({ v: S("v", "int32", new Int32Array([3, 1, 2])) });
  const mn = await run(t, "o", app.c("v").rolling("min", 2, 1));
  assert.equal(mn.dtype, "int32");
  assert.deepEqual([...mn.data], [3, 1, 1]);
  const mx = await run(t, "o", app.c("v").rolling("max", 2, 1));
  assert.deepEqual([...mx.data], [3, 3, 2]);
  const f = T({ v: S("v", "float32", new Float32Array([3, 1, 2])) });
  const fmn = await run(f, "o", app.c("v").rolling("min", 2, 1));
  assert.equal(fmn.dtype, "float32");
  const fsum = await run(f, "o", app.c("v").rolling("sum", 2, 1));
  assert.equal(fsum.dtype, "float32");
});

test("a valid NaN is an observation and poisons the window only", async () => {
  const t = T({ v: S("v", "float64", new Float64Array([1, NaN, 3, 4])) });
  const c = await run(t, "o", app.c("v").rolling("sum", 2, 1));
  // row1 window [1, NaN] -> NaN (valid), row2 [NaN, 3] -> NaN, row3 [3,4] -> 7
  assert.equal(c.validity, null); // every row has an observation
  assert.equal(c.data[0], 1);
  assert.ok(Number.isNaN(c.data[1]));
  assert.ok(Number.isNaN(c.data[2]));
  assert.equal(c.data[3], 7);
  const min = await run(t, "o", app.c("v").rolling("min", 2, 1));
  assert.ok(Number.isNaN(min.data[1]));
});

test("rolling validates its parameters", async () => {
  const t = T({ v: S("v", "int32", new Int32Array([1])) });
  assert.throws(() => app.c("v").rolling("sum", 0), /window/);
  assert.throws(() => app.c("v").rolling("sum", 2, 3), /min_periods/);
  assert.throws(() => app.c("v").rolling("nope", 2), /agg/);
  const b = T({ v: S("v", "bool", new Uint8Array([1])) });
  assert.throws(() => app.query(b).derive("o", app.c("v").rolling("sum", 2)),
    /rolling needs/);
});

test("rolling on an empty column is empty", async () => {
  const t = T({ v: S("v", "int32", new Int32Array()) });
  const c = await run(t, "o", app.c("v").rolling("sum", 3, 1));
  assert.equal(c.length, 0);
  assert.equal(c.dtype, "int64");
});

test("allocating rolling kernels never collide with the bridge arena", async () => {
  // The measured defect: buffers placed at __heap_base overlapped the Rust
  // heap, so a second (larger) rolling call corrupted the allocator and
  // trapped. Values are checked against a plain JS reference too.
  for (const n of [4000, 8000, 20000]) {
    const raw = Int32Array.from({ length: n }, (_, i) => (i * 13) % 97);
    const t = T({ v: S("v", "int32", raw) });
    const c = await run(t, "o", app.c("v").rolling("min", 50, 1));
    assert.equal(c.length, n);
    let bad = 0;
    for (let i = 0; i < n; i++) {
      let want = raw[i];
      for (let j = Math.max(0, i - 49); j <= i; j++) want = Math.min(want, raw[j]);
      if (c.data[i] !== want) bad++;
    }
    assert.equal(bad, 0, `${bad} wrong rows at n=${n}`);
    // stddev allocates too (exact path)
    const sd = await run(t, "s", app.c("v").rolling("stddev", 50, 1));
    assert.equal(sd.length, n);
    assert.equal(sd.dtype, "float64");
  }
});

test("rolling sum overflow is a named error carrying the row", async () => {
  const t = T({
    v: S("v", "int64", new BigInt64Array([9223372036854775807n, 1n])),
  });
  await assert.rejects(run(t, "o", app.c("v").rolling("sum", 2, 1)),
    /rolling sum failed \(rc=-2, row=1\)/);
});
