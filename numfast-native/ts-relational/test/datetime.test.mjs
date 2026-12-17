// Copyright (c) 2026 NumFast
// SPDX-License-Identifier: AGPL-3.0-only
// S14 Block 3: the datetime contract at the Chain level in real Node over
// the shipped @numfast/kernels WASM. The oracle is JavaScript's own Date in
// UTC (getUTC*), independent of the engine's integer calendar.
import { test } from "node:test";
import assert from "node:assert/strict";

import { loadKernels } from "../../ts/dist/index.js";
import { App } from "../dist/chain.js";
import { DT_UNITS } from "../dist/expr.js";
import { WasmExecutor } from "../dist/executor.js";
import { Series } from "../dist/series.js";
import { Table } from "../dist/table.js";

const bridge = await loadKernels();
const app = new App(new WasmExecutor(bridge, {}));

const US_PER_DAY = 86_400_000_000n;

//: Whole-second instants so the JS Date oracle (millisecond) is exact.
const US = [
  1704150000000000n,   // 2024-01-02T03:04:05Z
  -500000000n,         // 1969-12-31T23:59:59.5Z -- only whole-second below
  951782400000000n,    // 2000-02-29T12:00:00Z (leap day)
  -2208988800000000n,  // 1900-01-01T00:00:00Z (non-leap century)
  0n,                  // the epoch
];
const VALID = new Uint8Array([1, 1, 1, 1, 0]);

function table(valid = VALID, values = US) {
  return new Table({
    ts: new Series("ts", "timestamp", new BigInt64Array(values),
      { validity: valid }),
    v: new Series("v", "int32", new Int32Array(values.map((_, i) => i))),
  });
}

function oracle(us) {
  return new Date(Number(us / 1000n)); // ms, exact for whole seconds
}

const FIELDS = {
  year: (d) => d.getUTCFullYear(),
  month: (d) => d.getUTCMonth() + 1,
  day: (d) => d.getUTCDate(),
  hour: (d) => d.getUTCHours(),
  minute: (d) => d.getUTCMinutes(),
  second: (d) => d.getUTCSeconds(),
};

for (const [component, field] of Object.entries(FIELDS)) {
  test(`dtExtract ${component} matches the JS Date oracle`, async () => {
    const out = await app.query(table())
      .derive("x", app.c("ts").dtExtract(component)).toTable();
    const x = out.column("x");
    assert.equal(x.dtype, "int64");
    for (let i = 0; i < US.length; i++) {
      if (!VALID[i]) {
        assert.equal(x.validity?.[i] ?? 1, 0, "NULL row must stay NULL");
        continue;
      }
      assert.equal(x.data[i], BigInt(field(oracle(US[i]))), `${component}[${i}]`);
    }
  });
}

test("dtExtract keeps the timestamp type through sort and filter", async () => {
  const sorted = await app.query(table()).sort("ts").toTable();
  assert.equal(sorted.column("ts").dtype, "timestamp");
  // NULL sorts LAST (stable), every other value ascending.
  assert.deepEqual([...sorted.column("ts").data],
    [-2208988800000000n, -500000000n, 951782400000000n, 1704150000000000n, 0n]);
  const filtered = await app.query(table())
    .filter(app.c("ts").gt(0n)).toTable();
  assert.equal(filtered.nrows, 2);
});

test("dtOffset every unit is exact int64 microsecond arithmetic", async () => {
  for (const [unit, mult] of Object.entries(DT_UNITS)) {
    const out = await app.query(table())
      .derive("o", app.c("ts").dtOffset(3, unit)).toTable();
    const o = out.column("o");
    assert.equal(o.dtype, "timestamp");
    for (let i = 0; i < US.length; i++) {
      if (!VALID[i]) continue;
      assert.equal(o.data[i], US[i] + 3n * BigInt(mult), unit);
    }
    const back = await app.query(table())
      .derive("o", app.c("ts").dtOffset(-3, unit)).toTable();
    assert.equal(back.column("o").data[0], US[0] - 3n * BigInt(mult), unit);
  }
});

test("timestamp - timestamp is an int64 duration", async () => {
  const out = await app.query(table())
    .derive("d", app.c("ts").sub(app.c("ts").dtOffset(1, "d"))).toTable();
  assert.equal(out.column("d").dtype, "int64");
  assert.equal(out.column("d").data[0], -US_PER_DAY);
});

test("group by timestamp keeps the timestamp key", async () => {
  const t = new Table({
    ts: new Series("ts", "timestamp",
      new BigInt64Array([2n, 1n, 2n, 1n])),
    w: new Series("w", "int32", new Int32Array([10, 20, 30, 40])),
  });
  const g = await (await app.query(t).group("ts", { w: ["sum", "count"] })).toTable();
  assert.equal(g.column("ts").dtype, "timestamp");
  assert.deepEqual([...g.column("ts").data], [1n, 2n]);
  assert.deepEqual([...g.column("w.sum").data], [60n, 40n]);
  assert.deepEqual([...g.column("w.count").data], [2n, 2n]);
});

test("an instant is not a number: the meaningless forms refuse by name", async () => {
  const c = app.c("ts");
  const cases = [
    () => app.query(table()).derive("x", c.add(1)),
    () => app.query(table()).derive("x", c.mul(2)),
    () => app.query(table()).derive("x", c.cumsum()),
    () => app.query(table()).derive("x", c.rolling("mean", 2)),
    () => app.query(table()).filter(c.gt(5)),
  ];
  for (const build of cases) {
    await assert.rejects(async () => { await build().toTable(); },
      (e) => /timestamp/.test(e.message));
  }
});
