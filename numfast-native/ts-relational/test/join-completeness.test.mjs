// Copyright (c) 2026 NumFast
// SPDX-License-Identifier: AGPL-3.0-only
// S14 Block 4: join completeness through the WasmExecutor - composite keys,
// TEXT keys, many-to-many, right/outer/semi/anti, NULL rules.
//
// Oracle: an independent naive nested-loop join written here from the
// contract, NOT by calling the executor again. NULL key rows never match
// (SQL), so a row with any null key is excluded from the match set.
import { test } from "node:test";
import assert from "node:assert/strict";

import { loadKernels, mapI32, mapScalarI32 } from "../../ts/dist/index.js";
import { WasmExecutor } from "../dist/executor.js";
import { Series } from "../dist/series.js";

const bridge = await loadKernels();
const exec = new WasmExecutor(bridge, { mapI32, mapScalarI32 });

const S = (name, dtype, data, opts = {}) => new Series(name, dtype, data, opts);

const i32 = (name, rows) => S(name, "int32", Int32Array.from(rows));
const i64 = (name, rows) => S(name, "int64", BigInt64Array.from(rows, BigInt));
const txt = (name, rows) => {
  const dict = [...new Set(rows.filter((v) => v !== null))].sort();
  const rank = new Map(dict.map((v, i) => [v, i]));
  return S(name, "text", Int32Array.from(rows, (v) => (v === null ? 0 : rank.get(v))), {
    dictionary: dict,
    validity: rows.some((v) => v === null)
      ? Uint8Array.from(rows, (v) => (v === null ? 0 : 1)) : null,
  });
};

/** Executor output -> plain rows {keys: [...], l, r?, valid?}. */
function outRows(r) {
  const ks = Array.isArray(r.keys) ? r.keys : [r.keys];
  const keyVals = ks.map((k) => {
    const vals = [];
    for (let i = 0; i < k.data.length; i++) {
      if (k.validity !== null && !k.validity[i]) { vals.push(null); continue; }
      vals.push(k.dtype === "text" ? k.dictionary[k.data[i]]
        : typeof k.data[i] === "bigint" ? Number(k.data[i]) : k.data[i]);
    }
    return vals;
  });
  const n = ks[0].data.length;
  const rows = [];
  for (let i = 0; i < n; i++) {
    rows.push({
      keys: keyVals.map((v) => v[i]),
      l: Number(r.left.data[i]),
      r: r.right ? Number(r.right.data[i]) : undefined,
      valid: r.valid ? r.valid.data[i] === 1 : undefined,
    });
  }
  return rows;
}

const keyOf = (keys) => keys.some((v) => v === null)
  ? null : JSON.stringify(keys);

/** Independent nested-loop oracle, straight from the contract. */
function oracle(how, L, R) {
  const build = new Map();
  R.forEach((row, j) => {
    const k = keyOf(row.keys);
    if (k === null) return;
    if (!build.has(k)) build.set(k, []);
    build.get(k).push(j);
  });
  const probeMatches = (row) => {
    const k = keyOf(row.keys);
    return k === null ? [] : (build.get(k) ?? []);
  };
  const out = [];
  const push = (k, l, r, valid) => out.push({ keys: k, l, r, valid });
  if (how === "inner" || how === "left") {
    for (const row of L) {
      const ms = probeMatches(row);
      if (ms.length === 0) {
        if (how === "left") push(row.keys, row.l, 0, false);
      } else {
        for (const j of ms) {
          push(row.keys, row.l, R[j].l, how === "left" ? true : undefined);
        }
      }
    }
  } else if (how === "right") {
    const probe = new Map();
    L.forEach((row, i) => {
      const k = keyOf(row.keys);
      if (k === null) return;
      if (!probe.has(k)) probe.set(k, []);
      probe.get(k).push(i);
    });
    for (const row of R) {
      const k = keyOf(row.keys);
      const ms = k === null ? [] : (probe.get(k) ?? []);
      if (ms.length === 0) push(row.keys, 0, row.l, false);
      else for (const i of ms) push(row.keys, L[i].l, row.l, true);
    }
  } else if (how === "outer") {
    const leftPart = oracle("left", L, R);
    const seen = new Set(L.map((row) => keyOf(row.keys)).filter((k) => k !== null));
    const tail = R.filter((row) => {
      const k = keyOf(row.keys);
      return k === null || !seen.has(k);
    }).map((row) => ({ keys: row.keys, l: 0, r: row.l, valid: false }));
    // a left row that matched is 'both'; a build row with no probe is not
    out.push(...leftPart, ...tail);
  } else if (how === "semi" || how === "anti") {
    for (const row of L) {
      const hit = probeMatches(row).length > 0;
      if ((how === "semi") === hit) push(row.keys, row.l, undefined, undefined);
    }
  }
  return out;
}

function normRows(rows) {
  return rows.map((x) => ({
    keys: x.keys,
    l: x.l,
    r: x.r,
    valid: x.valid,
  }));
}

async function check(L, R, how, label = "") {
  const lk = L.dims === 1 ? L.keys[0] : L.keys;
  const rk = R.dims === 1 ? R.keys[0] : R.keys;
  const got = normRows(outRows(await exec.join(
    lk, i32("lv", L.payload), rk, i32("rv", R.payload), { how })));
  const exp = normRows(oracle(how, L.rows(), R.rows()));
  // order is part of the contract: compare row by row
  assert.deepEqual(got, exp, `${label} ${how}`);
}

function frame(cols) {
  // cols: array of {name, kind: 'i32'|'i64'|'text', values, validity?}
  const keys = cols.map((c) => {
    const s = c.kind === "text" ? txt(c.name, c.values)
      : c.kind === "i64" ? i64(c.name, c.values) : i32(c.name, c.values);
    return c.validity
      ? new Series(c.name, s.dtype, s.data,
                   { validity: c.validity, dictionary: s.dictionary })
      : s;
  });
  const f = {
    dims: cols.length,
    keys,
    payload: cols[0].values.map((_, r) => r * 10 + 1),
    rows() {
      return cols[0].values.map((_, r) => ({
        keys: cols.map((c) =>
          (c.validity && !c.validity[r]) ? null : c.values[r]),
        l: f.payload[r],
      }));
    },
  };
  return f;
}

function buildFrame(cols, payload) {
  const f = frame(cols);
  f.payload = payload;
  return f;
}

test("single int key, every how, duplicate build keys", async () => {
  const L = frame([{ name: "k", kind: "i32", values: [2, 3, 2, 9, 1] }]);
  const R = buildFrame(
    [{ name: "k", kind: "i32", values: [2, 5, 3, 2, 2] }], [200, 500, 300, 201, 202]);
  for (const how of ["inner", "left", "right", "outer", "semi", "anti"]) {
    await check(L, R, how, "single");
  }
});

test("composite int key", async () => {
  const L = frame([
    { name: "i", kind: "i32", values: [1, 1, 2, 2, 3] },
    { name: "j", kind: "i64", values: [10, 20, 10, 10, 10] },
  ]);
  const R = buildFrame([
    { name: "i", kind: "i32", values: [1, 2, 2, 4] },
    { name: "j", kind: "i64", values: [20, 10, 10, 10] },
  ], [100, 200, 201, 400]);
  for (const how of ["inner", "left", "right", "outer", "semi", "anti"]) {
    await check(L, R, how, "composite");
  }
});

test("TEXT keys, every how", async () => {
  const L = frame([{ name: "t", kind: "text", values: ["b", "a", "c", "b"] }]);
  const R = buildFrame(
    [{ name: "t", kind: "text", values: ["c", "b", "z"] }], [30, 20, 90]);
  for (const how of ["inner", "left", "right", "outer", "semi", "anti"]) {
    await check(L, R, how, "text");
  }
});

test("mixed composite (int, text, bool-ish int)", async () => {
  const L = frame([
    { name: "i", kind: "i32", values: [1, 1, 2] },
    { name: "t", kind: "text", values: ["a", "b", "a"] },
  ]);
  const R = buildFrame([
    { name: "i", kind: "i32", values: [1, 2] },
    { name: "t", kind: "text", values: ["b", "a"] },
  ], [100, 200]);
  for (const how of ["inner", "left", "right", "outer", "semi", "anti"]) {
    await check(L, R, how, "mixed");
  }
});

test("NULL keys never match", async () => {
  // the historical one-key int path keeps returning the raw probe key values
  // (no validity sidecar - the unchanged 0.2.x contract)
  const lk = S("k", "int32", new Int32Array([2, 9, 3]),
               { validity: new Uint8Array([0, 1, 1]) });
  const rk = i32("rk", [2, 3]), rv = i32("rv", [20, 30]);
  for (const how of ["inner", "left"]) {
    const r = await exec.join(lk, i32("lv", [10, 20, 30]), rk, rv, { how });
    assert.equal(r.keys.validity, null, `${how}: the historical path`);
  }
  const left = await exec.join(lk, i32("lv", [10, 20, 30]), rk, rv,
                              { how: "left" });
  assert.deepEqual([...left.valid.data], [0, 0, 1]);
  assert.deepEqual([...left.right.data], [0, 0, 30]);
  // the general path (TEXT key) preserves key validity and never matches NULLs
  const L = frame([{ name: "t", kind: "text", values: ["a", "b", "c"],
                     validity: new Uint8Array([0, 1, 1]) }]);
  const R = buildFrame([{ name: "t", kind: "text", values: ["a", "c"] }], [10, 30]);
  for (const how of ["inner", "left", "right", "outer", "semi", "anti"]) {
    await check(L, R, how, "null-text");
  }
});

test("semi/anti keep the shared code lane (TEXT union ranks)", async () => {
  const L = frame([{ name: "t", kind: "text", values: ["m", "n", "m"] }]);
  const R = buildFrame([{ name: "t", kind: "text", values: ["a", "z"] }], [10, 20]);
  const se = await exec.join(L.keys[0], i32("lv", L.payload), R.keys[0],
                             i32("rv", R.payload), { how: "semi" });
  assert.deepEqual([...se.left.data], []);
  const an = await exec.join(L.keys[0], i32("lv", L.payload), R.keys[0],
                             i32("rv", R.payload), { how: "anti" });
  assert.deepEqual([...an.keys.data].map((c) => an.keys.dictionary[c]),
                   ["m", "n", "m"]);
});

test("empty sides are defined for every how", async () => {
  const L = frame([{ name: "k", kind: "i32", values: [1, 2] }]);
  const E = frame([{ name: "k", kind: "i32", values: [] }]);
  for (const how of ["inner", "left", "right", "outer", "semi", "anti"]) {
    await check(L, E, how, "empty-build");
    await check(E, L, how, "empty-probe");
  }
});

test("many-to-many order is probe order, build order inside a probe row", async () => {
  const r = await exec.join(
    i32("k", [2, 2, 3]), i32("lv", [10, 11, 30]),
    i32("rk", [2, 2, 2, 3]), i32("rv", [100, 101, 102, 300]));
  assert.deepEqual([...r.left.data], [10, 10, 10, 11, 11, 11, 30]);
  assert.deepEqual([...r.right.data], [100, 101, 102, 100, 101, 102, 300]);
});
