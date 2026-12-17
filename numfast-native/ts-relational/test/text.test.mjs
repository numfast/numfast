// Copyright (c) 2026 NumFast
// SPDX-License-Identifier: AGPL-3.0-only
// S11 Block 2: text expressions over the five shared `nf_text_*` kernels.
//
// Values are exact code points (no collation): str_len counts code points,
// contains/startswith/endswith/equals are case-sensitive. NULL rows are
// UNKNOWN: the predicate is false and its validity 0; str_len on NULL is
// invalid with value 0.
import { test } from "node:test";
import assert from "node:assert/strict";

import { loadKernels, mapI32, mapScalarI32 } from "../../ts/dist/index.js";
import { WasmExecutor } from "../dist/executor.js";
import { Series } from "../dist/series.js";
import * as ir from "../dist/ir.js";

const bridge = await loadKernels();
const exec = new WasmExecutor(bridge, { mapI32, mapScalarI32 });

const VALUES = ["abc", "héllo", "😀x", "", null];

function textSeries(name, values, dictionary) {
  const codes = new Int32Array(values.length);
  const validity = new Uint8Array(values.length).fill(1);
  values.forEach((v, i) => {
    if (v === null) {
      validity[i] = 0;
      codes[i] = 0;
    } else {
      codes[i] = dictionary.indexOf(v);
    }
  });
  return new Series(name, "text", codes, { dictionary, validity });
}

async function runText(fn, needle) {
  const nodes = [ir.irText("o", VALUES, fn, needle)];
  const out = await exec.execute(nodes, { o: { node: "o", dtype: null } });
  return out.o;
}

test("str_len counts code points, NULL invalid, empty = 0", async () => {
  const s = await runText("length");
  assert.deepEqual([...s.data], [3, 5, 2, 0, 0]);
  assert.deepEqual([...s.validity], [1, 1, 1, 1, 0]);
});

test("contains: substring, empty needle, Unicode, NULL never matches", async () => {
  const s = await runText("contains", "é");
  assert.deepEqual([...s.data], [0, 1, 0, 0, 0]);
  assert.deepEqual([...s.validity], [1, 1, 1, 1, 0]);
  const all = await runText("contains", "");
  assert.deepEqual([...all.data], [1, 1, 1, 1, 0]);
});

test("startswith / endswith / equals are anchored and case-sensitive", async () => {
  const sw = await runText("startswith", "😀");
  assert.deepEqual([...sw.data], [0, 0, 1, 0, 0]);
  const ew = await runText("endswith", "x");
  assert.deepEqual([...ew.data], [0, 0, 1, 0, 0]);
  const eq = await runText("equals", "abc");
  assert.deepEqual([...eq.data], [1, 0, 0, 0, 0]);
  const empty = await runText("equals", "");
  assert.deepEqual([...empty.data], [0, 0, 0, 1, 0]);
});

test("all-valid text has no validity sidecar", async () => {
  const nodes = [ir.irText("o", ["a", "b"], "length")];
  const out = await exec.execute(nodes, { o: { node: "o", dtype: "int32" } });
  assert.equal(out.o.validity, null);
});

test("chain methods lower to the shared text nodes", async () => {
  const nf = await import("../dist/index.js");
  const app = await nf.app();
  const table = new nf.Table({
    t: textSeries("t", ["abc", "héllo", null], ["abc", "héllo"]),
  });
  const q = app.query(table);
  const out = await q
    .derive("len", app.c("t").strLen())
    .derive("has", app.c("t").strContains("é"))
    .derive("pre", app.c("t").strStartsWith("h"))
    .toTable();
  assert.deepEqual([...out.column("len").data], [3, 5, 0]);
  assert.deepEqual([...out.column("len").validity], [1, 1, 0]);
  assert.deepEqual([...out.column("has").data], [0, 1, 0]);
  assert.deepEqual([...out.column("pre").data], [0, 1, 0]);
});

test("a text expression after a row-changing op reads the CURRENT row space", async () => {
  // S14 Block 8: filter/sort/limit keep codes and dictionary together, so the
  // text expression decodes at execute time through the column's own
  // dictionary - never the source order, never another dictionary.
  const nf = await import("../dist/index.js");
  const app = await nf.app();
  const table = new nf.Table({
    t: textSeries("t", ["b", "a"], ["a", "b"]),
    v: new nf.Series("v", "int32", new Int32Array([2, 1])),
  });
  const filtered = app.query(table).filter(app.c("t").eq("b"));
  const len = await filtered.derive("len", app.c("t").strLen()).toTable();
  assert.deepEqual([...len.column("len").data], [1]); // only "b"
  const sorted = app.query(table).sort("v", { desc: true });
  const hit = await sorted.derive("h", app.c("t").strEq("a")).toTable();
  // sorted by v descending: "b" (2), "a" (1)
  assert.deepEqual([...hit.column("h").data], [0, 1]);
  const limited = app.query(table).limit(1);
  const hit2 = await limited.derive("h", app.c("t").strContains("b")).toTable();
  assert.deepEqual([...hit2.column("h").data], [1]);
});

test("a text expression on a non-text column is refused", async () => {
  const nf = await import("../dist/index.js");
  const app = await nf.app();
  const table = new nf.Table({ n: new nf.Series("n", "int32", new Int32Array([1])) });
  assert.throws(() => app.query(table).derive("len", app.c("n").strLen()),
    /needs a TEXT column, got int32/);
});
