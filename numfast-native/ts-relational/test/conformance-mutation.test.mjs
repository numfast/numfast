// Copyright (c) 2026 NumFast
// SPDX-License-Identifier: AGPL-3.0-only
// Backend mutation: break the WASM executor's group result on purpose and
// require the shared conformance vectors (contracts/conformance) to FAIL.
// This is the backend half of the mutation evidence: the Python mutants in
// tests/fast/test_test_strength.py mutate the IR seam, this one mutates the
// WASM/TS execution path itself.
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

import * as nf from "../dist/index.js";

const VECTORS = new URL(
  "../../../contracts/conformance/vectors/families.json", import.meta.url);
const RUNNER = "../../../contracts/conformance/run_wasm.mjs";

/** Run the WASM conformance vectors while `mutate` has broken group(). */
async function groupVerdictsWith(mutate) {
  const real = nf.WasmExecutor.prototype.group;
  nf.WasmExecutor.prototype.group = async function (table, spec) {
    const out = await real.call(this, table, spec);
    mutate(out);
    return out;
  };
  try {
    const { runAll } = await import(RUNNER);
    const doc = JSON.parse(readFileSync(VECTORS, "utf8"));
    const entries = await runAll(doc);
    return entries.filter((e) => e.contract === "tabular.group");
  } finally {
    nf.WasmExecutor.prototype.group = real;
  }
}

test("a corrupted WASM group value is caught by the conformance vectors", async () => {
  const entries = await groupVerdictsWith((out) => {
    const col = out.column(out.names()[1]);
    col.data[0] = typeof col.data[0] === "bigint"
      ? col.data[0] + 1n : col.data[0] + 1;
  });
  const failed = entries.filter((e) => e.status === "FAIL");
  assert.ok(failed.length > 0,
    `mutant not detected: ${JSON.stringify(entries)}`);
});

test("a corrupted WASM group validity is caught by the conformance vectors", async () => {
  const entries = await groupVerdictsWith((out) => {
    const col = out.column(out.names()[1]);
    col.validity = new Uint8Array(col.length).fill(1);
    col.validity[0] = 0; // a valid aggregate cell is now reported NULL
  });
  const failed = entries.filter((e) => e.status === "FAIL");
  assert.ok(failed.length > 0,
    `validity mutant not detected: ${JSON.stringify(entries)}`);
});
