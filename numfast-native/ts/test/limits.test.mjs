// Copyright (c) 2026 NumFast
// SPDX-License-Identifier: AGPL-3.0-only
//
// LARGE-INPUT ARITHMETIC AT THE WASM BOUNDARY.
//
// Offsets cross into the module as i32 parameters. Element counts and byte
// counts are JS float64 numbers, exact below 2^53 but silently wrapping when
// handed to wasm as i32. `wasmBytes` is the one checked path for
// element_count x item_size, and `bridge.alloc` refuses anything the wasm32
// address space cannot hold. The limits are tested exactly at the boundary:
// a helper that is only tested with small numbers proves nothing.
import { test } from "node:test";
import assert from "node:assert/strict";

import { wasmBytes, checkWasmBytes, WASM_MAX_BYTES } from "../bridge.ts";

test("the wasm32 limit is the signed i32 maximum", () => {
  assert.equal(WASM_MAX_BYTES, 2 ** 31 - 1);
});

test("wasmBytes accepts exactly up to the limit", () => {
  const maxI32 = (WASM_MAX_BYTES - 3) / 4; // largest element count x 4
  assert.equal(wasmBytes(maxI32, 4), maxI32 * 4);
  assert.equal(wasmBytes(0, 4), 0);
  assert.throws(() => wasmBytes(maxI32 + 1, 4), RangeError);
});

test("wasmBytes refuses what would wrap as an i32 pointer", () => {
  assert.throws(() => wasmBytes(2 ** 29, 4), /wasm32 address space/);
  assert.throws(() => wasmBytes(2 ** 31, 1), /wasm32 address space/);
  // beyond 2^53 the product is no longer exact
  assert.throws(() => wasmBytes(2 ** 52, 4), RangeError);
});

test("wasmBytes refuses invalid element counts", () => {
  assert.throws(() => wasmBytes(-1, 4), RangeError);
  assert.throws(() => wasmBytes(1.5, 4), RangeError);
  assert.throws(() => wasmBytes(Number.NaN, 4), RangeError);
});

test("checkWasmBytes is the same boundary for byte counts", () => {
  assert.equal(checkWasmBytes(WASM_MAX_BYTES), WASM_MAX_BYTES);
  assert.throws(() => checkWasmBytes(WASM_MAX_BYTES + 1), RangeError);
  assert.throws(() => checkWasmBytes(-8), RangeError);
});
