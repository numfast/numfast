// Copyright (c) 2026 NumFast
// SPDX-License-Identifier: AGPL-3.0-only
// S11 Block 4: the WASM ABI generation handshake.
//
// loadBridge reads nf_abi_version ONCE at load. An artefact without it, or
// with another generation, is a NAMED error - never a silent fallback. The
// matching case is exercised by every other test in this directory (they all
// load the shipped .wasm); here the two refusal shapes are pinned without
// crafting a wasm binary by stubbing WebAssembly.instantiate.
import { test } from "node:test";
import assert from "node:assert/strict";

import { loadBridge, ABI_VERSION_REQUIRED } from "../dist/bridge.js";

function withInstantiate(exports, fn) {
  const real = WebAssembly.instantiate;
  WebAssembly.instantiate = async () => ({ instance: { exports } });
  try {
    return fn();
  } finally {
    WebAssembly.instantiate = real;
  }
}

test("ABI_VERSION_REQUIRED mirrors the Rust NF_ABI_VERSION", () => {
  assert.equal(ABI_VERSION_REQUIRED, 1);
});

test("a wasm without nf_abi_version is refused by name", async () => {
  await withInstantiate({ memory: {} }, () =>
    assert.rejects(loadBridge(new Uint8Array([0])),
      /has no nf_abi_version export \(found=none, required=1\)/));
});

test("a wasm with another generation is refused with found/required", async () => {
  await withInstantiate({ nf_abi_version: () => 999, memory: {} }, () =>
    assert.rejects(loadBridge(new Uint8Array([0])),
      /incompatible WASM ABI version \(found=999, required=1\)/));
});
