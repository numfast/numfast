// Copyright (c) 2026 NumFast
// SPDX-License-Identifier: AGPL-3.0-only
// One version number for the engine, the kernel package and this package's
// dependency pin. pyproject.toml owns it; Cargo.toml and ts/package.json mirror
// it (build.mjs refuses to build on a mismatch); this package must DEPEND on
// the exact kernel version it was built and tested against, or an install
// silently pairs two different engines.
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const HERE = dirname(fileURLToPath(import.meta.url));
const NATIVE = join(HERE, "..", "..");

function json(path) {
  return JSON.parse(readFileSync(path, "utf8"));
}

test("engine, kernels and the @numfast/kernels pin are one version", () => {
  const pyproject = readFileSync(join(NATIVE, "..", "pyproject.toml"), "utf8");
  const engine = /^version\s*=\s*"([^"]+)"/m.exec(pyproject)?.[1];
  assert.ok(engine, "pyproject.toml has no [project].version");

  const kernels = json(join(NATIVE, "ts", "package.json"));
  assert.equal(kernels.version, engine,
    "ts/package.json version drifted from pyproject.toml");

  const core = json(join(HERE, "..", "package.json"));
  assert.equal(core.dependencies["@numfast/kernels"], kernels.version,
    "@numfast/core must pin the exact @numfast/kernels version it was tested " +
    "against; a range would let npm pair it with another engine");
});
