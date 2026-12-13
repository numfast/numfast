// Copyright (c) 2026 NumFast
// SPDX-License-Identifier: AGPL-3.0-only
// S3 conformance: every NFIX golden produced by the independent Python oracle
// replayed through the PUBLIC API of @numfast/core in real Node. The same
// fixtures and runner are used by the packed-install check (conformance.mjs).
import { test } from "node:test";
import assert from "node:assert/strict";
import { fileURLToPath } from "node:url";
import { dirname, join } from "node:path";

import * as nf from "../dist/index.js";
import { runAll } from "./conformance.mjs";

const HERE = dirname(fileURLToPath(import.meta.url));
const FIXTURES = join(HERE, "fixtures", "nfix");

test("NFIX conformance against the Python oracle", async () => {
  const results = await runAll(nf, FIXTURES);
  assert.ok(results.length > 0, "no NFIX cases found");
  const failed = results.filter((r) => !r.ok);
  assert.deepEqual(
    failed.map((r) => `${r.file} (${r.op}): ${r.problems.join("; ")}`),
    []);
});
