// Copyright (c) 2026 NumFast
// SPDX-License-Identifier: AGPL-3.0-only
// Node wrapper around the shared NFIX runner: reads the fixtures from disk.
// The browser page uses conformance-core.mjs with fetched bytes instead.
import { readFileSync } from "node:fs";
import { join } from "node:path";

import { readNFix } from "./nfix-reader.mjs";
import { runCases } from "./conformance-core.mjs";

export { runCases } from "./conformance-core.mjs";

/** Run every fixture in `dir` through the public API of module `nf`. */
export async function runAll(nf, dir) {
  const manifest = JSON.parse(readFileSync(join(dir, "manifest.json"), "utf8"));
  return runCases(nf, manifest.cases,
    (file) => readNFix(readFileSync(join(dir, file))));
}

/** CLI: `node conformance.mjs <fixtures-dir>` against the installed package. */
if (process.argv[1]?.endsWith("conformance.mjs")) {
  const dir = process.argv[2];
  if (!dir) {
    console.error("usage: node conformance.mjs <fixtures-dir>");
    process.exit(2);
  }
  const nf = await import("@numfast/core");
  const results = await runAll(nf, dir);
  let failed = 0;
  for (const r of results) {
    if (r.ok) {
      console.log(`PASS ${r.file} (${r.op})`);
    } else {
      failed++;
      console.log(`FAIL ${r.file} (${r.op})`);
      for (const p of r.problems) console.log(`     ${p}`);
    }
  }
  console.log(`${results.length - failed}/${results.length} NFIX cases passed`);
  process.exit(failed ? 1 : 0);
}
