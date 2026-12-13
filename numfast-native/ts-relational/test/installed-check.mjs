// Copyright (c) 2026 NumFast
// SPDX-License-Identifier: AGPL-3.0-only
// Installed-package checks: run INSIDE a clean project that installed the
// packed tarballs, never from the workspace. Verifies the artefact identity,
// the S3 capability surface, the named missing-kernel error, memoization and
// the cross-language canonical IR.
//
//   node installed-check.mjs [path/to/canonical_ir.json]
import { execFileSync } from "node:child_process";
import { readFileSync } from "node:fs";
import { createHash } from "node:crypto";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

import { loadKernels } from "@numfast/kernels";
import {
  app, App, Series, Table, WasmExecutor, ir,
} from "@numfast/core";

let fail = 0;
const check = (label, ok, detail = "") => {
  console.log(`${ok ? "PASS" : "FAIL"} ${label}${ok ? "" : "  [" + detail + "]"}`);
  if (!ok) fail++;
};

// 1) the installed artefact is the one BUILD.json describes
const entry = fileURLToPath(import.meta.resolve("@numfast/kernels"));
const dist = dirname(entry);
const wasm = readFileSync(join(dist, "numfast_native.wasm"));
const manifest = JSON.parse(readFileSync(join(dist, "BUILD.json"), "utf8"));
const sha = createHash("sha256").update(wasm).digest("hex");
check("wasm sha256 matches BUILD.json", sha === manifest.sha256,
  `${sha} != ${manifest.sha256}`);
check("wasm bytes match BUILD.json", wasm.length === manifest.bytes,
  `${wasm.length} != ${manifest.bytes}`);

// 2) the S3 capability surface is really in the installed artefact
const bridge = await loadKernels();
const required = [
  "nf_compare_i32", "nf_compare_i64", "nf_compare_f32", "nf_compare_f64",
  "nf_compare_u8", "nf_compare_scalar_i64", "nf_compare_scalar_u8",
  "nf_where_i32", "nf_where_i64", "nf_where_f32", "nf_where_f64", "nf_where_u8",
  "nf_gather_i32", "nf_gather_i64", "nf_gather_f32", "nf_gather_f64",
  "nf_gather_u8", "nf_mask_and", "nf_mask_or", "nf_mask_not",
  "nf_kleene_valid", "nf_select_count", "nf_select_scatter_i32",
  "nf_select_scatter_i64", "nf_select_scatter_f32", "nf_select_scatter_f64",
  "nf_select_scatter_u8", "nf_sort_perm_i32", "nf_sort_perm_i64",
  "nf_sort_perm_f64", "nf_valid_last", "nf_cumsum_i32", "nf_cumsum_f32",
  "nf_cumsum_f64", "nf_shift_i32", "nf_shift_i64", "nf_shift_f32",
  "nf_shift_f64", "nf_shift_u8", "nf_zero_invalid_i32", "nf_zero_invalid_f32",
  "nf_zero_invalid_f64", "nf_map_i64", "nf_map_scalar_i64", "nf_map_fscalar_i64",
  "nf_reduce_sum_i32", "nf_reduce_sum_i64", "nf_reduce_sum_f32",
  "nf_reduce_sum_f64", "nf_reduce_count", "nf_reduce_count_f32",
  "nf_reduce_count_f64", "nf_reduce_mean_i32", "nf_reduce_mean_i64",
  "nf_reduce_mean_f32", "nf_reduce_mean_f64", "nf_reduce_minmax_i32",
  "nf_reduce_minmax_i64", "nf_reduce_minmax_f32", "nf_reduce_minmax_f64",
  "nf_reduce_var_i32", "nf_reduce_var_i64", "nf_reduce_var_f32",
  "nf_reduce_var_f64", "nf_cast_u8_i32", "nf_cast_i32_i64", "nf_cast_i32_f64",
  "nf_cast_i64_f64", "nf_cast_f32_f64", "nf_cast_f64_i32", "nf_cast_f64_i64",
  "nf_cast_f64_f32", "nf_round_f64",
  // S4 grouping atoms
  "nf_group_id_sorted_i64", "nf_group_accum_i64", "nf_group_accum_f64",
  "nf_group_accum_f32", "nf_group_mean_f64", "nf_group_minmax_to_f64",
  "nf_group_run_count_i32", "nf_group_run_count_i64", "nf_group_run_count_f64",
  // S5 join/lookup probe
  "nf_bsearch_i32", "nf_bsearch_i64",
  // S6 rolling aggregates
  "nf_rolling_sum_i32", "nf_rolling_sum_i64", "nf_rolling_sum_f32",
  "nf_rolling_sum_f64", "nf_rolling_mean_i32", "nf_rolling_mean_i64",
  "nf_rolling_mean_f32", "nf_rolling_mean_f64", "nf_rolling_min_i32",
  "nf_rolling_min_i64", "nf_rolling_min_f32", "nf_rolling_min_f64",
  "nf_rolling_max_i32", "nf_rolling_max_i64", "nf_rolling_max_f32",
  "nf_rolling_max_f64", "nf_rolling_stddev_i32", "nf_rolling_stddev_i64",
  "nf_rolling_stddev_f32", "nf_rolling_stddev_f64",
  // the bridge arena comes from the wasm allocator
  "nf_arena_reserve",
];
const missing = required.filter((s) => typeof bridge.ex[s] !== "function");
check(`all ${required.length} S3+S4+S5 kernels are exported`, missing.length === 0,
  missing.join(", "));

// 3) a missing kernel is a NAMED capability error, never a bare TypeError
const broken = Object.create(bridge);
broken.ex = { ...bridge.ex };
delete broken.ex.nf_compare_scalar_i32;
const unused = () => { throw new Error("unused kernel wrapper"); };
const badApp = new App(new WasmExecutor(broken,
  { mapI32: unused, mapScalarI32: unused }));
const two = new Table({ a: new Series("a", "int32", new Int32Array([1, 2])) });
let msg = "";
try {
  await badApp.query(two).filter(badApp.c("a").gt(1)).toTable();
} catch (e) {
  msg = `${e.name}: ${e.message}`;
}
check("missing kernel refuses by name",
  /kernel 'nf_compare_scalar_i32' is not exported/.test(msg), msg);

// 4) memoization is keyed by the source column, not by a repr
const good = await app();
const tbl = new Table({
  a: new Series("a", "int32", new Int32Array([1, 2, 3])),
  b: new Series("b", "int32", new Int32Array([4, 5, 6])),
});
const shared = good.query(tbl)
  .derive("x", good.c("a").cumsum())
  .derive("y", good.c("a").cumsum());
check("identical expressions share one node",
  shared.jobs().filter((j) => j.op === "cumsum").length === 1);
const apart = good.query(tbl)
  .derive("x", good.c("a").cumsum())
  .derive("y", good.c("b").cumsum());
const scans = apart.jobs().filter((j) => j.op === "cumsum");
check("different source columns get different nodes",
  scans.length === 2 && scans[0].inputs[0] !== scans[1].inputs[0]);

// 5) int64 stays exact through the installed package
const big = new Table({
  v: new Series("v", "int64",
    new BigInt64Array([9223372036854775807n, 1n])),
});
const sum = await good.query(big).reduce("sum", "v");
check("int64 sum wraps exactly (bigint)", sum === -9223372036854775808n,
  String(sum));

// 6) canonical IR still equals the Python golden
const goldenPath = process.argv[2] ?? join(process.cwd(), "canonical_ir.json");
const golden = JSON.parse(readFileSync(goldenPath, "utf8"));
const canon = ir.canonicalIR([
  ir.irSeries("s", Int32Array.of(1, 2, 3), "int32"),
  ir.irMap("m", "s", "add", 10),
]);
// key order is not content: the Python golden is written with sorted keys
const stable = (v) => JSON.stringify(v, (_, val) =>
  val && typeof val === "object" && !Array.isArray(val)
    ? Object.fromEntries(Object.entries(val).sort(([a], [b]) => (a < b ? -1 : 1)))
    : val);
check("canonical IR equals the Python golden",
  stable(canon) === stable(golden.map_scalar));

// 7) the browser export conditions resolve from the INSTALLED archive, as a
//    real consumer would: "@numfast/core" must select index.browser.js and
//    "@numfast/core/worker" must be importable. Node with --conditions=browser
//    exercises the SAME exports map a bundler uses; the Worker itself only
//    runs in the Chrome test.
function child(args) {
  return execFileSync(process.execPath, args,
    { cwd: process.cwd(), encoding: "utf8", stdio: ["ignore", "pipe", "pipe"] });
}
let browserOk = false;
try {
  const out = child(["--conditions=browser", "--input-type=module", "-e",
    "const m = await import('@numfast/core'); " +
    "if (typeof m.BrowserExecutor !== 'function') throw new Error('not the browser entry'); " +
    "if (typeof m.join !== 'function') throw new Error('browser join missing'); " +
    "console.log('browser-entry-ok');"]);
  browserOk = out.includes("browser-entry-ok");
} catch (e) {
  browserOk = false;
}
check("browser condition selects index.browser.js", browserOk);
let workerOk = false;
try {
  const out = child(["--conditions=browser", "--input-type=module", "-e",
    "globalThis.self = globalThis; await import('@numfast/core/worker'); " +
    "console.log('worker-entry-ok');"]);
  workerOk = out.includes("worker-entry-ok");
} catch (e) {
  workerOk = false;
}
check("@numfast/core/worker is importable", workerOk);

console.log(fail ? `${fail} installed check(s) FAILED` : "all installed checks passed");
process.exit(fail ? 1 : 0);
