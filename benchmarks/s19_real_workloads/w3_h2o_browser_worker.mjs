// Copyright (c) 2026 NumFast
// SPDX-License-Identifier: AGPL-3.0-only
// W3 harness: the H2O groupby-1e6 workload in a REAL browser, through the
// Worker-backed runtime. Bundles the page with esbuild, serves it over HTTP,
// drives Chrome with playwright-core, and writes the page's JSON report.
//
//   node w3_h2o_browser_worker.mjs [--out results/w3_h2o_browser_worker.json]
//
// Skips (loudly) only when this machine has no Chrome, esbuild or
// playwright-core. The page asserts the executor is Worker-backed, so a
// main-thread imitation cannot pass.
import { execFileSync } from "node:child_process";
import { createHash } from "node:crypto";
import { createServer } from "node:http";
import { cp, mkdir, readFile, rm, writeFile } from "node:fs/promises";
import { existsSync, readFileSync } from "node:fs";
import { createRequire } from "node:module";
import { tmpdir } from "node:os";
import { dirname, extname, join } from "node:path";
import { fileURLToPath } from "node:url";

const HERE = dirname(fileURLToPath(import.meta.url));
const NATIVE = join(HERE, "..", "..", "numfast-native");
const DEV_ENV = join(NATIVE, "..", "..");

const argv = process.argv.slice(2);
const arg = (name, dflt) => {
  const i = argv.indexOf(`--${name}`);
  return i >= 0 ? argv[i + 1] : dflt;
};
const OUT = arg("out", join(HERE, "results", "w3_h2o_browser_worker.json"));
const FIXTURE = arg("fixture", join(HERE, "data", "h2o_1e6"));

const TOOLS = [
  process.env.NUMFAST_JS_DEPS,
  join(NATIVE, "ts-relational", "node_modules"),
  join(DEV_ENV, "develop", "mne-notch-demo", "node_modules"),
].filter(Boolean).find((p) => existsSync(join(p, "playwright-core")));

const ESBUILD = TOOLS && [
  join(TOOLS, "@esbuild", `${process.platform}-${process.arch}`,
    process.platform === "win32" ? "esbuild.exe" : "esbuild"),
  join(TOOLS, "esbuild", "bin", "esbuild"),
].find((p) => existsSync(p));

const CHROME = [
  process.env.CHROME_PATH,
  "C:/Program Files/Google/Chrome/Application/chrome.exe",
  "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe",
  "/usr/bin/google-chrome",
  "/usr/bin/chromium",
].filter(Boolean).find((p) => existsSync(p));

if (!TOOLS || !ESBUILD || !CHROME) {
  console.error(`SKIP: no ${!CHROME ? "Chrome" : !ESBUILD ? "esbuild" : "playwright-core"} ` +
    "on this machine: the real-browser check cannot run here");
  process.exit(2);
}
if (!existsSync(join(FIXTURE, "manifest.json"))) {
  console.error(`SKIP: fixture ${FIXTURE} missing - run prepare_h2o.py first`);
  process.exit(2);
}

const MIME = {
  ".html": "text/html", ".js": "text/javascript", ".mjs": "text/javascript",
  ".json": "application/json", ".wasm": "application/wasm",
  ".bin": "application/octet-stream",
};

const require = createRequire(join(TOOLS, "noop.js"));
const { chromium } = require("playwright-core");
const corePkg = JSON.parse(readFileSync(
  join(NATIVE, "ts-relational", "package.json"), "utf8"));
const kernelsPkg = JSON.parse(readFileSync(
  join(NATIVE, "ts", "package.json"), "utf8"));
const esbuildPkg = JSON.parse(readFileSync(
  join(TOOLS, "esbuild", "package.json"), "utf8"));
const playwrightPkg = JSON.parse(readFileSync(
  join(TOOLS, "playwright-core", "package.json"), "utf8"));
const wasmSha256 = createHash("sha256")
  .update(readFileSync(join(NATIVE, "ts", "dist", "numfast_native.wasm")))
  .digest("hex");
const site = join(tmpdir(), "numfast-s19-w3-site");
await rm(site, { recursive: true, force: true });
await mkdir(site, { recursive: true });

let server = null;
let browser = null;
try {
  execFileSync(ESBUILD, [
    join(HERE, "browser", "w3_page.mjs"), "--bundle", "--format=esm",
    "--platform=browser", `--outfile=${join(site, "page.js")}`,
  ], { cwd: HERE, stdio: "pipe" });
  execFileSync(ESBUILD, [
    join(HERE, "browser", "w3_plain_worker.mjs"), "--bundle", "--format=esm",
    "--platform=browser", `--outfile=${join(site, "plain_worker.js")}`,
  ], { cwd: HERE, stdio: "pipe" });
  execFileSync(ESBUILD, [
    join(NATIVE, "ts-relational", "dist", "worker.js"),
    "--bundle", "--format=esm", "--platform=browser",
    `--outfile=${join(site, "worker.js")}`,
  ], { cwd: join(NATIVE, "ts-relational"), stdio: "pipe" });

  await cp(join(NATIVE, "ts", "dist", "numfast_native.wasm"),
    join(site, "numfast_native.wasm"));
  await cp(FIXTURE, join(site, "fixture"), { recursive: true });
  await writeFile(join(site, "page.html"),
    '<!doctype html><meta charset="utf-8"><title>S19 W3</title>\n' +
    '<script type="module" src="/page.js"></script>\n');

  server = createServer(async (req, res) => {
    const path = decodeURIComponent((req.url ?? "/").split("?")[0]);
    if (path === "/favicon.ico") { res.writeHead(204); res.end(); return; }
    const file = join(site, path === "/" ? "page.html" : path);
    if (!file.startsWith(site)) { res.writeHead(403); res.end(); return; }
    try {
      const body = await readFile(file);
      res.writeHead(200, {
        "content-type": MIME[extname(file)] ?? "application/octet-stream",
      });
      res.end(body);
    } catch {
      res.writeHead(404);
      res.end();
    }
  });
  await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
  const port = server.address().port;

  browser = await chromium.launch({ executablePath: CHROME, headless: true });
  const page = await browser.newPage();
  const errors = [];
  page.on("pageerror", (e) => errors.push(String(e)));
  page.on("console", (m) => { if (m.type() === "error") errors.push(m.text()); });
  const t0 = Date.now();
  await page.goto(`http://127.0.0.1:${port}/page.html`);
  await page.waitForFunction(() => window.__w3 !== undefined, null,
    { timeout: 240000 });
  const out = await page.evaluate(() => window.__w3);
  out.wall_ms = Date.now() - t0;
  out.versions = {
    chrome: browser.version(),
    node: process.version,
    core: corePkg.version,
    kernels: kernelsPkg.version,
    wasm_sha256: wasmSha256,
    esbuild: esbuildPkg.version,
    playwright_core: playwrightPkg.version,
  };
  out.errors = errors;
  if (out.fatal) {
    console.error(`page failed: ${out.fatal}\n${errors.join("\n")}`);
    process.exit(1);
  }
  const fail = (cond, msg) => { if (!cond) { console.error("FAIL: " + msg); process.exitCode = 1; } };
  fail(out.extra.executorIsWorker, "executor is not Worker-backed");
  fail(out.correct, "engine answers do not match the oracle");
  fail(out.baseline_correct, "main-thread baseline does not match the oracle");
  fail(out.worker_correct, "plain-worker baseline does not match the oracle");
  fail(errors.length === 0, `page errors: ${errors.join("\n")}`);
  await mkdir(dirname(OUT), { recursive: true });
  await writeFile(OUT, JSON.stringify(out, null, 1));
  console.log(JSON.stringify({
    executorIsWorker: out.extra.executorIsWorker,
    load_ms: out.load_ms, build_table_ms: out.build_table_ms,
    queries_total_ms: out.queries_total_ms,
    sum_of_stage_medians_ms: out.sum_of_stage_medians_ms,
    e2e_cold_wall_ms: out.e2e_cold_wall_ms,
    warm_query_pass_wall_ms: out.warm_query_pass_wall_ms,
    wall_ms: out.wall_ms, heap_mb: out.heap_mb,
    tally_vs_best: out.tally_vs_best,
    correct: out.correct, baseline_correct: out.baseline_correct,
    worker_correct: out.worker_correct,
    versions: out.versions,
    per_query: Object.fromEntries(Object.entries(out.queries).map(([k, q]) =>
      [k, { engine: q.engine_ms, baseline_main: q.baseline_main_ms,
            baseline_worker: q.baseline_worker_ms,
            verdict: q.classification.vs_best,
            margin_pct: q.classification.margin_vs_best_pct }])),
  }, null, 1));
  console.log(`wrote ${OUT}`);
} finally {
  if (browser !== null) await browser.close();
  if (server !== null) server.close();
  await rm(site, { recursive: true, force: true });
}
