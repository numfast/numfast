// Copyright (c) 2026 NumFast
// SPDX-License-Identifier: AGPL-3.0-only
// W5 browser driver: bundle the real browser entry + Worker, serve them, run
// them in Chromium (Edge by default) and write what the page observed.
//
//   node w5_browser_run.mjs --fixture <dir> --out <json> [--edge <exe>]
//
// Nothing here computes the answer: the page does, in a Web Worker, and this
// driver only transports and records. The backend descriptor in the output is
// the page's own executor's, never a string from this file.
import { createRequire } from "node:module";
import { readFileSync, writeFileSync, mkdirSync, existsSync } from "node:fs";
import { dirname, join, extname, normalize } from "node:path";
import { fileURLToPath } from "node:url";
import http from "node:http";

const HERE = dirname(fileURLToPath(import.meta.url));
const ROOT = join(HERE, "..", "..");
const TSREL = join(ROOT, "numfast-native", "ts-relational");
const KERNELS_DIST = join(ROOT, "numfast-native", "ts", "dist");
const require = createRequire(import.meta.url);
const esbuild = require(join(TSREL, "node_modules", "esbuild"));
const { chromium } = require(join(TSREL, "node_modules", "playwright-core"));

const argv = process.argv.slice(2);
const arg = (name, dflt) => {
  const i = argv.indexOf(`--${name}`);
  return i >= 0 ? argv[i + 1] : dflt;
};
const FIXTURE = arg("fixture", join(HERE, "results", "w4_fixture"));
const OUT = arg("out", join(HERE, "results", "w5_browser_worker_raw.json"));
const BUILD = arg("build", join(process.env.S26_TMP || join(process.env.TEMP || "/tmp", "s26"), "browser"));
const EDGE = arg("edge", "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe");

mkdirSync(BUILD, { recursive: true });
const alias = { "@numfast/kernels": join(KERNELS_DIST, "index.browser.js") };
await esbuild.build({
  entryPoints: [join(HERE, "browser", "page_entry.mjs")],
  bundle: true, format: "esm", platform: "browser",
  outfile: join(BUILD, "page.bundle.js"), alias, logLevel: "silent",
});
await esbuild.build({
  entryPoints: [join(TSREL, "dist", "worker.js")],
  bundle: true, format: "esm", platform: "browser",
  outfile: join(BUILD, "worker.bundle.js"), alias, logLevel: "silent",
});
writeFileSync(join(BUILD, "index.html"),
  "<!doctype html><meta charset=utf-8><title>S26 browser worker</title>" +
  "<script type=module src=/browser/page.bundle.js></script>");

const MIME = { ".js": "text/javascript", ".mjs": "text/javascript",
  ".json": "application/json", ".wasm": "application/wasm",
  ".bin": "application/octet-stream", ".valid": "application/octet-stream",
  ".html": "text/html" };
const ROUTES = [
  ["/browser/", BUILD],
  ["/fixture/", FIXTURE],
  ["/kernels/", KERNELS_DIST],
];
const server = http.createServer((req, res) => {
  const url = decodeURIComponent((req.url || "/").split("?")[0]);
  if (url === "/" || url === "/index.html") {
    res.writeHead(200, { "content-type": "text/html" });
    res.end(readFileSync(join(BUILD, "index.html")));
    return;
  }
  for (const [prefix, dir] of ROUTES) {
    if (!url.startsWith(prefix)) continue;
    const rel = normalize(url.slice(prefix.length)).replace(/^([.][.][/\\])+/, "");
    const path = join(dir, rel);
    if (!existsSync(path)) break;
    res.writeHead(200, { "content-type": MIME[extname(path)] || "application/octet-stream" });
    res.end(readFileSync(path));
    return;
  }
  res.writeHead(404); res.end("not found");
});
await new Promise((r) => server.listen(0, "127.0.0.1", r));
const port = server.address().port;

const report = { stage: "driver", ok: false, edge: EDGE,
  fixture: FIXTURE, server_port: port };
const consoleLines = [];
try {
  const browser = await chromium.launch({ executablePath: EDGE, headless: true,
    args: ["--no-sandbox"] });
  report.browser_version = browser.version();
  const page = await browser.newPage();
  page.on("console", (m) => consoleLines.push(`${m.type()}: ${m.text()}`));
  page.on("pageerror", (e) => consoleLines.push(`pageerror: ${e.message}`));
  await page.goto(`http://127.0.0.1:${port}/`, { waitUntil: "load" });
  await page.waitForFunction(
    () => window.__s26result && window.__s26result.ok !== null, null,
    { timeout: 120000 });
  Object.assign(report, await page.evaluate(() => window.__s26result));
  await browser.close();
} catch (e) {
  report.stage = "driver-error";
  report.error = `${e?.name ?? "Error"}: ${e?.message ?? e}`;
} finally {
  server.close();
}
report.console = consoleLines;
mkdirSync(dirname(OUT), { recursive: true });
writeFileSync(OUT, JSON.stringify(report, null, 1));
console.log(`W5 browser: ${report.ok ? "OK" : "FAIL"} stage=${report.stage} ` +
  `backend=${report.backend?.backend} runtime=${report.backend?.runtime} ` +
  `executorIsWorker=${report.executorIsWorker} ${OUT}`);
if (!report.ok) process.exitCode = 1;
