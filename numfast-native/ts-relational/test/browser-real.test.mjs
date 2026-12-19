// Copyright (c) 2026 NumFast
// SPDX-License-Identifier: AGPL-3.0-only
// S7 acceptance in a REAL browser (Chrome via playwright-core), not a Node
// substitute. Bundles the built entries with esbuild, serves them over HTTP,
// runs the full NFIX set plus Worker/rolling/error/join checks in the page.
//
// Skips (loudly) only when this machine has no Chrome or no esbuild/playwright.
import { test } from "node:test";
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { createServer } from "node:http";
import { existsSync } from "node:fs";
import { cp, mkdir, readFile, rm, writeFile } from "node:fs/promises";
import { createRequire } from "node:module";
import { tmpdir } from "node:os";
import { dirname, extname, join } from "node:path";
import { fileURLToPath } from "node:url";

const HERE = dirname(fileURLToPath(import.meta.url));
const NATIVE = join(HERE, "..", ".."); // numfast-native
const DEV_ENV = join(NATIVE, "..", ".."); // the dev-env root (holds develop/)

// The JS deps (playwright-core, esbuild) live either in this package's own
// node_modules (what CI installs) or in the dev-env's demo project (what a
// developer machine happens to have). First directory that has
// playwright-core wins; nothing is assumed about the platform.
const TOOLS = [
  process.env.NUMFAST_JS_DEPS,
  join(HERE, "..", "node_modules"),
  join(DEV_ENV, "develop", "mne-notch-demo", "node_modules"),
].filter(Boolean).find((p) => existsSync(join(p, "playwright-core")));

const ESBUILD = TOOLS && [
  join(TOOLS, "@esbuild", `${process.platform}-${process.arch}`,
    process.platform === "win32" ? "esbuild.exe" : "esbuild"),
  join(TOOLS, "esbuild", "bin", "esbuild"),
].find((p) => existsSync(p));

const CHROME_CANDIDATES = [
  process.env.CHROME_PATH,
  "C:/Program Files/Google/Chrome/Application/chrome.exe",
  "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe",
  "/usr/bin/google-chrome",
  "/usr/bin/chromium",
  "/usr/bin/chromium-browser",
  "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
].filter(Boolean);

const MIME = {
  ".html": "text/html", ".js": "text/javascript", ".mjs": "text/javascript",
  ".json": "application/json", ".wasm": "application/wasm",
  ".nfix": "application/octet-stream",
};

test("S7: the Worker-backed runtime runs the full NFIX set in Chrome",
  { timeout: 300000 }, async (t) => {
    const chrome = CHROME_CANDIDATES.find((p) => existsSync(p));
    if (chrome === undefined || !ESBUILD || !TOOLS) {
      t.skip("no Chrome/esbuild/playwright on this machine: " +
        "the real-browser check cannot run here (Node tests are not a substitute)");
      return;
    }
    const require = createRequire(join(TOOLS, "noop.js"));
    const { chromium } = require("playwright-core");
    const site = join(tmpdir(), "numfast-s7-site");
    await rm(site, { recursive: true, force: true });
    await mkdir(site, { recursive: true });
    let server = null;
    let browser = null;
    try {

    // 1. bundle the built entries (bare "@numfast/kernels" resolves through
    //    the package's browser condition).
    execFileSync(ESBUILD, [
      join(HERE, "browser", "page.mjs"), "--bundle", "--format=esm",
      "--platform=browser", `--outfile=${join(site, "page.js")}`,
    ], { cwd: HERE, stdio: "pipe" });
    execFileSync(ESBUILD, [
      join(NATIVE, "ts-relational", "dist", "worker.js"),
      "--bundle", "--format=esm", "--platform=browser",
      `--outfile=${join(site, "worker.js")}`,
    ], { cwd: join(NATIVE, "ts-relational"), stdio: "pipe" });

    // 2. the assets the page fetches
    await cp(join(NATIVE, "ts", "dist", "numfast_native.wasm"),
      join(site, "numfast_native.wasm"));
    await cp(join(NATIVE, "ts-relational", "test", "fixtures", "nfix"),
      join(site, "fixtures"), { recursive: true });
    await writeFile(join(site, "page.html"),
      '<!doctype html><meta charset="utf-8"><title>S7</title>\n' +
      '<script type="module" src="/page.js"></script>\n');

    // 3. a static server (module scripts need http, not file://)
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

    browser = await chromium.launch(
      { executablePath: chrome, headless: true });
    {
      const page = await browser.newPage();
      const errors = [];
      page.on("pageerror", (e) => errors.push(String(e)));
      page.on("console", (m) => {
        if (m.type() === "error") errors.push(m.text());
      });
      await page.goto(`http://127.0.0.1:${port}/page.html`);
      await page.waitForFunction(() => window.__s7 !== undefined, null,
        { timeout: 240000 });
      const out = await page.evaluate(() => window.__s7);
      assert.equal(out.fatal, null, `page failed: ${out.fatal}\n${errors.join("\n")}`);
      assert.ok(out.cases.length >= 126, `only ${out.cases.length} cases ran`);
      const failed = out.cases.filter((r) => !r.ok);
      assert.deepEqual(failed.map((r) => `${r.file}: ${r.problems.join("; ")}`), []);
      // a missing extra must fail, not vanish from the loop
      for (const k of ["capabilities", "executorIsWorker", "twoWorkers",
        "repeatedRolling", "error", "joinLookup", "generalJoin",
        "sharedRecovery"]) {
        assert.ok(k in out.extra, `the page did not report '${k}'`);
      }
      for (const [name, ok] of Object.entries(out.extra)) {
        assert.ok(ok, `browser check '${name}' failed: ${JSON.stringify(ok)} ` +
          `debug=${JSON.stringify(out.debug)}`);
      }
      assert.deepEqual(errors, []);
    }
    } finally {
      if (browser !== null) await browser.close();
      if (server !== null) server.close();
      await rm(site, { recursive: true, force: true });
    }
  });
