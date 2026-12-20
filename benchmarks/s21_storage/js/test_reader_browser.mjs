// Copyright (c) 2026 NumFast
// SPDX-License-Identifier: AGPL-3.0-only
//
// Real-browser check of the JavaScript NFS v1 reader (Chromium via Playwright).
//
//   node benchmarks/s21_storage/js/test_reader_browser.mjs
//
// Serves the js/ folder over HTTP, loads nfs_reader.mjs as an ES module in
// the page, reads the golden NFS v1 files with fetch + DecompressionStream (the
// browser zlib path, no Node zlib), and compares every column with the
// expected JSON. Exits non-zero on any mismatch.

import { createRequire } from "node:module";
import fs from "node:fs";
import http from "node:http";
import path from "node:path";
import { fileURLToPath } from "node:url";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const PLAYWRIGHT_ROOT = process.env.PLAYWRIGHT_ROOT
  || "C:/App/numfast/develop/mne-notch-demo/package.json";
const require = createRequire(PLAYWRIGHT_ROOT);
const { chromium } = require("playwright");
// The installed Playwright and the browser cache may be different revisions;
// point at the chromium that is actually present instead of downloading.
const CHROME = process.env.CHROME_EXE
  || "C:/Users/Mikech/AppData/Local/ms-playwright/chromium-1243/chrome-win64/chrome.exe";

const MIME = { ".nfs": "application/octet-stream", ".json": "application/json",
  ".mjs": "text/javascript", ".html": "text/html" };

function serve() {
  const server = http.createServer((req, res) => {
    const rel = decodeURIComponent(req.url.split("?")[0]);
    const file = path.join(HERE, rel === "/" ? "blank.html" : rel);
    if (!file.startsWith(HERE) || !fs.existsSync(file) || fs.statSync(file).isDirectory()) {
      res.writeHead(404); res.end("not found"); return;
    }
    res.writeHead(200, { "Content-Type": MIME[path.extname(file)] || "application/octet-stream" });
    fs.createReadStream(file).pipe(res);
  });
  return new Promise((resolve) => server.listen(0, "127.0.0.1", () => resolve(server)));
}

const server = await serve();
const port = server.address().port;
const browser = await chromium.launch({ headless: true,
  executablePath: fs.existsSync(CHROME) ? CHROME : undefined });
let failed = 0;
try {
  const page = await browser.newPage();
  await page.goto(`http://127.0.0.1:${port}/blank.html`);
  const golden = fs.readdirSync(path.join(HERE, "golden"))
    .filter((f) => f.endsWith(".nfs")).sort();
  for (const f of golden) {
    const result = await page.evaluate(async ({ file }) => {
      const { openNfs } = await import("/nfs_reader.mjs");
      const bytes = new Uint8Array(await (await fetch(`/golden/${file}`)).arrayBuffer());
      const exp = await (await fetch(`/golden/${file}.expected.json`)).json();
      const snap = await openNfs(bytes);
      const problems = [];
      for (const c of exp.columns) {
        const got = await snap.readColumn(c.name);
        const vals = got.values === null ? [] : Array.from(got.values);
        if (vals.length !== c.values.length) {
          problems.push(`${c.name}: length ${vals.length} != ${c.values.length}`);
          continue;
        }
        for (let i = 0; i < vals.length; i++) {
          const a = typeof vals[i] === "bigint" ? vals[i].toString() : vals[i];
          const b = c.values[i];
          const ok = typeof b === "string" && ["NaN", "Infinity", "-Infinity"].includes(b)
            ? (b === "NaN" ? Number.isNaN(Number(a)) : Number(a) === (b === "Infinity" ? Infinity : -Infinity))
            : (typeof b === "string" ? String(a) === b
              : typeof b === "boolean" ? Boolean(a) === b
              : typeof a === "bigint" ? Number(a) === b
              : typeof a === "string" ? Number(a) === b : a === b);
          if (!ok) { problems.push(`${c.name}[${i}]: ${a} != ${b}`); break; }
        }
        if (c.dictionary !== null) {
          const dict = Array.from(got.dictionary.values);
          if (dict.length !== c.dictionary.length
              || dict.some((v, i) => String(v) !== c.dictionary[i])) {
            problems.push(`${c.name}: dictionary differs`);
          }
        }
        if (c.validity !== null) {
          const v = got.validity === null ? [] : Array.from(got.validity);
          if (v.length !== c.validity.length
              || v.some((x, i) => Number(x) !== c.validity[i])) {
            problems.push(`${c.name}: validity differs`);
          }
        }
      }
      return { problems, columns: exp.columns.length, rows: exp.rows };
    }, { file: f });
    if (result.problems.length) {
      failed++;
      console.log(`FAIL ${f}: ${result.problems.slice(0, 4).join("; ")}`);
    } else {
      console.log(`PASS ${f}: ${result.columns} columns, ${result.rows} rows (browser)`);
    }
  }
} finally {
  await browser.close();
  server.close();
}
if (failed) {
  console.log(`FAILED: ${failed} golden files`);
  process.exit(1);
}
console.log("PASS: independent JS reader in Chromium matches every golden file");
