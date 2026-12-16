// S13-P2 multi-key sort allocation profile.
//
// Counts wasm alloc() calls and bytes during one full sort execution and
// times K in {1,2,3} at N=1e6 (median of 5), so an allocation reduction can be
// judged by numbers instead of intuition.
//
//   node bench/s13_sort_alloc.mjs
import { loadKernels, mapI32, mapScalarI32 } from "../../ts/dist/index.js";
import { App } from "../dist/chain.js";
import { WasmExecutor } from "../dist/executor.js";
import { Series } from "../dist/series.js";
import { Table } from "../dist/table.js";

const bridge = await loadKernels();
const exec = new WasmExecutor(bridge, { mapI32, mapScalarI32 });
const app = new App(exec);
const N = 1_000_000;

function table(k) {
  const cols = {};
  for (let c = 0; c < k; c++) {
    const data = new Int32Array(N);
    for (let i = 0; i < N; i++) data[i] = (i * (c + 3)) % 1000;
    cols["k" + c] = new Series("k" + c, "int32", data);
  }
  const v = new Int32Array(N);
  for (let i = 0; i < N; i++) v[i] = i;
  cols.v = new Series("v", "int32", v);
  return new Table(cols);
}

const origAlloc = bridge.alloc.bind(bridge);
let calls = 0, bytes = 0;
bridge.alloc = (n, a) => { calls++; bytes += n; return origAlloc(n, a); };

function median(vals) {
  const s = [...vals].sort((a, b) => a - b);
  return s[Math.floor(s.length / 2)];
}

for (const k of [1, 2, 3]) {
  const keys = Array.from({ length: k }, (_, c) => "k" + c);
  const tbl = table(k);
  await app.query(tbl).sort(...keys).toTable(); // warm
  const times = [];
  let lastCalls = 0, lastBytes = 0;
  for (let r = 0; r < 5; r++) {
    calls = 0; bytes = 0;
    const t0 = performance.now();
    await app.query(tbl).sort(...keys).toTable();
    times.push(performance.now() - t0);
    lastCalls = calls; lastBytes = bytes;
  }
  console.log(`K=${k} alloc_calls=${lastCalls} alloc_bytes=${lastBytes} ` +
    `median_ms=${median(times).toFixed(2)} all=[${times.map((t) => t.toFixed(1))}]`);
}
