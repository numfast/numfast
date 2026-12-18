// S15: Node/WASM leg of the sweep -- the same 1M-row operations as the
// Python sweep, executed through @numfast/core over the shipped WASM kernels.
// Run from numfast-native/ts-relational/bench (relative imports assume that).
import { loadKernels, mapI32, mapScalarI32 } from "../../ts/dist/index.js";
import { App } from "../dist/chain.js";
import { WasmExecutor } from "../dist/executor.js";
import { Series } from "../dist/series.js";
import { Table } from "../dist/table.js";

const N = 1_000_000;
const SEED = 42;

function rng(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

const r = rng(SEED);
const a = new Int32Array(N), k = new Int32Array(N), v = new Float64Array(N);
for (let i = 0; i < N; i++) {
  a[i] = Math.floor(r() * 1000);
  k[i] = Math.floor(r() * 100);
  v[i] = r();
}
const table = new Table({
  a: new Series("a", "int32", a),
  k: new Series("k", "int32", k),
  v: new Series("v", "float64", v),
});

const bridge = await loadKernels();
const exec = new WasmExecutor(bridge, { mapI32, mapScalarI32 });
const app = new App(exec);

async function tm(label, fn, reps = 5) {
  await fn();
  const xs = [];
  for (let i = 0; i < reps; i++) {
    const t0 = performance.now();
    await fn();
    xs.push(performance.now() - t0);
  }
  xs.sort((x, y) => x - y);
  const med = xs[Math.floor(xs.length / 2)];
  console.log(JSON.stringify({ cat: "node_wasm", case: label, n: N,
    ms: Number(med.toFixed(3)), min: Number(xs[0].toFixed(3)) }));
  return med;
}

await tm("query_identity", () => app.query(table).toTable());
await tm("filter", () => app.query(table).filter(app.c("a").gt(500)).toTable());
await tm("derive_arith", () =>
  app.query(table).derive("z", app.c("v").mul(2.0).add(app.c("a"))).toTable());
await tm("group_sum", async () =>
  (await app.query(table).group("k", { v: ["sum"] })).toTable());
await tm("group_varstd", async () =>
  (await app.query(table).group("k", { v: ["var", "std"] })).toTable());
await tm("sort_1key", () => app.query(table).sort("a").toTable());
await tm("sort_2key", () => app.query(table).sort("k", "a").toTable());
await tm("rolling_mean10", () =>
  app.query(table).derive("m", app.c("v").rolling("mean", 10)).toTable());
