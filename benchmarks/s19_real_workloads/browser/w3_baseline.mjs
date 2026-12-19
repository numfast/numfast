// Copyright (c) 2026 NumFast
// SPDX-License-Identifier: AGPL-3.0-only
// Shared JS baseline for the W3 browser workload: a competent hash groupby
// over typed arrays with dense counters (small key space) - the same
// algorithm as the Node W2 baseline. Runs on the main thread and in a plain
// dedicated Worker so the engine's Worker is compared with a real one.
export function baseline(keys, pairs, n, keyMax, data) {
  const G = keyMax + 1;
  const names = pairs.map(([m, o]) => `${m}.${o}`);
  const measures = [...new Set(pairs.map(([m]) => m))];
  const sums = {}, mins = {}, maxs = {}, cnt = {};
  for (const m of measures) {
    sums[m] = new Float64Array(G);
    mins[m] = new Float64Array(G).fill(Infinity);
    maxs[m] = new Float64Array(G).fill(-Infinity);
    cnt[m] = new Float64Array(G);
  }
  const seen = new Uint8Array(G);
  for (let i = 0; i < n; i++) {
    const k = keys[i];
    seen[k] = 1;
    for (const m of measures) {
      const v = data[m][i];
      cnt[m][k]++;
      sums[m][k] += v;
      if (v < mins[m][k]) mins[m][k] = v;
      if (v > maxs[m][k]) maxs[m][k] = v;
    }
  }
  let nk = 0;
  for (let k = 0; k < G; k++) nk += seen[k];
  const outKeys = new Int32Array(nk);
  const outCols = {};
  for (const name of names) outCols[name] = new Float64Array(nk);
  let r = 0;
  for (let k = 0; k < G; k++) {
    if (!seen[k]) continue;
    outKeys[r] = k;
    for (const [m, o] of pairs) {
      outCols[`${m}.${o}`][r] = o === "sum" ? sums[m][k]
        : o === "count" ? cnt[m][k]
        : o === "mean" ? sums[m][k] / cnt[m][k]
        : o === "min" ? mins[m][k]
        : o === "max" ? maxs[m][k] : NaN;
    }
    r++;
  }
  return { keys: outKeys, columns: outCols };
}

export function keyMaxOf(arr) {
  let m = 0;
  for (let i = 0; i < arr.length; i++) if (arr[i] > m) m = arr[i];
  return m;
}

export function checkAnswer(oracleQ, keys, cols) {
  const problems = [];
  if (keys.length !== oracleQ.keys.length) {
    problems.push(`rows ${keys.length} != ${oracleQ.keys.length}`);
  }
  let keyDiff = 0;
  for (let i = 0; i < Math.min(keys.length, oracleQ.keys.length); i++) {
    if (Number(keys[i]) !== oracleQ.keys[i]) keyDiff++;
  }
  if (keyDiff) problems.push(`key mismatches ${keyDiff}`);
  const details = {};
  for (const [name, want] of Object.entries(oracleQ.columns)) {
    const got = cols[name];
    if (got === undefined) { problems.push(`missing ${name}`); continue; }
    let maxRel = 0, exact = true;
    const denom = Math.max(1e-300, Math.max(...want.map(Math.abs)));
    for (let i = 0; i < Math.min(got.length, want.length); i++) {
      const g = Number(got[i]), w = want[i];
      if (g !== w) exact = false;
      maxRel = Math.max(maxRel, Math.abs(g - w) / denom);
    }
    details[name] = { maxRel, exact };
    if (maxRel > 1e-9) problems.push(`${name} maxRel ${maxRel}`);
  }
  return { ok: problems.length === 0, problems, details };
}
